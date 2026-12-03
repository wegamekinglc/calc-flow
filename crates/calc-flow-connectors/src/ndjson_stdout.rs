//! One ordinary NDJSON output to a process-owned Linux stdout pipe.

use std::{collections::BTreeSet, io, sync::Arc};

use async_trait::async_trait;
use calc_flow::{
    Batch, CalcFlowError, ConnectorCapabilities, ConnectorDescriptor, ConnectorError,
    ConnectorFactories, ConnectorIdentity, ConnectorKind, ConnectorOperation, ConnectorRegistry,
    ConnectorSinkFactory, DeliveryCapability, JsonMap, ReplayCapability, Result, SecretResolver,
    StreamSink, TransactionSupport, WatermarkSupport, validate_connector_options,
};
use tokio::{
    io::AsyncWriteExt,
    net::unix::pipe::{OpenOptions, Sender},
    sync::{Semaphore, SemaphorePermit},
};

use crate::{json_lines::JsonLinesCodec, options::positive_option};

static STDOUT: Semaphore = Semaphore::const_new(1);

fn identity() -> ConnectorIdentity {
    ConnectorIdentity::new("calc-flow-connectors", "ndjson-stdout", "1.0.0")
        .expect("NDJSON stdout identity")
}

fn fail(operation: &str, message: &str) -> CalcFlowError {
    ConnectorError::new(
        identity(),
        ConnectorOperation::new(operation).expect("NDJSON stdout operation"),
        message,
    )
    .into()
}

struct StdoutFactory(ConnectorDescriptor);

impl StdoutFactory {
    fn new() -> Self {
        Self(ConnectorDescriptor {
            identity: identity(),
            kind: ConnectorKind::Sink,
            capabilities: ConnectorCapabilities {
                delivery: DeliveryCapability::BestEffort,
                replay: ReplayCapability::Unreplayable,
                watermark: WatermarkSupport::GeneratedOnly,
                transaction: TransactionSupport::None,
                snapshot: false,
                polling: false,
                cdc: false,
                lookup: false,
            },
            formats: vec![crate::json_lines::identity("1").expect("NDJSON format")],
            config_schema: JsonMap::from([("max_encoded_bytes".into(), serde_json::json!("u64"))]),
            secret_slots: BTreeSet::new(),
            required_secret_slots: BTreeSet::new(),
        })
    }
}

#[async_trait]
impl ConnectorSinkFactory for StdoutFactory {
    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.0
    }

    fn validate(&self, options: &JsonMap) -> Result<()> {
        validate_connector_options(self.descriptor(), options)?;
        encoded_limit(options).map(|_| ())
    }

    async fn open(&self, options: &JsonMap, _: &dyn SecretResolver) -> Result<Box<dyn StreamSink>> {
        Ok(Box::new(StdoutSink {
            codec: JsonLinesCodec::new("1")?,
            limit: encoded_limit(options)?,
            pipe: None,
        }))
    }
}

fn encoded_limit(options: &JsonMap) -> Result<usize> {
    usize::try_from(positive_option(options, "max_encoded_bytes", 64 << 20)?)
        .map_err(|_| fail("validate", "max_encoded_bytes exceeds address space"))
}

/// Registers an ordinary sink for NDJSON written to a Linux stdout pipe.
///
/// # Errors
/// Returns the registry error if the sink identity is already registered.
pub fn register_ndjson_stdout_connector(registry: &mut ConnectorRegistry) -> Result<()> {
    let factory = StdoutFactory::new();
    registry.register_connector(
        factory.descriptor().clone(),
        ConnectorFactories::sink_only(Arc::new(factory)),
    )
}

struct StdoutSink {
    codec: JsonLinesCodec,
    limit: usize,
    pipe: Option<(Sender, SemaphorePermit<'static>)>,
}

#[async_trait]
impl StreamSink for StdoutSink {
    async fn open(&mut self) -> Result<()> {
        let permit = STDOUT
            .try_acquire()
            .map_err(|_| fail("open", "stdout already has an NDJSON owner"))?;
        // Reopening via procfs gives the sink its own nonblocking file
        // description, leaving the process's original stdout flags alone.
        let pipe = OpenOptions::new()
            .open_sender("/proc/self/fd/1")
            .map_err(|_| fail("open", "stdout must be a Linux pipe with an active reader"))?;
        self.pipe = Some((pipe, permit));
        Ok(())
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        let (pipe, _) = self
            .pipe
            .as_mut()
            .ok_or_else(|| fail("write", "stdout sink is closed"))?;
        let bytes = encode(&self.codec, self.limit, batch)?;
        write_pipe(pipe, &bytes).await
    }

    async fn close(&mut self) -> Result<()> {
        self.pipe = None;
        Ok(())
    }
}

async fn write_pipe(pipe: &mut Sender, bytes: &[u8]) -> Result<()> {
    pipe.write_all(bytes)
        .await
        .map_err(|_| fail("write", "stdout pipe write failed"))
}

fn encode(codec: &JsonLinesCodec, limit: usize, batch: &Batch) -> Result<Vec<u8>> {
    codec
        .write(
            batch,
            BoundedBuffer {
                bytes: Vec::new(),
                limit,
            },
            true,
        )
        .map(|buffer| buffer.bytes)
        .map_err(|_| {
            fail(
                "encode",
                "could not encode an NDJSON batch within max_encoded_bytes",
            )
        })
}

struct BoundedBuffer {
    bytes: Vec<u8>,
    limit: usize,
}

impl io::Write for BoundedBuffer {
    fn write(&mut self, incoming: &[u8]) -> io::Result<usize> {
        if incoming.len() > self.limit - self.bytes.len() {
            return Err(io::Error::other(
                "encoded NDJSON batch exceeds max_encoded_bytes",
            ));
        }
        self.bytes.extend_from_slice(incoming);
        Ok(incoming.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use arrow::{array::Int64Array, record_batch::RecordBatch};
    use calc_flow::BatchMetadata;
    use tokio::io::AsyncReadExt;

    use super::*;

    #[test]
    fn encoding_is_bounded_and_emits_explicit_nulls() {
        let record = RecordBatch::try_from_iter([(
            "id",
            Arc::new(Int64Array::from(vec![Some(7), None])) as arrow::array::ArrayRef,
        )])
        .unwrap();
        let batch = Batch::table(vec![record], BatchMetadata::default()).unwrap();
        let codec = JsonLinesCodec::new("1").unwrap();
        let expected = b"{\"id\":7}\n{\"id\":null}\n";
        assert_eq!(encode(&codec, expected.len(), &batch).unwrap(), expected);
        assert!(encode(&codec, expected.len() - 1, &batch).is_err());
    }

    #[tokio::test]
    async fn a_full_pipe_waits_and_can_be_cancelled() {
        let (mut writer, mut reader) = tokio::net::unix::pipe::pipe().unwrap();
        let block = [b'0'; 4096];
        write_pipe(&mut writer, &block).await.unwrap();
        while let Ok(result) =
            tokio::time::timeout(Duration::from_millis(20), write_pipe(&mut writer, &block)).await
        {
            result.unwrap();
        }
        assert!(
            tokio::time::timeout(Duration::from_millis(20), write_pipe(&mut writer, b"7"))
                .await
                .is_err()
        );
        let mut space = [0; 4096];
        reader.read_exact(&mut space).await.unwrap();
        tokio::time::timeout(Duration::from_secs(1), write_pipe(&mut writer, b"7"))
            .await
            .unwrap()
            .unwrap();
        drop(reader);
        assert!(
            write_pipe(&mut writer, b"8")
                .await
                .unwrap_err()
                .to_string()
                .contains("pipe write failed")
        );
    }
}
