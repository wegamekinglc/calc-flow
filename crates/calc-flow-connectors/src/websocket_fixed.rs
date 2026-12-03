//! Demand-driven WebSocket ingestion for projects with an exact Arrow schema.

use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};

use arrow::{
    datatypes::{DataType, SchemaRef},
    record_batch::RecordBatch,
};
use arrow_json::ReaderBuilder;
use async_trait::async_trait;
use calc_flow::{
    Batch, BatchMetadata, CalcFlowError, ConnectorDescriptor, ConnectorError, ConnectorFactories,
    ConnectorIdentity, ConnectorOperation, ConnectorRegistry, ConnectorSourceFactory, Cursor,
    JsonMap, NativeWatermarkCapability, ProjectSourceBinding, ProjectWatermarkPolicy,
    ReplayPositioning, Result, SecretResolver, SourceCapabilities, SourceDeliveryCapability,
    SourceEvent, SourceSchema, StreamSource, validate_connector_options,
};
use futures_util::{SinkExt, StreamExt};
use serde_json::value::RawValue;
use tokio::time::{Instant, timeout, timeout_at};
use tokio_tungstenite::tungstenite::{Message, protocol::WebSocketConfig};

use super::{Socket, connect_websocket, resolve_ws_url, websocket_connector_descriptor};
use crate::arrow_schema::schema_from_spec;

fn identity() -> ConnectorIdentity {
    ConnectorIdentity::new("calc-flow-connectors", "websocket-fixed", "1.0.0")
        .expect("fixed WebSocket identity")
}

fn fail(operation: &str, message: &str) -> CalcFlowError {
    ConnectorError::new(
        identity(),
        ConnectorOperation::new(operation).expect("fixed WebSocket operation"),
        message,
    )
    .into()
}

struct Settings {
    frame_bytes: usize,
    rows: usize,
    bytes: usize,
    linger: Duration,
    insecure: bool,
}

impl Settings {
    fn from_options(options: &JsonMap) -> Result<Self> {
        let limit = |name, default| {
            let value = crate::options::positive_option(options, name, default)?;
            usize::try_from(value)
                .map_err(|_| fail("validate", "batch limit exceeds address space"))
        };
        let linger = options
            .get("batch_linger_ms")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        if linger > 1_000 {
            return Err(fail(
                "validate",
                "batch_linger_ms must be between 0 and 1000",
            ));
        }
        Ok(Self {
            frame_bytes: limit("max_frame_bytes", 1 << 20)?,
            rows: limit("max_batch_rows", 8192)?,
            bytes: limit("max_batch_bytes", 8 << 20)?,
            linger: Duration::from_millis(linger),
            insecure: options.get("insecure").and_then(serde_json::Value::as_bool) == Some(true),
        })
    }
}

struct FixedWebSocketFactory(ConnectorDescriptor);

impl FixedWebSocketFactory {
    fn new() -> Self {
        let mut descriptor = websocket_connector_descriptor();
        descriptor.identity = identity();
        descriptor.config_schema.remove("backpressure");
        descriptor
            .config_schema
            .insert("batch_linger_ms".into(), serde_json::json!("u64"));
        Self(descriptor)
    }

    fn settings(&self, options: &JsonMap) -> Result<Settings> {
        validate_connector_options(self.descriptor(), options)?;
        Settings::from_options(options)
    }
}

#[async_trait]
impl ConnectorSourceFactory for FixedWebSocketFactory {
    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.0
    }

    fn validate(&self, options: &JsonMap) -> Result<()> {
        self.settings(options).map(drop)
    }

    fn validate_project_source(
        &self,
        binding: &ProjectSourceBinding,
        may_coalesce: bool,
    ) -> Result<()> {
        let settings = self.settings(&binding.options)?;
        if !matches!(
            binding.watermark,
            Some(
                ProjectWatermarkPolicy::Disabled
                    | ProjectWatermarkPolicy::BoundedOutOfOrderness { .. }
            )
        ) {
            return Err(fail(
                "validate",
                "select disabled or generated watermarks for websocket-fixed",
            ));
        }
        if !settings.linger.is_zero() && !may_coalesce {
            return Err(fail(
                "validate",
                "batch_linger_ms requires row-local append expressions and disabled watermarks",
            ));
        }
        fixed_schema(binding).map(drop)
    }

    async fn open(&self, _: &JsonMap, _: &dyn SecretResolver) -> Result<Box<dyn StreamSource>> {
        Err(fail(
            "open",
            "websocket-fixed requires a project source schema",
        ))
    }

    async fn open_project_source(
        &self,
        binding: &ProjectSourceBinding,
        secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSource>> {
        let settings = self.settings(&binding.options)?;
        let schema = fixed_schema(binding)?;
        let endpoint = resolve_ws_url(secrets, "url")
            .map_err(|_| fail("open", "the WebSocket URL secret could not be resolved"))?;
        Ok(Box::new(FixedWebSocket {
            settings,
            schema,
            endpoint,
            socket: None,
            pending: Pending::default(),
            terminal: None,
            sequence: 0,
        }))
    }
}

fn fixed_schema(binding: &ProjectSourceBinding) -> Result<SchemaRef> {
    let names: BTreeSet<_> = binding.schema.iter().map(|field| &field.name).collect();
    if names.is_empty() || names.len() != binding.schema.len() {
        return Err(fail(
            "validate",
            "source schema must have unique, declared fields",
        ));
    }
    schema_from_spec(&binding.schema)
}

/// Registers the fixed-schema WebSocket source alongside the legacy source.
///
/// # Errors
/// Returns the registry error if the fixed source identity is already registered.
pub fn register_fixed_websocket_connector(registry: &mut ConnectorRegistry) -> Result<()> {
    let factory = FixedWebSocketFactory::new();
    registry.register_connector(
        factory.descriptor().clone(),
        ConnectorFactories::source_only(std::sync::Arc::new(factory)),
    )
}

#[derive(Default)]
struct Pending {
    batches: Vec<RecordBatch>,
    rows: usize,
    bytes: usize,
    deadline: Option<Instant>,
}

impl Pending {
    fn take(&mut self) -> Vec<RecordBatch> {
        std::mem::take(self).batches
    }

    fn push(&mut self, batch: RecordBatch, settings: &Settings) -> Option<Vec<RecordBatch>> {
        let rows = batch.num_rows();
        let bytes = batch.get_array_memory_size();
        let previous = (rows > settings.rows - self.rows || bytes > settings.bytes - self.bytes)
            .then(|| self.take());
        self.rows += rows;
        self.bytes += bytes;
        self.batches.push(batch);
        self.deadline
            .get_or_insert_with(|| Instant::now() + settings.linger);
        previous.or_else(|| self.ready(settings).then(|| self.take()))
    }

    fn ready(&self, settings: &Settings) -> bool {
        self.rows == settings.rows
            || self.bytes == settings.bytes
            || self
                .deadline
                .is_some_and(|deadline| deadline <= Instant::now())
    }
}

struct FixedWebSocket {
    settings: Settings,
    schema: SchemaRef,
    endpoint: String,
    socket: Option<Socket>,
    pending: Pending,
    terminal: Option<Result<()>>,
    sequence: u64,
}

enum ReadOutcome {
    Batch(RecordBatch),
    Deadline,
    End(Result<()>),
}

impl FixedWebSocket {
    async fn read(&mut self) -> ReadOutcome {
        let Some(socket) = self.socket.as_mut() else {
            return ReadOutcome::End(Ok(()));
        };
        let read = read_record(socket, &self.schema, &self.settings);
        let result = match self.pending.deadline {
            Some(deadline) => {
                let Ok(result) = timeout_at(deadline, read).await else {
                    return ReadOutcome::Deadline;
                };
                result
            }
            None => read.await,
        };
        match result {
            Ok(Some(batch)) => ReadOutcome::Batch(batch),
            Ok(None) => ReadOutcome::End(Ok(())),
            Err(error) => ReadOutcome::End(Err(error)),
        }
    }

    fn emit(&mut self, batches: Vec<RecordBatch>) -> Result<Option<SourceEvent>> {
        if batches.is_empty() {
            return Ok(None);
        }
        self.sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| fail("read", "cursor sequence exhausted"))?;
        let metadata = BatchMetadata::new("websocket-fixed", self.sequence, JsonMap::new())?;
        let batch = Batch::table(batches, metadata)?;
        let cursor = Cursor::unbound(self.sequence.to_be_bytes().to_vec(), JsonMap::new())?;
        Ok(Some(SourceEvent::Data { batch, cursor }))
    }

    async fn finish(&mut self) -> Result<Option<SourceEvent>> {
        if matches!(self.terminal, Some(Ok(())))
            && let Some(socket) = self.socket.as_mut()
        {
            // Tungstenite queues the reply when it reads a peer's Close frame.
            let _ = timeout(Duration::from_secs(1), socket.flush()).await;
        }
        self.socket = None;
        self.terminal.take().transpose()?;
        Ok(None)
    }
}

#[async_trait]
impl StreamSource for FixedWebSocket {
    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            replay_positioning: ReplayPositioning::Unsupported,
            delivery: SourceDeliveryCapability::Lossy,
            max_batch_rows: self.settings.rows,
            max_batch_bytes: self.settings.bytes,
            schema: SourceSchema::Exact(self.schema.clone()),
            native_watermarks: NativeWatermarkCapability::NeverEmits,
        }
    }

    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        if cursor.is_some() || self.socket.is_some() {
            return Err(fail("open", "expected a new connection without replay"));
        }
        if self.settings.insecure {
            tracing::warn!("TLS certificate verification disabled for websocket-fixed");
        }
        let limit = self.settings.frame_bytes;
        let config = WebSocketConfig::default()
            .max_frame_size(Some(limit))
            .max_message_size(Some(limit));
        self.socket = Some(
            connect_websocket(&self.endpoint, self.settings.insecure, Some(config))
                .await
                .map_err(|_| fail("open", "WebSocket connection failed"))?,
        );
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        loop {
            if self.terminal.is_some() {
                return self.finish().await;
            }
            if self.pending.ready(&self.settings) {
                let batches = self.pending.take();
                return self.emit(batches);
            }
            match self.read().await {
                ReadOutcome::Batch(batch) => {
                    if let Some(batches) = self.pending.push(batch, &self.settings) {
                        return self.emit(batches);
                    }
                }
                ReadOutcome::Deadline => {
                    let batches = self.pending.take();
                    return self.emit(batches);
                }
                ReadOutcome::End(terminal) => {
                    self.terminal = Some(terminal);
                    if !self.pending.batches.is_empty() {
                        let batches = self.pending.take();
                        return self.emit(batches);
                    }
                }
            }
        }
    }

    async fn close(&mut self) -> Result<()> {
        self.socket = None;
        self.pending = Pending::default();
        self.terminal = None;
        Ok(())
    }
}

async fn read_record(
    socket: &mut Socket,
    schema: &SchemaRef,
    settings: &Settings,
) -> Result<Option<RecordBatch>> {
    while let Some(message) = socket.next().await {
        let payload = match message
            .map_err(|_| fail("read", "WebSocket transport or frame limit failure"))?
        {
            Message::Text(text) => text.into(),
            Message::Binary(bytes) => bytes,
            Message::Close(_) => return Ok(None),
            _ => continue,
        };
        return decode(&payload, schema, settings).map(Some);
    }
    Ok(None)
}

fn decode(payload: &[u8], schema: &SchemaRef, settings: &Settings) -> Result<RecordBatch> {
    // Parse at most one row beyond the configured limit to detect overflow.
    let size = settings.rows.min(payload.len()).saturating_add(1);
    let record = ReaderBuilder::new(schema.clone())
        .with_strict_mode(true)
        .with_batch_size(size)
        .build(std::io::Cursor::new(payload))
        .and_then(|mut reader| reader.next().transpose())
        .map_err(|_| fail("decode", "NDJSON does not conform to the declared schema"))?
        .ok_or_else(|| fail("decode", "NDJSON frame must contain a record"))?;
    if record.num_rows() > settings.rows || record.get_array_memory_size() > settings.bytes {
        return Err(fail(
            "decode",
            "decoded frame exceeds batch row or byte limits",
        ));
    }
    if schema
        .fields()
        .iter()
        .any(|field| field.data_type().is_integer())
        && may_need_integer_validation(payload)
    {
        validate_integer_tokens(payload, schema, record.num_rows())?;
    }
    Ok(record)
}

fn may_need_integer_validation(payload: &[u8]) -> bool {
    // Arrow can fall back to f64 for decimal, exponent, and out-of-range integer tokens.
    let mut digits = 0;
    for byte in payload {
        match byte {
            b'0'..=b'9' => {
                digits += 1;
                if digits == 19 {
                    return true;
                }
            }
            b'.' => return true,
            b'e' | b'E' if digits > 0 => return true,
            _ => digits = 0,
        }
    }
    false
}

fn validate_integer_tokens(payload: &[u8], schema: &SchemaRef, row_count: usize) -> Result<()> {
    let rows =
        serde_json::Deserializer::from_slice(payload).into_iter::<BTreeMap<String, &RawValue>>();
    let integers = schema
        .fields()
        .iter()
        .filter(|field| field.data_type().is_integer());
    for row in rows.take(row_count) {
        let row = row.map_err(|_| fail("decode", "invalid NDJSON"))?;
        for field in integers.clone() {
            if let Some(value) = row.get(field.name())
                && !integer_token_fits(value.get(), field.data_type())
            {
                return Err(fail(
                    "decode",
                    "expected a JSON integer in the declared range",
                ));
            }
        }
    }
    Ok(())
}

fn integer_token_fits(value: &str, data_type: &DataType) -> bool {
    if !matches!(value.as_bytes().first(), Some(b'-' | b'0'..=b'9')) {
        return true;
    }
    // Arrow still validates narrower integer ranges and all non-number values.
    if data_type.is_signed_integer() {
        value.parse::<i64>().is_ok()
    } else {
        value == "-0" || value.parse::<u64>().is_ok()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::datatypes::{DataType, Field, Schema};
    use calc_flow::{SecretHandle, SecretReference};
    use serde_json::json;
    use tokio_tungstenite::accept_async;

    use super::*;
    use crate::tls_test_support::{bounded, listener};

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("value", DataType::Utf8, true),
        ]))
    }

    #[test]
    fn decode_enforces_the_fixed_schema_and_both_limits() {
        let schema = schema();
        let mut settings = Settings::from_options(&JsonMap::new()).unwrap();
        let valid = br#"{"value":"a","id":1}
{"id":2,"value":null}"#;
        let record = decode(valid, &schema, &settings).unwrap();
        assert_eq!(record.schema(), schema);
        assert_eq!(record.column(1).null_count(), 1);
        for payload in [
            r#"{"value":"a"}"#,
            r#"{"id":2,"extra":1}"#,
            r#"{"id":"bad"}"#,
            "",
        ] {
            assert!(
                decode(payload.as_bytes(), &schema, &settings).is_err(),
                "{payload}"
            );
        }
        let only_integer = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        assert!(decode(br#"{"id":-.5}"#, &only_integer, &settings).is_err());
        settings.rows = 1;
        assert!(decode(valid, &schema, &settings).is_err());
        settings.rows = 2;
        settings.bytes = record.get_array_memory_size() - 1;
        assert!(decode(valid, &schema, &settings).is_err());
    }

    #[test]
    fn integer_columns_reject_lossy_numbers_without_restricting_float_columns() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("price", DataType::Float64, false),
        ]));
        let settings = Settings::from_options(&JsonMap::new()).unwrap();
        assert!(decode(br#"{"id":1,"price":1.5}"#, &schema, &settings).is_ok());
        assert!(decode(br#"{"id":-0,"price":1.5}"#, &schema, &settings).is_ok());
        assert!(
            decode(
                br#"{"id":-9223372036854775808,"price":1.5}"#,
                &schema,
                &settings,
            )
            .is_ok()
        );
        for payload in [
            r#"{"id":1.5,"price":1.5}"#,
            r#"{"id":1e-1,"price":1.5}"#,
            r#"{"id":-9223372036854775809,"price":1.5}"#,
        ] {
            assert!(
                decode(payload.as_bytes(), &schema, &settings).is_err(),
                "{payload}"
            );
        }
    }

    #[test]
    fn coalescing_keeps_the_first_deadline_and_carries_over_a_whole_frame() {
        let mut settings = Settings::from_options(&JsonMap::new()).unwrap();
        settings.linger = Duration::from_millis(100);
        settings.rows = 3;
        let frame = decode(
            br#"{"id":1}
{"id":2}"#,
            &schema(),
            &settings,
        )
        .unwrap();
        let mut pending = Pending::default();
        assert!(pending.push(frame.clone(), &settings).is_none());
        let first = pending.deadline.unwrap();
        let flushed = pending.push(frame, &settings).unwrap();
        assert_eq!(flushed.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
        assert_eq!(pending.rows, 2);
        assert!(pending.deadline.unwrap() >= first);
        assert_eq!(pending.take().len(), 1);
        assert!(pending.deadline.is_none());
    }

    struct TestEndpoint(String);

    impl SecretResolver for TestEndpoint {
        fn resolve(&self, _: &SecretReference) -> Result<SecretHandle> {
            Ok(SecretHandle::from_bytes(self.0.as_bytes()))
        }
    }

    #[tokio::test]
    async fn timed_batch_flushes_while_the_connection_is_still_open() {
        assert_wss_batch(false).await;
    }

    #[tokio::test]
    async fn pending_batch_precedes_eof_on_peer_close() {
        assert_wss_batch(true).await;
    }

    async fn assert_wss_batch(peer_closes_first: bool) {
        let (listener, acceptor) = listener().await;
        let port = listener.local_addr().unwrap().port();
        let (close, hold) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            let (tcp, _) = listener.accept().await.unwrap();
            tcp.set_nodelay(true).unwrap();
            let mut socket = accept_async(acceptor.accept(tcp).await.unwrap())
                .await
                .unwrap();
            for row in [r#"{"id":1}"#, r#"{"id":2}"#] {
                socket.send(Message::Text(row.into())).await.unwrap();
            }
            hold.await.unwrap();
            socket.close(None).await.unwrap();
            assert!(matches!(socket.next().await, Some(Ok(Message::Close(_)))));
        });
        let endpoint = TestEndpoint(format!("wss://localhost:{port}"));
        // The fixture CA is intentionally absent from the connector's public trust store.
        let binding = serde_json::from_value(json!({
            "binding": "input",
            "connector": {
                "provider": "calc-flow-connectors", "name": "websocket-fixed", "version": "1.0.0"
            },
            "schema": [{"name": "id", "data_type": "int64", "nullable": false}],
            "watermark": {"policy": "disabled"},
            "options": {"batch_linger_ms": 50, "insecure": true},
        }))
        .unwrap();
        let mut registry = ConnectorRegistry::new();
        register_fixed_websocket_connector(&mut registry).unwrap();
        let factory = registry.snapshot().resolve_source(&identity()).unwrap();
        factory.validate_project_source(&binding, true).unwrap();
        let mut source = factory
            .open_project_source(&binding, &endpoint)
            .await
            .unwrap();
        bounded(source.open(None)).await.unwrap();
        let mut close = Some(close);
        if peer_closes_first {
            close.take().unwrap().send(()).unwrap();
        }
        let Some(SourceEvent::Data { batch, .. }) = bounded(source.next()).await.unwrap() else {
            panic!("expected data before EOF");
        };
        assert_eq!(batch.num_rows(), 2);
        if let Some(close) = close {
            close.send(()).unwrap();
        }
        assert!(bounded(source.next()).await.unwrap().is_none());
        source.close().await.unwrap();
        bounded(server).await.unwrap();
    }
}
