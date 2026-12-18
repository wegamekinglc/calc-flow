mod framing;

use crate::{CalcFlowError, Result};
use datafusion::arrow::{
    datatypes::Schema,
    ipc::writer::{StreamEncoder, StreamWriter},
    record_batch::RecordBatch,
};
use sha2::{Digest as _, Sha256};
use std::io::{self, Write};

fn workspace_exhausted() -> io::Error {
    io::Error::other("ASOF bounded encoding workspace exhausted")
}

/// Bounded sink for the checkpoint control document.
pub(super) struct BoundedWriter<'a> {
    bytes: &'a mut Vec<u8>,
    limit: usize,
}
impl<'a> BoundedWriter<'a> {
    pub fn growable(bytes: &'a mut Vec<u8>, limit: usize) -> Self {
        Self { bytes, limit }
    }
}
impl Write for BoundedWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let fits = self
            .bytes
            .len()
            .checked_add(bytes.len())
            .is_some_and(|size| size <= self.limit);
        if !fits {
            return Err(workspace_exhausted());
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// The IPC encoder can borrow the run's Arrow buffers. Check the entire
/// stream length before copying them into one exact-capacity segment.
pub(super) fn encode_batch(batch: &RecordBatch, limit: usize) -> Result<Vec<u8>> {
    let mut encoder =
        StreamEncoder::try_new(batch.schema_ref()).map_err(|e| super::arrow_error(&e))?;
    let mut buffers = encoder.encode(batch).map_err(|e| super::arrow_error(&e))?;
    buffers.extend(encoder.finish().map_err(|e| super::arrow_error(&e))?);
    let size = buffers
        .iter()
        .try_fold(0usize, |size, buffer| size.checked_add(buffer.len()))
        .filter(|&size| size <= limit)
        .ok_or_else(|| super::arrow_error(&workspace_exhausted().into()))?;
    let mut bytes = Vec::with_capacity(size);
    for buffer in buffers {
        bytes.extend_from_slice(&buffer);
    }
    Ok(bytes)
}

pub(super) fn decode_table_batch(
    bytes: &[u8],
    schema_digest: &[u8; 32],
    schema: &datafusion::arrow::datatypes::SchemaRef,
    max_rows: u64,
) -> Result<RecordBatch> {
    validate_schema_digest(bytes, schema_digest)?;
    let (message, body) = framing::record_parts(bytes, max_rows)?;
    let batch = message
        .header_as_record_batch()
        .expect("validated record message");
    // The exact schema message was authenticated above. Reuse its trusted
    // owner instead of parsing and copying schema metadata on every restore.
    let body = datafusion::arrow::buffer::Buffer::from_slice_ref(body);
    datafusion::arrow::ipc::reader::read_record_batch(
        &body,
        batch,
        schema.clone(),
        &std::collections::HashMap::new(),
        None,
        &message.version(),
    )
    .map_err(|error| super::arrow_error(&error))
}

fn framing_error(message: &str) -> CalcFlowError {
    CalcFlowError::Format {
        message: format!("ASOF IPC framing: {message}"),
    }
}

struct SchemaHasher(Sha256);
impl Write for SchemaHasher {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
pub(super) fn schema_digest(schema: &Schema) -> Result<[u8; 32]> {
    let mut writer = SchemaHasher(Sha256::new());
    StreamWriter::try_new(&mut writer, schema).map_err(|error| super::arrow_error(&error))?;
    Ok(writer.0.finalize().into())
}
fn validate_schema_digest(bytes: &[u8], expected: &[u8; 32]) -> Result<()> {
    let schema = encoded_schema(bytes)?;
    let actual: [u8; 32] = Sha256::digest(schema).into();
    if &actual != expected {
        return Err(framing_error(
            "schema encoding differs from trusted declaration",
        ));
    }
    Ok(())
}

fn encoded_schema(bytes: &[u8]) -> Result<&[u8]> {
    if bytes.get(..4) != Some(&[255; 4]) {
        return Err(framing_error("noncanonical schema prefix"));
    }
    let length = bytes
        .get(4..8)
        .ok_or_else(|| framing_error("missing schema length"))?;
    let length = usize::try_from(i32::from_le_bytes(length.try_into().expect("four bytes")))
        .map_err(|_| framing_error("negative schema length"))?;
    let end = length
        .checked_add(8)
        .ok_or_else(|| framing_error("schema length overflow"))?;
    bytes
        .get(..end)
        .ok_or_else(|| framing_error("truncated schema"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::{
        array::Int64Array,
        datatypes::{DataType, Field},
        ipc,
    };
    use std::sync::Arc;

    #[test]
    fn asof_ipc_uses_one_exact_segment_with_the_original_stream_framing() {
        use datafusion::arrow::array::StringArray;

        let values = Int64Array::from_iter_values(0..65_538);
        let strings = (0..65_538)
            .map(|i| (i % 3 != 0).then_some("value"))
            .collect::<StringArray>();
        let batch = RecordBatch::try_from_iter([
            ("n", Arc::new(values) as datafusion::arrow::array::ArrayRef),
            ("s", Arc::new(strings) as datafusion::arrow::array::ArrayRef),
        ])
        .unwrap()
        .slice(1, 65_536);
        let mut expected = Vec::new();
        {
            let mut writer = StreamWriter::try_new(&mut expected, &batch.schema()).unwrap();
            writer.write(&batch).unwrap();
            writer.finish().unwrap();
        }
        let limit = expected.len();
        let mut encoded = Vec::new();
        let allocation = allocation_counter::measure(|| {
            encoded = encode_batch(&batch, limit).unwrap();
        });
        assert_eq!(encoded.len(), limit);
        assert_eq!(encoded.as_slice(), expected.as_slice());
        assert_eq!(encoded.capacity(), limit);
        let err = encode_batch(&batch, limit - 1).unwrap_err();
        assert!(
            err.to_string()
                .contains("ASOF bounded encoding workspace exhausted")
        );
        // Sliced strings may need rebased offsets, but no second IPC-sized buffer.
        assert!(
            allocation.bytes_max < (limit * 3 / 2) as u64,
            "{allocation:?}"
        );
    }

    #[test]
    fn asof_batch_framing_rejects_rows_above_limit_before_arrow_decode() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int64,
            false,
        )]));
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vec![1, 2]))])
                .unwrap();
        let bytes = encode_batch(&batch, 1 << 20).unwrap();
        let digest = schema_digest(&schema).unwrap();
        assert!(decode_table_batch(&bytes, &digest, &schema, 1).is_err());
        assert_eq!(
            decode_table_batch(&bytes, &digest, &schema, 2)
                .unwrap()
                .num_rows(),
            2
        );
    }

    #[test]
    fn asof_codec_rejects_variadic_buffers_for_flat_rows() {
        let mut builder = ipc::convert::IpcSchemaEncoder::new().schema_to_fb(&Schema::empty());
        builder.reset();
        let variadic = builder.create_vector(&[1_i64]);
        let nodes = builder.create_vector(&[ipc::FieldNode::new(1, 0)]);
        let record = ipc::RecordBatch::create(
            &mut builder,
            &ipc::RecordBatchArgs {
                length: 1,
                nodes: Some(nodes),
                variadicBufferCounts: Some(variadic),
                ..Default::default()
            },
        );
        let message = ipc::Message::create(
            &mut builder,
            &ipc::MessageArgs {
                header_type: ipc::MessageHeader::RecordBatch,
                header: Some(record.as_union_value()),
                ..Default::default()
            },
        );
        builder.finish(message, None);
        let message = ipc::root_as_message(builder.finished_data()).unwrap();
        assert!(framing::validate_message(&message, 0, 1).is_err());
    }
}
