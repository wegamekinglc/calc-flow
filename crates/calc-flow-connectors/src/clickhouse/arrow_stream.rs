//! Bounded `ClickHouse` `ArrowStream` frames with Arrow-owned column buffers.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{AsArray, types::Decimal128Type};
use arrow::buffer::Buffer;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit};
use arrow::ipc::convert::try_fb_to_schema;
use arrow::ipc::reader::RecordBatchDecoder;
use arrow::ipc::{
    Field as IpcField, Message, MetadataVersion, RecordBatch as IpcBatch, Type, root_as_message,
};
use arrow::record_batch::RecordBatch;
use arrow::util::display::array_value_to_string;
use calc_flow::{CalcFlowError, Result};

use super::fail;

const MAX_METADATA_BYTES: usize = 1024 * 1024;
const PREFIX_BYTES: usize = 8;

pub(super) fn validate_column(field: &Field) -> Result<()> {
    if matches!(
        field.data_type(),
        DataType::Boolean
            | DataType::Date32
            | DataType::Decimal128(..)
            | DataType::Float32
            | DataType::Float64
            | DataType::Utf8
            | DataType::Timestamp(TimeUnit::Millisecond, None)
            | DataType::Timestamp(TimeUnit::Microsecond, _)
    ) || is_integer(field.data_type())
    {
        return Ok(());
    }
    Err(CalcFlowError::InvalidArgument {
        field: format!("columns.{}", field.name()),
        message: "unsupported ClickHouse ArrowStream field type".into(),
    })
}

pub(super) fn is_integer(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
    )
}

pub(super) fn cursor_values(
    page: &RecordBatch,
    cursor: &str,
    tie: &str,
) -> Result<(String, String)> {
    let last = page.num_rows() - 1;
    let value = |name| {
        let column = page
            .column_by_name(name)
            .ok_or_else(|| fail("cursor", "ArrowStream cursor column is missing"))?;
        array_value_to_string(column.as_ref(), last)
            .map_err(|error| fail("cursor", &error.to_string()))
    };
    Ok((value(cursor)?, value(tie)?))
}

pub(super) fn decode(
    raw: Vec<u8>,
    expected: &SchemaRef,
    max_rows: usize,
) -> Result<Vec<RecordBatch>> {
    let wire = Buffer::from_vec(raw);
    let mut frames = Frames {
        wire: &wire,
        remaining: &wire,
    };
    let schema = frames
        .next()?
        .ok_or_else(|| read_error("ArrowStream is missing its schema"))?;
    validate_schema(&schema, expected)?;
    let mut remaining_rows = max_rows;
    let mut batches = Vec::new();
    while let Some(frame) = frames.next()? {
        let batch = frame.record(expected, remaining_rows)?;
        remaining_rows -= batch.num_rows();
        if batch.num_rows() != 0 {
            batches.push(batch);
        }
    }
    Ok(batches)
}

fn read_error(message: impl std::fmt::Display) -> CalcFlowError {
    fail("read", &message.to_string())
}

fn validate_schema(frame: &Frame<'_>, expected: &Schema) -> Result<()> {
    let schema = schema_header(frame)?;
    let fields = schema
        .fields()
        .filter(|fields| fields.len() == expected.fields().len())
        .ok_or_else(schema_error)?;
    for (field, declared) in fields.iter().zip(expected.fields()) {
        validate_flat_field(field, declared)?;
    }
    if try_fb_to_schema(schema).map_err(read_error)? != *expected {
        return Err(schema_error());
    }
    Ok(())
}

fn schema_header<'a>(frame: &Frame<'a>) -> Result<arrow::ipc::Schema<'a>> {
    let schema = frame
        .message
        .header_as_schema()
        .filter(|schema| schema.endianness().equals_to_target_endianness())
        .ok_or_else(|| read_error("ArrowStream must start with a native-endian schema"))?;
    if !frame.body.is_empty()
        || schema
            .custom_metadata()
            .is_some_and(|items| !items.is_empty())
    {
        return Err(schema_error());
    }
    Ok(schema)
}

fn schema_error() -> CalcFlowError {
    read_error("ArrowStream result does not match the exact declared Arrow schema")
}

fn validate_flat_field(field: IpcField<'_>, expected: &Field) -> Result<()> {
    let flat = matches!(
        field.type_type(),
        Type::Bool
            | Type::Date
            | Type::Decimal
            | Type::FloatingPoint
            | Type::Int
            | Type::Timestamp
            | Type::Utf8
    );
    if !flat || field.name() != Some(expected.name().as_str()) || extra_layout(field) {
        return Err(schema_error());
    }
    validate_field_parameters(field, expected.data_type())
}

fn validate_field_parameters(field: IpcField<'_>, expected: &DataType) -> Result<()> {
    match field.type_type() {
        Type::Decimal => validate_decimal_parameters(field, expected),
        Type::Timestamp => validate_timestamp_parameters(field, expected),
        _ => Ok(()),
    }
}

fn validate_decimal_parameters(field: IpcField<'_>, expected: &DataType) -> Result<()> {
    let DataType::Decimal128(precision, scale) = *expected else {
        return Err(schema_error());
    };
    let decimal = field.type_as_decimal().ok_or_else(schema_error)?;
    if decimal.bitWidth() != 128
        || decimal.precision() != i32::from(precision)
        || decimal.scale() != i32::from(scale)
    {
        return Err(schema_error());
    }
    Ok(())
}

fn validate_timestamp_parameters(field: IpcField<'_>, expected: &DataType) -> Result<()> {
    let DataType::Timestamp(_, timezone) = expected else {
        return Err(schema_error());
    };
    let timestamp = field.type_as_timestamp().ok_or_else(schema_error)?;
    if timestamp.timezone() != timezone.as_deref() {
        return Err(schema_error());
    }
    Ok(())
}

fn extra_layout(field: IpcField<'_>) -> bool {
    field.dictionary().is_some()
        || field
            .children()
            .is_some_and(|children| !children.is_empty())
        || field
            .custom_metadata()
            .is_some_and(|metadata| !metadata.is_empty())
}

struct Frame<'a> {
    message: Message<'a>,
    body: Buffer,
}

impl Frame<'_> {
    fn record(&self, schema: &SchemaRef, remaining_rows: usize) -> Result<RecordBatch> {
        let record = self.message.header_as_record_batch().ok_or_else(|| {
            read_error("ArrowStream permits only record batches after the schema")
        })?;
        if record.compression().is_some() {
            return Err(read_error(
                "ArrowStream requires uncompressed record batches",
            ));
        }
        usize::try_from(record.length())
            .ok()
            .filter(|rows| *rows <= remaining_rows)
            .ok_or_else(|| read_error("ClickHouse ArrowStream response exceeds max_batch_rows"))?;
        validate_nodes(record, schema)?;
        validate_buffers(record, schema, self.body.len())?;
        let decoded = RecordBatchDecoder::try_new(
            &self.body,
            record,
            Arc::clone(schema),
            &HashMap::new(),
            &MetadataVersion::V5,
        )
        .and_then(RecordBatchDecoder::read_record_batch)
        .map_err(read_error)?;
        validate_decimal_values(&decoded)?;
        Ok(decoded)
    }
}

fn validate_decimal_values(batch: &RecordBatch) -> Result<()> {
    for column in batch.columns() {
        if let Some(decimal) = column.as_primitive_opt::<Decimal128Type>() {
            decimal
                .validate_decimal_precision(decimal.precision())
                .map_err(|_| read_error("ArrowStream decimal exceeds declared precision"))?;
        }
    }
    Ok(())
}

fn validate_nodes(record: IpcBatch<'_>, schema: &Schema) -> Result<()> {
    let nodes = record
        .nodes()
        .filter(|nodes| nodes.len() == schema.fields().len())
        .ok_or_else(|| read_error("ArrowStream field count does not match the schema"))?;
    let rows = record.length();
    for (node, field) in nodes.iter().zip(schema.fields()) {
        let max_nulls = if field.is_nullable() { rows } else { 0 };
        if node.length() != rows || !(0..=max_nulls).contains(&node.null_count()) {
            return Err(read_error("invalid ArrowStream field length or null count"));
        }
    }
    Ok(())
}

fn validate_buffers(record: IpcBatch<'_>, schema: &Schema, body_len: usize) -> Result<()> {
    let expected: usize = schema
        .fields()
        .iter()
        .map(|field| {
            if *field.data_type() == DataType::Utf8 {
                3
            } else {
                2
            }
        })
        .sum();
    let buffers = record
        .buffers()
        .filter(|buffers| buffers.len() == expected)
        .ok_or_else(|| read_error("ArrowStream buffer count does not match the schema"))?;
    let mut previous_end = 0;
    for buffer in buffers {
        let offset = buffer.offset();
        if offset < previous_end || offset % 8 != 0 || buffer.length() < 0 {
            return Err(read_error("invalid ArrowStream buffer range or alignment"));
        }
        previous_end = offset
            .checked_add(buffer.length())
            .filter(|end| usize::try_from(*end).is_ok_and(|end| end <= body_len))
            .ok_or_else(|| read_error("ArrowStream buffer extends outside the record body"))?;
    }
    Ok(())
}

struct Frames<'a> {
    wire: &'a Buffer,
    remaining: &'a [u8],
}

impl<'a> Frames<'a> {
    fn next(&mut self) -> Result<Option<Frame<'a>>> {
        let (length, remaining) = prefix(self.remaining)?;
        if length == 0 {
            return if remaining.is_empty() {
                Ok(None)
            } else {
                Err(read_error(
                    "unexpected bytes after the ArrowStream terminator",
                ))
            };
        }
        let (metadata, following) = remaining
            .split_at_checked(length)
            .ok_or_else(|| read_error("truncated ArrowStream metadata"))?;
        let message = root_as_message(metadata).map_err(read_error)?;
        let body_len = body_length(message, following.len())?;
        let body_offset = self.wire.len() - following.len();
        self.remaining = &following[body_len..];
        Ok(Some(Frame {
            message,
            body: self.wire.slice_with_length(body_offset, body_len),
        }))
    }
}

fn prefix(bytes: &[u8]) -> Result<(usize, &[u8])> {
    let (prefix, remaining) = bytes.split_at_checked(PREFIX_BYTES).ok_or_else(|| {
        read_error("ArrowStream is missing its complete message prefix or terminator")
    })?;
    let length = u32::from_le_bytes(prefix[4..].try_into().expect("four-byte metadata length"));
    let length = usize::try_from(length)
        .ok()
        .filter(|length| *length <= MAX_METADATA_BYTES && length.is_multiple_of(8))
        .ok_or_else(|| read_error("invalid ArrowStream metadata length"))?;
    if prefix[..4] != [0xff; 4] {
        return Err(read_error(
            "ArrowStream requires the V5 continuation marker",
        ));
    }
    Ok((length, remaining))
}

fn body_length(message: Message<'_>, available: usize) -> Result<usize> {
    if message.version() != MetadataVersion::V5 {
        return Err(read_error("ArrowStream requires IPC metadata V5"));
    }
    usize::try_from(message.bodyLength())
        .ok()
        .filter(|length| *length <= available && length.is_multiple_of(8))
        .ok_or_else(|| read_error("invalid or truncated ArrowStream record body"))
}

#[cfg(test)]
mod tests {
    use arrow::array::{Int32Array, UInt64Array};
    use arrow::datatypes::Schema;
    use arrow::ipc::writer::StreamWriter;

    use super::*;

    fn fixture() -> (Vec<u8>, SchemaRef) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::UInt64, false),
            Field::new("value", DataType::Int32, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(UInt64Array::from(vec![4, 10])),
                Arc::new(Int32Array::from(vec![None, Some(-8)])),
            ],
        )
        .unwrap();
        let mut raw = Vec::new();
        let mut writer = StreamWriter::try_new(&mut raw, &schema).unwrap();
        writer
            .write(&RecordBatch::new_empty(Arc::clone(&schema)))
            .unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
        drop(writer);
        (raw, schema)
    }

    #[test]
    fn decodes_past_empty_records_without_copying_rows() {
        let (raw, schema) = fixture();
        let records = decode(raw, &schema, 2).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].num_rows(), 2);
        assert_eq!(records[0].column(1).null_count(), 1);
        assert_eq!(
            cursor_values(&records[0], "id", "value").unwrap(),
            ("10".into(), "-8".into())
        );
    }

    #[test]
    fn rejects_incomplete_oversized_or_mismatched_arrow_stream() {
        let (raw, schema) = fixture();
        let error = decode(raw.clone(), &schema, 1).unwrap_err();
        assert!(error.to_string().contains("max_batch_rows"));
        let error = decode(raw[..raw.len() - 8].to_vec(), &schema, 2).unwrap_err();
        assert!(error.to_string().contains("terminator"));
        let mismatch = Arc::new(Schema::new(vec![
            Field::new("id", DataType::UInt64, true),
            Field::new("value", DataType::Int32, true),
        ]));
        let error = decode(raw.clone(), &mismatch, 2).unwrap_err();
        assert!(error.to_string().contains("exact declared Arrow schema"));
        let mut corrupt = raw;
        corrupt[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        let error = decode(corrupt, &schema, 2).unwrap_err();
        assert!(error.to_string().contains("metadata length"));
    }
}
