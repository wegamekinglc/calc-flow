//! Preflight IPC framing before handing bounded buffers to the Arrow decoder.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;

use arrow::buffer::{Buffer, MutableBuffer};
use arrow::datatypes::DataType;
use arrow::ipc::convert::try_fb_to_schema;
use arrow::ipc::reader::{RecordBatchDecoder, read_footer_length};
use arrow::ipc::{
    Block, Field as IpcField, Footer, MetadataVersion, RecordBatch as BatchHeader,
    Schema as IpcSchema, Type, root_as_footer, root_as_message,
};
use arrow::record_batch::RecordBatch;
use calc_flow::{CalcFlowError, Result};

use crate::batch_file::failure;

use super::SourceOptions;

const MAGIC: &[u8; 6] = b"ARROW1";
const PREFIX_BYTES: usize = 8;
const TRAILER_BYTES: usize = 10;
const MAX_FOOTER_BYTES: usize = 8 * 1024 * 1024;
const MAX_MESSAGE_METADATA_BYTES: usize = 1024 * 1024;

fn read_error(message: impl std::fmt::Display) -> CalcFlowError {
    failure("read", message)
}

pub(super) fn read_blocks(
    file: &mut File,
    file_bytes: u64,
    options: &SourceOptions,
) -> Result<Vec<BatchBlock>> {
    let (footer_offset, footer_data) = read_footer(file, file_bytes)?;
    let footer = root_as_footer(&footer_data).map_err(read_error)?;
    validate_footer_schema(footer, options)?;
    let mut next_offset = PREFIX_BYTES as u64;
    footer
        .recordBatches()
        .ok_or_else(|| read_error("Arrow IPC file footer is missing its record batch index"))?
        .iter()
        .map(|block| {
            let (admitted, end) = BatchBlock::admit(block, next_offset, footer_offset, options)?;
            next_offset = end;
            Ok(admitted)
        })
        .collect()
}

fn validate_footer_schema(footer: Footer<'_>, options: &SourceOptions) -> Result<()> {
    if footer.version() != MetadataVersion::V5 {
        return Err(read_error("Arrow IPC file requires IPC metadata V5"));
    }
    if footer
        .dictionaries()
        .is_some_and(|entries| !entries.is_empty())
    {
        return Err(read_error(
            "Arrow IPC file does not support dictionary batches",
        ));
    }
    let file_schema = footer
        .schema()
        .filter(|schema| schema.endianness().equals_to_target_endianness())
        .ok_or_else(|| read_error("missing Arrow IPC file schema or mismatched endianness"))?;
    preflight_schema(file_schema, &options.schema)?;
    if try_fb_to_schema(file_schema).map_err(read_error)? != *options.schema {
        return Err(schema_error());
    }
    Ok(())
}

fn schema_error() -> CalcFlowError {
    read_error("Arrow IPC file schema does not match the exact declared schema")
}

fn preflight_schema(encoded: IpcSchema<'_>, declared: &arrow::datatypes::Schema) -> Result<()> {
    let fields = encoded
        .fields()
        .filter(|fields| fields.len() == declared.fields().len())
        .ok_or_else(schema_error)?;
    if encoded
        .custom_metadata()
        .is_some_and(|data| !data.is_empty())
    {
        return Err(schema_error());
    }
    for (field, expected) in fields.iter().zip(declared.fields()) {
        preflight_field(field, expected)?;
    }
    Ok(())
}

fn preflight_field(encoded: IpcField<'_>, expected: &arrow::datatypes::Field) -> Result<()> {
    let flat = matches!(
        encoded.type_type(),
        Type::Int
            | Type::FloatingPoint
            | Type::Bool
            | Type::Date
            | Type::Time
            | Type::Timestamp
            | Type::Utf8
            | Type::LargeUtf8
    );
    if !flat
        || encoded.name() != Some(expected.name().as_str())
        || encoded.nullable() != expected.is_nullable()
        || field_has_extra_layout(encoded)
    {
        return Err(schema_error());
    }
    if let Some(timestamp) = encoded.type_as_timestamp() {
        let DataType::Timestamp(_, timezone) = expected.data_type() else {
            return Err(schema_error());
        };
        if timestamp.timezone().filter(|value| !value.is_empty()) != timezone.as_deref() {
            return Err(schema_error());
        }
    }
    Ok(())
}

fn field_has_extra_layout(field: IpcField<'_>) -> bool {
    field.dictionary().is_some()
        || field
            .children()
            .is_some_and(|children| !children.is_empty())
        || field.custom_metadata().is_some_and(|data| !data.is_empty())
}

fn read_footer(file: &mut File, file_bytes: u64) -> Result<(u64, Vec<u8>)> {
    check_magic(file, file_bytes)?;
    let (footer_offset, footer_len) = footer_bounds(file, file_bytes)?;
    let mut data = vec![0; footer_len];
    file.seek(SeekFrom::Start(footer_offset))
        .map_err(read_error)?;
    file.read_exact(&mut data).map_err(read_error)?;
    Ok((footer_offset, data))
}

fn check_magic(file: &mut File, file_bytes: u64) -> Result<()> {
    if file_bytes < (PREFIX_BYTES + TRAILER_BYTES) as u64 {
        return Err(read_error("expected an Arrow IPC file header and footer"));
    }

    let mut header = [0; MAGIC.len()];
    file.read_exact(&mut header).map_err(read_error)?;
    if &header != MAGIC {
        return Err(read_error("expected an Arrow IPC file header (ARROW1)"));
    }
    Ok(())
}

fn footer_bounds(file: &mut File, file_bytes: u64) -> Result<(u64, usize)> {
    let mut trailer = [0; TRAILER_BYTES];
    let trailer_offset = file_bytes - TRAILER_BYTES as u64;
    file.seek(SeekFrom::Start(trailer_offset))
        .map_err(read_error)?;
    file.read_exact(&mut trailer).map_err(read_error)?;
    let footer_len = read_footer_length(trailer).map_err(read_error)?;
    if !(1..=MAX_FOOTER_BYTES).contains(&footer_len) {
        return Err(read_error(
            "Arrow IPC file footer exceeds the 8 MiB metadata limit",
        ));
    }
    let footer_offset = trailer_offset
        .checked_sub(footer_len as u64)
        .filter(|offset| *offset >= PREFIX_BYTES as u64)
        .ok_or_else(|| read_error("Arrow IPC file footer extends past the file header"))?;
    Ok((footer_offset, footer_len))
}

#[derive(Debug)]
pub(super) struct BatchBlock {
    offset: u64,
    metadata_len: usize,
    body_len: usize,
}

impl BatchBlock {
    fn admit(
        block: &Block,
        minimum_offset: u64,
        footer_offset: u64,
        options: &SourceOptions,
    ) -> Result<(Self, u64)> {
        let offset = u64::try_from(block.offset())
            .ok()
            .filter(|offset| *offset >= minimum_offset && offset.is_multiple_of(8))
            .ok_or_else(|| read_error("invalid Arrow IPC record offset or block ordering"))?;
        let metadata_len = usize::try_from(block.metaDataLength())
            .ok()
            .filter(|length| {
                (PREFIX_BYTES..=MAX_MESSAGE_METADATA_BYTES).contains(length)
                    && length.is_multiple_of(8)
            })
            .ok_or_else(|| read_error("invalid Arrow IPC record metadata length"))?;
        let body_len = usize::try_from(block.bodyLength())
            .ok()
            .filter(|length| *length <= options.max_bytes)
            .ok_or_else(|| {
                read_error("Arrow IPC record body exceeds max_batch_bytes or is invalid")
            })?;
        let end = offset
            .checked_add(metadata_len as u64 + body_len as u64)
            .filter(|end| *end <= footer_offset)
            .ok_or_else(|| read_error("Arrow IPC record extends into the footer"))?;
        Ok((
            Self {
                offset,
                metadata_len,
                body_len,
            },
            end,
        ))
    }

    pub(super) fn decode(
        self,
        file: &mut File,
        options: &SourceOptions,
        projection: Option<&[usize]>,
    ) -> Result<RecordBatch> {
        file.seek(SeekFrom::Start(self.offset))
            .map_err(read_error)?;
        let mut metadata = vec![0; self.metadata_len];
        file.read_exact(&mut metadata).map_err(read_error)?;
        let record = self.record_header(&metadata)?;
        self.validate_layout(record, options)?;

        let mut body = MutableBuffer::try_from_len_zeroed(self.body_len).map_err(read_error)?;
        file.read_exact(&mut body).map_err(read_error)?;
        let body: Buffer = body.into();
        RecordBatchDecoder::try_new(
            &body,
            record,
            Arc::clone(&options.schema),
            &HashMap::new(),
            &MetadataVersion::V5,
        )
        .and_then(|decoder| {
            // The admitted flat types have no alignment above eight bytes. Keep all selected
            // arrays on the same bounded IPC allocation and reject any misaligned buffers.
            decoder
                .with_projection(projection)
                .with_require_alignment(true)
                .read_record_batch()
        })
        .map_err(read_error)
    }

    fn validate_layout(&self, record: BatchHeader<'_>, options: &SourceOptions) -> Result<()> {
        usize::try_from(record.length())
            .ok()
            .filter(|rows| *rows <= options.max_rows)
            .ok_or_else(|| read_error("Arrow IPC record exceeds max_batch_rows or is invalid"))?;
        validate_nodes(record, &options.schema)?;
        validate_buffers(record, self.body_len, &options.schema)
    }

    fn record_header<'a>(&self, metadata: &'a [u8]) -> Result<BatchHeader<'a>> {
        let (prefix, header) = metadata.split_at(PREFIX_BYTES);
        let size = u32::from_le_bytes(prefix[4..].try_into().expect("four-byte metadata length"));
        if prefix[..4] != [0xff; 4] || size as usize != header.len() {
            return Err(read_error("invalid Arrow IPC V5 record message framing"));
        }
        let message = root_as_message(header).map_err(read_error)?;
        if message.version() != MetadataVersion::V5
            || usize::try_from(message.bodyLength()) != Ok(self.body_len)
        {
            return Err(read_error(
                "Arrow IPC record framing does not match its footer index",
            ));
        }
        let record = message
            .header_as_record_batch()
            .ok_or_else(|| read_error("Arrow IPC index does not reference a record batch"))?;
        if record.compression().is_some() {
            return Err(read_error(
                "Arrow IPC file requires uncompressed record bodies",
            ));
        }
        Ok(record)
    }
}

fn validate_nodes(record: BatchHeader<'_>, schema: &arrow::datatypes::Schema) -> Result<()> {
    let nodes = record
        .nodes()
        .filter(|nodes| nodes.len() == schema.fields().len())
        .ok_or_else(|| read_error("Arrow IPC record field count does not match its schema"))?;
    let rows = record.length();
    for (node, field) in nodes.iter().zip(schema.fields()) {
        let max_nulls = if field.is_nullable() { rows } else { 0 };
        if node.length() != rows || !(0..=max_nulls).contains(&node.null_count()) {
            return Err(read_error("invalid Arrow IPC field length or null count"));
        }
    }
    Ok(())
}

fn validate_buffers(
    record: BatchHeader<'_>,
    body_len: usize,
    schema: &arrow::datatypes::Schema,
) -> Result<()> {
    let expected: usize = schema
        .fields()
        .iter()
        .map(|field| match field.data_type() {
            DataType::Utf8 | DataType::LargeUtf8 => 3,
            _ => 2,
        })
        .sum();
    let buffers = record
        .buffers()
        .filter(|buffers| buffers.len() == expected)
        .ok_or_else(|| read_error("Arrow IPC record buffer count does not match its schema"))?;
    let mut previous_end = 0;
    for buffer in buffers {
        let offset = buffer.offset();
        let len = buffer.length();
        if offset < previous_end || offset % 8 != 0 || len < 0 {
            return Err(read_error(
                "invalid Arrow IPC record buffer range or alignment",
            ));
        }
        previous_end = offset
            .checked_add(len)
            .filter(|end| usize::try_from(*end).is_ok_and(|end| end <= body_len))
            .ok_or_else(|| read_error("Arrow IPC record buffer extends outside its body"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use arrow::array::{Int64Array, StringArray};
    use arrow::datatypes::{Field, Schema};
    use arrow::ipc::writer::FileWriter;

    use super::*;

    fn options() -> SourceOptions {
        SourceOptions {
            path: "fixture.arrow".into(),
            schema: Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("label", DataType::Utf8, true),
            ])),
            max_rows: 2,
            max_bytes: 512,
        }
    }

    fn populate(file: &mut File, options: &SourceOptions) {
        let mut writer = FileWriter::try_new(file, &options.schema).unwrap();
        writer
            .write(&RecordBatch::new_empty(Arc::clone(&options.schema)))
            .unwrap();
        let batch = RecordBatch::try_new(
            Arc::clone(&options.schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec![Some("one"), None])),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
    }

    #[test]
    fn bounded_framing_decodes_an_empty_then_a_projected_batch() {
        let options = options();
        let mut file = tempfile::tempfile().unwrap();
        populate(&mut file, &options);
        let bytes = file.metadata().unwrap().len();
        file.rewind().unwrap();
        let blocks = read_blocks(&mut file, bytes, &options).unwrap();
        let [empty, nonempty]: [BatchBlock; 2] = blocks.try_into().unwrap();
        let empty = empty.decode(&mut file, &options, Some(&[1])).unwrap();
        assert_eq!(empty.num_rows(), 0);
        assert_eq!(empty.schema().field(0).name(), "label");
        let projected = nonempty.decode(&mut file, &options, Some(&[1, 0])).unwrap();
        assert_eq!(projected.num_rows(), 2);
        assert_eq!(projected.schema().field(0).name(), "label");
        assert_eq!(projected.schema().field(1).name(), "id");
    }

    #[test]
    fn batch_block_admission_rejects_bad_extents_before_reading() {
        let options = options();
        for block in [
            Block::new(-8, 16, 8),
            Block::new(16, 0, 8),
            Block::new(16, 16, 513),
            Block::new(16, 16, -1),
            Block::new(64, 16, 8),
        ] {
            assert!(BatchBlock::admit(&block, 8, 64, &options).is_err());
        }
    }

    #[test]
    fn unselected_columns_cannot_bypass_physical_batch_bounds() {
        let mut options = options();
        let mut file = tempfile::tempfile().unwrap();
        populate(&mut file, &options);
        let bytes = file.metadata().unwrap().len();

        file.rewind().unwrap();
        let mut blocks = read_blocks(&mut file, bytes, &options).unwrap();
        options.max_rows = 1;
        let error = blocks
            .pop()
            .unwrap()
            .decode(&mut file, &options, Some(&[0]))
            .unwrap_err();
        assert!(error.to_string().contains("max_batch_rows"));

        file.rewind().unwrap();
        options.max_bytes = 2;
        let error = read_blocks(&mut file, bytes, &options).unwrap_err();
        assert!(error.to_string().contains("max_batch_bytes"));
    }
}
