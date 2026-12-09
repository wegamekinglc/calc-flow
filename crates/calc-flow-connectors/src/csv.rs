//! The CSV format codec.
//!
//! Decoding accepts an optional explicit schema; without one the header
//! row drives schema inference. Every expansion is bounded by the decode
//! row and byte limits before a batch is returned, and an explicit schema
//! that disagrees with the payload fails closed before any row is
//! emitted.

use std::io::Cursor;

use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use arrow_csv::reader::Format as CsvFormat;
use arrow_csv::{ReaderBuilder, WriterBuilder};
use calc_flow::{
    ArrowFieldSpec, Batch, DecodeBounds, FormatDecoder, FormatEncoder, FormatIdentity, Result,
};

use crate::arrow_schema::{bounded_table_batch, codec_error, schema_from_spec};

/// The CSV codec identity.
pub const IDENTITY: &str = "csv";

/// The codec implementation version.
pub const IDENTITY_VERSION: &str = "1";

/// Builds the CSV codec identity.
///
/// # Errors
///
/// Returns [`calc_flow::CalcFlowError::InvalidArgument`] when the version is empty.
pub fn identity(version: &str) -> Result<FormatIdentity> {
    FormatIdentity::new(IDENTITY, version)
}

/// The CSV codec.
#[derive(Clone, Debug)]
pub struct CsvCodec {
    identity: FormatIdentity,
    header: bool,
}

impl CsvCodec {
    /// Creates a codec; `header` selects whether the first record names
    /// the columns.
    ///
    /// # Errors
    ///
    /// Returns [`calc_flow::CalcFlowError::InvalidArgument`] when `version` is empty.
    pub fn new(version: &str, header: bool) -> Result<Self> {
        Ok(Self {
            identity: identity(version)?,
            header,
        })
    }

    fn resolve_schema(&self, bytes: &[u8], schema: &[ArrowFieldSpec]) -> Result<SchemaRef> {
        if schema.is_empty() {
            return self.infer_schema(bytes, None);
        }
        let expected = schema_from_spec(schema)?;
        if self.header {
            // A zero-row sample reads the header without inferring data types.
            let header = self.infer_schema(bytes, Some(0))?;
            let fields_agree = expected.fields().len() == header.fields().len()
                && expected
                    .fields()
                    .iter()
                    .zip(header.fields())
                    .all(|(left, right)| left.name() == right.name());
            if !fields_agree {
                return Err(codec_error(
                    &self.identity,
                    "decode",
                    "payload columns do not match the explicit schema",
                ));
            }
        }
        // Arrow checks UTF-8 after removing CSV delimiters from decoded records.
        std::str::from_utf8(bytes)
            .map_err(|_| codec_error(&self.identity, "decode", "payload is not valid UTF-8"))?;
        Ok(expected)
    }

    fn infer_schema(&self, bytes: &[u8], max_records: Option<usize>) -> Result<SchemaRef> {
        let format = CsvFormat::default().with_header(self.header);
        let (inferred, _) = format
            .infer_schema(bytes, max_records)
            .map_err(|error| codec_error(&self.identity, "decode", &error.to_string()))?;
        Ok(SchemaRef::from(inferred))
    }

    pub(crate) fn decode_records(
        &self,
        bytes: &[u8],
        bounds: &DecodeBounds,
        schema: &[ArrowFieldSpec],
    ) -> Result<Vec<RecordBatch>> {
        let arrow_schema = self.resolve_schema(bytes, schema)?;
        let batch_rows = usize::try_from(bounds.max_rows).unwrap_or(usize::MAX);
        let mut reader = ReaderBuilder::new(arrow_schema)
            .with_header(self.header)
            .with_batch_size(batch_rows.max(1))
            .build(Cursor::new(bytes))
            .map_err(|error| codec_error(&self.identity, "decode", &error.to_string()))?;
        let mut batches = Vec::new();
        while let Some(batch) = reader
            .next()
            .transpose()
            .map_err(|error| codec_error(&self.identity, "decode", &error.to_string()))?
        {
            batches.push(batch);
        }
        Ok(batches)
    }
}

impl FormatDecoder for CsvCodec {
    fn identity(&self) -> FormatIdentity {
        self.identity.clone()
    }

    fn decode(
        &self,
        bytes: &[u8],
        bounds: &DecodeBounds,
        schema: &[ArrowFieldSpec],
    ) -> Result<Batch> {
        let batches = self.decode_records(bytes, bounds, schema)?;
        bounded_table_batch(&self.identity, batches, bounds, IDENTITY, 0)
    }
}

impl FormatEncoder for CsvCodec {
    fn identity(&self) -> FormatIdentity {
        self.identity.clone()
    }

    fn encode(&self, batch: &Batch) -> Result<Vec<u8>> {
        let payload = batch
            .table_payload()
            .map_err(|_| codec_error(&self.identity, "encode", "CSV encodes table batches only"))?;
        let mut writer = WriterBuilder::new().build(Vec::<u8>::new());
        for record in payload.batches() {
            writer
                .write(record)
                .map_err(|error| codec_error(&self.identity, "encode", &error.to_string()))?;
        }
        Ok(writer.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use arrow::array::{Int64Array, StringArray};

    use super::*;

    #[test]
    fn explicit_header_mismatch_precedes_malformed_data_rows() {
        let codec = CsvCodec::new("1", true).unwrap();
        let schema = [ArrowFieldSpec {
            name: "expected".into(),
            data_type: "int64".into(),
            nullable: true,
        }];
        let error = codec
            .decode(
                b"other\n1,2\n",
                &DecodeBounds::new(10, 1024).unwrap(),
                &schema,
            )
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("payload columns do not match the explicit schema"),
            "{error}"
        );
    }

    #[test]
    fn explicit_csv_preserves_quoted_headers_and_positional_fields() {
        let schema = [
            ArrowFieldSpec {
                name: "label,column".into(),
                data_type: "string".into(),
                nullable: false,
            },
            ArrowFieldSpec {
                name: "value".into(),
                data_type: "int64".into(),
                nullable: true,
            },
        ];
        let inputs: [(bool, &[u8]); 2] = [
            (
                true,
                b"\xef\xbb\xbf\"label,column\",value\r\n\"a,b\",-1\r\nc,\r\n",
            ),
            (false, b"\"a,b\",-1\r\nc,\r\n"),
        ];
        for (header, bytes) in inputs {
            let batch = CsvCodec::new("1", header)
                .unwrap()
                .decode(bytes, &DecodeBounds::new(10, 4096).unwrap(), &schema)
                .unwrap();
            let record = &batch.table_payload().unwrap().batches()[0];
            assert_eq!(record.schema(), schema_from_spec(&schema).unwrap());
            assert_eq!(
                record
                    .column(0)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap(),
                &StringArray::from(vec!["a,b", "c"])
            );
            assert_eq!(
                record
                    .column(1)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap(),
                &Int64Array::from(vec![Some(-1), None])
            );
        }
    }

    #[test]
    fn explicit_csv_rejects_invalid_utf8() {
        let schema = [ArrowFieldSpec {
            name: "value".into(),
            data_type: "string".into(),
            nullable: true,
        }];
        let bounds = DecodeBounds::new(10, 4096).unwrap();
        for (header, bytes) in [(true, &b"value\n\xff\n"[..]), (false, &b"\xff\n"[..])] {
            let error = CsvCodec::new("1", header)
                .unwrap()
                .decode(bytes, &bounds, &schema)
                .unwrap_err();
            assert!(
                error.to_string().contains("payload is not valid UTF-8"),
                "{error}"
            );
        }
    }
}
