//! The Parquet format codec (feature `file`).
//!
//! Decoding reads the file's row groups as Arrow record batches, enforces
//! the row and byte limits per decode expansion — including one row group
//! whose row count exceeds the limit — and compares an explicit schema
//! against the file's stored Arrow schema before any row is emitted.

use std::io::{BufWriter, Write};

use arrow::record_batch::RecordBatch;
use bytes::Bytes;
use calc_flow::{
    ArrowFieldSpec, Batch, DecodeBounds, FormatDecoder, FormatEncoder, FormatIdentity, Result,
};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

use crate::arrow_schema::{bounded_table_batch, codec_error, schema_from_spec};

/// The Parquet codec identity.
pub const IDENTITY: &str = "parquet";

/// The codec implementation version.
pub const IDENTITY_VERSION: &str = "1";

/// Builds the Parquet codec identity.
///
/// # Errors
///
/// Returns [`calc_flow::CalcFlowError::InvalidArgument`] when the version is empty.
pub fn identity(version: &str) -> Result<FormatIdentity> {
    FormatIdentity::new(IDENTITY, version)
}

/// The Parquet codec.
#[derive(Clone, Debug)]
pub struct ParquetCodec {
    identity: FormatIdentity,
}

impl ParquetCodec {
    /// Creates the codec.
    ///
    /// # Errors
    ///
    /// Returns [`calc_flow::CalcFlowError::InvalidArgument`] when `version` is empty.
    pub fn new(version: &str) -> Result<Self> {
        Ok(Self {
            identity: identity(version)?,
        })
    }

    pub(crate) fn decode_records(
        &self,
        bytes: &[u8],
        bounds: &DecodeBounds,
        schema: &[ArrowFieldSpec],
    ) -> Result<Vec<RecordBatch>> {
        self.decode_records_bytes(Bytes::copy_from_slice(bytes), bounds, schema)
    }

    pub(crate) fn decode_records_bytes(
        &self,
        bytes: Bytes,
        bounds: &DecodeBounds,
        schema: &[ArrowFieldSpec],
    ) -> Result<Vec<RecordBatch>> {
        let builder = ParquetRecordBatchReaderBuilder::try_new(bytes)
            .map_err(|error| codec_error(&self.identity, "decode", &error.to_string()))?;
        verify_stored_schema(&self.identity, builder.schema(), schema)?;
        verify_row_groups(&self.identity, builder.metadata(), bounds)?;
        let batch_rows = usize::try_from(bounds.max_rows).unwrap_or(usize::MAX);
        let reader = builder
            .with_batch_size(batch_rows.max(1))
            .build()
            .map_err(|error| codec_error(&self.identity, "decode", &error.to_string()))?;
        reader
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|error| codec_error(&self.identity, "decode", &error.to_string()))
    }

    pub(crate) fn encode_to_writer<W: Write + Send>(
        &self,
        batch: &Batch,
        destination: W,
    ) -> Result<W> {
        let payload = batch.table_payload().map_err(|_| {
            codec_error(
                &self.identity,
                "encode",
                "Parquet encodes table batches only",
            )
        })?;
        let properties = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build();
        let buffered = BufWriter::with_capacity(256 * 1024, destination);
        let mut writer = ArrowWriter::try_new(buffered, payload.schema().clone(), Some(properties))
            .map_err(|error| codec_error(&self.identity, "encode", &error.to_string()))?;
        for record in payload.batches() {
            writer
                .write(record)
                .map_err(|error| codec_error(&self.identity, "encode", &error.to_string()))?;
        }
        let buffered = writer
            .into_inner()
            .map_err(|error| codec_error(&self.identity, "encode", &error.to_string()))?;
        buffered
            .into_inner()
            .map_err(|error| codec_error(&self.identity, "encode", &error.into_error().to_string()))
    }
}

impl FormatDecoder for ParquetCodec {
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

/// Compares the file's stored Arrow schema with an explicit expectation.
///
/// Unlike the text codecs — where the explicit schema drives parsing —
/// a Parquet file is already typed, so both the column names and the
/// data types must agree.
pub(crate) fn verify_stored_schema(
    identity: &FormatIdentity,
    stored: &arrow::datatypes::SchemaRef,
    schema: &[ArrowFieldSpec],
) -> Result<()> {
    if schema.is_empty() {
        return Ok(());
    }
    let expected = schema_from_spec(schema)?;
    let mismatched = expected.fields().len() != stored.fields().len()
        || expected
            .fields()
            .iter()
            .zip(stored.fields())
            .any(|(left, right)| {
                left.name() != right.name() || left.data_type() != right.data_type()
            });
    if mismatched {
        return Err(codec_error(
            identity,
            "decode",
            "stored schema does not match the explicit schema",
        ));
    }
    Ok(())
}

/// Rejects any single row group whose row count exceeds the bound.
fn verify_row_groups(
    identity: &FormatIdentity,
    metadata: &parquet::file::metadata::ParquetMetaData,
    bounds: &DecodeBounds,
) -> Result<()> {
    for (index, row_group) in metadata.row_groups().iter().enumerate() {
        let rows = u64::try_from(row_group.num_rows()).unwrap_or(u64::MAX);
        if rows > bounds.max_rows {
            return Err(codec_error(
                identity,
                "decode",
                &format!(
                    "row group {index} carries {rows} rows above the {} row limit",
                    bounds.max_rows
                ),
            ));
        }
    }
    Ok(())
}

impl FormatEncoder for ParquetCodec {
    fn identity(&self) -> FormatIdentity {
        self.identity.clone()
    }

    fn encode(&self, batch: &Batch) -> Result<Vec<u8>> {
        self.encode_to_writer(batch, Vec::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Float64Array, Int64Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use calc_flow::BatchMetadata;
    use std::sync::Arc;

    #[test]
    fn p9_s34_snappy_compression_shrinks_and_roundtrips() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("sym", DataType::Utf8, false),
            Field::new("px", DataType::Float64, false),
        ]));
        let n = 4096_u32;
        let ids: Vec<i64> = (0..i64::from(n)).collect();
        let syms: Vec<&str> = (0..n)
            .map(|i| if i % 2 == 0 { "AAPL" } else { "MSFT" })
            .collect();
        let pxs: Vec<f64> = (0..n).map(|i| 100.0 + f64::from(i % 10)).collect();
        let record = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(StringArray::from(syms)),
                Arc::new(Float64Array::from(pxs)),
            ],
        )
        .unwrap();
        let raw_bytes = record.get_array_memory_size();
        let batch = Batch::table(vec![record.clone()], BatchMetadata::default()).unwrap();
        let codec = ParquetCodec::new(IDENTITY_VERSION).unwrap();
        let encoded = codec.encode(&batch).unwrap();
        assert!(
            encoded.len() < raw_bytes / 2,
            "Snappy Parquet ({} B) should be <50% of raw memory ({} B)",
            encoded.len(),
            raw_bytes
        );
        let bounds = DecodeBounds::new(10_000, 16 * 1024 * 1024).unwrap();
        let decoded = codec.decode(&encoded, &bounds, &[]).unwrap();
        let out = &decoded.table_payload().unwrap().batches()[0];
        assert_eq!(out, &record);
    }
}
