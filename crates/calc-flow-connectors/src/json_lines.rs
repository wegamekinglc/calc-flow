//! The newline-delimited JSON format codec.
//!
//! Each payload line is one JSON object. Decoding accepts an optional
//! explicit schema; without one the payload infers its schema. Expansion
//! is bounded by the decode row and byte limits before a batch is
//! returned, and an explicit schema that disagrees with the payload fails
//! closed.

use std::io::Cursor;
#[cfg(all(feature = "websocket", target_os = "linux"))]
use std::io::Write;

use arrow::datatypes::{Schema, SchemaRef};
use arrow_json::reader::infer_json_schema_from_iterator;
use arrow_json::{ReaderBuilder, WriterBuilder, writer::LineDelimited};
use calc_flow::{
    ArrowFieldSpec, Batch, DecodeBounds, FormatDecoder, FormatEncoder, FormatIdentity, Result,
};
use serde_json::Deserializer;

use crate::arrow_schema::{bounded_table_batch, codec_error, schema_from_spec};
#[cfg(feature = "fixed-json")]
use crate::fixed_json::FastNdjsonDecoder;

/// The newline JSON codec identity.
pub const IDENTITY: &str = "json";

/// The codec implementation version.
pub const IDENTITY_VERSION: &str = "1";

/// Builds the newline JSON codec identity.
///
/// # Errors
///
/// Returns [`calc_flow::CalcFlowError::InvalidArgument`] when the version is empty.
pub fn identity(version: &str) -> Result<FormatIdentity> {
    FormatIdentity::new(IDENTITY, version)
}

/// The newline-delimited JSON codec.
#[derive(Clone, Debug)]
pub struct JsonLinesCodec {
    identity: FormatIdentity,
}

impl JsonLinesCodec {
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

    fn resolve_schema(&self, bytes: &[u8], schema: &[ArrowFieldSpec]) -> Result<SchemaRef> {
        let values = Deserializer::from_slice(bytes)
            .into_iter::<serde_json::Value>()
            .map(|result| {
                result.map_err(|error| arrow::error::ArrowError::ParseError(error.to_string()))
            });
        let inferred = infer_json_schema_from_iterator(values)
            .map_err(|error| codec_error(&self.identity, "decode", &error.to_string()))?;
        if schema.is_empty() {
            let mut fields = inferred.fields().iter().cloned().collect::<Vec<_>>();
            fields.sort_unstable_by(|left, right| left.name().cmp(right.name()));
            return Ok(SchemaRef::from(Schema::new_with_metadata(
                fields,
                inferred.metadata().clone(),
            )));
        }
        let expected = schema_from_spec(schema)?;
        let expected_names = expected
            .fields()
            .iter()
            .map(|field| field.name())
            .collect::<std::collections::BTreeSet<_>>();
        let inferred_names = inferred
            .fields()
            .iter()
            .map(|field| field.name())
            .collect::<std::collections::BTreeSet<_>>();
        let fields_agree = expected_names == inferred_names;
        if !fields_agree {
            return Err(codec_error(
                &self.identity,
                "decode",
                "payload fields do not match the explicit schema",
            ));
        }
        Ok(expected)
    }
}

impl JsonLinesCodec {
    #[cfg(feature = "clickhouse")]
    pub(crate) fn decode_with_cached_schema(
        &self,
        bytes: &[u8],
        bounds: &DecodeBounds,
        arrow_schema: SchemaRef,
    ) -> Result<Batch> {
        self.decode_with_schema(bytes, bounds, arrow_schema)
    }

    fn decode_with_schema(
        &self,
        bytes: &[u8],
        bounds: &DecodeBounds,
        arrow_schema: SchemaRef,
    ) -> Result<Batch> {
        let batch_rows = usize::try_from(bounds.max_rows).unwrap_or(usize::MAX);
        let mut reader = ReaderBuilder::new(arrow_schema)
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
        bounded_table_batch(&self.identity, batches, bounds, IDENTITY, 0)
    }
}

impl FormatDecoder for JsonLinesCodec {
    fn identity(&self) -> FormatIdentity {
        self.identity.clone()
    }

    fn decode(
        &self,
        bytes: &[u8],
        bounds: &DecodeBounds,
        schema: &[ArrowFieldSpec],
    ) -> Result<Batch> {
        #[cfg(feature = "fixed-json")]
        if !schema.is_empty()
            && let Some(batch) = self.try_decode_explicit_fast(bytes, bounds, schema)?
        {
            return Ok(batch);
        }
        let arrow_schema = self.resolve_schema(bytes, schema)?;
        self.decode_with_schema(bytes, bounds, arrow_schema)
    }
}

#[cfg(feature = "fixed-json")]
impl JsonLinesCodec {
    fn try_decode_explicit_fast(
        &self,
        bytes: &[u8],
        bounds: &DecodeBounds,
        schema: &[ArrowFieldSpec],
    ) -> Result<Option<Batch>> {
        let expected = schema_from_spec(schema)?;
        if expected.fields().iter().any(|field| field.is_nullable()) {
            return Ok(None);
        }
        let max_rows = usize::try_from(bounds.max_rows).unwrap_or(usize::MAX);
        let Some(mut fast) = FastNdjsonDecoder::new(&expected, max_rows) else {
            return Ok(None);
        };
        let Some(batches) = decode_fast_lines(&mut fast, bytes, max_rows) else {
            return Ok(None);
        };
        Ok(Some(bounded_table_batch(
            &self.identity,
            batches,
            bounds,
            IDENTITY,
            0,
        )?))
    }
}

#[cfg(feature = "fixed-json")]
fn is_blank_json_line(line: &[u8]) -> bool {
    line.iter().all(|b| matches!(b, b' ' | b'\t' | b'\r'))
}

#[cfg(feature = "fixed-json")]
fn decode_fast_lines(
    fast: &mut FastNdjsonDecoder,
    bytes: &[u8],
    max_rows: usize,
) -> Option<Vec<arrow::record_batch::RecordBatch>> {
    let mut batches = Vec::new();
    let mut total_rows = 0usize;
    for line in bytes.split(|&b| b == b'\n') {
        if is_blank_json_line(line) {
            continue;
        }
        total_rows += 1;
        if total_rows > max_rows || !fast.push_single_object(line) {
            return None;
        }
        if total_rows.is_multiple_of(65_536) {
            batches.extend(fast.flush());
        }
    }
    if total_rows == 0 {
        return None;
    }
    batches.extend(fast.flush());
    Some(batches)
}

impl FormatEncoder for JsonLinesCodec {
    fn identity(&self) -> FormatIdentity {
        self.identity.clone()
    }

    fn encode(&self, batch: &Batch) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.encode_into(batch, &mut out, false)?;
        Ok(out)
    }
}

impl JsonLinesCodec {
    /// Encodes `batch` into an existing byte buffer, reusing its capacity
    /// across batches on streaming sinks.
    pub(crate) fn encode_into(
        &self,
        batch: &Batch,
        out: &mut Vec<u8>,
        explicit_nulls: bool,
    ) -> Result<()> {
        let payload = batch.table_payload().map_err(|_| {
            codec_error(
                &self.identity,
                "encode",
                "newline JSON encodes table batches only",
            )
        })?;
        let mut writer = WriterBuilder::new()
            .with_explicit_nulls(explicit_nulls)
            .build::<_, LineDelimited>(out);
        for record in payload.batches() {
            writer
                .write(record)
                .map_err(|error| codec_error(&self.identity, "encode", &error.to_string()))?;
        }
        Ok(())
    }

    #[cfg(all(feature = "websocket", target_os = "linux"))]
    pub(crate) fn write<W: Write>(
        &self,
        batch: &Batch,
        destination: W,
        explicit_nulls: bool,
    ) -> Result<W> {
        let payload = batch.table_payload().map_err(|_| {
            codec_error(
                &self.identity,
                "encode",
                "newline JSON encodes table batches only",
            )
        })?;
        let mut writer = WriterBuilder::new()
            .with_explicit_nulls(explicit_nulls)
            .build::<_, LineDelimited>(destination);
        for record in payload.batches() {
            writer
                .write(record)
                .map_err(|error| codec_error(&self.identity, "encode", &error.to_string()))?;
        }
        Ok(writer.into_inner())
    }
}

#[cfg(all(test, feature = "fixed-json"))]
mod tests {
    use super::*;

    fn explicit_specs(nullable: bool) -> Vec<ArrowFieldSpec> {
        vec![
            ArrowFieldSpec {
                name: "id".into(),
                data_type: "int64".into(),
                nullable,
            },
            ArrowFieldSpec {
                name: "sym".into(),
                data_type: "string".into(),
                nullable,
            },
        ]
    }

    #[test]
    fn explicit_fast_path_preserves_declared_columns_for_reordered_keys() {
        let codec = JsonLinesCodec::new("1").unwrap();
        let bounds = DecodeBounds::new(2, 65_536).unwrap();
        let schema = explicit_specs(false);
        let payload = br#"{"sym":"A","id":7}
{"id":8,"sym":"B"}"#;
        let fast = codec
            .try_decode_explicit_fast(payload, &bounds, &schema)
            .unwrap()
            .expect("flat non-nullable fields should use the fast decoder");
        let arrow = codec
            .decode_with_schema(payload, &bounds, schema_from_spec(&schema).unwrap())
            .unwrap();
        assert_eq!(
            fast.table_payload().unwrap().batches(),
            arrow.table_payload().unwrap().batches()
        );
    }

    #[test]
    fn explicit_fast_path_decodes_non_nullable_and_falls_back_cleanly() {
        let codec = JsonLinesCodec::new("1").unwrap();
        let bounds = DecodeBounds {
            max_rows: 10,
            max_bytes: 65_536,
        };
        let payload = b"{\"id\":1,\"sym\":\"A\"}\n\n{\"id\":2,\"sym\":\"B\"}\n";
        let fast = codec
            .decode(payload, &bounds, &explicit_specs(false))
            .unwrap();
        let nullable = codec
            .decode(payload, &bounds, &explicit_specs(true))
            .unwrap();
        assert_eq!(fast.num_rows(), 2);
        assert_eq!(nullable.num_rows(), 2);

        // Escaped key falls back cleanly to standard decoder.
        let escaped = b"{\"\\u0069d\":7,\"sym\":\"C\"}\n";
        assert_eq!(
            codec
                .decode(escaped, &bounds, &explicit_specs(false))
                .unwrap()
                .num_rows(),
            1
        );

        // Row limit and blank-only payloads fall back to standard validation.
        let tight = DecodeBounds {
            max_rows: 1,
            max_bytes: 65_536,
        };
        assert!(
            codec
                .decode(payload, &tight, &explicit_specs(false))
                .is_err()
        );
        assert!(
            codec
                .decode(b"   \n\t\r\n", &bounds, &explicit_specs(false))
                .is_err()
        );
    }
}
