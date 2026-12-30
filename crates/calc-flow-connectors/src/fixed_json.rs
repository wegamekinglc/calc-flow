//! Bounded NDJSON decoding for a prepared exact Arrow schema.

#[cfg(any(
    feature = "kafka",
    feature = "http",
    feature = "websocket",
    feature = "jetstream"
))]
use std::fmt;

#[cfg(feature = "kafka")]
use arrow::array::new_empty_array;
use arrow::{datatypes::SchemaRef, record_batch::RecordBatch};
#[cfg(any(feature = "kafka", feature = "jetstream"))]
use arrow_json::reader::Decoder;
#[cfg(any(
    feature = "kafka",
    feature = "http",
    feature = "websocket",
    feature = "jetstream"
))]
use {
    arrow::datatypes::DataType,
    arrow_json::ReaderBuilder,
    serde::de::{DeserializeSeed, MapAccess, Visitor},
    serde_json::value::RawValue,
};

mod fast;

#[cfg(any(
    feature = "kafka",
    feature = "http",
    feature = "websocket",
    feature = "jetstream"
))]
pub(crate) fn decode(
    payload: &[u8],
    schema: &SchemaRef,
    max_rows: usize,
    max_bytes: usize,
) -> Result<RecordBatch, &'static str> {
    match fast::decode_single(payload, schema, max_rows, max_bytes) {
        Ok(record) => return Ok(record),
        Err(fast::FastError::RowLimit) => {
            return Err("decoded frame exceeds batch row or byte limits");
        }
        Err(fast::FastError::Invalid(message)) => return Err(message),
        Err(fast::FastError::Fallback) => {}
    }
    decode_arrow_fallback(payload, schema, max_rows, max_bytes)
}

#[cfg(any(
    feature = "kafka",
    feature = "http",
    feature = "websocket",
    feature = "jetstream"
))]
fn decode_arrow_fallback(
    payload: &[u8],
    schema: &SchemaRef,
    max_rows: usize,
    max_bytes: usize,
) -> Result<RecordBatch, &'static str> {
    // Parse at most one row beyond the configured limit to detect overflow.
    let size = max_rows.min(payload.len()).saturating_add(1);
    let record = ReaderBuilder::new(schema.clone())
        .with_strict_mode(true)
        .with_batch_size(size)
        .build(std::io::Cursor::new(payload))
        .and_then(|mut reader| reader.next().transpose())
        .map_err(|_| "NDJSON does not conform to the declared schema")?
        .ok_or("NDJSON frame must contain a record")?;
    if record.num_rows() > max_rows || record.get_array_memory_size() > max_bytes {
        return Err("decoded frame exceeds batch row or byte limits");
    }
    validate_json(payload, schema)?;
    Ok(record)
}

#[cfg(any(
    feature = "kafka",
    feature = "http",
    feature = "websocket",
    feature = "jetstream"
))]
pub(crate) fn validate_json(payload: &[u8], schema: &SchemaRef) -> Result<usize, &'static str> {
    if schema
        .fields()
        .iter()
        .any(|field| field.data_type().is_integer())
        && may_need_integer_validation(payload)
    {
        return validate_integer_tokens(payload, schema);
    }

    // Arrow's strict mode checks the schema, but accepts some invalid JSON
    // syntax such as missing and trailing commas. Check syntax without a DOM.
    serde_json::Deserializer::from_slice(payload)
        .into_iter::<&RawValue>()
        .try_fold(0, |count, row| {
            row.map(|_| count + 1).map_err(|_| "invalid NDJSON")
        })
}

#[cfg(any(
    feature = "kafka",
    feature = "http",
    feature = "websocket",
    feature = "jetstream"
))]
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

#[cfg(any(
    feature = "kafka",
    feature = "http",
    feature = "websocket",
    feature = "jetstream"
))]
struct IntegerRowSeed<'a> {
    schema: &'a SchemaRef,
}

#[cfg(any(
    feature = "kafka",
    feature = "http",
    feature = "websocket",
    feature = "jetstream"
))]
impl<'de> DeserializeSeed<'de> for IntegerRowSeed<'_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_map(IntegerRowVisitor {
            schema: self.schema,
        })
    }
}

#[cfg(any(
    feature = "kafka",
    feature = "http",
    feature = "websocket",
    feature = "jetstream"
))]
struct IntegerRowVisitor<'a> {
    schema: &'a SchemaRef,
}

#[cfg(any(
    feature = "kafka",
    feature = "http",
    feature = "websocket",
    feature = "jetstream"
))]
impl<'de> Visitor<'de> for IntegerRowVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON object row")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        while let Some((key, value)) = map.next_entry::<&str, &RawValue>()? {
            if let Ok(idx) = self.schema.index_of(key) {
                let dt = self.schema.field(idx).data_type();
                if dt.is_integer() && !integer_token_fits(value.get(), dt) {
                    return Err(serde::de::Error::custom(
                        "expected a JSON integer in the declared range",
                    ));
                }
            }
        }
        Ok(())
    }
}

#[cfg(any(
    feature = "kafka",
    feature = "http",
    feature = "websocket",
    feature = "jetstream"
))]
fn validate_integer_tokens(payload: &[u8], schema: &SchemaRef) -> Result<usize, &'static str> {
    let mut count = 0_usize;
    for row in serde_json::Deserializer::from_slice(payload).into_iter::<&RawValue>() {
        let raw = row.map_err(|_| "invalid NDJSON")?;
        let mut row_de = serde_json::Deserializer::from_str(raw.get());
        IntegerRowSeed { schema }
            .deserialize(&mut row_de)
            .map_err(|_| "invalid NDJSON")?;
        count += 1;
    }
    Ok(count)
}

#[cfg(any(
    feature = "kafka",
    feature = "http",
    feature = "websocket",
    feature = "jetstream"
))]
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

// The ready path can speculatively combine flat scalar columns when the old
// per-message charges are provably within the admission budgets.
#[cfg(feature = "kafka")]
pub(crate) struct GroupLayout {
    overhead: usize,
    row_width: usize,
    bitmaps: usize,
    has_strings: bool,
}

#[cfg(feature = "kafka")]
impl GroupLayout {
    pub(crate) fn new(schema: &SchemaRef) -> Option<Self> {
        let mut layout = Self {
            overhead: 0,
            row_width: 0,
            bitmaps: 0,
            has_strings: false,
        };
        for field in schema.fields() {
            let data_type = field.data_type();
            // Arrow's scalar JSON builders allocate the value, string offset,
            // and validity buffers to the requested sizes rounded to 64 bytes.
            let (width, extra, buffers) = match data_type {
                DataType::Boolean => {
                    layout.bitmaps += 1;
                    (0, 0, 1)
                }
                DataType::Utf8 | DataType::LargeUtf8 => {
                    layout.has_strings = true;
                    let offset_width = if *data_type == DataType::Utf8 { 4 } else { 8 };
                    (offset_width, offset_width, 2)
                }
                _ => (data_type.primitive_width()?, 0, 1),
            };
            let empty_bytes = new_empty_array(data_type).get_array_memory_size();
            layout.overhead += empty_bytes + extra + 64 * (buffers + 1);
            layout.row_width += width;
            layout.bitmaps += 1;
        }
        Some(layout)
    }

    pub(crate) fn byte_upper_bound(&self, rows: usize, payload_bytes: usize) -> Option<usize> {
        // With primitive coercion disabled, decoded UTF-8 values are no larger
        // in total than the original JSON text. Arrow's offset and validity
        // buffers also cover the logical ingress charge of the record.
        let strings = if self.has_strings { payload_bytes } else { 0 };
        self.overhead
            .checked_add(self.row_width.checked_mul(rows)?)?
            .checked_add(self.bitmaps.checked_mul(rows.div_ceil(8))?)?
            .checked_add(strings)
    }
}

#[cfg(any(feature = "kafka", feature = "jetstream"))]
pub(crate) enum FixedGroupDecoder {
    Fast(fast::FastGroupDecoder),
    Arrow(Decoder),
}

#[cfg(any(feature = "kafka", feature = "jetstream"))]
impl FixedGroupDecoder {
    pub(crate) fn new(schema: &SchemaRef, max_rows: usize) -> Option<Self> {
        if let Some(fast) = fast::FastGroupDecoder::new(schema, max_rows) {
            return Some(Self::Fast(fast));
        }
        group_decoder(schema, max_rows).map(Self::Arrow)
    }

    #[cfg(feature = "kafka")]
    pub(crate) fn new_projected(
        schema: &SchemaRef,
        projection: &[usize],
        max_rows: usize,
    ) -> Option<Self> {
        fast::FastGroupDecoder::new_projected(schema, projection, max_rows).map(Self::Fast)
    }

    #[cfg(feature = "kafka")]
    pub(crate) fn rows(&self) -> usize {
        match self {
            Self::Fast(fast) => fast.rows(),
            Self::Arrow(decoder) => decoder.len(),
        }
    }

    pub(crate) fn push_payload(
        &mut self,
        payload: &[u8],
        schema: &SchemaRef,
        max_rows_remaining: usize,
    ) -> Option<usize> {
        match self {
            Self::Fast(fast) => fast.push_payload(payload, max_rows_remaining).ok(),
            Self::Arrow(decoder) => {
                let rows = validate_json(payload, schema).ok()?;
                if rows == 0 || rows > max_rows_remaining {
                    return None;
                }
                let expected_rows = decoder.len() + rows;
                (decoder.decode(payload).ok()? == payload.len()
                    && !decoder.has_partial_record()
                    && decoder.len() == expected_rows)
                    .then_some(rows)
            }
        }
    }

    pub(crate) fn flush(&mut self) -> Option<RecordBatch> {
        match self {
            Self::Fast(fast) => fast.flush(),
            Self::Arrow(decoder) => decoder.flush().ok().flatten(),
        }
    }
}

pub(crate) struct FastNdjsonDecoder(fast::FastGroupDecoder);

impl FastNdjsonDecoder {
    pub(crate) fn new(schema: &SchemaRef, batch_rows: usize) -> Option<Self> {
        fast::FastGroupDecoder::new(schema, batch_rows).map(Self)
    }

    #[cfg(feature = "file")]
    pub(crate) fn new_projected(
        schema: &SchemaRef,
        projected: &SchemaRef,
        projection: &[usize],
        batch_rows: usize,
    ) -> Option<Self> {
        let inner = if projection.is_empty() {
            fast::FastGroupDecoder::new_count_only(schema, projected)?
        } else {
            fast::FastGroupDecoder::new_projected(schema, projection, batch_rows)?
        };
        Some(Self(inner))
    }

    pub(crate) fn push_single_object(&mut self, line: &[u8]) -> bool {
        self.0.push_single_object(line).is_ok()
    }

    #[cfg(feature = "file")]
    pub(crate) fn discard_partial(&mut self) {
        self.0.discard_partial();
    }

    pub(crate) fn flush(&mut self) -> Option<RecordBatch> {
        self.0.flush()
    }
}

#[cfg(any(feature = "kafka", feature = "jetstream"))]
pub(crate) fn group_decoder(schema: &SchemaRef, max_rows: usize) -> Option<Decoder> {
    // One extra row lets the tape consume trailing whitespace at the cap.
    ReaderBuilder::new(schema.clone())
        .with_strict_mode(true)
        .with_batch_size(max_rows.saturating_add(1))
        .build_decoder()
        .ok()
}

#[cfg(all(
    test,
    any(
        feature = "kafka",
        feature = "http",
        feature = "websocket",
        feature = "jetstream"
    )
))]
mod tests {
    use std::sync::Arc;

    use arrow::datatypes::{Field, Schema};

    use super::*;

    #[cfg(feature = "kafka")]
    #[test]
    fn group_layout_covers_per_message_arrow_buffer_capacity() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("label", DataType::Utf8, true),
            Field::new("flag", DataType::Boolean, true),
        ]));
        let layout = GroupLayout::new(&schema).unwrap();
        let row = r#"{"id":1,"label":"\u2603 and another string","flag":true}"#;
        for rows in [1, 9, 65, 513] {
            let payload = format!("{{\"id\":0}}\n{}", row.repeat(rows - 1));
            let record = decode(payload.as_bytes(), &schema, rows, usize::MAX).unwrap();
            assert!(
                record.get_array_memory_size()
                    <= layout.byte_upper_bound(rows, payload.len()).unwrap()
            );
        }
    }

    #[test]
    fn exact_decode_rejects_malformed_json_with_or_without_integer_checks() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("label", DataType::Utf8, true),
        ]));
        for malformed in [
            br#"{"id":1,}"#.as_slice(),
            br#"{"id":1 "label":"one"}"#,
            br#"{"id":1,,"label":"one"}"#,
            br#"{"id":1,"label":".",}"#,
            br#"{"id":01,"label":"x"}"#,
            br#"{"id":1,"label":"bad\n"}"#.as_slice(),
        ] {
            if malformed == br#"{"id":1,"label":"bad\n"}"# {
                assert!(decode(malformed, &schema, 2, 4096).is_ok());
            } else {
                assert!(
                    decode(malformed, &schema, 2, 4096).is_err(),
                    "{malformed:?}"
                );
            }
        }
        assert!(decode(br#"{"id":1,"label":"text,}"}"#, &schema, 2, 4096).is_ok());
    }

    #[test]
    fn fast_decoder_matches_arrow_fallback_across_types_escapes_and_reordered_keys() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("i8", DataType::Int8, false),
            Field::new("i16", DataType::Int16, true),
            Field::new("i32", DataType::Int32, false),
            Field::new("i64", DataType::Int64, false),
            Field::new("u8", DataType::UInt8, false),
            Field::new("u16", DataType::UInt16, true),
            Field::new("u32", DataType::UInt32, false),
            Field::new("u64", DataType::UInt64, false),
            Field::new("f32", DataType::Float32, false),
            Field::new("f64", DataType::Float64, false),
            Field::new("flag", DataType::Boolean, true),
            Field::new("s", DataType::Utf8, true),
            Field::new("ls", DataType::LargeUtf8, true),
        ]));
        let payload = concat!(
            "{\"i8\":-128,\"i16\":-32000,\"i32\":42,\"i64\":-9223372036854775808,",
            "\"u8\":255,\"u16\":-0,\"u32\":0,\"u64\":18446744073709551615,",
            "\"f32\":1.25,\"f64\":-0.0,\"flag\":true,",
            "\"s\":\"a\\\"b\\\\c\\n\\u0041\\uD83D\\uDE00\",\"ls\":\"wide\"}\n",
            "{\"ls\":null,\"f64\":1.23456789012345e-10,\"f32\":-3.5e2,",
            "\"u64\":9007199254740993,\"u32\":7,\"u8\":0,",
            "\"i64\":9007199254740993,\"i32\":-0,\"i8\":127}\n"
        );
        let fast_batch = decode(payload.as_bytes(), &schema, 4, usize::MAX).unwrap();
        let arrow_batch =
            decode_arrow_fallback(payload.as_bytes(), &schema, 4, usize::MAX).unwrap();
        assert_eq!(fast_batch, arrow_batch);
    }

    #[cfg(any(feature = "kafka", feature = "jetstream"))]
    #[test]
    fn fast_group_decoder_handles_batch_and_rejects_bad_types() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("price", DataType::Float64, false),
            Field::new("sym", DataType::Utf8, true),
        ]));
        let mut dec = FixedGroupDecoder::new(&schema, 8).unwrap();
        assert_eq!(
            dec.push_payload(br#"{"id":1,"price":12.5,"sym":"A"}"#, &schema, 8),
            Some(1)
        );
        assert_eq!(
            dec.push_payload(br#"{"price":0.25,"id":2}"#, &schema, 7),
            Some(1)
        );
        let batch = dec.flush().unwrap();
        assert_eq!(batch.num_rows(), 2);
        assert!(dec.flush().is_none());
        assert_eq!(
            dec.push_payload(br#"{"id":1.5,"price":12.5}"#, &schema, 8),
            None
        );
    }
}
