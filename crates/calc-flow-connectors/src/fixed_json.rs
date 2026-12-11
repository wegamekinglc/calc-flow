//! Bounded NDJSON decoding for a prepared exact Arrow schema.

use std::collections::BTreeMap;

use arrow::{
    datatypes::{DataType, SchemaRef},
    record_batch::RecordBatch,
};
use arrow_json::ReaderBuilder;

use serde_json::value::RawValue;
#[cfg(feature = "kafka")]
use {arrow::array::new_empty_array, arrow_json::reader::Decoder};

pub(crate) fn decode(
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

fn validate_integer_tokens(payload: &[u8], schema: &SchemaRef) -> Result<usize, &'static str> {
    let rows =
        serde_json::Deserializer::from_slice(payload).into_iter::<BTreeMap<String, &RawValue>>();
    let integers = schema
        .fields()
        .iter()
        .filter(|field| field.data_type().is_integer());
    let mut count = 0;
    for row in rows {
        let row = row.map_err(|_| "invalid NDJSON")?;
        for field in integers.clone() {
            if let Some(value) = row.get(field.name())
                && !integer_token_fits(value.get(), field.data_type())
            {
                return Err("expected a JSON integer in the declared range");
            }
        }
        count += 1;
    }
    Ok(count)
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

#[cfg(feature = "kafka")]
pub(crate) fn group_decoder(schema: &SchemaRef, max_rows: usize) -> Option<Decoder> {
    // One extra row lets the tape consume trailing whitespace at the cap.
    ReaderBuilder::new(schema.clone())
        .with_strict_mode(true)
        .with_batch_size(max_rows.saturating_add(1))
        .build_decoder()
        .ok()
}

#[cfg(test)]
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
        ] {
            assert!(
                decode(malformed, &schema, 2, 4096).is_err(),
                "{malformed:?}"
            );
        }
        assert!(decode(br#"{"id":1,"label":"text,}"}"#, &schema, 2, 4096).is_ok());
    }
}
