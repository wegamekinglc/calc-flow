//! Bounded NDJSON decoding for a prepared exact Arrow schema.

use std::collections::BTreeMap;

use arrow::{
    datatypes::{DataType, SchemaRef},
    record_batch::RecordBatch,
};
use arrow_json::ReaderBuilder;
use serde_json::value::RawValue;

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

fn validate_json(payload: &[u8], schema: &SchemaRef) -> Result<(), &'static str> {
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
        .try_for_each(|row| row.map(|_| ()).map_err(|_| "invalid NDJSON"))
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

fn validate_integer_tokens(payload: &[u8], schema: &SchemaRef) -> Result<(), &'static str> {
    let rows =
        serde_json::Deserializer::from_slice(payload).into_iter::<BTreeMap<String, &RawValue>>();
    let integers = schema
        .fields()
        .iter()
        .filter(|field| field.data_type().is_integer());
    for row in rows {
        let row = row.map_err(|_| "invalid NDJSON")?;
        for field in integers.clone() {
            if let Some(value) = row.get(field.name())
                && !integer_token_fits(value.get(), field.data_type())
            {
                return Err("expected a JSON integer in the declared range");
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

    use arrow::datatypes::{Field, Schema};

    use super::*;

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
