//! Validate complete JSON objects before materializing their projected fields.

use std::collections::HashMap;
use std::fmt;

use arrow::array::timezone::Tz;
use arrow::compute::kernels::cast_utils::{Parser, string_to_datetime};
use arrow::datatypes::{
    DataType, Date32Type, Date64Type, Field, Schema, Time32MillisecondType, Time32SecondType,
    Time64MicrosecondType, Time64NanosecondType, TimeUnit,
};
use serde::Deserializer;
use serde::de::{DeserializeSeed, Error as _, MapAccess, Visitor};
use serde_json::value::RawValue;

pub(super) struct Layout<'schema> {
    schema: &'schema Schema,
    indices: HashMap<&'schema str, usize>,
    projected_keys: Option<Vec<Option<Vec<u8>>>>,
    seen: Vec<bool>,
    required: Vec<usize>,
    projected: Vec<u8>,
}

impl<'schema> Layout<'schema> {
    pub(super) fn new(schema: &'schema Schema, projected: &Schema) -> Self {
        let indices = schema
            .fields()
            .iter()
            .enumerate()
            .map(|(index, field)| (field.name().as_str(), index))
            .collect();
        let projected_keys = (projected.fields().len() != schema.fields().len()).then(|| {
            schema
                .fields()
                .iter()
                .map(|field| {
                    projected.index_of(field.name()).ok().map(|_| {
                        serde_json::to_vec(field.name())
                            .expect("serializing a field name is infallible")
                    })
                })
                .collect()
        });
        Self {
            schema,
            indices,
            projected_keys,
            required: schema
                .fields()
                .iter()
                .enumerate()
                .filter_map(|(index, field)| (!field.is_nullable()).then_some(index))
                .collect(),
            seen: vec![false; schema.fields().len()],
            projected: Vec::new(),
        }
    }

    pub(super) fn prepare<'record>(
        &'record mut self,
        bytes: &'record [u8],
    ) -> serde_json::Result<&'record [u8]> {
        self.seen.fill(false);
        if self.projected_keys.is_some() {
            self.projected.clear();
            self.projected.push(b'{');
        }
        let mut deserializer = serde_json::Deserializer::from_slice(bytes);
        deserializer.deserialize_map(RowVisitor(self))?;
        deserializer.end()?;
        self.validate_required_fields()?;
        if self.projected_keys.is_some() {
            self.projected.push(b'}');
            Ok(&self.projected)
        } else {
            Ok(bytes)
        }
    }

    fn validate_required_fields(&self) -> serde_json::Result<()> {
        if let Some(&index) = self.required.iter().find(|&&index| !self.seen[index]) {
            let field = self.schema.field(index);
            return Err(serde_json::Error::custom(format_args!(
                "missing required field {:?}",
                field.name()
            )));
        }
        Ok(())
    }

    fn index<E: serde::de::Error>(&mut self, key: &str) -> Result<usize, E> {
        let Some(&index) = self.indices.get(key) else {
            return Err(E::custom(format_args!("unknown field {key:?}")));
        };
        if std::mem::replace(&mut self.seen[index], true) {
            return Err(E::custom(format_args!("duplicate field {key:?}")));
        }
        Ok(index)
    }

    fn append_projected(&mut self, index: usize, value: &RawValue) {
        let Some(key) = self
            .projected_keys
            .as_ref()
            .and_then(|keys| keys[index].as_deref())
        else {
            return;
        };
        if self.projected.len() > 1 {
            self.projected.push(b',');
        }
        self.projected.extend_from_slice(key);
        self.projected.push(b':');
        self.projected.extend_from_slice(value.get().as_bytes());
    }
}

struct RowVisitor<'row, 'schema>(&'row mut Layout<'schema>);

impl<'de> Visitor<'de> for RowVisitor<'_, '_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("one JSON object per line")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while let Some(key) = map.next_key_seed(KeySeed)? {
            let index = self.0.index(&key)?;
            let value = map.next_value::<&RawValue>()?;
            let field = self.0.schema.field(index);
            validate_value(field, value.get()).map_err(|message| {
                A::Error::custom(format_args!("field {:?}: {message}", field.name()))
            })?;
            self.0.append_projected(index, value);
        }
        Ok(())
    }
}

struct KeySeed;

impl<'de> DeserializeSeed<'de> for KeySeed {
    type Value = std::borrow::Cow<'de, str>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_identifier(self)
    }
}

impl<'de> Visitor<'de> for KeySeed {
    type Value = std::borrow::Cow<'de, str>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON field name")
    }

    fn visit_borrowed_str<E>(self, value: &'de str) -> Result<Self::Value, E> {
        Ok(std::borrow::Cow::Borrowed(value))
    }

    fn visit_str<E>(self, value: &str) -> Result<Self::Value, E> {
        Ok(std::borrow::Cow::Owned(value.into()))
    }
}

fn validate_value(field: &Field, value: &str) -> Result<(), &'static str> {
    if value == "null" {
        return field
            .is_nullable()
            .then_some(())
            .ok_or("required field is null");
    }
    let data_type = field.data_type();
    if data_type.is_integer() {
        return integer_fits(data_type, value)
            .then_some(())
            .ok_or("expected a JSON integer in the declared range");
    }
    other_value_matches(data_type, value)
        .then_some(())
        .ok_or("JSON value does not match the declared type")
}

fn integer_fits(data_type: &DataType, value: &str) -> bool {
    match data_type {
        DataType::Int8 => value.parse::<i8>().is_ok(),
        DataType::Int16 => value.parse::<i16>().is_ok(),
        DataType::Int32 => value.parse::<i32>().is_ok(),
        DataType::Int64 => value.parse::<i64>().is_ok(),
        _ => unsigned_fits(data_type, if value == "-0" { "0" } else { value }),
    }
}

fn unsigned_fits(data_type: &DataType, value: &str) -> bool {
    match data_type {
        DataType::UInt8 => value.parse::<u8>().is_ok(),
        DataType::UInt16 => value.parse::<u16>().is_ok(),
        DataType::UInt32 => value.parse::<u32>().is_ok(),
        DataType::UInt64 => value.parse::<u64>().is_ok(),
        _ => false,
    }
}

fn other_value_matches(data_type: &DataType, value: &str) -> bool {
    match data_type {
        DataType::Boolean => matches!(value, "true" | "false"),
        DataType::Utf8 | DataType::LargeUtf8 => valid_json_string(value),
        DataType::Float32 => value.parse::<f32>().is_ok_and(f32::is_finite),
        DataType::Float64 => value.parse::<f64>().is_ok_and(f64::is_finite),
        _ => temporal_value_matches(data_type, value),
    }
}

fn temporal_value_matches(data_type: &DataType, value: &str) -> bool {
    if value.starts_with('"') {
        // RawValue has already checked JSON syntax. The common unescaped
        // ISO form can be validated without decoding a new String.
        if !value.contains('\\') {
            return temporal_string_matches(data_type, &value[1..value.len() - 1]);
        }
        return serde_json::from_str::<String>(value)
            .is_ok_and(|text| temporal_string_matches(data_type, &text));
    }
    match data_type {
        DataType::Date32 | DataType::Time32(_) => value.parse::<i32>().is_ok(),
        DataType::Date64 | DataType::Time64(_) | DataType::Timestamp(_, _) => {
            value.parse::<i64>().is_ok()
        }
        _ => false,
    }
}

fn temporal_string_matches(data_type: &DataType, text: &str) -> bool {
    match data_type {
        DataType::Date32 => Date32Type::parse(text).is_some(),
        DataType::Date64 => Date64Type::parse(text).is_some(),
        DataType::Time32(TimeUnit::Second) => Time32SecondType::parse(text).is_some(),
        DataType::Time32(TimeUnit::Millisecond) => Time32MillisecondType::parse(text).is_some(),
        DataType::Time64(TimeUnit::Microsecond) => Time64MicrosecondType::parse(text).is_some(),
        DataType::Time64(TimeUnit::Nanosecond) => Time64NanosecondType::parse(text).is_some(),
        DataType::Timestamp(unit, timezone) => timestamp_matches(*unit, timezone.as_deref(), text),
        _ => false,
    }
}

fn timestamp_matches(unit: TimeUnit, timezone: Option<&str>, text: &str) -> bool {
    let timezone = timezone.unwrap_or("+00:00").parse::<Tz>();
    timezone.is_ok_and(|timezone| {
        string_to_datetime(&timezone, text)
            .is_ok_and(|time| unit != TimeUnit::Nanosecond || time.timestamp_nanos_opt().is_some())
    })
}

fn valid_json_string(value: &str) -> bool {
    // A borrowed RawValue checks escape syntax without pairing surrogate escapes.
    value.starts_with('"')
        && (!value.contains("\\u") || serde_json::from_str::<String>(value).is_ok())
}

#[cfg(test)]
mod tests {
    use arrow::datatypes::{DataType, Field, Schema};

    use super::Layout;

    fn schema() -> Schema {
        Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("memo", DataType::Utf8, true),
        ])
    }

    #[test]
    fn validates_all_fields_and_copies_only_projected_values() {
        let schema = schema();
        let projected = schema.project(&[0]).unwrap();
        let mut layout = Layout::new(&schema, &projected);
        assert_eq!(
            layout.prepare(br#" { "memo": "\\n", "id": 1 }"#).unwrap(),
            br#"{"id":1}"#
        );
        assert!(layout.prepare(br#"{"id":2,"memo":3}"#).is_err());
        assert_eq!(layout.prepare(br#"{"id":2}"#).unwrap(), br#"{"id":2}"#);
    }

    #[test]
    fn treats_escaped_field_names_as_their_decoded_names() {
        let schema = schema();
        let projected = schema.project(&[0]).unwrap();
        let mut layout = Layout::new(&schema, &projected);
        let error = layout.prepare(br#"{"id":1,"\u0069d":2}"#).unwrap_err();
        assert!(error.to_string().contains("duplicate field"));
        assert_eq!(layout.prepare(br#"{"\u0069d":2}"#).unwrap(), br#"{"id":2}"#);
    }
}
