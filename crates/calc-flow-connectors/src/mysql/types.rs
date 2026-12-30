use super::fail;
use arrow::{
    array::{
        Array, ArrayRef, BinaryArray, BinaryBuilder, BooleanArray, Date32Array, Date32Builder,
        Float32Array, Float32Builder, Float64Array, Float64Builder, Int8Array, Int8Builder,
        Int16Array, Int16Builder, Int32Array, Int32Builder, Int64Array, Int64Builder, StringArray,
        StringBuilder, TimestampMicrosecondArray, TimestampMicrosecondBuilder, UInt8Array,
        UInt8Builder, UInt16Array, UInt16Builder, UInt32Array, UInt32Builder, UInt64Array,
        UInt64Builder,
    },
    datatypes::{DataType, SchemaRef, TimeUnit},
    record_batch::RecordBatch,
};
use calc_flow::Result;
use chrono::{Datelike, NaiveDate, Timelike};
use mysql_async::{Row, Value};
use std::fmt::Write as _;
use std::sync::Arc;

pub(super) fn data_type(name: &str, column_type: &str) -> Result<DataType> {
    let unsigned = column_type.contains("unsigned");
    Ok(match (name, unsigned) {
        ("tinyint", false) => DataType::Int8,
        ("tinyint", true) => DataType::UInt8,
        ("smallint", false) => DataType::Int16,
        ("smallint", true) | ("year", _) => DataType::UInt16,
        ("mediumint" | "int", false) => DataType::Int32,
        ("mediumint" | "int", true) => DataType::UInt32,
        ("bigint", false) => DataType::Int64,
        ("bigint", true) => DataType::UInt64,
        ("float", _) => DataType::Float32,
        ("double", _) => DataType::Float64,
        (
            "char" | "varchar" | "tinytext" | "text" | "mediumtext" | "longtext" | "json"
            | "decimal" | "enum" | "set" | "time",
            _,
        ) => DataType::Utf8,
        ("binary" | "varbinary" | "tinyblob" | "blob" | "mediumblob" | "longblob" | "bit", _) => {
            DataType::Binary
        }
        ("date", _) => DataType::Date32,
        ("datetime" | "timestamp", _) => DataType::Timestamp(TimeUnit::Microsecond, None),
        _ => return Err(fail("schema", &format!("unsupported MySQL type {name:?}"))),
    })
}

fn date(value: &Value) -> Result<chrono::NaiveDateTime> {
    if let Value::Date(year, month, day, hour, minute, second, micros) = value {
        return NaiveDate::from_ymd_opt(i32::from(*year), u32::from(*month), u32::from(*day))
            .and_then(|date| {
                date.and_hms_micro_opt(
                    u32::from(*hour),
                    u32::from(*minute),
                    u32::from(*second),
                    *micros,
                )
            })
            .ok_or_else(|| fail("decode", "invalid or zero MySQL date"));
    }
    Err(fail("decode", "expected a MySQL date value"))
}

#[cfg(test)]
fn text(value: Value) -> Result<String> {
    match value {
        Value::Bytes(bytes) => {
            String::from_utf8(bytes).map_err(|_| fail("decode", "invalid UTF-8 text"))
        }
        Value::Time(negative, days, hours, minutes, seconds, micros) => Ok(format!(
            "{}{:02}:{minutes:02}:{seconds:02}.{micros:06}",
            if negative { "-" } else { "" },
            u64::from(days) * 24 + u64::from(hours)
        )),
        _ => Err(fail("decode", "expected text or TIME value")),
    }
}

fn decode_signed<T>(value: &Value) -> Result<T>
where
    T: TryFrom<i64> + TryFrom<u64> + std::str::FromStr,
{
    match value {
        Value::Int(v) => {
            T::try_from(*v).map_err(|_| fail("decode", "value is outside its Arrow type"))
        }
        Value::UInt(v) => {
            T::try_from(*v).map_err(|_| fail("decode", "value is outside its Arrow type"))
        }
        Value::Bytes(bytes) => std::str::from_utf8(bytes)
            .ok()
            .and_then(|s| s.parse::<T>().ok())
            .ok_or_else(|| fail("decode", "value is outside its Arrow type")),
        _ => Err(fail("decode", "value is outside its Arrow type")),
    }
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn decode_f32(value: &Value) -> Result<f32> {
    match value {
        Value::Float(v) => Ok(*v),
        Value::Double(v) => Ok(*v as f32),
        Value::Int(v) => Ok(*v as f32),
        Value::UInt(v) => Ok(*v as f32),
        Value::Bytes(bytes) => std::str::from_utf8(bytes)
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .ok_or_else(|| fail("decode", "value is outside its Arrow type")),
        _ => Err(fail("decode", "value is outside its Arrow type")),
    }
}

#[allow(clippy::cast_precision_loss)]
fn decode_f64(value: &Value) -> Result<f64> {
    match value {
        Value::Double(v) => Ok(*v),
        Value::Float(v) => Ok(f64::from(*v)),
        Value::Int(v) => Ok(*v as f64),
        Value::UInt(v) => Ok(*v as f64),
        Value::Bytes(bytes) => std::str::from_utf8(bytes)
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .ok_or_else(|| fail("decode", "value is outside its Arrow type")),
        _ => Err(fail("decode", "value is outside its Arrow type")),
    }
}

macro_rules! mysql_primitive_column {
    ($rows:expr, $index:expr, $builder:ty, $decode:expr) => {{
        let mut builder = <$builder>::with_capacity($rows.len());
        for row in $rows {
            match row.as_ref($index) {
                Some(Value::NULL) => builder.append_null(),
                Some(value) => builder.append_value($decode(value)?),
                None => return Err(fail("decode", "row width differs from schema")),
            }
        }
        Arc::new(builder.finish())
    }};
}

fn signed_column(rows: &[Row], index: usize, kind: &DataType) -> Result<ArrayRef> {
    Ok(match kind {
        DataType::Int8 => mysql_primitive_column!(rows, index, Int8Builder, decode_signed::<i8>),
        DataType::Int16 => {
            mysql_primitive_column!(rows, index, Int16Builder, decode_signed::<i16>)
        }
        DataType::Int32 => {
            mysql_primitive_column!(rows, index, Int32Builder, decode_signed::<i32>)
        }
        DataType::Int64 => {
            mysql_primitive_column!(rows, index, Int64Builder, decode_signed::<i64>)
        }
        _ => return Err(fail("decode", "unsupported Arrow type")),
    })
}

fn unsigned_column(rows: &[Row], index: usize, kind: &DataType) -> Result<ArrayRef> {
    Ok(match kind {
        DataType::UInt8 => mysql_primitive_column!(rows, index, UInt8Builder, decode_signed::<u8>),
        DataType::UInt16 => {
            mysql_primitive_column!(rows, index, UInt16Builder, decode_signed::<u16>)
        }
        DataType::UInt32 => {
            mysql_primitive_column!(rows, index, UInt32Builder, decode_signed::<u32>)
        }
        DataType::UInt64 => {
            mysql_primitive_column!(rows, index, UInt64Builder, decode_signed::<u64>)
        }
        _ => return Err(fail("decode", "unsupported Arrow type")),
    })
}

fn column(rows: &[Row], index: usize, kind: &DataType) -> Result<ArrayRef> {
    match kind {
        DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => {
            signed_column(rows, index, kind)
        }
        DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => {
            unsigned_column(rows, index, kind)
        }
        DataType::Float32 => Ok(mysql_primitive_column!(
            rows,
            index,
            Float32Builder,
            decode_f32
        )),
        DataType::Float64 => Ok(mysql_primitive_column!(
            rows,
            index,
            Float64Builder,
            decode_f64
        )),
        _ => structured_column(rows, index, kind),
    }
}

fn utf8_column(rows: &[Row], index: usize) -> Result<ArrayRef> {
    let mut builder = StringBuilder::with_capacity(rows.len(), rows.len() * 16);
    let mut time_buf = String::new();
    for row in rows {
        match row.as_ref(index) {
            Some(Value::NULL) => builder.append_null(),
            Some(Value::Bytes(bytes)) => {
                let s =
                    std::str::from_utf8(bytes).map_err(|_| fail("decode", "invalid UTF-8 text"))?;
                builder.append_value(s);
            }
            Some(Value::Time(negative, days, hours, minutes, seconds, micros)) => {
                time_buf.clear();
                let _ = write!(
                    time_buf,
                    "{}{:02}:{minutes:02}:{seconds:02}.{micros:06}",
                    if *negative { "-" } else { "" },
                    u64::from(*days) * 24 + u64::from(*hours),
                );
                builder.append_value(&time_buf);
            }
            Some(_) => return Err(fail("decode", "expected text or TIME value")),
            None => return Err(fail("decode", "row width differs from schema")),
        }
    }
    Ok(Arc::new(builder.finish()))
}

fn binary_column(rows: &[Row], index: usize) -> Result<ArrayRef> {
    let mut builder = BinaryBuilder::with_capacity(rows.len(), rows.len() * 16);
    for row in rows {
        match row.as_ref(index) {
            Some(Value::NULL) => builder.append_null(),
            Some(Value::Bytes(bytes)) => builder.append_value(bytes.as_slice()),
            Some(_) => return Err(fail("decode", "expected binary bytes")),
            None => return Err(fail("decode", "row width differs from schema")),
        }
    }
    Ok(Arc::new(builder.finish()))
}

fn date32_column(rows: &[Row], index: usize) -> Result<ArrayRef> {
    let epoch = NaiveDate::from_ymd_opt(1970, 1, 1).expect("epoch");
    let mut builder = Date32Builder::with_capacity(rows.len());
    for row in rows {
        match row.as_ref(index) {
            Some(Value::NULL) => builder.append_null(),
            Some(value) => {
                let days = date(value)?.date().signed_duration_since(epoch).num_days();
                let days = i32::try_from(days).map_err(|_| fail("decode", "date out of range"))?;
                builder.append_value(days);
            }
            None => return Err(fail("decode", "row width differs from schema")),
        }
    }
    Ok(Arc::new(builder.finish()))
}

fn timestamp_column(rows: &[Row], index: usize) -> Result<ArrayRef> {
    let mut builder = TimestampMicrosecondBuilder::with_capacity(rows.len());
    for row in rows {
        match row.as_ref(index) {
            Some(Value::NULL) => builder.append_null(),
            Some(value) => builder.append_value(date(value)?.and_utc().timestamp_micros()),
            None => return Err(fail("decode", "row width differs from schema")),
        }
    }
    Ok(Arc::new(builder.finish()))
}

fn structured_column(rows: &[Row], index: usize, kind: &DataType) -> Result<ArrayRef> {
    match kind {
        DataType::Utf8 => utf8_column(rows, index),
        DataType::Binary => binary_column(rows, index),
        DataType::Date32 => date32_column(rows, index),
        DataType::Timestamp(TimeUnit::Microsecond, None) => timestamp_column(rows, index),
        _ => Err(fail("decode", "unsupported Arrow type")),
    }
}

pub(super) fn record(rows: &[Row], schema: SchemaRef) -> Result<RecordBatch> {
    let columns = schema
        .fields()
        .iter()
        .enumerate()
        .map(|(index, field)| {
            let array = column(rows, index, field.data_type())?;
            if !field.is_nullable() && array.null_count() > 0 {
                return Err(fail("decode", "NULL in a non-null column"));
            }
            Ok(array)
        })
        .collect::<Result<Vec<_>>>()?;
    RecordBatch::try_new(schema, columns).map_err(|_| fail("decode", "invalid Arrow record batch"))
}

fn mysql_date(value: chrono::NaiveDateTime) -> Result<Value> {
    let year = u16::try_from(value.year())
        .ok()
        .filter(|year| (1000..=9999).contains(year))
        .ok_or_else(|| fail("write", "date outside MySQL range"))?;
    Ok(Value::Date(
        year,
        u8::try_from(value.month()).expect("month"),
        u8::try_from(value.day()).expect("day"),
        u8::try_from(value.hour()).expect("hour"),
        u8::try_from(value.minute()).expect("minute"),
        u8::try_from(value.second()).expect("second"),
        value.nanosecond() / 1000,
    ))
}

pub(super) fn validate_type(kind: &DataType) -> Result<()> {
    match kind {
        DataType::Boolean
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Float32
        | DataType::Float64
        | DataType::Utf8
        | DataType::Binary
        | DataType::Date32
        | DataType::Timestamp(TimeUnit::Microsecond, _)
        | DataType::Decimal128(_, _) => Ok(()),
        _ => Err(fail("write", "unsupported Arrow column type")),
    }
}

fn typed_array<T: Array + 'static>(array: &ArrayRef) -> Result<&T> {
    array
        .as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| fail("write", "Arrow type mismatch"))
}

const MYSQL_MIN_DATE32: i32 = -354_285; // 1000-01-01
const MYSQL_MAX_DATE32: i32 = 2_932_896; // 9999-12-31
const MYSQL_MIN_TIMESTAMP_US: i64 = -30_610_224_000_000_000; // 1000-01-01T00:00:00.000000Z
const MYSQL_MAX_TIMESTAMP_US: i64 = 253_402_300_799_999_999; // 9999-12-31T23:59:59.999999Z

pub(super) fn validate_column(array: &ArrayRef) -> Result<()> {
    validate_type(array.data_type())?;
    if matches!(array.data_type(), DataType::Float32 | DataType::Float64) {
        return validate_float_column(array);
    }
    validate_temporal_column(array)
}

fn validate_float_column(array: &ArrayRef) -> Result<()> {
    if array.data_type() == &DataType::Float32 {
        return validate_f32_column(typed_array::<Float32Array>(array)?);
    }
    validate_f64_column(typed_array::<Float64Array>(array)?)
}

fn validate_temporal_column(array: &ArrayRef) -> Result<()> {
    match array.data_type() {
        DataType::Date32 => validate_date32_column(typed_array::<Date32Array>(array)?),
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            validate_timestamp_column(typed_array::<TimestampMicrosecondArray>(array)?)
        }
        _ => Ok(()),
    }
}

fn validate_f32_column(array: &Float32Array) -> Result<()> {
    if array.null_count() == 0 {
        return array
            .values()
            .iter()
            .all(|v| v.is_finite())
            .then_some(())
            .ok_or_else(|| fail("write", "MySQL cannot store non-finite floats"));
    }
    for row in 0..array.len() {
        if !array.is_null(row) && !array.value(row).is_finite() {
            return Err(fail("write", "MySQL cannot store non-finite floats"));
        }
    }
    Ok(())
}

fn validate_f64_column(array: &Float64Array) -> Result<()> {
    if array.null_count() == 0 {
        return array
            .values()
            .iter()
            .all(|v| v.is_finite())
            .then_some(())
            .ok_or_else(|| fail("write", "MySQL cannot store non-finite floats"));
    }
    for row in 0..array.len() {
        if !array.is_null(row) && !array.value(row).is_finite() {
            return Err(fail("write", "MySQL cannot store non-finite floats"));
        }
    }
    Ok(())
}

fn validate_date32_column(array: &Date32Array) -> Result<()> {
    if array.null_count() == 0 {
        return array
            .values()
            .iter()
            .all(|v| (MYSQL_MIN_DATE32..=MYSQL_MAX_DATE32).contains(v))
            .then_some(())
            .ok_or_else(|| fail("write", "date outside MySQL range"));
    }
    for row in 0..array.len() {
        if !array.is_null(row) && !(MYSQL_MIN_DATE32..=MYSQL_MAX_DATE32).contains(&array.value(row))
        {
            return Err(fail("write", "date outside MySQL range"));
        }
    }
    Ok(())
}

fn validate_timestamp_column(array: &TimestampMicrosecondArray) -> Result<()> {
    if array.null_count() == 0 {
        return array
            .values()
            .iter()
            .all(|v| (MYSQL_MIN_TIMESTAMP_US..=MYSQL_MAX_TIMESTAMP_US).contains(v))
            .then_some(())
            .ok_or_else(|| fail("write", "date outside MySQL range"));
    }
    for row in 0..array.len() {
        if !array.is_null(row)
            && !(MYSQL_MIN_TIMESTAMP_US..=MYSQL_MAX_TIMESTAMP_US).contains(&array.value(row))
        {
            return Err(fail("write", "date outside MySQL range"));
        }
    }
    Ok(())
}

pub(super) fn cell(array: &ArrayRef, row: usize) -> Result<Value> {
    if array.is_null(row) {
        return Ok(Value::NULL);
    }
    if array.data_type().is_integer() {
        return integer_cell(array, row);
    }
    noninteger_cell(array, row)
}

fn integer_cell(array: &ArrayRef, row: usize) -> Result<Value> {
    if array.data_type().is_unsigned_integer() {
        return unsigned_cell(array, row);
    }
    signed_cell(array, row)
}

fn signed_cell(array: &ArrayRef, row: usize) -> Result<Value> {
    let value = match array.data_type() {
        DataType::Int8 => i64::from(typed_array::<Int8Array>(array)?.value(row)),
        DataType::Int16 => i64::from(typed_array::<Int16Array>(array)?.value(row)),
        DataType::Int32 => i64::from(typed_array::<Int32Array>(array)?.value(row)),
        DataType::Int64 => typed_array::<Int64Array>(array)?.value(row),
        _ => return Err(fail("write", "expected a signed integer")),
    };
    Ok(Value::Int(value))
}

fn unsigned_cell(array: &ArrayRef, row: usize) -> Result<Value> {
    let value = match array.data_type() {
        DataType::UInt8 => u64::from(typed_array::<UInt8Array>(array)?.value(row)),
        DataType::UInt16 => u64::from(typed_array::<UInt16Array>(array)?.value(row)),
        DataType::UInt32 => u64::from(typed_array::<UInt32Array>(array)?.value(row)),
        DataType::UInt64 => typed_array::<UInt64Array>(array)?.value(row),
        _ => return Err(fail("write", "expected an unsigned integer")),
    };
    Ok(Value::UInt(value))
}

fn noninteger_cell(array: &ArrayRef, row: usize) -> Result<Value> {
    match array.data_type() {
        DataType::Boolean => Ok(Value::Int(i64::from(
            typed_array::<BooleanArray>(array)?.value(row),
        ))),
        DataType::Float32 | DataType::Float64 => float_cell(array, row),
        DataType::Utf8 | DataType::Binary => {
            bytes_cell(array, row).map(|bytes| Value::Bytes(bytes.to_vec()))
        }
        DataType::Date32 | DataType::Timestamp(TimeUnit::Microsecond, _) => {
            temporal_cell(array, row)
        }
        DataType::Decimal128(_, _) => {
            arrow::util::display::array_value_to_string(array.as_ref(), row)
                .map(|value| Value::Bytes(value.into_bytes()))
                .map_err(|_| fail("write", "invalid decimal"))
        }
        _ => Err(fail("write", "unsupported Arrow column type")),
    }
}

fn float_cell(array: &ArrayRef, row: usize) -> Result<Value> {
    if array.data_type() == &DataType::Float32 {
        let value = typed_array::<Float32Array>(array)?.value(row);
        require_finite(f64::from(value))?;
        return Ok(Value::Float(value));
    }
    let value = typed_array::<Float64Array>(array)?.value(row);
    require_finite(value)?;
    Ok(Value::Double(value))
}

fn require_finite(value: f64) -> Result<()> {
    if !value.is_finite() {
        return Err(fail("write", "MySQL cannot store non-finite floats"));
    }
    Ok(())
}

fn bytes_cell(array: &ArrayRef, row: usize) -> Result<&[u8]> {
    if array.data_type() == &DataType::Utf8 {
        Ok(typed_array::<StringArray>(array)?.value(row).as_bytes())
    } else {
        Ok(typed_array::<BinaryArray>(array)?.value(row))
    }
}

fn temporal_cell(array: &ArrayRef, row: usize) -> Result<Value> {
    if array.data_type() == &DataType::Date32 {
        let days = typed_array::<Date32Array>(array)?.value(row);
        let value = NaiveDate::from_ymd_opt(1970, 1, 1)
            .expect("epoch")
            .checked_add_signed(chrono::Duration::days(i64::from(days)))
            .and_then(|date| date.and_hms_opt(0, 0, 0))
            .ok_or_else(|| fail("write", "date out of range"))?;
        return mysql_date(value);
    }
    let micros = typed_array::<TimestampMicrosecondArray>(array)?.value(row);
    let value = chrono::DateTime::from_timestamp_micros(micros)
        .ok_or_else(|| fail("write", "timestamp out of range"))?;
    mysql_date(value.naive_utc())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_database_values_fail_without_echoing_payloads() {
        assert!(data_type("geometry", "geometry").is_err());
        assert!(date(&Value::Date(0, 0, 0, 0, 0, 0, 0)).is_err());
        assert!(date(&Value::Int(1)).is_err());
        assert!(text(Value::Bytes(vec![255])).is_err());
        assert!(text(Value::Int(1)).is_err());
        assert_eq!(
            text(Value::Time(false, 0, 1, 2, 3, 4)).unwrap(),
            "01:02:03.000004"
        );
        let too_early = NaiveDate::from_ymd_opt(999, 1, 1)
            .unwrap()
            .and_hms_opt(0, 0, 0)
            .unwrap();
        assert!(mysql_date(too_early).is_err());
    }

    #[test]
    fn sink_rejects_nonfinite_unsupported_and_out_of_range_values() {
        for array in [
            Arc::new(Float32Array::from(vec![f32::NAN])) as ArrayRef,
            Arc::new(Float64Array::from(vec![f64::INFINITY])),
            Arc::new(Date32Array::from(vec![i32::MAX])),
            Arc::new(TimestampMicrosecondArray::from(vec![i64::MAX])),
            Arc::new(arrow::array::LargeStringArray::from(vec!["secret"])),
        ] {
            let error = cell(&array, 0).unwrap_err().to_string();
            assert!(!error.contains("secret"));
        }
        assert_eq!(
            cell(&(Arc::new(BooleanArray::from(vec![true])) as ArrayRef), 0).unwrap(),
            Value::Int(1)
        );
        let decimal: ArrayRef = Arc::new(
            arrow::array::Decimal128Array::from(vec![123_456_789_012_345_678_901_234_567_890_i128])
                .with_precision_and_scale(38, 10)
                .unwrap(),
        );
        assert_eq!(
            cell(&decimal, 0).unwrap(),
            Value::Bytes(b"12345678901234567890.1234567890".to_vec())
        );
    }
}
