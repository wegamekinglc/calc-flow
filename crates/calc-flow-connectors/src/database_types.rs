//! Shared Arrow/`PostgreSQL` type mapping (feature `postgresql`).
//!
//! Only the reviewed mapping pairs live here; unknown `PostgreSQL` types
//! fail closed at conversion time instead of degrading silently. The
//! module stores no client or pool types.

use std::sync::Arc;

use arrow::array::{
    ArrayRef, BinaryBuilder, BooleanArray, Date32Array, Decimal128Array, FixedSizeBinaryArray,
    FixedSizeBinaryBuilder, Float32Array, Float64Array, Int16Array, Int32Array, Int64Array,
    StringBuilder, TimestampMicrosecondArray,
};
use arrow::datatypes::{DataType, Field, SchemaRef, TimeUnit};
use arrow::record_batch::RecordBatch;
use calc_flow::{ArrowFieldSpec, CalcFlowError, Result};
use tokio_postgres::Row;
use tokio_postgres::types::{FromSql, ToSql, Type as PgType};

/// One discovered relation column.
#[derive(Clone, Debug)]
pub struct PgColumn {
    /// Column name.
    pub name: String,
    /// Resolved `PostgreSQL` type.
    pub data_type: PgType,
    /// Nullability from the catalog.
    pub nullable: bool,
}

/// Builds the Arrow schema for one relation's columns.
///
/// # Errors
///
/// Returns [`CalcFlowError::InvalidArgument`] when a column's
/// `PostgreSQL` type is outside the reviewed matrix.
pub fn arrow_schema(columns: &[PgColumn]) -> Result<SchemaRef> {
    let mut fields = Vec::with_capacity(columns.len());
    for column in columns {
        fields.push(Field::new(
            &column.name,
            arrow_data_type(&column.data_type)?,
            column.nullable,
        ));
    }
    Ok(Arc::new(arrow::datatypes::Schema::new(fields)))
}

/// Maps a `PostgreSQL` type onto the reviewed Arrow type matrix; NUMERIC
/// travels as its exact text form.
///
/// # Errors
///
/// Returns [`CalcFlowError::InvalidArgument`] naming the type for any
/// entry outside the matrix.
pub fn arrow_data_type(data_type: &PgType) -> Result<DataType> {
    let mapped = match data_type.clone() {
        PgType::BOOL => DataType::Boolean,
        PgType::INT2 => DataType::Int16,
        PgType::INT4 => DataType::Int32,
        PgType::INT8 => DataType::Int64,
        PgType::FLOAT4 => DataType::Float32,
        PgType::FLOAT8 => DataType::Float64,
        PgType::TEXT
        | PgType::VARCHAR
        | PgType::BPCHAR
        | PgType::NAME
        | PgType::NUMERIC
        | PgType::JSON
        | PgType::JSONB => DataType::Utf8,
        PgType::BYTEA => DataType::Binary,
        PgType::TIMESTAMP => DataType::Timestamp(TimeUnit::Microsecond, None),
        PgType::TIMESTAMPTZ => DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
        PgType::DATE => DataType::Date32,
        PgType::UUID => DataType::FixedSizeBinary(16),
        other => {
            return Err(CalcFlowError::InvalidArgument {
                field: "column type".into(),
                message: format!(
                    "`PostgreSQL` type {} is outside the reviewed matrix",
                    other.name()
                ),
            });
        }
    };
    Ok(mapped)
}

/// Converts fetched rows into one Arrow record batch.
///
/// # Errors
///
/// Returns the conversion error for any cell outside the matrix.
pub fn record_batch(columns: &[PgColumn], rows: &[Row]) -> Result<RecordBatch> {
    let schema = arrow_schema(columns)?;
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(columns.len());
    for (index, column) in columns.iter().enumerate() {
        arrays.push(column_array(column, rows, index)?);
    }
    RecordBatch::try_new(schema, arrays).map_err(|error| CalcFlowError::InvalidArgument {
        field: "record batch".into(),
        message: error.to_string(),
    })
}

fn column_array(column: &PgColumn, rows: &[Row], index: usize) -> Result<ArrayRef> {
    let name = &column.name;
    match column.data_type {
        PgType::BOOL
        | PgType::INT2
        | PgType::INT4
        | PgType::INT8
        | PgType::FLOAT4
        | PgType::FLOAT8 => scalar_column_array(&column.data_type, rows, index, name),
        PgType::TEXT
        | PgType::VARCHAR
        | PgType::BPCHAR
        | PgType::NAME
        | PgType::NUMERIC
        | PgType::JSON
        | PgType::JSONB
        | PgType::BYTEA => text_or_bytes_column_array(&column.data_type, rows, index, name),
        _ => temporal_or_uuid_column_array(&column.data_type, rows, index, name),
    }
}

fn typed_column_array<B, T>(rows: &[Row], index: usize, name: &str) -> Result<ArrayRef>
where
    B: From<Vec<Option<T>>> + arrow::array::Array + 'static,
    T: for<'a> FromSql<'a>,
{
    let mut values = Vec::with_capacity(rows.len());
    for row in rows {
        let value: Option<T> = row
            .try_get::<_, Option<T>>(index)
            .map_err(cell_error(name))?;
        values.push(value);
    }
    Ok(Arc::new(B::from(values)) as ArrayRef)
}

fn scalar_column_array(
    data_type: &PgType,
    rows: &[Row],
    index: usize,
    name: &str,
) -> Result<ArrayRef> {
    match *data_type {
        PgType::BOOL => typed_column_array::<BooleanArray, bool>(rows, index, name),
        PgType::INT2 => typed_column_array::<Int16Array, i16>(rows, index, name),
        PgType::INT4 => typed_column_array::<Int32Array, i32>(rows, index, name),
        PgType::INT8 => typed_column_array::<Int64Array, i64>(rows, index, name),
        PgType::FLOAT4 => typed_column_array::<Float32Array, f32>(rows, index, name),
        _ => typed_column_array::<Float64Array, f64>(rows, index, name),
    }
}

fn text_or_bytes_column_array(
    data_type: &PgType,
    rows: &[Row],
    index: usize,
    name: &str,
) -> Result<ArrayRef> {
    match *data_type {
        PgType::TEXT | PgType::VARCHAR | PgType::BPCHAR | PgType::NAME => {
            text_array(rows, index, name)
        }
        PgType::NUMERIC => numeric_array(rows, index, name),
        PgType::JSON | PgType::JSONB => json_array(rows, index, name),
        _ => bytea_array(rows, index, name),
    }
}

fn temporal_or_uuid_column_array(
    data_type: &PgType,
    rows: &[Row],
    index: usize,
    name: &str,
) -> Result<ArrayRef> {
    match *data_type {
        PgType::DATE => date_array(rows, index, name),
        PgType::TIMESTAMP => timestamp_array(rows, index, name),
        PgType::TIMESTAMPTZ => timestamptz_array(rows, index, name),
        PgType::UUID => uuid_array(rows, index, name),
        _ => Err(CalcFlowError::InvalidArgument {
            field: format!("column {name}"),
            message: format!(
                "`PostgreSQL` type {} is outside the reviewed matrix",
                data_type.name()
            ),
        }),
    }
}

/// Days since the Unix epoch for one calendar date.
pub(crate) fn epoch_days(date: chrono::NaiveDate) -> i32 {
    let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1).expect("epoch is valid");
    i32::try_from((date - epoch).num_days()).unwrap_or(i32::MAX)
}

/// Parse one pgoutput text-format timestamp (no time zone).
pub(crate) fn parse_timestamp_text(value: &str) -> Result<i64> {
    chrono::NaiveDateTime::parse_from_str(value, "%Y-%m-%d %H:%M:%S%.f")
        .map(|stamp| stamp.and_utc().timestamp_micros())
        .map_err(|_| CalcFlowError::InvalidArgument {
            field: "timestamp".into(),
            message: "invalid timestamp tuple value".into(),
        })
}

/// Parse one pgoutput text-format timestamptz (with time zone).
pub(crate) fn parse_timestamptz_text(value: &str) -> Result<i64> {
    for format in ["%Y-%m-%d %H:%M:%S%.f%#z", "%Y-%m-%d %H:%M:%S%.f %:z"] {
        if let Ok(stamp) = chrono::DateTime::parse_from_str(value, format) {
            return Ok(stamp.timestamp_micros());
        }
    }
    Err(CalcFlowError::InvalidArgument {
        field: "timestamptz".into(),
        message: "invalid timestamptz tuple value".into(),
    })
}

fn text_array(rows: &[Row], index: usize, name: &str) -> Result<ArrayRef> {
    let mut builder = StringBuilder::with_capacity(rows.len(), rows.len().saturating_mul(16));
    for row in rows {
        let value: Option<&str> = row
            .try_get::<_, Option<&str>>(index)
            .map_err(cell_error(name))?;
        builder.append_option(value);
    }
    Ok(Arc::new(builder.finish()) as ArrayRef)
}

fn numeric_array(rows: &[Row], index: usize, name: &str) -> Result<ArrayRef> {
    use std::fmt::Write as _;
    let mut builder = StringBuilder::with_capacity(rows.len(), rows.len().saturating_mul(16));
    let mut scratch = String::with_capacity(32);
    for row in rows {
        let value: Option<rust_decimal::Decimal> = row
            .try_get::<_, Option<rust_decimal::Decimal>>(index)
            .map_err(cell_error(name))?;
        if let Some(value) = value {
            scratch.clear();
            let _ = write!(scratch, "{value}");
            builder.append_value(&scratch);
        } else {
            builder.append_null();
        }
    }
    Ok(Arc::new(builder.finish()) as ArrayRef)
}

fn json_array(rows: &[Row], index: usize, name: &str) -> Result<ArrayRef> {
    let mut builder = StringBuilder::with_capacity(rows.len(), rows.len().saturating_mul(32));
    for row in rows {
        let value: Option<serde_json::Value> = row
            .try_get::<_, Option<serde_json::Value>>(index)
            .map_err(cell_error(name))?;
        match value {
            Some(value) => builder.append_value(value.to_string()),
            None => builder.append_null(),
        }
    }
    Ok(Arc::new(builder.finish()) as ArrayRef)
}

fn bytea_array(rows: &[Row], index: usize, name: &str) -> Result<ArrayRef> {
    let mut builder = BinaryBuilder::with_capacity(rows.len(), rows.len().saturating_mul(16));
    for row in rows {
        let value: Option<&[u8]> = row
            .try_get::<_, Option<&[u8]>>(index)
            .map_err(cell_error(name))?;
        builder.append_option(value);
    }
    Ok(Arc::new(builder.finish()) as ArrayRef)
}

fn date_array(rows: &[Row], index: usize, name: &str) -> Result<ArrayRef> {
    let mut values = Vec::with_capacity(rows.len());
    for row in rows {
        let value: Option<chrono::NaiveDate> = row
            .try_get::<_, Option<chrono::NaiveDate>>(index)
            .map_err(cell_error(name))?;
        values.push(value.map(epoch_days));
    }
    Ok(Arc::new(Date32Array::from(values)) as ArrayRef)
}

fn timestamp_array(rows: &[Row], index: usize, name: &str) -> Result<ArrayRef> {
    let mut values = Vec::with_capacity(rows.len());
    for row in rows {
        let value: Option<chrono::NaiveDateTime> = row
            .try_get::<_, Option<chrono::NaiveDateTime>>(index)
            .map_err(cell_error(name))?;
        values.push(value.map(|stamp| stamp.and_utc().timestamp_micros()));
    }
    Ok(Arc::new(TimestampMicrosecondArray::from(values)) as ArrayRef)
}

fn timestamptz_array(rows: &[Row], index: usize, name: &str) -> Result<ArrayRef> {
    let mut values = Vec::with_capacity(rows.len());
    for row in rows {
        let value: Option<chrono::DateTime<chrono::Utc>> = row
            .try_get::<_, Option<chrono::DateTime<chrono::Utc>>>(index)
            .map_err(cell_error(name))?;
        values.push(value.map(|stamp| stamp.timestamp_micros()));
    }
    Ok(Arc::new(TimestampMicrosecondArray::from(values).with_timezone("UTC")) as ArrayRef)
}

fn uuid_array(rows: &[Row], index: usize, name: &str) -> Result<ArrayRef> {
    let mut builder = FixedSizeBinaryBuilder::with_capacity(rows.len(), 16);
    for row in rows {
        let value: Option<uuid::Uuid> = row
            .try_get::<_, Option<uuid::Uuid>>(index)
            .map_err(cell_error(name))?;
        match value {
            Some(id) => {
                let _ = builder.append_value(id.as_bytes());
            }
            None => builder.append_null(),
        }
    }
    Ok(Arc::new(builder.finish()) as ArrayRef)
}

fn cell_error(column: &str) -> impl Fn(tokio_postgres::Error) -> CalcFlowError + '_ {
    move |error| CalcFlowError::InvalidArgument {
        field: format!("column {column}"),
        message: error.to_string(),
    }
}

/// One cell extracted from an Arrow array, ready for parameterized
/// insertion.
#[derive(Clone, Debug, PartialEq)]
pub enum PgValue {
    /// SQL NULL.
    Null,
    /// A boolean cell.
    Boolean(bool),
    /// A 16-bit integer cell.
    Int16(i16),
    /// A 32-bit integer cell.
    Int32(i32),
    /// A 64-bit integer cell.
    Int64(i64),
    /// A 32-bit float cell.
    Float32(f32),
    /// A 64-bit float cell.
    Float64(f64),
    /// A text cell (also carries NUMERIC exact text).
    Text(String),
    /// A binary cell.
    Bytes(Vec<u8>),
    /// An exact decimal within the reviewed 28-digit boundary.
    Numeric(rust_decimal::Decimal),
    /// Days since the Unix epoch.
    Date32(i32),
    /// UTC-naive microseconds since the Unix epoch.
    Timestamp(i64),
    /// UTC microseconds since the Unix epoch.
    TimestampTz(i64),
    /// A UUID cell.
    Uuid(uuid::Uuid),
}

impl PgValue {
    pub(crate) fn write_evidence_json(&self, out: &mut Vec<u8>) {
        if self.write_scalar_evidence(out) || self.write_temporal_evidence(out) {
            return;
        }
        self.write_compound_evidence(out);
    }

    fn write_scalar_evidence(&self, out: &mut Vec<u8>) -> bool {
        use std::io::Write as _;
        match self {
            Self::Null => out.extend_from_slice(br#"{"type":"null","value":null}"#),
            Self::Boolean(true) => out.extend_from_slice(br#"{"type":"bool","value":true}"#),
            Self::Boolean(false) => out.extend_from_slice(br#"{"type":"bool","value":false}"#),
            Self::Int16(v) => {
                let _ = write!(out, r#"{{"type":"i16","value":{v}}}"#);
            }
            Self::Int32(v) => {
                let _ = write!(out, r#"{{"type":"i32","value":{v}}}"#);
            }
            Self::Int64(v) => {
                let _ = write!(out, r#"{{"type":"i64","value":{v}}}"#);
            }
            _ => return false,
        }
        true
    }

    fn write_temporal_evidence(&self, out: &mut Vec<u8>) -> bool {
        use std::io::Write as _;
        match self {
            Self::Float32(v) => {
                let _ = write!(out, r#"{{"type":"f32_bits","value":{}}}"#, v.to_bits());
            }
            Self::Float64(v) => {
                let _ = write!(out, r#"{{"type":"f64_bits","value":{}}}"#, v.to_bits());
            }
            Self::Date32(v) => {
                let _ = write!(out, r#"{{"type":"date32","value":{v}}}"#);
            }
            Self::Timestamp(v) => {
                let _ = write!(out, r#"{{"type":"timestamp_us","value":{v}}}"#);
            }
            Self::TimestampTz(v) => {
                let _ = write!(out, r#"{{"type":"timestamptz_us","value":{v}}}"#);
            }
            _ => return false,
        }
        true
    }

    fn write_compound_evidence(&self, out: &mut Vec<u8>) {
        use std::io::Write as _;
        match self {
            Self::Text(v) => {
                out.extend_from_slice(br#"{"type":"text","value":"#);
                let _ = serde_json::to_writer(&mut *out, v);
                out.push(b'}');
            }
            Self::Bytes(v) => {
                out.extend_from_slice(br#"{"type":"bytes","value":["#);
                for (index, byte) in v.iter().enumerate() {
                    if index > 0 {
                        out.push(b',');
                    }
                    let _ = write!(out, "{byte}");
                }
                out.extend_from_slice(b"]}");
            }
            Self::Numeric(v) => {
                let _ = write!(out, r#"{{"type":"numeric","value":"{v}"}}"#);
            }
            Self::Uuid(v) => {
                let _ = write!(out, r#"{{"type":"uuid","value":"{v}"}}"#);
            }
            _ => unreachable!("scalar and temporal variants already handled"),
        }
    }

    #[cfg(test)]
    pub(crate) fn to_evidence(&self) -> serde_json::Value {
        let (kind, value) = match self {
            Self::Null => ("null", serde_json::Value::Null),
            Self::Boolean(value) => ("bool", serde_json::Value::Bool(*value)),
            Self::Int16(value) => ("i16", serde_json::Value::from(*value)),
            Self::Int32(value) => ("i32", serde_json::Value::from(*value)),
            Self::Int64(value) => ("i64", serde_json::Value::from(*value)),
            Self::Float32(value) => ("f32_bits", serde_json::Value::from(value.to_bits())),
            Self::Float64(value) => ("f64_bits", serde_json::Value::from(value.to_bits())),
            Self::Text(value) => ("text", serde_json::Value::String(value.clone())),
            Self::Bytes(value) => (
                "bytes",
                serde_json::Value::Array(
                    value.iter().copied().map(serde_json::Value::from).collect(),
                ),
            ),
            Self::Numeric(value) => ("numeric", serde_json::Value::String(value.to_string())),
            Self::Date32(value) => ("date32", serde_json::Value::from(*value)),
            Self::Timestamp(value) => ("timestamp_us", serde_json::Value::from(*value)),
            Self::TimestampTz(value) => ("timestamptz_us", serde_json::Value::from(*value)),
            Self::Uuid(value) => ("uuid", serde_json::Value::String(value.to_string())),
        };
        serde_json::json!({"type": kind, "value": value})
    }

    // This is an exhaustive tagged-value decoder; keeping the tag matrix in one
    // place makes the durable evidence contract auditable.
    // #lizard forgives
    pub(crate) fn from_evidence(value: &serde_json::Value) -> Result<Self> {
        let object = value
            .as_object()
            .ok_or_else(|| invalid_evidence("cell evidence must be an object"))?;
        if object.len() != 2 || !object.contains_key("type") || !object.contains_key("value") {
            return Err(invalid_evidence(
                "cell evidence must contain exactly type and value",
            ));
        }
        let kind = object["type"]
            .as_str()
            .ok_or_else(|| invalid_evidence("cell evidence type must be a string"))?;
        let cell = &object["value"];
        match kind {
            "null" if cell.is_null() => Ok(Self::Null),
            "bool" => cell
                .as_bool()
                .map(Self::Boolean)
                .ok_or_else(|| invalid_evidence("bool evidence must be a boolean")),
            "i16" => evidence_i64(cell, "i16")
                .and_then(|value| {
                    i16::try_from(value).map_err(|_| invalid_evidence("i16 overflow"))
                })
                .map(Self::Int16),
            "i32" => evidence_i64(cell, "i32")
                .and_then(|value| {
                    i32::try_from(value).map_err(|_| invalid_evidence("i32 overflow"))
                })
                .map(Self::Int32),
            "i64" => evidence_i64(cell, "i64").map(Self::Int64),
            "f32_bits" => evidence_u64(cell, "f32_bits")
                .and_then(|bits| {
                    u32::try_from(bits).map_err(|_| invalid_evidence("f32 bits overflow"))
                })
                .map(f32::from_bits)
                .map(Self::Float32),
            "f64_bits" => evidence_u64(cell, "f64_bits")
                .map(f64::from_bits)
                .map(Self::Float64),
            "text" => cell
                .as_str()
                .map(|value| Self::Text(value.to_string()))
                .ok_or_else(|| invalid_evidence("text evidence must be a string")),
            "bytes" => {
                let values = cell
                    .as_array()
                    .ok_or_else(|| invalid_evidence("bytes evidence must be an array"))?;
                values
                    .iter()
                    .map(|value| {
                        evidence_u64(value, "byte").and_then(|byte| {
                            u8::try_from(byte).map_err(|_| invalid_evidence("byte overflow"))
                        })
                    })
                    .collect::<Result<Vec<_>>>()
                    .map(Self::Bytes)
            }
            "numeric" => cell
                .as_str()
                .ok_or_else(|| invalid_evidence("numeric evidence must be a string"))
                .and_then(|value| {
                    value
                        .parse::<rust_decimal::Decimal>()
                        .map_err(|_| invalid_evidence("numeric evidence is invalid"))
                })
                .map(Self::Numeric),
            "date32" => evidence_i64(cell, "date32")
                .and_then(|value| {
                    i32::try_from(value).map_err(|_| invalid_evidence("date32 overflow"))
                })
                .map(Self::Date32),
            "timestamp_us" => evidence_i64(cell, "timestamp_us").map(Self::Timestamp),
            "timestamptz_us" => evidence_i64(cell, "timestamptz_us").map(Self::TimestampTz),
            "uuid" => cell
                .as_str()
                .ok_or_else(|| invalid_evidence("uuid evidence must be a string"))
                .and_then(|value| {
                    uuid::Uuid::parse_str(value)
                        .map_err(|_| invalid_evidence("uuid evidence is invalid"))
                })
                .map(Self::Uuid),
            _ => Err(invalid_evidence("unknown or mismatched cell evidence type")),
        }
    }
}

fn evidence_i64(value: &serde_json::Value, field: &str) -> Result<i64> {
    value
        .as_i64()
        .ok_or_else(|| invalid_evidence(&format!("{field} evidence must be an integer")))
}

fn evidence_u64(value: &serde_json::Value, field: &str) -> Result<u64> {
    value
        .as_u64()
        .ok_or_else(|| invalid_evidence(&format!("{field} evidence must be an unsigned integer")))
}

fn invalid_evidence(message: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: "postgresql pre-commit evidence".into(),
        message: message.into(),
    }
}

type ToSqlResult =
    std::result::Result<tokio_postgres::types::IsNull, Box<dyn std::error::Error + Send + Sync>>;

fn pg_value_type_matches(value: &PgValue, ty: &PgType) -> bool {
    match value {
        PgValue::Null => true,
        PgValue::Boolean(_) => ty == &PgType::BOOL,
        PgValue::Int16(_) => ty == &PgType::INT2,
        PgValue::Int32(_) => ty == &PgType::INT4,
        PgValue::Int64(_) => ty == &PgType::INT8,
        PgValue::Float32(_) => ty == &PgType::FLOAT4,
        PgValue::Float64(_) => ty == &PgType::FLOAT8,
        PgValue::Text(_) => {
            ty == &PgType::TEXT
                || ty == &PgType::VARCHAR
                || ty == &PgType::BPCHAR
                || ty == &PgType::NAME
                || ty == &PgType::JSON
                || ty == &PgType::JSONB
                || ty == &PgType::NUMERIC
        }
        PgValue::Bytes(_) => ty == &PgType::BYTEA,
        PgValue::Numeric(_) => ty == &PgType::NUMERIC,
        PgValue::Date32(_) => ty == &PgType::DATE,
        PgValue::Timestamp(_) => ty == &PgType::TIMESTAMP,
        PgValue::TimestampTz(_) => ty == &PgType::TIMESTAMPTZ,
        PgValue::Uuid(_) => ty == &PgType::UUID,
    }
}

impl ToSql for PgValue {
    fn to_sql(
        &self,
        ty: &PgType,
        out: &mut tokio_postgres::types::private::BytesMut,
    ) -> ToSqlResult {
        use tokio_postgres::types::IsNull;
        if !pg_value_type_matches(self, ty) {
            return Err(format!(
                "PostgreSQL parameter type mismatch: expected {ty}, value variant {:?}",
                std::mem::discriminant(self)
            )
            .into());
        }
        match self {
            PgValue::Null => Ok(IsNull::Yes),
            PgValue::Boolean(v) => v.to_sql(&PgType::BOOL, out),
            PgValue::Int16(v) => v.to_sql(&PgType::INT2, out),
            PgValue::Int32(v) => v.to_sql(&PgType::INT4, out),
            PgValue::Int64(v) => v.to_sql(&PgType::INT8, out),
            PgValue::Float32(v) => v.to_sql(&PgType::FLOAT4, out),
            PgValue::Float64(v) => v.to_sql(&PgType::FLOAT8, out),
            PgValue::Text(v) if matches!(ty.clone(), PgType::JSON | PgType::JSONB) => {
                let value: serde_json::Value = serde_json::from_str(v)?;
                value.to_sql(ty, out)
            }
            PgValue::Text(v) if ty == &PgType::NUMERIC => {
                let value: rust_decimal::Decimal = v.parse()?;
                value.to_sql(ty, out)
            }
            PgValue::Text(v) => v.to_sql(&PgType::TEXT, out),
            PgValue::Bytes(v) => v.to_sql(&PgType::BYTEA, out),
            PgValue::Numeric(v) => v.to_sql(&PgType::NUMERIC, out),
            PgValue::Date32(v) => {
                let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1).expect("epoch is valid");
                epoch
                    .checked_add_signed(chrono::Duration::days(i64::from(*v)))
                    .ok_or("date32 value is outside chrono's range")?
                    .to_sql(&PgType::DATE, out)
            }
            PgValue::Timestamp(v) => chrono::DateTime::from_timestamp_micros(*v)
                .ok_or("timestamp value is outside chrono's range")?
                .naive_utc()
                .to_sql(&PgType::TIMESTAMP, out),
            PgValue::TimestampTz(v) => chrono::DateTime::from_timestamp_micros(*v)
                .ok_or("timestamptz value is outside chrono's range")?
                .to_sql(&PgType::TIMESTAMPTZ, out),
            PgValue::Uuid(v) => v.to_sql(&PgType::UUID, out),
        }
    }

    fn accepts(_ty: &PgType) -> bool {
        // `ToSql::accepts` is value-independent for this heterogeneous enum.
        // `to_sql` below validates each non-null value against the exact
        // server-expected type before writing bytes.
        true
    }

    tokio_postgres::types::to_sql_checked!();
}

/// Extracts one cell from a record batch column at the given row.
///
/// # Errors
///
/// Returns [`CalcFlowError::InvalidArgument`] when the column's Arrow
/// type has no reviewed `PostgreSQL` mapping.
#[allow(
    clippy::too_many_lines,
    reason = "one exhaustive Arrow-to-PostgreSQL type matrix stays reviewable as a single dispatch"
)]
pub fn cell_value(column: &dyn arrow::array::Array, row: usize) -> Result<PgValue> {
    use arrow::array::{
        BinaryArray, BooleanArray, Float32Array, Float64Array, Int16Array, Int32Array, Int64Array,
        StringArray,
    };
    if column.is_null(row) {
        return Ok(PgValue::Null);
    }
    let value = match column.data_type() {
        DataType::Boolean => PgValue::Boolean(
            column
                .as_any()
                .downcast_ref::<BooleanArray>()
                .is_some_and(|a| a.value(row)),
        ),
        DataType::Int16 => PgValue::Int16(
            column
                .as_any()
                .downcast_ref::<Int16Array>()
                .map(|a| a.value(row))
                .unwrap_or_default(),
        ),
        DataType::Int32 => PgValue::Int32(
            column
                .as_any()
                .downcast_ref::<Int32Array>()
                .map(|a| a.value(row))
                .unwrap_or_default(),
        ),
        DataType::Int64 => PgValue::Int64(
            column
                .as_any()
                .downcast_ref::<Int64Array>()
                .map(|a| a.value(row))
                .unwrap_or_default(),
        ),
        DataType::Float32 => PgValue::Float32(
            column
                .as_any()
                .downcast_ref::<Float32Array>()
                .map(|a| a.value(row))
                .unwrap_or_default(),
        ),
        DataType::Float64 => PgValue::Float64(
            column
                .as_any()
                .downcast_ref::<Float64Array>()
                .map(|a| a.value(row))
                .unwrap_or_default(),
        ),
        DataType::Utf8 => PgValue::Text(
            column
                .as_any()
                .downcast_ref::<StringArray>()
                .map(|a| a.value(row).to_string())
                .unwrap_or_default(),
        ),
        DataType::Binary => PgValue::Bytes(
            column
                .as_any()
                .downcast_ref::<BinaryArray>()
                .map(|a| a.value(row).to_vec())
                .unwrap_or_default(),
        ),
        DataType::Decimal128(_, scale) if *scale >= 0 => {
            let value = column
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .map(|array| array.value(row))
                .unwrap_or_default();
            let scale = u32::try_from(*scale).map_err(|_| CalcFlowError::InvalidArgument {
                field: "column".into(),
                message: "Decimal128 uses a negative scale unsupported by PostgreSQL".into(),
            })?;
            PgValue::Numeric(
                rust_decimal::Decimal::try_from_i128_with_scale(value, scale).map_err(|_| {
                    CalcFlowError::InvalidArgument {
                        field: "column".into(),
                        message: "Decimal128 value exceeds the PostgreSQL sink's reviewed 28-digit boundary".into(),
                    }
                })?,
            )
        }
        DataType::Date32 => PgValue::Date32(
            column
                .as_any()
                .downcast_ref::<Date32Array>()
                .map(|array| array.value(row))
                .unwrap_or_default(),
        ),
        DataType::Timestamp(TimeUnit::Microsecond, timezone) => {
            let value = column
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()
                .map(|array| array.value(row))
                .unwrap_or_default();
            if timezone.is_some() {
                PgValue::TimestampTz(value)
            } else {
                PgValue::Timestamp(value)
            }
        }
        DataType::FixedSizeBinary(16) => {
            let value = column
                .as_any()
                .downcast_ref::<FixedSizeBinaryArray>()
                .map(|array| array.value(row))
                .unwrap_or_default();
            PgValue::Uuid(uuid::Uuid::from_slice(value).map_err(|_| {
                CalcFlowError::InvalidArgument {
                    field: "column".into(),
                    message: "FixedSizeBinary(16) cell is not a UUID".into(),
                }
            })?)
        }
        other => {
            return Err(CalcFlowError::InvalidArgument {
                field: "column".into(),
                message: format!("Arrow type {other:?} has no reviewed `PostgreSQL` mapping"),
            });
        }
    };
    Ok(value)
}

/// Validates an SQL identifier against the lowercase vocabulary.
///
/// # Errors
///
/// Returns [`CalcFlowError::InvalidArgument`] when the name is not a
/// plain lowercase identifier.
pub fn pg_identifier(name: &str) -> Result<String> {
    let valid = !name.is_empty()
        && name
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_lowercase() || c == '_')
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        && name.len() <= 63;
    if !valid {
        return Err(CalcFlowError::InvalidArgument {
            field: "identifier".into(),
            message: format!("{name:?} is not a lowercase `PostgreSQL` identifier"),
        });
    }
    Ok(name.to_string())
}

/// Validates explicit field specifications as identifiers.
///
/// # Errors
///
/// Returns the identifier error for the first invalid field name.
pub fn pg_identifiers(fields: &[ArrowFieldSpec]) -> Result<Vec<String>> {
    fields
        .iter()
        .map(|field| pg_identifier(&field.name))
        .collect()
}

#[cfg(test)]
mod tests {
    use arrow::array::{
        BinaryArray, BooleanArray, Date32Array, Decimal128Array, FixedSizeBinaryBuilder,
        Float32Array, Float64Array, Int16Array, Int32Array, Int64Array, StringArray,
        TimestampMicrosecondArray, UInt8Array,
    };
    use serde_json::json;
    use tokio_postgres::types::IsNull;

    use super::*;

    fn assert_cell(array: &dyn arrow::array::Array, expected: &PgValue) {
        assert_eq!(&cell_value(array, 0).unwrap(), expected);
    }

    #[test]
    fn reviewed_arrow_cells_convert_to_exact_postgresql_values() {
        assert_cell(&BooleanArray::from(vec![true]), &PgValue::Boolean(true));
        assert_cell(&Int16Array::from(vec![-2]), &PgValue::Int16(-2));
        assert_cell(&Int32Array::from(vec![-3]), &PgValue::Int32(-3));
        assert_cell(&Int64Array::from(vec![-4]), &PgValue::Int64(-4));
        assert_cell(&Float32Array::from(vec![1.25]), &PgValue::Float32(1.25));
        assert_cell(&Float64Array::from(vec![2.5]), &PgValue::Float64(2.5));
        assert_cell(
            &StringArray::from(vec!["exact"]),
            &PgValue::Text("exact".into()),
        );
        assert_cell(
            &BinaryArray::from_vec(vec![b"bytes".as_slice()]),
            &PgValue::Bytes(b"bytes".to_vec()),
        );
        let decimal = Decimal128Array::from(vec![1234_i128])
            .with_precision_and_scale(10, 2)
            .unwrap();
        assert_cell(
            &decimal,
            &PgValue::Numeric(rust_decimal::Decimal::new(1234, 2)),
        );
        assert_cell(&Date32Array::from(vec![20_000]), &PgValue::Date32(20_000));
        assert_cell(
            &TimestampMicrosecondArray::from(vec![42]),
            &PgValue::Timestamp(42),
        );
        assert_cell(
            &TimestampMicrosecondArray::from(vec![43]).with_timezone_utc(),
            &PgValue::TimestampTz(43),
        );
        let id = uuid::Uuid::parse_str("12345678-1234-5678-1234-567812345678").unwrap();
        let mut builder = FixedSizeBinaryBuilder::with_capacity(1, 16);
        builder.append_value(id.as_bytes()).unwrap();
        assert_cell(&builder.finish(), &PgValue::Uuid(id));

        assert_eq!(
            cell_value(&Int64Array::from(vec![None]), 0).unwrap(),
            PgValue::Null
        );
        assert!(cell_value(&UInt8Array::from(vec![1]), 0).is_err());
    }

    #[test]
    fn postgresql_value_evidence_round_trips_every_tag() {
        let id = uuid::Uuid::parse_str("12345678-1234-5678-1234-567812345678").unwrap();
        let values = [
            PgValue::Null,
            PgValue::Boolean(true),
            PgValue::Int16(-2),
            PgValue::Int32(-3),
            PgValue::Int64(-4),
            PgValue::Float32(1.25),
            PgValue::Float64(2.5),
            PgValue::Text("exact".into()),
            PgValue::Bytes(vec![0, 127, 255]),
            PgValue::Numeric(rust_decimal::Decimal::new(1234, 2)),
            PgValue::Date32(20_000),
            PgValue::Timestamp(42),
            PgValue::TimestampTz(43),
            PgValue::Uuid(id),
        ];
        for value in values {
            assert_eq!(PgValue::from_evidence(&value.to_evidence()).unwrap(), value);
        }
    }

    #[test]
    fn postgresql_value_evidence_rejects_malformed_and_overflowing_tags() {
        let invalid = [
            json!(null),
            json!({"type": "null"}),
            json!({"type": 1, "value": null}),
            json!({"type": "null", "value": 1}),
            json!({"type": "bool", "value": 1}),
            json!({"type": "i16", "value": 32768}),
            json!({"type": "i32", "value": 2_147_483_648_i64}),
            json!({"type": "i64", "value": "1"}),
            json!({"type": "f32_bits", "value": 4_294_967_296_u64}),
            json!({"type": "f64_bits", "value": -1}),
            json!({"type": "text", "value": 1}),
            json!({"type": "bytes", "value": "00"}),
            json!({"type": "bytes", "value": [256]}),
            json!({"type": "numeric", "value": "not-decimal"}),
            json!({"type": "date32", "value": 2_147_483_648_i64}),
            json!({"type": "timestamp_us", "value": "1"}),
            json!({"type": "timestamptz_us", "value": "1"}),
            json!({"type": "uuid", "value": "not-a-uuid"}),
            json!({"type": "future", "value": null}),
        ];
        for evidence in invalid {
            assert!(PgValue::from_evidence(&evidence).is_err(), "{evidence}");
        }
    }

    #[test]
    fn postgresql_values_serialize_through_the_reviewed_sql_matrix() {
        let id = uuid::Uuid::parse_str("12345678-1234-5678-1234-567812345678").unwrap();
        let values = [
            (PgValue::Null, PgType::INT8),
            (PgValue::Boolean(true), PgType::BOOL),
            (PgValue::Int16(-2), PgType::INT2),
            (PgValue::Int32(-3), PgType::INT4),
            (PgValue::Int64(-4), PgType::INT8),
            (PgValue::Float32(1.25), PgType::FLOAT4),
            (PgValue::Float64(2.5), PgType::FLOAT8),
            (PgValue::Text("plain".into()), PgType::TEXT),
            (PgValue::Text("{\"ok\":true}".into()), PgType::JSONB),
            (PgValue::Text("12.34".into()), PgType::NUMERIC),
            (PgValue::Bytes(vec![0, 255]), PgType::BYTEA),
            (
                PgValue::Numeric(rust_decimal::Decimal::new(1234, 2)),
                PgType::NUMERIC,
            ),
            (PgValue::Date32(20_000), PgType::DATE),
            (PgValue::Timestamp(42), PgType::TIMESTAMP),
            (PgValue::TimestampTz(43), PgType::TIMESTAMPTZ),
            (PgValue::Uuid(id), PgType::UUID),
        ];
        for (value, data_type) in values {
            let mut buffer = tokio_postgres::types::private::BytesMut::new();
            let result = value.to_sql(&data_type, &mut buffer).unwrap();
            assert_eq!(matches!(result, IsNull::Yes), value == PgValue::Null);
            assert!(PgValue::accepts(&data_type));
        }
        for (value, mismatch) in [
            (PgValue::Int64(4), PgType::TEXT),
            (PgValue::Boolean(true), PgType::INT4),
            (PgValue::Text("12".into()), PgType::INT4),
        ] {
            let mut buffer = tokio_postgres::types::private::BytesMut::new();
            assert!(value.to_sql(&mismatch, &mut buffer).is_err());
        }
        for (value, matched) in [
            (PgValue::Text("12.5".into()), PgType::NUMERIC),
            (PgValue::Text("{\"ok\":true}".into()), PgType::JSONB),
        ] {
            let mut buffer = tokio_postgres::types::private::BytesMut::new();
            assert!(value.to_sql(&matched, &mut buffer).is_ok());
        }
    }

    #[test]
    fn timestamptz_is_accepted_as_core_event_time() {
        let data_type = arrow_data_type(&PgType::TIMESTAMPTZ).unwrap();
        calc_flow::EventTime::import_timestamp(0, &data_type, "event_time").unwrap();
    }

    #[test]
    fn reviewed_postgresql_types_build_the_exact_arrow_schema() {
        let pairs = [
            (PgType::BOOL, DataType::Boolean),
            (PgType::INT2, DataType::Int16),
            (PgType::INT4, DataType::Int32),
            (PgType::INT8, DataType::Int64),
            (PgType::FLOAT4, DataType::Float32),
            (PgType::FLOAT8, DataType::Float64),
            (PgType::TEXT, DataType::Utf8),
            (PgType::VARCHAR, DataType::Utf8),
            (PgType::BPCHAR, DataType::Utf8),
            (PgType::NAME, DataType::Utf8),
            (PgType::NUMERIC, DataType::Utf8),
            (PgType::JSON, DataType::Utf8),
            (PgType::JSONB, DataType::Utf8),
            (PgType::BYTEA, DataType::Binary),
            (
                PgType::TIMESTAMP,
                DataType::Timestamp(TimeUnit::Microsecond, None),
            ),
            (
                PgType::TIMESTAMPTZ,
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            ),
            (PgType::DATE, DataType::Date32),
            (PgType::UUID, DataType::FixedSizeBinary(16)),
        ];
        let columns = pairs
            .iter()
            .enumerate()
            .map(|(index, (data_type, _))| PgColumn {
                name: format!("column_{index}"),
                data_type: data_type.clone(),
                nullable: index % 2 == 0,
            })
            .collect::<Vec<_>>();
        let schema = arrow_schema(&columns).unwrap();
        for (index, (_, expected)) in pairs.iter().enumerate() {
            assert_eq!(schema.field(index).data_type(), expected);
            assert_eq!(schema.field(index).is_nullable(), index % 2 == 0);
        }
        assert!(arrow_data_type(&PgType::OID).is_err());
    }

    #[test]
    fn write_evidence_json_matches_to_evidence_for_every_variant() {
        let variants = [
            PgValue::Null,
            PgValue::Boolean(true),
            PgValue::Boolean(false),
            PgValue::Int16(i16::MIN),
            PgValue::Int32(-42),
            PgValue::Int64(i64::MAX),
            PgValue::Float32(-1.25_f32),
            PgValue::Float32(f32::NAN),
            PgValue::Float64(f64::INFINITY),
            PgValue::Text("hello \"quoted\" \\ \n 字".into()),
            PgValue::Bytes(vec![]),
            PgValue::Bytes(vec![0, 1, 127, 255]),
            PgValue::Numeric("-12345.6789".parse().unwrap()),
            PgValue::Date32(20_000),
            PgValue::Timestamp(1_700_000_000_123_456),
            PgValue::TimestampTz(-1_000_000),
            PgValue::Uuid(uuid::Uuid::nil()),
        ];
        for value in variants {
            let expected = serde_json::to_vec(&value.to_evidence()).unwrap();
            let mut actual = Vec::new();
            value.write_evidence_json(&mut actual);
            assert_eq!(actual, expected, "{value:?}");
        }
    }
}
