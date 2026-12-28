//! Bounded binary decoding for one flat Avro record.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanArray, BooleanBuilder, Float32Array, Float32Builder, Float64Array,
    Float64Builder, Int32Array, Int32Builder, Int64Array, Int64Builder, StringArray, StringBuilder,
    new_null_array,
};
use arrow::datatypes::{DataType, SchemaRef};
use arrow::record_batch::RecordBatch;
use serde::Deserialize;
use serde_json::Value;

const MAX_FIELDS: usize = 64;
const MAX_DEFAULT_BYTES: usize = 64 * 1024;
pub(in crate::kafka) type DecodeResult<T> = Result<T, &'static str>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Primitive {
    Bool,
    Int,
    Long,
    Float,
    Double,
    String,
    Bytes,
}

impl Primitive {
    fn avro(name: &str) -> DecodeResult<Self> {
        match name {
            "boolean" => Ok(Self::Bool),
            "int" => Ok(Self::Int),
            "long" => Ok(Self::Long),
            "float" => Ok(Self::Float),
            "double" => Ok(Self::Double),
            "string" => Ok(Self::String),
            "bytes" => Ok(Self::Bytes),
            _ => Err("unsupported Avro field type"),
        }
    }

    fn arrow(data_type: &DataType) -> DecodeResult<Self> {
        match data_type {
            DataType::Boolean => Ok(Self::Bool),
            DataType::Int32 => Ok(Self::Int),
            DataType::Int64 => Ok(Self::Long),
            DataType::Float32 => Ok(Self::Float),
            DataType::Float64 => Ok(Self::Double),
            DataType::Utf8 => Ok(Self::String),
            _ => Err("unsupported Arrow field type for Avro"),
        }
    }

    fn read<'a>(self, wire: &mut &'a [u8]) -> DecodeResult<Datum<'a>> {
        match self {
            Self::Bool => wire_bool(wire),
            Self::Int => wire_int(wire).map(Datum::Int),
            Self::Long => wire_long(wire).map(Datum::Long),
            Self::Float => fixed(wire).map(|raw| Datum::Float(f32::from_le_bytes(raw))),
            Self::Double => fixed(wire).map(|raw| Datum::Double(f64::from_le_bytes(raw))),
            Self::Bytes => borrowed_bytes(wire).map(|_| Datum::Null),
            Self::String => wire_string(wire),
        }
    }
}

#[derive(Clone, Copy)]
enum Datum<'a> {
    Null,
    Bool(bool),
    Int(i32),
    Long(i64),
    Float(f32),
    Double(f64),
    String(&'a str),
}

impl Datum<'_> {
    fn string_bytes(self) -> usize {
        match self {
            Self::String(text) => text.len(),
            _ => 0,
        }
    }
}

fn default_datum(default: &Value, ty: Primitive, nullable: bool) -> DecodeResult<Datum<'_>> {
    if default.is_null() && nullable {
        return Ok(Datum::Null);
    }
    typed_default(default, ty).ok_or("Avro reader default does not match its Arrow field")
}

fn typed_default(default: &Value, ty: Primitive) -> Option<Datum<'_>> {
    match ty {
        Primitive::Bool => default.as_bool().map(Datum::Bool),
        Primitive::Int => default
            .as_i64()
            .and_then(|value| i32::try_from(value).ok())
            .map(Datum::Int),
        Primitive::Long => default.as_i64().map(Datum::Long),
        Primitive::Float => float_default(default).map(Datum::Float),
        Primitive::Double => default.as_f64().map(Datum::Double),
        Primitive::String => default.as_str().map(Datum::String),
        Primitive::Bytes => None,
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "round the JSON number to Arrow Float32 and reject overflow"
)]
fn float_default(value: &Value) -> Option<f32> {
    let value = value.as_f64()? as f32;
    value.is_finite().then_some(value)
}

fn array(ty: &DataType, value: Datum<'_>) -> ArrayRef {
    match value {
        Datum::Null => new_null_array(ty, 1),
        Datum::Bool(v) => Arc::new(BooleanArray::from(vec![v])),
        Datum::Int(v) => int_array(ty, v),
        Datum::Long(v) => Arc::new(Int64Array::from(vec![v])),
        Datum::Float(v) => Arc::new(Float32Array::from(vec![v])),
        Datum::Double(v) => Arc::new(Float64Array::from(vec![v])),
        Datum::String(v) => Arc::new(StringArray::from(vec![v])),
    }
}

fn int_array(ty: &DataType, value: i32) -> ArrayRef {
    if *ty == DataType::Int64 {
        Arc::new(Int64Array::from(vec![i64::from(value)]))
    } else {
        Arc::new(Int32Array::from(vec![value]))
    }
}

fn wire_bool(wire: &mut &[u8]) -> DecodeResult<Datum<'static>> {
    match fixed(wire)? {
        [0] => Ok(Datum::Bool(false)),
        [1] => Ok(Datum::Bool(true)),
        _ => Err("invalid Avro boolean"),
    }
}

fn wire_string<'a>(wire: &mut &'a [u8]) -> DecodeResult<Datum<'a>> {
    std::str::from_utf8(borrowed_bytes(wire)?)
        .map(Datum::String)
        .map_err(|_| "invalid Avro UTF-8")
}

fn wire_long(wire: &mut &[u8]) -> DecodeResult<i64> {
    let mut value = 0u64;
    for shift in (0..=63).step_by(7) {
        let [byte] = fixed(wire)?;
        if shift == 63 && byte > 1 {
            return Err("Avro long exceeds 64 bits");
        }
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok((value >> 1).cast_signed() ^ -((value & 1).cast_signed()));
        }
    }
    Err("invalid Avro long")
}

fn wire_int(wire: &mut &[u8]) -> DecodeResult<i32> {
    i32::try_from(wire_long(wire)?).map_err(|_| "Avro int exceeds 32 bits")
}

fn fixed<const N: usize>(wire: &mut &[u8]) -> DecodeResult<[u8; N]> {
    let (value, rest) = wire
        .split_first_chunk::<N>()
        .ok_or("truncated Avro record")?;
    *wire = rest;
    Ok(*value)
}

fn borrowed_bytes<'a>(wire: &mut &'a [u8]) -> DecodeResult<&'a [u8]> {
    let count =
        usize::try_from(wire_long(wire)?).map_err(|_| "negative or oversized Avro length")?;
    let (value, rest) = wire.split_at_checked(count).ok_or("truncated Avro value")?;
    *wire = rest;
    Ok(value)
}

pub(super) fn valid_fullname(name: &str) -> bool {
    name.split('.').all(valid_name)
}

fn valid_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes
        .next()
        .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

#[derive(Deserialize)]
struct WriterSchema {
    #[serde(rename = "type")]
    kind: String,
    name: String,
    namespace: Option<String>,
    fields: Vec<WriterField>,
}

#[derive(Deserialize)]
struct WriterField {
    name: String,
    #[serde(rename = "type")]
    kind: Value,
}

struct WireType {
    primitive: Primitive,
    null_branch: Option<i64>,
}

impl WireType {
    fn parse(kind: &Value) -> DecodeResult<Self> {
        let (name, null_branch) = if let Some(branches) = kind.as_array() {
            nullable_union(branches)?
        } else {
            (scalar_name(kind)?, None)
        };
        Ok(Self {
            primitive: Primitive::avro(name)?,
            null_branch,
        })
    }

    fn compatible(&self, reader: &ReaderField) -> bool {
        (self.null_branch.is_none() || reader.nullable)
            && (self.primitive == reader.primitive
                || (self.primitive == Primitive::Int && reader.primitive == Primitive::Long))
    }

    fn read<'a>(&self, wire: &mut &'a [u8]) -> DecodeResult<Datum<'a>> {
        if let Some(null_branch) = self.null_branch {
            let branch = wire_long(wire)?;
            if branch == null_branch {
                return Ok(Datum::Null);
            }
            if branch != 1 - null_branch {
                return Err("invalid Avro union index");
            }
        }
        self.primitive.read(wire)
    }
}

fn scalar_name(declaration: &Value) -> DecodeResult<&str> {
    if let Some(name) = declaration.as_str() {
        return Ok(name);
    }
    let object = declaration
        .as_object()
        .ok_or("expected a flat Avro primitive")?;
    if object.contains_key("logicalType") {
        return Err("Avro logical types are unsupported");
    }
    object
        .get("type")
        .and_then(Value::as_str)
        .ok_or("expected a named Avro primitive")
}

fn nullable_union(branches: &[Value]) -> DecodeResult<(&str, Option<i64>)> {
    let [first, second] = branches else {
        return Err("expected a two-branch nullable union");
    };
    match (scalar_name(first)?, scalar_name(second)?) {
        ("null", primitive) => Ok((primitive, Some(0))),
        (primitive, "null") => Ok((primitive, Some(1))),
        _ => Err("expected a two-branch nullable union"),
    }
}

enum OwnedDefault {
    Null,
    Bool(bool),
    Int(i32),
    Long(i64),
    Float(f32),
    Double(f64),
    String(Box<str>),
}

impl OwnedDefault {
    fn from_datum(datum: Datum<'_>) -> Self {
        match datum {
            Datum::Null => Self::Null,
            Datum::Bool(v) => Self::Bool(v),
            Datum::Int(v) => Self::Int(v),
            Datum::Long(v) => Self::Long(v),
            Datum::Float(v) => Self::Float(v),
            Datum::Double(v) => Self::Double(v),
            Datum::String(v) => Self::String(v.into()),
        }
    }

    fn as_datum(&self) -> Datum<'_> {
        match self {
            Self::Null => Datum::Null,
            Self::Bool(v) => Datum::Bool(*v),
            Self::Int(v) => Datum::Int(*v),
            Self::Long(v) => Datum::Long(*v),
            Self::Float(v) => Datum::Float(*v),
            Self::Double(v) => Datum::Double(*v),
            Self::String(v) => Datum::String(v.as_ref()),
        }
    }
}

struct ReaderField {
    primitive: Primitive,
    nullable: bool,
    default: Option<OwnedDefault>,
}

pub(in crate::kafka) struct Reader {
    schema: SchemaRef,
    fields: Vec<ReaderField>,
}

impl Reader {
    pub(in crate::kafka) fn new(
        schema: SchemaRef,
        defaults: BTreeMap<String, Value>,
    ) -> DecodeResult<Self> {
        let mut defaults = defaults;
        if schema.fields().is_empty() || schema.fields().len() > MAX_FIELDS {
            return Err("Avro requires 1 to 64 projected Arrow fields");
        }
        validate_unique_names(schema.fields().iter().map(|field| field.name().as_str()))?;
        let fields = schema
            .fields()
            .iter()
            .map(|field| reader_field(field, defaults.remove(field.name()).as_ref()))
            .collect::<DecodeResult<Vec<_>>>()?;
        if !defaults.is_empty() {
            return Err("Avro reader defaults must name projected Arrow fields");
        }
        Ok(Self { schema, fields })
    }

    pub(super) fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    pub(in crate::kafka) fn compile(
        &self,
        record_name: &str,
        source: &str,
    ) -> DecodeResult<Writer> {
        let schema: WriterSchema =
            serde_json::from_str(source).map_err(|_| "invalid flat Avro record schema")?;
        validate_writer(&schema, record_name)?;
        validate_unique_names(schema.fields.iter().map(|field| field.name.as_str()))?;
        let fields = schema
            .fields
            .into_iter()
            .map(|field| {
                let kind = WireType::parse(&field.kind)?;
                let index = self.projected_index(&field.name, &kind)?;
                Ok((kind, index))
            })
            .collect::<DecodeResult<Vec<_>>>()?;
        self.require_defaults(fields.iter().filter_map(|(_, index)| *index))?;
        Ok(Writer { fields })
    }

    fn require_defaults(&self, indices: impl Iterator<Item = usize>) -> DecodeResult<()> {
        let present = indices.collect::<BTreeSet<_>>();
        if self
            .fields
            .iter()
            .enumerate()
            .any(|(index, field)| field.default.is_none() && !present.contains(&index))
        {
            return Err("Avro writer omitted a projected field without a reader default");
        }
        Ok(())
    }

    fn projected_index(&self, name: &str, kind: &WireType) -> DecodeResult<Option<usize>> {
        let index = self.schema.index_of(name).ok();
        if index.is_some_and(|index| !kind.compatible(&self.fields[index])) {
            return Err("incompatible Avro writer and Arrow field types");
        }
        Ok(index)
    }

    pub(super) fn decode(
        &self,
        writer: &Writer,
        wire: &[u8],
        limit: usize,
    ) -> DecodeResult<RecordBatch> {
        let len = self.fields.len();
        if len <= 16 {
            let mut slots = [None; 16];
            return self.decode_with_slots(writer, wire, limit, &mut slots[..len]);
        }
        let mut slots = [None; MAX_FIELDS];
        self.decode_with_slots(writer, wire, limit, &mut slots[..len])
    }

    fn decode_with_slots<'a>(
        &self,
        writer: &Writer,
        mut wire: &'a [u8],
        limit: usize,
        slots: &mut [Option<Datum<'a>>],
    ) -> DecodeResult<RecordBatch> {
        writer.project_into(&mut wire, slots)?;
        let mut string_bytes = 0_usize;
        let mut arrays = Vec::with_capacity(self.fields.len());
        for (idx, field) in self.fields.iter().enumerate() {
            let value = resolve_slot(field, slots[idx])?;
            string_bytes = string_bytes.saturating_add(value.string_bytes());
            if string_bytes > limit {
                return Err("projected Avro strings exceed the batch byte limit");
            }
            arrays.push(array(self.schema.field(idx).data_type(), value));
        }
        let record = RecordBatch::try_new(Arc::clone(&self.schema), arrays)
            .map_err(|_| "invalid Arrow record from Avro")?;
        if record.get_array_memory_size() > limit {
            return Err("decoded Avro record exceeds the batch byte limit");
        }
        Ok(record)
    }
}

fn resolve_slot<'a>(field: &'a ReaderField, slot: Option<Datum<'a>>) -> DecodeResult<Datum<'a>> {
    if let Some(value) = slot {
        return Ok(value);
    }
    field
        .default
        .as_ref()
        .map(OwnedDefault::as_datum)
        .ok_or("missing Avro reader default")
}

fn validate_unique_names<'a>(names: impl Iterator<Item = &'a str>) -> DecodeResult<()> {
    let mut seen = BTreeSet::new();
    for name in names {
        if !valid_name(name) || !seen.insert(name) {
            return Err("Avro records require unique, valid field names");
        }
    }
    Ok(())
}

fn reader_field(
    field: &arrow::datatypes::Field,
    default: Option<&Value>,
) -> DecodeResult<ReaderField> {
    let primitive = Primitive::arrow(field.data_type())?;
    let owned_default = parse_owned_default(default, primitive, field.is_nullable())?;
    Ok(ReaderField {
        primitive,
        nullable: field.is_nullable(),
        default: owned_default,
    })
}

fn parse_owned_default(
    default: Option<&Value>,
    ty: Primitive,
    nullable: bool,
) -> DecodeResult<Option<OwnedDefault>> {
    let Some(default) = default else {
        return Ok(None);
    };
    let datum = default_datum(default, ty, nullable)?;
    if datum.string_bytes() > MAX_DEFAULT_BYTES / MAX_FIELDS {
        return Err("each Avro reader string default must be at most 1024 bytes");
    }
    Ok(Some(OwnedDefault::from_datum(datum)))
}

fn validate_writer(schema: &WriterSchema, record_name: &str) -> DecodeResult<()> {
    if schema.kind != "record" || schema.fields.len() > MAX_FIELDS {
        return Err("Avro schema must be one flat record with at most 64 fields");
    }
    let name = match (&schema.namespace, schema.name.contains('.')) {
        (Some(namespace), false) if !namespace.is_empty() => format!("{namespace}.{}", schema.name),
        _ => schema.name.clone(),
    };
    if name != record_name {
        return Err("Avro writer record fullname does not match the configured reader");
    }
    Ok(())
}

pub(in crate::kafka) struct Writer {
    fields: Vec<(WireType, Option<usize>)>,
}

impl Writer {
    fn project_into<'a>(
        &self,
        wire: &mut &'a [u8],
        values: &mut [Option<Datum<'a>>],
    ) -> DecodeResult<()> {
        for (kind, index) in &self.fields {
            let value = kind.read(wire)?;
            if let Some(index) = index {
                values[*index] = Some(value);
            }
        }
        if !wire.is_empty() {
            return Err("trailing bytes in Avro record");
        }
        Ok(())
    }
}

enum AvroColBuilder {
    Bool(BooleanBuilder),
    Int32(Int32Builder),
    Int64(Int64Builder),
    Float32(Float32Builder),
    Float64(Float64Builder),
    Utf8(StringBuilder),
}

impl AvroColBuilder {
    fn new(data_type: &DataType, capacity: usize) -> DecodeResult<Self> {
        match data_type {
            DataType::Boolean => Ok(Self::Bool(BooleanBuilder::with_capacity(capacity))),
            DataType::Int32 => Ok(Self::Int32(Int32Builder::with_capacity(capacity))),
            DataType::Int64 => Ok(Self::Int64(Int64Builder::with_capacity(capacity))),
            DataType::Float32 => Ok(Self::Float32(Float32Builder::with_capacity(capacity))),
            DataType::Float64 => Ok(Self::Float64(Float64Builder::with_capacity(capacity))),
            DataType::Utf8 => Ok(Self::Utf8(StringBuilder::with_capacity(
                capacity,
                capacity.saturating_mul(16),
            ))),
            _ => Err("unsupported Arrow field type for Avro"),
        }
    }

    fn fixed_row_bytes(&self) -> usize {
        match self {
            Self::Bool(_) => 1,
            Self::Int32(_) | Self::Float32(_) | Self::Utf8(_) => 4,
            Self::Int64(_) | Self::Float64(_) => 8,
        }
    }

    fn push_null(&mut self) {
        match self {
            Self::Bool(b) => b.append_null(),
            Self::Int32(b) => b.append_null(),
            Self::Int64(b) => b.append_null(),
            Self::Float32(b) => b.append_null(),
            Self::Float64(b) => b.append_null(),
            Self::Utf8(b) => b.append_null(),
        }
    }

    fn push_numeric(&mut self, value: Datum<'_>) -> DecodeResult<()> {
        match (self, value) {
            (Self::Int32(b), Datum::Int(v)) => b.append_value(v),
            (Self::Int64(b), Datum::Long(v)) => b.append_value(v),
            (Self::Int64(b), Datum::Int(v)) => b.append_value(i64::from(v)),
            (Self::Float32(b), Datum::Float(v)) => b.append_value(v),
            (Self::Float64(b), Datum::Double(v)) => b.append_value(v),
            _ => return Err("incompatible Avro datum for Arrow builder"),
        }
        Ok(())
    }

    fn push(&mut self, value: Datum<'_>) -> DecodeResult<()> {
        match (self, value) {
            (builder, Datum::Null) => builder.push_null(),
            (Self::Bool(b), Datum::Bool(v)) => b.append_value(v),
            (Self::Utf8(b), Datum::String(v)) => b.append_value(v),
            (builder, other) => return builder.push_numeric(other),
        }
        Ok(())
    }

    fn finish(&mut self) -> ArrayRef {
        match self {
            Self::Bool(b) => Arc::new(b.finish()),
            Self::Int32(b) => Arc::new(b.finish()),
            Self::Int64(b) => Arc::new(b.finish()),
            Self::Float32(b) => Arc::new(b.finish()),
            Self::Float64(b) => Arc::new(b.finish()),
            Self::Utf8(b) => Arc::new(b.finish()),
        }
    }

    fn reset(&mut self, capacity: usize) {
        match self {
            Self::Bool(b) => *b = BooleanBuilder::with_capacity(capacity),
            Self::Int32(b) => *b = Int32Builder::with_capacity(capacity),
            Self::Int64(b) => *b = Int64Builder::with_capacity(capacity),
            Self::Float32(b) => *b = Float32Builder::with_capacity(capacity),
            Self::Float64(b) => *b = Float64Builder::with_capacity(capacity),
            Self::Utf8(b) => {
                *b = StringBuilder::with_capacity(capacity, capacity.saturating_mul(16));
            }
        }
    }
}

pub(in crate::kafka) struct AvroGroupDecoder {
    reader: Arc<Reader>,
    builders: Vec<AvroColBuilder>,
    capacity: usize,
    row_fixed_bytes: usize,
    rows: usize,
    string_bytes: usize,
    needs_reset: bool,
}

impl AvroGroupDecoder {
    pub(in crate::kafka) fn new(reader: Arc<Reader>, capacity: usize) -> DecodeResult<Self> {
        let cap = capacity.clamp(1, 1024);
        let builders = reader
            .schema
            .fields()
            .iter()
            .map(|field| AvroColBuilder::new(field.data_type(), cap))
            .collect::<DecodeResult<Vec<_>>>()?;
        let row_fixed_bytes = builders
            .iter()
            .map(AvroColBuilder::fixed_row_bytes)
            .fold(0_usize, usize::saturating_add);
        Ok(Self {
            reader,
            builders,
            capacity: cap,
            row_fixed_bytes,
            rows: 0,
            string_bytes: 0,
            needs_reset: false,
        })
    }

    pub(in crate::kafka) fn reader(&self) -> &Arc<Reader> {
        &self.reader
    }

    pub(in crate::kafka) fn estimated_bytes(&self) -> usize {
        self.rows
            .saturating_mul(self.row_fixed_bytes)
            .saturating_add(self.string_bytes)
    }

    fn reset_if_needed(&mut self) {
        if self.needs_reset {
            for builder in &mut self.builders {
                builder.reset(self.capacity);
            }
            self.needs_reset = false;
        }
    }

    fn resolve_row_datums<'a>(
        fields: &'a [ReaderField],
        slots: &[Option<Datum<'a>>],
        current_string_bytes: usize,
        limit: usize,
    ) -> DecodeResult<([Datum<'a>; MAX_FIELDS], usize)> {
        let mut resolved = [Datum::Null; MAX_FIELDS];
        let mut added_strings = 0_usize;
        for (idx, field) in fields.iter().enumerate() {
            let value = resolve_slot(field, slots[idx])?;
            added_strings = added_strings.saturating_add(value.string_bytes());
            if current_string_bytes.saturating_add(added_strings) > limit {
                return Err("projected Avro strings exceed the batch byte limit");
            }
            resolved[idx] = value;
        }
        Ok((resolved, added_strings))
    }

    pub(in crate::kafka) fn push_record(
        &mut self,
        writer: &Writer,
        mut wire: &[u8],
        limit: usize,
    ) -> DecodeResult<()> {
        self.reset_if_needed();
        let len = self.reader.fields.len();
        let mut slots = [None; MAX_FIELDS];
        writer.project_into(&mut wire, &mut slots[..len])?;
        let (resolved, added_strings) =
            Self::resolve_row_datums(&self.reader.fields, &slots[..len], self.string_bytes, limit)?;
        for (idx, builder) in self.builders.iter_mut().enumerate() {
            builder.push(resolved[idx])?;
        }
        self.rows += 1;
        self.string_bytes = self.string_bytes.saturating_add(added_strings);
        Ok(())
    }

    pub(in crate::kafka) fn flush(&mut self) -> Option<RecordBatch> {
        if self.rows == 0 {
            return None;
        }
        let columns: Vec<ArrayRef> = self
            .builders
            .iter_mut()
            .map(AvroColBuilder::finish)
            .collect();
        self.rows = 0;
        self.string_bytes = 0;
        self.needs_reset = true;
        RecordBatch::try_new(Arc::clone(&self.reader.schema), columns).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::{Field, Schema};

    fn reader() -> Reader {
        Reader::new(
            Arc::new(Schema::new(vec![
                Field::new("text", DataType::Utf8, true),
                Field::new("id", DataType::Int64, false),
            ])),
            BTreeMap::from([("text".into(), Value::from("fallback"))]),
        )
        .unwrap()
    }

    #[test]
    fn writer_ids_normalize_reorder_additions_null_and_explicit_reader_default() {
        let reader = reader();
        let old = reader
            .compile(
                "Event",
                r#"{"type":"record","name":"Event","fields":[{"name":"id","type":"int"}]}"#,
            )
            .unwrap();
        let evolved = reader.compile("Event", r#"{"type":"record","name":"Event","fields":[{"name":"extra","type":"bytes"},{"name":"text","type":["string","null"]},{"name":"id","type":"long"}]}"#).unwrap();
        let projected = |schema, bytes| reader.decode(schema, bytes, 4096).unwrap();
        let first = projected(&old, &[13]); // -7
        let second = projected(&evolved, &[2, b'Z', 2, 100]); // null, 50
        assert_eq!(
            first
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .value(0),
            "fallback"
        );
        assert!(second.column(0).is_null(0));
        assert_eq!(
            second
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(0),
            50
        );
        assert_eq!(first.schema(), second.schema());
    }

    #[test]
    fn standard_object_form_primitives_decode_as_their_string_forms() {
        let reader = reader();
        for (union, trailing, expected) in [
            (
                r#"[{"type":"null"},{"type":"string"}]"#,
                &[2, 2, b'v'][..],
                Some("v"),
            ),
            (r#"["string",{"type":"null"}]"#, &[2][..], None),
            (
                r#"["null",{"type":"string","doc":"plain text"}]"#,
                &[2, 2, b'v'][..],
                Some("v"),
            ),
        ] {
            let writer = reader.compile(
                "Event",
                &format!(r#"{{"type":"record","name":"Event","fields":[{{"name":"id","type":{{"type":"long"}}}},{{"name":"text","type":{union}}}]}}"#),
            ).unwrap();
            let wire = [&[84][..], trailing].concat();
            let decoded = reader.decode(&writer, &wire, 4096).unwrap();
            let text = decoded
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            let id = decoded
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            assert_eq!(text.iter().next().unwrap(), expected);
            assert_eq!(id.value(0), 42);
        }
    }

    #[test]
    fn object_form_rejects_logical_container_and_reference_types() {
        let reader = reader();
        for field_type in [
            r#"{"type":"string","logicalType":"uuid"}"#,
            r#"["null",{"type":"string","logicalType":"uuid"}]"#,
            r#"[{"type":"null","logicalType":null},"string"]"#,
            r#"{"type":"array","items":"string"}"#,
            r#"{"type":"record","name":"Child","fields":[]}"#,
            r#"{"type":"events.Named"}"#,
            r#"{"type":{"type":"string"}}"#,
        ] {
            let result = reader.compile(
                "Event",
                &format!(r#"{{"type":"record","name":"Event","fields":[{{"name":"id","type":"long"}},{{"name":"text","type":{field_type}}}]}}"#),
            );
            assert!(result.is_err(), "{field_type}");
        }
    }

    #[test]
    fn binary_admission_rejects_length_bombs_invalid_unions_and_trailing_bytes() {
        let r = reader();
        let writer = r.compile("Event", r#"{"type":"record","name":"Event","fields":[{"name":"text","type":["null","string"]},{"name":"id","type":"long"}]}"#).unwrap();
        for (wire, detail) in [
            (
                &[2, 0xfe, 0xff, 0xff, 0xff, 0x0f][..],
                "truncated Avro value",
            ),
            (&[2, 1][..], "negative or oversized Avro length"),
            (&[2, 2, 0xff, 0][..], "invalid Avro UTF-8"),
            (&[4, 0][..], "invalid Avro union index"),
            (&[0, 2, 99][..], "trailing bytes"),
        ] {
            assert!(r.decode(&writer, wire, 4096).unwrap_err().contains(detail));
        }
        assert_eq!(
            wire_long(&mut &[0xff; 10][..]),
            Err("Avro long exceeds 64 bits")
        );
        assert_eq!(
            wire_long(&mut &[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 1][..]),
            Ok(i64::MIN)
        );
    }

    #[test]
    fn incompatible_writer_is_rejected_even_when_its_wire_value_could_fit() {
        let r = reader();
        for schema in [
            r#"{"type":"record","name":"Event","fields":[{"name":"id","type":"double"}]}"#,
            r#"{"type":"record","name":"Event","fields":[{"name":"id","type":["null","long"]}]}"#,
            r#"{"type":"record","name":"Event","fields":[{"name":"id","type":{"type":"long","logicalType":"timestamp-micros"}}]}"#,
            r#"{"type":"record","name":"Event","fields":[{"name":"text","type":"string"}]}"#,
            r#"{"type":"record","name":"Different","fields":[{"name":"id","type":"long"}]}"#,
        ] {
            assert!(r.compile("Event", schema).is_err(), "{schema}");
        }
    }

    #[test]
    fn avro_group_decoder_batches_rows_and_preserves_valid_prefix_on_error() {
        let reader = Arc::new(reader());
        let writer = reader
            .compile(
                "Event",
                r#"{"type":"record","name":"Event","fields":[{"name":"id","type":"int"}]}"#,
            )
            .unwrap();
        let mut group = AvroGroupDecoder::new(Arc::clone(&reader), 8).unwrap();
        group.push_record(&writer, &[2], 4096).unwrap(); // 1
        group.push_record(&writer, &[4], 4096).unwrap(); // 2
        // Trailing byte fails atomically without corrupting rows 0..2.
        assert!(group.push_record(&writer, &[6, 99], 4096).is_err());
        let batch = group.flush().unwrap();
        assert_eq!(batch.num_rows(), 2);
        let ids = batch
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(ids.values(), &[1, 2]);
        let texts = batch
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(texts.value(0), "fallback");
        assert_eq!(texts.value(1), "fallback");
    }
}
