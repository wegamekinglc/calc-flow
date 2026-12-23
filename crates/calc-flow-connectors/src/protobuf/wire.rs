//! Compiled direct wire decoder for flat protobuf messages into Arrow columns.
//!
//! Replaces per-message `prost_reflect::DynamicMessage` allocations with a
//! precompiled tag jump table and direct `prost::encoding` decoding into either
//! single-row arrays or reusable multi-row columnar builders.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanArray, BooleanBuilder, Float32Array, Float32Builder, Float64Array,
    Float64Builder, Int32Array, Int32Builder, Int64Array, Int64Builder, StringArray, StringBuilder,
    UInt32Array, UInt32Builder, UInt64Array, UInt64Builder,
};
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use calc_flow::{CalcFlowError, FormatIdentity, Result};
use prost::encoding::{DecodeContext, WireType, decode_key, decode_varint, skip_field};
use prost_reflect::{EnumDescriptor, FieldDescriptor, Kind};

use crate::arrow_schema::codec_error;

const FAST_TAG_LIMIT: usize = 64;
const MAX_STACK_COLS: usize = 64;

#[derive(Clone, Debug)]
pub(super) struct EnumLookup {
    small: Box<[Option<Box<str>>]>,
    extra: BTreeMap<i32, Box<str>>,
    default_name: Box<str>,
}

impl EnumLookup {
    fn from_descriptor(desc: &EnumDescriptor, default_num: i32) -> Self {
        let mut small: Vec<Option<Box<str>>> = vec![None; 32];
        let mut extra = BTreeMap::new();
        for val in desc.values() {
            let num = val.number();
            let name: Box<str> = val.name().into();
            if let Ok(idx) = usize::try_from(num)
                && idx < small.len()
            {
                small[idx] = Some(name);
            } else {
                extra.insert(num, name);
            }
        }
        let default_name = desc
            .get_value(default_num)
            .map(|v| v.name().into())
            .unwrap_or_default();
        Self {
            small: small.into_boxed_slice(),
            extra,
            default_name,
        }
    }

    #[inline]
    fn get(&self, num: i32) -> Option<&str> {
        if let Ok(idx) = usize::try_from(num)
            && idx < self.small.len()
        {
            return self.small[idx].as_deref();
        }
        self.extra.get(&num).map(Box::as_ref)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Int32Mode {
    Varint,
    ZigZag,
    Sfixed32,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Int64Mode {
    Varint,
    ZigZag,
    Sfixed64,
}

#[derive(Clone, Debug)]
enum WireKind {
    Int32(Int32Mode, i32),
    Int64(Int64Mode, i64),
    UInt32(bool, u32),
    UInt64(bool, u64),
    Float32(f32),
    Float64(f64),
    Bool(bool),
    String(Box<str>),
    Enum(Arc<EnumLookup>),
}

#[derive(Clone, Copy)]
enum WireVal<'a> {
    Int32(i32),
    Int64(i64),
    UInt32(u32),
    UInt64(u64),
    Float32(f32),
    Float64(f64),
    Bool(bool),
    Str(&'a str),
    Enum(i32),
}

#[derive(Clone, Copy)]
enum WireError {
    Malformed(&'static str),
    UnknownEnum(i32),
    MissingRequired,
}

#[inline]
fn read_fixed4(buf: &mut &[u8]) -> std::result::Result<[u8; 4], WireError> {
    let (head, rest) = buf
        .split_first_chunk::<4>()
        .ok_or(WireError::Malformed("truncated 32-bit protobuf field"))?;
    *buf = rest;
    Ok(*head)
}

#[inline]
fn read_fixed8(buf: &mut &[u8]) -> std::result::Result<[u8; 8], WireError> {
    let (head, rest) = buf
        .split_first_chunk::<8>()
        .ok_or(WireError::Malformed("truncated 64-bit protobuf field"))?;
    *buf = rest;
    Ok(*head)
}

#[inline]
fn read_varint(wire_type: WireType, buf: &mut &[u8]) -> std::result::Result<u64, WireError> {
    if wire_type != WireType::Varint {
        return Err(WireError::Malformed("unexpected protobuf wire type"));
    }
    decode_varint(buf).map_err(|_| WireError::Malformed("invalid protobuf varint"))
}

#[inline]
fn read_str<'a>(
    wire_type: WireType,
    buf: &mut &'a [u8],
) -> std::result::Result<&'a str, WireError> {
    if wire_type != WireType::LengthDelimited {
        return Err(WireError::Malformed("unexpected protobuf wire type"));
    }
    let raw_len =
        decode_varint(buf).map_err(|_| WireError::Malformed("invalid protobuf string length"))?;
    let len = usize::try_from(raw_len)
        .map_err(|_| WireError::Malformed("protobuf string length overflow"))?;
    let (slice, rest) = buf
        .split_at_checked(len)
        .ok_or(WireError::Malformed("truncated protobuf string field"))?;
    *buf = rest;
    std::str::from_utf8(slice).map_err(|_| WireError::Malformed("invalid UTF-8 in protobuf string"))
}

fn decode_sfixed32(wt: WireType, buf: &mut &[u8]) -> std::result::Result<i32, WireError> {
    if wt != WireType::ThirtyTwoBit {
        return Err(WireError::Malformed("unexpected protobuf wire type"));
    }
    Ok(i32::from_le_bytes(read_fixed4(buf)?))
}

#[allow(clippy::cast_possible_truncation)]
fn decode_int32(
    mode: Int32Mode,
    wt: WireType,
    buf: &mut &[u8],
) -> std::result::Result<i32, WireError> {
    match mode {
        Int32Mode::Varint => read_varint(wt, buf).map(|v| v as i32),
        Int32Mode::ZigZag => read_varint(wt, buf).map(|v| {
            let u = v as u32;
            ((u >> 1).cast_signed()) ^ -((u & 1).cast_signed())
        }),
        Int32Mode::Sfixed32 => decode_sfixed32(wt, buf),
    }
}

fn decode_sfixed64(wt: WireType, buf: &mut &[u8]) -> std::result::Result<i64, WireError> {
    if wt != WireType::SixtyFourBit {
        return Err(WireError::Malformed("unexpected protobuf wire type"));
    }
    Ok(i64::from_le_bytes(read_fixed8(buf)?))
}

fn decode_int64(
    mode: Int64Mode,
    wt: WireType,
    buf: &mut &[u8],
) -> std::result::Result<i64, WireError> {
    match mode {
        Int64Mode::Varint => read_varint(wt, buf).map(u64::cast_signed),
        Int64Mode::ZigZag => {
            read_varint(wt, buf).map(|v| ((v >> 1).cast_signed()) ^ -((v & 1).cast_signed()))
        }
        Int64Mode::Sfixed64 => decode_sfixed64(wt, buf),
    }
}

#[allow(clippy::cast_possible_truncation)]
fn decode_uint32(
    fixed: bool,
    wt: WireType,
    buf: &mut &[u8],
) -> std::result::Result<u32, WireError> {
    if fixed {
        if wt != WireType::ThirtyTwoBit {
            return Err(WireError::Malformed("unexpected protobuf wire type"));
        }
        return Ok(u32::from_le_bytes(read_fixed4(buf)?));
    }
    Ok(read_varint(wt, buf)? as u32)
}

fn decode_uint64(
    fixed: bool,
    wt: WireType,
    buf: &mut &[u8],
) -> std::result::Result<u64, WireError> {
    if fixed {
        if wt != WireType::SixtyFourBit {
            return Err(WireError::Malformed("unexpected protobuf wire type"));
        }
        return Ok(u64::from_le_bytes(read_fixed8(buf)?));
    }
    read_varint(wt, buf)
}

fn decode_f32(wt: WireType, buf: &mut &[u8]) -> std::result::Result<f32, WireError> {
    if wt != WireType::ThirtyTwoBit {
        return Err(WireError::Malformed("unexpected protobuf wire type"));
    }
    Ok(f32::from_le_bytes(read_fixed4(buf)?))
}

fn decode_f64(wt: WireType, buf: &mut &[u8]) -> std::result::Result<f64, WireError> {
    if wt != WireType::SixtyFourBit {
        return Err(WireError::Malformed("unexpected protobuf wire type"));
    }
    Ok(f64::from_le_bytes(read_fixed8(buf)?))
}

trait ProtoCol: Send {
    fn append_val(&mut self, val: WireVal<'_>) -> std::result::Result<(), WireError>;
    fn append_default(&mut self);
    fn append_null(&mut self);
    fn finish(&mut self) -> ArrayRef;
    fn reset(&mut self, cap: usize);
}

struct I32Col(Int32Builder, i32);
impl ProtoCol for I32Col {
    fn append_val(&mut self, val: WireVal<'_>) -> std::result::Result<(), WireError> {
        let WireVal::Int32(v) = val else {
            unreachable!()
        };
        self.0.append_value(v);
        Ok(())
    }
    fn append_default(&mut self) {
        self.0.append_value(self.1);
    }
    fn append_null(&mut self) {
        self.0.append_null();
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.0.finish())
    }
    fn reset(&mut self, cap: usize) {
        self.0 = Int32Builder::with_capacity(cap);
    }
}

struct I64Col(Int64Builder, i64);
impl ProtoCol for I64Col {
    fn append_val(&mut self, val: WireVal<'_>) -> std::result::Result<(), WireError> {
        let WireVal::Int64(v) = val else {
            unreachable!()
        };
        self.0.append_value(v);
        Ok(())
    }
    fn append_default(&mut self) {
        self.0.append_value(self.1);
    }
    fn append_null(&mut self) {
        self.0.append_null();
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.0.finish())
    }
    fn reset(&mut self, cap: usize) {
        self.0 = Int64Builder::with_capacity(cap);
    }
}

struct U32Col(UInt32Builder, u32);
impl ProtoCol for U32Col {
    fn append_val(&mut self, val: WireVal<'_>) -> std::result::Result<(), WireError> {
        let WireVal::UInt32(v) = val else {
            unreachable!()
        };
        self.0.append_value(v);
        Ok(())
    }
    fn append_default(&mut self) {
        self.0.append_value(self.1);
    }
    fn append_null(&mut self) {
        self.0.append_null();
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.0.finish())
    }
    fn reset(&mut self, cap: usize) {
        self.0 = UInt32Builder::with_capacity(cap);
    }
}

struct U64Col(UInt64Builder, u64);
impl ProtoCol for U64Col {
    fn append_val(&mut self, val: WireVal<'_>) -> std::result::Result<(), WireError> {
        let WireVal::UInt64(v) = val else {
            unreachable!()
        };
        self.0.append_value(v);
        Ok(())
    }
    fn append_default(&mut self) {
        self.0.append_value(self.1);
    }
    fn append_null(&mut self) {
        self.0.append_null();
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.0.finish())
    }
    fn reset(&mut self, cap: usize) {
        self.0 = UInt64Builder::with_capacity(cap);
    }
}

struct F32Col(Float32Builder, f32);
impl ProtoCol for F32Col {
    fn append_val(&mut self, val: WireVal<'_>) -> std::result::Result<(), WireError> {
        let WireVal::Float32(v) = val else {
            unreachable!()
        };
        self.0.append_value(v);
        Ok(())
    }
    fn append_default(&mut self) {
        self.0.append_value(self.1);
    }
    fn append_null(&mut self) {
        self.0.append_null();
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.0.finish())
    }
    fn reset(&mut self, cap: usize) {
        self.0 = Float32Builder::with_capacity(cap);
    }
}

struct F64Col(Float64Builder, f64);
impl ProtoCol for F64Col {
    fn append_val(&mut self, val: WireVal<'_>) -> std::result::Result<(), WireError> {
        let WireVal::Float64(v) = val else {
            unreachable!()
        };
        self.0.append_value(v);
        Ok(())
    }
    fn append_default(&mut self) {
        self.0.append_value(self.1);
    }
    fn append_null(&mut self) {
        self.0.append_null();
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.0.finish())
    }
    fn reset(&mut self, cap: usize) {
        self.0 = Float64Builder::with_capacity(cap);
    }
}

struct BoolCol(BooleanBuilder, bool);
impl ProtoCol for BoolCol {
    fn append_val(&mut self, val: WireVal<'_>) -> std::result::Result<(), WireError> {
        let WireVal::Bool(v) = val else {
            unreachable!()
        };
        self.0.append_value(v);
        Ok(())
    }
    fn append_default(&mut self) {
        self.0.append_value(self.1);
    }
    fn append_null(&mut self) {
        self.0.append_null();
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.0.finish())
    }
    fn reset(&mut self, cap: usize) {
        self.0 = BooleanBuilder::with_capacity(cap);
    }
}

struct StrCol(StringBuilder, Box<str>);
impl ProtoCol for StrCol {
    fn append_val(&mut self, val: WireVal<'_>) -> std::result::Result<(), WireError> {
        let WireVal::Str(v) = val else { unreachable!() };
        self.0.append_value(v);
        Ok(())
    }
    fn append_default(&mut self) {
        self.0.append_value(self.1.as_ref());
    }
    fn append_null(&mut self) {
        self.0.append_null();
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.0.finish())
    }
    fn reset(&mut self, cap: usize) {
        self.0 = StringBuilder::with_capacity(cap, cap.saturating_mul(16));
    }
}

struct EnumCol(StringBuilder, Arc<EnumLookup>);
impl ProtoCol for EnumCol {
    fn append_val(&mut self, val: WireVal<'_>) -> std::result::Result<(), WireError> {
        let WireVal::Enum(num) = val else {
            unreachable!()
        };
        let name = self.1.get(num).ok_or(WireError::UnknownEnum(num))?;
        self.0.append_value(name);
        Ok(())
    }
    fn append_default(&mut self) {
        self.0.append_value(self.1.default_name.as_ref());
    }
    fn append_null(&mut self) {
        self.0.append_null();
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.0.finish())
    }
    fn reset(&mut self, cap: usize) {
        self.0 = StringBuilder::with_capacity(cap, cap.saturating_mul(16));
    }
}

impl WireKind {
    fn from_descriptor(field: &FieldDescriptor) -> Option<Self> {
        let default = field.default_value();
        let kind = field.kind();
        int32_wire_kind(&kind, &default)
            .or_else(|| int64_wire_kind(&kind, &default))
            .or_else(|| uint_wire_kind(&kind, &default))
            .or_else(|| float_wire_kind(&kind, &default))
            .or_else(|| text_bool_wire_kind(&kind, &default))
    }

    fn decode<'a>(
        &self,
        wt: WireType,
        buf: &mut &'a [u8],
    ) -> std::result::Result<WireVal<'a>, WireError> {
        match self {
            Self::Int32(m, _) => decode_int32(*m, wt, buf).map(WireVal::Int32),
            Self::Int64(m, _) => decode_int64(*m, wt, buf).map(WireVal::Int64),
            Self::UInt32(f, _) => decode_uint32(*f, wt, buf).map(WireVal::UInt32),
            Self::UInt64(f, _) => decode_uint64(*f, wt, buf).map(WireVal::UInt64),
            _ => self.decode_other(wt, buf),
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn decode_other<'a>(
        &self,
        wt: WireType,
        buf: &mut &'a [u8],
    ) -> std::result::Result<WireVal<'a>, WireError> {
        match self {
            Self::Float32(_) => decode_f32(wt, buf).map(WireVal::Float32),
            Self::Float64(_) => decode_f64(wt, buf).map(WireVal::Float64),
            Self::Bool(_) => read_varint(wt, buf).map(|v| WireVal::Bool(v != 0)),
            Self::String(_) => read_str(wt, buf).map(WireVal::Str),
            Self::Enum(_) => read_varint(wt, buf).map(|v| WireVal::Enum(v as i32)),
            _ => unreachable!(),
        }
    }

    fn make_builder(&self, cap: usize) -> Box<dyn ProtoCol> {
        match self {
            Self::Int32(_, d) => Box::new(I32Col(Int32Builder::with_capacity(cap), *d)),
            Self::Int64(_, d) => Box::new(I64Col(Int64Builder::with_capacity(cap), *d)),
            Self::UInt32(_, d) => Box::new(U32Col(UInt32Builder::with_capacity(cap), *d)),
            Self::UInt64(_, d) => Box::new(U64Col(UInt64Builder::with_capacity(cap), *d)),
            _ => self.make_other_builder(cap),
        }
    }

    fn make_other_builder(&self, cap: usize) -> Box<dyn ProtoCol> {
        match self {
            Self::Float32(d) => Box::new(F32Col(Float32Builder::with_capacity(cap), *d)),
            Self::Float64(d) => Box::new(F64Col(Float64Builder::with_capacity(cap), *d)),
            Self::Bool(d) => Box::new(BoolCol(BooleanBuilder::with_capacity(cap), *d)),
            Self::String(d) => Box::new(StrCol(
                StringBuilder::with_capacity(cap, cap.saturating_mul(16)),
                d.clone(),
            )),
            Self::Enum(table) => Box::new(EnumCol(
                StringBuilder::with_capacity(cap, cap.saturating_mul(16)),
                Arc::clone(table),
            )),
            _ => unreachable!(),
        }
    }

    fn single_value_array(&self, val: WireVal<'_>) -> std::result::Result<ArrayRef, WireError> {
        match (self, val) {
            (Self::Int32(..), WireVal::Int32(v)) => Ok(Arc::new(Int32Array::from(vec![v]))),
            (Self::Int64(..), WireVal::Int64(v)) => Ok(Arc::new(Int64Array::from(vec![v]))),
            (Self::UInt32(..), WireVal::UInt32(v)) => Ok(Arc::new(UInt32Array::from(vec![v]))),
            (Self::UInt64(..), WireVal::UInt64(v)) => Ok(Arc::new(UInt64Array::from(vec![v]))),
            _ => self.single_other_array(val),
        }
    }

    fn single_other_array(&self, val: WireVal<'_>) -> std::result::Result<ArrayRef, WireError> {
        match (self, val) {
            (Self::Float32(_), WireVal::Float32(v)) => Ok(Arc::new(Float32Array::from(vec![v]))),
            (Self::Float64(_), WireVal::Float64(v)) => Ok(Arc::new(Float64Array::from(vec![v]))),
            (Self::Bool(_), WireVal::Bool(v)) => Ok(Arc::new(BooleanArray::from(vec![v]))),
            (Self::String(_), WireVal::Str(v)) => Ok(Arc::new(StringArray::from(vec![v]))),
            (Self::Enum(table), WireVal::Enum(num)) => single_enum_array(table, num),
            _ => unreachable!(),
        }
    }

    fn single_default_array(&self) -> ArrayRef {
        match self {
            Self::Int32(_, d) => Arc::new(Int32Array::from(vec![*d])),
            Self::Int64(_, d) => Arc::new(Int64Array::from(vec![*d])),
            Self::UInt32(_, d) => Arc::new(UInt32Array::from(vec![*d])),
            Self::UInt64(_, d) => Arc::new(UInt64Array::from(vec![*d])),
            _ => self.single_other_default(),
        }
    }

    fn single_other_default(&self) -> ArrayRef {
        match self {
            Self::Float32(d) => Arc::new(Float32Array::from(vec![*d])),
            Self::Float64(d) => Arc::new(Float64Array::from(vec![*d])),
            Self::Bool(d) => Arc::new(BooleanArray::from(vec![*d])),
            Self::String(d) => Arc::new(StringArray::from(vec![d.as_ref()])),
            Self::Enum(table) => Arc::new(StringArray::from(vec![table.default_name.as_ref()])),
            _ => unreachable!(),
        }
    }

    fn single_null_array(&self) -> ArrayRef {
        match self {
            Self::Int32(..) => Arc::new(Int32Array::from(vec![None::<i32>])),
            Self::Int64(..) => Arc::new(Int64Array::from(vec![None::<i64>])),
            Self::UInt32(..) => Arc::new(UInt32Array::from(vec![None::<u32>])),
            Self::UInt64(..) => Arc::new(UInt64Array::from(vec![None::<u64>])),
            _ => self.single_other_null(),
        }
    }

    fn single_other_null(&self) -> ArrayRef {
        match self {
            Self::Float32(_) => Arc::new(Float32Array::from(vec![None::<f32>])),
            Self::Float64(_) => Arc::new(Float64Array::from(vec![None::<f64>])),
            Self::Bool(_) => Arc::new(BooleanArray::from(vec![None::<bool>])),
            Self::String(_) | Self::Enum(_) => Arc::new(StringArray::from(vec![None::<&str>])),
            _ => unreachable!(),
        }
    }
}

fn single_enum_array(table: &EnumLookup, num: i32) -> std::result::Result<ArrayRef, WireError> {
    let name = table.get(num).ok_or(WireError::UnknownEnum(num))?;
    Ok(Arc::new(StringArray::from(vec![name])))
}

fn int32_wire_kind(kind: &Kind, default: &prost_reflect::Value) -> Option<WireKind> {
    let mode = match kind {
        Kind::Int32 => Int32Mode::Varint,
        Kind::Sint32 => Int32Mode::ZigZag,
        Kind::Sfixed32 => Int32Mode::Sfixed32,
        _ => return None,
    };
    default.as_i32().map(|d| WireKind::Int32(mode, d))
}

fn int64_wire_kind(kind: &Kind, default: &prost_reflect::Value) -> Option<WireKind> {
    let mode = match kind {
        Kind::Int64 => Int64Mode::Varint,
        Kind::Sint64 => Int64Mode::ZigZag,
        Kind::Sfixed64 => Int64Mode::Sfixed64,
        _ => return None,
    };
    default.as_i64().map(|d| WireKind::Int64(mode, d))
}

fn uint_wire_kind(kind: &Kind, default: &prost_reflect::Value) -> Option<WireKind> {
    match kind {
        Kind::Uint32 => default.as_u32().map(|d| WireKind::UInt32(false, d)),
        Kind::Fixed32 => default.as_u32().map(|d| WireKind::UInt32(true, d)),
        Kind::Uint64 => default.as_u64().map(|d| WireKind::UInt64(false, d)),
        Kind::Fixed64 => default.as_u64().map(|d| WireKind::UInt64(true, d)),
        _ => None,
    }
}

fn float_wire_kind(kind: &Kind, default: &prost_reflect::Value) -> Option<WireKind> {
    match kind {
        Kind::Float => default.as_f32().map(WireKind::Float32),
        Kind::Double => default.as_f64().map(WireKind::Float64),
        _ => None,
    }
}

fn text_bool_wire_kind(kind: &Kind, default: &prost_reflect::Value) -> Option<WireKind> {
    match kind {
        Kind::Bool => default.as_bool().map(WireKind::Bool),
        Kind::String => default.as_str().map(|s| WireKind::String(s.into())),
        Kind::Enum(desc) => default
            .as_enum_number()
            .map(|n| WireKind::Enum(Arc::new(EnumLookup::from_descriptor(desc, n)))),
        _ => None,
    }
}

#[derive(Debug)]
struct CompiledField {
    name: Box<str>,
    kind: WireKind,
    nullable: bool,
    supports_presence: bool,
    oneof_group: Option<u16>,
}

#[derive(Clone, Copy, Debug)]
enum TagAction {
    Field(u16),
    ClearOneof(u16),
}

#[derive(Debug)]
pub(super) struct CompiledProtoPlan {
    schema: SchemaRef,
    fields: Box<[CompiledField]>,
    fast_tags: [Option<TagAction>; FAST_TAG_LIMIT + 1],
    extra_tags: BTreeMap<u32, TagAction>,
}

impl CompiledProtoPlan {
    pub(super) fn compile(
        schema: SchemaRef,
        descriptors: &[(FieldDescriptor, bool)],
    ) -> Option<Self> {
        let mut fields = Vec::with_capacity(descriptors.len());
        let mut fast_tags = [None; FAST_TAG_LIMIT + 1];
        let mut extra_tags = BTreeMap::new();
        let mut oneof_map: BTreeMap<String, u16> = BTreeMap::new();
        let mut projected_nums = Vec::with_capacity(descriptors.len());

        for (idx, (desc, nullable)) in descriptors.iter().enumerate() {
            let kind = WireKind::from_descriptor(desc)?;
            let oneof_group = resolve_oneof_group(desc, &mut oneof_map);
            let col_idx = u16::try_from(idx).ok()?;
            register_tag(
                desc.number(),
                TagAction::Field(col_idx),
                &mut fast_tags,
                &mut extra_tags,
            );
            projected_nums.push(desc.number());
            fields.push(CompiledField {
                name: desc.name().into(),
                kind,
                nullable: *nullable,
                supports_presence: desc.supports_presence(),
                oneof_group,
            });
        }
        register_oneof_clears(
            descriptors,
            &oneof_map,
            &projected_nums,
            &mut fast_tags,
            &mut extra_tags,
        );
        Some(Self {
            schema,
            fields: fields.into_boxed_slice(),
            fast_tags,
            extra_tags,
        })
    }

    #[inline]
    fn lookup_tag(&self, tag: u32) -> Option<TagAction> {
        if let Ok(idx) = usize::try_from(tag)
            && idx <= FAST_TAG_LIMIT
        {
            return self.fast_tags[idx];
        }
        self.extra_tags.get(&tag).copied()
    }

    fn scan_message<'a>(
        &self,
        mut bytes: &'a [u8],
        slots: &mut [Option<WireVal<'a>>],
    ) -> std::result::Result<(), (Option<usize>, WireError)> {
        while !bytes.is_empty() {
            let (tag, wt) = decode_key(&mut bytes)
                .map_err(|_| (None, WireError::Malformed("invalid protobuf tag")))?;
            self.step_tag(tag, wt, &mut bytes, slots)?;
        }
        Ok(())
    }

    fn step_tag<'a>(
        &self,
        tag: u32,
        wt: WireType,
        bytes: &mut &'a [u8],
        slots: &mut [Option<WireVal<'a>>],
    ) -> std::result::Result<(), (Option<usize>, WireError)> {
        match self.lookup_tag(tag) {
            Some(TagAction::Field(idx)) => {
                let col = usize::from(idx);
                let field = &self.fields[col];
                if let Some(group) = field.oneof_group {
                    self.clear_oneof_slots(group, slots);
                }
                let val = field
                    .kind
                    .decode(wt, bytes)
                    .map_err(|err| (Some(col), err))?;
                slots[col] = Some(val);
                Ok(())
            }
            Some(TagAction::ClearOneof(group)) => {
                self.clear_oneof_slots(group, slots);
                skip_wire(wt, tag, bytes)
            }
            None => skip_wire(wt, tag, bytes),
        }
    }

    fn clear_oneof_slots(&self, group: u16, slots: &mut [Option<WireVal<'_>>]) {
        for (idx, field) in self.fields.iter().enumerate() {
            if field.oneof_group == Some(group) {
                slots[idx] = None;
            }
        }
    }

    pub(super) fn decode_single(
        &self,
        identity: &FormatIdentity,
        bytes: &[u8],
    ) -> Result<RecordBatch> {
        let len = self.fields.len();
        if len <= 16 {
            let mut stack = [None; 16];
            return self.decode_single_with_slots(identity, bytes, &mut stack[..len]);
        }
        if len <= MAX_STACK_COLS {
            let mut stack = [None; MAX_STACK_COLS];
            return self.decode_single_with_slots(identity, bytes, &mut stack[..len]);
        }
        let mut heap = vec![None; len];
        self.decode_single_with_slots(identity, bytes, &mut heap)
    }

    fn decode_single_with_slots<'a>(
        &self,
        identity: &FormatIdentity,
        bytes: &'a [u8],
        slots: &mut [Option<WireVal<'a>>],
    ) -> Result<RecordBatch> {
        self.scan_message(bytes, slots)
            .map_err(|(col, err)| self.format_error(identity, col, err))?;
        let mut columns = Vec::with_capacity(self.fields.len());
        for (col, (field, slot)) in self.fields.iter().zip(slots.iter()).enumerate() {
            let array = build_single_col(field, *slot)
                .map_err(|err| self.format_error(identity, Some(col), err))?;
            columns.push(array);
        }
        RecordBatch::try_new(Arc::clone(&self.schema), columns)
            .map_err(|error| codec_error(identity, "decode", &error.to_string()))
    }

    fn format_error(
        &self,
        identity: &FormatIdentity,
        col: Option<usize>,
        err: WireError,
    ) -> CalcFlowError {
        let name = col.map_or("", |i| self.fields[i].name.as_ref());
        match err {
            WireError::Malformed(msg) => codec_error(identity, "decode", msg),
            WireError::UnknownEnum(num) => codec_error(
                identity,
                "decode",
                &format!("field {name:?} carries the unknown enum value {num}"),
            ),
            WireError::MissingRequired => codec_error(
                identity,
                "decode",
                &format!("message omitted the non-nullable field {name:?}"),
            ),
        }
    }
}

fn build_single_col(
    field: &CompiledField,
    slot: Option<WireVal<'_>>,
) -> std::result::Result<ArrayRef, WireError> {
    if let Some(val) = slot {
        return field.kind.single_value_array(val);
    }
    if field.supports_presence {
        return if field.nullable {
            Ok(field.kind.single_null_array())
        } else {
            Err(WireError::MissingRequired)
        };
    }
    Ok(field.kind.single_default_array())
}

fn skip_wire(
    wt: WireType,
    tag: u32,
    bytes: &mut &[u8],
) -> std::result::Result<(), (Option<usize>, WireError)> {
    skip_field(wt, tag, bytes, DecodeContext::default())
        .map_err(|_| (None, WireError::Malformed("invalid protobuf field")))
}

fn register_tag(
    tag: u32,
    action: TagAction,
    fast_tags: &mut [Option<TagAction>; FAST_TAG_LIMIT + 1],
    extra_tags: &mut BTreeMap<u32, TagAction>,
) {
    if let Ok(idx) = usize::try_from(tag)
        && idx <= FAST_TAG_LIMIT
    {
        fast_tags[idx] = Some(action);
    } else {
        extra_tags.insert(tag, action);
    }
}

fn resolve_oneof_group(
    desc: &FieldDescriptor,
    oneof_map: &mut BTreeMap<String, u16>,
) -> Option<u16> {
    let oneof = desc.containing_oneof()?;
    if oneof.is_synthetic() || oneof.fields().len() <= 1 {
        return None;
    }
    let next = u16::try_from(oneof_map.len()).ok()?;
    Some(*oneof_map.entry(oneof.name().to_owned()).or_insert(next))
}

fn register_oneof_clears(
    descriptors: &[(FieldDescriptor, bool)],
    oneof_map: &BTreeMap<String, u16>,
    projected_nums: &[u32],
    fast_tags: &mut [Option<TagAction>; FAST_TAG_LIMIT + 1],
    extra_tags: &mut BTreeMap<u32, TagAction>,
) {
    for (desc, _) in descriptors {
        let Some(oneof) = desc.containing_oneof() else {
            continue;
        };
        let Some(&group) = oneof_map.get(oneof.name()) else {
            continue;
        };
        for member in oneof.fields() {
            if !projected_nums.contains(&member.number()) {
                register_tag(
                    member.number(),
                    TagAction::ClearOneof(group),
                    fast_tags,
                    extra_tags,
                );
            }
        }
    }
}

/// Reusable multi-message columnar decoder for protobuf ready-batching.
pub(crate) struct ProtoGroupDecoder {
    identity: FormatIdentity,
    plan: Arc<CompiledProtoPlan>,
    builders: Vec<Box<dyn ProtoCol>>,
    rows: usize,
    capacity: usize,
    needs_reset: bool,
}

impl ProtoGroupDecoder {
    pub(super) fn new(
        identity: FormatIdentity,
        plan: Arc<CompiledProtoPlan>,
        capacity: usize,
    ) -> Self {
        let cap = capacity.clamp(1, 16_384);
        let builders = plan
            .fields
            .iter()
            .map(|f| f.kind.make_builder(cap))
            .collect();
        Self {
            identity,
            plan,
            builders,
            rows: 0,
            capacity: cap,
            needs_reset: false,
        }
    }

    fn ensure_reset(&mut self) {
        if self.needs_reset {
            for builder in &mut self.builders {
                builder.reset(self.capacity);
            }
            self.needs_reset = false;
        }
    }

    pub(crate) fn push_payload(&mut self, bytes: &[u8]) -> Result<()> {
        self.ensure_reset();
        let len = self.plan.fields.len();
        if len <= 16 {
            let mut stack = [None; 16];
            self.push_with_slots(bytes, &mut stack[..len])?;
        } else if len <= MAX_STACK_COLS {
            let mut stack = [None; MAX_STACK_COLS];
            self.push_with_slots(bytes, &mut stack[..len])?;
        } else {
            let mut heap = vec![None; len];
            self.push_with_slots(bytes, &mut heap)?;
        }
        self.rows += 1;
        Ok(())
    }

    fn push_with_slots<'a>(
        &mut self,
        bytes: &'a [u8],
        slots: &mut [Option<WireVal<'a>>],
    ) -> Result<()> {
        self.plan
            .scan_message(bytes, slots)
            .map_err(|(col, err)| self.plan.format_error(&self.identity, col, err))?;
        for (col, (field, slot)) in self.plan.fields.iter().zip(slots.iter()).enumerate() {
            append_to_builder(field, &mut *self.builders[col], *slot)
                .map_err(|err| self.plan.format_error(&self.identity, Some(col), err))?;
        }
        Ok(())
    }

    pub(crate) fn flush(&mut self) -> Option<RecordBatch> {
        if self.rows == 0 {
            return None;
        }
        let cols: Vec<ArrayRef> = self.builders.iter_mut().map(|b| b.finish()).collect();
        self.rows = 0;
        self.needs_reset = true;
        RecordBatch::try_new(Arc::clone(&self.plan.schema), cols).ok()
    }
}

fn append_to_builder(
    field: &CompiledField,
    builder: &mut dyn ProtoCol,
    slot: Option<WireVal<'_>>,
) -> std::result::Result<(), WireError> {
    if let Some(val) = slot {
        return builder.append_val(val);
    }
    if field.supports_presence {
        return if field.nullable {
            builder.append_null();
            Ok(())
        } else {
            Err(WireError::MissingRequired)
        };
    }
    builder.append_default();
    Ok(())
}
