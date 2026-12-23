//! Single-pass, zero-DOM strict NDJSON to Arrow columnar decoder for flat schemas.

use std::sync::Arc;

use arrow::array::{
    ArrayRef, ArrowPrimitiveType, BooleanBuilder, Float32Builder, Float64Builder,
    LargeStringBuilder, PrimitiveBuilder, StringBuilder,
};
use arrow::datatypes::{
    DataType, Field, Int8Type, Int16Type, Int32Type, Int64Type, SchemaRef, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};

const MAX_FAST_FIELDS: usize = 64;
const ERR_JSON: &str = "invalid NDJSON";
const ERR_SCHEMA: &str = "NDJSON does not conform to the declared schema";
#[cfg(any(
    feature = "kafka",
    feature = "http",
    feature = "websocket",
    feature = "jetstream"
))]
const ERR_EMPTY: &str = "NDJSON frame must contain a record";
const ERR_INT_RANGE: &str = "expected a JSON integer in the declared range";
#[cfg(any(
    feature = "kafka",
    feature = "http",
    feature = "websocket",
    feature = "jetstream"
))]
const ERR_LIMITS: &str = "decoded frame exceeds batch row or byte limits";

const POW10: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

const SIMPLE_ESCAPES: [(u8, char); 8] = [
    (b'"', '"'),
    (b'\\', '\\'),
    (b'/', '/'),
    (b'b', '\u{0008}'),
    (b'f', '\u{000C}'),
    (b'n', '\n'),
    (b'r', '\r'),
    (b't', '\t'),
];

const LO_BITS: u64 = 0x0101_0101_0101_0101;
const HI_BITS: u64 = 0x8080_8080_8080_8080;
const CTRL_LIMIT: u64 = 0x2020_2020_2020_2020;
const QUOTE_MASK: u64 = 0x2222_2222_2222_2222;
const SLASH_MASK: u64 = 0x5C5C_5C5C_5C5C_5C5C;

#[inline]
const fn swar_special_mask(word: u64) -> u64 {
    let has_ctrl = word.wrapping_sub(CTRL_LIMIT) & !word & HI_BITS;
    let xq = word ^ QUOTE_MASK;
    let has_quote = xq.wrapping_sub(LO_BITS) & !xq & HI_BITS;
    let xs = word ^ SLASH_MASK;
    let has_slash = xs.wrapping_sub(LO_BITS) & !xs & HI_BITS;
    has_ctrl | has_quote | has_slash
}

#[inline]
fn find_str_special_ascii(bytes: &[u8], start: usize) -> Option<(usize, bool)> {
    let mut pos = start;
    let mut non_ascii = 0_u64;
    while let Some(chunk) = bytes.get(pos..pos + 8) {
        let word = u64::from_le_bytes(chunk.try_into().expect("8-byte chunk"));
        let mask = swar_special_mask(word);
        if mask != 0 {
            let offset = (mask.trailing_zeros() / 8) as usize;
            let tail_ascii = bytes[pos..pos + offset].iter().all(u8::is_ascii);
            return Some((pos + offset, non_ascii == 0 && tail_ascii));
        }
        non_ascii |= word & HI_BITS;
        pos += 8;
    }
    find_str_special_tail(bytes, pos, non_ascii == 0)
}

#[inline]
fn find_str_special_tail(
    bytes: &[u8],
    mut pos: usize,
    mut all_ascii: bool,
) -> Option<(usize, bool)> {
    while pos < bytes.len() {
        let b = bytes[pos];
        if b == b'"' || b == b'\\' || b < 0x20 {
            return Some((pos, all_ascii));
        }
        all_ascii &= b < 0x80;
        pos += 1;
    }
    None
}

#[inline]
fn find_str_special(bytes: &[u8], start: usize) -> Option<usize> {
    find_str_special_ascii(bytes, start).map(|(pos, _)| pos)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FastError {
    Invalid(&'static str),
    #[cfg(any(
        feature = "kafka",
        feature = "http",
        feature = "websocket",
        feature = "jetstream"
    ))]
    RowLimit,
    Fallback,
}

trait FastCol: Send {
    fn parse_value(
        &mut self,
        cursor: &mut JsonCursor<'_>,
        scratch: &mut String,
    ) -> Result<(), FastError>;
    fn append_null(&mut self);
    fn finish(&mut self) -> ArrayRef;
    fn reset(&mut self, cap: usize);
}

type ColCtor = fn(usize) -> Box<dyn FastCol>;

struct SignedCol<T: ArrowPrimitiveType>(PrimitiveBuilder<T>);

impl<T: ArrowPrimitiveType> FastCol for SignedCol<T>
where
    T::Native: TryFrom<i64>,
{
    fn parse_value(
        &mut self,
        cursor: &mut JsonCursor<'_>,
        _scratch: &mut String,
    ) -> Result<(), FastError> {
        let value = cursor.read_i64()?;
        let narrowed = T::Native::try_from(value).map_err(|_| FastError::Invalid(ERR_INT_RANGE))?;
        self.0.append_value(narrowed);
        Ok(())
    }

    fn append_null(&mut self) {
        self.0.append_null();
    }

    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.0.finish())
    }

    fn reset(&mut self, cap: usize) {
        self.0 = PrimitiveBuilder::with_capacity(cap);
    }
}

struct UnsignedCol<T: ArrowPrimitiveType>(PrimitiveBuilder<T>);

impl<T: ArrowPrimitiveType> FastCol for UnsignedCol<T>
where
    T::Native: TryFrom<u64>,
{
    fn parse_value(
        &mut self,
        cursor: &mut JsonCursor<'_>,
        _scratch: &mut String,
    ) -> Result<(), FastError> {
        let value = cursor.read_u64()?;
        let narrowed = T::Native::try_from(value).map_err(|_| FastError::Invalid(ERR_INT_RANGE))?;
        self.0.append_value(narrowed);
        Ok(())
    }

    fn append_null(&mut self) {
        self.0.append_null();
    }

    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.0.finish())
    }

    fn reset(&mut self, cap: usize) {
        self.0 = PrimitiveBuilder::with_capacity(cap);
    }
}

struct Float32Col(Float32Builder);

impl FastCol for Float32Col {
    fn parse_value(
        &mut self,
        cursor: &mut JsonCursor<'_>,
        _scratch: &mut String,
    ) -> Result<(), FastError> {
        self.0.append_value(cursor.read_f32()?);
        Ok(())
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

struct Float64Col(Float64Builder);

impl FastCol for Float64Col {
    fn parse_value(
        &mut self,
        cursor: &mut JsonCursor<'_>,
        _scratch: &mut String,
    ) -> Result<(), FastError> {
        self.0.append_value(cursor.read_f64()?);
        Ok(())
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

struct BoolCol(BooleanBuilder);

impl FastCol for BoolCol {
    fn parse_value(
        &mut self,
        cursor: &mut JsonCursor<'_>,
        _scratch: &mut String,
    ) -> Result<(), FastError> {
        self.0.append_value(cursor.read_bool()?);
        Ok(())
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

struct Utf8Col(StringBuilder);

impl FastCol for Utf8Col {
    fn parse_value(
        &mut self,
        cursor: &mut JsonCursor<'_>,
        scratch: &mut String,
    ) -> Result<(), FastError> {
        self.0.append_value(cursor.read_string(scratch)?);
        Ok(())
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

struct LargeUtf8Col(LargeStringBuilder);

impl FastCol for LargeUtf8Col {
    fn parse_value(
        &mut self,
        cursor: &mut JsonCursor<'_>,
        scratch: &mut String,
    ) -> Result<(), FastError> {
        self.0.append_value(cursor.read_string(scratch)?);
        Ok(())
    }

    fn append_null(&mut self) {
        self.0.append_null();
    }

    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.0.finish())
    }

    fn reset(&mut self, cap: usize) {
        self.0 = LargeStringBuilder::with_capacity(cap, cap.saturating_mul(16));
    }
}

fn new_signed<T: ArrowPrimitiveType>(cap: usize) -> Box<dyn FastCol>
where
    T::Native: TryFrom<i64>,
{
    Box::new(SignedCol::<T>(PrimitiveBuilder::with_capacity(cap)))
}

fn new_unsigned<T: ArrowPrimitiveType>(cap: usize) -> Box<dyn FastCol>
where
    T::Native: TryFrom<u64>,
{
    Box::new(UnsignedCol::<T>(PrimitiveBuilder::with_capacity(cap)))
}

fn signed_ctor(dt: &DataType) -> Option<ColCtor> {
    match dt {
        DataType::Int8 => Some(new_signed::<Int8Type>),
        DataType::Int16 => Some(new_signed::<Int16Type>),
        DataType::Int32 => Some(new_signed::<Int32Type>),
        DataType::Int64 => Some(new_signed::<Int64Type>),
        _ => None,
    }
}

fn unsigned_ctor(dt: &DataType) -> Option<ColCtor> {
    match dt {
        DataType::UInt8 => Some(new_unsigned::<UInt8Type>),
        DataType::UInt16 => Some(new_unsigned::<UInt16Type>),
        DataType::UInt32 => Some(new_unsigned::<UInt32Type>),
        DataType::UInt64 => Some(new_unsigned::<UInt64Type>),
        _ => None,
    }
}

fn scalar_ctor(dt: &DataType) -> Option<ColCtor> {
    match dt {
        DataType::Float32 => Some(|cap| Box::new(Float32Col(Float32Builder::with_capacity(cap)))),
        DataType::Float64 => Some(|cap| Box::new(Float64Col(Float64Builder::with_capacity(cap)))),
        DataType::Boolean => Some(|cap| Box::new(BoolCol(BooleanBuilder::with_capacity(cap)))),
        DataType::Utf8 => {
            Some(|cap| Box::new(Utf8Col(StringBuilder::with_capacity(cap, cap * 16))))
        }
        DataType::LargeUtf8 => Some(|cap| {
            Box::new(LargeUtf8Col(LargeStringBuilder::with_capacity(
                cap,
                cap * 16,
            )))
        }),
        _ => None,
    }
}

fn col_ctor(dt: &DataType) -> Option<ColCtor> {
    signed_ctor(dt)
        .or_else(|| unsigned_ctor(dt))
        .or_else(|| scalar_ctor(dt))
}

#[cfg(any(feature = "kafka", feature = "file"))]
struct SkipSignedCol(i64, i64);

#[cfg(any(feature = "kafka", feature = "file"))]
impl FastCol for SkipSignedCol {
    fn parse_value(
        &mut self,
        cursor: &mut JsonCursor<'_>,
        _scratch: &mut String,
    ) -> Result<(), FastError> {
        let value = cursor.read_i64()?;
        if value < self.0 || value > self.1 {
            return Err(FastError::Invalid(ERR_INT_RANGE));
        }
        Ok(())
    }

    fn append_null(&mut self) {}

    fn finish(&mut self) -> ArrayRef {
        unreachable!("unprojected column is never materialized")
    }

    fn reset(&mut self, _cap: usize) {}
}

#[cfg(any(feature = "kafka", feature = "file"))]
struct SkipUnsignedCol(u64);

#[cfg(any(feature = "kafka", feature = "file"))]
impl FastCol for SkipUnsignedCol {
    fn parse_value(
        &mut self,
        cursor: &mut JsonCursor<'_>,
        _scratch: &mut String,
    ) -> Result<(), FastError> {
        let value = cursor.read_u64()?;
        if value > self.0 {
            return Err(FastError::Invalid(ERR_INT_RANGE));
        }
        Ok(())
    }

    fn append_null(&mut self) {}

    fn finish(&mut self) -> ArrayRef {
        unreachable!("unprojected column is never materialized")
    }

    fn reset(&mut self, _cap: usize) {}
}

#[cfg(any(feature = "kafka", feature = "file"))]
struct SkipFloat32Col;

#[cfg(any(feature = "kafka", feature = "file"))]
impl FastCol for SkipFloat32Col {
    fn parse_value(
        &mut self,
        cursor: &mut JsonCursor<'_>,
        _scratch: &mut String,
    ) -> Result<(), FastError> {
        let _ = cursor.read_f32()?;
        Ok(())
    }

    fn append_null(&mut self) {}

    fn finish(&mut self) -> ArrayRef {
        unreachable!("unprojected column is never materialized")
    }

    fn reset(&mut self, _cap: usize) {}
}

#[cfg(any(feature = "kafka", feature = "file"))]
struct SkipFloat64Col;

#[cfg(any(feature = "kafka", feature = "file"))]
impl FastCol for SkipFloat64Col {
    fn parse_value(
        &mut self,
        cursor: &mut JsonCursor<'_>,
        _scratch: &mut String,
    ) -> Result<(), FastError> {
        let _ = cursor.read_f64()?;
        Ok(())
    }

    fn append_null(&mut self) {}

    fn finish(&mut self) -> ArrayRef {
        unreachable!("unprojected column is never materialized")
    }

    fn reset(&mut self, _cap: usize) {}
}

#[cfg(any(feature = "kafka", feature = "file"))]
struct SkipBoolCol;

#[cfg(any(feature = "kafka", feature = "file"))]
impl FastCol for SkipBoolCol {
    fn parse_value(
        &mut self,
        cursor: &mut JsonCursor<'_>,
        _scratch: &mut String,
    ) -> Result<(), FastError> {
        let _ = cursor.read_bool()?;
        Ok(())
    }

    fn append_null(&mut self) {}

    fn finish(&mut self) -> ArrayRef {
        unreachable!("unprojected column is never materialized")
    }

    fn reset(&mut self, _cap: usize) {}
}

#[cfg(any(feature = "kafka", feature = "file"))]
struct SkipStrCol;

#[cfg(any(feature = "kafka", feature = "file"))]
impl FastCol for SkipStrCol {
    fn parse_value(
        &mut self,
        cursor: &mut JsonCursor<'_>,
        scratch: &mut String,
    ) -> Result<(), FastError> {
        cursor.skip_string(scratch)
    }

    fn append_null(&mut self) {}

    fn finish(&mut self) -> ArrayRef {
        unreachable!("unprojected column is never materialized")
    }

    fn reset(&mut self, _cap: usize) {}
}

#[cfg(any(feature = "kafka", feature = "file"))]
type SkipCtor = fn() -> Box<dyn FastCol>;

#[cfg(any(feature = "kafka", feature = "file"))]
fn signed_skip_ctor(dt: &DataType) -> Option<SkipCtor> {
    match dt {
        DataType::Int8 => Some(|| Box::new(SkipSignedCol(i64::from(i8::MIN), i64::from(i8::MAX)))),
        DataType::Int16 => {
            Some(|| Box::new(SkipSignedCol(i64::from(i16::MIN), i64::from(i16::MAX))))
        }
        DataType::Int32 => {
            Some(|| Box::new(SkipSignedCol(i64::from(i32::MIN), i64::from(i32::MAX))))
        }
        DataType::Int64 => Some(|| Box::new(SkipSignedCol(i64::MIN, i64::MAX))),
        _ => None,
    }
}

#[cfg(any(feature = "kafka", feature = "file"))]
fn unsigned_skip_ctor(dt: &DataType) -> Option<SkipCtor> {
    match dt {
        DataType::UInt8 => Some(|| Box::new(SkipUnsignedCol(u64::from(u8::MAX)))),
        DataType::UInt16 => Some(|| Box::new(SkipUnsignedCol(u64::from(u16::MAX)))),
        DataType::UInt32 => Some(|| Box::new(SkipUnsignedCol(u64::from(u32::MAX)))),
        DataType::UInt64 => Some(|| Box::new(SkipUnsignedCol(u64::MAX))),
        _ => None,
    }
}

#[cfg(any(feature = "kafka", feature = "file"))]
fn scalar_skip_ctor(dt: &DataType) -> Option<SkipCtor> {
    match dt {
        DataType::Float32 => Some(|| Box::new(SkipFloat32Col)),
        DataType::Float64 => Some(|| Box::new(SkipFloat64Col)),
        DataType::Boolean => Some(|| Box::new(SkipBoolCol)),
        DataType::Utf8 | DataType::LargeUtf8 => Some(|| Box::new(SkipStrCol)),
        _ => None,
    }
}

#[cfg(any(feature = "kafka", feature = "file"))]
fn skip_ctor(dt: &DataType) -> Option<SkipCtor> {
    signed_skip_ctor(dt)
        .or_else(|| unsigned_skip_ctor(dt))
        .or_else(|| scalar_skip_ctor(dt))
}

struct FastField {
    name: Box<[u8]>,
    ctor: ColCtor,
    #[cfg(any(feature = "kafka", feature = "file"))]
    skip_ctor: SkipCtor,
    nullable: bool,
}

fn compile_field(field: &Field) -> Option<FastField> {
    let name = field.name().as_bytes();
    if name.iter().any(|&b| b == b'"' || b == b'\\' || b < 0x20) {
        return None;
    }
    Some(FastField {
        name: name.to_vec().into_boxed_slice(),
        ctor: col_ctor(field.data_type())?,
        #[cfg(any(feature = "kafka", feature = "file"))]
        skip_ctor: skip_ctor(field.data_type())?,
        nullable: field.is_nullable(),
    })
}

pub(super) struct FastSchema {
    #[cfg(any(
        feature = "kafka",
        feature = "http",
        feature = "websocket",
        feature = "jetstream"
    ))]
    schema: SchemaRef,
    fields: Box<[FastField]>,
    required_mask: u64,
    all_mask: u64,
}

impl FastSchema {
    pub(super) fn compile(schema: &SchemaRef) -> Option<Self> {
        let len = schema.fields().len();
        if len == 0 || len > MAX_FAST_FIELDS {
            return None;
        }
        let mut fields = Vec::with_capacity(len);
        let mut required_mask = 0_u64;
        for (idx, field) in schema.fields().iter().enumerate() {
            let compiled = compile_field(field)?;
            if !compiled.nullable {
                required_mask |= 1_u64 << idx;
            }
            fields.push(compiled);
        }
        let all_mask = if len == 64 {
            u64::MAX
        } else {
            (1_u64 << len) - 1
        };
        Some(Self {
            #[cfg(any(
                feature = "kafka",
                feature = "http",
                feature = "websocket",
                feature = "jetstream"
            ))]
            schema: Arc::clone(schema),
            fields: fields.into_boxed_slice(),
            required_mask,
            all_mask,
        })
    }

    #[inline]
    fn find_field(&self, key: &[u8], expected: usize) -> Option<usize> {
        if let Some(field) = self.fields.get(expected)
            && field.name.as_ref() == key
        {
            return Some(expected);
        }
        self.fields
            .iter()
            .position(|field| field.name.as_ref() == key)
    }
}

pub(crate) struct FastGroupDecoder {
    schema: FastSchema,
    output_schema: SchemaRef,
    projection: Option<Box<[usize]>>,
    builders: Vec<Box<dyn FastCol>>,
    scratch: String,
    rows: usize,
    capacity: usize,
    needs_reset: bool,
}

impl FastGroupDecoder {
    #[cfg(any(
        feature = "kafka",
        feature = "http",
        feature = "websocket",
        feature = "jetstream"
    ))]
    pub(super) fn new(schema: &SchemaRef, capacity: usize) -> Option<Self> {
        let fast_schema = FastSchema::compile(schema)?;
        let cap = capacity.clamp(1, 16_384);
        let builders = fast_schema.fields.iter().map(|f| (f.ctor)(cap)).collect();
        Some(Self {
            output_schema: Arc::clone(&fast_schema.schema),
            schema: fast_schema,
            projection: None,
            builders,
            scratch: String::new(),
            rows: 0,
            capacity: cap,
            needs_reset: false,
        })
    }

    #[cfg(any(feature = "kafka", feature = "file"))]
    pub(super) fn new_projected(
        schema: &SchemaRef,
        projection: &[usize],
        capacity: usize,
    ) -> Option<Self> {
        let fast_schema = FastSchema::compile(schema)?;
        let projected_mask = validate_projection(projection, fast_schema.fields.len())?;
        let output_schema = Arc::new(schema.project(projection).ok()?);
        let cap = capacity.clamp(1, 16_384);
        let builders = fast_schema
            .fields
            .iter()
            .enumerate()
            .map(|(idx, f)| {
                if (projected_mask & (1_u64 << idx)) != 0 {
                    (f.ctor)(cap)
                } else {
                    (f.skip_ctor)()
                }
            })
            .collect();
        Some(Self {
            output_schema,
            schema: fast_schema,
            projection: Some(projection.to_vec().into_boxed_slice()),
            builders,
            scratch: String::new(),
            rows: 0,
            capacity: cap,
            needs_reset: false,
        })
    }

    #[cfg(feature = "file")]
    pub(super) fn new_count_only(schema: &SchemaRef, projected: &SchemaRef) -> Option<Self> {
        let fast_schema = FastSchema::compile(schema)?;
        let builders = fast_schema.fields.iter().map(|f| (f.skip_ctor)()).collect();
        Some(Self {
            output_schema: Arc::clone(projected),
            schema: fast_schema,
            projection: Some(Box::new([])),
            builders,
            scratch: String::new(),
            rows: 0,
            capacity: 1,
            needs_reset: false,
        })
    }

    #[cfg(feature = "kafka")]
    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    #[cfg(feature = "file")]
    pub(super) fn discard_partial(&mut self) {
        self.rows = 0;
        self.needs_reset = true;
    }

    #[cfg(feature = "file")]
    pub(super) fn push_single_object(&mut self, line: &[u8]) -> Result<(), FastError> {
        if self.needs_reset {
            for builder in &mut self.builders {
                builder.reset(self.capacity);
            }
            self.needs_reset = false;
        }
        let mut cursor = JsonCursor::new(line);
        cursor.skip_ws();
        self.parse_object(&mut cursor)?;
        cursor.skip_ws();
        if !cursor.is_eof() {
            return Err(FastError::Invalid(ERR_JSON));
        }
        self.rows += 1;
        Ok(())
    }

    #[cfg(any(
        feature = "kafka",
        feature = "http",
        feature = "websocket",
        feature = "jetstream"
    ))]
    pub(super) fn push_payload(
        &mut self,
        payload: &[u8],
        max_rows_remaining: usize,
    ) -> Result<usize, FastError> {
        if self.needs_reset {
            for builder in &mut self.builders {
                builder.reset(self.capacity);
            }
            self.needs_reset = false;
        }
        let mut cursor = JsonCursor::new(payload);
        cursor.skip_ws();
        let mut added = 0_usize;
        while !cursor.is_eof() {
            if added >= max_rows_remaining {
                return Err(FastError::RowLimit);
            }
            self.parse_object(&mut cursor)?;
            added += 1;
            self.rows += 1;
            cursor.skip_ws();
        }
        if added == 0 {
            return Err(FastError::Invalid(ERR_EMPTY));
        }
        Ok(added)
    }

    pub(super) fn flush(&mut self) -> Option<RecordBatch> {
        let rows = self.rows;
        if rows == 0 {
            return None;
        }
        let cols: Vec<ArrayRef> = match &self.projection {
            Some(indices) => indices
                .iter()
                .map(|&idx| finish_bounded(&mut *self.builders[idx], rows))
                .collect(),
            None => self
                .builders
                .iter_mut()
                .map(|b| finish_bounded(&mut **b, rows))
                .collect(),
        };
        self.rows = 0;
        self.needs_reset = true;
        let options = RecordBatchOptions::new().with_row_count(Some(rows));
        RecordBatch::try_new_with_options(Arc::clone(&self.output_schema), cols, &options).ok()
    }

    fn parse_object(&mut self, cursor: &mut JsonCursor<'_>) -> Result<(), FastError> {
        cursor.expect_byte(b'{')?;
        cursor.skip_ws();
        let mut seen = 0_u64;
        if cursor.consume_if(b'}') {
            return self.finish_row(seen);
        }
        let mut expected = 0_usize;
        loop {
            self.parse_entry(cursor, &mut seen, &mut expected)?;
            cursor.skip_ws();
            if cursor.consume_if(b',') {
                cursor.skip_ws();
                continue;
            }
            cursor.expect_byte(b'}')?;
            return self.finish_row(seen);
        }
    }

    fn parse_entry(
        &mut self,
        cursor: &mut JsonCursor<'_>,
        seen: &mut u64,
        expected: &mut usize,
    ) -> Result<(), FastError> {
        let key = cursor.read_key()?;
        let col = self
            .schema
            .find_field(key, *expected)
            .ok_or(FastError::Invalid(ERR_SCHEMA))?;
        let bit = 1_u64 << col;
        if *seen & bit != 0 {
            return Err(FastError::Fallback);
        }
        *seen |= bit;
        *expected = col + 1;
        cursor.skip_ws();
        cursor.expect_byte(b':')?;
        cursor.skip_ws();
        self.parse_field_value(cursor, col)
    }

    fn finish_row(&mut self, seen: u64) -> Result<(), FastError> {
        if (seen & self.schema.required_mask) != self.schema.required_mask {
            return Err(FastError::Invalid(ERR_SCHEMA));
        }
        let mut missing = self.schema.all_mask & !seen;
        while missing != 0 {
            let idx = missing.trailing_zeros() as usize;
            self.builders[idx].append_null();
            missing &= missing - 1;
        }
        Ok(())
    }

    fn parse_field_value(
        &mut self,
        cursor: &mut JsonCursor<'_>,
        col: usize,
    ) -> Result<(), FastError> {
        if cursor.peek() == Some(b'n') {
            cursor.expect_literal(b"null")?;
            if !self.schema.fields[col].nullable {
                return Err(FastError::Invalid(ERR_SCHEMA));
            }
            self.builders[col].append_null();
            return Ok(());
        }
        self.builders[col].parse_value(cursor, &mut self.scratch)
    }
}

fn finish_bounded(col: &mut dyn FastCol, rows: usize) -> ArrayRef {
    let array = col.finish();
    if array.len() > rows {
        array.slice(0, rows)
    } else {
        array
    }
}

#[cfg(any(feature = "kafka", feature = "file"))]
fn validate_projection(projection: &[usize], num_fields: usize) -> Option<u64> {
    if projection.is_empty() {
        return None;
    }
    let mut mask = 0_u64;
    for &idx in projection {
        if idx >= num_fields {
            return None;
        }
        let bit = 1_u64 << idx;
        if (mask & bit) != 0 {
            return None;
        }
        mask |= bit;
    }
    Some(mask)
}

#[cfg(any(
    feature = "kafka",
    feature = "http",
    feature = "websocket",
    feature = "jetstream"
))]
fn estimated_rows(payload: &[u8], max_rows: usize) -> usize {
    let cap = max_rows.clamp(1, 1024);
    if payload.len() <= 512 {
        let lines = payload.split(|&b| b == b'\n').count().saturating_sub(1);
        return lines.max(1).min(cap);
    }
    (payload.len() / 64).clamp(1, cap)
}

#[cfg(any(
    feature = "kafka",
    feature = "http",
    feature = "websocket",
    feature = "jetstream"
))]
pub(super) fn decode_single(
    payload: &[u8],
    schema: &SchemaRef,
    max_rows: usize,
    max_bytes: usize,
) -> Result<RecordBatch, FastError> {
    let cap = estimated_rows(payload, max_rows);
    let mut decoder = FastGroupDecoder::new(schema, cap).ok_or(FastError::Fallback)?;
    decoder.push_payload(payload, max_rows)?;
    let record = decoder.flush().ok_or(FastError::Invalid(ERR_EMPTY))?;
    if record.get_array_memory_size() > max_bytes {
        return Err(FastError::Invalid(ERR_LIMITS));
    }
    Ok(record)
}

struct JsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    #[inline]
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    #[inline]
    const fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn next_byte(&mut self) -> Result<u8, FastError> {
        let b = *self
            .bytes
            .get(self.pos)
            .ok_or(FastError::Invalid(ERR_JSON))?;
        self.pos += 1;
        Ok(b)
    }

    #[inline]
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn consume_if(&mut self, expected: u8) -> bool {
        if self.bytes.get(self.pos) == Some(&expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    #[inline]
    fn expect_byte(&mut self, expected: u8) -> Result<(), FastError> {
        if self.consume_if(expected) {
            Ok(())
        } else {
            Err(FastError::Invalid(ERR_JSON))
        }
    }

    fn expect_literal(&mut self, literal: &[u8]) -> Result<(), FastError> {
        if self.bytes[self.pos..].starts_with(literal) {
            self.pos += literal.len();
            Ok(())
        } else {
            Err(FastError::Invalid(ERR_JSON))
        }
    }

    #[inline]
    fn read_key(&mut self) -> Result<&'a [u8], FastError> {
        self.expect_byte(b'"')?;
        let start = self.pos;
        let stop = find_str_special(self.bytes, start).ok_or(FastError::Invalid(ERR_JSON))?;
        match self.bytes[stop] {
            b'"' => {
                self.pos = stop + 1;
                Ok(&self.bytes[start..stop])
            }
            b'\\' => Err(FastError::Fallback),
            _ => Err(FastError::Invalid(ERR_JSON)),
        }
    }

    fn read_string<'s>(&mut self, scratch: &'s mut String) -> Result<&'s str, FastError>
    where
        'a: 's,
    {
        self.expect_byte(b'"')?;
        let start = self.pos;
        let stop = find_str_special(self.bytes, start).ok_or(FastError::Invalid(ERR_JSON))?;
        self.pos = stop;
        match self.bytes[stop] {
            b'"' => {
                self.pos = stop + 1;
                std::str::from_utf8(&self.bytes[start..stop])
                    .map_err(|_| FastError::Invalid(ERR_JSON))
            }
            b'\\' => self.read_escaped_string(start, scratch),
            _ => Err(FastError::Invalid(ERR_JSON)),
        }
    }

    #[cfg(any(feature = "kafka", feature = "file"))]
    fn skip_string(&mut self, scratch: &mut String) -> Result<(), FastError> {
        self.expect_byte(b'"')?;
        let start = self.pos;
        let (stop, all_ascii) =
            find_str_special_ascii(self.bytes, start).ok_or(FastError::Invalid(ERR_JSON))?;
        self.pos = stop;
        match self.bytes[stop] {
            b'"' => {
                self.pos = stop + 1;
                if !all_ascii {
                    let _ = std::str::from_utf8(&self.bytes[start..stop])
                        .map_err(|_| FastError::Invalid(ERR_JSON))?;
                }
                Ok(())
            }
            b'\\' => self.read_escaped_string(start, scratch).map(drop),
            _ => Err(FastError::Invalid(ERR_JSON)),
        }
    }

    fn scan_plain_str_chunk(&mut self, scratch: &mut String) -> Result<u8, FastError> {
        let start = self.pos;
        let stop = find_str_special(self.bytes, start).ok_or(FastError::Invalid(ERR_JSON))?;
        let b = self.bytes[stop];
        if b < 0x20 {
            return Err(FastError::Invalid(ERR_JSON));
        }
        push_utf8_segment(&self.bytes[start..stop], scratch)?;
        self.pos = stop + 1;
        Ok(b)
    }

    fn read_escaped_string<'s>(
        &mut self,
        start: usize,
        scratch: &'s mut String,
    ) -> Result<&'s str, FastError> {
        scratch.clear();
        push_utf8_segment(&self.bytes[start..self.pos], scratch)?;
        loop {
            if self.scan_plain_str_chunk(scratch)? == b'"' {
                return Ok(scratch.as_str());
            }
            self.decode_escape(scratch)?;
        }
    }

    fn decode_escape(&mut self, scratch: &mut String) -> Result<(), FastError> {
        let esc = self.next_byte()?;
        if esc == b'u' {
            return self.decode_unicode_escape(scratch);
        }
        let ch = SIMPLE_ESCAPES
            .iter()
            .find_map(|&(byte, ch)| (byte == esc).then_some(ch))
            .ok_or(FastError::Invalid(ERR_JSON))?;
        scratch.push(ch);
        Ok(())
    }

    fn decode_unicode_escape(&mut self, scratch: &mut String) -> Result<(), FastError> {
        let code = self.read_hex4()?;
        let ch = if (0xD800..=0xDBFF).contains(&code) {
            self.decode_surrogate_pair(code)?
        } else {
            char::from_u32(u32::from(code)).ok_or(FastError::Invalid(ERR_JSON))?
        };
        scratch.push(ch);
        Ok(())
    }

    fn decode_surrogate_pair(&mut self, high: u16) -> Result<char, FastError> {
        if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
            return Err(FastError::Invalid(ERR_JSON));
        }
        self.pos += 2;
        let low = self.read_hex4()?;
        if !(0xDC00..=0xDFFF).contains(&low) {
            return Err(FastError::Invalid(ERR_JSON));
        }
        let combined = 0x10000 + ((u32::from(high) - 0xD800) << 10) + (u32::from(low) - 0xDC00);
        char::from_u32(combined).ok_or(FastError::Invalid(ERR_JSON))
    }

    fn read_hex4(&mut self) -> Result<u16, FastError> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or(FastError::Invalid(ERR_JSON))?;
        self.pos += 4;
        let mut val = 0_u16;
        for &b in slice {
            let d = hex_digit(b).ok_or(FastError::Invalid(ERR_JSON))?;
            val = (val << 4) | d;
        }
        Ok(val)
    }

    fn read_bool(&mut self) -> Result<bool, FastError> {
        if self.bytes[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(true)
        } else if self.bytes[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(false)
        } else {
            Err(FastError::Invalid(ERR_SCHEMA))
        }
    }

    fn read_i64(&mut self) -> Result<i64, FastError> {
        let neg = self.consume_if(b'-');
        let mag = self.read_strict_uint_digits()?;
        if !neg {
            return i64::try_from(mag).map_err(|_| FastError::Invalid(ERR_INT_RANGE));
        }
        match mag.cmp(&(1_u64 << 63)) {
            std::cmp::Ordering::Equal => Ok(i64::MIN),
            std::cmp::Ordering::Less => Ok(-mag.cast_signed()),
            std::cmp::Ordering::Greater => Err(FastError::Invalid(ERR_INT_RANGE)),
        }
    }

    fn read_u64(&mut self) -> Result<u64, FastError> {
        let neg = self.consume_if(b'-');
        let mag = self.read_strict_uint_digits()?;
        if neg && mag != 0 {
            return Err(FastError::Invalid(ERR_INT_RANGE));
        }
        Ok(mag)
    }

    fn read_strict_uint_digits(&mut self) -> Result<u64, FastError> {
        let first = self.next_byte()?;
        if !first.is_ascii_digit() {
            return Err(FastError::Invalid(ERR_SCHEMA));
        }
        let val = if first == b'0' {
            if self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err(FastError::Invalid(ERR_JSON));
            }
            0
        } else {
            self.read_nonzero_uint(first)?
        };
        if matches!(self.peek(), Some(b'.' | b'e' | b'E')) {
            return Err(FastError::Invalid(ERR_INT_RANGE));
        }
        Ok(val)
    }

    fn read_nonzero_uint(&mut self, first: u8) -> Result<u64, FastError> {
        let mut val = u64::from(first - b'0');
        while let Some(&b) = self.bytes.get(self.pos) {
            if !b.is_ascii_digit() {
                break;
            }
            self.pos += 1;
            val = val
                .checked_mul(10)
                .and_then(|v| v.checked_add(u64::from(b - b'0')))
                .ok_or(FastError::Invalid(ERR_INT_RANGE))?;
        }
        Ok(val)
    }

    fn read_f64(&mut self) -> Result<f64, FastError> {
        let start = self.pos;
        let neg = self.consume_if(b'-');
        let (mantissa, sig_digits, frac_digits, has_exp) = self.scan_number_parts()?;
        if !has_exp && sig_digits <= 15 && frac_digits < POW10.len() {
            #[allow(clippy::cast_precision_loss)]
            let abs_val = (mantissa as f64) / POW10[frac_digits];
            return Ok(if neg { -abs_val } else { abs_val });
        }
        parse_std_f64(&self.bytes[start..self.pos])
    }

    fn read_f32(&mut self) -> Result<f32, FastError> {
        let start = self.pos;
        let _ = self.consume_if(b'-');
        let _ = self.scan_number_parts()?;
        let text = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| FastError::Invalid(ERR_JSON))?;
        let value = text
            .parse::<f32>()
            .map_err(|_| FastError::Invalid(ERR_SCHEMA))?;
        value
            .is_finite()
            .then_some(value)
            .ok_or(FastError::Invalid(ERR_SCHEMA))
    }

    fn scan_number_parts(&mut self) -> Result<(u64, usize, usize, bool), FastError> {
        let (mut mantissa, mut sig) = self.scan_int_part()?;
        let frac = if self.consume_if(b'.') {
            self.scan_frac_part(&mut mantissa, &mut sig)?
        } else {
            0
        };
        let has_exp = matches!(self.peek(), Some(b'e' | b'E'));
        if has_exp {
            self.scan_exp_part()?;
        }
        Ok((mantissa, sig, frac, has_exp))
    }

    fn scan_int_part(&mut self) -> Result<(u64, usize), FastError> {
        let first = self.next_byte()?;
        if !first.is_ascii_digit() {
            return Err(FastError::Invalid(ERR_SCHEMA));
        }
        if first == b'0' {
            if self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err(FastError::Invalid(ERR_JSON));
            }
            return Ok((0, 0));
        }
        Ok(self.scan_nonzero_int(first))
    }

    fn scan_nonzero_int(&mut self, first: u8) -> (u64, usize) {
        let mut mantissa = u64::from(first - b'0');
        let mut sig = 1_usize;
        while let Some(&b) = self.bytes.get(self.pos) {
            if !b.is_ascii_digit() {
                break;
            }
            self.pos += 1;
            sig += 1;
            if sig <= 18 {
                mantissa = mantissa * 10 + u64::from(b - b'0');
            }
        }
        (mantissa, sig)
    }

    fn scan_frac_part(&mut self, mantissa: &mut u64, sig: &mut usize) -> Result<usize, FastError> {
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if !b.is_ascii_digit() {
                break;
            }
            self.pos += 1;
            accum_frac_digit(mantissa, sig, u64::from(b - b'0'));
        }
        let frac = self.pos - start;
        if frac == 0 {
            return Err(FastError::Invalid(ERR_JSON));
        }
        Ok(frac)
    }

    fn scan_exp_part(&mut self) -> Result<(), FastError> {
        self.pos += 1;
        if matches!(self.peek(), Some(b'+' | b'-')) {
            self.pos += 1;
        }
        let start = self.pos;
        while self.peek().is_some_and(|b| b.is_ascii_digit()) {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(FastError::Invalid(ERR_JSON));
        }
        Ok(())
    }
}

#[inline]
fn accum_frac_digit(mantissa: &mut u64, sig: &mut usize, digit: u64) {
    if *sig > 0 || digit != 0 {
        *sig += 1;
        if *sig <= 18 {
            *mantissa = *mantissa * 10 + digit;
        }
    }
}

#[inline]
fn hex_digit(b: u8) -> Option<u16> {
    match b {
        b'0'..=b'9' => Some(u16::from(b - b'0')),
        b'a'..=b'f' => Some(u16::from(b - b'a' + 10)),
        b'A'..=b'F' => Some(u16::from(b - b'A' + 10)),
        _ => None,
    }
}

fn push_utf8_segment(bytes: &[u8], out: &mut String) -> Result<(), FastError> {
    if !bytes.is_empty() {
        let s = std::str::from_utf8(bytes).map_err(|_| FastError::Invalid(ERR_JSON))?;
        out.push_str(s);
    }
    Ok(())
}

fn parse_std_f64(slice: &[u8]) -> Result<f64, FastError> {
    let text = std::str::from_utf8(slice).map_err(|_| FastError::Invalid(ERR_JSON))?;
    let value = text
        .parse::<f64>()
        .map_err(|_| FastError::Invalid(ERR_SCHEMA))?;
    value
        .is_finite()
        .then_some(value)
        .ok_or(FastError::Invalid(ERR_SCHEMA))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::Schema;

    fn all_types_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("i8", DataType::Int8, true),
            Field::new("u8", DataType::UInt8, true),
            Field::new("i64", DataType::Int64, false),
            Field::new("u64", DataType::UInt64, true),
            Field::new("f32", DataType::Float32, true),
            Field::new("f64", DataType::Float64, true),
            Field::new("b", DataType::Boolean, true),
            Field::new("s", DataType::Utf8, true),
            Field::new("ls", DataType::LargeUtf8, true),
        ]))
    }

    #[cfg(any(
        feature = "kafka",
        feature = "http",
        feature = "websocket",
        feature = "jetstream"
    ))]
    #[test]
    fn fast_decoder_rejects_malformed_numbers_strings_and_schema_violations() {
        let schema = all_types_schema();
        let bad_cases: &[&[u8]] = &[
            b"",
            b"   \n\t ",
            b"[]",
            b"{}",
            br#"{"i64":null}"#,
            br#"{"i64":1,"unknown":2}"#,
            br#"{"i64":9223372036854775808}"#,
            br#"{"i64":-9223372036854775809}"#,
            br#"{"i64":1,"i8":200}"#,
            br#"{"i64":1,"u8":-1}"#,
            br#"{"i64":1,"u64":18446744073709551616}"#,
            br#"{"i64":1,"u64":1e2}"#,
            br#"{"i64":1,"f64":01}"#,
            br#"{"i64":1,"f64":1.}"#,
            br#"{"i64":1,"f64":1e}"#,
            br#"{"i64":1,"f64":1e309}"#,
            br#"{"i64":1,"f32":1e40}"#,
            br#"{"i64":1,"b":yes}"#,
            br#"{"i64":1,"s":"unterminated}"#,
            b"{\"i64\":1,\"s\":\"ctrl\x01char\"}",
            br#"{"i64":1,"s":"bad\qescape"}"#,
            br#"{"i64":1,"s":"bad\u123"}"#,
            br#"{"i64":1,"s":"bad\uZZZZ"}"#,
            br#"{"i64":1,"s":"lone\uD83Dhi"}"#,
            br#"{"i64":1,"s":"badlow\uD83D\u0041"}"#,
            b"{\"i64\":1,\"s\":\"\xff\"}",
            b"{\"i64\":1,\"s\":\"a\\n\xff\"}",
            br#"{"i64":1,"s":"a\n"x}"#,
        ];
        for payload in bad_cases {
            let err = decode_single(payload, &schema, 4, 65536).unwrap_err();
            assert!(
                matches!(err, FastError::Invalid(_)),
                "{payload:?} -> {err:?}"
            );
        }
    }

    #[cfg(any(
        feature = "kafka",
        feature = "http",
        feature = "websocket",
        feature = "jetstream"
    ))]
    #[test]
    fn fast_decoder_triggers_fallback_row_limit_byte_limit_and_reuses_reset_buffers() {
        let schema = all_types_schema();
        assert_eq!(
            decode_single(br#"{"i64":1,"i64":2}"#, &schema, 4, 65536).unwrap_err(),
            FastError::Fallback
        );
        assert_eq!(
            decode_single(br#"{"i\u00364":1}"#, &schema, 4, 65536).unwrap_err(),
            FastError::Fallback
        );
        assert_eq!(
            decode_single(b"{\"i64\":1}\n{\"i64\":2}\n", &schema, 1, 65536).unwrap_err(),
            FastError::RowLimit
        );
        assert_eq!(
            decode_single(b"{\"i64\":1}", &schema, 4, 1).unwrap_err(),
            FastError::Invalid(ERR_LIMITS)
        );
        let unsupported = Arc::new(Schema::new(vec![Field::new("bin", DataType::Binary, true)]));
        assert!(FastGroupDecoder::new(&unsupported, 4).is_none());

        let mut dec = FastGroupDecoder::new(&schema, 4).unwrap();
        let row = br#"{"i64":7,"b":false,"f64":12345678901234567890.0,"f32":0.25,"s":"ok\t\r\b\f\/","ls":"a\nb"}"#;
        assert_eq!(dec.push_payload(row, 4).unwrap(), 1);
        assert_eq!(dec.flush().unwrap().num_rows(), 1);
        // Second batch exercises needs_reset path across all FastCol impls.
        assert_eq!(dec.push_payload(br#"{"i64":8}"#, 4).unwrap(), 1);
        assert_eq!(dec.flush().unwrap().num_rows(), 1);
    }

    #[test]
    fn swar_special_scanner_matches_scalar_for_all_256_bytes_and_8_lanes() {
        for lane in 0..8 {
            for byte in 0_u8..=255 {
                let mut buf = [b'a'; 16];
                buf[0] = 0xC3;
                buf[1] = 0xA9;
                buf[8 + lane] = byte;
                let expected_special = byte == b'"' || byte == b'\\' || byte < 0x20;
                let res = find_str_special_ascii(&buf, 0);
                if expected_special {
                    assert_eq!(res, Some((8 + lane, false)), "lane={lane} byte={byte:#x}");
                } else {
                    assert_eq!(res, None, "lane={lane} byte={byte:#x}");
                }
            }
        }
        assert_eq!(
            find_str_special_ascii(b"hello world\"", 0),
            Some((11, true))
        );
        assert_eq!(
            find_str_special_ascii("héllo\"".as_bytes(), 0),
            Some((6, false))
        );
    }

    #[cfg(any(feature = "kafka", feature = "file"))]
    #[test]
    fn projected_decoder_skips_unused_columns_while_validating_strictly() {
        let schema = all_types_schema();
        // Project only [s, i64] (reordered!) while skipping all other 7 columns.
        let mut dec = FastGroupDecoder::new_projected(&schema, &[7, 2], 4).unwrap();
        let row = br#"{"i8":-5,"u8":10,"i64":42,"u64":99,"f32":1.5,"f64":2.5,"b":true,"s":"hi","ls":"ignored-long-ascii-payload-0123456789"}"#;
        #[cfg(feature = "file")]
        dec.push_single_object(row).unwrap();
        #[cfg(not(feature = "file"))]
        assert_eq!(dec.push_payload(row, 4).unwrap(), 1);
        assert_eq!(dec.rows, 1);
        let batch = dec.flush().unwrap();
        assert_eq!(batch.num_columns(), 2);
        assert_eq!(batch.schema().field(0).name(), "s");
        assert_eq!(batch.schema().field(1).name(), "i64");

        // Unprojected columns STILL fail closed on range/syntax/UTF-8 violations.
        for bad in [
            br#"{"i64":1,"i8":999}"#.as_slice(),
            br#"{"i64":1,"u8":300}"#,
            br#"{"i64":1,"f32":1e40}"#,
            br#"{"i64":1,"f64":1e309}"#,
            br#"{"i64":1,"b":123}"#,
            b"{\"i64\":1,\"ls\":\"\xff\"}",
            br#"{"i64":1,"ls":"ok\qbad"}"#,
        ] {
            let mut d = FastGroupDecoder::new_projected(&schema, &[2], 4).unwrap();
            #[cfg(feature = "file")]
            assert!(d.push_single_object(bad).is_err(), "{bad:?}");
            #[cfg(not(feature = "file"))]
            assert!(d.push_payload(bad, 4).is_err(), "{bad:?}");
        }
        // Invalid/duplicate projections cleanly return None.
        assert!(FastGroupDecoder::new_projected(&schema, &[], 4).is_none());
        assert!(FastGroupDecoder::new_projected(&schema, &[2, 2], 4).is_none());
        assert!(FastGroupDecoder::new_projected(&schema, &[99], 4).is_none());
    }
}
