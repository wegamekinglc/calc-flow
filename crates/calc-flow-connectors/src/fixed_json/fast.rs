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
use arrow::record_batch::RecordBatch;

const MAX_FAST_FIELDS: usize = 64;
const ERR_JSON: &str = "invalid NDJSON";
const ERR_SCHEMA: &str = "NDJSON does not conform to the declared schema";
const ERR_EMPTY: &str = "NDJSON frame must contain a record";
const ERR_INT_RANGE: &str = "expected a JSON integer in the declared range";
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FastError {
    Invalid(&'static str),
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

struct FastField {
    name: Box<[u8]>,
    ctor: ColCtor,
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
        nullable: field.is_nullable(),
    })
}

pub(super) struct FastSchema {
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
    builders: Vec<Box<dyn FastCol>>,
    scratch: String,
    rows: usize,
    capacity: usize,
    needs_reset: bool,
}

impl FastGroupDecoder {
    pub(super) fn new(schema: &SchemaRef, capacity: usize) -> Option<Self> {
        let fast_schema = FastSchema::compile(schema)?;
        let cap = capacity.clamp(1, 16_384);
        let builders = fast_schema.fields.iter().map(|f| (f.ctor)(cap)).collect();
        Some(Self {
            schema: fast_schema,
            builders,
            scratch: String::new(),
            rows: 0,
            capacity: cap,
            needs_reset: false,
        })
    }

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
        if self.rows == 0 {
            return None;
        }
        let cols: Vec<ArrayRef> = self.builders.iter_mut().map(|b| b.finish()).collect();
        self.rows = 0;
        self.needs_reset = true;
        RecordBatch::try_new(Arc::clone(&self.schema.schema), cols).ok()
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

fn estimated_rows(payload: &[u8], max_rows: usize) -> usize {
    let cap = max_rows.clamp(1, 1024);
    if payload.len() <= 512 {
        let lines = payload.split(|&b| b == b'\n').count().saturating_sub(1);
        return lines.max(1).min(cap);
    }
    (payload.len() / 64).clamp(1, cap)
}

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
        let bytes = self.bytes;
        while self.pos < bytes.len() {
            let b = bytes[self.pos];
            if b == b'"' {
                let slice = &bytes[start..self.pos];
                self.pos += 1;
                return Ok(slice);
            }
            if b == b'\\' {
                return Err(FastError::Fallback);
            }
            if b < 0x20 {
                return Err(FastError::Invalid(ERR_JSON));
            }
            self.pos += 1;
        }
        Err(FastError::Invalid(ERR_JSON))
    }

    fn read_string<'s>(&mut self, scratch: &'s mut String) -> Result<&'s str, FastError>
    where
        'a: 's,
    {
        self.expect_byte(b'"')?;
        let start = self.pos;
        let bytes = self.bytes;
        while self.pos < bytes.len() {
            let b = bytes[self.pos];
            if b == b'"' {
                let slice = &bytes[start..self.pos];
                self.pos += 1;
                return std::str::from_utf8(slice).map_err(|_| FastError::Invalid(ERR_JSON));
            }
            if b == b'\\' {
                return self.read_escaped_string(start, scratch);
            }
            if b < 0x20 {
                return Err(FastError::Invalid(ERR_JSON));
            }
            self.pos += 1;
        }
        Err(FastError::Invalid(ERR_JSON))
    }

    fn scan_plain_str_chunk(&mut self, scratch: &mut String) -> Result<u8, FastError> {
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' || b == b'\\' {
                push_utf8_segment(&self.bytes[start..self.pos], scratch)?;
                self.pos += 1;
                return Ok(b);
            }
            if b < 0x20 {
                return Err(FastError::Invalid(ERR_JSON));
            }
            self.pos += 1;
        }
        Err(FastError::Invalid(ERR_JSON))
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
}
