//! Native typed column storage for compact SQL `KeyedState`.
//!
//! Stores fixed-width primitive state and results at their native nullable
//! widths (`Int8..Int64`, `UInt8..UInt64`, `Float32`, `Float64`, `Boolean`)
//! while keeping conservative `ScalarValue` memory-reservation charges
//! unchanged.

use super::{OUTPUT_SCALAR_OVERHEAD, ScalarValue, df_error};
use crate::Result;
use crate::operator::keyed::{ExportValue, GroupId};
use datafusion::arrow::{
    array::{
        ArrayRef, BooleanArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array,
        Int64Array, UInt8Array, UInt16Array, UInt32Array, UInt64Array, new_empty_array,
    },
    datatypes::FieldRef,
};
use std::{borrow::Cow, mem::size_of, sync::Arc};

pub(super) enum SignedColumn {
    I8(Vec<Option<i8>>),
    I16(Vec<Option<i16>>),
    I32(Vec<Option<i32>>),
    I64(Vec<Option<i64>>),
}

pub(super) enum UnsignedColumn {
    U8(Vec<Option<u8>>),
    U16(Vec<Option<u16>>),
    U32(Vec<Option<u32>>),
    U64(Vec<Option<u64>>),
}

pub(super) enum FloatColumn {
    F32(Vec<Option<f32>>),
    F64(Vec<Option<f64>>),
}

pub(super) enum StateColumn {
    Signed(SignedColumn),
    Unsigned(UnsignedColumn),
    Float(FloatColumn),
    Boolean(Vec<Option<bool>>),
    Scalars {
        null: ScalarValue,
        values: Vec<ScalarValue>,
    },
}

#[inline]
fn f32_bits_eq(left: Option<f32>, right: Option<f32>) -> bool {
    match (left, right) {
        (Some(x), Some(y)) => x.to_bits() == y.to_bits(),
        (None, None) => true,
        _ => false,
    }
}

#[inline]
fn f64_bits_eq(left: Option<f64>, right: Option<f64>) -> bool {
    match (left, right) {
        (Some(x), Some(y)) => x.to_bits() == y.to_bits(),
        (None, None) => true,
        _ => false,
    }
}

#[inline]
fn pick_version<T: Copy>(
    cur: &[Option<T>],
    prev: Option<&[Option<T>]>,
    group: GroupId,
    undo_idx: Option<usize>,
) -> Option<T> {
    undo_idx
        .and_then(|idx| prev.map(|p| p[idx]))
        .unwrap_or(cur[group.index()])
}

fn build_group_array<T, A>(values: &[Option<T>], groups: &[GroupId]) -> ArrayRef
where
    T: Copy,
    A: FromIterator<Option<T>> + datafusion::arrow::array::Array + 'static,
{
    Arc::new(
        groups
            .iter()
            .map(|group| values[group.index()])
            .collect::<A>(),
    )
}

fn build_seed_array<T, A>(values: &[Option<T>], slots: &[usize]) -> ArrayRef
where
    T: Copy,
    A: FromIterator<Option<T>> + datafusion::arrow::array::Array + 'static,
{
    Arc::new(slots.iter().map(|&slot| values[slot]).collect::<A>())
}

fn build_version_array<T, A>(
    cur: &[Option<T>],
    prev: Option<&[Option<T>]>,
    versions: &[(GroupId, Option<usize>)],
) -> ArrayRef
where
    T: Copy,
    A: FromIterator<Option<T>> + datafusion::arrow::array::Array + 'static,
{
    Arc::new(
        versions
            .iter()
            .map(|&(g, u)| pick_version(cur, prev, g, u))
            .collect::<A>(),
    )
}

impl SignedColumn {
    fn empty_like(&self) -> Self {
        match self {
            Self::I8(_) => Self::I8(Vec::new()),
            Self::I16(_) => Self::I16(Vec::new()),
            Self::I32(_) => Self::I32(Vec::new()),
            Self::I64(_) => Self::I64(Vec::new()),
        }
    }

    fn grow(&mut self, groups: usize) {
        match self {
            Self::I8(v) => v.resize(groups, None),
            Self::I16(v) => v.resize(groups, None),
            Self::I32(v) => v.resize(groups, None),
            Self::I64(v) => v.resize(groups, None),
        }
    }

    fn truncate(&mut self, groups: usize) {
        match self {
            Self::I8(v) => v.truncate(groups),
            Self::I16(v) => v.truncate(groups),
            Self::I32(v) => v.truncate(groups),
            Self::I64(v) => v.truncate(groups),
        }
    }

    fn get(&self, slot: usize) -> ScalarValue {
        match self {
            Self::I8(v) => ScalarValue::Int8(v[slot]),
            Self::I16(v) => ScalarValue::Int16(v[slot]),
            Self::I32(v) => ScalarValue::Int32(v[slot]),
            Self::I64(v) => ScalarValue::Int64(v[slot]),
        }
    }

    fn set(&mut self, slot: usize, value: ScalarValue) -> bool {
        match (self, value) {
            (Self::I8(v), ScalarValue::Int8(val)) => v[slot] = val,
            (Self::I16(v), ScalarValue::Int16(val)) => v[slot] = val,
            (Self::I32(v), ScalarValue::Int32(val)) => v[slot] = val,
            (Self::I64(v), ScalarValue::Int64(val)) => v[slot] = val,
            _ => return false,
        }
        true
    }

    fn push_from(&mut self, src: &Self, slot: usize) {
        match (self, src) {
            (Self::I8(d), Self::I8(s)) => d.push(s[slot]),
            (Self::I16(d), Self::I16(s)) => d.push(s[slot]),
            (Self::I32(d), Self::I32(s)) => d.push(s[slot]),
            (Self::I64(d), Self::I64(s)) => d.push(s[slot]),
            _ => unreachable!("undo signed column matches state column type"),
        }
    }

    fn restore_slot(&self, undo_idx: usize, dst: &mut Self, dst_slot: usize) {
        match (self, dst) {
            (Self::I8(s), Self::I8(d)) => d[dst_slot] = s[undo_idx],
            (Self::I16(s), Self::I16(d)) => d[dst_slot] = s[undo_idx],
            (Self::I32(s), Self::I32(d)) => d[dst_slot] = s[undo_idx],
            (Self::I64(s), Self::I64(d)) => d[dst_slot] = s[undo_idx],
            _ => unreachable!("undo signed column matches state column type"),
        }
    }

    fn eq_slot(&self, a: usize, other: &Self, b: usize) -> bool {
        match (self, other) {
            (Self::I8(l), Self::I8(r)) => l[a] == r[b],
            (Self::I16(l), Self::I16(r)) => l[a] == r[b],
            (Self::I32(l), Self::I32(r)) => l[a] == r[b],
            (Self::I64(l), Self::I64(r)) => l[a] == r[b],
            _ => false,
        }
    }

    fn is_present(&self, slot: usize) -> bool {
        match self {
            Self::I8(v) => v[slot].is_some(),
            Self::I16(v) => v[slot].is_some(),
            Self::I32(v) => v[slot].is_some(),
            Self::I64(v) => v[slot].is_some(),
        }
    }

    fn array(&self, groups: &[GroupId]) -> ArrayRef {
        match self {
            Self::I8(v) => build_group_array::<i8, Int8Array>(v, groups),
            Self::I16(v) => build_group_array::<i16, Int16Array>(v, groups),
            Self::I32(v) => build_group_array::<i32, Int32Array>(v, groups),
            Self::I64(v) => build_group_array::<i64, Int64Array>(v, groups),
        }
    }

    fn seed_array(&self, slots: &[usize]) -> ArrayRef {
        match self {
            Self::I8(v) => build_seed_array::<i8, Int8Array>(v, slots),
            Self::I16(v) => build_seed_array::<i16, Int16Array>(v, slots),
            Self::I32(v) => build_seed_array::<i32, Int32Array>(v, slots),
            Self::I64(v) => build_seed_array::<i64, Int64Array>(v, slots),
        }
    }

    fn as_i8(&self) -> Option<&[Option<i8>]> {
        match self {
            Self::I8(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn as_i16(&self) -> Option<&[Option<i16>]> {
        match self {
            Self::I16(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn as_i32(&self) -> Option<&[Option<i32>]> {
        match self {
            Self::I32(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn as_i64(&self) -> Option<&[Option<i64>]> {
        match self {
            Self::I64(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn version_array(
        &self,
        undo: Option<&Self>,
        versions: &[(GroupId, Option<usize>)],
    ) -> ArrayRef {
        match self {
            Self::I8(cur) => {
                build_version_array::<i8, Int8Array>(cur, undo.and_then(Self::as_i8), versions)
            }
            Self::I16(cur) => {
                build_version_array::<i16, Int16Array>(cur, undo.and_then(Self::as_i16), versions)
            }
            Self::I32(cur) => {
                build_version_array::<i32, Int32Array>(cur, undo.and_then(Self::as_i32), versions)
            }
            Self::I64(cur) => {
                build_version_array::<i64, Int64Array>(cur, undo.and_then(Self::as_i64), versions)
            }
        }
    }
}

impl UnsignedColumn {
    fn empty_like(&self) -> Self {
        match self {
            Self::U8(_) => Self::U8(Vec::new()),
            Self::U16(_) => Self::U16(Vec::new()),
            Self::U32(_) => Self::U32(Vec::new()),
            Self::U64(_) => Self::U64(Vec::new()),
        }
    }

    fn grow(&mut self, groups: usize) {
        match self {
            Self::U8(v) => v.resize(groups, None),
            Self::U16(v) => v.resize(groups, None),
            Self::U32(v) => v.resize(groups, None),
            Self::U64(v) => v.resize(groups, None),
        }
    }

    fn truncate(&mut self, groups: usize) {
        match self {
            Self::U8(v) => v.truncate(groups),
            Self::U16(v) => v.truncate(groups),
            Self::U32(v) => v.truncate(groups),
            Self::U64(v) => v.truncate(groups),
        }
    }

    fn get(&self, slot: usize) -> ScalarValue {
        match self {
            Self::U8(v) => ScalarValue::UInt8(v[slot]),
            Self::U16(v) => ScalarValue::UInt16(v[slot]),
            Self::U32(v) => ScalarValue::UInt32(v[slot]),
            Self::U64(v) => ScalarValue::UInt64(v[slot]),
        }
    }

    fn set(&mut self, slot: usize, value: ScalarValue) -> bool {
        match (self, value) {
            (Self::U8(v), ScalarValue::UInt8(val)) => v[slot] = val,
            (Self::U16(v), ScalarValue::UInt16(val)) => v[slot] = val,
            (Self::U32(v), ScalarValue::UInt32(val)) => v[slot] = val,
            (Self::U64(v), ScalarValue::UInt64(val)) => v[slot] = val,
            _ => return false,
        }
        true
    }

    fn push_from(&mut self, src: &Self, slot: usize) {
        match (self, src) {
            (Self::U8(d), Self::U8(s)) => d.push(s[slot]),
            (Self::U16(d), Self::U16(s)) => d.push(s[slot]),
            (Self::U32(d), Self::U32(s)) => d.push(s[slot]),
            (Self::U64(d), Self::U64(s)) => d.push(s[slot]),
            _ => unreachable!("undo unsigned column matches state column type"),
        }
    }

    fn restore_slot(&self, undo_idx: usize, dst: &mut Self, dst_slot: usize) {
        match (self, dst) {
            (Self::U8(s), Self::U8(d)) => d[dst_slot] = s[undo_idx],
            (Self::U16(s), Self::U16(d)) => d[dst_slot] = s[undo_idx],
            (Self::U32(s), Self::U32(d)) => d[dst_slot] = s[undo_idx],
            (Self::U64(s), Self::U64(d)) => d[dst_slot] = s[undo_idx],
            _ => unreachable!("undo unsigned column matches state column type"),
        }
    }

    fn eq_slot(&self, a: usize, other: &Self, b: usize) -> bool {
        match (self, other) {
            (Self::U8(l), Self::U8(r)) => l[a] == r[b],
            (Self::U16(l), Self::U16(r)) => l[a] == r[b],
            (Self::U32(l), Self::U32(r)) => l[a] == r[b],
            (Self::U64(l), Self::U64(r)) => l[a] == r[b],
            _ => false,
        }
    }

    fn is_present(&self, slot: usize) -> bool {
        match self {
            Self::U8(v) => v[slot].is_some(),
            Self::U16(v) => v[slot].is_some(),
            Self::U32(v) => v[slot].is_some(),
            Self::U64(v) => v[slot].is_some(),
        }
    }

    fn array(&self, groups: &[GroupId]) -> ArrayRef {
        match self {
            Self::U8(v) => build_group_array::<u8, UInt8Array>(v, groups),
            Self::U16(v) => build_group_array::<u16, UInt16Array>(v, groups),
            Self::U32(v) => build_group_array::<u32, UInt32Array>(v, groups),
            Self::U64(v) => build_group_array::<u64, UInt64Array>(v, groups),
        }
    }

    fn seed_array(&self, slots: &[usize]) -> ArrayRef {
        match self {
            Self::U8(v) => build_seed_array::<u8, UInt8Array>(v, slots),
            Self::U16(v) => build_seed_array::<u16, UInt16Array>(v, slots),
            Self::U32(v) => build_seed_array::<u32, UInt32Array>(v, slots),
            Self::U64(v) => build_seed_array::<u64, UInt64Array>(v, slots),
        }
    }

    fn as_u8(&self) -> Option<&[Option<u8>]> {
        match self {
            Self::U8(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn as_u16(&self) -> Option<&[Option<u16>]> {
        match self {
            Self::U16(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn as_u32(&self) -> Option<&[Option<u32>]> {
        match self {
            Self::U32(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<&[Option<u64>]> {
        match self {
            Self::U64(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn version_array(
        &self,
        undo: Option<&Self>,
        versions: &[(GroupId, Option<usize>)],
    ) -> ArrayRef {
        match self {
            Self::U8(cur) => {
                build_version_array::<u8, UInt8Array>(cur, undo.and_then(Self::as_u8), versions)
            }
            Self::U16(cur) => {
                build_version_array::<u16, UInt16Array>(cur, undo.and_then(Self::as_u16), versions)
            }
            Self::U32(cur) => {
                build_version_array::<u32, UInt32Array>(cur, undo.and_then(Self::as_u32), versions)
            }
            Self::U64(cur) => {
                build_version_array::<u64, UInt64Array>(cur, undo.and_then(Self::as_u64), versions)
            }
        }
    }
}

impl FloatColumn {
    fn empty_like(&self) -> Self {
        match self {
            Self::F32(_) => Self::F32(Vec::new()),
            Self::F64(_) => Self::F64(Vec::new()),
        }
    }

    fn grow(&mut self, groups: usize) {
        match self {
            Self::F32(v) => v.resize(groups, None),
            Self::F64(v) => v.resize(groups, None),
        }
    }

    fn truncate(&mut self, groups: usize) {
        match self {
            Self::F32(v) => v.truncate(groups),
            Self::F64(v) => v.truncate(groups),
        }
    }

    fn get(&self, slot: usize) -> ScalarValue {
        match self {
            Self::F32(v) => ScalarValue::Float32(v[slot]),
            Self::F64(v) => ScalarValue::Float64(v[slot]),
        }
    }

    fn set(&mut self, slot: usize, value: ScalarValue) -> bool {
        match (self, value) {
            (Self::F32(v), ScalarValue::Float32(val)) => v[slot] = val,
            (Self::F64(v), ScalarValue::Float64(val)) => v[slot] = val,
            _ => return false,
        }
        true
    }

    fn push_from(&mut self, src: &Self, slot: usize) {
        match (self, src) {
            (Self::F32(d), Self::F32(s)) => d.push(s[slot]),
            (Self::F64(d), Self::F64(s)) => d.push(s[slot]),
            _ => unreachable!("undo float column matches state column type"),
        }
    }

    fn restore_slot(&self, undo_idx: usize, dst: &mut Self, dst_slot: usize) {
        match (self, dst) {
            (Self::F32(s), Self::F32(d)) => d[dst_slot] = s[undo_idx],
            (Self::F64(s), Self::F64(d)) => d[dst_slot] = s[undo_idx],
            _ => unreachable!("undo float column matches state column type"),
        }
    }

    fn eq_slot(&self, a: usize, other: &Self, b: usize) -> bool {
        match (self, other) {
            (Self::F32(l), Self::F32(r)) => {
                ScalarValue::Float32(l[a]) == ScalarValue::Float32(r[b])
            }
            (Self::F64(l), Self::F64(r)) => {
                ScalarValue::Float64(l[a]) == ScalarValue::Float64(r[b])
            }
            _ => false,
        }
    }

    fn visible_eq_slot(&self, a: usize, other: &Self, b: usize) -> bool {
        match (self, other) {
            (Self::F32(l), Self::F32(r)) => f32_bits_eq(l[a], r[b]),
            (Self::F64(l), Self::F64(r)) => f64_bits_eq(l[a], r[b]),
            _ => false,
        }
    }

    fn is_present(&self, slot: usize) -> bool {
        match self {
            Self::F32(v) => v[slot].is_some(),
            Self::F64(v) => v[slot].is_some(),
        }
    }

    fn array(&self, groups: &[GroupId]) -> ArrayRef {
        match self {
            Self::F32(v) => build_group_array::<f32, Float32Array>(v, groups),
            Self::F64(v) => build_group_array::<f64, Float64Array>(v, groups),
        }
    }

    fn seed_array(&self, slots: &[usize]) -> ArrayRef {
        match self {
            Self::F32(v) => build_seed_array::<f32, Float32Array>(v, slots),
            Self::F64(v) => build_seed_array::<f64, Float64Array>(v, slots),
        }
    }

    fn version_array(
        &self,
        undo: Option<&Self>,
        versions: &[(GroupId, Option<usize>)],
    ) -> ArrayRef {
        match self {
            Self::F32(cur) => {
                let prev = undo.and_then(|u| match u {
                    Self::F32(v) => Some(v.as_slice()),
                    Self::F64(_) => None,
                });
                build_version_array::<f32, Float32Array>(cur, prev, versions)
            }
            Self::F64(cur) => {
                let prev = undo.and_then(|u| match u {
                    Self::F64(v) => Some(v.as_slice()),
                    Self::F32(_) => None,
                });
                build_version_array::<f64, Float64Array>(cur, prev, versions)
            }
        }
    }
}

fn try_signed_column(null: &ScalarValue) -> Option<SignedColumn> {
    match null {
        ScalarValue::Int8(_) => Some(SignedColumn::I8(Vec::new())),
        ScalarValue::Int16(_) => Some(SignedColumn::I16(Vec::new())),
        ScalarValue::Int32(_) => Some(SignedColumn::I32(Vec::new())),
        ScalarValue::Int64(_) => Some(SignedColumn::I64(Vec::new())),
        _ => None,
    }
}

fn try_unsigned_column(null: &ScalarValue) -> Option<UnsignedColumn> {
    match null {
        ScalarValue::UInt8(_) => Some(UnsignedColumn::U8(Vec::new())),
        ScalarValue::UInt16(_) => Some(UnsignedColumn::U16(Vec::new())),
        ScalarValue::UInt32(_) => Some(UnsignedColumn::U32(Vec::new())),
        ScalarValue::UInt64(_) => Some(UnsignedColumn::U64(Vec::new())),
        _ => None,
    }
}

impl StateColumn {
    pub(super) fn new(field: &FieldRef) -> Result<Self> {
        let null = ScalarValue::try_from(field.data_type())
            .map_err(|error| df_error("keyed aggregate", error))?;
        if let Some(signed) = try_signed_column(&null) {
            return Ok(Self::Signed(signed));
        }
        if let Some(unsigned) = try_unsigned_column(&null) {
            return Ok(Self::Unsigned(unsigned));
        }
        Ok(match null {
            ScalarValue::Float32(_) => Self::Float(FloatColumn::F32(Vec::new())),
            ScalarValue::Float64(_) => Self::Float(FloatColumn::F64(Vec::new())),
            ScalarValue::Boolean(_) => Self::Boolean(Vec::new()),
            _ => Self::Scalars {
                null,
                values: Vec::new(),
            },
        })
    }

    pub(super) fn empty_like(&self) -> Self {
        match self {
            Self::Signed(c) => Self::Signed(c.empty_like()),
            Self::Unsigned(c) => Self::Unsigned(c.empty_like()),
            Self::Float(c) => Self::Float(c.empty_like()),
            Self::Boolean(_) => Self::Boolean(Vec::new()),
            Self::Scalars { null, .. } => Self::Scalars {
                null: null.clone(),
                values: Vec::new(),
            },
        }
    }

    pub(super) fn grow(&mut self, groups: usize) {
        match self {
            Self::Signed(c) => c.grow(groups),
            Self::Unsigned(c) => c.grow(groups),
            Self::Float(c) => c.grow(groups),
            Self::Boolean(v) => v.resize(groups, None),
            Self::Scalars { null, values } => values.resize(groups, null.clone()),
        }
    }

    pub(super) fn truncate(&mut self, groups: usize) {
        match self {
            Self::Signed(c) => c.truncate(groups),
            Self::Unsigned(c) => c.truncate(groups),
            Self::Float(c) => c.truncate(groups),
            Self::Boolean(v) => v.truncate(groups),
            Self::Scalars { values, .. } => values.truncate(groups),
        }
    }

    pub(super) fn get(&self, slot: usize) -> Cow<'_, ScalarValue> {
        match self {
            Self::Signed(c) => Cow::Owned(c.get(slot)),
            Self::Unsigned(c) => Cow::Owned(c.get(slot)),
            Self::Float(c) => Cow::Owned(c.get(slot)),
            Self::Boolean(v) => Cow::Owned(ScalarValue::Boolean(v[slot])),
            Self::Scalars { values, .. } => Cow::Borrowed(&values[slot]),
        }
    }

    pub(super) fn set(&mut self, slot: usize, value: ScalarValue) -> bool {
        match self {
            Self::Signed(c) => c.set(slot, value),
            Self::Unsigned(c) => c.set(slot, value),
            Self::Float(c) => c.set(slot, value),
            Self::Boolean(v) => {
                let ScalarValue::Boolean(val) = value else {
                    return false;
                };
                v[slot] = val;
                true
            }
            Self::Scalars { null, values } => {
                if value.data_type() != null.data_type() {
                    return false;
                }
                values[slot] = value;
                true
            }
        }
    }

    pub(super) fn push_from(&mut self, src: &Self, slot: usize) {
        match (self, src) {
            (Self::Signed(d), Self::Signed(s)) => d.push_from(s, slot),
            (Self::Unsigned(d), Self::Unsigned(s)) => d.push_from(s, slot),
            (Self::Float(d), Self::Float(s)) => d.push_from(s, slot),
            (Self::Boolean(d), Self::Boolean(s)) => d.push(s[slot]),
            (Self::Scalars { values: d, .. }, Self::Scalars { values: s, .. }) => {
                d.push(s[slot].clone());
            }
            _ => unreachable!("undo column matches state column type"),
        }
    }

    pub(super) fn restore_slot(&self, undo_idx: usize, dst: &mut Self, dst_slot: usize) {
        match (self, dst) {
            (Self::Signed(s), Self::Signed(d)) => s.restore_slot(undo_idx, d, dst_slot),
            (Self::Unsigned(s), Self::Unsigned(d)) => s.restore_slot(undo_idx, d, dst_slot),
            (Self::Float(s), Self::Float(d)) => s.restore_slot(undo_idx, d, dst_slot),
            (Self::Boolean(s), Self::Boolean(d)) => d[dst_slot] = s[undo_idx],
            (Self::Scalars { values: s, .. }, Self::Scalars { values: d, .. }) => {
                d[dst_slot] = s[undo_idx].clone();
            }
            _ => unreachable!("undo column matches state column type"),
        }
    }

    pub(super) fn eq_slot(&self, a: usize, other: &Self, b: usize) -> bool {
        match (self, other) {
            (Self::Signed(l), Self::Signed(r)) => l.eq_slot(a, r, b),
            (Self::Unsigned(l), Self::Unsigned(r)) => l.eq_slot(a, r, b),
            (Self::Float(l), Self::Float(r)) => l.eq_slot(a, r, b),
            (Self::Boolean(l), Self::Boolean(r)) => l[a] == r[b],
            (Self::Scalars { values: l, .. }, Self::Scalars { values: r, .. }) => l[a] == r[b],
            _ => false,
        }
    }

    pub(super) fn visible_eq_slot(&self, a: usize, other: &Self, b: usize) -> bool {
        match (self, other) {
            (Self::Signed(l), Self::Signed(r)) => l.eq_slot(a, r, b),
            (Self::Unsigned(l), Self::Unsigned(r)) => l.eq_slot(a, r, b),
            (Self::Float(l), Self::Float(r)) => l.visible_eq_slot(a, r, b),
            (Self::Boolean(l), Self::Boolean(r)) => l[a] == r[b],
            (Self::Scalars { values: l, .. }, Self::Scalars { values: r, .. }) => {
                super::super::visible_scalar_eq(&l[a], &r[b])
            }
            _ => false,
        }
    }

    pub(super) fn is_present(&self, slot: usize) -> bool {
        match self {
            Self::Signed(c) => c.is_present(slot),
            Self::Unsigned(c) => c.is_present(slot),
            Self::Float(c) => c.is_present(slot),
            Self::Boolean(v) => v[slot].is_some(),
            Self::Scalars { values, .. } => !values[slot].is_null(),
        }
    }

    pub(super) fn scalar_size(&self, slot: usize) -> usize {
        match self {
            Self::Signed(_) | Self::Unsigned(_) | Self::Float(_) | Self::Boolean(_) => {
                size_of::<ScalarValue>()
            }
            Self::Scalars { values, .. } => values[slot].size(),
        }
    }

    pub(super) fn export_value(&self, slot: usize) -> ExportValue<'_> {
        match self.get(slot) {
            Cow::Borrowed(ScalarValue::Utf8(value)) => ExportValue::Utf8(value.as_deref()),
            Cow::Borrowed(ScalarValue::LargeUtf8(value)) => {
                ExportValue::LargeUtf8(value.as_deref())
            }
            value => ExportValue::Scalar(value.into_owned()),
        }
    }

    pub(super) fn fixed_output_charge(&self) -> Option<usize> {
        let charge = size_of::<ScalarValue>() + OUTPUT_SCALAR_OVERHEAD;
        let Self::Scalars { null, .. } = self else {
            return Some(charge);
        };
        matches!(
            null,
            ScalarValue::Null
                | ScalarValue::Float16(_)
                | ScalarValue::Decimal32(..)
                | ScalarValue::Decimal64(..)
                | ScalarValue::Decimal128(..)
                | ScalarValue::Decimal256(..)
        )
        .then_some(charge)
    }

    pub(super) fn array(&self, groups: &[GroupId]) -> Result<ArrayRef> {
        match self {
            Self::Signed(c) => Ok(c.array(groups)),
            Self::Unsigned(c) => Ok(c.array(groups)),
            Self::Float(c) => Ok(c.array(groups)),
            Self::Boolean(v) => Ok(build_group_array::<bool, BooleanArray>(v, groups)),
            Self::Scalars { null, .. } if groups.is_empty() => {
                Ok(new_empty_array(&null.data_type()))
            }
            Self::Scalars { values, .. } => {
                ScalarValue::iter_to_array(groups.iter().map(|group| values[group.index()].clone()))
                    .map_err(|error| df_error("keyed aggregate", error))
            }
        }
    }

    pub(super) fn seed_array(&self, slots: &[usize]) -> Result<ArrayRef> {
        match self {
            Self::Signed(c) => Ok(c.seed_array(slots)),
            Self::Unsigned(c) => Ok(c.seed_array(slots)),
            Self::Float(c) => Ok(c.seed_array(slots)),
            Self::Boolean(v) => Ok(build_seed_array::<bool, BooleanArray>(v, slots)),
            Self::Scalars { values, .. } => {
                ScalarValue::iter_to_array(slots.iter().map(|&slot| values[slot].clone()))
                    .map_err(|error| df_error("keyed aggregate", error))
            }
        }
    }

    fn as_signed(&self) -> Option<&SignedColumn> {
        match self {
            Self::Signed(s) => Some(s),
            _ => None,
        }
    }

    fn as_unsigned(&self) -> Option<&UnsignedColumn> {
        match self {
            Self::Unsigned(s) => Some(s),
            _ => None,
        }
    }

    fn as_float(&self) -> Option<&FloatColumn> {
        match self {
            Self::Float(s) => Some(s),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<&[Option<bool>]> {
        match self {
            Self::Boolean(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub(super) fn version_array(
        &self,
        undo: Option<&Self>,
        versions: &[(GroupId, Option<usize>)],
    ) -> Result<ArrayRef> {
        match self {
            Self::Signed(c) => Ok(c.version_array(undo.and_then(Self::as_signed), versions)),
            Self::Unsigned(c) => Ok(c.version_array(undo.and_then(Self::as_unsigned), versions)),
            Self::Float(c) => Ok(c.version_array(undo.and_then(Self::as_float), versions)),
            Self::Boolean(cur) => Ok(build_version_array::<bool, BooleanArray>(
                cur,
                undo.and_then(Self::as_bool),
                versions,
            )),
            Self::Scalars { .. } => self.scalar_version_array(undo, versions),
        }
    }

    fn scalar_version_array(
        &self,
        undo: Option<&Self>,
        versions: &[(GroupId, Option<usize>)],
    ) -> Result<ArrayRef> {
        let iter = versions.iter().map(|&(g, u)| {
            u.and_then(|idx| undo.map(|col| col.get(idx).into_owned()))
                .unwrap_or_else(|| self.get(g.index()).into_owned())
        });
        ScalarValue::iter_to_array(iter).map_err(|error| df_error("keyed aggregate", error))
    }
}
