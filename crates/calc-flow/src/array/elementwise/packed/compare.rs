//! Branchless IEEE-754 total-order and Int32 dense vector/scalar comparison kernels.

use datafusion::arrow::buffer::{BooleanBuffer, Buffer};

use super::super::{ArrayView, Shape, validate_output};
use super::MIN_PARALLEL_FAST;
use crate::{
    Result,
    array::{
        ArrayDType, ArrayExecutionOptions, FloatValues, NativeArray, control,
        parallel::{array_lanes, for_each_chunk_mut, for_each_chunk_mut_checked},
    },
};

const PARALLEL_BAND_BYTES: usize = 32_768;

#[derive(Clone, Copy)]
pub(in super::super) enum CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

impl CmpOp {
    const fn flip(self) -> Self {
        match self {
            Self::Lt => Self::Gt,
            Self::Le => Self::Ge,
            Self::Gt => Self::Lt,
            Self::Ge => Self::Le,
            Self::Eq => Self::Eq,
            Self::Ne => Self::Ne,
        }
    }
}

#[inline]
const fn total_order_key_f64(value: f64) -> i64 {
    let bits = value.to_bits().cast_signed();
    bits ^ ((bits >> 63).cast_unsigned() >> 1).cast_signed()
}

/// Branchless total-order key for `f64` with `-0.0` normalized to `+0.0`.
#[inline]
const fn normalized_key_f64(value: f64) -> i64 {
    let raw = value.to_bits();
    let bits = if (raw << 1) == 0 {
        0_i64
    } else {
        raw.cast_signed()
    };
    bits ^ ((bits >> 63).cast_unsigned() >> 1).cast_signed()
}

/// Branchless total-order key for `f32` with `-0.0` normalized to `+0.0`.
#[inline]
const fn normalized_key_f32(value: f32) -> i32 {
    let raw = value.to_bits();
    let bits = if (raw << 1) == 0 {
        0_i32
    } else {
        raw.cast_signed()
    };
    bits ^ ((bits >> 31).cast_unsigned() >> 1).cast_signed()
}

#[inline]
fn pack_unary_8<T: Copy>(values: &[T; 8], predicate: &impl Fn(T) -> bool) -> u8 {
    u8::from(predicate(values[0]))
        | (u8::from(predicate(values[1])) << 1)
        | (u8::from(predicate(values[2])) << 2)
        | (u8::from(predicate(values[3])) << 3)
        | (u8::from(predicate(values[4])) << 4)
        | (u8::from(predicate(values[5])) << 5)
        | (u8::from(predicate(values[6])) << 6)
        | (u8::from(predicate(values[7])) << 7)
}

#[inline]
fn pack_unary<T: Copy>(values: &[T], predicate: &impl Fn(T) -> bool) -> u8 {
    let mut byte = 0_u8;
    for (bit, &value) in values.iter().enumerate() {
        byte |= u8::from(predicate(value)) << bit;
    }
    byte
}

#[inline]
fn pack_pair_8<T: Copy>(lhs: &[T; 8], rhs: &[T; 8], predicate: &impl Fn(T, T) -> bool) -> u8 {
    u8::from(predicate(lhs[0], rhs[0]))
        | (u8::from(predicate(lhs[1], rhs[1])) << 1)
        | (u8::from(predicate(lhs[2], rhs[2])) << 2)
        | (u8::from(predicate(lhs[3], rhs[3])) << 3)
        | (u8::from(predicate(lhs[4], rhs[4])) << 4)
        | (u8::from(predicate(lhs[5], rhs[5])) << 5)
        | (u8::from(predicate(lhs[6], rhs[6])) << 6)
        | (u8::from(predicate(lhs[7], rhs[7])) << 7)
}

#[inline]
fn pack_pair<T: Copy>(lhs: &[T], rhs: &[T], predicate: &impl Fn(T, T) -> bool) -> u8 {
    let mut byte = 0_u8;
    for (bit, (&a, &b)) in lhs.iter().zip(rhs).enumerate() {
        byte |= u8::from(predicate(a, b)) << bit;
    }
    byte
}

fn fill_unary<T: Copy>(values: &[T], dst: &mut [u8], predicate: &impl Fn(T) -> bool) {
    let (groups, tail) = values.as_chunks::<8>();
    for (out, group) in dst.iter_mut().zip(groups) {
        *out = pack_unary_8(group, predicate);
    }
    if !tail.is_empty() {
        dst[groups.len()] = pack_unary(tail, predicate);
    }
}

fn fill_pair<T: Copy>(lhs: &[T], rhs: &[T], dst: &mut [u8], predicate: &impl Fn(T, T) -> bool) {
    let (lg, lt) = lhs.as_chunks::<8>();
    let (rg, rt) = rhs.as_chunks::<8>();
    for (out, (a, b)) in dst.iter_mut().zip(lg.iter().zip(rg)) {
        *out = pack_pair_8(a, b, predicate);
    }
    if !lt.is_empty() {
        dst[lg.len()] = pack_pair(lt, rt, predicate);
    }
}

fn wrap_bool(mask: Vec<u8>, shape: Shape) -> Result<NativeArray> {
    NativeArray::from_boolean(
        BooleanBuffer::new(Buffer::from_vec(mask), 0, shape.len),
        shape.owned(),
        None,
    )
}

fn cmp_unary_serial_checked<T: Copy>(
    values: &[T],
    shape: Shape,
    check: &mut dyn FnMut() -> Result<()>,
    predicate: &impl Fn(T) -> bool,
) -> Result<Vec<u8>> {
    let (groups, tail) = values.as_chunks::<8>();
    let mut mask = Vec::with_capacity(shape.len.div_ceil(8));
    for block in groups.chunks(control::CHECK_INTERVAL / 8) {
        check()?;
        mask.extend(block.iter().map(|group| pack_unary(group, predicate)));
    }
    if !tail.is_empty() {
        control::checkpoint(groups.len() * 8, check)?;
        mask.push(pack_unary(tail, predicate));
    }
    Ok(mask)
}

fn cmp_unary_checked<T: Copy + Sync>(
    values: &[T],
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
    predicate: impl Fn(T) -> bool + Sync,
) -> Result<NativeArray> {
    check()?;
    validate_output(ArrayDType::Boolean, shape, false, execution)?;
    let lanes = array_lanes(shape.len, MIN_PARALLEL_FAST);
    let mask = if lanes <= 1 {
        cmp_unary_serial_checked(values, shape, check, &predicate)?
    } else {
        let mut out = vec![0_u8; shape.len.div_ceil(8)];
        for_each_chunk_mut_checked(
            &mut out,
            lanes,
            512,
            lanes * PARALLEL_BAND_BYTES,
            check,
            |byte_start, dst| {
                let start = byte_start * 8;
                let end = (start + dst.len() * 8).min(shape.len);
                fill_unary(&values[start..end], dst, &predicate);
            },
        )?;
        out
    };
    control::finish(wrap_bool(mask, shape), check)
}

fn cmp_unary_run<T: Copy + Sync>(
    values: &[T],
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
    predicate: impl Fn(T) -> bool + Sync,
) -> Result<NativeArray> {
    if let Some(cb) = check {
        return cmp_unary_checked(values, shape, execution, cb, predicate);
    }
    validate_output(ArrayDType::Boolean, shape, false, execution)?;
    let lanes = array_lanes(shape.len, MIN_PARALLEL_FAST);
    let mut mask = vec![0_u8; shape.len.div_ceil(8)];
    for_each_chunk_mut(&mut mask, lanes, 512, |byte_start, dst| {
        let start = byte_start * 8;
        let end = (start + dst.len() * 8).min(shape.len);
        fill_unary(&values[start..end], dst, &predicate);
    });
    wrap_bool(mask, shape)
}

fn cmp_pair_serial_checked<T: Copy>(
    lhs: &[T],
    rhs: &[T],
    shape: Shape,
    check: &mut dyn FnMut() -> Result<()>,
    predicate: &impl Fn(T, T) -> bool,
) -> Result<Vec<u8>> {
    let (lg, lt) = lhs.as_chunks::<8>();
    let (rg, rt) = rhs.as_chunks::<8>();
    let mut mask = Vec::with_capacity(shape.len.div_ceil(8));
    for (lb, rb) in lg
        .chunks(control::CHECK_INTERVAL / 8)
        .zip(rg.chunks(control::CHECK_INTERVAL / 8))
    {
        check()?;
        mask.extend(lb.iter().zip(rb).map(|(a, b)| pack_pair(a, b, predicate)));
    }
    if !lt.is_empty() {
        control::checkpoint(lg.len() * 8, check)?;
        mask.push(pack_pair(lt, rt, predicate));
    }
    Ok(mask)
}

fn cmp_pair_checked<T: Copy + Sync>(
    lhs: &[T],
    rhs: &[T],
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
    predicate: impl Fn(T, T) -> bool + Sync,
) -> Result<NativeArray> {
    check()?;
    validate_output(ArrayDType::Boolean, shape, false, execution)?;
    let lanes = array_lanes(shape.len, MIN_PARALLEL_FAST);
    let mask = if lanes <= 1 {
        cmp_pair_serial_checked(lhs, rhs, shape, check, &predicate)?
    } else {
        let mut out = vec![0_u8; shape.len.div_ceil(8)];
        for_each_chunk_mut_checked(
            &mut out,
            lanes,
            512,
            lanes * PARALLEL_BAND_BYTES,
            check,
            |byte_start, dst| {
                let start = byte_start * 8;
                let end = (start + dst.len() * 8).min(shape.len);
                fill_pair(&lhs[start..end], &rhs[start..end], dst, &predicate);
            },
        )?;
        out
    };
    control::finish(wrap_bool(mask, shape), check)
}

fn cmp_pair_run<T: Copy + Sync>(
    lhs: &[T],
    rhs: &[T],
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
    predicate: impl Fn(T, T) -> bool + Sync,
) -> Result<NativeArray> {
    if let Some(cb) = check {
        return cmp_pair_checked(lhs, rhs, shape, execution, cb, predicate);
    }
    validate_output(ArrayDType::Boolean, shape, false, execution)?;
    let lanes = array_lanes(shape.len, MIN_PARALLEL_FAST);
    let mut mask = vec![0_u8; shape.len.div_ceil(8)];
    for_each_chunk_mut(&mut mask, lanes, 512, |byte_start, dst| {
        let start = byte_start * 8;
        let end = (start + dst.len() * 8).min(shape.len);
        fill_pair(&lhs[start..end], &rhs[start..end], dst, &predicate);
    });
    wrap_bool(mask, shape)
}

fn compare_f64_zero_scalar(
    values: &[f64],
    op: CmpOp,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    match op {
        CmpOp::Lt => cmp_unary_run(values, shape, execution, check, |v| {
            total_order_key_f64(v) < -1
        }),
        CmpOp::Le => cmp_unary_run(values, shape, execution, check, |v| {
            total_order_key_f64(v) <= 0
        }),
        CmpOp::Gt => cmp_unary_run(values, shape, execution, check, |v| {
            total_order_key_f64(v) > 0
        }),
        CmpOp::Ge => cmp_unary_run(values, shape, execution, check, |v| {
            total_order_key_f64(v) >= -1
        }),
        CmpOp::Eq => cmp_unary_run(values, shape, execution, check, |v| (v.to_bits() << 1) == 0),
        CmpOp::Ne => cmp_unary_run(values, shape, execution, check, |v| (v.to_bits() << 1) != 0),
    }
}

fn compare_f64_nonzero_scalar(
    values: &[f64],
    scalar: f64,
    op: CmpOp,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    let key = total_order_key_f64(scalar);
    match op {
        CmpOp::Lt => cmp_unary_run(values, shape, execution, check, |v| {
            total_order_key_f64(v) < key
        }),
        CmpOp::Le => cmp_unary_run(values, shape, execution, check, |v| {
            total_order_key_f64(v) <= key
        }),
        CmpOp::Gt => cmp_unary_run(values, shape, execution, check, |v| {
            total_order_key_f64(v) > key
        }),
        CmpOp::Ge => cmp_unary_run(values, shape, execution, check, |v| {
            total_order_key_f64(v) >= key
        }),
        CmpOp::Eq => cmp_unary_run(values, shape, execution, check, |v| {
            total_order_key_f64(v) == key
        }),
        CmpOp::Ne => cmp_unary_run(values, shape, execution, check, |v| {
            total_order_key_f64(v) != key
        }),
    }
}

fn compare_f64_scalar(
    values: &[f64],
    scalar: f64,
    scalar_on_left: bool,
    op: CmpOp,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    let op = if scalar_on_left { op.flip() } else { op };
    if (scalar.to_bits() << 1) == 0 {
        compare_f64_zero_scalar(values, op, shape, execution, check)
    } else {
        compare_f64_nonzero_scalar(values, scalar, op, shape, execution, check)
    }
}

fn compare_f64_pair(
    lhs: &[f64],
    rhs: &[f64],
    op: CmpOp,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    match op {
        CmpOp::Lt => cmp_pair_run(lhs, rhs, shape, execution, check, |a, b| {
            normalized_key_f64(a) < normalized_key_f64(b)
        }),
        CmpOp::Le => cmp_pair_run(lhs, rhs, shape, execution, check, |a, b| {
            normalized_key_f64(a) <= normalized_key_f64(b)
        }),
        CmpOp::Gt => cmp_pair_run(lhs, rhs, shape, execution, check, |a, b| {
            normalized_key_f64(a) > normalized_key_f64(b)
        }),
        CmpOp::Ge => cmp_pair_run(lhs, rhs, shape, execution, check, |a, b| {
            normalized_key_f64(a) >= normalized_key_f64(b)
        }),
        CmpOp::Eq => cmp_pair_run(lhs, rhs, shape, execution, check, |a, b| {
            normalized_key_f64(a) == normalized_key_f64(b)
        }),
        CmpOp::Ne => cmp_pair_run(lhs, rhs, shape, execution, check, |a, b| {
            normalized_key_f64(a) != normalized_key_f64(b)
        }),
    }
}

fn compare_f32_scalar(
    values: &[f32],
    scalar: f32,
    scalar_on_left: bool,
    op: CmpOp,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    let op = if scalar_on_left { op.flip() } else { op };
    let key = normalized_key_f32(scalar);
    match op {
        CmpOp::Lt => cmp_unary_run(values, shape, execution, check, |v| {
            normalized_key_f32(v) < key
        }),
        CmpOp::Le => cmp_unary_run(values, shape, execution, check, |v| {
            normalized_key_f32(v) <= key
        }),
        CmpOp::Gt => cmp_unary_run(values, shape, execution, check, |v| {
            normalized_key_f32(v) > key
        }),
        CmpOp::Ge => cmp_unary_run(values, shape, execution, check, |v| {
            normalized_key_f32(v) >= key
        }),
        CmpOp::Eq => cmp_unary_run(values, shape, execution, check, |v| {
            normalized_key_f32(v) == key
        }),
        CmpOp::Ne => cmp_unary_run(values, shape, execution, check, |v| {
            normalized_key_f32(v) != key
        }),
    }
}

fn compare_f32_pair(
    lhs: &[f32],
    rhs: &[f32],
    op: CmpOp,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    match op {
        CmpOp::Lt => cmp_pair_run(lhs, rhs, shape, execution, check, |a, b| {
            normalized_key_f32(a) < normalized_key_f32(b)
        }),
        CmpOp::Le => cmp_pair_run(lhs, rhs, shape, execution, check, |a, b| {
            normalized_key_f32(a) <= normalized_key_f32(b)
        }),
        CmpOp::Gt => cmp_pair_run(lhs, rhs, shape, execution, check, |a, b| {
            normalized_key_f32(a) > normalized_key_f32(b)
        }),
        CmpOp::Ge => cmp_pair_run(lhs, rhs, shape, execution, check, |a, b| {
            normalized_key_f32(a) >= normalized_key_f32(b)
        }),
        CmpOp::Eq => cmp_pair_run(lhs, rhs, shape, execution, check, |a, b| {
            normalized_key_f32(a) == normalized_key_f32(b)
        }),
        CmpOp::Ne => cmp_pair_run(lhs, rhs, shape, execution, check, |a, b| {
            normalized_key_f32(a) != normalized_key_f32(b)
        }),
    }
}

fn compare_i32_scalar(
    values: &[i32],
    scalar: i32,
    scalar_on_left: bool,
    op: CmpOp,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    let op = if scalar_on_left { op.flip() } else { op };
    match op {
        CmpOp::Lt => cmp_unary_run(values, shape, execution, check, |v| v < scalar),
        CmpOp::Le => cmp_unary_run(values, shape, execution, check, |v| v <= scalar),
        CmpOp::Gt => cmp_unary_run(values, shape, execution, check, |v| v > scalar),
        CmpOp::Ge => cmp_unary_run(values, shape, execution, check, |v| v >= scalar),
        CmpOp::Eq => cmp_unary_run(values, shape, execution, check, |v| v == scalar),
        CmpOp::Ne => cmp_unary_run(values, shape, execution, check, |v| v != scalar),
    }
}

fn compare_i32_pair(
    lhs: &[i32],
    rhs: &[i32],
    op: CmpOp,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    match op {
        CmpOp::Lt => cmp_pair_run(lhs, rhs, shape, execution, check, |a, b| a < b),
        CmpOp::Le => cmp_pair_run(lhs, rhs, shape, execution, check, |a, b| a <= b),
        CmpOp::Gt => cmp_pair_run(lhs, rhs, shape, execution, check, |a, b| a > b),
        CmpOp::Ge => cmp_pair_run(lhs, rhs, shape, execution, check, |a, b| a >= b),
        CmpOp::Eq => cmp_pair_run(lhs, rhs, shape, execution, check, |a, b| a == b),
        CmpOp::Ne => cmp_pair_run(lhs, rhs, shape, execution, check, |a, b| a != b),
    }
}

fn packed_f32_slice(view: ArrayView<'_>) -> Option<&[f32]> {
    match view.packed_float()? {
        FloatValues::Float32(values) => Some(values),
        FloatValues::Float64(_) => None,
    }
}

enum DenseCmp<'a, T> {
    Pair(&'a [T], &'a [T]),
    Scalar(&'a [T], T, bool),
}

fn slice_of_len<'a, T>(
    view: ArrayView<'a>,
    len: usize,
    slice_of: &impl Fn(ArrayView<'a>) -> Option<&'a [T]>,
) -> Option<&'a [T]> {
    if view.len() == len {
        slice_of(view)
    } else {
        None
    }
}

fn scalar_of_view<'a, T>(
    view: ArrayView<'a>,
    scalar_of: impl Fn(ArrayView<'a>) -> Option<T>,
) -> Option<T> {
    if view.is_scalar() {
        scalar_of(view)
    } else {
        None
    }
}

fn classify_cmp<'a, T>(
    left: ArrayView<'a>,
    right: ArrayView<'a>,
    len: usize,
    slice_of: impl Fn(ArrayView<'a>) -> Option<&'a [T]>,
    scalar_of: impl Fn(ArrayView<'a>) -> Option<T>,
) -> Option<DenseCmp<'a, T>> {
    match (
        slice_of_len(left, len, &slice_of),
        slice_of_len(right, len, &slice_of),
    ) {
        (Some(a), Some(b)) => Some(DenseCmp::Pair(a, b)),
        (Some(a), None) => scalar_of_view(right, scalar_of).map(|s| DenseCmp::Scalar(a, s, false)),
        (None, Some(b)) => scalar_of_view(left, scalar_of).map(|s| DenseCmp::Scalar(b, s, true)),
        (None, None) => None,
    }
}

fn try_compare_f64(
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: &mut Option<&mut dyn FnMut() -> Result<()>>,
    op: CmpOp,
) -> Option<Result<NativeArray>> {
    let operands = classify_cmp(
        left,
        right,
        shape.len,
        |v| v.packed_f64(),
        |v| v.number64(0),
    )?;
    let cb = check.take();
    Some(match operands {
        DenseCmp::Pair(a, b) => compare_f64_pair(a, b, op, shape, execution, cb),
        DenseCmp::Scalar(vals, s, on_left) => {
            compare_f64_scalar(vals, s, on_left, op, shape, execution, cb)
        }
    })
}

fn try_compare_f32(
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: &mut Option<&mut dyn FnMut() -> Result<()>>,
    op: CmpOp,
) -> Option<Result<NativeArray>> {
    let operands = classify_cmp(left, right, shape.len, packed_f32_slice, |v| v.number32(0))?;
    let cb = check.take();
    Some(match operands {
        DenseCmp::Pair(a, b) => compare_f32_pair(a, b, op, shape, execution, cb),
        DenseCmp::Scalar(vals, s, on_left) => {
            compare_f32_scalar(vals, s, on_left, op, shape, execution, cb)
        }
    })
}

fn try_compare_i32(
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: &mut Option<&mut dyn FnMut() -> Result<()>>,
    op: CmpOp,
) -> Option<Result<NativeArray>> {
    let operands = classify_cmp(left, right, shape.len, |v| v.packed_i32(), |v| v.int32(0))?;
    let cb = check.take();
    Some(match operands {
        DenseCmp::Pair(a, b) => compare_i32_pair(a, b, op, shape, execution, cb),
        DenseCmp::Scalar(vals, s, on_left) => {
            compare_i32_scalar(vals, s, on_left, op, shape, execution, cb)
        }
    })
}

/// Fast dense non-null vector/scalar comparisons for `Float64`, `Float32`, and `Int32`.
pub(in super::super) fn try_compare(
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    dtype: ArrayDType,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: &mut Option<&mut dyn FnMut() -> Result<()>>,
    op: CmpOp,
) -> Option<Result<NativeArray>> {
    if left.has_nulls() || right.has_nulls() {
        return None;
    }
    match dtype {
        ArrayDType::Float64 => try_compare_f64(left, right, shape, execution, check, op),
        ArrayDType::Float32 => try_compare_f32(left, right, shape, execution, check, op),
        ArrayDType::Int32 => try_compare_i32(left, right, shape, execution, check, op),
        ArrayDType::Boolean => None,
    }
}
