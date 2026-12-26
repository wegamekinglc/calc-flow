//! Dense non-null SIMD-friendly and multi-threaded fast paths for `elementwise`.

use datafusion::arrow::buffer::BooleanBuffer;

use super::{ArrayView, OwnedF64, PrimitiveOutput, Shape, validate_output};
use crate::{
    Result,
    array::{
        ArrayDType, ArrayExecutionOptions, FloatValues, NativeArray, control,
        parallel::{array_lanes, for_each_chunk_mut, for_each_chunk_mut_checked},
    },
};

mod boolean;
mod broadcast2d;
mod compare;

pub(super) use boolean::{BoolBinOp, try_boolean_binary, try_logical_not};
pub(super) use compare::{CmpOp, try_compare};

pub(super) const MIN_PARALLEL_FAST: usize = 262_144;
pub(super) const MIN_PARALLEL_MATH: usize = 65_536;
const PARALLEL_BAND_FAST: usize = 262_144;
const PARALLEL_BAND_MATH: usize = 131_072;

const fn min_parallel(heavy: bool) -> usize {
    if heavy {
        MIN_PARALLEL_MATH
    } else {
        MIN_PARALLEL_FAST
    }
}

const fn band_per_lane(threshold: usize) -> usize {
    if threshold <= MIN_PARALLEL_MATH {
        PARALLEL_BAND_MATH
    } else {
        PARALLEL_BAND_FAST
    }
}

#[derive(Clone, Copy)]
enum DenseBinary<'a, T> {
    Pair(&'a [T], &'a [T]),
    RightScalar(&'a [T], T),
    LeftScalar(T, &'a [T]),
}

fn slice_if_len<'a, T>(
    view: ArrayView<'a>,
    len: usize,
    slice_of: impl Fn(ArrayView<'a>) -> Option<&'a [T]>,
) -> Option<&'a [T]> {
    if view.len() == len {
        slice_of(view)
    } else {
        None
    }
}

fn scalar_if_rank0<'a, T>(
    view: ArrayView<'a>,
    scalar_of: impl Fn(ArrayView<'a>) -> Option<T>,
) -> Option<T> {
    if view.is_scalar() {
        scalar_of(view)
    } else {
        None
    }
}

fn classify_dense<'a, T>(
    left: ArrayView<'a>,
    right: ArrayView<'a>,
    len: usize,
    slice_of: impl Fn(ArrayView<'a>) -> Option<&'a [T]>,
    scalar_of: impl Fn(ArrayView<'a>) -> Option<T>,
) -> Option<DenseBinary<'a, T>> {
    if left.has_nulls() || right.has_nulls() {
        return None;
    }
    let l_slice = slice_if_len(left, len, &slice_of);
    let r_slice = slice_if_len(right, len, &slice_of);
    match (l_slice, r_slice) {
        (Some(a), Some(b)) => Some(DenseBinary::Pair(a, b)),
        (Some(a), None) => {
            scalar_if_rank0(right, scalar_of).map(|s| DenseBinary::RightScalar(a, s))
        }
        (None, Some(b)) => scalar_if_rank0(left, scalar_of).map(|s| DenseBinary::LeftScalar(s, b)),
        _ => None,
    }
}

fn packed_f32(view: ArrayView<'_>) -> Option<&[f32]> {
    match view.packed_float()? {
        FloatValues::Float32(values) => Some(values),
        FloatValues::Float64(_) => None,
    }
}

fn classify_f64<'a>(
    left: ArrayView<'a>,
    right: ArrayView<'a>,
    len: usize,
) -> Option<DenseBinary<'a, f64>> {
    classify_dense(left, right, len, |v| v.packed_f64(), |v| v.number64(0))
}

fn classify_f32<'a>(
    left: ArrayView<'a>,
    right: ArrayView<'a>,
    len: usize,
) -> Option<DenseBinary<'a, f32>> {
    classify_dense(left, right, len, packed_f32, |v| v.number32(0))
}

pub(super) fn try_unary_f64(
    input: ArrayView<'_>,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
    heavy: bool,
    op: impl Fn(f64) -> f64 + Sync,
) -> Option<Result<NativeArray>> {
    if input.has_nulls() || input.len() != shape.len {
        return None;
    }
    let threshold = min_parallel(heavy);
    match input.packed_float()? {
        FloatValues::Float64(values) => Some(map_unary_slice(
            values, shape, execution, check, threshold, op,
        )),
        FloatValues::Float32(values) => Some(map_unary_slice(
            values,
            shape,
            execution,
            check,
            threshold,
            |v| op(f64::from(v)),
        )),
    }
}

pub(super) fn try_unary_f32(
    input: ArrayView<'_>,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
    op: impl Fn(f32) -> f32 + Sync,
) -> Option<Result<NativeArray>> {
    if input.has_nulls() || input.len() != shape.len {
        return None;
    }
    let values = packed_f32(input)?;
    Some(map_unary_slice(
        values,
        shape,
        execution,
        check,
        MIN_PARALLEL_FAST,
        op,
    ))
}

fn map_unary_slice<I: Copy + Sync, O: PrimitiveOutput + Send>(
    values: &[I],
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
    threshold: usize,
    op: impl Fn(I) -> O + Sync,
) -> Result<NativeArray> {
    let lanes = array_lanes(shape.len, threshold);
    if let Some(check) = check {
        return map_unary_checked(values, shape, execution, lanes, threshold, check, op);
    }
    validate_output(O::DTYPE, shape, false, execution)?;
    if lanes <= 1 {
        let mut out = Vec::with_capacity(shape.len);
        out.extend(values.iter().map(|&v| op(v)));
        return O::wrap(out, shape.owned(), None);
    }
    let mut out = vec![O::default(); shape.len];
    for_each_chunk_mut(&mut out, lanes, 64, |start, dst| {
        let end = start + dst.len();
        for (slot, &value) in dst.iter_mut().zip(&values[start..end]) {
            *slot = op(value);
        }
    });
    O::wrap(out, shape.owned(), None)
}

fn map_unary_serial_checked<I: Copy, O: PrimitiveOutput>(
    values: &[I],
    shape: Shape,
    check: &mut dyn FnMut() -> Result<()>,
    op: impl Fn(I) -> O,
) -> Result<Vec<O>> {
    let mut out = Vec::with_capacity(shape.len);
    for block in values.chunks(control::CHECK_INTERVAL) {
        check()?;
        out.extend(block.iter().map(|&v| op(v)));
    }
    Ok(out)
}

fn map_unary_checked<I: Copy + Sync, O: PrimitiveOutput + Send>(
    values: &[I],
    shape: Shape,
    execution: &ArrayExecutionOptions,
    lanes: usize,
    threshold: usize,
    check: &mut dyn FnMut() -> Result<()>,
    op: impl Fn(I) -> O + Sync,
) -> Result<NativeArray> {
    check()?;
    validate_output(O::DTYPE, shape, false, execution)?;
    let out = if lanes <= 1 {
        map_unary_serial_checked(values, shape, check, op)?
    } else {
        let mut buf = vec![O::default(); shape.len];
        for_each_chunk_mut_checked(
            &mut buf,
            lanes,
            64,
            lanes * band_per_lane(threshold),
            check,
            |start, dst| {
                let end = start + dst.len();
                for (slot, &value) in dst.iter_mut().zip(&values[start..end]) {
                    *slot = op(value);
                }
            },
        )?;
        buf
    };
    control::finish(O::wrap(out, shape.owned(), None), check)
}

fn eval_dense_binary<T: PrimitiveOutput + Send + Sync>(
    operands: DenseBinary<'_, T>,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
    threshold: usize,
    op: impl Fn(T, T) -> T + Sync,
) -> Result<NativeArray> {
    match operands {
        DenseBinary::Pair(lhs, rhs) => {
            map_binary_pair(lhs, rhs, shape, execution, check, threshold, op)
        }
        DenseBinary::RightScalar(lhs, scalar) => {
            map_unary_slice(lhs, shape, execution, check, threshold, |v| op(v, scalar))
        }
        DenseBinary::LeftScalar(scalar, rhs) => {
            map_unary_slice(rhs, shape, execution, check, threshold, |v| op(scalar, v))
        }
    }
}

pub(super) fn try_binary_f64(
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
    heavy: bool,
    op: impl Fn(f64, f64) -> f64 + Sync,
) -> Option<Result<NativeArray>> {
    let threshold = min_parallel(heavy);
    if let Some(operands) = classify_f64(left, right, shape.len) {
        return Some(eval_dense_binary(
            operands, shape, execution, check, threshold, op,
        ));
    }
    broadcast2d::try_binary_2d_f64(left, right, shape, execution, check, threshold, &op)
}

pub(super) fn try_binary_f32(
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
    heavy: bool,
    op: impl Fn(f32, f32) -> f32 + Sync,
) -> Option<Result<NativeArray>> {
    let threshold = min_parallel(heavy);
    if let Some(operands) = classify_f32(left, right, shape.len) {
        return Some(eval_dense_binary(
            operands, shape, execution, check, threshold, op,
        ));
    }
    broadcast2d::try_binary_2d_f32(left, right, shape, execution, check, threshold, &op)
}

fn map_binary_pair<T: PrimitiveOutput + Send + Sync>(
    lhs: &[T],
    rhs: &[T],
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
    threshold: usize,
    op: impl Fn(T, T) -> T + Sync,
) -> Result<NativeArray> {
    let lanes = array_lanes(shape.len, threshold);
    if let Some(check) = check {
        return map_binary_pair_checked(
            (lhs, rhs),
            shape,
            execution,
            (lanes, threshold),
            check,
            op,
        );
    }
    validate_output(T::DTYPE, shape, false, execution)?;
    if lanes <= 1 {
        let mut out = Vec::with_capacity(shape.len);
        out.extend(lhs.iter().zip(rhs).map(|(&a, &b)| op(a, b)));
        return T::wrap(out, shape.owned(), None);
    }
    let mut out = vec![T::default(); shape.len];
    for_each_chunk_mut(&mut out, lanes, 64, |start, dst| {
        let end = start + dst.len();
        for ((slot, &a), &b) in dst.iter_mut().zip(&lhs[start..end]).zip(&rhs[start..end]) {
            *slot = op(a, b);
        }
    });
    T::wrap(out, shape.owned(), None)
}

fn map_binary_serial_checked<T: PrimitiveOutput>(
    lhs: &[T],
    rhs: &[T],
    shape: Shape,
    check: &mut dyn FnMut() -> Result<()>,
    op: impl Fn(T, T) -> T,
) -> Result<Vec<T>> {
    let mut out = Vec::with_capacity(shape.len);
    for (left_block, right_block) in lhs
        .chunks(control::CHECK_INTERVAL)
        .zip(rhs.chunks(control::CHECK_INTERVAL))
    {
        check()?;
        out.extend(left_block.iter().zip(right_block).map(|(&a, &b)| op(a, b)));
    }
    Ok(out)
}

fn map_binary_pair_checked<T: PrimitiveOutput + Send + Sync>(
    (lhs, rhs): (&[T], &[T]),
    shape: Shape,
    execution: &ArrayExecutionOptions,
    (lanes, threshold): (usize, usize),
    check: &mut dyn FnMut() -> Result<()>,
    op: impl Fn(T, T) -> T + Sync,
) -> Result<NativeArray> {
    check()?;
    validate_output(T::DTYPE, shape, false, execution)?;
    let out = if lanes <= 1 {
        map_binary_serial_checked(lhs, rhs, shape, check, op)?
    } else {
        let mut buf = vec![T::default(); shape.len];
        for_each_chunk_mut_checked(
            &mut buf,
            lanes,
            64,
            lanes * band_per_lane(threshold),
            check,
            |start, dst| {
                let end = start + dst.len();
                for ((slot, &a), &b) in dst.iter_mut().zip(&lhs[start..end]).zip(&rhs[start..end]) {
                    *slot = op(a, b);
                }
            },
        )?;
        buf
    };
    control::finish(T::wrap(out, shape.owned(), None), check)
}

fn unary_owned_nullable(
    mut values: Vec<f64>,
    validity: datafusion::arrow::buffer::NullBuffer,
    shape: Box<[usize]>,
    op: impl Fn(f64) -> f64,
) -> Result<NativeArray> {
    for (index, value) in values.iter_mut().enumerate() {
        *value = if validity.is_valid(index) {
            op(*value)
        } else {
            0.0
        };
    }
    NativeArray::from_f64(values, shape.into_vec(), Some(validity))
}

/// Applies a Float64 unary operation in-place on an exclusively owned buffer.
pub(super) fn unary_owned_f64(
    left: OwnedF64,
    execution: &ArrayExecutionOptions,
    heavy: bool,
    op: impl Fn(f64) -> f64 + Sync,
) -> Result<NativeArray> {
    let OwnedF64 {
        mut values,
        validity,
        shape,
    } = left;
    let len = values.len();
    execution.validate_allocation(len, 0, 0)?;
    if let Some(mask) = validity
        && mask.null_count() != 0
    {
        return unary_owned_nullable(values, mask, shape, op);
    }
    let lanes = array_lanes(len, min_parallel(heavy));
    for_each_chunk_mut(&mut values, lanes, 64, |_, dst| {
        for value in dst {
            *value = op(*value);
        }
    });
    NativeArray::from_f64(values, shape.into_vec(), None)
}

/// Applies an in-place dense non-null Float64 binary operation on equal-shape
/// or scalar-broadcast operands.
pub(super) fn apply_owned_binary_dense(
    values: &mut [f64],
    shape: &[usize],
    right: ArrayView<'_>,
    op: impl Fn(f64, f64) -> f64 + Sync,
) -> bool {
    if right.shape() == shape
        && let Some(rhs) = right.packed_f64()
    {
        let lanes = array_lanes(values.len(), MIN_PARALLEL_FAST);
        for_each_chunk_mut(values, lanes, 64, |start, dst| {
            let end = start + dst.len();
            for (slot, &b) in dst.iter_mut().zip(&rhs[start..end]) {
                *slot = op(*slot, b);
            }
        });
        return true;
    }
    if right.is_scalar() {
        let scalar = right.number64(0).expect("non-null scalar operand");
        let lanes = array_lanes(values.len(), MIN_PARALLEL_FAST);
        for_each_chunk_mut(values, lanes, 64, |_, dst| {
            for slot in dst {
                *slot = op(*slot, scalar);
            }
        });
        return true;
    }
    broadcast2d::apply_owned_2d_f64(values, shape, right, &op)
}

#[inline]
fn select_bits_scalar(dst: &mut [f64], src: &[f64], scalar: f64, word: u64) {
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<4>();
    let (src_chunks, src_tail) = src.as_chunks::<4>();
    for (chunk_idx, (out, inp)) in dst_chunks.iter_mut().zip(src_chunks).enumerate() {
        let bits = (word >> (chunk_idx * 4)) & 0x0f;
        out[0] = if (bits & 1) != 0 { inp[0] } else { scalar };
        out[1] = if (bits & 2) != 0 { inp[1] } else { scalar };
        out[2] = if (bits & 4) != 0 { inp[2] } else { scalar };
        out[3] = if (bits & 8) != 0 { inp[3] } else { scalar };
    }
    let base = dst_chunks.len() * 4;
    for (lane, (out, &inp)) in dst_tail.iter_mut().zip(src_tail).enumerate() {
        *out = if (word >> (base + lane)) & 1 != 0 {
            inp
        } else {
            scalar
        };
    }
}

#[inline]
fn select_word_scalar_lazy(
    dst: &mut [f64],
    src: &[f64],
    scalar_view: ArrayView<'_>,
    cached_scalar: &mut Option<f64>,
    word: u64,
) {
    if word == u64::MAX {
        dst.copy_from_slice(src);
        return;
    }
    let scalar = *cached_scalar
        .get_or_insert_with(|| scalar_view.number64(0).expect("non-null selection scalar"));
    if word == 0 {
        dst.fill(scalar);
    } else {
        select_bits_scalar(dst, src, scalar, word);
    }
}

fn fill_where_scalar(
    bits: &BooleanBuffer,
    values: &[f64],
    scalar_view: ArrayView<'_>,
    scalar_on_true: bool,
    dst: &mut [f64],
) {
    let chunks = bits.bit_chunks();
    let flip = if scalar_on_true { u64::MAX } else { 0 };
    let mut cached_scalar: Option<f64> = None;
    let mut offset = 0_usize;
    for raw_word in &chunks {
        select_word_scalar_lazy(
            &mut dst[offset..offset + 64],
            &values[offset..offset + 64],
            scalar_view,
            &mut cached_scalar,
            raw_word ^ flip,
        );
        offset += 64;
    }
    fill_where_scalar_tail(
        &mut dst[offset..],
        &values[offset..],
        scalar_view,
        &mut cached_scalar,
        chunks.remainder_bits() ^ flip,
    );
}

fn fill_where_scalar_tail(
    dst: &mut [f64],
    src: &[f64],
    scalar_view: ArrayView<'_>,
    cached_scalar: &mut Option<f64>,
    word: u64,
) {
    if dst.is_empty() {
        return;
    }
    let mask = (1_u64 << dst.len()) - 1;
    if (word & mask) == mask {
        dst.copy_from_slice(src);
        return;
    }
    let scalar = *cached_scalar
        .get_or_insert_with(|| scalar_view.number64(0).expect("non-null selection scalar"));
    select_bits_scalar(dst, src, scalar, word);
}

fn where_f64_scalar_serial_checked(
    condition: &BooleanBuffer,
    values: &[f64],
    scalar_view: ArrayView<'_>,
    scalar_on_true: bool,
    out: &mut [f64],
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    for (idx, dst) in out.chunks_mut(control::CHECK_INTERVAL).enumerate() {
        check()?;
        let start = idx * control::CHECK_INTERVAL;
        let slice_bits = condition.slice(start, dst.len());
        fill_where_scalar(
            &slice_bits,
            &values[start..start + dst.len()],
            scalar_view,
            scalar_on_true,
            dst,
        );
    }
    Ok(())
}

fn where_f64_scalar_checked(
    condition: &BooleanBuffer,
    (values, scalar_view, scalar_on_true): (&[f64], ArrayView<'_>, bool),
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<NativeArray> {
    check()?;
    validate_output(ArrayDType::Float64, shape, false, execution)?;
    let lanes = array_lanes(shape.len, MIN_PARALLEL_FAST);
    let mut out = vec![0.0_f64; shape.len];
    if lanes <= 1 {
        where_f64_scalar_serial_checked(
            condition,
            values,
            scalar_view,
            scalar_on_true,
            &mut out,
            check,
        )?;
    } else {
        for_each_chunk_mut_checked(
            &mut out,
            lanes,
            64,
            lanes * PARALLEL_BAND_FAST,
            check,
            |start, dst| {
                let slice_bits = condition.slice(start, dst.len());
                fill_where_scalar(
                    &slice_bits,
                    &values[start..start + dst.len()],
                    scalar_view,
                    scalar_on_true,
                    dst,
                );
            },
        )?;
    }
    control::finish(NativeArray::from_f64(out, shape.owned(), None), check)
}

/// Fast 64-bit word-chunked `where_` for dense non-null `Float64` + scalar.
pub(super) fn where_f64_scalar(
    condition: &BooleanBuffer,
    (values, scalar_view, scalar_on_true): (&[f64], ArrayView<'_>, bool),
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    if let Some(check) = check {
        return where_f64_scalar_checked(
            condition,
            (values, scalar_view, scalar_on_true),
            shape,
            execution,
            check,
        );
    }
    validate_output(ArrayDType::Float64, shape, false, execution)?;
    let lanes = array_lanes(shape.len, MIN_PARALLEL_FAST);
    let mut out = vec![0.0_f64; shape.len];
    for_each_chunk_mut(&mut out, lanes, 64, |start, dst| {
        let slice_bits = condition.slice(start, dst.len());
        fill_where_scalar(
            &slice_bits,
            &values[start..start + dst.len()],
            scalar_view,
            scalar_on_true,
            dst,
        );
    });
    NativeArray::from_f64(out, shape.owned(), None)
}

#[inline]
fn select_word_pair(dst: &mut [f64], lhs: &[f64], rhs: &[f64], word: u64) {
    if word == u64::MAX {
        dst.copy_from_slice(lhs);
        return;
    }
    if word == 0 {
        dst.copy_from_slice(rhs);
        return;
    }
    select_bits_pair(dst, lhs, rhs, word);
}

#[inline]
fn select_bits_pair(dst: &mut [f64], lhs: &[f64], rhs: &[f64], word: u64) {
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<4>();
    let (lhs_chunks, lhs_tail) = lhs.as_chunks::<4>();
    let (rhs_chunks, rhs_tail) = rhs.as_chunks::<4>();
    for (chunk_idx, (out, (a, b))) in dst_chunks
        .iter_mut()
        .zip(lhs_chunks.iter().zip(rhs_chunks))
        .enumerate()
    {
        let bits = (word >> (chunk_idx * 4)) & 0x0f;
        out[0] = if (bits & 1) != 0 { a[0] } else { b[0] };
        out[1] = if (bits & 2) != 0 { a[1] } else { b[1] };
        out[2] = if (bits & 4) != 0 { a[2] } else { b[2] };
        out[3] = if (bits & 8) != 0 { a[3] } else { b[3] };
    }
    let base = dst_chunks.len() * 4;
    for (lane, (out, (&a, &b))) in dst_tail
        .iter_mut()
        .zip(lhs_tail.iter().zip(rhs_tail))
        .enumerate()
    {
        *out = if (word >> (base + lane)) & 1 != 0 {
            a
        } else {
            b
        };
    }
}

fn fill_where_pair(bits: &BooleanBuffer, lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let chunks = bits.bit_chunks();
    let mut offset = 0_usize;
    for word in &chunks {
        select_word_pair(
            &mut dst[offset..offset + 64],
            &lhs[offset..offset + 64],
            &rhs[offset..offset + 64],
            word,
        );
        offset += 64;
    }
    if offset < dst.len() {
        select_bits_pair(
            &mut dst[offset..],
            &lhs[offset..],
            &rhs[offset..],
            chunks.remainder_bits(),
        );
    }
}

fn where_f64_pair_serial_checked(
    condition: &BooleanBuffer,
    lhs: &[f64],
    rhs: &[f64],
    out: &mut [f64],
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    for (idx, dst) in out.chunks_mut(control::CHECK_INTERVAL).enumerate() {
        check()?;
        let start = idx * control::CHECK_INTERVAL;
        let end = start + dst.len();
        let slice_bits = condition.slice(start, dst.len());
        fill_where_pair(&slice_bits, &lhs[start..end], &rhs[start..end], dst);
    }
    Ok(())
}

fn where_f64_pair_checked(
    condition: &BooleanBuffer,
    lhs: &[f64],
    rhs: &[f64],
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<NativeArray> {
    check()?;
    validate_output(ArrayDType::Float64, shape, false, execution)?;
    let lanes = array_lanes(shape.len, MIN_PARALLEL_FAST);
    let mut out = vec![0.0_f64; shape.len];
    if lanes <= 1 {
        where_f64_pair_serial_checked(condition, lhs, rhs, &mut out, check)?;
    } else {
        for_each_chunk_mut_checked(
            &mut out,
            lanes,
            64,
            lanes * PARALLEL_BAND_FAST,
            check,
            |start, dst| {
                let end = start + dst.len();
                let slice_bits = condition.slice(start, dst.len());
                fill_where_pair(&slice_bits, &lhs[start..end], &rhs[start..end], dst);
            },
        )?;
    }
    control::finish(NativeArray::from_f64(out, shape.owned(), None), check)
}

/// Fast 64-bit word-chunked `where_` for two dense non-null `Float64` vectors.
pub(super) fn where_f64_pair(
    condition: &BooleanBuffer,
    lhs: &[f64],
    rhs: &[f64],
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    if let Some(check) = check {
        return where_f64_pair_checked(condition, lhs, rhs, shape, execution, check);
    }
    validate_output(ArrayDType::Float64, shape, false, execution)?;
    let lanes = array_lanes(shape.len, MIN_PARALLEL_FAST);
    let mut out = vec![0.0_f64; shape.len];
    for_each_chunk_mut(&mut out, lanes, 64, |start, dst| {
        let end = start + dst.len();
        let slice_bits = condition.slice(start, dst.len());
        fill_where_pair(&slice_bits, &lhs[start..end], &rhs[start..end], dst);
    });
    NativeArray::from_f64(out, shape.owned(), None)
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::{ArrowNativeTypeOp, AsArray, BooleanArray};
    use datafusion::arrow::buffer::BooleanBuffer;
    use datafusion::arrow::datatypes::Float64Type;
    use datafusion::common::float_semantics::normalize_float;

    use super::apply_owned_binary_dense;

    use crate::array::{
        ArrayExecutionOptions, ArrayView, NativeArray, add, divide, equal, exp, greater,
        greater_equal, less, less_equal, log, multiply, neg, not_equal, sqrt, subtract, where_,
    };

    type CmpFn =
        fn(ArrayView<'_>, ArrayView<'_>, &ArrayExecutionOptions) -> crate::Result<NativeArray>;
    type RefFn = fn(f64, f64) -> bool;

    #[test]
    fn packed_compare_f64_matches_arrow_total_order_on_all_ieee_edge_cases() {
        let specials = [
            f64::from_bits(0xfff8_0000_0000_0000),
            f64::from_bits(0xfff0_0000_0000_0001),
            f64::NEG_INFINITY,
            f64::MIN,
            -1.0,
            -f64::MIN_POSITIVE,
            -f64::from_bits(1),
            -0.0,
            0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            1.0,
            f64::MAX,
            f64::INFINITY,
            f64::from_bits(0x7ff0_0000_0000_0001),
            f64::from_bits(0x7ff8_0000_0000_0000),
            f64::from_bits(0x7ff8_0000_0000_0042),
        ];
        let vec_arr = NativeArray::from_f64(specials.to_vec(), vec![specials.len()], None).unwrap();
        let exec = ArrayExecutionOptions::default();

        let ops: [(CmpFn, RefFn); 6] = [
            (less, ArrowNativeTypeOp::is_lt),
            (less_equal, ArrowNativeTypeOp::is_le),
            (greater, ArrowNativeTypeOp::is_gt),
            (greater_equal, ArrowNativeTypeOp::is_ge),
            (equal, ArrowNativeTypeOp::is_eq),
            (not_equal, ArrowNativeTypeOp::is_ne),
        ];

        for &scalar in &specials {
            let scalar_view = ArrayView::scalar_f64(Some(scalar));
            for &(op_fn, ref_fn) in &ops {
                let actual = op_fn(vec_arr.view(), scalar_view, &exec).unwrap();
                let actual_bool = actual
                    .as_arrow()
                    .as_any()
                    .downcast_ref::<BooleanArray>()
                    .unwrap();
                for (i, &val) in specials.iter().enumerate() {
                    let expected = ref_fn(normalize_float(val), normalize_float(scalar));
                    assert_eq!(
                        actual_bool.value(i),
                        expected,
                        "vec op scalar i={i} val={:#018x} norm_val={:#018x} scalar={:#018x} norm_scalar={:#018x}",
                        val.to_bits(),
                        normalize_float(val).to_bits(),
                        scalar.to_bits(),
                        normalize_float(scalar).to_bits(),
                    );
                }
                let flipped = op_fn(scalar_view, vec_arr.view(), &exec).unwrap();
                let flipped_bool = flipped
                    .as_arrow()
                    .as_any()
                    .downcast_ref::<BooleanArray>()
                    .unwrap();
                for (i, &val) in specials.iter().enumerate() {
                    let expected = ref_fn(normalize_float(scalar), normalize_float(val));
                    assert_eq!(flipped_bool.value(i), expected);
                }
            }
        }
    }

    #[test]
    fn packed_arithmetic_matches_scalar_across_parallel_sizes() {
        let len = 300_003_usize;
        let x_vals: Vec<f64> = (0..len)
            .map(|i| f64::from(u32::try_from(i % 97).unwrap()) * 0.125 + 16.0)
            .collect();
        let y_vals: Vec<f64> = (0..len)
            .map(|i| f64::from(u32::try_from(i % 53).unwrap()) * 0.25 + 1.0)
            .collect();
        let x = NativeArray::from_f64(x_vals.clone(), vec![len], None).unwrap();
        let y = NativeArray::from_f64(y_vals.clone(), vec![len], None).unwrap();
        let exec = ArrayExecutionOptions::default();

        let prod = multiply(x.view(), x.view(), &exec).unwrap();
        let added = add(prod.view(), ArrayView::scalar_f64(Some(1.0)), &exec).unwrap();
        let rooted = sqrt(added.view(), &exec).unwrap();
        let got = rooted.as_arrow().as_primitive::<Float64Type>().values();
        for (i, &v) in x_vals.iter().enumerate() {
            assert_eq!(got[i].to_bits(), (v * v + 1.0).sqrt().to_bits());
        }

        let sub = subtract(ArrayView::scalar_f64(Some(100.0)), y.view(), &exec).unwrap();
        let div = divide(sub.view(), y.view(), &exec).unwrap();
        let div_vals = div.as_arrow().as_primitive::<Float64Type>().values();
        for (i, &b) in y_vals.iter().enumerate() {
            assert_eq!(div_vals[i].to_bits(), ((100.0 - b) / b).to_bits());
        }

        let negated = neg(y.view(), &exec).unwrap();
        let logged = log(y.view(), &exec).unwrap();
        let exped = exp(logged.view(), &exec).unwrap();
        assert_eq!(
            negated
                .as_arrow()
                .as_primitive::<Float64Type>()
                .value(0)
                .to_bits(),
            (-y_vals[0]).to_bits()
        );
        assert_eq!(
            exped
                .as_arrow()
                .as_primitive::<Float64Type>()
                .value(0)
                .to_bits(),
            y_vals[0].ln().exp().to_bits()
        );
    }

    #[test]
    fn packed_where_handles_parallel_sizes_and_nonzero_bit_offsets() {
        let len = 300_003_usize;
        let x_vals: Vec<f64> = (0..len)
            .map(|i| f64::from(u32::try_from(i % 97).unwrap()) * 0.125 + 16.0)
            .collect();
        let y_vals: Vec<f64> = (0..len)
            .map(|i| f64::from(u32::try_from(i % 53).unwrap()) * 0.25 + 1.0)
            .collect();
        let x = NativeArray::from_f64(x_vals.clone(), vec![len], None).unwrap();
        let exec = ArrayExecutionOptions::default();

        let cond = greater_equal(x.view(), ArrayView::scalar_f64(Some(20.0)), &exec).unwrap();
        let selected = where_(
            cond.view(),
            x.view(),
            ArrayView::scalar_f64(Some(0.0)),
            &exec,
        )
        .unwrap();
        let sel_vals = selected.as_arrow().as_primitive::<Float64Type>().values();
        for (i, &v) in x_vals.iter().enumerate() {
            let expected = if v >= 20.0 { v } else { 0.0 };
            assert_eq!(sel_vals[i].to_bits(), expected.to_bits());
        }

        let cond_buf = cond
            .as_arrow()
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap()
            .values();
        let shifted_len = len - 17;
        let sliced_buf = cond_buf.slice(17, shifted_len);
        let cond_view = ArrayView::from_boolean(&sliced_buf, None).unwrap();
        let x_sub = NativeArray::from_f64(x_vals[17..].to_vec(), vec![shifted_len], None).unwrap();
        let y_sub = NativeArray::from_f64(y_vals[17..].to_vec(), vec![shifted_len], None).unwrap();
        let pair = where_(cond_view, x_sub.view(), y_sub.view(), &exec).unwrap();
        let pair_vals = pair.as_arrow().as_primitive::<Float64Type>().values();
        for i in 0..shifted_len {
            let expected = if x_vals[17 + i] >= 20.0 {
                x_vals[17 + i]
            } else {
                y_vals[17 + i]
            };
            assert_eq!(pair_vals[i].to_bits(), expected.to_bits());
        }
    }

    fn assert_bool_bits(arr: &NativeArray, expected: &[bool]) {
        let bits = arr
            .as_arrow()
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap();
        for (i, &exp) in expected.iter().enumerate() {
            assert_eq!(bits.value(i), exp, "len={} i={i}", expected.len());
        }
    }

    fn verify_bool_window(
        a_bools: &[bool],
        b_bools: &[bool],
        a_full: &BooleanBuffer,
        b_full: &BooleanBuffer,
        (offset_a, offset_b, len): (usize, usize, usize),
    ) {
        use crate::array::{
            elementwise::{
                equal_checked, logical_and_checked, logical_not_checked, logical_or_checked,
                logical_xor_checked, not_equal_checked,
            },
            logical_and, logical_not, logical_or, logical_xor,
        };

        let exec = ArrayExecutionOptions::default();
        let a_slice = a_full.slice(offset_a, len);
        let b_slice = b_full.slice(offset_b, len);
        let va = ArrayView::from_boolean(&a_slice, None).unwrap();
        let vb = ArrayView::from_boolean(&b_slice, None).unwrap();
        let xs = &a_bools[offset_a..offset_a + len];
        let ys = &b_bools[offset_b..offset_b + len];

        let want_not: Vec<bool> = xs.iter().map(|&x| !x).collect();
        let want_and: Vec<bool> = xs.iter().zip(ys).map(|(&x, &y)| x & y).collect();
        let want_disj: Vec<bool> = xs.iter().zip(ys).map(|(&x, &y)| x | y).collect();
        let want_excl: Vec<bool> = xs.iter().zip(ys).map(|(&x, &y)| x ^ y).collect();
        let want_same: Vec<bool> = xs.iter().zip(ys).map(|(&x, &y)| x == y).collect();
        let want_diff: Vec<bool> = xs.iter().zip(ys).map(|(&x, &y)| x != y).collect();

        assert_bool_bits(&logical_not(va, &exec).unwrap(), &want_not);
        assert_bool_bits(
            &logical_not_checked(va, &exec, &mut || Ok(())).unwrap(),
            &want_not,
        );
        assert_bool_bits(&logical_and(va, vb, &exec).unwrap(), &want_and);
        assert_bool_bits(
            &logical_and_checked(va, vb, &exec, &mut || Ok(())).unwrap(),
            &want_and,
        );
        assert_bool_bits(&logical_or(va, vb, &exec).unwrap(), &want_disj);
        assert_bool_bits(
            &logical_or_checked(va, vb, &exec, &mut || Ok(())).unwrap(),
            &want_disj,
        );
        assert_bool_bits(&logical_xor(va, vb, &exec).unwrap(), &want_excl);
        assert_bool_bits(
            &logical_xor_checked(va, vb, &exec, &mut || Ok(())).unwrap(),
            &want_excl,
        );
        assert_bool_bits(&equal(va, vb, &exec).unwrap(), &want_same);
        assert_bool_bits(
            &equal_checked(va, vb, &exec, &mut || Ok(())).unwrap(),
            &want_same,
        );
        assert_bool_bits(&not_equal(va, vb, &exec).unwrap(), &want_diff);
        assert_bool_bits(
            &not_equal_checked(va, vb, &exec, &mut || Ok(())).unwrap(),
            &want_diff,
        );
    }

    #[test]
    fn packed_boolean_word_ops_match_scalar_across_offsets_lengths_and_checked() {
        use crate::array::{logical_and, logical_or};

        let exec = ArrayExecutionOptions::default();
        let raw_len = 10_000_usize;
        let a_bools: Vec<bool> = (0..raw_len).map(|i| (i * 3 + 1) % 5 < 2).collect();
        let b_bools: Vec<bool> = (0..raw_len).map(|i| (i * 7 + 2) % 6 < 3).collect();
        let a_full = BooleanBuffer::from(a_bools.clone());
        let b_full = BooleanBuffer::from(b_bools.clone());

        for spec in [
            (0_usize, 0_usize, 0_usize),
            (0, 0, 1),
            (3, 5, 7),
            (2, 9, 57),
            (7, 1, 63),
            (13, 29, 64),
            (17, 3, 65),
            (9, 14, 127),
            (5, 19, 129),
            (11, 23, 8_257),
        ] {
            verify_bool_window(&a_bools, &b_bools, &a_full, &b_full, spec);
        }

        let a_slice = a_full.slice(11, 129);
        let va = ArrayView::from_boolean(&a_slice, None).unwrap();
        let xs = &a_bools[11..140];
        for scalar in [false, true] {
            let vs = ArrayView::scalar_boolean(Some(scalar));
            let exp_and: Vec<bool> = xs.iter().map(|&x| x && scalar).collect();
            let exp_or: Vec<bool> = xs.iter().map(|&x| scalar || x).collect();
            let exp_eq: Vec<bool> = xs.iter().map(|&x| x == scalar).collect();
            assert_bool_bits(&logical_and(va, vs, &exec).unwrap(), &exp_and);
            assert_bool_bits(&logical_or(vs, va, &exec).unwrap(), &exp_or);
            assert_bool_bits(&equal(va, vs, &exec).unwrap(), &exp_eq);
        }
    }

    #[test]
    fn packed_compare_f64_pair_matches_total_order_on_all_ieee_edge_cases() {
        let exec = ArrayExecutionOptions::default();
        let specials = [
            f64::from_bits(0xfff8_0000_0000_0000),
            f64::from_bits(0xfff0_0000_0000_0001),
            f64::NEG_INFINITY,
            f64::MIN,
            -1.0,
            -f64::MIN_POSITIVE,
            -f64::from_bits(1),
            -0.0,
            0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            1.0,
            f64::MAX,
            f64::INFINITY,
            f64::from_bits(0x7ff0_0000_0000_0001),
            f64::from_bits(0x7ff8_0000_0000_0000),
            f64::from_bits(0x7ff8_0000_0000_0042),
        ];
        let mut lhs = Vec::with_capacity(specials.len() * specials.len());
        let mut rhs = Vec::with_capacity(specials.len() * specials.len());
        for &a in &specials {
            for &b in &specials {
                lhs.push(a);
                rhs.push(b);
            }
        }
        let a64 = NativeArray::from_f64(lhs.clone(), vec![lhs.len()], None).unwrap();
        let b64 = NativeArray::from_f64(rhs.clone(), vec![rhs.len()], None).unwrap();
        let ops: [(CmpFn, RefFn); 6] = [
            (less, ArrowNativeTypeOp::is_lt),
            (less_equal, ArrowNativeTypeOp::is_le),
            (greater, ArrowNativeTypeOp::is_gt),
            (greater_equal, ArrowNativeTypeOp::is_ge),
            (equal, ArrowNativeTypeOp::is_eq),
            (not_equal, ArrowNativeTypeOp::is_ne),
        ];
        for &(op_fn, ref_fn) in &ops {
            let expected: Vec<bool> = lhs
                .iter()
                .zip(&rhs)
                .map(|(&x, &y)| ref_fn(normalize_float(x), normalize_float(y)))
                .collect();
            assert_bool_bits(&op_fn(a64.view(), b64.view(), &exec).unwrap(), &expected);
        }
    }

    #[test]
    fn packed_compare_f32_i32_and_parallel_checked_match_scalar() {
        use crate::array::elementwise::less_checked;

        let exec = ArrayExecutionOptions::default();
        let s32 = [
            f32::from_bits(0xffc0_0000),
            f32::NEG_INFINITY,
            -1.0,
            -0.0,
            0.0,
            1.0,
            f32::INFINITY,
            f32::from_bits(0x7fc0_0042),
        ];
        let mut lhs32 = Vec::new();
        let mut rhs32 = Vec::new();
        for &a in &s32 {
            for &b in &s32 {
                lhs32.push(a);
                rhs32.push(b);
            }
        }
        let a32 = NativeArray::from_f32(lhs32.clone(), vec![lhs32.len()], None).unwrap();
        let b32 = NativeArray::from_f32(rhs32.clone(), vec![rhs32.len()], None).unwrap();
        let exp32: Vec<bool> = lhs32
            .iter()
            .zip(&rhs32)
            .map(|(&x, &y)| normalize_float(x).is_le(normalize_float(y)))
            .collect();
        assert_bool_bits(&less_equal(a32.view(), b32.view(), &exec).unwrap(), &exp32);

        let i_lhs = vec![i32::MIN, -1, 0, 1, i32::MAX];
        let i_rhs = vec![0, -1, -5, 1, i32::MIN];
        let ai = NativeArray::from_i32(i_lhs.clone(), vec![5], None).unwrap();
        let bi = NativeArray::from_i32(i_rhs.clone(), vec![5], None).unwrap();
        let exp_i: Vec<bool> = i_lhs.iter().zip(&i_rhs).map(|(&x, &y)| x >= y).collect();
        assert_bool_bits(&greater_equal(ai.view(), bi.view(), &exec).unwrap(), &exp_i);

        let big_len = 300_003_usize;
        let bx: Vec<f64> = (0..big_len)
            .map(|i| f64::from(u32::try_from(i % 97).unwrap()))
            .collect();
        let by: Vec<f64> = (0..big_len)
            .map(|i| f64::from(u32::try_from((i * 3) % 97).unwrap()))
            .collect();
        let big_a = NativeArray::from_f64(bx.clone(), vec![big_len], None).unwrap();
        let big_b = NativeArray::from_f64(by.clone(), vec![big_len], None).unwrap();
        let exp_big: Vec<bool> = bx.iter().zip(&by).map(|(&x, &y)| x < y).collect();
        assert_bool_bits(&less(big_a.view(), big_b.view(), &exec).unwrap(), &exp_big);
        assert_bool_bits(
            &less_checked(big_a.view(), big_b.view(), &exec, &mut || Ok(())).unwrap(),
            &exp_big,
        );
    }

    fn assert_f64_vec_bits(actual: &[f64], expected: &[f64]) {
        let a_bits: Vec<u64> = actual.iter().map(|v| v.to_bits()).collect();
        let e_bits: Vec<u64> = expected.iter().map(|v| v.to_bits()).collect();
        assert_eq!(a_bits, e_bits);
    }

    #[test]
    fn packed_broadcast_2d_matches_scalar_and_owned_in_place() {
        use crate::array::elementwise::{add_checked, subtract_checked};

        let exec = ArrayExecutionOptions::default();
        let (rows, cols) = (300_usize, 901_usize);
        let mat: Vec<f64> = (0..rows * cols)
            .map(|i| f64::from(u32::try_from(i % 131).unwrap()) * 0.25 + 1.0)
            .collect();
        let row_v: Vec<f64> = (0..cols)
            .map(|i| f64::from(u32::try_from(i % 37).unwrap()) * 0.5 + 2.0)
            .collect();
        let col_v: Vec<f64> = (0..rows)
            .map(|i| f64::from(u32::try_from(i % 29).unwrap()) * 0.125 + 3.0)
            .collect();

        let m = NativeArray::from_f64(mat.clone(), vec![rows, cols], None).unwrap();
        let rv = NativeArray::from_f64(row_v.clone(), vec![1, cols], None).unwrap();
        let rv1d = NativeArray::from_f64(row_v.clone(), vec![cols], None).unwrap();
        let cv = NativeArray::from_f64(col_v.clone(), vec![rows, 1], None).unwrap();

        let want_row_rhs: Vec<f64> = (0..rows * cols)
            .map(|idx| mat[idx] - row_v[idx % cols])
            .collect();
        let want_row_lhs: Vec<f64> = (0..rows * cols)
            .map(|idx| row_v[idx % cols] - mat[idx])
            .collect();
        let want_col_rhs: Vec<f64> = (0..rows * cols)
            .map(|idx| mat[idx] / col_v[idx / cols])
            .collect();
        let want_col_lhs: Vec<f64> = (0..rows * cols)
            .map(|idx| col_v[idx / cols] + mat[idx])
            .collect();

        let out_row_rhs = subtract(m.view(), rv.view(), &exec).unwrap();
        let out_row_1d = subtract_checked(m.view(), rv1d.view(), &exec, &mut || Ok(())).unwrap();
        let out_row_lhs = subtract(rv.view(), m.view(), &exec).unwrap();
        let out_col_rhs = divide(m.view(), cv.view(), &exec).unwrap();
        let out_col_lhs = add_checked(cv.view(), m.view(), &exec, &mut || Ok(())).unwrap();

        assert_f64_vec_bits(
            out_row_rhs
                .as_arrow()
                .as_primitive::<Float64Type>()
                .values(),
            &want_row_rhs,
        );
        assert_f64_vec_bits(
            out_row_1d.as_arrow().as_primitive::<Float64Type>().values(),
            &want_row_rhs,
        );
        assert_f64_vec_bits(
            out_row_lhs
                .as_arrow()
                .as_primitive::<Float64Type>()
                .values(),
            &want_row_lhs,
        );
        assert_f64_vec_bits(
            out_col_rhs
                .as_arrow()
                .as_primitive::<Float64Type>()
                .values(),
            &want_col_rhs,
        );
        assert_f64_vec_bits(
            out_col_lhs
                .as_arrow()
                .as_primitive::<Float64Type>()
                .values(),
            &want_col_lhs,
        );

        let mut owned_row = mat.clone();
        assert!(apply_owned_binary_dense(
            &mut owned_row,
            &[rows, cols],
            rv.view(),
            |a, b| a - b,
        ));
        assert_f64_vec_bits(&owned_row, &want_row_rhs);
        let mut owned_col = mat;
        assert!(apply_owned_binary_dense(
            &mut owned_col,
            &[rows, cols],
            cv.view(),
            |a, b| a / b,
        ));
        assert_f64_vec_bits(&owned_col, &want_col_rhs);
    }

    #[test]
    fn packed_parallel_checked_add_and_where_cancel_and_match_unchecked() {
        use crate::{
            CalcFlowError,
            array::elementwise::{add_checked, where_checked},
        };

        let exec = ArrayExecutionOptions::default();
        let len = 300_003_usize;
        let x_vals: Vec<f64> = (0..len)
            .map(|i| f64::from(u32::try_from(i % 97).unwrap()) * 0.25 + 1.0)
            .collect();
        let y_vals: Vec<f64> = (0..len)
            .map(|i| f64::from(u32::try_from(i % 53).unwrap()) * 0.5 + 2.0)
            .collect();
        let x = NativeArray::from_f64(x_vals, vec![len], None).unwrap();
        let y = NativeArray::from_f64(y_vals, vec![len], None).unwrap();

        let mut calls = 0_usize;
        let err = add_checked(x.view(), y.view(), &exec, &mut || {
            calls += 1;
            if calls == 2 {
                Err(CalcFlowError::Cancelled {
                    run_id: "s19".into(),
                })
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert!(matches!(err, CalcFlowError::Cancelled { .. }));

        let cond = greater_equal(x.view(), y.view(), &exec).unwrap();
        let w_u = where_(cond.view(), x.view(), y.view(), &exec).unwrap();
        let w_c = where_checked(cond.view(), x.view(), y.view(), &exec, &mut || Ok(())).unwrap();
        assert_f64_vec_bits(
            w_u.as_arrow().as_primitive::<Float64Type>().values(),
            w_c.as_arrow().as_primitive::<Float64Type>().values(),
        );
    }
}
