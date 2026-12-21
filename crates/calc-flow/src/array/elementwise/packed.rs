//! Dense non-null SIMD-friendly and multi-threaded fast paths for `elementwise`.

use datafusion::arrow::buffer::{BooleanBuffer, Buffer};

use super::{ArrayView, OwnedF64, PrimitiveOutput, Shape, validate_output};
use crate::{
    Result,
    array::{
        ArrayDType, ArrayExecutionOptions, FloatValues, NativeArray, control,
        parallel::{array_lanes, for_each_chunk_mut},
    },
};

pub(super) const MIN_PARALLEL_FAST: usize = 262_144;
pub(super) const MIN_PARALLEL_MATH: usize = 65_536;

const fn min_parallel(heavy: bool) -> usize {
    if heavy {
        MIN_PARALLEL_MATH
    } else {
        MIN_PARALLEL_FAST
    }
}

#[derive(Clone, Copy)]
pub(super) enum CmpOp {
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
    if let Some(check) = check {
        return map_unary_checked(values, shape, execution, check, op);
    }
    validate_output(O::DTYPE, shape, false, execution)?;
    let lanes = array_lanes(shape.len, threshold);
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

fn map_unary_checked<I: Copy, O: PrimitiveOutput>(
    values: &[I],
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
    op: impl Fn(I) -> O,
) -> Result<NativeArray> {
    check()?;
    validate_output(O::DTYPE, shape, false, execution)?;
    let mut out = Vec::with_capacity(shape.len);
    for block in values.chunks(control::CHECK_INTERVAL) {
        check()?;
        out.extend(block.iter().map(|&v| op(v)));
    }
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
    let operands = classify_f64(left, right, shape.len)?;
    Some(eval_dense_binary(
        operands,
        shape,
        execution,
        check,
        min_parallel(heavy),
        op,
    ))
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
    let operands = classify_f32(left, right, shape.len)?;
    Some(eval_dense_binary(
        operands,
        shape,
        execution,
        check,
        min_parallel(heavy),
        op,
    ))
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
    if let Some(check) = check {
        return map_binary_pair_checked(lhs, rhs, shape, execution, check, op);
    }
    validate_output(T::DTYPE, shape, false, execution)?;
    let lanes = array_lanes(shape.len, threshold);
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

fn map_binary_pair_checked<T: PrimitiveOutput>(
    lhs: &[T],
    rhs: &[T],
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
    op: impl Fn(T, T) -> T,
) -> Result<NativeArray> {
    check()?;
    validate_output(T::DTYPE, shape, false, execution)?;
    let mut out = Vec::with_capacity(shape.len);
    for (left_block, right_block) in lhs
        .chunks(control::CHECK_INTERVAL)
        .zip(rhs.chunks(control::CHECK_INTERVAL))
    {
        check()?;
        out.extend(left_block.iter().zip(right_block).map(|(&a, &b)| op(a, b)));
    }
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
    false
}

#[inline]
fn pack_cmp_slice(values: &[f64], predicate: &impl Fn(f64) -> bool) -> u8 {
    let mut byte = 0_u8;
    for (bit, &value) in values.iter().enumerate() {
        byte |= u8::from(predicate(value)) << bit;
    }
    byte
}

fn fill_cmp_bytes(values: &[f64], dst: &mut [u8], predicate: impl Fn(f64) -> bool) {
    let (groups, tail) = values.as_chunks::<8>();
    for (out, group) in dst.iter_mut().zip(groups) {
        *out = pack_cmp_slice(group, &predicate);
    }
    if !tail.is_empty() {
        dst[groups.len()] = pack_cmp_slice(tail, &predicate);
    }
}

fn cmp_f64_scalar_run(
    values: &[f64],
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
    predicate: impl Fn(f64) -> bool + Sync,
) -> Result<NativeArray> {
    if let Some(check) = check {
        return cmp_f64_scalar_checked(values, shape, execution, check, predicate);
    }
    validate_output(ArrayDType::Boolean, shape, false, execution)?;
    let byte_len = shape.len.div_ceil(8);
    let lanes = array_lanes(shape.len, MIN_PARALLEL_FAST);
    let mut mask = vec![0_u8; byte_len];
    for_each_chunk_mut(&mut mask, lanes, 512, |byte_start, dst| {
        let start = byte_start * 8;
        let end = (start + dst.len() * 8).min(shape.len);
        fill_cmp_bytes(&values[start..end], dst, &predicate);
    });
    NativeArray::from_boolean(
        BooleanBuffer::new(Buffer::from_vec(mask), 0, shape.len),
        shape.owned(),
        None,
    )
}

fn cmp_f64_scalar_checked(
    values: &[f64],
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
    predicate: impl Fn(f64) -> bool,
) -> Result<NativeArray> {
    check()?;
    validate_output(ArrayDType::Boolean, shape, false, execution)?;
    let (groups, tail) = values.as_chunks::<8>();
    let mut mask = Vec::with_capacity(shape.len.div_ceil(8));
    for block in groups.chunks(control::CHECK_INTERVAL / 8) {
        check()?;
        mask.extend(block.iter().map(|group| pack_cmp_slice(group, &predicate)));
    }
    if !tail.is_empty() {
        control::checkpoint(groups.len() * 8, check)?;
        mask.push(pack_cmp_slice(tail, &predicate));
    }
    control::finish(
        NativeArray::from_boolean(
            BooleanBuffer::new(Buffer::from_vec(mask), 0, shape.len),
            shape.owned(),
            None,
        ),
        check,
    )
}

#[inline]
const fn total_order_key(value: f64) -> i64 {
    let bits = value.to_bits().cast_signed();
    bits ^ ((bits >> 63).cast_unsigned() >> 1).cast_signed()
}

fn compare_f64_zero_scalar(
    values: &[f64],
    op: CmpOp,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    match op {
        CmpOp::Lt => {
            cmp_f64_scalar_run(values, shape, execution, check, |v| total_order_key(v) < -1)
        }
        CmpOp::Le => {
            cmp_f64_scalar_run(values, shape, execution, check, |v| total_order_key(v) <= 0)
        }
        CmpOp::Gt => {
            cmp_f64_scalar_run(values, shape, execution, check, |v| total_order_key(v) > 0)
        }
        CmpOp::Ge => cmp_f64_scalar_run(values, shape, execution, check, |v| {
            total_order_key(v) >= -1
        }),
        CmpOp::Eq => {
            cmp_f64_scalar_run(values, shape, execution, check, |v| (v.to_bits() << 1) == 0)
        }
        CmpOp::Ne => {
            cmp_f64_scalar_run(values, shape, execution, check, |v| (v.to_bits() << 1) != 0)
        }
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
    let key = total_order_key(scalar);
    match op {
        CmpOp::Lt => cmp_f64_scalar_run(values, shape, execution, check, |v| {
            total_order_key(v) < key
        }),
        CmpOp::Le => cmp_f64_scalar_run(values, shape, execution, check, |v| {
            total_order_key(v) <= key
        }),
        CmpOp::Gt => cmp_f64_scalar_run(values, shape, execution, check, |v| {
            total_order_key(v) > key
        }),
        CmpOp::Ge => cmp_f64_scalar_run(values, shape, execution, check, |v| {
            total_order_key(v) >= key
        }),
        CmpOp::Eq => cmp_f64_scalar_run(values, shape, execution, check, |v| {
            total_order_key(v) == key
        }),
        CmpOp::Ne => cmp_f64_scalar_run(values, shape, execution, check, |v| {
            total_order_key(v) != key
        }),
    }
}

/// Branchless total-order comparison (`-0.0 == +0.0`, exact `f64::total_cmp`
/// over all IEEE-754 bit patterns including signed NaNs and payloads).
pub(super) fn compare_f64_scalar(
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

#[inline]
fn select_bits_scalar(dst: &mut [f64], src: &[f64], scalar: f64, word: u64) {
    for (lane, out) in dst.iter_mut().enumerate() {
        *out = if (word >> lane) & 1 != 0 {
            src[lane]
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

fn where_f64_scalar_checked(
    condition: &BooleanBuffer,
    values: &[f64],
    scalar_view: ArrayView<'_>,
    scalar_on_true: bool,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<NativeArray> {
    check()?;
    validate_output(ArrayDType::Float64, shape, false, execution)?;
    let mut out = vec![0.0_f64; shape.len];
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
            values,
            scalar_view,
            scalar_on_true,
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
    for (lane, out) in dst.iter_mut().enumerate() {
        *out = if (word >> lane) & 1 != 0 {
            lhs[lane]
        } else {
            rhs[lane]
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
    let mut out = vec![0.0_f64; shape.len];
    for (idx, dst) in out.chunks_mut(control::CHECK_INTERVAL).enumerate() {
        check()?;
        let start = idx * control::CHECK_INTERVAL;
        let end = start + dst.len();
        let slice_bits = condition.slice(start, dst.len());
        fill_where_pair(&slice_bits, &lhs[start..end], &rhs[start..end], dst);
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
    use datafusion::arrow::datatypes::Float64Type;
    use datafusion::common::float_semantics::normalize_float;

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
}
