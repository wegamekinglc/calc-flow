//! 64-bit word-level Boolean elementwise kernels for dense non-null buffers.

use datafusion::arrow::buffer::{BooleanBuffer, Buffer};

use super::super::{ArrayView, Shape, validate_output};
use crate::{
    Result,
    array::{
        ArrayDType, ArrayExecutionOptions, NativeArray, control,
        parallel::{array_lanes, for_each_chunk_mut, for_each_chunk_mut_checked},
    },
};

/// Bit threshold above which bitwise kernels fan out across worker lanes.
/// Below 16M bits (2 MiB), a single thread's 64-bit word loop finishes in
/// under ~100 us, where thread spawn overhead would outweigh memory bandwidth.
const MIN_PARALLEL_BOOL_BITS: usize = 16_777_216;
const CHECK_BYTES: usize = control::CHECK_INTERVAL / 8;
const PARALLEL_BAND_BYTES: usize = 262_144;

#[derive(Clone, Copy)]
pub(in super::super) enum BoolBinOp {
    And,
    Or,
    Xor,
    Eq,
    Ne,
}

#[inline]
const fn apply_word(op: BoolBinOp, a: u64, b: u64) -> u64 {
    match op {
        BoolBinOp::And => a & b,
        BoolBinOp::Or => a | b,
        BoolBinOp::Xor | BoolBinOp::Ne => a ^ b,
        BoolBinOp::Eq => !(a ^ b),
    }
}

#[inline]
const fn tail_mask(bit_len: usize) -> u64 {
    let rem = bit_len & 63;
    if rem == 0 { 0 } else { (1_u64 << rem) - 1 }
}

#[inline]
fn write_tail_word(dst: &mut [u8], word: u64) {
    if !dst.is_empty() {
        let bytes = word.to_le_bytes();
        dst.copy_from_slice(&bytes[..dst.len()]);
    }
}

fn fill_not_bytes(bits: &BooleanBuffer, dst: &mut [u8], bit_len: usize) {
    let chunks = bits.bit_chunks();
    let full_bytes = (bit_len / 64) * 8;
    for (slot, word) in dst[..full_bytes].chunks_exact_mut(8).zip(&chunks) {
        slot.copy_from_slice(&(!word).to_le_bytes());
    }
    if full_bytes < dst.len() {
        let rem = (!chunks.remainder_bits()) & tail_mask(bit_len);
        write_tail_word(&mut dst[full_bytes..], rem);
    }
}

fn fill_pair_bytes(
    lhs: &BooleanBuffer,
    rhs: &BooleanBuffer,
    dst: &mut [u8],
    bit_len: usize,
    op: BoolBinOp,
) {
    let lc = lhs.bit_chunks();
    let rc = rhs.bit_chunks();
    let full_bytes = (bit_len / 64) * 8;
    for (slot, (a, b)) in dst[..full_bytes]
        .chunks_exact_mut(8)
        .zip(lc.iter().zip(rc.iter()))
    {
        slot.copy_from_slice(&apply_word(op, a, b).to_le_bytes());
    }
    if full_bytes < dst.len() {
        let rem = apply_word(op, lc.remainder_bits(), rc.remainder_bits()) & tail_mask(bit_len);
        write_tail_word(&mut dst[full_bytes..], rem);
    }
}

fn fill_scalar_bytes(
    bits: &BooleanBuffer,
    scalar: bool,
    dst: &mut [u8],
    bit_len: usize,
    op: BoolBinOp,
) {
    let mask_word = if scalar { u64::MAX } else { 0 };
    let chunks = bits.bit_chunks();
    let full_bytes = (bit_len / 64) * 8;
    for (slot, a) in dst[..full_bytes].chunks_exact_mut(8).zip(&chunks) {
        slot.copy_from_slice(&apply_word(op, a, mask_word).to_le_bytes());
    }
    if full_bytes < dst.len() {
        let rem = apply_word(op, chunks.remainder_bits(), mask_word) & tail_mask(bit_len);
        write_tail_word(&mut dst[full_bytes..], rem);
    }
}

fn wrap_bool(mask: Vec<u8>, shape: Shape) -> Result<NativeArray> {
    NativeArray::from_boolean(
        BooleanBuffer::new(Buffer::from_vec(mask), 0, shape.len),
        shape.owned(),
        None,
    )
}

fn run_bool_serial_checked(
    shape: Shape,
    check: &mut dyn FnMut() -> Result<()>,
    fill: impl Fn(usize, usize, &mut [u8]),
) -> Result<Vec<u8>> {
    let byte_len = shape.len.div_ceil(8);
    let mut mask = vec![0_u8; byte_len];
    for (idx, dst) in mask.chunks_mut(CHECK_BYTES).enumerate() {
        check()?;
        let bit_start = idx * control::CHECK_INTERVAL;
        let bit_len = (dst.len() * 8).min(shape.len - bit_start);
        fill(bit_start, bit_len, dst);
    }
    Ok(mask)
}

fn run_bool_checked(
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
    fill: impl Fn(usize, usize, &mut [u8]) + Sync,
) -> Result<NativeArray> {
    check()?;
    validate_output(ArrayDType::Boolean, shape, false, execution)?;
    let lanes = array_lanes(shape.len, MIN_PARALLEL_BOOL_BITS);
    let mask = if lanes <= 1 {
        run_bool_serial_checked(shape, check, fill)?
    } else {
        let mut out = vec![0_u8; shape.len.div_ceil(8)];
        for_each_chunk_mut_checked(
            &mut out,
            lanes,
            512,
            lanes * PARALLEL_BAND_BYTES,
            check,
            |byte_start, dst| {
                let bit_start = byte_start * 8;
                let bit_len = (dst.len() * 8).min(shape.len - bit_start);
                fill(bit_start, bit_len, dst);
            },
        )?;
        out
    };
    control::finish(wrap_bool(mask, shape), check)
}

fn run_bool_unchecked(
    shape: Shape,
    execution: &ArrayExecutionOptions,
    fill: impl Fn(usize, usize, &mut [u8]) + Sync,
) -> Result<NativeArray> {
    validate_output(ArrayDType::Boolean, shape, false, execution)?;
    let lanes = array_lanes(shape.len, MIN_PARALLEL_BOOL_BITS);
    let mut mask = vec![0_u8; shape.len.div_ceil(8)];
    for_each_chunk_mut(&mut mask, lanes, 512, |byte_start, dst| {
        let bit_start = byte_start * 8;
        let bit_len = (dst.len() * 8).min(shape.len - bit_start);
        fill(bit_start, bit_len, dst);
    });
    wrap_bool(mask, shape)
}

fn eval_bool_op(
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
    fill: impl Fn(usize, usize, &mut [u8]) + Sync,
) -> Result<NativeArray> {
    if let Some(cb) = check {
        run_bool_checked(shape, execution, cb, fill)
    } else {
        run_bool_unchecked(shape, execution, fill)
    }
}

/// Fast 64-bit word-level `logical_not` for dense non-null Boolean arrays.
pub(in super::super) fn try_logical_not(
    input: ArrayView<'_>,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: &mut Option<&mut dyn FnMut() -> Result<()>>,
) -> Option<Result<NativeArray>> {
    if input.has_nulls() || input.len() != shape.len {
        return None;
    }
    let bits = input.packed_boolean()?;
    Some(eval_bool_op(
        shape,
        execution,
        check.take(),
        |bit_start, bit_len, dst| {
            let slice = bits.slice(bit_start, bit_len);
            fill_not_bytes(&slice, dst, bit_len);
        },
    ))
}

enum DenseBoolBinary<'a> {
    Pair(&'a BooleanBuffer, &'a BooleanBuffer),
    Scalar(&'a BooleanBuffer, bool),
}

fn packed_bool_of_len(view: ArrayView<'_>, len: usize) -> Option<&BooleanBuffer> {
    if view.len() == len {
        view.packed_boolean()
    } else {
        None
    }
}

fn scalar_bool(view: ArrayView<'_>) -> Option<bool> {
    if view.is_scalar() {
        view.boolean(0)
    } else {
        None
    }
}

fn classify_bool_binary<'a>(
    left: ArrayView<'a>,
    right: ArrayView<'a>,
    len: usize,
) -> Option<DenseBoolBinary<'a>> {
    if left.has_nulls() || right.has_nulls() {
        return None;
    }
    match (
        packed_bool_of_len(left, len),
        packed_bool_of_len(right, len),
    ) {
        (Some(a), Some(b)) => Some(DenseBoolBinary::Pair(a, b)),
        (Some(a), None) => scalar_bool(right).map(|s| DenseBoolBinary::Scalar(a, s)),
        (None, Some(b)) => scalar_bool(left).map(|s| DenseBoolBinary::Scalar(b, s)),
        (None, None) => None,
    }
}

/// Fast 64-bit word-level Boolean binary logic and equality for dense non-null
/// arrays (all five supported ops are commutative).
pub(in super::super) fn try_boolean_binary(
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: &mut Option<&mut dyn FnMut() -> Result<()>>,
    op: BoolBinOp,
) -> Option<Result<NativeArray>> {
    let operands = classify_bool_binary(left, right, shape.len)?;
    let cb = check.take();
    Some(match operands {
        DenseBoolBinary::Pair(lhs, rhs) => {
            eval_bool_op(shape, execution, cb, |bit_start, bit_len, dst| {
                let l = lhs.slice(bit_start, bit_len);
                let r = rhs.slice(bit_start, bit_len);
                fill_pair_bytes(&l, &r, dst, bit_len, op);
            })
        }
        DenseBoolBinary::Scalar(bits, scalar) => {
            eval_bool_op(shape, execution, cb, |bit_start, bit_len, dst| {
                let slice = bits.slice(bit_start, bit_len);
                fill_scalar_bytes(&slice, scalar, dst, bit_len, op);
            })
        }
    })
}
