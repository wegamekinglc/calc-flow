use datafusion::arrow::buffer::{BooleanBuffer, Buffer, NullBuffer};

use super::super::control;
use crate::{
    Result,
    array::{ArrayExecutionOptions, FloatValues, FloatView, NativeArray},
};

/// Parameters for a first-sample-seeded, unadjusted exponential average.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EwmaOptions {
    span: u64,
    min_periods: u64,
}

impl EwmaOptions {
    /// Creates an average with `alpha = 2 / (span + 1)` and `min_periods = 1`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::CalcFlowError::InvalidArgument`] if `span` is zero.
    pub fn new(span: u64) -> Result<Self> {
        if span == 0 {
            return Err(super::super::invalid("options.span", "must be positive"));
        }
        Ok(Self {
            span,
            min_periods: 1,
        })
    }

    /// Returns parameters with a new positive valid-sample warm-up count.
    ///
    /// Counts above `span` are accepted. Null and NaN inputs do not advance it.
    ///
    /// # Errors
    ///
    /// Returns [`crate::CalcFlowError::InvalidArgument`] if `min_periods` is zero.
    pub fn with_min_periods(self, min_periods: u64) -> Result<Self> {
        if min_periods == 0 {
            return Err(super::super::invalid(
                "options.min_periods",
                "must be positive",
            ));
        }
        Ok(Self {
            min_periods,
            ..self
        })
    }

    /// Returns the exponential span.
    pub const fn span(&self) -> u64 {
        self.span
    }

    /// Returns the minimum number of valid samples before producing values.
    pub const fn min_periods(&self) -> u64 {
        self.min_periods
    }
}

/// Computes an unadjusted exponential average using Calc Flow's table semantics.
///
/// The first valid sample seeds the recurrence. Null and NaN inputs leave the
/// state unchanged; after warm-up their output carries the preceding value.
/// Infinity is a valid sample, and IEEE arithmetic can produce valid NaN output.
/// Finite-input arithmetic retains the same table recurrence's overflow behavior.
/// Inputs remain read-only and float32 inputs produce float64 output.
///
/// ```
/// use calc_flow::{Result, array::{ArrayExecutionOptions, EwmaOptions, FloatView, ewma}};
/// # fn main() -> Result<()> {
/// let output = ewma(
///     FloatView::from_f64(&[10.0, 14.0, 18.0]),
///     EwmaOptions::new(3)?,
///     &ArrayExecutionOptions::default(),
/// )?;
/// assert_eq!(output.len(), 3);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`crate::CalcFlowError::InvalidArgument`] before execution when the
/// output elements or allocated output-and-state bytes exceed the limits,
/// size or byte counts overflow, or a result buffer cannot be allocated.
#[allow(
    clippy::cast_precision_loss,
    reason = "alpha uses the existing table Float64 span conversion"
)]
pub fn ewma(
    input: FloatView<'_>,
    options: EwmaOptions,
    execution: &ArrayExecutionOptions,
) -> Result<NativeArray> {
    let alpha = 2.0 / (options.span as f64 + 1.0);
    if let Some(fast) = try_ewma_dense(input, alpha, options.min_periods, execution, None) {
        return fast;
    }
    ewma_checked(input, options, execution, &mut || Ok(()))
}

#[allow(
    clippy::cast_precision_loss,
    reason = "alpha uses the existing table Float64 span conversion"
)]
pub(in crate::array) fn ewma_checked(
    input: FloatView<'_>,
    options: EwmaOptions,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<NativeArray> {
    let alpha = 2.0 / (options.span as f64 + 1.0);
    if let Some(fast) = try_ewma_dense(input, alpha, options.min_periods, execution, Some(check)) {
        return fast;
    }
    check()?;
    let len = input.len();
    let (output_bytes, scratch_bytes) = required_bytes(len)?;
    execution.validate_allocation(len, output_bytes, scratch_bytes)?;
    match input.values() {
        FloatValues::Float32(values) => calculate(
            values.iter().map(|&value| f64::from(value)),
            input.validity(),
            len,
            alpha,
            options.min_periods,
            execution,
            check,
        ),
        FloatValues::Float64(values) => calculate(
            values.iter().copied(),
            input.validity(),
            len,
            alpha,
            options.min_periods,
            execution,
            check,
        ),
    }
}

const EWMA_TILE: usize = 1024;
const F64_ABS_MASK: u64 = 0x7fff_ffff_ffff_ffff;
const F64_EXP_MASK: u64 = 0x7ff0_0000_0000_0000;
const F32_ABS_MASK: u32 = 0x7fff_ffff;
const F32_EXP_MASK: u32 = 0x7f80_0000;

trait EwmaSample: Copy {
    fn to_f64(self) -> f64;
    fn has_nan_slice(values: &[Self]) -> bool;
}

impl EwmaSample for f64 {
    #[inline]
    fn to_f64(self) -> f64 {
        self
    }

    #[inline]
    fn has_nan_slice(values: &[Self]) -> bool {
        let (chunks, tail) = values.as_chunks::<8>();
        for chunk in chunks {
            let any_nan = ((chunk[0].to_bits() & F64_ABS_MASK) > F64_EXP_MASK)
                | ((chunk[1].to_bits() & F64_ABS_MASK) > F64_EXP_MASK)
                | ((chunk[2].to_bits() & F64_ABS_MASK) > F64_EXP_MASK)
                | ((chunk[3].to_bits() & F64_ABS_MASK) > F64_EXP_MASK)
                | ((chunk[4].to_bits() & F64_ABS_MASK) > F64_EXP_MASK)
                | ((chunk[5].to_bits() & F64_ABS_MASK) > F64_EXP_MASK)
                | ((chunk[6].to_bits() & F64_ABS_MASK) > F64_EXP_MASK)
                | ((chunk[7].to_bits() & F64_ABS_MASK) > F64_EXP_MASK);
            if any_nan {
                return true;
            }
        }
        tail.iter()
            .any(|value| (value.to_bits() & F64_ABS_MASK) > F64_EXP_MASK)
    }
}

impl EwmaSample for f32 {
    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }

    #[inline]
    fn has_nan_slice(values: &[Self]) -> bool {
        let (chunks, tail) = values.as_chunks::<8>();
        for chunk in chunks {
            let any_nan = ((chunk[0].to_bits() & F32_ABS_MASK) > F32_EXP_MASK)
                | ((chunk[1].to_bits() & F32_ABS_MASK) > F32_EXP_MASK)
                | ((chunk[2].to_bits() & F32_ABS_MASK) > F32_EXP_MASK)
                | ((chunk[3].to_bits() & F32_ABS_MASK) > F32_EXP_MASK)
                | ((chunk[4].to_bits() & F32_ABS_MASK) > F32_EXP_MASK)
                | ((chunk[5].to_bits() & F32_ABS_MASK) > F32_EXP_MASK)
                | ((chunk[6].to_bits() & F32_ABS_MASK) > F32_EXP_MASK)
                | ((chunk[7].to_bits() & F32_ABS_MASK) > F32_EXP_MASK);
            if any_nan {
                return true;
            }
        }
        tail.iter()
            .any(|value| (value.to_bits() & F32_ABS_MASK) > F32_EXP_MASK)
    }
}

fn try_ewma_dense(
    input: FloatView<'_>,
    alpha: f64,
    min_periods: u64,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Option<Result<NativeArray>> {
    if input.is_empty()
        || alpha.to_bits() == 1.0_f64.to_bits()
        || input.validity().is_some_and(|v| v.null_count() != 0)
    {
        return None;
    }
    match input.values() {
        FloatValues::Float64(values) => Some(calculate_dense(
            values,
            alpha,
            min_periods,
            execution,
            check,
        )),
        FloatValues::Float32(values) => Some(calculate_dense(
            values,
            alpha,
            min_periods,
            execution,
            check,
        )),
    }
}

fn allocate_dense_values(len: usize, execution: &ArrayExecutionOptions) -> Result<Vec<f64>> {
    let (output_bytes, scratch_bytes) = required_bytes(len)?;
    execution.validate_allocation(len, output_bytes, scratch_bytes)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|error| super::super::invalid("outputs.output.bytes", error.to_string()))?;
    let allocated = values
        .capacity()
        .checked_mul(size_of::<f64>())
        .and_then(|bytes| bytes.checked_add(len.div_ceil(8)))
        .and_then(|bytes| bytes.checked_add(size_of::<usize>()))
        .ok_or_else(|| {
            super::super::invalid("outputs.output.bytes", "byte count overflowed usize")
        })?;
    execution.validate_allocation(len, allocated, size_of::<(u64, f64)>())?;
    Ok(values)
}

fn step_optional_check(check: &mut Option<&mut dyn FnMut() -> Result<()>>) -> Result<()> {
    if let Some(cb) = check.as_deref_mut() {
        cb()?;
    }
    Ok(())
}

fn finish_dense_f64(
    out: Vec<f64>,
    len: usize,
    valid_from: usize,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    let validity = super::super::rolling_mean::fast::prefix_null_validity(len, valid_from);
    let result = NativeArray::from_f64(out, vec![len], Some(validity));
    if let Some(cb) = check {
        control::finish(result, cb)
    } else {
        result
    }
}

#[derive(Clone, Copy)]
struct EwmaFallback {
    start: usize,
    valid_from: usize,
    state: f64,
    alpha: f64,
    min_periods: u64,
}

fn finish_ewma_result(
    out: Vec<f64>,
    bitmap: Vec<u8>,
    len: usize,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    let validity = NullBuffer::new(BooleanBuffer::new(Buffer::from(bitmap), 0, len));
    let result = NativeArray::from_f64(out, vec![len], Some(validity));
    if let Some(cb) = check {
        control::finish(result, cb)
    } else {
        result
    }
}

fn finish_ewma_with_nan_fallback<T: EwmaSample>(
    input: &[T],
    mut out: Vec<f64>,
    fallback: EwmaFallback,
    mut check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    let len = input.len();
    let mut bitmap = vec![0_u8; len.div_ceil(8)];
    super::super::sequence::mark_bitmap_range(&mut bitmap, fallback.valid_from, fallback.start);
    let mut kernel = EwmaKernel::from_parts(fallback.start as u64, fallback.state);
    for (offset, &raw) in input[fallback.start..].iter().enumerate() {
        let index = fallback.start + offset;
        if index.is_multiple_of(control::CHECK_INTERVAL) && offset > 0 {
            step_optional_check(&mut check)?;
        }
        let sample = raw.to_f64();
        let sample = (!sample.is_nan()).then_some(sample);
        if let Some(value) = kernel.push(sample, fallback.alpha, fallback.min_periods)? {
            out.push(value);
            bitmap[index / 8] |= 1 << (index % 8);
        } else {
            out.push(0.0);
        }
    }
    finish_ewma_result(out, bitmap, len, check)
}

fn calculate_dense<T: EwmaSample>(
    input: &[T],
    alpha: f64,
    min_periods: u64,
    execution: &ArrayExecutionOptions,
    mut check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    step_optional_check(&mut check)?;
    let len = input.len();
    let mut out = allocate_dense_values(len, execution)?;
    let valid_from = usize::try_from(min_periods)
        .unwrap_or(usize::MAX)
        .saturating_sub(1)
        .min(len);
    let mut state = 0.0_f64;
    let mut tile = [0.0_f64; EWMA_TILE];
    for block_start in (0..len).step_by(control::CHECK_INTERVAL) {
        step_optional_check(&mut check)?;
        let block_end = (block_start + control::CHECK_INTERVAL).min(len);
        if let Some(nan_at) = eval_ewma_dense_block(
            input,
            block_start..block_end,
            valid_from,
            alpha,
            &mut state,
            &mut tile,
            &mut out,
        ) {
            let fallback = EwmaFallback {
                start: nan_at,
                valid_from,
                state,
                alpha,
                min_periods,
            };
            return finish_ewma_with_nan_fallback(input, out, fallback, check);
        }
    }
    finish_dense_f64(out, len, valid_from, check)
}

fn eval_ewma_steady_tile<T: EwmaSample>(
    src: &[T],
    alpha: f64,
    state: &mut f64,
    tile: &mut [f64; EWMA_TILE],
) -> bool {
    if T::has_nan_slice(src) {
        return false;
    }
    let mut s = *state;
    for (dst, &raw) in tile[..src.len()].iter_mut().zip(src) {
        let sample = raw.to_f64();
        s += alpha * (sample - s);
        *dst = s;
    }
    *state = s;
    true
}

fn eval_ewma_prefix_tile<T: EwmaSample>(
    src: &[T],
    tile_start: usize,
    valid_from: usize,
    alpha: f64,
    state: &mut f64,
    tile: &mut [f64; EWMA_TILE],
) -> bool {
    if T::has_nan_slice(src) {
        return false;
    }
    let mut s = *state;
    for (offset, (dst, &raw)) in tile[..src.len()].iter_mut().zip(src).enumerate() {
        let sample = raw.to_f64();
        let index = tile_start + offset;
        s = if index == 0 {
            sample
        } else {
            s + alpha * (sample - s)
        };
        *dst = if index >= valid_from { s } else { 0.0 };
    }
    *state = s;
    true
}

fn eval_ewma_dense_block<T: EwmaSample>(
    input: &[T],
    range: std::ops::Range<usize>,
    valid_from: usize,
    alpha: f64,
    state: &mut f64,
    tile: &mut [f64; EWMA_TILE],
    out: &mut Vec<f64>,
) -> Option<usize> {
    for tile_start in range.clone().step_by(EWMA_TILE) {
        let tile_end = (tile_start + EWMA_TILE).min(range.end);
        let src = &input[tile_start..tile_end];
        let ok = if tile_start > 0 && tile_start >= valid_from {
            eval_ewma_steady_tile(src, alpha, state, tile)
        } else {
            eval_ewma_prefix_tile(src, tile_start, valid_from, alpha, state, tile)
        };
        if !ok {
            return Some(tile_start);
        }
        out.extend_from_slice(&tile[..src.len()]);
    }
    None
}

pub(in crate::array) fn required_bytes(len: usize) -> Result<(usize, usize)> {
    let output = len
        .checked_mul(size_of::<f64>())
        .and_then(|bytes| bytes.checked_add(len.div_ceil(8)))
        .and_then(|bytes| bytes.checked_add(size_of::<usize>()))
        .ok_or_else(|| {
            super::super::invalid("outputs.output.bytes", "byte count overflowed usize")
        })?;
    Ok((output, size_of::<(u64, f64)>()))
}

fn calculate(
    input: impl Iterator<Item = f64>,
    validity: Option<&NullBuffer>,
    len: usize,
    alpha: f64,
    min_periods: u64,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<NativeArray> {
    let (mut values, mut bitmap) = allocate_output(len, execution)?;
    let mut kernel = EwmaKernel::default();
    for (index, sample) in input.enumerate() {
        control::checkpoint(index, check)?;
        let sample = present_sample(sample, validity, index);
        if let Some(value) = kernel.push(sample, alpha, min_periods)? {
            values[index] = value;
            bitmap[index / 8] |= 1 << (index % 8);
        }
    }
    let validity = NullBuffer::new(BooleanBuffer::new(Buffer::from(bitmap), 0, len));
    control::finish(
        NativeArray::from_f64(values, vec![len], Some(validity)),
        check,
    )
}

fn present_sample(sample: f64, validity: Option<&NullBuffer>, index: usize) -> Option<f64> {
    if validity.is_none_or(|mask| mask.is_valid(index)) && !sample.is_nan() {
        Some(sample)
    } else {
        None
    }
}

fn allocate_output(len: usize, execution: &ArrayExecutionOptions) -> Result<(Vec<f64>, Vec<u8>)> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|error| super::super::invalid("outputs.output.bytes", error.to_string()))?;
    values.resize(len, 0.0);
    let mut bitmap = Vec::new();
    bitmap
        .try_reserve_exact(len.div_ceil(8))
        .map_err(|error| super::super::invalid("outputs.output.bytes", error.to_string()))?;
    bitmap.resize(len.div_ceil(8), 0_u8);
    let allocated = values
        .capacity()
        .checked_mul(size_of::<f64>())
        .and_then(|bytes| bytes.checked_add(bitmap.capacity()))
        .and_then(|bytes| bytes.checked_add(size_of::<usize>()))
        .ok_or_else(|| {
            super::super::invalid("outputs.output.bytes", "byte count overflowed usize")
        })?;
    execution.validate_allocation(len, allocated, size_of::<(u64, f64)>())?;
    Ok((values, bitmap))
}

#[derive(Clone, Copy, Default)]
pub(in crate::array) struct EwmaKernel {
    valid_count: u64,
    previous: f64,
}

impl EwmaKernel {
    pub(in crate::array) const fn parts(&self) -> (u64, f64) {
        (self.valid_count, self.previous)
    }

    pub(in crate::array) const fn from_parts(valid_count: u64, previous: f64) -> Self {
        Self {
            valid_count,
            previous,
        }
    }

    #[cfg(test)]
    pub(in crate::array) fn set_test_valid_count(&mut self, valid_count: u64) {
        self.valid_count = valid_count;
    }

    pub(in crate::array) fn push(
        &mut self,
        sample: Option<f64>,
        alpha: f64,
        min_periods: u64,
    ) -> Result<Option<f64>> {
        (self.valid_count, self.previous) =
            next_ewma(self.valid_count, self.previous, sample, alpha, false).ok_or_else(|| {
                super::super::invalid("input.rows", "EWMA sample count overflowed")
            })?;
        Ok((self.valid_count >= min_periods).then_some(self.previous))
    }
}

#[inline]
pub(crate) fn next_ewma(
    valid_count: u64,
    previous: f64,
    sample: Option<f64>,
    alpha: f64,
    cumulative: bool,
) -> Option<(u64, f64)> {
    let Some(sample) = sample else {
        return Some((valid_count, previous));
    };
    let next_count = valid_count.checked_add(1)?;
    let value = if valid_count == 0 || alpha.to_bits() == 1.0_f64.to_bits() {
        sample
    } else if cumulative {
        next_cumulative_mean(previous, sample, next_count)
    } else {
        previous + alpha * (sample - previous)
    };
    Some((next_count, value))
}

#[allow(
    clippy::cast_precision_loss,
    reason = "cumulative mean uses the released Float64 sample count conversion"
)]
#[inline]
fn next_cumulative_mean(previous: f64, sample: f64, next_count: u64) -> f64 {
    if previous.is_infinite() && sample.is_finite() {
        previous
    } else if sample.is_infinite() {
        sample + previous
    } else {
        let difference = sample - previous;
        if difference.is_finite() {
            previous + difference / next_count as f64
        } else {
            let weight = 1.0 / next_count as f64;
            previous * (1.0 - weight) + sample * weight
        }
    }
}

#[cfg(test)]
mod tests;
