//! Dense finite `Float64` and `Float32` fast paths and exact rebuild-boundary
//! parallelism for `rolling_mean`.

use std::sync::atomic::{AtomicBool, Ordering};

use datafusion::arrow::buffer::{BooleanBuffer, Buffer, NullBuffer};

use super::{RollingMeanOptions, allocation_plan};
use crate::{
    Result,
    accumulate::SumFamily,
    array::{ArrayExecutionOptions, FloatValues, FloatView, NativeArray, control},
};

const MIN_PARALLEL_LEN: usize = 131_072;

trait FloatSample: Copy + Sync {
    fn to_f64(self) -> f64;
    fn is_finite_sample(self) -> bool;
}

impl FloatSample for f64 {
    #[inline]
    fn to_f64(self) -> f64 {
        self
    }

    #[inline]
    fn is_finite_sample(self) -> bool {
        const EXP_MASK: u64 = 0x7ff0_0000_0000_0000;
        (self.to_bits() & EXP_MASK) != EXP_MASK
    }
}

impl FloatSample for f32 {
    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }

    #[inline]
    fn is_finite_sample(self) -> bool {
        const EXP_MASK: u32 = 0x7f80_0000;
        (self.to_bits() & EXP_MASK) != EXP_MASK
    }
}

#[inline]
fn all_finite<T: FloatSample>(values: &[T]) -> bool {
    for chunk in values.chunks(64) {
        let mut bad = false;
        for &value in chunk {
            bad |= !value.is_finite_sample();
        }
        if bad {
            return false;
        }
    }
    true
}

#[inline]
fn sum_is_finite(sum: &SumFamily) -> bool {
    let (value, error) = sum.raw_parts();
    value.is_finite() && error.is_finite()
}

/// Builds a `NullBuffer` whose bits `0..valid_from` are null and `valid_from..len`
/// are valid in `O(len / 8)` bulk byte operations.
pub(in crate::array) fn prefix_null_validity(len: usize, valid_from: usize) -> NullBuffer {
    let bytes = len.div_ceil(8);
    let mut bitmap = vec![0xff_u8; bytes];
    let clamped = valid_from.min(len);
    let zero_bytes = clamped / 8;
    bitmap[..zero_bytes].fill(0);
    if !clamped.is_multiple_of(8) {
        bitmap[zero_bytes] = 0xff_u8 << (clamped % 8);
    }
    let rem = len % 8;
    if rem != 0
        && let Some(last) = bitmap.last_mut()
    {
        *last &= (1_u8 << rem) - 1;
    }
    NullBuffer::new(BooleanBuffer::new(Buffer::from(bitmap), 0, len))
}

fn valid_start(len: usize, window: usize, min_periods: u64) -> usize {
    if min_periods > window as u64 {
        return len;
    }
    usize::try_from(min_periods)
        .unwrap_or(usize::MAX)
        .saturating_sub(1)
        .min(len)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "matches FloatSummary::mean exact Float64 denominator conversion"
)]
#[inline]
fn step_finite_row<T: FloatSample>(
    values: &[T],
    index: usize,
    window: usize,
    cadence: usize,
    sum: &mut SumFamily,
    since_rebuild: &mut usize,
) -> f64 {
    if index < window {
        sum.add(values[index].to_f64());
    } else {
        sum.pair(values[index].to_f64(), values[index - window].to_f64());
    }
    *since_rebuild += 1;
    let start = (index + 1).saturating_sub(window);
    if *since_rebuild >= cadence {
        sum.rebuild(values[start..=index].iter().map(|&v| v.to_f64()));
        *since_rebuild = 0;
    } else if !sum_is_finite(sum) {
        sum.rebuild(values[start..=index].iter().map(|&v| v.to_f64()));
    }
    let count = (index + 1).min(window);
    sum.read() / count as f64
}

#[allow(
    clippy::cast_precision_loss,
    reason = "matches FloatSummary::mean exact Float64 denominator conversion"
)]
fn eval_steady_block<T: FloatSample>(
    values: &[T],
    block_start: usize,
    block_end: usize,
    window: usize,
    cadence: usize,
    sum: &mut SumFamily,
    dst: &mut [f64],
) {
    let denom = window as f64;
    let is_full_cadence = block_end - block_start == cadence;
    let pair_len = if is_full_cadence {
        cadence - 1
    } else {
        block_end - block_start
    };
    let entering = &values[block_start..block_start + pair_len];
    let leaving = &values[block_start - window..block_start - window + pair_len];
    for (offset, ((out, &enter), &leave)) in dst[..pair_len]
        .iter_mut()
        .zip(entering)
        .zip(leaving)
        .enumerate()
    {
        sum.pair(enter.to_f64(), leave.to_f64());
        let (sv, se) = sum.raw_parts();
        if sv.is_finite() && se.is_finite() {
            *out = (sv + se) / denom;
        } else {
            let abs = block_start + offset;
            sum.rebuild(values[abs + 1 - window..=abs].iter().map(|&v| v.to_f64()));
            *out = sum.read() / denom;
        }
    }
    if is_full_cadence {
        let abs = block_end - 1;
        sum.rebuild(values[abs + 1 - window..=abs].iter().map(|&v| v.to_f64()));
        dst[cadence - 1] = sum.read() / denom;
    }
}

#[derive(Clone, Copy)]
struct DensePlan {
    window: usize,
    min_periods: u64,
    cadence: usize,
}

/// Evaluates `start..end` assuming `start >= window` and `start % cadence == 0`,
/// starting from an exact rebuild of `values[start - window..start]`.
/// Returns `false` if any input value in `start - window..end` is non-finite.
fn eval_steady_aligned<T: FloatSample>(
    values: &[T],
    range: std::ops::Range<usize>,
    plan: DensePlan,
    dst: &mut [f64],
    abort: Option<&AtomicBool>,
) -> bool {
    let std::ops::Range { start, end } = range;
    if !all_finite(&values[start - plan.window..start]) {
        return false;
    }
    let mut sum = SumFamily::default();
    sum.rebuild(
        values[start - plan.window..start]
            .iter()
            .map(|&v| v.to_f64()),
    );
    let mut cursor = start;
    while cursor < end {
        if abort.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return false;
        }
        let next = (cursor + plan.cadence).min(end);
        if !all_finite(&values[cursor..next]) {
            return false;
        }
        let rel = cursor - start;
        eval_steady_block(
            values,
            cursor,
            next,
            plan.window,
            plan.cadence,
            &mut sum,
            &mut dst[rel..rel + (next - cursor)],
        );
        cursor = next;
    }
    true
}

fn eval_prefix_range<T: FloatSample>(
    values: &[T],
    end: usize,
    plan: DensePlan,
    dst: &mut [f64],
    abort: Option<&AtomicBool>,
) -> bool {
    let first_aligned = plan.window.div_ceil(plan.cadence) * plan.cadence;
    let prefix_end = first_aligned.min(end);
    if !all_finite(&values[..prefix_end]) {
        return false;
    }
    let mut sum = SumFamily::default();
    let mut since_rebuild = 0_usize;
    let valid_from = valid_start(end, plan.window, plan.min_periods);
    for (index, slot) in dst[..prefix_end].iter_mut().enumerate() {
        let mean = step_finite_row(
            values,
            index,
            plan.window,
            plan.cadence,
            &mut sum,
            &mut since_rebuild,
        );
        if index >= valid_from {
            *slot = mean;
        }
    }
    if prefix_end < end {
        return eval_steady_aligned(
            values,
            prefix_end..end,
            plan,
            &mut dst[prefix_end..end],
            abort,
        );
    }
    true
}

fn eval_dense_parallel<T: FloatSample>(
    values: &[T],
    plan: DensePlan,
    lanes: usize,
) -> Option<Vec<f64>> {
    let len = values.len();
    let min_first = plan.window.div_ceil(plan.cadence) * plan.cadence;
    let target = len.div_ceil(lanes).div_ceil(plan.cadence) * plan.cadence;
    let first_end = target.max(min_first).min(len);
    let mut output = vec![0.0_f64; len];
    if first_end >= len {
        return eval_prefix_range(values, len, plan, &mut output, None).then_some(output);
    }
    let (first_dst, rest_dst) = output.split_at_mut(first_end);
    let chunk_step = (len - first_end).div_ceil(lanes - 1).div_ceil(plan.cadence) * plan.cadence;
    let nonfinite = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let mut offset = first_end;
        for slice in rest_dst.chunks_mut(chunk_step) {
            let start = offset;
            let end = start + slice.len();
            offset = end;
            let flag = &nonfinite;
            scope.spawn(move || {
                if !eval_steady_aligned(values, start..end, plan, slice, Some(flag)) {
                    flag.store(true, Ordering::Relaxed);
                }
            });
        }
        if !eval_prefix_range(values, first_end, plan, first_dst, Some(&nonfinite)) {
            nonfinite.store(true, Ordering::Relaxed);
        }
    });
    (!nonfinite.load(Ordering::Relaxed)).then_some(output)
}

fn eval_dense_checked<T: FloatSample>(
    values: &[T],
    window: usize,
    min_periods: u64,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<f64>> {
    let len = values.len();
    let cadence = window.max(64);
    let valid_from = valid_start(len, window, min_periods);
    let mut output = Vec::with_capacity(len);
    let mut sum = SumFamily::default();
    let mut since_rebuild = 0_usize;
    for block_start in (0..len).step_by(control::CHECK_INTERVAL) {
        check()?;
        let block_end = (block_start + control::CHECK_INTERVAL).min(len);
        for index in block_start..block_end {
            let mean =
                step_finite_row(values, index, window, cadence, &mut sum, &mut since_rebuild);
            output.push(if index >= valid_from { mean } else { 0.0 });
        }
    }
    Ok(output)
}

/// Attempts the dense finite `Float64` or `Float32` fast path for `rolling_mean`.
///
/// Returns `None` when nulls, non-finite values, or degenerate window sizes
/// require the general `MeanKernel` fallback.
pub(super) fn try_rolling_mean_dense(
    input: FloatView<'_>,
    options: RollingMeanOptions,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Option<Result<NativeArray>> {
    if input.is_empty() || input.validity().is_some_and(|v| v.null_count() != 0) {
        return None;
    }
    let window = usize::try_from(options.window()).ok()?;
    if window < 2 || window > input.len() {
        return None;
    }
    match input.values() {
        FloatValues::Float64(values) => try_dense_slice(values, options, window, execution, check),
        FloatValues::Float32(values) => try_dense_slice(values, options, window, execution, check),
    }
}

fn try_dense_slice<T: FloatSample>(
    values: &[T],
    options: RollingMeanOptions,
    window: usize,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Option<Result<NativeArray>> {
    if let Some(check) = check {
        all_finite(values).then(|| run_dense_checked(values, options, window, execution, check))
    } else {
        run_dense_unchecked(values, options, window, execution)
    }
}

fn run_dense_checked<T: FloatSample>(
    values: &[T],
    options: RollingMeanOptions,
    window: usize,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<NativeArray> {
    check()?;
    let _ = allocation_plan(values.len(), options, execution)?;
    let output = eval_dense_checked(values, window, options.min_periods(), check)?;
    let validity = prefix_null_validity(
        values.len(),
        valid_start(values.len(), window, options.min_periods()),
    );
    control::finish(
        NativeArray::from_f64(output, vec![values.len()], Some(validity)),
        check,
    )
}

fn run_dense_unchecked<T: FloatSample>(
    values: &[T],
    options: RollingMeanOptions,
    window: usize,
    execution: &ArrayExecutionOptions,
) -> Option<Result<NativeArray>> {
    if let Err(err) = allocation_plan(values.len(), options, execution) {
        return Some(Err(err));
    }
    let plan = DensePlan {
        window,
        min_periods: options.min_periods(),
        cadence: window.max(64),
    };
    let lanes = super::super::parallel::array_lanes(values.len(), MIN_PARALLEL_LEN);
    let output = if lanes <= 1 {
        let mut out = vec![0.0_f64; values.len()];
        eval_prefix_range(values, values.len(), plan, &mut out, None).then_some(out)?
    } else {
        eval_dense_parallel(values, plan, lanes)?
    };
    let validity = prefix_null_validity(
        values.len(),
        valid_start(values.len(), window, options.min_periods()),
    );
    Some(NativeArray::from_f64(
        output,
        vec![values.len()],
        Some(validity),
    ))
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::{Array, AsArray};
    use datafusion::arrow::datatypes::Float64Type;

    use super::*;
    use crate::array::rolling_mean::evaluate;

    #[test]
    fn parallel_dense_rolling_mean_matches_scalar_kernel_bits_across_windows() {
        let len = 150_017_usize;
        let values: Vec<f64> = (0..len)
            .map(|i| f64::from(u32::try_from(i % 97).unwrap()) * 0.125 + 16.0)
            .collect();
        let view = FloatView::from_f64(&values);
        let exec = ArrayExecutionOptions::default();

        for (window, min_periods) in [(20_u64, 1_u64), (20, 10), (64, 1), (100, 50)] {
            let options = RollingMeanOptions::new(window)
                .unwrap()
                .with_min_periods(min_periods)
                .unwrap();
            let actual = crate::array::rolling_mean(view, options, &exec).unwrap();
            let (win_usize, cap) = allocation_plan(len, options, &exec).unwrap();
            let expected = evaluate(view, options, win_usize, cap, &mut || Ok(())).unwrap();
            let actual_arr = actual.as_arrow().as_primitive::<Float64Type>();
            let expected_arr = expected.as_arrow().as_primitive::<Float64Type>();
            assert_eq!(actual_arr.nulls(), expected_arr.nulls());
            for i in 0..len {
                if expected_arr.is_valid(i) {
                    assert_eq!(
                        actual_arr.value(i).to_bits(),
                        expected_arr.value(i).to_bits(),
                        "mismatch window={window} min_periods={min_periods} row={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn p9_s35_dense_f32_rolling_mean_matches_scalar_kernel_bits() {
        let len = 150_017_usize;
        let values: Vec<f32> = (0..len)
            .map(|i| f32::from(u16::try_from(i % 97).unwrap()) * 0.125 + 16.0)
            .collect();
        let view = FloatView::from_f32(&values);
        let exec = ArrayExecutionOptions::default();
        let options = RollingMeanOptions::new(20)
            .unwrap()
            .with_min_periods(5)
            .unwrap();
        let actual = crate::array::rolling_mean(view, options, &exec).unwrap();
        let (win_usize, cap) = allocation_plan(len, options, &exec).unwrap();
        let expected = evaluate(view, options, win_usize, cap, &mut || Ok(())).unwrap();
        let actual_arr = actual.as_arrow().as_primitive::<Float64Type>();
        let expected_arr = expected.as_arrow().as_primitive::<Float64Type>();
        assert_eq!(actual_arr.nulls(), expected_arr.nulls());
        for i in 0..len {
            if expected_arr.is_valid(i) {
                assert_eq!(
                    actual_arr.value(i).to_bits(),
                    expected_arr.value(i).to_bits()
                );
            }
        }
    }

    #[test]
    fn parallel_dense_rolling_mean_falls_back_cleanly_on_nonfinite_mid_array() {
        let len = 150_017_usize;
        let mut values: Vec<f64> = (0..len)
            .map(|i| f64::from(u32::try_from(i % 97).unwrap()) * 0.125 + 16.0)
            .collect();
        values[100_000] = f64::NAN;
        let view = FloatView::from_f64(&values);
        let options = RollingMeanOptions::new(20)
            .unwrap()
            .with_min_periods(5)
            .unwrap();
        let exec = ArrayExecutionOptions::default();
        let actual = crate::array::rolling_mean(view, options, &exec).unwrap();
        let (win_usize, cap) = allocation_plan(len, options, &exec).unwrap();
        let expected = evaluate(view, options, win_usize, cap, &mut || Ok(())).unwrap();
        let actual_arr = actual.as_arrow().as_primitive::<Float64Type>();
        let expected_arr = expected.as_arrow().as_primitive::<Float64Type>();
        assert_eq!(actual_arr.nulls(), expected_arr.nulls());
        for i in 0..len {
            if expected_arr.is_valid(i) {
                assert_eq!(
                    actual_arr.value(i).to_bits(),
                    expected_arr.value(i).to_bits()
                );
            }
        }
    }
}
