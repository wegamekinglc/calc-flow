//! Dense finite `Float64` and `Float32` fast paths and exact rebuild-boundary
//! parallelism for `rolling_std`.

use std::sync::atomic::{AtomicBool, Ordering};

use super::stddev::{RollingStdOptions, RollingStdState};
use crate::{
    Result,
    accumulate::DispersionFamily,
    array::{
        ArrayExecutionOptions, ArrayStateOptions, ArrayView, FloatValues, NativeArray, Reduction,
        control, parallel, reduction::dispersion, rolling_mean::fast::prefix_null_validity,
    },
};

const MIN_PARALLEL_LEN: usize = 131_072;

trait StdSample: Copy + Sync {
    fn to_f64(self) -> f64;
    fn is_finite_sample(self) -> bool;
}

impl StdSample for f64 {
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

impl StdSample for f32 {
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
fn all_finite<T: StdSample>(values: &[T]) -> bool {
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

#[derive(Clone, Copy, Default)]
struct DenseRuns {
    last_bits: u64,
    last_position: u64,
    previous_run_end: u64,
}

impl DenseRuns {
    #[inline]
    fn observe(&mut self, value: f64, position: u64) {
        let bits = if value == 0.0 { 0 } else { value.to_bits() };
        if bits != self.last_bits {
            self.previous_run_end = self.last_position;
            self.last_bits = bits;
        }
        self.last_position = position;
    }

    #[inline]
    fn varies(self, position: u64, window: u64) -> bool {
        self.previous_run_end > position.saturating_sub(window)
    }

    fn seed<T: StdSample>(values: &[T], start: usize, window: usize) -> Self {
        let mut runs = Self::default();
        let base = start - window;
        for (off, &v) in values[base..start].iter().enumerate() {
            runs.observe(v.to_f64(), (base + off + 1) as u64);
        }
        runs
    }
}

#[derive(Clone, Copy)]
struct StdPlan {
    window: usize,
    window_u64: u64,
    minimum: u64,
    ddof: u8,
    cadence: usize,
}

#[allow(
    clippy::cast_precision_loss,
    reason = "matches NumericAccumulator::stddev exact Float64 denominator conversion"
)]
#[inline]
fn readout_finite<T: StdSample>(
    values: &[T],
    win_start: usize,
    index: usize,
    count: u64,
    plan: StdPlan,
    disp: &DispersionFamily,
    runs: DenseRuns,
) -> f64 {
    if count < plan.minimum {
        return 0.0;
    }
    if !runs.varies((index + 1) as u64, plan.window_u64) {
        return 0.0;
    }
    if disp.requires_scaling() {
        let mut work = 0;
        return dispersion::collect(
            values[win_start..=index].iter().map(|&v| Some(v.to_f64())),
            true,
            Reduction::Stddev { ddof: plan.ddof },
            &mut work,
            &mut || Ok(()),
        )
        .expect("infallible finite dispersion readout")
        .unwrap_or(0.0);
    }
    (disp.moment(count) / (count - u64::from(plan.ddof)) as f64).sqrt()
}

#[inline]
fn step_finite_row<T: StdSample>(
    values: &[T],
    index: usize,
    plan: StdPlan,
    disp: &mut DispersionFamily,
    runs: &mut DenseRuns,
    since_rebuild: &mut usize,
) -> f64 {
    let cur = values[index].to_f64();
    if index < plan.window {
        disp.add(cur);
    } else {
        disp.pair(cur, values[index - plan.window].to_f64());
    }
    *since_rebuild += 1;
    let win_start = (index + 1).saturating_sub(plan.window);
    let count = (index + 1).min(plan.window) as u64;
    if *since_rebuild >= plan.cadence {
        disp.rebuild(values[win_start..=index].iter().map(|&v| v.to_f64()));
        *since_rebuild = 0;
    } else if disp.is_non_finite() || disp.loses_dispersion(count) {
        disp.rebuild(values[win_start..=index].iter().map(|&v| v.to_f64()));
    }
    runs.observe(cur, (index + 1) as u64);
    readout_finite(values, win_start, index, count, plan, disp, *runs)
}

fn eval_steady_block<T: StdSample>(
    values: &[T],
    block_start: usize,
    block_end: usize,
    plan: StdPlan,
    disp: &mut DispersionFamily,
    runs: &mut DenseRuns,
    dst: &mut [f64],
) {
    let is_full = block_end - block_start == plan.cadence;
    let pair_len = if is_full {
        plan.cadence - 1
    } else {
        block_end - block_start
    };
    let entering = &values[block_start..block_start + pair_len];
    let leaving = &values[block_start - plan.window..block_start - plan.window + pair_len];
    for (offset, ((out, &enter), &leave)) in dst[..pair_len]
        .iter_mut()
        .zip(entering)
        .zip(leaving)
        .enumerate()
    {
        let abs = block_start + offset;
        let win_start = abs + 1 - plan.window;
        let enter_f = enter.to_f64();
        disp.pair(enter_f, leave.to_f64());
        if disp.is_non_finite() || disp.loses_dispersion(plan.window_u64) {
            disp.rebuild(values[win_start..=abs].iter().map(|&v| v.to_f64()));
        }
        runs.observe(enter_f, (abs + 1) as u64);
        *out = readout_finite(values, win_start, abs, plan.window_u64, plan, disp, *runs);
    }
    if is_full {
        let abs = block_end - 1;
        let win_start = abs + 1 - plan.window;
        disp.rebuild(values[win_start..=abs].iter().map(|&v| v.to_f64()));
        runs.observe(values[abs].to_f64(), (abs + 1) as u64);
        dst[plan.cadence - 1] =
            readout_finite(values, win_start, abs, plan.window_u64, plan, disp, *runs);
    }
}

fn eval_steady_aligned<T: StdSample>(
    values: &[T],
    range: std::ops::Range<usize>,
    plan: StdPlan,
    dst: &mut [f64],
    abort: Option<&AtomicBool>,
) -> bool {
    let std::ops::Range { start, end } = range;
    if !all_finite(&values[start - plan.window..start]) {
        return false;
    }
    let mut disp = DispersionFamily::default();
    disp.rebuild(
        values[start - plan.window..start]
            .iter()
            .map(|&v| v.to_f64()),
    );
    let mut runs = DenseRuns::seed(values, start, plan.window);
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
            plan,
            &mut disp,
            &mut runs,
            &mut dst[rel..rel + (next - cursor)],
        );
        cursor = next;
    }
    true
}

fn eval_prefix_range<T: StdSample>(
    values: &[T],
    end: usize,
    plan: StdPlan,
    dst: &mut [f64],
    abort: Option<&AtomicBool>,
) -> bool {
    let first_aligned = plan.window.div_ceil(plan.cadence) * plan.cadence;
    let prefix_end = first_aligned.min(end);
    if !all_finite(&values[..prefix_end]) {
        return false;
    }
    let mut disp = DispersionFamily::default();
    let mut runs = DenseRuns::default();
    let mut since_rebuild = 0_usize;
    for (index, slot) in dst[..prefix_end].iter_mut().enumerate() {
        *slot = step_finite_row(
            values,
            index,
            plan,
            &mut disp,
            &mut runs,
            &mut since_rebuild,
        );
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

fn eval_dense_parallel<T: StdSample>(
    values: &[T],
    plan: StdPlan,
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

fn eval_dense_checked<T: StdSample>(
    values: &[T],
    plan: StdPlan,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<f64>> {
    let len = values.len();
    let mut output = Vec::with_capacity(len);
    let mut disp = DispersionFamily::default();
    let mut runs = DenseRuns::default();
    let mut since_rebuild = 0_usize;
    for block_start in (0..len).step_by(control::CHECK_INTERVAL) {
        check()?;
        let block_end = (block_start + control::CHECK_INTERVAL).min(len);
        for index in block_start..block_end {
            output.push(step_finite_row(
                values,
                index,
                plan,
                &mut disp,
                &mut runs,
                &mut since_rebuild,
            ));
        }
    }
    Ok(output)
}

fn validate_budget(
    len: usize,
    options: RollingStdOptions,
    execution: &ArrayExecutionOptions,
) -> Result<()> {
    let state = RollingStdState::new(
        options,
        ArrayStateOptions::default().with_max_state_bytes(execution.max_allocation_bytes()),
    )?;
    state.validate_dense_budget(len, execution)
}

fn build_plan(options: RollingStdOptions, len: usize) -> Option<StdPlan> {
    let window = usize::try_from(options.window()).ok()?;
    let minimum = options.min_periods().max(u64::from(options.ddof()) + 1);
    if window < 2 || window > len || minimum > options.window() {
        return None;
    }
    Some(StdPlan {
        window,
        window_u64: options.window(),
        minimum,
        ddof: options.ddof(),
        cadence: window.max(64),
    })
}

fn build_output(output: Vec<f64>, len: usize, minimum: u64) -> Result<NativeArray> {
    let valid_from = usize::try_from(minimum)
        .unwrap_or(usize::MAX)
        .saturating_sub(1)
        .min(len);
    let validity = prefix_null_validity(len, valid_from);
    NativeArray::from_f64(output, vec![len], Some(validity))
}

pub(super) fn try_rolling_std_dense(
    input: ArrayView<'_>,
    options: RollingStdOptions,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Option<Result<NativeArray>> {
    if input.shape().len() != 1 || input.is_empty() || input.has_nulls() {
        return None;
    }
    let packed = input.packed_float()?;
    let plan = build_plan(options, input.len())?;
    match packed {
        FloatValues::Float64(values) => try_dense_slice(values, options, plan, execution, check),
        FloatValues::Float32(values) => try_dense_slice(values, options, plan, execution, check),
    }
}

fn try_dense_slice<T: StdSample>(
    values: &[T],
    options: RollingStdOptions,
    plan: StdPlan,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Option<Result<NativeArray>> {
    if let Some(cb) = check {
        if !all_finite(values) {
            return None;
        }
        Some(run_checked(values, options, plan, execution, cb))
    } else {
        run_unchecked(values, options, plan, execution)
    }
}

fn run_checked<T: StdSample>(
    values: &[T],
    options: RollingStdOptions,
    plan: StdPlan,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<NativeArray> {
    check()?;
    validate_budget(values.len(), options, execution)?;
    #[cfg(test)]
    super::stddev::FAST_ROLLING_STD_HITS.fetch_add(1, Ordering::SeqCst);
    let output = eval_dense_checked(values, plan, check)?;
    control::finish(build_output(output, values.len(), plan.minimum), check)
}

fn run_unchecked<T: StdSample>(
    values: &[T],
    options: RollingStdOptions,
    plan: StdPlan,
    execution: &ArrayExecutionOptions,
) -> Option<Result<NativeArray>> {
    if let Err(err) = validate_budget(values.len(), options, execution) {
        return Some(Err(err));
    }
    let lanes = parallel::array_lanes(values.len(), MIN_PARALLEL_LEN);
    let output = if lanes <= 1 {
        let mut out = vec![0.0_f64; values.len()];
        eval_prefix_range(values, values.len(), plan, &mut out, None).then_some(out)?
    } else {
        eval_dense_parallel(values, plan, lanes)?
    };
    #[cfg(test)]
    super::stddev::FAST_ROLLING_STD_HITS.fetch_add(1, Ordering::SeqCst);
    Some(build_output(output, values.len(), plan.minimum))
}
