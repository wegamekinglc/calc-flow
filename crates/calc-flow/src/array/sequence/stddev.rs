use super::{ArrayStateOptions, Budget, Output, Prepared, sample, validate_input};
use crate::{
    Result,
    array::{
        ArrayExecutionOptions, ArrayView, NativeArray, Reduction, RollingMeanOptions, control,
        invalid, reduction::dispersion, rolling_mean::MeanKernel, rolling_mean_math::FloatSummary,
    },
};

/// Parameters for standard deviation over a fixed number of ordered positions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[must_use]
pub struct RollingStdOptions {
    window: RollingMeanOptions,
    ddof: u8,
}

impl RollingStdOptions {
    /// Selects a window, a valid-sample minimum and degrees of freedom.
    ///
    /// # Errors
    /// Returns an error unless `1 <= min_periods <= window` and `ddof` is 0 or 1.
    pub fn new(window: u64, min_periods: u64, ddof: u8) -> Result<Self> {
        if ddof > 1 {
            return Err(invalid("options.ddof", "expected 0 or 1"));
        }
        let window = RollingMeanOptions::new(window)?.with_min_periods(min_periods)?;
        Ok(Self { window, ddof })
    }

    /// Returns the number of positions in the window.
    pub const fn window(self) -> u64 {
        self.window.window()
    }

    /// Returns the minimum required number of valid samples.
    pub const fn min_periods(self) -> u64 {
        self.window.min_periods()
    }

    /// Returns the adjustment subtracted from the valid sample count.
    pub const fn ddof(self) -> u8 {
        self.ddof
    }
}

/// An owned row-window standard deviation for an ordered floating sequence.
pub struct RollingStdState {
    pub(super) options: RollingStdOptions,
    pub(super) limits: ArrayStateOptions,
    pub(super) kernel: MeanKernel,
    pub(super) bytes: usize,
    finite_runs: FiniteRuns,
}

#[derive(Clone, Copy, Default)]
pub(super) struct FiniteRuns {
    last_bits: u64,
    last_position: u64,
    previous_run_end: u64,
}

impl FiniteRuns {
    fn observe(&mut self, sample: Option<f64>, position: u64) {
        let Some(value) = sample.filter(|value| value.is_finite()) else {
            return;
        };
        let bits = if value == 0.0 { 0 } else { value.to_bits() };
        if bits != self.last_bits {
            self.previous_run_end = self.last_position;
            self.last_bits = bits;
        }
        self.last_position = position;
    }

    fn varies(self, positions: u64, window: u64) -> bool {
        // One retained member of the previous run proves that two finite
        // values differ. Skipping missing values still counts their positions.
        self.previous_run_end > positions.saturating_sub(window)
    }

    fn rebuild(kernel: &MeanKernel, check: &mut dyn FnMut() -> Result<()>) -> Result<Self> {
        let positions = kernel.positions();
        let count = u64::try_from(kernel.history_len())
            .map_err(|_| invalid("state.history", "history length exceeds u64"))?;
        let history = (positions - count..positions).zip(kernel.history());
        let mut runs = Self::default();
        for (index, (position, sample)) in history.enumerate() {
            control::checkpoint(index, check)?;
            runs.observe(sample, position + 1);
        }
        Ok(runs)
    }
}

impl std::fmt::Debug for RollingStdState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RollingStdState")
            .field("options", &self.options)
            .field("limits", &self.limits)
            .field("state_bytes", &self.state_bytes())
            .finish_non_exhaustive()
    }
}

impl RollingStdState {
    /// Creates an empty state with a checked retained-byte limit.
    ///
    /// # Errors
    /// Returns an error when the fixed state charge exceeds the limit.
    pub fn new(options: RollingStdOptions, limits: ArrayStateOptions) -> Result<Self> {
        let bytes = state_charge(0)?;
        limits.validate(bytes)?;
        Ok(Self {
            options,
            limits,
            kernel: empty_kernel(),
            bytes,
            finite_runs: FiniteRuns::default(),
        })
    }

    pub(super) fn restore(
        options: RollingStdOptions,
        limits: ArrayStateOptions,
        kernel: MeanKernel,
        bytes: usize,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Self> {
        let finite_runs = FiniteRuns::rebuild(&kernel, check)?;
        Ok(Self {
            options,
            limits,
            kernel,
            bytes,
            finite_runs,
        })
    }

    /// Calculates one aligned Float64 chunk and commits state on success.
    ///
    /// # Errors
    /// Returns an error for non-vector or Boolean input, overflow, or a budget
    /// violation. A failed call retains the previous state.
    pub fn process(
        &mut self,
        input: ArrayView<'_>,
        execution: &ArrayExecutionOptions,
    ) -> Result<NativeArray> {
        let prepared = self.prepare_checked(input, execution, 0, &mut || Ok(()))?;
        Ok(prepared.commit(self))
    }

    pub(in crate::array) fn prepare_checked(
        &self,
        input: ArrayView<'_>,
        execution: &ArrayExecutionOptions,
        captures: usize,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Prepared<Self>> {
        check()?;
        validate_input(input)?;
        let len = input.len();
        self.kernel.validate_positions(len)?;
        let capacity = self.kernel.next_capacity(len, self.options.window());
        let mut budget = self.output_budget(len, capacity, captures, execution)?;
        let candidate = if input.is_empty() {
            None
        } else {
            Some(self.copy_candidate(capacity, &mut budget, check)?)
        };
        finish(input, &budget, candidate, check)
    }

    fn output_budget<'a>(
        &self,
        len: usize,
        capacity: usize,
        captures: usize,
        execution: &'a ArrayExecutionOptions,
    ) -> Result<Budget<'a>> {
        let budget = Budget {
            peak_field: "state.peak_bytes",
            old: self.bytes,
            candidate: if len == 0 { 0 } else { state_charge(capacity)? },
            captures,
            scratch: if len == 0 {
                0
            } else {
                dispersion::SCRATCH_BYTES
            },
            len,
            execution,
        };
        self.admit_candidate(&budget)?;
        Ok(budget)
    }

    fn copy_candidate(
        &self,
        capacity: usize,
        budget: &mut Budget<'_>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Self> {
        let mut kernel = MeanKernel::try_candidate(capacity)?;
        budget.candidate = state_charge(kernel.capacity())?;
        self.admit_candidate(budget)?;
        kernel.copy_from(&self.kernel, check)?;
        Ok(Self {
            kernel,
            bytes: budget.candidate,
            ..*self
        })
    }

    fn admit_candidate(&self, budget: &Budget<'_>) -> Result<()> {
        self.limits.validate(budget.candidate)?;
        budget.admit(Output::required_bytes(budget.len)?)
    }

    /// Discards history and resets the sequence to its initial state.
    pub fn reset(&mut self) {
        self.kernel = empty_kernel();
        self.bytes = size_of::<Self>();
        self.finite_runs = FiniteRuns::default();
    }

    /// Returns the logical retained charge including unused history slots.
    pub const fn state_bytes(&self) -> usize {
        self.bytes
    }
}

fn empty_kernel() -> MeanKernel {
    MeanKernel::from_parts(Vec::new(), FloatSummary::dispersion_only(), 0)
}

pub(in crate::array) fn state_charge(capacity: usize) -> Result<usize> {
    capacity
        .checked_mul(size_of::<Option<f64>>())
        .and_then(|bytes| bytes.checked_add(size_of::<RollingStdState>()))
        .ok_or_else(|| {
            invalid(
                "state.max_state_bytes",
                "history byte count overflowed usize",
            )
        })
}

fn finish(
    input: ArrayView<'_>,
    budget: &Budget<'_>,
    mut candidate: Option<RollingStdState>,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Prepared<RollingStdState>> {
    let mut output = Output::allocate(budget, check)?;
    if let Some(next) = &mut candidate {
        fill_output(next, input, &mut output, check)?;
    }
    control::finish(
        Ok(Prepared {
            candidate,
            output: output.finish(false)?,
        }),
        check,
    )
}

fn fill_output(
    state: &mut RollingStdState,
    input: ArrayView<'_>,
    output: &mut Output,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    let options = state.options;
    let window = usize::try_from(options.window()).unwrap_or(usize::MAX);
    let minimum = options.min_periods().max(u64::from(options.ddof()) + 1);
    let mut work = 0;
    for index in 0..input.len() {
        control::checkpoint(index, check)?;
        let sample = sample(input, index);
        state.kernel.advance(sample, window, true, check)?;
        state.finite_runs.observe(sample, state.kernel.positions());
        output.push(readout(state, minimum, &mut work, check)?);
    }
    Ok(())
}

fn readout(
    state: &RollingStdState,
    minimum: u64,
    work: &mut usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Option<f64>> {
    let kernel = &state.kernel;
    let summary = kernel.summary();
    if summary.valid_count < minimum {
        return Ok(None);
    }
    if summary.finite_count == summary.valid_count
        && !state
            .finite_runs
            .varies(kernel.positions(), state.options.window())
    {
        return Ok(Some(0.0));
    }
    let ddof = state.options.ddof();
    if summary.dispersion_requires_scaling() {
        return dispersion::collect(
            kernel.history(),
            true,
            Reduction::Stddev { ddof },
            work,
            check,
        );
    }
    Ok(Some(summary.stddev(ddof)))
}

/// Computes one Float64 standard deviation per input position.
///
/// Nulls and NaNs occupy positions without counting as samples. Infinity counts
/// as a sample and produces a valid NaN after warm-up. A window with fewer than
/// `min_periods` samples or at most `ddof` samples emits null.
///
/// ```
/// use calc_flow::array::{ArrayExecutionOptions, ArrayView, FloatView, RollingStdOptions, rolling_std};
/// # fn main() -> calc_flow::Result<()> {
/// let input = ArrayView::from_float(FloatView::from_f64(&[1.0, 3.0]));
/// let result = rolling_std(input, RollingStdOptions::new(2, 2, 0)?, &ArrayExecutionOptions::default())?;
/// assert_eq!(result.shape(), &[2]);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
/// Returns an error for invalid input shape or type, overflow, or exceeded limits.
pub fn rolling_std(
    input: ArrayView<'_>,
    options: RollingStdOptions,
    execution: &ArrayExecutionOptions,
) -> Result<NativeArray> {
    rolling_std_checked(input, options, execution, &mut || Ok(()))
}

pub(in crate::array) fn rolling_std_checked(
    input: ArrayView<'_>,
    options: RollingStdOptions,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<NativeArray> {
    let state = RollingStdState::new(
        options,
        ArrayStateOptions::default().with_max_state_bytes(execution.max_allocation_bytes()),
    )?;
    state
        .prepare_checked(input, execution, 0, check)
        .map(|prepared| prepared.output)
}

pub(in crate::array) fn required_bytes(
    len: usize,
    options: RollingStdOptions,
) -> Result<(usize, usize)> {
    let window = usize::try_from(options.window()).unwrap_or(usize::MAX);
    let capacity = len.min(window.saturating_add(1));
    let old = state_charge(0)?;
    let scratch = if len == 0 {
        old
    } else {
        old.checked_add(state_charge(capacity)?)
            .and_then(|bytes| bytes.checked_add(dispersion::SCRATCH_BYTES))
            .ok_or_else(|| invalid("state.peak_bytes", "live byte count overflowed usize"))?
    };
    Ok((Output::required_bytes(len)?, scratch))
}
