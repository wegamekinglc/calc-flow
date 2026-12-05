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
        self.kernel.validate_positions(input.len())?;
        let capacity = self
            .kernel
            .next_capacity(input.len(), self.options.window());
        let mut budget = Budget {
            peak_field: "state.peak_bytes",
            old: self.bytes,
            candidate: if input.is_empty() {
                0
            } else {
                state_charge(capacity)?
            },
            captures,
            scratch: if input.is_empty() {
                0
            } else {
                dispersion::SCRATCH_BYTES
            },
            len: input.len(),
            execution,
        };
        self.limits.validate(budget.candidate)?;
        budget.admit(Output::required_bytes(input.len())?)?;
        let candidate = if input.is_empty() {
            None
        } else {
            let mut kernel = MeanKernel::try_candidate(capacity)?;
            budget.candidate = state_charge(kernel.capacity())?;
            self.limits.validate(budget.candidate)?;
            budget.admit(Output::required_bytes(input.len())?)?;
            kernel.copy_from(&self.kernel, check)?;
            Some(Self {
                kernel,
                bytes: budget.candidate,
                ..*self
            })
        };
        finish(input, &budget, candidate, check)
    }

    /// Discards history and resets the sequence to its initial state.
    pub fn reset(&mut self) {
        self.kernel = empty_kernel();
        self.bytes = size_of::<Self>();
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
        let options = next.options;
        let window = usize::try_from(options.window()).unwrap_or(usize::MAX);
        let minimum = options.min_periods().max(u64::from(options.ddof()) + 1);
        let mut work = 0;
        for index in 0..input.len() {
            control::checkpoint(index, check)?;
            next.kernel
                .advance(sample(input, index), window, true, check)?;
            output.push(readout(
                &next.kernel,
                minimum,
                options.ddof(),
                &mut work,
                check,
            )?);
        }
    }
    control::finish(
        Ok(Prepared {
            candidate,
            output: output.finish(false)?,
        }),
        check,
    )
}

fn readout(
    kernel: &MeanKernel,
    minimum: u64,
    ddof: u8,
    work: &mut usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Option<f64>> {
    let summary = kernel.summary();
    if summary.valid_count < minimum {
        return Ok(None);
    }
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
