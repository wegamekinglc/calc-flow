use std::sync::Arc;

use datafusion::arrow::buffer::{BooleanBuffer, Buffer, NullBuffer};

use super::{
    ArrayExecutionOptions, FloatValues, FloatView, NativeArray, control, invalid,
    rolling_mean_math::{ArithmeticError, FloatSummary},
};
use crate::Result;

#[path = "rolling_mean/fast.rs"]
pub(super) mod fast;

/// Parameters for an ordered, single-sequence row-window mean.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[must_use]
pub struct RollingMeanOptions {
    window: u64,
    min_periods: u64,
}

impl RollingMeanOptions {
    /// Selects a positive window and one minimum valid sample.
    ///
    /// # Errors
    ///
    /// Returns [`crate::CalcFlowError::InvalidArgument`] for a zero window.
    pub fn new(window: u64) -> Result<Self> {
        if window == 0 {
            return Err(invalid(
                "options.window",
                "expected a positive window, received 0",
            ));
        }
        Ok(Self {
            window,
            min_periods: 1,
        })
    }

    /// Selects the minimum number of valid samples required for a result.
    ///
    /// # Errors
    ///
    /// Returns [`crate::CalcFlowError::InvalidArgument`] unless the count is
    /// between one and the window size, inclusive.
    pub fn with_min_periods(self, min_periods: u64) -> Result<Self> {
        if min_periods == 0 || min_periods > self.window {
            return Err(invalid(
                "options.min_periods",
                format!("expected 1..={}, received {min_periods}", self.window),
            ));
        }
        Ok(Self {
            min_periods,
            ..self
        })
    }

    /// Returns the number of input positions retained by the window.
    pub const fn window(&self) -> u64 {
        self.window
    }

    /// Returns the minimum valid-sample count.
    pub const fn min_periods(&self) -> u64 {
        self.min_periods
    }
}

/// Computes a row-aligned mean using the native stateful table transitions.
///
/// Nulls and NaNs occupy window positions but do not count as valid samples.
/// Infinities remain valid. Output values are `Float64`, including for `Float32`
/// input. Finite samples use the shared compensated sliding-sum contract, with
/// division only at readout.
///
/// ```
/// use calc_flow::{Result, array::{ArrayExecutionOptions, FloatView, RollingMeanOptions, rolling_mean}};
///
/// # fn main() -> Result<()> {
/// let result = rolling_mean(
///     FloatView::from_f32(&[1.0, 3.0, 5.0]),
///     RollingMeanOptions::new(2)?.with_min_periods(2)?,
///     &ArrayExecutionOptions::default(),
/// )?;
/// assert_eq!(result.shape(), &[3]);
/// assert!(result.float_view()?.validity().unwrap().is_null(0));
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`crate::CalcFlowError::InvalidArgument`] if output or scratch
/// requirements exceed the execution limits or a size count overflows.
pub fn rolling_mean(
    input: FloatView<'_>,
    options: RollingMeanOptions,
    execution: &ArrayExecutionOptions,
) -> Result<NativeArray> {
    if let Some(result) = fast::try_rolling_mean_dense_f64(input, options, execution, None) {
        return result;
    }
    rolling_mean_checked(input, options, execution, &mut || Ok(()))
}

pub(super) fn rolling_mean_checked(
    input: FloatView<'_>,
    options: RollingMeanOptions,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<NativeArray> {
    if let Some(result) = fast::try_rolling_mean_dense_f64(input, options, execution, Some(check)) {
        return result;
    }
    check()?;
    let (window, capacity) = allocation_plan(input.len(), options, execution)?;
    if input.is_empty() {
        return control::finish(NativeArray::from_f64(Vec::new(), vec![0], None), check);
    }
    control::finish(evaluate(input, options, window, capacity, check), check)
}

fn evaluate(
    input: FloatView<'_>,
    options: RollingMeanOptions,
    window: usize,
    capacity: usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<NativeArray> {
    let mut kernel = MeanKernel::new(capacity);
    let mut output = Vec::with_capacity(input.len());
    let mut bitmap = vec![0_u8; input.len().div_ceil(8)];
    for index in 0..input.len() {
        control::checkpoint(index, check)?;
        if let Some(value) = kernel.push(sample_at(input, index), options, window, check)? {
            output.push(value);
            bitmap[index / 8] |= 1 << (index % 8);
        } else {
            output.push(0.0);
        }
    }
    let validity = NullBuffer::new(BooleanBuffer::new(Buffer::from(bitmap), 0, input.len()));
    NativeArray::from_f64(output, vec![input.len()], Some(validity))
}

pub(super) struct MeanKernel {
    history: RowsHistory,
    summary: FloatSummary,
    positions: u64,
}

impl MeanKernel {
    pub(super) const fn positions(&self) -> u64 {
        self.positions
    }

    pub(super) const fn summary(&self) -> &FloatSummary {
        &self.summary
    }

    pub(super) fn history_len(&self) -> usize {
        self.history.len
    }

    pub(super) fn history(&self) -> impl Iterator<Item = Option<f64>> + Clone + '_ {
        self.history.iter()
    }

    pub(super) fn from_parts(
        values: Vec<Option<f64>>,
        summary: FloatSummary,
        positions: u64,
    ) -> Self {
        let len = values.len();
        Self {
            history: RowsHistory {
                values: Slots::Flat(values),
                start: 0,
                len,
            },
            summary,
            positions,
        }
    }

    #[cfg(test)]
    pub(super) fn set_test_positions(&mut self, positions: u64) {
        self.positions = positions;
    }

    pub(super) fn new(capacity: usize) -> Self {
        Self {
            history: RowsHistory::new(capacity),
            summary: FloatSummary::mean_only(),
            positions: 0,
        }
    }

    pub(super) fn capacity(&self) -> usize {
        self.history.values.len()
    }

    pub(super) fn try_candidate(capacity: usize) -> Result<Self> {
        Ok(Self {
            history: RowsHistory {
                values: Slots::candidate(capacity)?,
                start: 0,
                len: 0,
            },
            summary: FloatSummary::mean_only(),
            positions: 0,
        })
    }

    pub(super) fn copy_from(
        &mut self,
        source: &Self,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        self.history.copy_from(&source.history, check)?;
        self.summary = source.summary;
        self.positions = source.positions;
        check()
    }

    pub(super) fn validate_positions(&self, len: usize) -> Result<()> {
        let len = u64::try_from(len)
            .map_err(|_| invalid("input.rows", "sequence position exceeds u64"))?;
        self.positions
            .checked_add(len)
            .ok_or_else(|| invalid("input.rows", "sequence position exceeds u64"))?;
        Ok(())
    }

    pub(super) fn next_capacity(&self, len: usize, window: u64) -> usize {
        let limit = usize::try_from(window)
            .unwrap_or(usize::MAX)
            .saturating_add(1);
        self.history
            .len
            .saturating_add(len)
            .min(limit)
            .max(self.capacity())
    }

    pub(super) fn push(
        &mut self,
        sample: Option<f64>,
        options: RollingMeanOptions,
        window: usize,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Option<f64>> {
        self.advance(sample, window, false, check)?;
        Ok((self.summary.valid_count >= options.min_periods).then(|| self.summary.mean()))
    }

    pub(super) fn advance(
        &mut self,
        sample: Option<f64>,
        window: usize,
        recenter_dispersion: bool,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        self.positions = self
            .positions
            .checked_add(1)
            .ok_or_else(|| invalid("input.rows", "sequence position exceeds u64"))?;
        advance(&mut self.summary, &mut self.history, sample, window)?;
        repair(
            &mut self.summary,
            &self.history,
            window,
            recenter_dispersion,
            check,
        )
    }
}

fn advance(
    summary: &mut FloatSummary,
    history: &mut RowsHistory,
    sample: Option<f64>,
    window: usize,
) -> Result<()> {
    let leaving = (history.len >= window)
        .then(|| history.values[history.start])
        .flatten();
    summary.rows(leaving, sample).map_err(arithmetic_error)?;
    history.push(sample);
    if history.len > window {
        history.pop_front();
    }
    Ok(())
}

fn allocation_plan(
    len: usize,
    options: RollingMeanOptions,
    execution: &ArrayExecutionOptions,
) -> Result<(usize, usize)> {
    let (output, scratch) = required_bytes(len, options)?;
    execution.validate_allocation(len, output, scratch)?;
    let window = usize::try_from(options.window).unwrap_or(usize::MAX);
    Ok((window, len.min(window.saturating_add(1))))
}

pub(super) fn required_bytes(len: usize, options: RollingMeanOptions) -> Result<(usize, usize)> {
    u64::try_from(len).map_err(|_| invalid("input.shape", "sequence length exceeds u64"))?;
    let window = usize::try_from(options.window).unwrap_or(usize::MAX);
    let capacity = len.min(window.saturating_add(1));
    let output = len
        .checked_mul(size_of::<f64>())
        .and_then(|bytes| bytes.checked_add(len.div_ceil(8)))
        .and_then(|bytes| bytes.checked_add(size_of::<usize>()))
        .ok_or_else(|| invalid("outputs.output.bytes", "output byte count overflowed usize"))?;
    Ok((output, scratch_bytes(capacity)?))
}

fn scratch_bytes(capacity: usize) -> Result<usize> {
    if capacity == 0 {
        return Ok(0);
    }
    capacity
        .checked_mul(size_of::<Option<f64>>())
        .and_then(|bytes| bytes.checked_add(size_of::<FloatSummary>()))
        .ok_or_else(|| invalid("scratch.bytes", "history byte count overflowed usize"))
}

fn sample_at(input: FloatView<'_>, index: usize) -> Option<f64> {
    if input
        .validity()
        .is_some_and(|validity| validity.is_null(index))
    {
        return None;
    }
    let value = match input.values() {
        FloatValues::Float32(values) => f64::from(values[index]),
        FloatValues::Float64(values) => values[index],
    };
    (!value.is_nan()).then_some(value)
}

fn repair(
    summary: &mut FloatSummary,
    history: &RowsHistory,
    window: usize,
    recenter_dispersion: bool,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    let control = std::cell::RefCell::new(Ok(check));
    let controlled = history.iter().enumerate().map(|(index, value)| {
        let mut control = control.borrow_mut();
        let check = control.as_mut().ok()?;
        if index.is_multiple_of(4096)
            && let Err(error) = check()
        {
            *control = Err(error);
            return None;
        }
        value
    });
    summary
        .finish_rows(window, controlled.clone())
        .map_err(arithmetic_error)?;
    if recenter_dispersion {
        summary.recenter_dispersion(controlled);
    }
    let check = control.into_inner()?;
    check()
}

fn arithmetic_error(error: ArithmeticError) -> crate::CalcFlowError {
    invalid(
        "input.values",
        format!("rolling arithmetic invariant failed: {error:?}"),
    )
}

const PAGE: usize = 256;
const FLAT_LIMIT: usize = PAGE * 2;
type Page = Arc<[Option<f64>]>;

/// A logical charge for the entire candidate, even when clean pages are
/// shared with the committed state. Each Arc has two reference counters.
pub(super) fn history_bytes(capacity: usize) -> Option<usize> {
    let data = capacity.checked_mul(size_of::<Option<f64>>())?;
    if capacity <= FLAT_LIMIT {
        return Some(data);
    }
    let overhead = capacity
        .div_ceil(PAGE)
        .checked_mul(size_of::<Page>() + 2 * size_of::<usize>())?;
    data.checked_add(overhead)
}

enum Slots {
    Flat(Vec<Option<f64>>),
    Pages { pages: Vec<Page>, capacity: usize },
}

impl Slots {
    fn candidate(capacity: usize) -> Result<Self> {
        let failure = |error: std::collections::TryReserveError| {
            invalid("state.peak_bytes", error.to_string())
        };
        if capacity <= FLAT_LIMIT {
            let mut values = Vec::new();
            values.try_reserve_exact(capacity).map_err(failure)?;
            values.resize(capacity, None);
            return Ok(Self::Flat(values));
        }
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(capacity.div_ceil(PAGE))
            .map_err(failure)?;
        Ok(Self::Pages { pages, capacity })
    }

    fn len(&self) -> usize {
        match self {
            Self::Flat(values) => values.len(),
            Self::Pages { capacity, .. } => *capacity,
        }
    }
}

impl std::ops::Index<usize> for Slots {
    type Output = Option<f64>;
    fn index(&self, index: usize) -> &Self::Output {
        match self {
            Self::Flat(values) => &values[index],
            Self::Pages { pages, .. } => &pages[index / PAGE][index % PAGE],
        }
    }
}

impl std::ops::IndexMut<usize> for Slots {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        match self {
            Self::Flat(values) => &mut values[index],
            Self::Pages { pages, .. } => &mut Arc::make_mut(&mut pages[index / PAGE])[index % PAGE],
        }
    }
}

fn initialize_pages(
    pages: &mut Vec<Page>,
    capacity: usize,
    shared: Option<&[Page]>,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    for start in (0..capacity).step_by(PAGE) {
        control::checkpoint(start, check)?;
        let len = (capacity - start).min(PAGE);
        let old = shared.and_then(|v| v.get(start / PAGE));
        if let Some(page) = old.filter(|p| p.len() == len) {
            pages.push(page.clone());
        } else {
            let mut page = Arc::<[Option<f64>]>::from(&[None; PAGE][..len]);
            if let Some(old) = old {
                Arc::make_mut(&mut page)[..old.len()].copy_from_slice(old);
            }
            pages.push(page);
        }
    }
    Ok(())
}

struct RowsHistory {
    values: Slots,
    start: usize,
    len: usize,
}

impl RowsHistory {
    fn new(capacity: usize) -> Self {
        Self {
            values: Slots::Flat(vec![None; capacity]),
            start: 0,
            len: 0,
        }
    }

    // A growing history has not wrapped. A full ring keeps its
    // capacity, so both cases can preserve physical indices.
    fn shared_pages(&self, capacity: usize) -> Option<&[Page]> {
        match &self.values {
            Slots::Pages {
                pages,
                capacity: old,
            } if self.start == 0 || *old == capacity => Some(pages),
            _ => None,
        }
    }

    fn copy_from(&mut self, source: &Self, check: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        if let Slots::Pages { pages, capacity } = &mut self.values {
            let shared = source.shared_pages(*capacity);
            initialize_pages(pages, *capacity, shared, check)?;
            if shared.is_some() {
                self.start = source.start;
                self.len = source.len;
                return Ok(());
            }
        }
        for (index, value) in source.iter().enumerate() {
            control::checkpoint(index, check)?;
            self.push(value);
        }
        Ok(())
    }

    fn index(&self, offset: usize) -> usize {
        let tail = self.values.len() - self.start;
        if offset < tail {
            self.start + offset
        } else {
            offset - tail
        }
    }

    fn push(&mut self, value: Option<f64>) {
        let index = self.index(self.len);
        self.values[index] = value;
        self.len += 1;
    }

    fn pop_front(&mut self) -> Option<f64> {
        let value = self.values[self.start].take();
        self.start += 1;
        if self.start == self.values.len() {
            self.start = 0;
        }
        self.len -= 1;
        value
    }

    fn iter(&self) -> impl Iterator<Item = Option<f64>> + Clone + '_ {
        (0..self.len).map(|index| self.values[self.index(index)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_eager_mean_pushes_without_allocating_repair_state() {
        let options = RollingMeanOptions::new(20).unwrap();
        let mut kernel = MeanKernel::new(21);
        let mut checks = 0;
        let allocations = allocation_counter::measure(|| {
            for _ in 0..64 {
                let mean = kernel
                    .push(Some(1.0), options, 20, &mut || {
                        checks += 1;
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(mean.map(f64::to_bits), Some(1.0_f64.to_bits()));
            }
        });
        assert_eq!(checks, 66);
        assert_eq!(allocations.count_total, 0);
    }

    #[test]
    fn test_ordinary_array_mean_checks_cancellation_without_scanning_history() {
        let mut history = RowsHistory::new(8193);
        let mut summary = FloatSummary::mean_only();
        for _ in 0..8193 {
            history.push(Some(1.0));
            summary.insert(1.0).unwrap();
        }
        let mut checks = 0;
        repair(&mut summary, &history, 8193, false, &mut || {
            checks += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(summary.mean().to_bits(), 1.0_f64.to_bits());
        assert_eq!(checks, 1);
    }

    #[test]
    fn test_refold_visits_null_slots_with_the_compensated_contract() {
        let mut history = RowsHistory::new(8193);
        for _ in 0..8193 {
            history.push(None);
        }
        let mut summary = FloatSummary::mean_only();
        summary.restore_mean_parts(0, 0, 0, 0, 0, (f64::INFINITY, 0.0));
        let mut checks = 0;
        let result = repair(&mut summary, &history, 8192, false, &mut || {
            checks += 1;
            if checks == 3 {
                Err(crate::CalcFlowError::Cancelled {
                    run_id: "refold".into(),
                })
            } else {
                Ok(())
            }
        });
        assert!(matches!(
            result,
            Err(crate::CalcFlowError::Cancelled { .. })
        ));
        assert_eq!(checks, 3);
    }

    #[test]
    fn test_trial_shares_untouched_pages_and_keeps_the_wrapped_original() {
        let mut kernel = MeanKernel::try_candidate(4 * PAGE).unwrap();
        kernel
            .copy_from(&MeanKernel::new(0), &mut || Ok(()))
            .unwrap();
        for i in 0..(4 * PAGE) {
            kernel
                .history
                .push(Some(f64::from(u32::try_from(i).unwrap())));
        }
        kernel.history.pop_front();
        let mut trial = MeanKernel::try_candidate(kernel.capacity()).unwrap();
        trial.copy_from(&kernel, &mut || Ok(())).unwrap();
        trial.history.push(Some(-1.0));
        trial.history.pop_front();
        let (Slots::Pages { pages: old, .. }, Slots::Pages { pages: new, .. }) =
            (&kernel.history.values, &trial.history.values)
        else {
            panic!("expected paged histories")
        };
        assert!(!Arc::ptr_eq(&old[0], &new[0]));
        assert!(
            old[1..]
                .iter()
                .zip(&new[1..])
                .all(|(a, b)| Arc::ptr_eq(a, b))
        );
        assert_eq!(kernel.history().next(), Some(Some(1.0)));
        assert_eq!(trial.history().last(), Some(Some(-1.0)));
    }

    #[test]
    fn test_history_wrap_preserves_missing_positions_without_growth() {
        let mut history = RowsHistory::new(3);
        history.push(Some(1.0));
        history.push(None);
        history.push(Some(3.0));
        assert_eq!(
            history.pop_front().map(f64::to_bits),
            Some(1.0_f64.to_bits())
        );
        history.push(Some(5.0));
        assert_eq!(
            history
                .iter()
                .map(|value| value.map(f64::to_bits))
                .collect::<Vec<_>>(),
            [None, Some(3.0_f64.to_bits()), Some(5.0_f64.to_bits())]
        );
        assert!(history.pop_front().is_none());
        assert_eq!(history.len, 2);
        assert_eq!(history.values.len(), 3);
    }

    #[test]
    fn test_history_and_output_allocation_are_checked_at_the_boundary() {
        let options = RollingMeanOptions::new(u64::MAX).unwrap();
        let defaults = ArrayExecutionOptions::default();
        let (window, capacity) = allocation_plan(2, options, &defaults).unwrap();
        assert_eq!(window, usize::MAX);
        assert_eq!(capacity, 2);
        let output = 2 * size_of::<f64>() + 1 + size_of::<usize>();
        let history = RowsHistory::new(capacity);
        let scratch = history.values.len() * size_of::<Option<f64>>() + size_of::<FloatSummary>();
        assert!(
            allocation_plan(
                2,
                options,
                &defaults.with_max_allocation_bytes(output + scratch)
            )
            .is_ok()
        );
        assert!(matches!(
            allocation_plan(2, options, &defaults.with_max_allocation_bytes(output + scratch - 1)),
            Err(crate::CalcFlowError::InvalidArgument { field, .. }) if field == "scratch.bytes"
        ));
        let unlimited = defaults
            .with_max_elements(usize::MAX)
            .with_max_allocation_bytes(usize::MAX);
        assert!(matches!(
            allocation_plan(usize::MAX, options, &unlimited),
            Err(crate::CalcFlowError::InvalidArgument { field, .. }) if field == "outputs.output.bytes"
        ));
    }

    #[test]
    fn dense_rolling_mean_checked_uses_block_cadence_instead_of_per_row_checks() {
        let len = 100_000_usize;
        let values: Vec<f64> = (0..len)
            .map(|i| f64::from(u32::try_from(i % 97).unwrap()) * 0.125 + 16.0)
            .collect();
        let view = FloatView::from_f64(&values);
        let options = RollingMeanOptions::new(20).unwrap();
        let exec = ArrayExecutionOptions::default();
        let mut checks = 0_usize;
        let _ = rolling_mean_checked(view, options, &exec, &mut || {
            checks += 1;
            Ok(())
        })
        .unwrap();
        assert!(
            checks <= 64,
            "dense rolling_mean_checked should check on CHECK_INTERVAL cadence, not per row: got {checks}"
        );
    }
}
