use super::{allocate, charges, indexed, positions, validate};
use crate::{
    Result,
    array::{
        ArrayExecutionOptions, ArrayStateOptions, ArrayView, FloatValues, NativeArray, RsiOptions,
        control,
        indicators::{RsiKernel, rsi_strength},
        sequence::Prepared,
    },
};

/// Computes aligned RSI with an incremental seed and Wilder recurrence.
///
/// Missing values reset warm-up. The first complete price establishes the
/// previous price; the first result requires `period` subsequent differences.
/// Flat segments produce 50. Inputs remain read-only and output is float64.
///
/// ```
/// use calc_flow::{Result, array::{ArrayExecutionOptions, ArrayView, FloatView, RsiOptions, rsi}};
/// # fn main() -> Result<()> {
/// let values = [1.0, 2.0, 1.0];
/// let result = rsi(ArrayView::from_float(FloatView::from_f64(&values)),
///     RsiOptions::new(2)?, &ArrayExecutionOptions::default())?;
/// assert_eq!(result.shape(), &[3]);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
/// Returns `InvalidArgument` for non-vector/non-floating inputs, infinity,
/// unrepresentable finite arithmetic or exhausted execution limits.
pub fn rsi(
    input: ArrayView<'_>,
    options: RsiOptions,
    execution: &ArrayExecutionOptions,
) -> Result<NativeArray> {
    rsi_checked(input, options, execution, &mut || Ok(()))
}

pub(super) fn rsi_checked(
    input: ArrayView<'_>,
    options: RsiOptions,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<NativeArray> {
    let state = RsiState {
        options,
        limits: ArrayStateOptions::default(),
        kernel: RsiKernel::default(),
    };
    Ok(state.prepare(input, execution, 0, true, check)?.output)
}

/// An owned constant-space RSI state with atomic chunk updates.
///
/// The state has no public cloning or serialization API. Invalid calls leave
/// committed recurrence, counters and charge unchanged.
pub struct RsiState {
    pub(in crate::array) options: RsiOptions,
    pub(in crate::array) limits: ArrayStateOptions,
    pub(in crate::array) kernel: RsiKernel,
}

impl RsiState {
    /// Creates an empty state with a fixed 48-byte numerical charge.
    ///
    /// # Errors
    /// Returns `InvalidArgument` if the state limit is below 48 bytes.
    pub fn new(options: RsiOptions, state: ArrayStateOptions) -> Result<Self> {
        state.validate(48)?;
        Ok(Self {
            options,
            limits: state,
            kernel: RsiKernel::default(),
        })
    }

    /// Processes one ordered floating vector, committing the whole chunk.
    ///
    /// # Errors
    /// Returns `InvalidArgument` for descriptors, nonfinite samples/arithmetic,
    /// exhausted position counters or participating state/output limits.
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
        self.prepare(input, execution, captures, false, check)
    }

    fn prepare(
        &self,
        input: ArrayView<'_>,
        execution: &ArrayExecutionOptions,
        captures: usize,
        eager: bool,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Prepared<Self>> {
        let mut output = self.allocate(input, execution, captures, eager, check)?;
        if input.is_empty() {
            return control::finish(
                Ok(Prepared {
                    candidate: None,
                    output: output.finish(true)?,
                }),
                check,
            );
        }
        let kernel = self.evaluate(input, &mut output, check)?;
        let candidate = Some(Self {
            options: self.options,
            limits: self.limits,
            kernel,
        });
        control::finish(
            Ok(Prepared {
                candidate,
                output: output.finish(true)?,
            }),
            check,
        )
    }

    fn allocate(
        &self,
        input: ArrayView<'_>,
        execution: &ArrayExecutionOptions,
        captures: usize,
        eager: bool,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<super::super::Output> {
        check()?;
        self.kernel.validate(self.options.period())?;
        validate(input, "input")?;
        positions(self.kernel.positions, input.len())?;
        allocate(
            input.len(),
            charges(input.len(), eager, 48, captures),
            execution,
            check,
        )
    }

    fn evaluate(
        &self,
        input: ArrayView<'_>,
        output: &mut super::super::Output,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<RsiKernel> {
        if !input.has_nulls()
            && let Some(FloatValues::Float64(prices)) = input.packed_float()
        {
            return evaluate_dense_f64(self.kernel, prices, self.options.period(), output, check);
        }
        let mut kernel = self.kernel;
        for index in 0..input.len() {
            control::checkpoint(index, check)?;
            let value = kernel
                .push(input.number64(index), self.options.period(), "input")
                .map_err(|error| indexed(error, index))?;
            output.push(value);
        }
        Ok(kernel)
    }

    /// Clears counters and recurrence, retaining options and the fixed charge.
    pub fn reset(&mut self) {
        self.kernel = RsiKernel::default();
    }

    /// Returns the fixed 48-byte numerical charge, including empty state.
    pub const fn state_bytes(&self) -> usize {
        48
    }
}

impl std::fmt::Debug for RsiState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RsiState")
            .field("options", &self.options)
            .field("limits", &self.limits)
            .field("state_bytes", &48)
            .finish_non_exhaustive()
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "matches indicators::next_mean exact Float64 period denominator"
)]
fn eval_rsi_steady_block(
    kernel: &mut RsiKernel,
    prices: &[f64],
    block_start: usize,
    period: u64,
    output: &mut super::super::Output,
) -> Result<()> {
    let denom = period as f64;
    let mut prev = kernel.previous_price;
    let mut means = [kernel.mean_gain, kernel.mean_loss];
    let mut idx = 0_usize;
    while idx < prices.len() {
        let price = prices[idx];
        let delta = price - prev;
        if !price.is_finite() || !delta.is_finite() {
            sync_rsi_kernel(kernel, prev, means, idx);
            output.mark_valid_range(block_start, block_start + idx);
            return eval_rsi_scalar_slice(
                kernel,
                &prices[idx..],
                block_start + idx,
                period,
                output,
            );
        }
        let gain = if delta > 0.0 { delta } else { 0.0 };
        let loss = if delta < 0.0 { -delta } else { 0.0 };
        let samples = [gain, loss];
        let diff = [samples[0] - means[0], samples[1] - means[1]];
        let inc = [diff[0] / denom, diff[1] / denom];
        means = [means[0] + inc[0], means[1] + inc[1]];
        prev = price;
        output.values.push(rsi_strength(means[0], means[1]));
        idx += 1;
    }
    sync_rsi_kernel(kernel, prev, means, prices.len());
    output.mark_valid_range(block_start, block_start + prices.len());
    Ok(())
}

fn sync_rsi_kernel(kernel: &mut RsiKernel, prev: f64, means: [f64; 2], count: usize) {
    kernel.previous_price = prev;
    kernel.mean_gain = means[0];
    kernel.mean_loss = means[1];
    kernel.positions += count as u64;
}

fn eval_rsi_scalar_slice(
    kernel: &mut RsiKernel,
    prices: &[f64],
    base_index: usize,
    period: u64,
    output: &mut super::super::Output,
) -> Result<()> {
    for (offset, &price) in prices.iter().enumerate() {
        let value = kernel
            .push(Some(price), period, "input")
            .map_err(|error| indexed(error, base_index + offset))?;
        output.push(value);
    }
    Ok(())
}

fn rsi_steady_ready(kernel: &RsiKernel, period: u64) -> bool {
    kernel.has_previous && kernel.seed_count == period && period >= 2
}

fn evaluate_dense_f64(
    mut kernel: RsiKernel,
    prices: &[f64],
    period: u64,
    output: &mut super::super::Output,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<RsiKernel> {
    for block_start in (0..prices.len()).step_by(control::CHECK_INTERVAL) {
        check()?;
        let block_end = (block_start + control::CHECK_INTERVAL).min(prices.len());
        let block = &prices[block_start..block_end];
        if rsi_steady_ready(&kernel, period) {
            eval_rsi_steady_block(&mut kernel, block, block_start, period, output)?;
        } else {
            eval_rsi_scalar_slice(&mut kernel, block, block_start, period, output)?;
        }
    }
    Ok(kernel)
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::{Array, AsArray};
    use datafusion::arrow::datatypes::Float64Type;

    use super::*;
    use crate::{CalcFlowError, array::FloatView};

    fn assert_rsi_matches_scalar(prices: &[f64], period: u64) {
        let opts = RsiOptions::new(period).unwrap();
        let exec = ArrayExecutionOptions::default();
        let mut state = RsiState::new(opts, ArrayStateOptions::default()).unwrap();
        let actual = state
            .process(ArrayView::from_float(FloatView::from_f64(prices)), &exec)
            .unwrap();
        let arr = actual.as_arrow().as_primitive::<Float64Type>();
        let mut ref_kernel = RsiKernel::default();
        for (i, &price) in prices.iter().enumerate() {
            let expected = ref_kernel.push(Some(price), period, "input").unwrap();
            assert_eq!(arr.is_valid(i), expected.is_some(), "valid row={i}");
            if let Some(exp) = expected {
                assert_eq!(arr.value(i).to_bits(), exp.to_bits(), "bits row={i}");
            }
        }
        assert_eq!(state.kernel.positions, ref_kernel.positions);
        assert_eq!(state.kernel.has_previous, ref_kernel.has_previous);
        assert_eq!(state.kernel.seed_count, ref_kernel.seed_count);
        assert_eq!(
            state.kernel.previous_price.to_bits(),
            ref_kernel.previous_price.to_bits()
        );
        assert_eq!(
            state.kernel.mean_gain.to_bits(),
            ref_kernel.mean_gain.to_bits()
        );
        assert_eq!(
            state.kernel.mean_loss.to_bits(),
            ref_kernel.mean_loss.to_bits()
        );
    }

    #[test]
    fn dense_rsi_matches_scalar_kernel_bits_across_steady_nan_reset_and_inf_error() {
        let len = 10_000_usize;
        let prices: Vec<f64> = (0..len)
            .map(|i| f64::from(u32::try_from(i % 97).unwrap()) * 0.125 + 16.0)
            .collect();
        for period in [1_u64, 2, 14] {
            assert_rsi_matches_scalar(&prices, period);
        }

        let mut with_nan = prices.clone();
        with_nan[5_000] = f64::NAN;
        assert_rsi_matches_scalar(&with_nan, 14);

        let mut with_inf = prices.clone();
        with_inf[4_500] = f64::INFINITY;
        let err = rsi(
            ArrayView::from_float(FloatView::from_f64(&with_inf)),
            RsiOptions::new(14).unwrap(),
            &ArrayExecutionOptions::default(),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            CalcFlowError::InvalidArgument { field, .. } if field == "input[4500]"
        ));

        let mut with_ovf = prices.clone();
        with_ovf[4_500] = 1.0e308;
        with_ovf[4_501] = -1.0e308;
        let err = rsi(
            ArrayView::from_float(FloatView::from_f64(&with_ovf)),
            RsiOptions::new(14).unwrap(),
            &ArrayExecutionOptions::default(),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            CalcFlowError::InvalidArgument { field, .. } if field == "input[4501]"
        ));
    }
}
