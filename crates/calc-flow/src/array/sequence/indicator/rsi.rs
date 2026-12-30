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
            && let Some(packed) = input.packed_float()
        {
            return match packed {
                FloatValues::Float64(prices) => {
                    evaluate_dense(self.kernel, prices, self.options.period(), output, check)
                }
                FloatValues::Float32(prices) => {
                    evaluate_dense(self.kernel, prices, self.options.period(), output, check)
                }
            };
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

const RSI_TILE: usize = 512;

fn fill_rsi_steady_tile<T: Copy + Into<f64>>(
    prices: &[T],
    denom: f64,
    prev: &mut f64,
    means: &mut [f64; 2],
    tile: &mut [f64; RSI_TILE],
) -> usize {
    let mut local_prev = *prev;
    let mut local_means = *means;
    for (idx, &raw) in prices.iter().enumerate() {
        let price: f64 = raw.into();
        let delta = price - local_prev;
        if !price.is_finite() || !delta.is_finite() {
            *prev = local_prev;
            *means = local_means;
            return idx;
        }
        let gain = if delta > 0.0 { delta } else { 0.0 };
        let loss = if delta < 0.0 { -delta } else { 0.0 };
        local_means = [
            local_means[0] + (gain - local_means[0]) / denom,
            local_means[1] + (loss - local_means[1]) / denom,
        ];
        local_prev = price;
        tile[idx] = rsi_strength(local_means[0], local_means[1]);
    }
    *prev = local_prev;
    *means = local_means;
    prices.len()
}

#[allow(
    clippy::cast_precision_loss,
    reason = "matches indicators::next_mean exact Float64 period denominator"
)]
fn eval_rsi_steady_block<T: Copy + Into<f64>>(
    kernel: &mut RsiKernel,
    prices: &[T],
    block_start: usize,
    period: u64,
    output: &mut super::super::Output,
) -> Result<()> {
    let denom = period as f64;
    let mut prev = kernel.previous_price;
    let mut means = [kernel.mean_gain, kernel.mean_loss];
    let mut tile = [0.0_f64; RSI_TILE];
    let mut done = 0_usize;
    for chunk in prices.chunks(RSI_TILE) {
        let filled = fill_rsi_steady_tile(chunk, denom, &mut prev, &mut means, &mut tile);
        output.values.extend_from_slice(&tile[..filled]);
        done += filled;
        if filled < chunk.len() {
            sync_rsi_kernel(kernel, prev, means, done);
            output.mark_valid_range(block_start, block_start + done);
            return eval_rsi_scalar_slice(
                kernel,
                &prices[done..],
                block_start + done,
                period,
                output,
            );
        }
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

fn eval_rsi_scalar_slice<T: Copy + Into<f64>>(
    kernel: &mut RsiKernel,
    prices: &[T],
    base_index: usize,
    period: u64,
    output: &mut super::super::Output,
) -> Result<()> {
    for (offset, &raw) in prices.iter().enumerate() {
        let value = kernel
            .push(Some(raw.into()), period, "input")
            .map_err(|error| indexed(error, base_index + offset))?;
        output.push(value);
    }
    Ok(())
}

fn rsi_steady_ready(kernel: &RsiKernel, period: u64) -> bool {
    kernel.has_previous && kernel.seed_count == period && period >= 2
}

fn eval_rsi_warmup<T: Copy + Into<f64>>(
    kernel: &mut RsiKernel,
    prices: &[T],
    period: u64,
    output: &mut super::super::Output,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<usize> {
    if rsi_steady_ready(kernel, period) || period < 2 {
        return Ok(0);
    }
    let needed = if kernel.has_previous {
        period.saturating_sub(kernel.seed_count)
    } else {
        period.saturating_add(1)
    };
    let warm = usize::try_from(needed)
        .unwrap_or(prices.len())
        .min(prices.len())
        .min(control::CHECK_INTERVAL);
    check()?;
    eval_rsi_scalar_slice(kernel, &prices[..warm], 0, period, output)?;
    Ok(warm)
}

fn evaluate_dense<T: Copy + Into<f64>>(
    mut kernel: RsiKernel,
    prices: &[T],
    period: u64,
    output: &mut super::super::Output,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<RsiKernel> {
    let offset = eval_rsi_warmup(&mut kernel, prices, period, output, check)?;
    for block_start in (offset..prices.len()).step_by(control::CHECK_INTERVAL) {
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

    #[test]
    fn dense_rsi_4k_warmup_transition_and_split_chunk_match_scalar() {
        let prices: Vec<f64> = (0..4_096_usize)
            .map(|i| f64::from(u32::try_from(i % 97).unwrap()) * 0.125 + 16.0)
            .collect();
        assert_rsi_matches_scalar(&prices, 14);
        assert_rsi_matches_scalar(&prices[..100], 14);
        let mut chunked =
            RsiState::new(RsiOptions::new(14).unwrap(), ArrayStateOptions::default()).unwrap();
        let exec = ArrayExecutionOptions::default();
        let p1 = chunked
            .process(
                ArrayView::from_float(FloatView::from_f64(&prices[..7])),
                &exec,
            )
            .unwrap();
        let p2 = chunked
            .process(
                ArrayView::from_float(FloatView::from_f64(&prices[7..])),
                &exec,
            )
            .unwrap();
        let whole = rsi(
            ArrayView::from_float(FloatView::from_f64(&prices)),
            RsiOptions::new(14).unwrap(),
            &exec,
        )
        .unwrap();
        let whole_arr = whole.as_arrow().as_primitive::<Float64Type>();
        let p1_arr = p1.as_arrow().as_primitive::<Float64Type>();
        let p2_arr = p2.as_arrow().as_primitive::<Float64Type>();
        for i in 0..7 {
            assert_eq!(p1_arr.is_valid(i), whole_arr.is_valid(i));
        }
        for i in 0..(4_096 - 7) {
            assert_eq!(p2_arr.is_valid(i), whole_arr.is_valid(i + 7));
            if whole_arr.is_valid(i + 7) {
                assert_eq!(p2_arr.value(i).to_bits(), whole_arr.value(i + 7).to_bits());
            }
        }
    }
}
