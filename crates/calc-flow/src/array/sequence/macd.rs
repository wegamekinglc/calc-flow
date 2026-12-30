use super::indicator::{positions, validate};
use crate::{
    Result,
    array::{
        ArrayExecutionOptions, ArrayStateOptions, ArrayView, FloatValues, MacdOptions, control,
        indicators::{MacdKernel, MacdParameters},
    },
};
use output::{Buffers, Plan};

mod output;
mod packed;
pub use output::MacdOutputs;

/// Computes the unadjusted MACD line, signal and histogram as aligned arrays.
///
/// Null/NaN prices carry ready fast/slow values. Their carried line still
/// updates signal; only a null/NaN line skips its update. Infinity and generated
/// NaN remain valid results, matching the existing EWMA/subtraction semantics.
///
/// ```
/// use calc_flow::{Result, array::{ArrayExecutionOptions, ArrayView, FloatView,
///     MacdOptions, macd_components}};
/// # fn main() -> Result<()> {
/// let input = [10.0, 14.0, 18.0];
/// let output = macd_components(ArrayView::from_float(FloatView::from_f64(&input)),
///     MacdOptions::new(1, 3, 3)?, &ArrayExecutionOptions::default())?;
/// assert_eq!(output.line().shape(), &[3]);
/// assert_eq!(output.signal().shape(), output.histogram().shape());
/// # Ok(())
/// # }
/// ```
///
/// # Errors
/// Returns `InvalidArgument` for unsupported rank/dtype or exhausted element,
/// byte or checked position limits. No input buffer is modified.
pub fn macd_components(
    input: ArrayView<'_>,
    options: MacdOptions,
    execution: &ArrayExecutionOptions,
) -> Result<MacdOutputs> {
    let state = MacdState {
        options,
        limits: ArrayStateOptions::default(),
        kernel: MacdKernel::default(),
    };
    Ok(state
        .prepare(input, execution, 0, true, &mut || Ok(()))?
        .output)
}

/// One owned 56-byte MACD recurrence with atomic updates across ordered chunks.
///
/// There is no public cloning or serialization API. Consuming one output still
/// advances all three recurrences in the same numerical candidate.
pub struct MacdState {
    pub(in crate::array) options: MacdOptions,
    pub(in crate::array) limits: ArrayStateOptions,
    pub(in crate::array) kernel: MacdKernel,
}
impl MacdState {
    /// Creates an empty state with the fixed 56-byte numerical charge.
    ///
    /// # Errors
    /// Returns `InvalidArgument` if the retained-state limit is below 56 bytes.
    pub fn new(options: MacdOptions, state: ArrayStateOptions) -> Result<Self> {
        state.validate(56)?;
        Ok(Self {
            options,
            limits: state,
            kernel: MacdKernel::default(),
        })
    }
    /// Processes one floating vector, committing all three recurrences at once.
    ///
    /// The byte limit counts committed state, candidate, all three independent
    /// output buffers/bitmaps/shapes and retained captures. The element limit is
    /// `3 * input.len()`. Empty calls retain counters and recurrence bits.
    ///
    /// # Errors
    /// Returns `InvalidArgument` for descriptors, count overflow or limits;
    /// failures leave committed state and its charge unchanged.
    pub fn process(
        &mut self,
        input: ArrayView<'_>,
        execution: &ArrayExecutionOptions,
    ) -> Result<MacdOutputs> {
        let prepared = self.prepare_checked(input, execution, 0, &mut || Ok(()))?;
        if let Some(candidate) = prepared.candidate {
            *self = candidate;
        }
        Ok(prepared.output)
    }
    pub(in crate::array) fn prepare_checked(
        &self,
        input: ArrayView<'_>,
        execution: &ArrayExecutionOptions,
        captures: usize,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Prepared> {
        self.prepare(input, execution, captures, false, check)
    }
    fn evaluate_input(
        &self,
        input: ArrayView<'_>,
        buffers: &mut Buffers,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<MacdKernel> {
        if !input.has_nulls()
            && let Some(packed) = input.packed_float()
        {
            return match packed {
                FloatValues::Float64(prices) => {
                    evaluate_dense(self.kernel, prices, self.options, buffers, check)
                }
                FloatValues::Float32(prices) => {
                    evaluate_dense(self.kernel, prices, self.options, buffers, check)
                }
            };
        }
        self.evaluate(input, |values| buffers.push(values), check)
    }

    fn prepare(
        &self,
        input: ArrayView<'_>,
        execution: &ArrayExecutionOptions,
        captures: usize,
        eager: bool,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Prepared> {
        let mut buffers = self.allocate(input, execution, captures, eager, check)?;
        if input.is_empty() {
            return control::finish(
                Ok(Prepared {
                    candidate: None,
                    output: buffers.finish()?,
                }),
                check,
            );
        }
        let kernel = self.evaluate_input(input, &mut buffers, check)?;
        let candidate = Some(Self {
            options: self.options,
            limits: self.limits,
            kernel,
        });
        control::finish(
            Ok(Prepared {
                candidate,
                output: buffers.finish()?,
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
    ) -> Result<Buffers> {
        self.validate(input, check)?;
        let plan = Plan::new(
            input.len(),
            if eager { 0 } else { 56 },
            captures,
            eager,
            execution,
        )?;
        Buffers::allocate(&plan, check)
    }
    fn validate(&self, input: ArrayView<'_>, check: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        check()?;
        validate(input, "input")?;
        self.kernel.validate(self.options)?;
        positions(self.kernel.positions, input.len())
    }

    pub(in crate::array) fn prepare_packed_checked(
        &self,
        input: ArrayView<'_>,
        execution: &ArrayExecutionOptions,
        captures: usize,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<super::Prepared<Self>> {
        self.validate(input, check)?;
        let mut output = packed::Packed::allocate(self, input.len(), captures, execution, check)?;
        if input.is_empty() {
            return control::finish(
                Ok(super::Prepared {
                    candidate: None,
                    output: output.finish()?,
                }),
                check,
            );
        }
        let kernel = self.evaluate(input, |values| output.push(values), check)?;
        let candidate = Some(Self {
            options: self.options,
            limits: self.limits,
            kernel,
        });
        control::finish(
            Ok(super::Prepared {
                candidate,
                output: output.finish()?,
            }),
            check,
        )
    }

    fn evaluate(
        &self,
        input: ArrayView<'_>,
        mut push: impl FnMut([Option<f64>; 3]),
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<MacdKernel> {
        let mut kernel = self.kernel;
        let parameters = MacdParameters::new(self.options);
        for index in 0..input.len() {
            control::checkpoint(index, check)?;
            push(kernel.push(input.number64(index), &parameters)?);
        }
        Ok(kernel)
    }
    /// Clears counts/values while retaining options and fixed storage charge.
    pub fn reset(&mut self) {
        self.kernel = MacdKernel::default();
    }
    /// Returns the fixed 56-byte logical numerical charge, including empty state.
    pub const fn state_bytes(&self) -> usize {
        56
    }
}
pub(in crate::array) struct Prepared {
    pub(in crate::array) candidate: Option<MacdState>,
    pub(in crate::array) output: MacdOutputs,
}
impl std::fmt::Debug for MacdState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MacdState")
            .field("options", &self.options)
            .field("limits", &self.limits)
            .field("state_bytes", &56)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod packed_tests;

#[cfg(test)]
mod codec_tests;

fn non_unit_alphas(alphas: [f64; 3]) -> bool {
    let one = 1.0_f64.to_bits();
    alphas[0].to_bits() != one && alphas[1].to_bits() != one && alphas[2].to_bits() != one
}

fn finite_macd_state(kernel: &MacdKernel) -> bool {
    kernel.fast_value.is_finite()
        && kernel.slow_value.is_finite()
        && kernel.signal_value.is_finite()
}

fn macd_steady_ready(kernel: &MacdKernel, parameters: &MacdParameters) -> bool {
    let opts = parameters.options();
    kernel.fast_count >= opts.min_periods()
        && kernel.signal_count >= opts.signal_min_periods()
        && kernel.fast_count > 0
        && kernel.signal_count > 0
        && non_unit_alphas(parameters.alphas())
        && finite_macd_state(kernel)
}

fn eval_macd_scalar_slice<T: Copy + Into<f64>>(
    kernel: &mut MacdKernel,
    prices: &[T],
    parameters: &MacdParameters,
    buffers: &mut Buffers,
) -> Result<()> {
    for &raw in prices {
        buffers.push(kernel.push(Some(raw.into()), parameters)?);
    }
    Ok(())
}

const MACD_TILE: usize = 512;

struct MacdTile {
    line: [f64; MACD_TILE],
    sig: [f64; MACD_TILE],
    hist: [f64; MACD_TILE],
}

fn fill_macd_tile<T: Copy + Into<f64>>(
    prices: &[T],
    alphas: [f64; 3],
    fs: &mut [f64; 2],
    sig: &mut f64,
    tile: &mut MacdTile,
) -> bool {
    if prices.iter().any(|&v| !v.into().is_finite()) {
        return false;
    }
    let [af, aslow, asig] = alphas;
    let mut local_fs = *fs;
    let mut local_sig = *sig;
    for (idx, &raw) in prices.iter().enumerate() {
        let price: f64 = raw.into();
        let diff = [price - local_fs[0], price - local_fs[1]];
        local_fs = [local_fs[0] + af * diff[0], local_fs[1] + aslow * diff[1]];
        let line = local_fs[0] - local_fs[1];
        local_sig += asig * (line - local_sig);
        tile.line[idx] = line;
        tile.sig[idx] = local_sig;
        tile.hist[idx] = line - local_sig;
    }
    if !local_fs[0].is_finite() || !local_fs[1].is_finite() || !local_sig.is_finite() {
        return false;
    }
    *fs = local_fs;
    *sig = local_sig;
    true
}

fn try_macd_steady_block<T: Copy + Into<f64>>(
    kernel: &mut MacdKernel,
    prices: &[T],
    block_start: usize,
    parameters: &MacdParameters,
    buffers: &mut Buffers,
) -> bool {
    let mut tile = MacdTile {
        line: [0.0; MACD_TILE],
        sig: [0.0; MACD_TILE],
        hist: [0.0; MACD_TILE],
    };
    let mut fs = [kernel.fast_value, kernel.slow_value];
    let mut sig = kernel.signal_value;
    let alphas = parameters.alphas();
    for (tile_idx, chunk) in prices.chunks(MACD_TILE).enumerate() {
        let mut next_fs = fs;
        let mut next_sig = sig;
        if !fill_macd_tile(chunk, alphas, &mut next_fs, &mut next_sig, &mut tile) {
            let [line_out, sig_out, hist_out] = buffers.outputs_mut();
            let done = tile_idx * MACD_TILE;
            if done > 0 {
                line_out.values.truncate(block_start);
                sig_out.values.truncate(block_start);
                hist_out.values.truncate(block_start);
            }
            return false;
        }
        fs = next_fs;
        sig = next_sig;
        let [line_out, sig_out, hist_out] = buffers.outputs_mut();
        line_out.values.extend_from_slice(&tile.line[..chunk.len()]);
        sig_out.values.extend_from_slice(&tile.sig[..chunk.len()]);
        hist_out.values.extend_from_slice(&tile.hist[..chunk.len()]);
    }
    let count = prices.len() as u64;
    kernel.positions += count;
    kernel.fast_count += count;
    kernel.slow_count += count;
    kernel.signal_count += count;
    kernel.fast_value = fs[0];
    kernel.slow_value = fs[1];
    kernel.signal_value = sig;
    buffers.mark_valid_range(block_start, block_start + prices.len());
    true
}

fn eval_macd_warmup<T: Copy + Into<f64>>(
    kernel: &mut MacdKernel,
    prices: &[T],
    options: MacdOptions,
    parameters: &MacdParameters,
    buffers: &mut Buffers,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<usize> {
    if macd_steady_ready(kernel, parameters) {
        return Ok(0);
    }
    let warm = usize::try_from(
        options
            .min_periods()
            .saturating_add(options.signal_min_periods()),
    )
    .unwrap_or(prices.len())
    .min(prices.len())
    .min(control::CHECK_INTERVAL);
    check()?;
    eval_macd_scalar_slice(kernel, &prices[..warm], parameters, buffers)?;
    Ok(warm)
}

fn evaluate_dense<T: Copy + Into<f64>>(
    mut kernel: MacdKernel,
    prices: &[T],
    options: MacdOptions,
    buffers: &mut Buffers,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<MacdKernel> {
    let parameters = MacdParameters::new(options);
    let offset = eval_macd_warmup(&mut kernel, prices, options, &parameters, buffers, check)?;
    for block_start in (offset..prices.len()).step_by(control::CHECK_INTERVAL) {
        check()?;
        let block_end = (block_start + control::CHECK_INTERVAL).min(prices.len());
        let block = &prices[block_start..block_end];
        if !macd_steady_ready(&kernel, &parameters)
            || !try_macd_steady_block(&mut kernel, block, block_start, &parameters, buffers)
        {
            eval_macd_scalar_slice(&mut kernel, block, &parameters, buffers)?;
        }
    }
    Ok(kernel)
}
