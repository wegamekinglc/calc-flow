use super::{allocate, charges, indexed, positions, validate};
use crate::{
    Result,
    array::{
        ArrayExecutionOptions, ArrayStateOptions, ArrayView, AtrOptions, FloatValues, NativeArray,
        control, indicators::AtrKernel, invalid, sequence::Prepared,
    },
};

/// Computes aligned average true range with a Wilder recurrence.
///
/// Each operand must be a rank-one floating vector of equal length. Missing
/// rows reset warm-up; valid infinity and invalid high/low ranges are errors.
///
/// # Errors
/// Returns `InvalidArgument` for invalid descriptors, numerical domain errors,
/// nonfinite intermediate arithmetic or exhausted execution limits.
pub fn atr(
    high: ArrayView<'_>,
    low: ArrayView<'_>,
    close: ArrayView<'_>,
    options: AtrOptions,
    execution: &ArrayExecutionOptions,
) -> Result<NativeArray> {
    atr_checked([high, low, close], options, execution, &mut || Ok(()))
}

pub(super) fn atr_checked(
    inputs: [ArrayView<'_>; 3],
    options: AtrOptions,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<NativeArray> {
    let state = AtrState {
        options,
        limits: ArrayStateOptions::default(),
        kernel: AtrKernel::default(),
    };
    Ok(state
        .prepare(Inputs::Separate(inputs), execution, 0, true, check)?
        .output)
}

/// An owned constant-space ATR state with atomic chunk updates.
pub struct AtrState {
    pub(in crate::array) options: AtrOptions,
    pub(in crate::array) limits: ArrayStateOptions,
    pub(in crate::array) kernel: AtrKernel,
}

impl AtrState {
    /// Creates an empty state with a fixed 40-byte numerical charge.
    ///
    /// # Errors
    /// Returns `InvalidArgument` if the state limit is below 40 bytes.
    pub fn new(options: AtrOptions, state: ArrayStateOptions) -> Result<Self> {
        state.validate(40)?;
        Ok(Self {
            options,
            limits: state,
            kernel: AtrKernel::default(),
        })
    }

    /// Processes synchronized high/low/close vectors and commits atomically.
    ///
    /// # Errors
    /// Returns `InvalidArgument` for invalid descriptors, infinity, domain or
    /// arithmetic failures, exhausted counters or participating limits.
    pub fn process(
        &mut self,
        high: ArrayView<'_>,
        low: ArrayView<'_>,
        close: ArrayView<'_>,
        execution: &ArrayExecutionOptions,
    ) -> Result<NativeArray> {
        let prepared = self.prepare_checked([high, low, close], execution, 0, &mut || Ok(()))?;
        Ok(prepared.commit(self))
    }

    pub(in crate::array) fn prepare_checked(
        &self,
        inputs: [ArrayView<'_>; 3],
        execution: &ArrayExecutionOptions,
        captures: usize,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Prepared<Self>> {
        self.prepare(Inputs::Separate(inputs), execution, captures, false, check)
    }

    pub(in crate::array) fn prepare_packed_checked(
        &self,
        input: ArrayView<'_>,
        execution: &ArrayExecutionOptions,
        captures: usize,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Prepared<Self>> {
        self.prepare(Inputs::Packed(input), execution, captures, false, check)
    }

    fn prepare(
        &self,
        inputs: Inputs<'_>,
        execution: &ArrayExecutionOptions,
        captures: usize,
        eager: bool,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Prepared<Self>> {
        let len = inputs.len();
        let mut output = self.allocate(inputs, execution, captures, eager, check)?;
        if len == 0 {
            return control::finish(
                Ok(Prepared {
                    candidate: None,
                    output: output.finish(true)?,
                }),
                check,
            );
        }
        let kernel = self.evaluate(inputs, &mut output, check)?;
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
        inputs: Inputs<'_>,
        execution: &ArrayExecutionOptions,
        captures: usize,
        eager: bool,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<super::super::Output> {
        check()?;
        self.kernel.validate(self.options.period())?;
        inputs.validate()?;
        let len = inputs.len();
        positions(self.kernel.positions, len)?;
        allocate(len, charges(len, eager, 40, captures), execution, check)
    }

    fn evaluate(
        &self,
        inputs: Inputs<'_>,
        output: &mut super::super::Output,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<AtrKernel> {
        if let Some(dense) = inputs.dense_floats() {
            return match dense {
                DenseAtr::F64(triple) => {
                    evaluate_dense(self.kernel, triple, self.options.period(), output, check)
                }
                DenseAtr::F32(triple) => {
                    evaluate_dense(self.kernel, triple, self.options.period(), output, check)
                }
            };
        }
        let len = inputs.len();
        let mut kernel = self.kernel;
        for index in 0..len {
            control::checkpoint(index, check)?;
            let samples = inputs.samples(index);
            let value = kernel
                .push(
                    samples,
                    self.options.period(),
                    ["inputs.high", "inputs.low", "inputs.close"],
                )
                .map_err(|error| indexed(error, index))?;
            output.push(value);
        }
        Ok(kernel)
    }

    /// Clears counters and recurrence while retaining options and fixed charge.
    pub fn reset(&mut self) {
        self.kernel = AtrKernel::default();
    }

    /// Returns the fixed 40-byte numerical charge, including empty state.
    pub const fn state_bytes(&self) -> usize {
        40
    }
}

fn validate_inputs(inputs: [ArrayView<'_>; 3]) -> Result<()> {
    for (input, name) in inputs
        .iter()
        .zip(["inputs.high", "inputs.low", "inputs.close"])
    {
        validate(*input, name)?;
    }
    let len = inputs[0].len();
    for (input, name) in inputs[1..].iter().zip(["inputs.low", "inputs.close"]) {
        if input.len() != len {
            return Err(invalid(
                &format!("{name}.shape"),
                format!(
                    "expected length {len} to match inputs.high, received {}",
                    input.len()
                ),
            ));
        }
    }
    Ok(())
}

impl std::fmt::Debug for AtrState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AtrState")
            .field("options", &self.options)
            .field("limits", &self.limits)
            .field("state_bytes", &40)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Copy)]
enum Inputs<'a> {
    Separate([ArrayView<'a>; 3]),
    Packed(ArrayView<'a>),
}

impl<'a> Inputs<'a> {
    fn len(self) -> usize {
        match self {
            Self::Separate(inputs) => inputs[0].len(),
            Self::Packed(input) => match input.shape() {
                [rows, 3] => *rows,
                _ => 0,
            },
        }
    }

    fn validate(self) -> Result<()> {
        match self {
            Self::Separate(inputs) => validate_inputs(inputs),
            Self::Packed(input) => validate_packed(input),
        }
    }

    fn samples(self, index: usize) -> [Option<f64>; 3] {
        match self {
            Self::Separate(inputs) => inputs.map(|input| input.number64(index)),
            Self::Packed(input) => {
                let offset = index * 3;
                [
                    input.number64(offset),
                    input.number64(offset + 1),
                    input.number64(offset + 2),
                ]
            }
        }
    }

    fn dense_floats(self) -> Option<DenseAtr<'a>> {
        let Self::Separate(views) = self else {
            return None;
        };
        if views.iter().any(ArrayView::has_nulls) {
            return None;
        }
        let [high, low, close] = views;
        match (
            high.packed_float()?,
            low.packed_float()?,
            close.packed_float()?,
        ) {
            (FloatValues::Float64(h), FloatValues::Float64(l), FloatValues::Float64(c)) => {
                Some(DenseAtr::F64([h, l, c]))
            }
            (FloatValues::Float32(h), FloatValues::Float32(l), FloatValues::Float32(c)) => {
                Some(DenseAtr::F32([h, l, c]))
            }
            _ => None,
        }
    }
}

enum DenseAtr<'a> {
    F64([&'a [f64]; 3]),
    F32([&'a [f32]; 3]),
}

#[inline]
fn is_finite_triple(a: f64, b: f64, c: f64) -> bool {
    a.is_finite() && b.is_finite() && c.is_finite()
}

#[inline]
fn valid_bar(h: f64, l: f64, c: f64, range: f64, hg: f64, lg: f64) -> bool {
    h >= l && is_finite_triple(h, l, c) && is_finite_triple(range, hg, lg)
}

fn fill_true_range_tile<T: Copy + Into<f64>>(
    high: &[T],
    low: &[T],
    close: &[T],
    initial_close: f64,
    tr_buf: &mut [f64],
) -> bool {
    let mut prev_close = initial_close;
    let mut ok = true;
    for (((&h, &l), &c), out) in high.iter().zip(low).zip(close).zip(tr_buf.iter_mut()) {
        let (h, l, c) = (h.into(), l.into(), c.into());
        let range = h - l;
        let hg = (h - prev_close).abs();
        let lg = (l - prev_close).abs();
        ok &= valid_bar(h, l, c, range, hg, lg);
        let mut tr = if hg > range { hg } else { range };
        if lg > tr {
            tr = lg;
        }
        *out = tr;
        prev_close = c;
    }
    ok
}

const ATR_TILE: usize = 1024;

#[allow(
    clippy::cast_precision_loss,
    reason = "matches indicators::next_mean exact Float64 period denominator"
)]
fn eval_atr_steady_tile<T: Copy + Into<f64>>(
    kernel: &mut AtrKernel,
    [high, low, close]: [&[T]; 3],
    tile_start: usize,
    period: u64,
    tr_buf: &mut [f64; ATR_TILE],
    output: &mut super::super::Output,
) -> Result<()> {
    let len = high.len();
    if !fill_true_range_tile(high, low, close, kernel.previous_close, &mut tr_buf[..len]) {
        return eval_atr_scalar_slice(kernel, [high, low, close], tile_start, period, output);
    }
    let denom = period as f64;
    let mut mean_tr = kernel.mean_tr;
    for slot in &mut tr_buf[..len] {
        mean_tr += (*slot - mean_tr) / denom;
        *slot = mean_tr;
    }
    output.values.extend_from_slice(&tr_buf[..len]);
    kernel.mean_tr = mean_tr;
    kernel.previous_close = close[len - 1].into();
    kernel.positions += len as u64;
    output.mark_valid_range(tile_start, tile_start + len);
    Ok(())
}

fn eval_atr_scalar_slice<T: Copy + Into<f64>>(
    kernel: &mut AtrKernel,
    [high, low, close]: [&[T]; 3],
    base_index: usize,
    period: u64,
    output: &mut super::super::Output,
) -> Result<()> {
    const FIELDS: [&str; 3] = ["inputs.high", "inputs.low", "inputs.close"];
    for (offset, ((&h, &l), &c)) in high.iter().zip(low).zip(close).enumerate() {
        let value = kernel
            .push(
                [Some(h.into()), Some(l.into()), Some(c.into())],
                period,
                FIELDS,
            )
            .map_err(|error| indexed(error, base_index + offset))?;
        output.push(value);
    }
    Ok(())
}

fn atr_steady_ready(kernel: &AtrKernel, period: u64) -> bool {
    kernel.has_previous && kernel.seed_count == period && period >= 2
}

fn eval_atr_block<T: Copy + Into<f64>>(
    kernel: &mut AtrKernel,
    [high, low, close]: [&[T]; 3],
    block_start: usize,
    period: u64,
    tr_buf: &mut [f64; ATR_TILE],
    output: &mut super::super::Output,
) -> Result<()> {
    for sub_start in (0..high.len()).step_by(ATR_TILE) {
        let sub_end = (sub_start + ATR_TILE).min(high.len());
        let slice = [
            &high[sub_start..sub_end],
            &low[sub_start..sub_end],
            &close[sub_start..sub_end],
        ];
        if atr_steady_ready(kernel, period) {
            eval_atr_steady_tile(
                kernel,
                slice,
                block_start + sub_start,
                period,
                tr_buf,
                output,
            )?;
        } else {
            eval_atr_scalar_slice(kernel, slice, block_start + sub_start, period, output)?;
        }
    }
    Ok(())
}

fn eval_atr_warmup<T: Copy + Into<f64>>(
    kernel: &mut AtrKernel,
    [high, low, close]: [&[T]; 3],
    period: u64,
    output: &mut super::super::Output,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<usize> {
    if atr_steady_ready(kernel, period) || period < 2 {
        return Ok(0);
    }
    let needed = if kernel.has_previous {
        period.saturating_sub(kernel.seed_count)
    } else {
        period.saturating_add(1)
    };
    let warm = usize::try_from(needed)
        .unwrap_or(high.len())
        .min(high.len())
        .min(control::CHECK_INTERVAL);
    check()?;
    eval_atr_scalar_slice(
        kernel,
        [&high[..warm], &low[..warm], &close[..warm]],
        0,
        period,
        output,
    )?;
    Ok(warm)
}

fn evaluate_dense<T: Copy + Into<f64>>(
    mut kernel: AtrKernel,
    [high, low, close]: [&[T]; 3],
    period: u64,
    output: &mut super::super::Output,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<AtrKernel> {
    let mut tr_buf = [0.0_f64; ATR_TILE];
    let offset = eval_atr_warmup(&mut kernel, [high, low, close], period, output, check)?;
    for block_start in (offset..high.len()).step_by(control::CHECK_INTERVAL) {
        check()?;
        let block_end = (block_start + control::CHECK_INTERVAL).min(high.len());
        let slice = [
            &high[block_start..block_end],
            &low[block_start..block_end],
            &close[block_start..block_end],
        ];
        eval_atr_block(&mut kernel, slice, block_start, period, &mut tr_buf, output)?;
    }
    Ok(kernel)
}

fn validate_packed(input: ArrayView<'_>) -> Result<()> {
    if !matches!(input.shape(), [_, 3]) {
        return Err(invalid(
            "input.shape",
            "ATR sequence input requires [n, 3] in high, low, close order",
        ));
    }
    if !input.dtype().is_float() {
        return Err(invalid("input.dtype", "expected float32 or float64"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::{Array, AsArray};
    use datafusion::arrow::datatypes::Float64Type;

    use super::*;
    use crate::{CalcFlowError, array::FloatView};

    fn assert_atr_matches_scalar(high: &[f64], low: &[f64], close: &[f64], period: u64) {
        let opts = AtrOptions::new(period).unwrap();
        let exec = ArrayExecutionOptions::default();
        let mut state = AtrState::new(opts, ArrayStateOptions::default()).unwrap();
        let actual = state
            .process(
                ArrayView::from_float(FloatView::from_f64(high)),
                ArrayView::from_float(FloatView::from_f64(low)),
                ArrayView::from_float(FloatView::from_f64(close)),
                &exec,
            )
            .unwrap();
        let arr = actual.as_arrow().as_primitive::<Float64Type>();
        let mut ref_kernel = AtrKernel::default();
        for i in 0..high.len() {
            let expected = ref_kernel
                .push(
                    [Some(high[i]), Some(low[i]), Some(close[i])],
                    period,
                    ["inputs.high", "inputs.low", "inputs.close"],
                )
                .unwrap();
            assert_eq!(arr.is_valid(i), expected.is_some(), "valid row={i}");
            if let Some(exp) = expected {
                assert_eq!(arr.value(i).to_bits(), exp.to_bits(), "bits row={i}");
            }
        }
        assert_eq!(state.kernel.positions, ref_kernel.positions);
        assert_eq!(state.kernel.has_previous, ref_kernel.has_previous);
        assert_eq!(state.kernel.seed_count, ref_kernel.seed_count);
        assert_eq!(
            state.kernel.previous_close.to_bits(),
            ref_kernel.previous_close.to_bits()
        );
        assert_eq!(state.kernel.mean_tr.to_bits(), ref_kernel.mean_tr.to_bits());
    }

    #[test]
    fn dense_atr_matches_scalar_kernel_bits_across_steady_nan_reset_and_domain_error() {
        let len = 10_000_usize;
        let close: Vec<f64> = (0..len)
            .map(|i| f64::from(u32::try_from(i % 97).unwrap()) * 0.125 + 16.0)
            .collect();
        let high: Vec<f64> = close.iter().map(|&c| c + 1.0).collect();
        let low: Vec<f64> = close.iter().map(|&c| c - 1.0).collect();

        for period in [1_u64, 2, 14] {
            assert_atr_matches_scalar(&high, &low, &close, period);
        }

        let mut high_nan = high.clone();
        high_nan[5_000] = f64::NAN;
        assert_atr_matches_scalar(&high_nan, &low, &close, 14);

        let mut low_bad = low.clone();
        low_bad[4_500] = high[4_500] + 1.0;
        let err = atr(
            ArrayView::from_float(FloatView::from_f64(&high)),
            ArrayView::from_float(FloatView::from_f64(&low_bad)),
            ArrayView::from_float(FloatView::from_f64(&close)),
            AtrOptions::new(14).unwrap(),
            &ArrayExecutionOptions::default(),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            CalcFlowError::InvalidArgument { field, .. } if field == "inputs.high[4500]"
        ));

        let mut high_ovf = high.clone();
        let mut close_ovf = close.clone();
        close_ovf[4_499] = -1.0e308;
        high_ovf[4_500] = 1.0e308;
        let err = atr(
            ArrayView::from_float(FloatView::from_f64(&high_ovf)),
            ArrayView::from_float(FloatView::from_f64(&low)),
            ArrayView::from_float(FloatView::from_f64(&close_ovf)),
            AtrOptions::new(14).unwrap(),
            &ArrayExecutionOptions::default(),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            CalcFlowError::InvalidArgument { field, .. } if field == "inputs.high[4500]"
        ));
    }

    #[test]
    fn dense_atr_4k_warmup_transition_and_split_chunk_match_scalar() {
        let close: Vec<f64> = (0..4_096_usize)
            .map(|i| f64::from(u32::try_from(i % 97).unwrap()) * 0.125 + 16.0)
            .collect();
        let high: Vec<f64> = close.iter().map(|&c| c + 1.0).collect();
        let low: Vec<f64> = close.iter().map(|&c| c - 1.0).collect();
        assert_atr_matches_scalar(&high, &low, &close, 14);
        assert_atr_matches_scalar(&high[..100], &low[..100], &close[..100], 14);
        let mut chunked =
            AtrState::new(AtrOptions::new(14).unwrap(), ArrayStateOptions::default()).unwrap();
        let exec = ArrayExecutionOptions::default();
        let _ = chunked
            .process(
                ArrayView::from_float(FloatView::from_f64(&high[..6])),
                ArrayView::from_float(FloatView::from_f64(&low[..6])),
                ArrayView::from_float(FloatView::from_f64(&close[..6])),
                &exec,
            )
            .unwrap();
        let p2 = chunked
            .process(
                ArrayView::from_float(FloatView::from_f64(&high[6..])),
                ArrayView::from_float(FloatView::from_f64(&low[6..])),
                ArrayView::from_float(FloatView::from_f64(&close[6..])),
                &exec,
            )
            .unwrap();
        let whole = atr(
            ArrayView::from_float(FloatView::from_f64(&high)),
            ArrayView::from_float(FloatView::from_f64(&low)),
            ArrayView::from_float(FloatView::from_f64(&close)),
            AtrOptions::new(14).unwrap(),
            &exec,
        )
        .unwrap();
        let whole_arr = whole.as_arrow().as_primitive::<Float64Type>();
        let p2_arr = p2.as_arrow().as_primitive::<Float64Type>();
        for i in 0..(4_096 - 6) {
            assert_eq!(p2_arr.is_valid(i), whole_arr.is_valid(i + 6));
            if whole_arr.is_valid(i + 6) {
                assert_eq!(p2_arr.value(i).to_bits(), whole_arr.value(i + 6).to_bits());
            }
        }
    }
}
