use super::{
    CORE, Input, kernel_error, preflight_values, validate_period, validate_range, validate_values,
    validity,
};
use crate::{
    Result,
    array::{ArrayExecutionOptions, NativeArray, invalid},
};

const MAX_INDEX_RESCAN_VISITS: usize = 100_000_000;

/// The aligned Int32 minima and maxima indices of a sliding window.
#[derive(Debug)]
pub struct MinMaxIndexOutputs {
    /// Zero-based input indices of the latest minimum.
    pub min_idx: NativeArray,
    /// Zero-based input indices of the latest maximum.
    pub max_idx: NativeArray,
}

/// Prepared TA-Lib sliding minimum and maximum indices.
#[derive(Clone, Copy, Debug)]
pub struct MinMaxIndex {
    period: i32,
    lookback: usize,
    execution: ArrayExecutionOptions,
}

impl MinMaxIndex {
    /// Prepares a window with a period in `2..=100_000`.
    ///
    /// # Errors
    ///
    /// Returns an error when the period is out of range.
    pub fn new(period: i32, execution: ArrayExecutionOptions) -> Result<Self> {
        validate_period(period, 2, 100_000)?;
        let lookback = CORE
            .minmaxindex_lookback(period)
            .map_err(|error| invalid("options.time_period", error.to_string()))?;
        Ok(Self {
            period,
            lookback,
            execution,
        })
    }

    /// Returns the number of positions before the first output.
    pub const fn lookback(&self) -> usize {
        self.lookback
    }

    /// Computes two same-length Int32 results. Equal extrema use the latest
    /// corresponding input index. Both outputs share the warmup validity.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid input type, shape, missing or non-finite
    /// values, TA-Lib index overflow, or exceeded allocation or work limits.
    pub fn run(&self, input: &NativeArray) -> Result<MinMaxIndexOutputs> {
        let len = input.element_count();
        let prefix = self.lookback.min(len);
        let input = Input::new("real", input, len)?;
        preflight_values(len, prefix, 2, size_of::<i32>(), &self.execution)?;
        preflight_index_work(len, prefix)?;
        validate_values(&[input])?;
        self.evaluate(input.values(), prefix)
    }

    fn evaluate(&self, input: &[f64], prefix: usize) -> Result<MinMaxIndexOutputs> {
        let len = input.len();
        let [mut min_idx, mut max_idx] = std::array::from_fn(|_| vec![0; len]);
        if prefix < len {
            let range = CORE
                .minmaxindex(
                    0,
                    len - 1,
                    input,
                    self.period,
                    &mut min_idx[prefix..],
                    &mut max_idx[prefix..],
                )
                .map_err(kernel_error)?;
            validate_range(range, prefix, len)?;
        }
        let mask = validity(len, prefix);
        Ok(MinMaxIndexOutputs {
            min_idx: NativeArray::from_i32(min_idx, vec![len], mask.clone())?,
            max_idx: NativeArray::from_i32(max_idx, vec![len], mask)?,
        })
    }
}

/// Prepared TA-Lib Engulfing Pattern over open/high/low/close inputs.
#[derive(Clone, Copy, Debug)]
pub struct CdlEngulfing {
    lookback: usize,
    execution: ArrayExecutionOptions,
}

impl CdlEngulfing {
    /// Prepares the pattern with the selected result limits.
    ///
    /// # Errors
    ///
    /// Returns an error if TA-Lib cannot supply the pattern's lookback.
    pub fn new(execution: ArrayExecutionOptions) -> Result<Self> {
        Ok(Self {
            lookback: CORE.cdlengulfing_lookback().map_err(kernel_error)?,
            execution,
        })
    }

    /// Returns the number of positions before the first output.
    pub const fn lookback(&self) -> usize {
        self.lookback
    }

    /// Computes aligned Int32 pattern scores, with zero for a neutral bar.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid input type, shape, missing or non-finite
    /// values, unequal lengths, TA-Lib index overflow, or exceeded limits.
    pub fn run(
        &self,
        open: &NativeArray,
        high: &NativeArray,
        low: &NativeArray,
        close: &NativeArray,
    ) -> Result<NativeArray> {
        let len = open.element_count();
        let prefix = self.lookback.min(len);
        let inputs = candle_inputs(open, high, low, close, len)?;
        preflight_values(len, prefix, 1, size_of::<i32>(), &self.execution)?;
        validate_values(&inputs)?;
        engulfing_scores(inputs.map(Input::values), prefix)
    }
}

fn candle_inputs<'a>(
    open: &'a NativeArray,
    high: &'a NativeArray,
    low: &'a NativeArray,
    close: &'a NativeArray,
    len: usize,
) -> Result<[Input<'a>; 4]> {
    Ok([
        Input::new("open", open, len)?,
        Input::new("high", high, len)?,
        Input::new("low", low, len)?,
        Input::new("close", close, len)?,
    ])
}

fn engulfing_scores(input: [&[f64]; 4], prefix: usize) -> Result<NativeArray> {
    let [open, high, low, close] = input;
    let len = open.len();
    let mut scores = vec![0; len];
    if prefix < len {
        let range = CORE
            .cdlengulfing(0, len - 1, open, high, low, close, &mut scores[prefix..])
            .map_err(kernel_error)?;
        validate_range(range, prefix, len)?;
    }
    NativeArray::from_i32(scores, vec![len], validity(len, prefix))
}

fn preflight_index_work(len: usize, prefix: usize) -> Result<()> {
    // The pinned kernel can revisit period - 1 values after either the
    // minimum or maximum leaves its window. Admit both rescans for each bar.
    let visits = (len - prefix).checked_mul(2 * prefix);
    if visits.is_some_and(|work| work <= MAX_INDEX_RESCAN_VISITS) {
        Ok(())
    } else {
        Err(invalid(
            "options.minmaxindex.work",
            "MINMAXINDEX can exceed 100 million extrema rescan visits",
        ))
    }
}
