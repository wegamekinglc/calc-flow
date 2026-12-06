use super::{
    ArrayExecutionOptions, CORE, Input, MAType, NativeArray, Result, invalid, kernel_error,
    preflight_with_scratch, validate_period_field, validate_range, validate_values, validity,
};

/// The two stochastic RSI outputs share a warmup validity bitmap.
#[derive(Debug)]
pub struct StochRsiOutputs {
    /// Percentage position of RSI within its recent range.
    pub fast_k: NativeArray,
    /// Simple moving average of the fast K line.
    pub fast_d: NativeArray,
}

impl StochRsiOutputs {
    fn from_values(k: Vec<f64>, d: Vec<f64>, len: usize, prefix: usize) -> Result<Self> {
        let mask = validity(len, prefix);
        Ok(Self {
            fast_k: NativeArray::from_f64(k, vec![len], mask.clone())?,
            fast_d: NativeArray::from_f64(d, vec![len], mask)?,
        })
    }
}

/// Prepared TA-Lib stochastic RSI with SMA smoothing of its fast D line.
///
/// ```
/// use calc_flow::{Result, array::{ArrayExecutionOptions, NativeArray, ta::StochRsi}};
/// # fn main() -> Result<()> {
/// let prices = NativeArray::from_f64(vec![1.0; 6], vec![6], None)?;
/// let plan = StochRsi::new(2, 2, 2, ArrayExecutionOptions::default())?;
/// assert_eq!(plan.run(&prices)?.fast_k.as_arrow().null_count(), 4);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct StochRsi {
    period: i32,
    fast_k: i32,
    fast_d: i32,
    rsi_lookback: usize,
    lookback: usize,
    execution: ArrayExecutionOptions,
}

impl StochRsi {
    pub(in crate::array) const fn with_execution(self, execution: ArrayExecutionOptions) -> Self {
        Self { execution, ..self }
    }

    /// Prepares the RSI period and the fast K and fast D windows.
    ///
    /// # Errors
    ///
    /// Returns an error when RSI is outside `2..=100_000`, fast K outside
    /// `1..=100_000`, or fast D outside `1..=10_000`.
    pub fn new(
        period: i32,
        fast_k: i32,
        fast_d: i32,
        execution: ArrayExecutionOptions,
    ) -> Result<Self> {
        validate_period_field("options.time_period", period, 2, 100_000)?;
        validate_period_field("options.fast_k_period", fast_k, 1, 100_000)?;
        validate_period_field("options.fast_d_period", fast_d, 1, 10_000)?;
        let rsi_lookback = CORE.rsi_lookback(period).map_err(kernel_error)?;
        let lookback = CORE
            .stochrsi_lookback(period, fast_k, fast_d, MAType::SMA)
            .map_err(kernel_error)?;
        Ok(Self {
            period,
            fast_k,
            fast_d,
            rsi_lookback,
            lookback,
            execution,
        })
    }

    /// Returns the number of warmup positions for both outputs.
    pub const fn lookback(&self) -> usize {
        self.lookback
    }

    /// Computes fast K and fast D for each row following the warmup.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid input or exceeded output, scratch, or
    /// worst-case min/max window work limits.
    pub fn run(&self, input: &NativeArray) -> Result<StochRsiOutputs> {
        let len = input.element_count();
        let prefix = self.lookback.min(len);
        let input = Input::new("real", input, len)?;
        let scratch = self.scratch_and_work(len)?;
        preflight_with_scratch(len, prefix, 2, &self.execution, scratch)?;
        validate_values(&[input])?;
        let mut k = vec![0.0; len];
        let mut d = vec![0.0; len];
        if prefix < len {
            let range = CORE
                .stochrsi(
                    0,
                    len - 1,
                    input.values(),
                    self.period,
                    self.fast_k,
                    self.fast_d,
                    MAType::SMA,
                    &mut k[prefix..],
                    &mut d[prefix..],
                )
                .map_err(kernel_error)?;
            validate_range(range, prefix, len)?;
        }
        StochRsiOutputs::from_values(k, d, len, prefix)
    }

    fn scratch_and_work(&self, len: usize) -> Result<usize> {
        if len <= self.lookback {
            return Ok(0);
        }
        let rsi_rows = len - self.rsi_lookback;
        let k_window = self.fast_k.unsigned_abs() as usize;
        let raw_k_rows = rsi_rows - (k_window - 1);
        let visits = raw_k_rows.checked_mul(2 * k_window);
        if visits.is_none_or(|work| work > 100_000_000) {
            return Err(invalid(
                "options.stochrsi.work",
                "min/max rescans can exceed 100 million window visits",
            ));
        }
        // TA-Lib's RSI vector stays live while STOCHF allocates the raw K vector.
        rsi_rows
            .checked_add(raw_k_rows)
            .and_then(|n| n.checked_mul(size_of::<f64>()))
            .ok_or_else(|| invalid("scratch.bytes", "stochastic RSI workspace size overflow"))
    }
}
