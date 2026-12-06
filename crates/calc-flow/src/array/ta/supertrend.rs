use super::{
    ArrayExecutionOptions, CORE, Input, NativeArray, Result, invalid, kernel_error,
    preflight_layout, validate_period, validate_range, validate_values, validity,
};

const MAX_SUPERTREND_ROWS: usize = 10_000_000;
const OUTPUT_ROW_BYTES: usize = size_of::<f64>() + size_of::<i32>();

/// The same-length outputs of a Supertrend calculation.
#[derive(Debug)]
pub struct SupertrendOutputs {
    /// Float64 band followed by the current trend.
    pub supertrend: NativeArray,
    /// Int32 direction, +1 for the lower band and −1 for the upper band.
    pub trend: NativeArray,
}

impl SupertrendOutputs {
    fn from_values(line: Vec<f64>, trend: Vec<i32>, len: usize, prefix: usize) -> Result<Self> {
        let mask = validity(len, prefix);
        Ok(Self {
            supertrend: NativeArray::from_f64(line, vec![len], mask.clone())?,
            trend: NativeArray::from_i32(trend, vec![len], mask)?,
        })
    }
}

/// Prepared TA-Lib Supertrend over high, low and close columns.
#[derive(Clone, Copy, Debug)]
pub struct Supertrend {
    period: i32,
    multiplier: f64,
    lookback: usize,
    execution: ArrayExecutionOptions,
}

impl Supertrend {
    pub(in crate::array) const fn with_execution(self, execution: ArrayExecutionOptions) -> Self {
        Self { execution, ..self }
    }

    /// Prepares a period in `2..=100_000` and multiplier in `0.0..=3e37`.
    ///
    /// # Errors
    ///
    /// Returns an error for an out-of-range period or multiplier.
    pub fn new(period: i32, multiplier: f64, execution: ArrayExecutionOptions) -> Result<Self> {
        validate_period(period, 2, 100_000)?;
        if !(0.0..=ta_lib::Core::REAL_MAX).contains(&multiplier) {
            return Err(invalid(
                "options.multiplier",
                "expected a multiplier within [0, 3e37]",
            ));
        }
        let lookback = CORE
            .supertrend_lookback(period, multiplier)
            .map_err(kernel_error)?;
        Ok(Self {
            period,
            multiplier,
            lookback,
            execution,
        })
    }

    /// Returns the number of positions before the first output.
    pub const fn lookback(&self) -> usize {
        self.lookback
    }

    /// Computes the Float64 band and Int32 direction with shared validity.
    ///
    /// The upstream kernel carries the ATR and the bands in scalar state.
    /// Seed, warmup and output loops visit each bar at most once. Each input
    /// is also validated before execution. A call admits at most 10 million
    /// rows to bound work in the non-interruptible kernel.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid input shape, type, missing or non-finite
    /// values, TA-Lib index overflow, or exceeded work or result limits.
    pub fn run(
        &self,
        high: &NativeArray,
        low: &NativeArray,
        close: &NativeArray,
    ) -> Result<SupertrendOutputs> {
        let len = high.element_count();
        let prefix = self.lookback.min(len);
        let inputs = input_columns(high, low, close, len)?;
        preflight_layout(len, prefix, 2, OUTPUT_ROW_BYTES, &self.execution)?;
        validate_work(len)?;
        validate_values(&inputs)?;

        let [high, low, close] = inputs.map(Input::values);
        let mut line = vec![0.0; len];
        let mut trend = vec![0; len];
        if prefix < len {
            let range = CORE
                .supertrend(
                    0,
                    len - 1,
                    high,
                    low,
                    close,
                    self.period,
                    self.multiplier,
                    &mut line[prefix..],
                    &mut trend[prefix..],
                )
                .map_err(kernel_error)?;
            validate_range(range, prefix, len)?;
        }
        SupertrendOutputs::from_values(line, trend, len, prefix)
    }
}

fn input_columns<'a>(
    high: &'a NativeArray,
    low: &'a NativeArray,
    close: &'a NativeArray,
    len: usize,
) -> Result<[Input<'a>; 3]> {
    Ok([
        Input::new("high", high, len)?,
        Input::new("low", low, len)?,
        Input::new("close", close, len)?,
    ])
}

fn validate_work(len: usize) -> Result<()> {
    if len > MAX_SUPERTREND_ROWS {
        return Err(invalid(
            "options.supertrend.work",
            "SuperTrend admits at most 10 million input rows",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CalcFlowError, array::ArrayDType};
    use datafusion::arrow::{
        array::{Array, cast::AsArray},
        datatypes::{Float64Type, Int32Type},
    };

    #[test]
    fn supertrend_writes_signed_trend_and_one_warmup_bitmap() {
        let values = |values: Vec<f64>| NativeArray::from_f64(values, vec![6], None).unwrap();
        let close = values(vec![10.0, 11.0, 12.0, 9.0, 8.0, 13.0]);
        let high = values(vec![11.0, 12.0, 13.0, 10.0, 9.0, 14.0]);
        let low = values(vec![9.0, 10.0, 11.0, 8.0, 7.0, 12.0]);
        let execution = ArrayExecutionOptions::default()
            .with_max_elements(12)
            .with_max_allocation_bytes(6 * OUTPUT_ROW_BYTES + 2 * size_of::<usize>() + 1);
        let plan = Supertrend::new(2, 1.0, execution).unwrap();
        let result = plan.run(&high, &low, &close).unwrap();
        assert_eq!(result.trend.dtype(), ArrayDType::Int32);
        let trend = result.trend.as_arrow().as_primitive::<Int32Type>();
        let line = result.supertrend.as_arrow().as_primitive::<Float64Type>();
        assert_eq!(
            trend.iter().collect::<Vec<_>>(),
            [None, None, Some(1), Some(-1), Some(-1), Some(1)]
        );
        assert_eq!(
            line.iter().collect::<Vec<_>>(),
            [None, None, Some(10.0), Some(12.0), Some(10.5), Some(8.75)]
        );
        assert_eq!(
            trend.nulls().unwrap().buffer().as_ptr(),
            line.nulls().unwrap().buffer().as_ptr()
        );
    }

    #[test]
    fn rejects_work_outside_the_linear_call_limit_and_parameter_domain() {
        assert!(validate_work(MAX_SUPERTREND_ROWS).is_ok());
        assert!(matches!(
            validate_work(MAX_SUPERTREND_ROWS + 1),
            Err(CalcFlowError::InvalidArgument { field, .. }) if field == "options.supertrend.work"
        ));
        let execution = ArrayExecutionOptions::default();
        assert!(Supertrend::new(100_000, 3e37, execution).is_ok());
        assert!(Supertrend::new(2, f64::NAN, execution).is_err());
    }
}
