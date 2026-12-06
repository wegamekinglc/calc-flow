use super::{
    ArrayExecutionOptions, CORE, Input, MAType, NativeArray, Result, invalid, kernel_error,
    preflight, preflight_with_scratch, validate_period_field, validate_range, validate_values,
    validity,
};

/// Prepared TA-Lib moving average with a per-row period and SMA smoothing.
///
/// Both period bounds are inclusive. The upper bound determines the lookback.
///
/// ```
/// use calc_flow::{Result, array::{ArrayExecutionOptions, NativeArray, ta::Mavp}};
/// # fn main() -> Result<()> {
/// let values = NativeArray::from_f64(vec![1.0, 2.0, 3.0], vec![3], None)?;
/// let periods = NativeArray::from_f64(vec![2.0; 3], vec![3], None)?;
/// let plan = Mavp::new(1, 3, ArrayExecutionOptions::default())?;
/// assert_eq!(plan.run(&values, &periods)?.as_arrow().null_count(), 2);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Mavp {
    min_period: i32,
    max_period: i32,
    lookback: usize,
    execution: ArrayExecutionOptions,
}

impl Mavp {
    pub(in crate::array) const fn with_execution(self, execution: ArrayExecutionOptions) -> Self {
        Self { execution, ..self }
    }

    /// Prepares an SMA calculation with each period in `1..=10_000`.
    ///
    /// # Errors
    ///
    /// Returns an error for out-of-range or reversed bounds.
    pub fn new(min_period: i32, max_period: i32, execution: ArrayExecutionOptions) -> Result<Self> {
        validate_period_field("options.min_period", min_period, 1, 10_000)?;
        validate_period_field("options.max_period", max_period, 1, 10_000)?;
        if min_period > max_period {
            return Err(invalid("options.min_period", "cannot exceed max_period"));
        }
        let lookback = CORE
            .mavp_lookback(min_period, max_period, MAType::SMA)
            .map_err(kernel_error)?;
        Ok(Self {
            min_period,
            max_period,
            lookback,
            execution,
        })
    }

    /// Returns the number of warmup positions.
    pub const fn lookback(&self) -> usize {
        self.lookback
    }

    /// Computes the SMA selected by each row's clamped, truncated period.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid or unequal columns or exceeded output,
    /// scratch, or worst-case moving-average work limits.
    pub fn run(&self, values: &NativeArray, periods: &NativeArray) -> Result<NativeArray> {
        let len = values.element_count();
        let prefix = self.lookback.min(len);
        let [values, periods] = input_columns(values, periods, len)?;
        preflight(len, prefix, 1, &self.execution)?;
        validate_values(&[values, periods])?;

        self.admit_workspace(periods.values(), prefix)?;
        let mut output = vec![0.0; len];
        if prefix < len {
            let range = CORE
                .mavp(
                    0,
                    len - 1,
                    values.values(),
                    periods.values(),
                    self.min_period,
                    self.max_period,
                    MAType::SMA,
                    &mut output[prefix..],
                )
                .map_err(kernel_error)?;
            validate_range(range, prefix, len)?;
        }
        NativeArray::from_f64(output, vec![len], validity(len, prefix))
    }

    fn admit_workspace(&self, periods: &[f64], prefix: usize) -> Result<()> {
        let effective = &periods[prefix..];
        if effective.is_empty() {
            return Ok(());
        }
        let (min, max) = self.used_bounds(effective);
        let scratch = scratch_and_work(effective.len(), min, max)?;
        preflight_with_scratch(periods.len(), prefix, 1, &self.execution, scratch)
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "truncate finite periods after clamping to the inclusive range 1..=10_000"
    )]
    fn used_bounds(&self, periods: &[f64]) -> (usize, usize) {
        let min = f64::from(self.min_period);
        let max = f64::from(self.max_period);
        if self.min_period == self.max_period {
            return (min as usize, max as usize);
        }
        let (lo, hi) = periods
            .iter()
            .fold((max, min), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        (lo.clamp(min, max) as usize, hi.clamp(min, max) as usize)
    }
}

fn input_columns<'a>(
    values: &'a NativeArray,
    periods: &'a NativeArray,
    len: usize,
) -> Result<[Input<'a>; 2]> {
    Ok([
        Input::new("real", values, len)?,
        Input::new("periods", periods, len)?,
    ])
}

fn scratch_and_work(rows: usize, min: usize, max: usize) -> Result<usize> {
    let span = max - min + 1;
    // Each populated period seeds one SMA, then reads two prices per row.
    let visits = rows
        .checked_mul(2)
        .and_then(|rolling| rolling.checked_add(max - 1))
        .and_then(|pass| pass.checked_mul(rows.min(span)));
    if visits.is_none_or(|n| n > 100_000_000) {
        return Err(invalid(
            "options.mavp.work",
            "moving-average passes can exceed 100 million price visits",
        ));
    }
    // TA-Lib 0.8.4 allocates just the i32 period vector for a single bucket.
    // Mixed periods also need f64 MA values, i32 row indices and bucket offsets.
    let bytes = if span == 1 {
        rows.checked_mul(size_of::<i32>())
    } else {
        rows.checked_mul(size_of::<f64>() + 2 * size_of::<i32>())
            .and_then(|buffers| buffers.checked_add((span + 1) * size_of::<i32>()))
    };
    bytes.ok_or_else(|| invalid("scratch.bytes", "MAVP workspace size overflow"))
}
