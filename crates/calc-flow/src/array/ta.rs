//! Finite TA-Lib indicators over borrowed native Float64 columns.
//!
//! The prepared indicators validate parameters once and write their results
//! into same-length array buffers. Lookback positions are represented by null.
//!
//! ```
//! use calc_flow::{Result, array::{ArrayExecutionOptions, NativeArray, ta::Sma}};
//!
//! # fn main() -> Result<()> {
//! let input = NativeArray::from_f64(vec![2.0, 4.0, 6.0], vec![3], None)?;
//! let sma = Sma::new(2, ArrayExecutionOptions::default())?;
//! assert_eq!(sma.run(&input)?.as_arrow().null_count(), 1);
//! # Ok(())
//! # }
//! ```

use std::sync::LazyLock;

use datafusion::arrow::buffer::{BooleanBuffer, Buffer, NullBuffer};
use ta_lib::{Core, MAType, OutRange, RetCode};

use super::{ArrayDType, ArrayExecutionOptions, FloatValues, NativeArray, invalid};
use crate::{CalcFlowError, Result};

mod integer;
mod mavp;
mod stochrsi;
mod supertrend;

pub use integer::{CdlEngulfing, MinMaxIndex, MinMaxIndexOutputs};
pub use mavp::Mavp;
pub use stochrsi::{StochRsi, StochRsiOutputs};
pub use supertrend::{Supertrend, SupertrendOutputs};

static CORE: LazyLock<Core> = LazyLock::new(Core::new);
const MAX_BBANDS_WINDOW_VISITS: usize = 100_000_000;

/// Prepared Balance of Power using TA-Lib's open/high/low/close order.
#[derive(Clone, Copy, Debug)]
pub struct Bop {
    execution: ArrayExecutionOptions,
}

impl Bop {
    /// Prepares a BOP call with checked result limits.
    pub const fn new(execution: ArrayExecutionOptions) -> Self {
        Self { execution }
    }

    /// Computes one Float64 result for each input bar.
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
        let inputs = Input::ohlc(open, high, low, close, len)?;
        preflight(len, 0, 1, &self.execution)?;
        validate_values(&inputs)?;

        let [open, high, low, close] = inputs.map(Input::values);
        let mut values = vec![0.0; len];
        if len != 0 {
            let range = CORE
                .bop(0, len - 1, open, high, low, close, &mut values)
                .map_err(kernel_error)?;
            validate_range(range, 0, len)?;
        }
        NativeArray::from_f64(values, vec![len], None)
    }
}

/// Prepared TA-Lib simple moving average.
#[derive(Clone, Copy, Debug)]
pub struct Sma {
    period: i32,
    lookback: usize,
    execution: ArrayExecutionOptions,
}

impl Sma {
    pub(in crate::array) const fn with_execution(self, execution: ArrayExecutionOptions) -> Self {
        Self { execution, ..self }
    }

    /// Prepares a simple moving average with a period in `1..=100_000`.
    ///
    /// # Errors
    ///
    /// Returns an error when the period is out of range.
    pub fn new(period: i32, execution: ArrayExecutionOptions) -> Result<Self> {
        validate_period(period, 1, 100_000)?;
        let lookback = CORE
            .sma_lookback(period)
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

    /// Computes the moving average with a null prefix of up to `lookback` rows.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid input type, shape, missing or non-finite
    /// values, TA-Lib index overflow, or exceeded limits.
    pub fn run(&self, input: &NativeArray) -> Result<NativeArray> {
        let len = input.element_count();
        let prefix = self.lookback.min(len);
        let input = Input::new("real", input, len)?;
        preflight(len, prefix, 1, &self.execution)?;
        validate_values(&[input])?;

        let mut values = vec![0.0; len];
        if prefix < len {
            let range = CORE
                .sma(
                    0,
                    len - 1,
                    input.values(),
                    self.period,
                    &mut values[prefix..],
                )
                .map_err(kernel_error)?;
            validate_range(range, prefix, len)?;
        }
        NativeArray::from_f64(values, vec![len], validity(len, prefix))
    }
}

/// The three retained outputs of a Bollinger Bands calculation.
#[derive(Debug)]
pub struct BbandsOutputs {
    /// Upper band.
    pub real_upper_band: NativeArray,
    /// Middle band.
    pub real_middle_band: NativeArray,
    /// Lower band.
    pub real_lower_band: NativeArray,
}

impl BbandsOutputs {
    fn from_values(
        [upper, middle, lower]: [Vec<f64>; 3],
        len: usize,
        prefix: usize,
    ) -> Result<Self> {
        let mask = validity(len, prefix);
        Ok(Self {
            real_upper_band: NativeArray::from_f64(upper, vec![len], mask.clone())?,
            real_middle_band: NativeArray::from_f64(middle, vec![len], mask.clone())?,
            real_lower_band: NativeArray::from_f64(lower, vec![len], mask)?,
        })
    }
}

/// Prepared TA-Lib Bollinger Bands with an SMA middle band.
#[derive(Clone, Copy, Debug)]
pub struct Bbands {
    period: i32,
    deviations_up: f64,
    deviations_down: f64,
    lookback: usize,
    execution: ArrayExecutionOptions,
}

impl Bbands {
    pub(in crate::array) const fn with_execution(self, execution: ArrayExecutionOptions) -> Self {
        Self { execution, ..self }
    }

    /// Prepares a moving window with independent band multipliers.
    ///
    /// The period is in `2..=10_000` and multipliers in `[-3e37, 3e37]`.
    ///
    /// # Errors
    ///
    /// Returns an error when the period or a multiplier is outside its range.
    pub fn new(
        period: i32,
        deviations_up: f64,
        deviations_down: f64,
        execution: ArrayExecutionOptions,
    ) -> Result<Self> {
        validate_period(period, 2, 10_000)?;
        validate_deviations("options.nb_dev_up", deviations_up)?;
        validate_deviations("options.nb_dev_dn", deviations_down)?;
        let lookback = CORE
            .bbands_lookback(period, deviations_up, deviations_down, MAType::SMA)
            .map_err(|error| invalid("options", error.to_string()))?;
        Ok(Self {
            period,
            deviations_up,
            deviations_down,
            lookback,
            execution,
        })
    }

    /// Returns the number of positions before the first output.
    pub const fn lookback(&self) -> usize {
        self.lookback
    }

    /// Computes three same-length Float64 outputs with shared validity.
    ///
    /// TA-Lib can rebuild every rolling window when variance falls sharply.
    /// A single call admits up to 100 million possible seed and rebuild value
    /// visits. Numeric output is computed in one call under TA-Lib's recurrence.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid input type, shape, missing or non-finite
    /// values, TA-Lib index overflow, or exceeded allocation or work limits.
    pub fn run(&self, input: &NativeArray) -> Result<BbandsOutputs> {
        let len = input.element_count();
        let prefix = self.lookback.min(len);
        let input = Input::new("real", input, len)?;
        preflight(len, prefix, 3, &self.execution)?;
        preflight_bbands_work(len, prefix)?;
        validate_values(&[input])?;

        let [mut upper, mut middle, mut lower] = std::array::from_fn(|_| vec![0.0; len]);
        if prefix < len {
            let range = CORE
                .bbands(
                    0,
                    len - 1,
                    input.values(),
                    self.period,
                    self.deviations_up,
                    self.deviations_down,
                    MAType::SMA,
                    &mut upper[prefix..],
                    &mut middle[prefix..],
                    &mut lower[prefix..],
                )
                .map_err(kernel_error)?;
            validate_range(range, prefix, len)?;
        }
        BbandsOutputs::from_values([upper, middle, lower], len, prefix)
    }
}

#[derive(Clone, Copy)]
struct Input<'a> {
    role: &'static str,
    view: super::FloatView<'a>,
}

impl<'a> Input<'a> {
    fn ohlc(
        open: &'a NativeArray,
        high: &'a NativeArray,
        low: &'a NativeArray,
        close: &'a NativeArray,
        len: usize,
    ) -> Result<[Self; 4]> {
        Ok([
            Self::new("open", open, len)?,
            Self::new("high", high, len)?,
            Self::new("low", low, len)?,
            Self::new("close", close, len)?,
        ])
    }

    fn new(role: &'static str, array: &'a NativeArray, len: usize) -> Result<Self> {
        if array.shape() != [len] {
            return Err(invalid(
                &format!("inputs.{role}.shape"),
                format!("expected a rank-one column of {len} rows"),
            ));
        }
        if array.dtype() != ArrayDType::Float64 {
            return Err(invalid(&format!("inputs.{role}.dtype"), "expected float64"));
        }
        Ok(Self {
            role,
            view: array.float_view()?,
        })
    }

    fn values(self) -> &'a [f64] {
        let FloatValues::Float64(values) = self.view.values() else {
            unreachable!("TA input type is checked at admission")
        };
        values
    }

    fn first_invalid(self) -> Option<(usize, &'static str)> {
        let values = self.values();
        let first_null = self.view.validity().and_then(|validity| {
            (validity.null_count() != 0)
                .then(|| (0..values.len()).find(|&index| validity.is_null(index)))
                .flatten()
        });
        values[..first_null.unwrap_or(values.len())]
            .iter()
            .position(|value| !value.is_finite())
            .map(|index| (index, "expected a finite value"))
            .or_else(|| first_null.map(|index| (index, "null is not a finite value")))
    }
}

fn validate_values(inputs: &[Input<'_>]) -> Result<()> {
    if let Some((row, message, role)) = inputs
        .iter()
        .filter_map(|input| {
            input
                .first_invalid()
                .map(|(row, message)| (row, message, input.role))
        })
        .min_by_key(|(row, _, _)| *row)
    {
        return Err(invalid(&format!("inputs.{role}[{row}]"), message));
    }
    Ok(())
}

fn validate_period(period: i32, min: i32, max: i32) -> Result<()> {
    validate_period_field("options.time_period", period, min, max)
}

fn validate_period_field(field: &str, period: i32, min: i32, max: i32) -> Result<()> {
    if (min..=max).contains(&period) {
        Ok(())
    } else {
        Err(invalid(
            field,
            format!("expected a period from {min} through {max}"),
        ))
    }
}

fn validate_deviations(field: &str, value: f64) -> Result<()> {
    if (Core::REAL_MIN..=Core::REAL_MAX).contains(&value) {
        Ok(())
    } else {
        Err(invalid(field, "expected a multiplier within [-3e37, 3e37]"))
    }
}

fn preflight(
    len: usize,
    prefix: usize,
    columns: usize,
    execution: &ArrayExecutionOptions,
) -> Result<()> {
    preflight_layout(len, prefix, columns, columns * size_of::<f64>(), execution)
}

fn preflight_layout(
    len: usize,
    prefix: usize,
    columns: usize,
    output_row_bytes: usize,
    execution: &ArrayExecutionOptions,
) -> Result<()> {
    // Only kernels audited to use no scratch heap can use this preflight.
    preflight_allocation(len, prefix, columns, output_row_bytes, execution, 0)
}

fn preflight_with_scratch(
    len: usize,
    prefix: usize,
    columns: usize,
    execution: &ArrayExecutionOptions,
    scratch_bytes: usize,
) -> Result<()> {
    preflight_allocation(
        len,
        prefix,
        columns,
        columns * size_of::<f64>(),
        execution,
        scratch_bytes,
    )
}

fn preflight_allocation(
    len: usize,
    prefix: usize,
    columns: usize,
    output_row_bytes: usize,
    execution: &ArrayExecutionOptions,
    scratch_bytes: usize,
) -> Result<()> {
    if len > Core::INDEX_MAX + 1 {
        return Err(invalid("inputs.length", "exceeds TA-Lib's index range"));
    }
    let count = len.checked_mul(columns).ok_or_else(|| {
        invalid(
            "outputs.output.elements",
            "TA-Lib result element count overflow",
        )
    })?;
    let bitmap_bytes = if prefix == 0 { 0 } else { len.div_ceil(8) };
    let output_bytes = len
        .checked_mul(output_row_bytes)
        .and_then(|values| values.checked_add(columns * size_of::<usize>()))
        .and_then(|values| values.checked_add(bitmap_bytes))
        .ok_or_else(|| invalid("outputs.output.bytes", "TA-Lib result size overflow"))?;
    execution.validate_allocation(count, output_bytes, scratch_bytes)
}

fn preflight_bbands_work(len: usize, prefix: usize) -> Result<()> {
    if len == prefix {
        return Ok(());
    }
    // The first seed reads period - 1 values. Every emitted position can
    // then visit its period-sized window twice, plus once more if the
    // centered variance is still near zero. Count those visits before
    // entering an upstream call that we cannot interrupt in the middle.
    let visits = (len - prefix)
        .checked_mul(3 * (prefix + 1))
        .and_then(|rebuild| rebuild.checked_add(prefix));
    if visits.is_some_and(|work| work <= MAX_BBANDS_WINDOW_VISITS) {
        Ok(())
    } else {
        Err(invalid(
            "options.bbands.work",
            "Bollinger Bands can exceed 100 million seed and rebuild value visits",
        ))
    }
}

fn validity(len: usize, prefix: usize) -> Option<NullBuffer> {
    if prefix == 0 {
        return None;
    }
    let mut bitmap = vec![u8::MAX; len.div_ceil(8)];
    let full_bytes = prefix / 8;
    bitmap[..full_bytes].fill(0);
    let tail = prefix % 8;
    if tail != 0 {
        bitmap[full_bytes] <<= tail;
    }
    Some(NullBuffer::new(BooleanBuffer::new(
        Buffer::from_vec(bitmap),
        0,
        len,
    )))
}

fn kernel_error(error: RetCode) -> CalcFlowError {
    invalid("ta", error.to_string())
}

fn validate_range(range: OutRange, prefix: usize, len: usize) -> Result<()> {
    if (range.beg_idx, range.count) == (prefix, len - prefix) {
        Ok(())
    } else {
        Err(invalid("outputs.range", "unexpected TA-Lib result range"))
    }
}

#[cfg(test)]
mod adaptive_allocation_tests;
#[cfg(test)]
mod tests;
