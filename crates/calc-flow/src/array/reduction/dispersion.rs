use crate::{
    Result,
    accumulate::DispersionFamily,
    array::{control, invalid},
};

use super::{Reduction, exact::ExactSum};

pub(in crate::array) const SCRATCH_BYTES: usize =
    ExactSum::scratch_bytes() + size_of::<DispersionFamily>();

pub(in crate::array) fn collect(
    values: impl Iterator<Item = Option<f64>> + Clone,
    skip_nulls: bool,
    operation: Reduction,
    work: &mut usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Option<f64>> {
    let ddof = usize::from(operation.ddof().expect("selected dispersion reduction"));
    let Some((summary, minimum, maximum)) = summarize(values.clone(), skip_nulls, work, check)?
    else {
        return Ok(None);
    };
    if summary.count() <= ddof {
        return Ok(None);
    }
    let mean = summary.mean().expect("checked positive count");
    if !mean.is_finite() {
        return Ok(Some(f64::from_bits(0x7ff8_0000_0000_0000)));
    }

    // Scale the centered observations before squaring to avoid premature
    // underflow and overflow, including when standard deviation is representable
    // but variance is not. Divide before subtracting only if needed.
    let radius = (mean - minimum).max(maximum - mean);
    if radius == 0.0 {
        return Ok(Some(0.0));
    }
    let scale = if radius.is_finite() {
        radius
    } else {
        minimum.abs().max(maximum.abs())
    };
    let mut centered = DispersionFamily::centered();
    for value in values {
        control::step(work, check)?;
        if let Some(value) = value {
            let offset = value - mean;
            centered.add(if offset.is_finite() {
                offset / scale
            } else {
                value / scale - mean / scale
            });
        }
    }
    let count = u64::try_from(summary.count())
        .map_err(|_| invalid("input.elements", "valid element count overflowed u64"))?;
    #[expect(clippy::cast_precision_loss, reason = "dispersion returns Float64")]
    let divisor = (summary.count() - ddof) as f64;
    let moment = centered.moment(count) / divisor;
    Ok(Some(if matches!(operation, Reduction::Stddev { .. }) {
        scale * moment.sqrt()
    } else {
        (scale * moment) * scale
    }))
}

fn summarize(
    values: impl Iterator<Item = Option<f64>>,
    skip_nulls: bool,
    work: &mut usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Option<(ExactSum, f64, f64)>> {
    let mut total = ExactSum::new();
    let mut minimum = f64::INFINITY;
    let mut maximum = f64::NEG_INFINITY;
    for value in values {
        control::step(work, check)?;
        if let Some(value) = value {
            total
                .push(value)
                .map_err(|_| invalid("input.elements", "valid element count overflowed usize"))?;
            minimum = minimum.min(value);
            maximum = maximum.max(value);
        } else if !skip_nulls {
            return Ok(None);
        }
    }
    Ok(Some((total, minimum, maximum)))
}
