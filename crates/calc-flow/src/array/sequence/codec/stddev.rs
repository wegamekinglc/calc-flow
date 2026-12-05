use super::{
    Reader, RestoreLimits, RollingStdOptions, RollingStdState, SequenceState, mean, mismatch, word,
};
use crate::{
    Result,
    accumulate::{NumericAccumulator, NumericAccumulatorLayout7},
    array::{rolling_mean::MeanKernel, sequence::stddev::state_charge},
};

const HEADER: usize = 169;
const SCRATCH: usize =
    size_of::<NumericAccumulator>() + size_of::<NumericAccumulatorLayout7>() + 32;
pub(super) const ENCODE_SCRATCH: usize = size_of::<NumericAccumulatorLayout7>() + size_of::<u64>();

pub(super) fn document(options: RollingStdOptions) -> serde_json::Value {
    serde_json::json!({
        "function": "rolling_std", "window": options.window(),
        "min_periods": options.min_periods(), "ddof": options.ddof()
    })
}

pub(super) fn encoded_bytes(len: usize) -> Result<usize> {
    mean::encoded_window_bytes(HEADER, len)
}

pub(super) fn requirements(options: RollingStdOptions, length: usize) -> Result<(usize, usize)> {
    let len = mean::encoded_history_len(HEADER, length)?;
    mean::validate_window_len(len, options.window())?;
    Ok((charge(len)?, SCRATCH))
}

fn charge(capacity: usize) -> Result<usize> {
    state_charge(capacity).map_err(|_| mismatch("history_length", "state charge overflowed usize"))
}

pub(super) fn write(
    state: &RollingStdState,
    bytes: &mut Vec<u8>,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    let parts = state.kernel.summary().layout7();
    for count in [
        parts.valid_count,
        parts.finite_count,
        parts.pos_inf,
        parts.neg_inf,
    ] {
        word(bytes, count);
    }
    bytes.push(u8::from(parts.shift.is_some()));
    word(bytes, parts.shift.map_or(0, f64::to_bits));
    for value in [
        parts.offsets_value,
        parts.offsets_error,
        parts.squares_value,
        parts.squares_error,
    ] {
        word(bytes, value.to_bits());
    }
    bytes.extend_from_slice(&parts.since_rebuild.to_le_bytes());
    word(bytes, parts.n_prev);
    mean::write_history(&state.kernel, bytes, check)
}

pub(super) fn read(
    options: RollingStdOptions,
    positions: u64,
    mut reader: Reader<'_>,
    limits: &RestoreLimits<'_>,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<SequenceState> {
    let (retained, scratch) = requirements(options, reader.bytes.len())?;
    limits.candidate(retained, scratch)?;
    let parts = read_parts(&mut reader)?;
    let len = mean::history_len(&mut reader, HEADER, positions, options.window())?;
    validate_parts(&parts, options.window(), positions)?;
    let summary = NumericAccumulator::from_layout7(parts);
    mean::inspect(reader, len, &summary, check)?;
    let values = mean::history(
        &mut reader,
        len,
        |capacity| limits.candidate(charge(capacity)?, SCRATCH),
        check,
    )?;
    Ok(SequenceState::Std(RollingStdState {
        options,
        limits: limits.state,
        bytes: charge(values.capacity())?,
        kernel: MeanKernel::from_parts(values, summary, positions),
    }))
}

fn read_parts(reader: &mut Reader<'_>) -> Result<NumericAccumulatorLayout7> {
    Ok(NumericAccumulatorLayout7 {
        valid_count: reader.u64()?,
        finite_count: reader.u64()?,
        nan_count: 0,
        pos_inf: reader.u64()?,
        neg_inf: reader.u64()?,
        sum_value: 0.0,
        sum_error: 0.0,
        sum_enabled: false,
        shift: read_shift(reader)?,
        offsets_value: f64::from_bits(reader.u64()?),
        offsets_error: f64::from_bits(reader.u64()?),
        squares_value: f64::from_bits(reader.u64()?),
        squares_error: f64::from_bits(reader.u64()?),
        dispersion_enabled: true,
        since_rebuild: u32::from_le_bytes(reader.take()?),
        n_prev: reader.u64()?,
    })
}

fn read_shift(reader: &mut Reader<'_>) -> Result<Option<f64>> {
    let tag = reader.take::<1>()?[0];
    let bits = reader.u64()?;
    let value = f64::from_bits(bits);
    match tag {
        0 if bits == 0 => Ok(None),
        1 if value.is_finite() => Ok(Some(value)),
        _ => Err(mismatch(
            "dispersion.shift",
            "requires an absent or finite shift",
        )),
    }
}

fn validate_parts(parts: &NumericAccumulatorLayout7, window: u64, positions: u64) -> Result<()> {
    mean::validate_cadence(parts, window, positions, "dispersion.cadence")?;
    if parts.finite_count == 0 {
        if parts.shift.is_some()
            || [
                parts.offsets_value,
                parts.offsets_error,
                parts.squares_value,
                parts.squares_error,
            ]
            .into_iter()
            .any(|value| value.to_bits() != 0)
        {
            return Err(mismatch(
                "dispersion",
                "an empty finite window must have reset moments",
            ));
        }
    } else if parts.shift.is_none() {
        return Err(mismatch(
            "dispersion.shift",
            "finite samples require a shift",
        ));
    }
    Ok(())
}
