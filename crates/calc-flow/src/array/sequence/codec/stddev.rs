use super::{
    Reader, RestoreLimits, RollingStdOptions, RollingStdState, SequenceState, mean, mismatch, word,
};
use crate::{
    Result,
    accumulate::{NumericAccumulator, NumericAccumulatorLayout7},
    array::{
        rolling_mean::MeanKernel,
        sequence::stddev::{FiniteRuns, state_charge},
    },
};

const HEADER: usize = 169;
const SCRATCH: usize = size_of::<NumericAccumulator>()
    + size_of::<NumericAccumulatorLayout7>()
    + size_of::<FiniteRuns>()
    + 32;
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
    let (summary, len) = read_history_header(&mut reader, positions, options, limits)?;
    mean::inspect(reader, len, &summary, check)?;
    let values = mean::history(
        &mut reader,
        len,
        |capacity| limits.candidate(charge(capacity)?, SCRATCH),
        check,
    )?;
    let bytes = charge(values.capacity())?;
    RollingStdState::restore(
        options,
        limits.state,
        MeanKernel::from_parts(values, summary, positions),
        bytes,
        check,
    )
    .map(SequenceState::Std)
}

fn read_history_header(
    reader: &mut Reader<'_>,
    positions: u64,
    options: RollingStdOptions,
    limits: &RestoreLimits<'_>,
) -> Result<(NumericAccumulator, usize)> {
    let (retained, scratch) = requirements(options, reader.bytes.len())?;
    limits.candidate(retained, scratch)?;
    let parts = read_parts(reader)?;
    let window = options.window();
    let len = mean::history_len(reader, HEADER, positions, window)?;
    validate_parts(&parts, window, positions)?;
    Ok((NumericAccumulator::from_layout7(parts), len))
}

fn read_parts(reader: &mut Reader<'_>) -> Result<NumericAccumulatorLayout7> {
    let [valid_count, finite_count, pos_inf, neg_inf] = read_four_words(reader)?;
    let shift = read_shift(reader)?;
    let [offsets_value, offsets_error, squares_value, squares_error] =
        read_four_words(reader)?.map(f64::from_bits);
    Ok(NumericAccumulatorLayout7 {
        valid_count,
        finite_count,
        nan_count: 0,
        pos_inf,
        neg_inf,
        sum_value: 0.0,
        sum_error: 0.0,
        sum_enabled: false,
        shift,
        offsets_value,
        offsets_error,
        squares_value,
        squares_error,
        dispersion_enabled: true,
        since_rebuild: u32::from_le_bytes(reader.take()?),
        n_prev: reader.u64()?,
    })
}

fn read_four_words(reader: &mut Reader<'_>) -> Result<[u64; 4]> {
    Ok([reader.u64()?, reader.u64()?, reader.u64()?, reader.u64()?])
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
