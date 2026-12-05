use super::{
    Reader, RestoreLimits, RollingMeanOptions, RollingMeanState, SequenceState, mismatch, word,
};
use crate::{
    Result,
    accumulate::NumericAccumulatorLayout7,
    array::{control, rolling_mean::MeanKernel, rolling_mean_math::FloatSummary},
};

const HEADER_BYTES: usize = 140;
const SLOT_BYTES: usize = 9;
pub(super) const ENCODE_CADENCE_SCRATCH: usize =
    size_of::<NumericAccumulatorLayout7>() + size_of::<u64>();

const fn header(cadence: bool) -> usize {
    if cadence {
        HEADER_BYTES + 12
    } else {
        HEADER_BYTES
    }
}

pub(super) fn encoded_bytes(len: usize, cadence: bool) -> Result<usize> {
    encoded_window_bytes(header(cadence), len)
}

pub(super) fn encoded_window_bytes(header: usize, len: usize) -> Result<usize> {
    len.checked_mul(SLOT_BYTES)
        .and_then(|bytes| bytes.checked_add(header))
        .ok_or_else(|| mismatch("bytes", "encoded history length overflowed usize"))
}

pub(super) fn encoded_requirements(
    options: RollingMeanOptions,
    length: usize,
    cadence: bool,
) -> Result<(usize, usize)> {
    let len = encoded_history_len(header(cadence), length)?;
    validate_window_len(len, options.window())?;
    let charge = super::super::history_charge(len)
        .map_err(|_| mismatch("history_length", "state charge overflowed usize"))?;
    Ok((charge, scratch_bytes(cadence)))
}

pub(super) fn encoded_history_len(header: usize, length: usize) -> Result<usize> {
    let bytes = length
        .checked_sub(header)
        .ok_or_else(|| mismatch("encoded_bytes", "window state is shorter than its header"))?;
    if !bytes.is_multiple_of(SLOT_BYTES) {
        return Err(mismatch(
            "encoded_bytes",
            "window history has a partial encoded slot",
        ));
    }
    Ok(bytes / SLOT_BYTES)
}
pub(super) fn validate_window_len(len: usize, window: u64) -> Result<()> {
    let len = u64::try_from(len).map_err(|_| mismatch("history_length", "exceeds u64"))?;
    if len > window {
        return Err(mismatch(
            "history_length",
            "encoded history exceeds configured window",
        ));
    }
    Ok(())
}

pub(super) fn write(
    state: &RollingMeanState,
    bytes: &mut Vec<u8>,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    write_summary(state.kernel.summary(), bytes);
    if state.checkpoint_cadence {
        let parts = state.kernel.summary().layout7();
        bytes.extend_from_slice(&parts.since_rebuild.to_le_bytes());
        word(bytes, parts.n_prev);
    }
    write_history(&state.kernel, bytes, check)
}

pub(super) fn write_history(
    kernel: &MeanKernel,
    bytes: &mut Vec<u8>,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    let len = u64::try_from(kernel.history_len())
        .map_err(|_| mismatch("history_length", "exceeds u64"))?;
    word(bytes, len);
    for (index, value) in kernel.history().enumerate() {
        control::checkpoint(index, check)?;
        bytes.push(u8::from(value.is_some()));
        word(bytes, value.map_or(0, f64::to_bits));
    }
    Ok(())
}

fn write_summary(summary: &FloatSummary, bytes: &mut Vec<u8>) {
    let (sum, error) = summary.raw_sum_parts();
    word(bytes, summary.valid_count);
    word(bytes, sum.to_bits());
    word(bytes, error.to_bits());
    word(bytes, summary.finite_count);
    word(bytes, summary.nan_count);
    word(bytes, summary.pos_inf);
    word(bytes, summary.neg_inf);
}

fn read_summary(reader: &mut Reader<'_>) -> Result<FloatSummary> {
    let valid_count = reader.u64()?;
    let sum = f64::from_bits(reader.u64()?);
    let error = f64::from_bits(reader.u64()?);
    let finite_count = reader.u64()?;
    let (nan_count, pos_inf, neg_inf) = read_counts(reader)?;
    let mut summary = FloatSummary::mean_only();
    summary.restore_mean_parts(
        valid_count,
        finite_count,
        nan_count,
        pos_inf,
        neg_inf,
        (sum, error),
    );
    Ok(summary)
}

fn read_counts(reader: &mut Reader<'_>) -> Result<(u64, u64, u64)> {
    Ok((reader.u64()?, reader.u64()?, reader.u64()?))
}

pub(super) fn history_len(
    reader: &mut Reader<'_>,
    header: usize,
    positions: u64,
    window: u64,
) -> Result<usize> {
    let len = reader.u64()?;
    if len != positions.min(window) {
        return Err(mismatch(
            "history_length",
            "does not match processed positions and window",
        ));
    }
    let len =
        usize::try_from(len).map_err(|_| mismatch("history_length", "exceeds local usize"))?;
    if encoded_window_bytes(header, len)? != reader.bytes.len() {
        return Err(mismatch(
            "bytes",
            "history length does not match exact segment size",
        ));
    }
    Ok(len)
}

#[derive(Default)]
struct Counts {
    present: u64,
    positive: u64,
    negative: u64,
}

impl Counts {
    fn observe(&mut self, value: Option<f64>) -> Result<()> {
        let Some(value) = value else { return Ok(()) };
        increment(&mut self.present)?;
        if value.is_infinite() {
            let count = if value.is_sign_positive() {
                &mut self.positive
            } else {
                &mut self.negative
            };
            increment(count)?;
        }
        Ok(())
    }

    fn validate(&self, summary: &FloatSummary) -> Result<()> {
        let finite = self.present.saturating_sub(self.positive + self.negative);
        if (self.present, self.positive, self.negative, finite)
            != (
                summary.valid_count,
                summary.pos_inf,
                summary.neg_inf,
                summary.finite_count,
            )
            || summary.nan_count != 0
        {
            return Err(mismatch(
                "counts",
                "summary counts do not match normalized history",
            ));
        }
        Ok(())
    }
}

fn increment(count: &mut u64) -> Result<()> {
    *count = count
        .checked_add(1)
        .ok_or_else(|| mismatch("counts", "history count overflowed u64"))?;
    Ok(())
}

fn sample(reader: &mut Reader<'_>) -> Result<Option<f64>> {
    let tag = reader.take::<1>()?[0];
    let bits = reader.u64()?;
    match tag {
        0 => missing(bits),
        1 => present(bits),
        _ => Err(mismatch("history.tag", "requires missing or present")),
    }
}

fn missing(bits: u64) -> Result<Option<f64>> {
    if bits != 0 {
        return Err(mismatch(
            "history.value",
            "missing position requires zero bits",
        ));
    }
    Ok(None)
}

fn present(bits: u64) -> Result<Option<f64>> {
    let value = f64::from_bits(bits);
    if value.is_nan() {
        return Err(mismatch(
            "history.value",
            "present history cannot contain NaN",
        ));
    }
    Ok(Some(value))
}

pub(super) fn inspect(
    mut reader: Reader<'_>,
    len: usize,
    summary: &FloatSummary,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    let mut counts = Counts::default();
    for index in 0..len {
        control::checkpoint(index, check)?;
        counts.observe(sample(&mut reader)?)?;
    }
    counts.validate(summary)
}

const fn scratch_bytes(cadence: bool) -> usize {
    size_of::<FloatSummary>()
        + size_of::<Counts>()
        + size_of::<u64>()
        + if cadence {
            size_of::<NumericAccumulatorLayout7>()
        } else {
            0
        }
}

pub(super) fn read(
    options: RollingMeanOptions,
    positions: u64,
    mut reader: Reader<'_>,
    limits: &RestoreLimits<'_>,
    cadence: bool,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<SequenceState> {
    let (charge, scratch) = encoded_requirements(options, reader.bytes.len(), cadence)?;
    limits.candidate(charge, scratch)?;
    let mut summary = read_summary(&mut reader)?;
    if cadence {
        let mut parts = summary.layout7();
        read_cadence(&mut reader, &mut parts, options.window(), positions)?;
        summary = FloatSummary::from_layout7(parts);
    }
    let len = history_len(&mut reader, header(cadence), positions, options.window())?;
    inspect(reader, len, &summary, check)?;
    let admit = |capacity| {
        let actual = super::super::history_charge(capacity)
            .map_err(|_| mismatch("history_length", "state charge overflowed usize"))?;
        limits.candidate(actual, scratch)
    };
    let values = history(&mut reader, len, admit, check)?;
    let bytes = super::super::history_charge(values.capacity())
        .map_err(|_| mismatch("history_length", "state charge overflowed usize"))?;
    Ok(SequenceState::Mean(RollingMeanState {
        options,
        limits: limits.state,
        bytes,
        kernel: MeanKernel::from_parts(values, summary, positions),
        checkpoint_cadence: cadence,
    }))
}

fn read_cadence(
    reader: &mut Reader<'_>,
    parts: &mut NumericAccumulatorLayout7,
    window: u64,
    positions: u64,
) -> Result<()> {
    parts.since_rebuild = u32::from_le_bytes(reader.take()?);
    parts.n_prev = reader.u64()?;
    validate_cadence(parts, window, positions, "mean.cadence")
}

pub(super) fn validate_cadence(
    parts: &NumericAccumulatorLayout7,
    window: u64,
    positions: u64,
    field: &str,
) -> Result<()> {
    let cadence = u64::from(parts.since_rebuild);
    if cadence > positions
        || cadence >= window.max(64)
        || (parts.n_prev != 64 && !(1..=window.min(positions)).contains(&parts.n_prev))
    {
        return Err(mismatch(field, "inconsistent rebuild counters"));
    }
    Ok(())
}

pub(super) fn history(
    reader: &mut Reader<'_>,
    len: usize,
    admit: impl FnOnce(usize) -> Result<()>,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<Option<f64>>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|error| mismatch("history", &error.to_string()))?;
    admit(values.capacity())?;
    for index in 0..len {
        control::checkpoint(index, check)?;
        values.push(sample(reader)?);
    }
    Ok(values)
}
