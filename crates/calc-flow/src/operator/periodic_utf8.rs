//! Verify repeated UTF-8 entity keys directly on sliced Arrow buffers.

use datafusion::arrow::array::{Array, StringArray};

const REPEATED_UTF8_MIN_ROWS: usize = 1_024;
pub(super) const REPEATED_UTF8_MAX_PERIOD: usize = 128;

#[cfg(test)]
thread_local! {
    pub(super) static UTF8_LAG_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Callers validate time and sequence nulls and check record boundaries.
/// Strictly increasing entities break every time tie inside a cycle. Time
/// must advance at each wrap, including the start of a partial final cycle.
pub(super) fn proves_periodic_order(times: &[i64], entities: &StringArray) -> bool {
    debug_assert_eq!(times.len(), entities.len());
    if times.len() < REPEATED_UTF8_MIN_ROWS
        || times[0] != times[1]
        || entities.null_count() != 0
        || entities.value(0) >= entities.value(1)
    {
        return false;
    }
    let Some(period) = ordered_period_candidate(entities) else {
        return false;
    };
    times_follow_cycles(times, period) && keys_repeat(entities, period)
}

// The caller has checked the first pair. Reject a changed final group
// and any remaining out-of-order keys before scanning the whole record.
fn ordered_period_candidate(entities: &StringArray) -> Option<usize> {
    let period = utf8_period_candidate(entities)?;
    let last = entities.len() - 1;
    let ordered = entities.value(last) == entities.value(last % period)
        && (2..period).all(|row| entities.value(row - 1) < entities.value(row));
    ordered.then_some(period)
}

pub(super) fn times_follow_cycles(times: &[i64], period: usize) -> bool {
    let mut previous = None;
    for tick in times.chunks(period) {
        if previous.is_some_and(|last| last >= tick[0]) || !tick.is_sorted() {
            return false;
        }
        previous = tick.last().copied();
    }
    true
}

// Scan the string payload only after the keys, times and offsets pass.
fn keys_repeat(entities: &StringArray, period: usize) -> bool {
    let offsets = entities.value_offsets();
    let displacement = offsets[period] - offsets[0];
    utf8_offset_lag_matches(offsets, period, displacement)
        && utf8_byte_lag_matches(entities, displacement) == Some(true)
}

pub(super) fn utf8_period_candidate(entities: &StringArray) -> Option<usize> {
    if entities.len() < REPEATED_UTF8_MIN_ROWS || entities.null_count() != 0 {
        return None;
    }
    let first = entities.value(0);
    (1..=REPEATED_UTF8_MAX_PERIOD).find(|&row| entities.value(row) == first)
}

pub(super) fn repeated_utf8_period(entities: &StringArray) -> Option<usize> {
    let period = utf8_period_candidate(entities)?;
    let offsets = entities.value_offsets();
    let displacement = offsets[period] - offsets[0];
    let repeated = utf8_byte_lag_matches(entities, displacement)?
        && utf8_offset_lag_matches(offsets, period, displacement);
    repeated.then_some(period)
}

/// Verifies that a cycle-aligned slice `row_range` repeats the exact byte and
/// offset template of `entities[0..period]` without scanning outside the slice.
pub(super) fn verify_utf8_period_slice(
    entities: &StringArray,
    period: usize,
    displacement: i32,
    row_range: std::ops::Range<usize>,
) -> bool {
    let Some(lag) = usize::try_from(displacement).ok().filter(|&lag| lag != 0) else {
        return false;
    };
    if row_range.is_empty()
        || !row_range.start.is_multiple_of(period)
        || !row_range.end.is_multiple_of(period)
        || row_range.end > entities.len()
    {
        return false;
    }
    let offsets = entities.value_offsets();
    if !slice_offsets_match(offsets, period, displacement, &row_range) {
        return false;
    }
    slice_bytes_match(entities, offsets, lag, &row_range)
}

fn slice_offsets_match(
    offsets: &[i32],
    period: usize,
    displacement: i32,
    row_range: &std::ops::Range<usize>,
) -> bool {
    let base = offsets[0];
    let start_offset = offsets[row_range.start];
    let expected_shift = i64::try_from(row_range.start / period)
        .ok()
        .and_then(|cycles| cycles.checked_mul(i64::from(displacement)));
    if expected_shift != Some(i64::from(start_offset) - i64::from(base)) {
        return false;
    }
    let first_cycle_ok =
        (0..=period).all(|i| offsets[row_range.start + i] - start_offset == offsets[i] - base);
    first_cycle_ok
        && utf8_offset_lag_matches(
            &offsets[row_range.start..=row_range.end],
            period,
            displacement,
        )
}

fn slice_bytes_match(
    entities: &StringArray,
    offsets: &[i32],
    lag: usize,
    row_range: &std::ops::Range<usize>,
) -> bool {
    let (Ok(base_start), Ok(slice_start), Ok(slice_end)) = (
        usize::try_from(offsets[0]),
        usize::try_from(offsets[row_range.start]),
        usize::try_from(offsets[row_range.end]),
    ) else {
        return false;
    };
    let bytes = entities.value_data();
    let (Some(template), Some(slice)) = (
        bytes.get(base_start..base_start.saturating_add(lag)),
        bytes.get(slice_start..slice_end),
    ) else {
        return false;
    };
    let Some(prefix) = slice.len().checked_sub(lag) else {
        return false;
    };
    slice.get(..lag) == Some(template) && slice[lag..] == slice[..prefix]
}

fn utf8_offset_lag_matches(offsets: &[i32], period: usize, displacement: i32) -> bool {
    // Check a fixed block without a branch per offset, but stop at the first
    // bad block. The suffix includes the end offset of a partial cycle.
    const BLOCK: usize = 32;
    let (earlier, left) = offsets[..offsets.len() - period].as_chunks::<BLOCK>();
    let (later, right) = offsets[period..].as_chunks::<BLOCK>();
    for (a, b) in earlier.iter().zip(later) {
        // Any unequal displacement leaves at least one bit set in the block.
        let mut difference = 0;
        for i in 0..BLOCK {
            difference |= (b[i] - a[i]) ^ displacement;
        }
        if difference != 0 {
            return false;
        }
    }
    left.iter().zip(right).all(|(&a, &b)| b - a == displacement)
}

fn utf8_byte_lag_matches(entities: &StringArray, displacement: i32) -> Option<bool> {
    #[cfg(test)]
    UTF8_LAG_CHECKS.set(UTF8_LAG_CHECKS.get() + 1);
    let lag = usize::try_from(displacement).ok().filter(|&lag| lag != 0)?;
    let offsets = entities.value_offsets();
    let start = usize::try_from(offsets[0]).ok()?;
    let end = usize::try_from(offsets[entities.len()]).ok()?;
    let bytes = entities.value_data().get(start..end)?;
    let prefix = bytes.len().checked_sub(lag)?;
    // Equality at the lag proves every cycle, including the trailing prefix.
    Some(bytes[lag..] == bytes[..prefix])
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::StringArray;

    use super::{utf8_offset_lag_matches, utf8_period_candidate, verify_utf8_period_slice};

    #[test]
    fn periodic_offsets_check_every_block_position_and_tail() {
        // Nonzero start, two complete comparison blocks and a short tail.
        let mut offsets = (1..=75).map(|i| i * 3).collect::<Vec<_>>();
        assert!(utf8_offset_lag_matches(&offsets, 4, 12));
        for index in 0..offsets.len() {
            offsets[index] += 1;
            assert!(!utf8_offset_lag_matches(&offsets, 4, 12), "offset {index}");
            offsets[index] -= 1;
        }
    }

    #[test]
    fn verify_utf8_period_slice_catches_mid_slice_byte_and_offset_mismatches() {
        let base = ["aa", "bbb", "c", "dddd"];
        let rows = 1_024;
        let valid = StringArray::from_iter_values(base.into_iter().cycle().take(rows));
        let period = utf8_period_candidate(&valid).unwrap();
        let disp = valid.value_offsets()[period] - valid.value_offsets()[0];
        assert!(verify_utf8_period_slice(&valid, period, disp, 0..512));
        assert!(verify_utf8_period_slice(&valid, period, disp, 512..1_024));
        assert!(!verify_utf8_period_slice(&valid, period, disp, 1..512));

        let mut bad_byte: Vec<&str> = base.into_iter().cycle().take(rows).collect();
        bad_byte[700] = "zz";
        let arr_byte = StringArray::from_iter_values(bad_byte);
        assert!(!verify_utf8_period_slice(
            &arr_byte,
            period,
            disp,
            512..1_024
        ));

        let mut bad_offset: Vec<&str> = base.into_iter().cycle().take(rows).collect();
        bad_offset[512] = "aab";
        bad_offset[513] = "bb";
        let arr_off = StringArray::from_iter_values(bad_offset);
        assert!(!verify_utf8_period_slice(
            &arr_off,
            period,
            disp,
            512..1_024
        ));
    }
}
