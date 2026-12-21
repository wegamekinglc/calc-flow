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

fn utf8_period_candidate(entities: &StringArray) -> Option<usize> {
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
    use super::utf8_offset_lag_matches;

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
}
