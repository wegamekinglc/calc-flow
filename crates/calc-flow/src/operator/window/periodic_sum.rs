//! Resolve one verified cycle of UTF-8 keys per record. Every open window
//! must contain whole cycles so each accumulator sees its original input
//! order, including when the first window continues from an earlier batch.

use super::{
    AccumulatorRow, AccumulatorValue, AggregateFunction, Arc, Array, BatchScratch, CompensatedSum,
    EventTime, InputBatchUpdate, RecordColumns, Result, ScalarValue, StringArray, TypedValues,
    WindowAggregateOperator, WindowGeometry, WindowInputContext, WindowKey, entry_bytes_of_parts,
    latest_window_start, logical_length,
    partitioned::{UTF8_TILE_ROWS as TILE, Utf8Tiles},
    plan_assignments,
};

const BLOCK: usize = TILE * 8;

fn add_cycles(
    sums: &mut [CompensatedSum],
    prices: &[f64],
    context: &WindowInputContext<'_>,
) -> Result<()> {
    // The cycle divides BLOCK, including for a long single window.
    for block in prices.chunks(BLOCK) {
        context.check_cancelled()?;
        for cycle in block.chunks_exact(sums.len()) {
            for (sum, &value) in sums.iter_mut().zip(cycle) {
                sum.add(value);
            }
        }
    }
    Ok(())
}

/// Infer a possible cycle from the first full tile and check any short
/// suffix by value. The tile layout guarantees non-null keys and two tiles.
fn cycle_width(keys: &StringArray) -> Option<usize> {
    let width = (1..=TILE).find(|&i| keys.value(i) == keys.value(0))?;
    if !TILE.is_multiple_of(width) || !keys.len().is_multiple_of(width) {
        return None;
    }
    let complete = keys.len() / TILE * TILE;
    (width..TILE)
        .chain(complete..keys.len())
        .all(|i| keys.value(i) == keys.value(i % width))
        .then_some(width)
}

/// Verify both the bytes and relative offsets of every remaining full tile.
fn period(
    keys: &StringArray,
    times: &[i64],
    layout: &Utf8Tiles<'_>,
    context: &WindowInputContext<'_>,
) -> Result<Option<usize>> {
    let Some(width) = cycle_width(keys) else {
        return Ok(None);
    };
    let complete = keys.len() / TILE * TILE;
    for start in (TILE..complete).step_by(TILE) {
        context.check_cancelled()?;
        if !layout.matches(start) {
            return Ok(None);
        }
    }
    Ok(ordered_times(times, context)?.then_some(width))
}

fn ordered_times(times: &[i64], context: &WindowInputContext<'_>) -> Result<bool> {
    // Include the preceding timestamp when checking each block boundary.
    for start in (0..times.len()).step_by(BLOCK) {
        context.check_cancelled()?;
        if !times[start.saturating_sub(1)..(start + BLOCK).min(times.len())].is_sorted() {
            return Ok(false);
        }
    }
    Ok(true)
}

struct Group {
    slot: usize,
    key: Arc<[u8]>,
    values: Arc<[Option<ScalarValue>]>,
    bytes: u64,
}

struct SumRun {
    window: (EventTime, EventTime),
    rows: usize,
}

impl WindowAggregateOperator {
    fn sum_inputs<'a>(
        &self,
        columns: &RecordColumns<'a>,
    ) -> Option<(&'a StringArray, &'a super::Float64Array)> {
        let [(operand, _)] = columns.aggregates.as_slice() else {
            return None;
        };
        let TypedValues::Utf8(keys) = columns.groups[0].0.values else {
            return None;
        };
        let TypedValues::Float64(prices) = operand.values else {
            return None;
        };
        (matches!(self.spec.geometry, WindowGeometry::Tumbling { .. })
            && self.spec.aggregates[0].function == AggregateFunction::Sum
            && prices.null_count() == 0)
            .then_some((keys, prices))
    }

    /// Build a private candidate before allocating the general row/slot pairs.
    /// A mismatch or budget limit leaves the ordinary resolver untouched.
    pub(super) fn periodic_sum(
        &self,
        columns: &RecordColumns<'_>,
        layout: &Utf8Tiles<'_>,
        context: &WindowInputContext<'_>,
    ) -> Result<Option<InputBatchUpdate>> {
        let Some((keys, prices)) = self.sum_inputs(columns) else {
            return Ok(None);
        };
        let times = columns.event_time.values;
        let Some(width) = period(keys, times, layout, context)? else {
            return Ok(None);
        };
        let mut scratch = self.new_scratch();
        let mut groups = Vec::with_capacity(width);
        for slot in 0..width {
            if scratch.intern_group(columns, slot, context.operator_id(), &self.spec.group_by)?
                != slot
            {
                return Ok(None);
            }
            let key = Arc::clone(&scratch.group_keys[slot]);
            let values: Arc<[Option<ScalarValue>]> =
                Arc::from([columns.groups[0].0.scalar_at(slot)]);
            let bytes = entry_bytes_of_parts(logical_length(key.len()), &values, 1, 0);
            groups.push(Group {
                slot,
                key,
                values,
                bytes,
            });
        }
        // Key order for state and creation flags, input order for sums.
        groups.sort_unstable_by(|a, b| a.key.cmp(&b.key));
        self.sum_runs(columns, prices.values(), &groups, scratch, context)
    }

    fn seed_sums(
        &self,
        (start, end): (EventTime, EventTime),
        groups: &[Group],
        scratch: &mut BatchScratch<'_>,
        sums: &mut [CompensatedSum],
        created: &mut Vec<bool>,
    ) -> bool {
        let live = &self.state.accumulators;
        let overlap = live
            .last_key_value()
            .is_some_and(|(key, _)| key.start >= start);
        for group in groups {
            let key = WindowKey {
                start,
                end,
                stable_group_key: Arc::clone(&group.key),
            };
            let existing = if overlap { live.get(&key) } else { None };
            let seed = if let Some(entry) = existing {
                let [AccumulatorValue::FloatSum(sum)] = entry.aggregates.as_slice() else {
                    return false;
                };
                *sum
            } else {
                scratch.usage.rows = scratch.usage.rows.saturating_add(1);
                scratch.usage.bytes = scratch.usage.bytes.saturating_add(group.bytes);
                if !self
                    .state_budget
                    .allows(scratch.usage.rows, scratch.usage.bytes)
                {
                    return false;
                }
                None
            };
            sums[group.slot] = seed.unwrap_or_else(|| CompensatedSum::new(0.0));
            created.push(existing.is_none());
            scratch.entries.push((
                key,
                AccumulatorRow {
                    group_values: Arc::clone(&group.values),
                    aggregates: Vec::new(),
                },
            ));
        }
        true
    }

    /// Sorted microsecond timestamps make the first open window a
    /// contiguous prefix. Late rows return to the ordinary resolver.
    fn next_sum_run(
        &self,
        columns: &RecordColumns<'_>,
        pos: usize,
        width: usize,
        context: &WindowInputContext<'_>,
        scratch: &mut BatchScratch<'_>,
    ) -> Result<Option<SumRun>> {
        let id = context.operator_id();
        let times = columns.event_time.values;
        let geometry = self.compiled.geometry;
        context.check_cancelled()?;
        let first = columns
            .event_time
            .normalize(times[pos], id, &self.spec.event_time_column)?;
        let latest = latest_window_start(first, geometry, &mut scratch.assignment_cache);
        plan_assignments(
            &mut scratch.assignment_plan,
            latest,
            geometry,
            context.input_watermark(),
            id,
        )?;
        let &[(start, end)] = scratch.assignment_plan.open.as_slice() else {
            return Ok(None);
        };
        let count = times[pos..].partition_point(|&time| time < end.as_micros());
        if count == 0 || !count.is_multiple_of(width) {
            return Ok(None);
        }
        Ok(Some(SumRun {
            window: (start, end),
            rows: count,
        }))
    }

    fn sum_runs(
        &self,
        columns: &RecordColumns<'_>,
        prices: &[f64],
        groups: &[Group],
        mut scratch: BatchScratch<'_>,
        context: &WindowInputContext<'_>,
    ) -> Result<Option<InputBatchUpdate>> {
        let width = groups.len();
        let mut sums = vec![CompensatedSum::new(0.0); width];
        let mut created = Vec::new();
        let mut pos = 0;
        while pos < prices.len() {
            let Some(run) = self.next_sum_run(columns, pos, width, context, &mut scratch)? else {
                return Ok(None);
            };
            let offset = scratch.entries.len();
            if !self.seed_sums(run.window, groups, &mut scratch, &mut sums, &mut created) {
                return Ok(None);
            }
            add_cycles(&mut sums, &prices[pos..pos + run.rows], context)?;
            for ((_, row), group) in scratch.entries[offset..].iter_mut().zip(groups) {
                row.aggregates = vec![AccumulatorValue::FloatSum(Some(sums[group.slot]))];
            }
            pos += run.rows;
        }
        debug_assert!(scratch.entries.windows(2).all(|w| w[0].0 < w[1].0));
        Ok(Some(InputBatchUpdate {
            accumulators: scratch.entries.into_iter().collect(),
            created,
            usage: scratch.usage,
            metrics: scratch.metrics.into_delta(),
        }))
    }
}
