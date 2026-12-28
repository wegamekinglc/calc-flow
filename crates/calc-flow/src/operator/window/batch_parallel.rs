//! Key- and window-partitioned parallel execution for finite batch
//! `WindowAggregateOperator`.
//!
//! Every `(window_start, group)` key receives its rows in strictly ascending
//! global input row order, preserving bit-exact `CompensatedSum` and
//! tie-breaking parity with the single-threaded reference path.

use std::ops::Range;

use datafusion::arrow::record_batch::RecordBatch;

use super::{
    AccumulatorRow, BatchScratch, BorrowedString, CompiledWindowGeometry, RecordColumns,
    WindowAggregateOperator, WindowInputContext, WindowKey, WindowSlot, WindowStateUsage,
    encode_group_key, internal_error, keys, latest_window_start, operator_error, plan_assignments,
    record_null_event_time, record_planned_late,
};
use crate::Result;

const MIN_PARALLEL_ROWS: usize = 32_768;
type LaneEntries = (Vec<(WindowKey, AccumulatorRow)>, WindowStateUsage);

fn finite_lanes(rows: usize) -> usize {
    if rows < MIN_PARALLEL_ROWS {
        return 1;
    }
    let workers = tokio::runtime::Handle::try_current()
        .ok()
        .map_or(1, |handle| handle.metrics().num_workers());
    if workers >= 8 {
        8
    } else if workers >= 4 {
        4
    } else if workers >= 2 {
        2
    } else {
        1
    }
}

#[inline]
const fn mix_u64(mut x: u64) -> u64 {
    x = x.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 32;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^ (x >> 31)
}

#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &byte in bytes {
        h ^= u64::from(byte);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    mix_u64(h)
}

#[inline]
fn hash_group_row(
    columns: &RecordColumns<'_>,
    row: usize,
    operator_id: &str,
    names: &[String],
    encoded: &mut Vec<u8>,
) -> Result<u64> {
    if let Some(int_key) = keys::IntegerKey::read(columns, row) {
        return Ok(mix_u64(int_key.fast_hash()));
    }
    if let [(column, _)] = columns.groups.as_slice()
        && let BorrowedString::Value(value) = column.borrowed_string(row)
    {
        return Ok(value.map_or(0, |text| hash_bytes(text.as_bytes())));
    }
    encode_group_key(columns, row, operator_id, names, encoded)?;
    Ok(hash_bytes(encoded))
}

#[inline]
fn maybe_check_cancelled(row: usize, context: &WindowInputContext<'_>) -> Result<()> {
    if row.is_multiple_of(4096) {
        context.check_cancelled()?;
    }
    Ok(())
}

fn scatter_grouped_chunk(
    columns: &RecordColumns<'_>,
    range: Range<usize>,
    lanes: usize,
    names: &[String],
    context: &WindowInputContext<'_>,
) -> Result<Vec<Vec<u32>>> {
    let mask = u64::try_from(lanes - 1).expect("lanes fit u64");
    let cap = range.len() / lanes + 16;
    let mut buckets: Vec<Vec<u32>> = (0..lanes).map(|_| Vec::with_capacity(cap)).collect();
    let mut encoded = Vec::new();
    let op_id = context.operator_id();
    for row in range {
        maybe_check_cancelled(row, context)?;
        let h = hash_group_row(columns, row, op_id, names, &mut encoded)?;
        let lane = usize::try_from(h & mask).expect("lane fits usize");
        let row_u32 = u32::try_from(row)
            .map_err(|_| internal_error("window input row index does not fit u32"))?;
        buckets[lane].push(row_u32);
    }
    Ok(buckets)
}

fn ungrouped_window_lane(
    columns: &RecordColumns<'_>,
    raw_time: i64,
    geometry: CompiledWindowGeometry,
    event_time_col: &str,
    operator_id: &str,
    lanes: usize,
) -> Result<usize> {
    let event_time = columns
        .event_time
        .normalize(raw_time, operator_id, event_time_col)?;
    let size = i128::from(geometry.size_micros);
    let wid = i128::from(event_time.as_micros()).div_euclid(size);
    let modulus = i128::try_from(lanes).expect("lanes fit i128");
    let lane = wid.rem_euclid(modulus);
    Ok(usize::try_from(lane).expect("lane fits usize"))
}

fn cached_ungrouped_lane(
    columns: &RecordColumns<'_>,
    raw: i64,
    last: &mut Option<(i64, usize)>,
    geometry: CompiledWindowGeometry,
    event_time_col: &str,
    operator_id: &str,
    lanes: usize,
) -> Result<usize> {
    if let Some((prev, cached)) = *last
        && prev == raw
    {
        return Ok(cached);
    }
    let computed =
        ungrouped_window_lane(columns, raw, geometry, event_time_col, operator_id, lanes)?;
    *last = Some((raw, computed));
    Ok(computed)
}

fn scatter_ungrouped_chunk(
    columns: &RecordColumns<'_>,
    range: Range<usize>,
    lanes: usize,
    geometry: CompiledWindowGeometry,
    event_time_col: &str,
    context: &WindowInputContext<'_>,
) -> Result<Vec<Vec<u32>>> {
    let cap = range.len() / lanes + 16;
    let mut buckets: Vec<Vec<u32>> = (0..lanes).map(|_| Vec::with_capacity(cap)).collect();
    let mut last: Option<(i64, usize)> = None;
    let times = &columns.event_time;
    for row in range {
        maybe_check_cancelled(row, context)?;
        if !times.is_valid(row) {
            continue;
        }
        let lane = cached_ungrouped_lane(
            columns,
            times.values[row],
            &mut last,
            geometry,
            event_time_col,
            context.operator_id(),
            lanes,
        )?;
        let row_u32 = u32::try_from(row)
            .map_err(|_| internal_error("window input row index does not fit u32"))?;
        buckets[lane].push(row_u32);
    }
    Ok(buckets)
}

fn scatter_chunk(
    op: &WindowAggregateOperator,
    columns: &RecordColumns<'_>,
    range: Range<usize>,
    lanes: usize,
    context: &WindowInputContext<'_>,
) -> Result<Vec<Vec<u32>>> {
    if op.spec.group_by.is_empty() {
        scatter_ungrouped_chunk(
            columns,
            range,
            lanes,
            op.compiled.geometry,
            &op.spec.event_time_column,
            context,
        )
    } else {
        scatter_grouped_chunk(columns, range, lanes, &op.spec.group_by, context)
    }
}

fn scatter_all_chunks(
    op: &WindowAggregateOperator,
    columns: &RecordColumns<'_>,
    rows: usize,
    lanes: usize,
    context: &WindowInputContext<'_>,
) -> Result<Vec<Vec<Vec<u32>>>> {
    let chunk = rows.div_ceil(lanes);
    std::thread::scope(|scope| {
        let handles = (1..lanes)
            .map(|chunk_idx| {
                let start = (chunk_idx * chunk).min(rows);
                let end = ((chunk_idx + 1) * chunk).min(rows);
                scope.spawn(move || scatter_chunk(op, columns, start..end, lanes, context))
            })
            .collect::<Vec<_>>();
        let mut all = Vec::with_capacity(lanes);
        all.push(scatter_chunk(
            op,
            columns,
            0..chunk.min(rows),
            lanes,
            context,
        )?);
        for handle in handles {
            all.push(handle.join().unwrap_or_else(|_| {
                Err(operator_error(
                    context.operator_id(),
                    "window scatter lane panicked",
                ))
            })?);
        }
        Ok(all)
    })
}

fn refresh_lane_plan(
    op: &WindowAggregateOperator,
    columns: &RecordColumns<'_>,
    raw_time: i64,
    context: &WindowInputContext<'_>,
    scratch: &mut BatchScratch<'_>,
) -> Result<()> {
    let operator_id = context.operator_id();
    let event_time =
        columns
            .event_time
            .normalize(raw_time, operator_id, &op.spec.event_time_column)?;
    let latest_start = latest_window_start(
        event_time,
        op.compiled.geometry,
        &mut scratch.assignment_cache,
    );
    plan_assignments(
        &mut scratch.assignment_plan,
        latest_start,
        op.compiled.geometry,
        context.input_watermark(),
        operator_id,
    )
}

fn resolve_lane_row<'a>(
    op: &WindowAggregateOperator,
    columns: &RecordColumns<'a>,
    row: usize,
    last_raw_time: &mut Option<i64>,
    context: &WindowInputContext<'_>,
    scratch: &mut BatchScratch<'a>,
) -> Result<Option<usize>> {
    let operator_id = context.operator_id();
    if !columns.event_time.is_valid(row) {
        record_null_event_time(&mut scratch.metrics, operator_id)?;
        return Ok(None);
    }
    let raw_time = columns.event_time.values[row];
    if *last_raw_time != Some(raw_time) {
        refresh_lane_plan(op, columns, raw_time, context, scratch)?;
        *last_raw_time = Some(raw_time);
    }
    record_planned_late(&mut scratch.metrics, &scratch.assignment_plan, operator_id)?;
    if scratch.assignment_plan.open.is_empty() {
        return Ok(None);
    }
    scratch
        .intern_group(columns, row, operator_id, &op.spec.group_by)
        .map(Some)
}

fn append_lane_slots(
    op: &WindowAggregateOperator,
    columns: &RecordColumns<'_>,
    row_u32: u32,
    group: usize,
    operator_id: &str,
    scratch: &mut BatchScratch<'_>,
    pairs: &mut Vec<(u32, u32)>,
) -> Result<()> {
    let row = row_u32 as usize;
    for ordinal in 0..scratch.assignment_plan.open.len() {
        let (start, end) = scratch.assignment_plan.open[ordinal];
        let slot = WindowSlot { start, end, group };
        let index = op.slot_index_columnar(scratch, slot, columns, row, operator_id)?;
        let index = u32::try_from(index)
            .map_err(|_| internal_error("window slot index does not fit u32"))?;
        pairs.push((index, row_u32));
    }
    Ok(())
}

fn accumulate_chunk_rows<'a>(
    op: &WindowAggregateOperator,
    columns: &RecordColumns<'a>,
    rows: &[u32],
    last_raw_time: &mut Option<i64>,
    context: &WindowInputContext<'_>,
    scratch: &mut BatchScratch<'a>,
    pairs: &mut Vec<(u32, u32)>,
) -> Result<()> {
    let operator_id = context.operator_id();
    for (idx, &row_u32) in rows.iter().enumerate() {
        maybe_check_cancelled(idx, context)?;
        if let Some(group) = resolve_lane_row(
            op,
            columns,
            row_u32 as usize,
            last_raw_time,
            context,
            scratch,
        )? {
            append_lane_slots(op, columns, row_u32, group, operator_id, scratch, pairs)?;
        }
    }
    Ok(())
}

fn run_accumulate_lane(
    op: &WindowAggregateOperator,
    columns: &RecordColumns<'_>,
    all_buckets: &[Vec<Vec<u32>>],
    lane: usize,
    context: &WindowInputContext<'_>,
) -> Result<LaneEntries> {
    let mut scratch = op.new_columnar_scratch();
    let total: usize = all_buckets.iter().map(|chunk| chunk[lane].len()).sum();
    let mut pairs = Vec::with_capacity(total);
    let mut last_raw_time = None;
    for chunk in all_buckets {
        accumulate_chunk_rows(
            op,
            columns,
            &chunk[lane],
            &mut last_raw_time,
            context,
            &mut scratch,
            &mut pairs,
        )?;
    }
    WindowAggregateOperator::update_record_slots(
        &mut scratch,
        columns,
        &pairs,
        context.operator_id(),
    )?;
    let usage = scratch.usage;
    let sorted = scratch.into_sorted_entries();
    Ok((sorted, usage))
}

fn accumulate_all_lanes(
    op: &WindowAggregateOperator,
    columns: &RecordColumns<'_>,
    all_buckets: &[Vec<Vec<u32>>],
    lanes: usize,
    context: &WindowInputContext<'_>,
) -> Result<Vec<LaneEntries>> {
    std::thread::scope(|scope| {
        let handles = (1..lanes)
            .map(|lane| {
                scope.spawn(move || run_accumulate_lane(op, columns, all_buckets, lane, context))
            })
            .collect::<Vec<_>>();
        let mut results = Vec::with_capacity(lanes);
        results.push(run_accumulate_lane(op, columns, all_buckets, 0, context)?);
        for handle in handles {
            results.push(handle.join().unwrap_or_else(|_| {
                Err(operator_error(
                    context.operator_id(),
                    "window accumulate lane panicked",
                ))
            })?);
        }
        Ok(results)
    })
}

fn merge_lane_results(
    op: &WindowAggregateOperator,
    lane_results: Vec<LaneEntries>,
    operator_id: &str,
) -> Result<Vec<(WindowKey, AccumulatorRow)>> {
    let mut total_rows = 0_u64;
    let mut total_bytes = 0_u64;
    let mut total_entries = 0_usize;
    for (entries, usage) in &lane_results {
        total_rows = total_rows.saturating_add(usage.rows);
        total_bytes = total_bytes.saturating_add(usage.bytes);
        total_entries += entries.len();
    }
    if !op.state_budget.allows(total_rows, total_bytes) {
        return Err(operator_error(operator_id, "window state budget exceeded"));
    }
    let mut merged = Vec::with_capacity(total_entries);
    for (entries, _) in lane_results {
        merged.extend(entries);
    }
    merged.sort_by(|left, right| left.0.cmp(&right.0));
    Ok(merged)
}

fn ungrouped_has_multiple_lanes(
    columns: &RecordColumns<'_>,
    geometry: CompiledWindowGeometry,
    event_time_col: &str,
    operator_id: &str,
    lanes: usize,
) -> bool {
    let rows = columns.event_time.values.len();
    let step = (rows / 32).max(1);
    let required = u32::try_from(lanes.min(4)).expect("required lanes fit u32");
    let mut seen_lanes = 0_u32;
    for row in (0..rows).step_by(step) {
        if !columns.event_time.is_valid(row) {
            continue;
        }
        let Ok(lane) = ungrouped_window_lane(
            columns,
            columns.event_time.values[row],
            geometry,
            event_time_col,
            operator_id,
            lanes,
        ) else {
            return false;
        };
        seen_lanes |= 1_u32 << lane;
        if seen_lanes.count_ones() >= required {
            return true;
        }
    }
    false
}

fn add_compensated_slice(acc: &mut super::CompensatedSum, slice: &[f64]) {
    for &v in slice {
        acc.add(v);
    }
}

fn update_f64_extreme_run(target: &mut Option<u64>, slice: &[f64], wanted: std::cmp::Ordering) {
    let mut best = target.map(f64::from_bits);
    for &v in slice {
        if best.is_none_or(|cur| v.total_cmp(&cur) == wanted) {
            best = Some(v);
        }
    }
    *target = best.map(f64::to_bits);
}

fn update_ungrouped_f64_run(
    column: &mut super::SlotColumn,
    values: &[f64],
    slot: usize,
    range: Range<usize>,
) -> bool {
    let slice = &values[range];
    match column {
        super::SlotColumn::FloatSum(sums) => {
            let acc = sums[slot].get_or_insert(super::CompensatedSum::new(0.0));
            add_compensated_slice(acc, slice);
            true
        }
        super::SlotColumn::FloatAverage(entries) => {
            let (sum, count) = &mut entries[slot];
            add_compensated_slice(sum, slice);
            *count += slice.len() as u64;
            true
        }
        super::SlotColumn::Min(super::ExtremeColumn::Float64(mins)) => {
            update_f64_extreme_run(&mut mins[slot], slice, std::cmp::Ordering::Less);
            true
        }
        super::SlotColumn::Max(super::ExtremeColumn::Float64(maxs)) => {
            update_f64_extreme_run(&mut maxs[slot], slice, std::cmp::Ordering::Greater);
            true
        }
        _ => false,
    }
}

fn try_fast_ungrouped_aggregate(
    slot_col: &mut super::SlotColumn,
    column: &super::ScalarColumn<'_>,
    slot: usize,
    range: Range<usize>,
    operator_id: &str,
) -> Result<bool> {
    if column.nulls.is_some() {
        return Ok(false);
    }
    if let super::TypedValues::Float64(array) = column.values
        && update_ungrouped_f64_run(slot_col, array.values(), slot, range.clone())
    {
        return Ok(true);
    }
    if let super::SlotColumn::Count(counts) = slot_col {
        counts[slot] = counts[slot]
            .checked_add(range.len() as u64)
            .ok_or_else(|| operator_error(operator_id, "count overflowed UInt64"))?;
        return Ok(true);
    }
    Ok(false)
}

fn update_ungrouped_run(
    scratch: &mut BatchScratch<'_>,
    columns: &RecordColumns<'_>,
    slot: usize,
    range: Range<usize>,
    operator_id: &str,
) -> Result<()> {
    let mut fallback_pairs: Option<Vec<(u32, u32)>> = None;
    for (ordinal, (column, _)) in columns.aggregates.iter().enumerate() {
        if try_fast_ungrouped_aggregate(
            &mut scratch.columns[ordinal],
            column,
            slot,
            range.clone(),
            operator_id,
        )? {
            continue;
        }
        let pairs = fallback_pairs.get_or_insert_with(|| {
            let slot_u32 = u32::try_from(slot).expect("window slot fits u32");
            range
                .clone()
                .map(|r| (slot_u32, u32::try_from(r).expect("row fits u32")))
                .collect()
        });
        super::kernels::update_column(&mut scratch.columns[ordinal], column, pairs).map_err(
            |message| {
                operator_error(
                    operator_id,
                    &format!("window.aggregates[{ordinal}] update failed: {message}"),
                )
            },
        )?;
    }
    Ok(())
}

struct UngroupedCursor {
    group: usize,
    last_raw: Option<i64>,
    active_slot: Option<(usize, usize)>,
}

fn advance_ungrouped_row<'a>(
    op: &WindowAggregateOperator,
    columns: &RecordColumns<'a>,
    row: usize,
    cursor: &mut UngroupedCursor,
    context: &WindowInputContext<'_>,
    scratch: &mut BatchScratch<'a>,
) -> Result<()> {
    let op_id = context.operator_id();
    if !columns.event_time.is_valid(row) {
        flush_ungrouped_run(scratch, columns, &mut cursor.active_slot, row, op_id)?;
        cursor.last_raw = None;
        return record_null_event_time(&mut scratch.metrics, op_id);
    }
    let raw = columns.event_time.values[row];
    if cursor.last_raw == Some(raw) {
        return Ok(());
    }
    refresh_lane_plan(op, columns, raw, context, scratch)?;
    cursor.last_raw = Some(raw);
    let (start, end) = scratch.assignment_plan.open[0];
    let slot = op.slot_index_columnar(
        scratch,
        WindowSlot {
            start,
            end,
            group: cursor.group,
        },
        columns,
        row,
        op_id,
    )?;
    if cursor.active_slot.is_some_and(|(prev, _)| prev != slot) {
        flush_ungrouped_run(scratch, columns, &mut cursor.active_slot, row, op_id)?;
    }
    cursor.active_slot.get_or_insert((slot, row));
    Ok(())
}

fn try_ungrouped_tumbling_record(
    op: &WindowAggregateOperator,
    record: &RecordBatch,
    context: &WindowInputContext<'_>,
) -> Result<Vec<(WindowKey, AccumulatorRow)>> {
    let columns = RecordColumns::new(record, &op.spec, &op.compiled, context.operator_id())?;
    let mut scratch = op.new_columnar_scratch();
    let group = scratch.intern_empty_group();
    let rows = columns.event_time.values.len();
    let mut cursor = UngroupedCursor {
        group,
        last_raw: None,
        active_slot: None,
    };
    for row in 0..rows {
        maybe_check_cancelled(row, context)?;
        advance_ungrouped_row(op, &columns, row, &mut cursor, context, &mut scratch)?;
    }
    flush_ungrouped_run(
        &mut scratch,
        &columns,
        &mut cursor.active_slot,
        rows,
        context.operator_id(),
    )?;
    Ok(scratch.into_sorted_entries())
}

pub(super) fn flush_ungrouped_run(
    scratch: &mut BatchScratch<'_>,
    columns: &RecordColumns<'_>,
    active_slot: &mut Option<(usize, usize)>,
    end: usize,
    operator_id: &str,
) -> Result<()> {
    if let Some((slot, start)) = active_slot.take()
        && start < end
    {
        update_ungrouped_run(scratch, columns, slot, start..end, operator_id)?;
    }
    Ok(())
}

fn try_parallel_record(
    op: &WindowAggregateOperator,
    record: &RecordBatch,
    lanes: usize,
    context: &WindowInputContext<'_>,
) -> Result<Vec<(WindowKey, AccumulatorRow)>> {
    context.check_cancelled()?;
    let columns = RecordColumns::new(record, &op.spec, &op.compiled, context.operator_id())?;
    if op.spec.group_by.is_empty()
        && !ungrouped_has_multiple_lanes(
            &columns,
            op.compiled.geometry,
            &op.spec.event_time_column,
            context.operator_id(),
            lanes,
        )
    {
        return try_ungrouped_tumbling_record(op, record, context);
    }
    let all_buckets = scatter_all_chunks(op, &columns, record.num_rows(), lanes, context)?;
    let lane_results = accumulate_all_lanes(op, &columns, &all_buckets, lanes, context)?;
    merge_lane_results(op, lane_results, context.operator_id())
}

fn try_single_record_finite(
    op: &WindowAggregateOperator,
    record: &RecordBatch,
    batch: &crate::Batch,
    context: &WindowInputContext<'_>,
) -> Option<Result<Vec<(WindowKey, AccumulatorRow)>>> {
    let lanes = finite_lanes(record.num_rows());
    if lanes >= 2 {
        return Some(
            try_parallel_record(op, record, lanes, context)
                .or_else(|_| op.prepare_finite_rowwise_entries(batch, context)),
        );
    }
    if op.spec.group_by.is_empty() && op.compiled.geometry.overlap == 1 {
        return Some(
            try_ungrouped_tumbling_record(op, record, context)
                .or_else(|_| op.prepare_finite_rowwise_entries(batch, context)),
        );
    }
    None
}

pub(super) fn prepare_finite_entries(
    op: &WindowAggregateOperator,
    batch: &crate::Batch,
    context: &WindowInputContext<'_>,
) -> Result<Vec<(WindowKey, AccumulatorRow)>> {
    let table = batch.table_payload()?;
    let can_fast = !op.use_rowwise_kernel()
        && (!op.spec.group_by.is_empty() || op.compiled.geometry.overlap == 1);
    if can_fast
        && let [record] = table.batches()
        && let Some(result) = try_single_record_finite(op, record, batch, context)
    {
        return result;
    }
    op.prepare_finite_serial_entries(batch, context)
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, sync::Arc, time::Duration};

    use datafusion::arrow::{
        array::{Float64Array, StringArray, TimestampMicrosecondArray},
        datatypes::{DataType, Field, Schema, TimeUnit},
        record_batch::RecordBatch,
    };

    use crate::{
        AggregateFunction, Batch, BatchMetadata, BatchOperator, BatchOperatorContext,
        CalcFlowError, CancellationToken, RunContext, StateBudget, WindowAggregateOperator,
        WindowSpec,
    };

    fn make_batch(
        rows: usize,
        symbols: usize,
        step_micros: i64,
        with_nulls: bool,
    ) -> (Arc<Schema>, Batch) {
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "event_time",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                with_nulls,
            ),
            Field::new("symbol", DataType::Utf8, false),
            Field::new("value", DataType::Float64, with_nulls),
        ]));
        let base = 1_700_000_000_000_000_i64;
        let times: Vec<Option<i64>> = (0..rows)
            .map(|r| {
                if with_nulls && r.is_multiple_of(503) {
                    None
                } else {
                    Some(base + i64::try_from(r / symbols).unwrap() * step_micros)
                }
            })
            .collect();
        let syms: Vec<String> = (0..rows)
            .map(|r| format!("SYM_{:03}", (r * 31 + 7) % symbols))
            .collect();
        let vals: Vec<Option<f64>> = (0..rows)
            .map(|r| {
                if with_nulls && r.is_multiple_of(197) {
                    None
                } else {
                    let scaled = u32::try_from((r * 131 + 17) % 10_000).unwrap();
                    Some(f64::from(scaled) * 0.01 - 25.0)
                }
            })
            .collect();
        let rec = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(times).with_timezone("UTC")),
                Arc::new(StringArray::from(syms)),
                Arc::new(Float64Array::from(vals)),
            ],
        )
        .unwrap();
        let batch = Batch::table(vec![rec], BatchMetadata::default()).unwrap();
        (schema, batch)
    }

    async fn run_window_both_modes(spec: WindowSpec, schema: Arc<Schema>, batch: Batch) {
        let mut par_op =
            WindowAggregateOperator::new("w", Arc::clone(&schema), spec.clone()).unwrap();
        let mut ser_op = WindowAggregateOperator::new("w", schema, spec).unwrap();
        let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
        let inputs = BTreeMap::from([("input".into(), batch)]);
        let par_out = par_op
            .process(&inputs, &BatchOperatorContext { run: &run })
            .await
            .unwrap();
        let ser_rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let ser_out = tokio::task::spawn_blocking(move || {
            let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
            ser_rt.block_on(ser_op.process(&inputs, &BatchOperatorContext { run: &run }))
        })
        .await
        .unwrap()
        .unwrap();
        assert_eq!(
            par_out["output"].table_payload().unwrap().batches(),
            ser_out["output"].table_payload().unwrap().batches(),
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn parallel_finite_window_grouped_tumbling_and_hopping_match_serial() {
        let (schema, batch) = make_batch(40_000, 64, 150_000, true);
        let tumbling = WindowSpec::tumbling("event_time", Duration::from_mins(1))
            .unwrap()
            .group_by(["symbol"])
            .unwrap()
            .aggregate(AggregateFunction::Sum, "value", "v_sum")
            .unwrap()
            .aggregate(AggregateFunction::Avg, "value", "v_avg")
            .unwrap()
            .aggregate(AggregateFunction::Min, "value", "v_min")
            .unwrap()
            .aggregate(AggregateFunction::Max, "value", "v_max")
            .unwrap()
            .aggregate(AggregateFunction::Count, "value", "v_cnt")
            .unwrap();
        run_window_both_modes(tumbling, Arc::clone(&schema), batch.clone()).await;

        let hopping =
            WindowSpec::hopping("event_time", Duration::from_mins(4), Duration::from_mins(1))
                .unwrap()
                .group_by(["symbol"])
                .unwrap()
                .aggregate(AggregateFunction::Sum, "value", "v_sum")
                .unwrap()
                .aggregate(AggregateFunction::Count, "value", "v_cnt")
                .unwrap();
        run_window_both_modes(hopping, schema, batch).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn parallel_finite_window_ungrouped_skewed_and_multiwindow_match_serial() {
        let (schema_s, batch_s) = make_batch(40_000, 64, 5_000, false);
        let spec = WindowSpec::tumbling("event_time", Duration::from_mins(1))
            .unwrap()
            .aggregate(AggregateFunction::Sum, "value", "v_sum")
            .unwrap()
            .aggregate(AggregateFunction::Avg, "value", "v_avg")
            .unwrap()
            .aggregate(AggregateFunction::Min, "value", "v_min")
            .unwrap()
            .aggregate(AggregateFunction::Max, "value", "v_max")
            .unwrap()
            .aggregate(AggregateFunction::Count, "value", "v_cnt")
            .unwrap();
        run_window_both_modes(spec.clone(), schema_s, batch_s).await;

        let (schema_m, batch_m) = make_batch(40_000, 32, 1_500_000, true);
        run_window_both_modes(spec, schema_m, batch_m).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn parallel_finite_window_enforces_budget_and_cancellation() {
        let (schema, batch) = make_batch(40_000, 64, 150_000, false);
        let spec = WindowSpec::tumbling("event_time", Duration::from_mins(1))
            .unwrap()
            .group_by(["symbol"])
            .unwrap()
            .aggregate(AggregateFunction::Sum, "value", "v_sum")
            .unwrap();
        let mut op = WindowAggregateOperator::new("w", Arc::clone(&schema), spec.clone()).unwrap();
        op.set_state_budget(StateBudget::new(10, 1024 * 1024).unwrap())
            .unwrap();
        let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
        let inputs = BTreeMap::from([("input".into(), batch.clone())]);
        let err = op
            .process(&inputs, &BatchOperatorContext { run: &run })
            .await
            .unwrap_err();
        assert!(err.to_string().contains("budget"));

        let mut op2 = WindowAggregateOperator::new("w", schema, spec).unwrap();
        let token = CancellationToken::new();
        token.cancel();
        let cancelled = RunContext::new(BTreeMap::new(), None, token).unwrap();
        let err2 = op2
            .process(&inputs, &BatchOperatorContext { run: &cancelled })
            .await
            .unwrap_err();
        assert!(matches!(err2, CalcFlowError::Cancelled { .. }));
    }
}
