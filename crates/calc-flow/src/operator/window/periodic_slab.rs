//! Dense columnar slab and fused 1-pass multi-lane parallel execution for
//! periodic UTF-8 tumbling `Float64` `SUM` windows (`window_sum` and `group_by`).
//!
//! Keeps open windows in flat row-major `CompensatedSum` storage in canonical
//! `WindowKey` order (`(window_start, window_end, stable_group_key)`), fuses
//! periodicity/order verification with `SoA` Neumaier summing in one `morsel_pool`
//! pass, caches the repeated output `StringArray` template, avoids `BTreeMap`
//! and per-key `checkpoint_marks` churn between checkpoints, and materializes
//! identically into `WindowState` before checkpointing or fallback.

use std::{collections::BTreeMap, ops::Range, sync::Arc};

use datafusion::arrow::{
    array::{Array, ArrayRef, Float64Array, StringArray, TimestampMicrosecondArray},
    buffer::{Buffer, OffsetBuffer, ScalarBuffer},
    datatypes::{SchemaRef, TimeUnit},
    record_batch::RecordBatch,
};
use futures::future::try_join_all;

use super::{
    AccumulatorRow, AccumulatorValue, AggregateFunction, AssignmentPlan, Batch, CalcFlowError,
    CompensatedSum, CompiledWindowGeometry, EventTime, ManagedMorsel, MorselCost, MorselLease,
    RecordColumns, Result, ScalarValue, StreamCollector, StreamOperatorContext, TypedValues,
    WINDOW_AGGREGATE_BYTES, WINDOW_ENTRY_BASE_BYTES, WINDOW_GROUP_VALUE_BYTES,
    WindowAggregateOperator, WindowGeometry, WindowKey, encode_group_key, internal_error,
    latest_window_start, logical_length, operator_error, plan_assignments,
};
use crate::{
    BatchMetadata, EdgeBudget, operator::periodic_utf8,
    runtime::streaming::morsel_pool::ManagedMorselRunner,
};

const BLOCK_ROWS: usize = 4_096;
const MIN_PARALLEL_ROWS: usize = 65_536;
const MAX_WINDOW_LANES: usize = 8;
const MAX_SLOT_LANES: usize = 4;
const MAX_CACHED_KEY_ROWS: usize = 262_144;
const OFFSET_BYTES: usize = size_of::<i32>();
const FIXED_ROW_BYTES: usize = 3 * size_of::<i64>() + OFFSET_BYTES;

pub(super) struct SlabGroup {
    slot: usize,
    raw: Box<str>,
    stable_key: Arc<[u8]>,
    bytes: u64,
}

#[derive(Clone, Copy)]
struct SlabRun {
    start: EventTime,
    end: EventTime,
    pos: usize,
    rows: usize,
}

/// Dense row-major accumulator slab for periodic tumbling `Float64` sums.
pub(super) struct PeriodicSumSlab {
    groups: Vec<SlabGroup>,
    cycle_bytes: Vec<u8>,
    cycle_lengths: Vec<i32>,
    cycle_total_bytes: usize,
    bytes_per_window: u64,
    windows: Vec<(EventTime, EventTime)>,
    sums: Vec<CompensatedSum>,
    head: usize,
    cached_key_windows: usize,
    cached_keys: Option<ArrayRef>,
}

pub(super) enum SlabEmitOutcome {
    Emitted,
    NeedsMaterialize,
}

impl PeriodicSumSlab {
    fn new(groups: Vec<SlabGroup>) -> Option<Self> {
        let mut cycle_bytes = Vec::new();
        let mut cycle_lengths = Vec::with_capacity(groups.len());
        let mut bytes_per_window = 0_u64;
        for group in &groups {
            let len = i32::try_from(group.raw.len()).ok()?;
            cycle_bytes.extend_from_slice(group.raw.as_bytes());
            cycle_lengths.push(len);
            bytes_per_window = bytes_per_window.saturating_add(group.bytes);
        }
        let cycle_total_bytes = cycle_bytes.len();
        Some(Self {
            groups,
            cycle_bytes,
            cycle_lengths,
            cycle_total_bytes,
            bytes_per_window,
            windows: Vec::new(),
            sums: Vec::new(),
            head: 0,
            cached_key_windows: 0,
            cached_keys: None,
        })
    }

    pub(super) fn live_windows(&self) -> usize {
        self.windows.len() - self.head
    }

    pub(super) fn live_rows(&self) -> usize {
        self.live_windows().saturating_mul(self.groups.len())
    }

    fn width(&self) -> usize {
        self.groups.len()
    }

    fn same_groups(&self, other: &[SlabGroup]) -> bool {
        self.groups.len() == other.len()
            && self
                .groups
                .iter()
                .zip(other)
                .all(|(a, b)| a.stable_key == b.stable_key)
    }

    fn last_window(&self) -> Option<(EventTime, EventTime)> {
        (self.live_windows() > 0)
            .then(|| self.windows.last().copied())
            .flatten()
    }

    fn last_window_sums(&self) -> &[CompensatedSum] {
        let width = self.width();
        let start = self.sums.len() - width;
        &self.sums[start..]
    }

    fn closed_window_count(&self, watermark: Option<EventTime>) -> usize {
        let live = &self.windows[self.head..];
        match watermark {
            Some(wm) => live.partition_point(|&(_, end)| end <= wm),
            None => live.len(),
        }
    }

    fn whole_window_chunk_capacity(&self, budget: EdgeBudget) -> Option<usize> {
        let width = self.width();
        let window_bytes = width
            .checked_mul(FIXED_ROW_BYTES)?
            .checked_add(self.cycle_total_bytes)?;
        let usable_bytes = budget.max_bytes.checked_sub(OFFSET_BYTES)?;
        if width == 0 || window_bytes == 0 || budget.max_rows < width {
            return None;
        }
        let max_i32 = usize::try_from(i32::MAX).unwrap_or(usize::MAX);
        let cap = (budget.max_rows / width)
            .min(usable_bytes / window_bytes)
            .min(max_i32 / self.cycle_total_bytes.max(1));
        (cap > 0).then_some(cap)
    }

    fn drop_prefix(&mut self, closed_windows: usize) {
        self.head += closed_windows;
        if self.head == self.windows.len() {
            self.windows.clear();
            self.sums.clear();
            self.head = 0;
            return;
        }
        if self.head * 2 >= self.windows.len() {
            let width = self.width();
            self.windows.copy_within(self.head.., 0);
            self.windows.truncate(self.windows.len() - self.head);
            self.sums.copy_within(self.head * width.., 0);
            self.sums.truncate(self.windows.len() * width);
            self.head = 0;
        }
    }

    fn append_computed(
        &mut self,
        runs: &[SlabRun],
        computed: &[CompensatedSum],
        has_continuation: bool,
    ) {
        let width = self.width();
        if self.live_windows() == 0 {
            self.windows.clear();
            self.sums.clear();
            self.head = 0;
        }
        if has_continuation {
            let start = self.sums.len() - width;
            self.sums[start..].copy_from_slice(&computed[..width]);
            self.sums.extend_from_slice(&computed[width..]);
            self.windows
                .extend(runs[1..].iter().map(|run| (run.start, run.end)));
        } else {
            self.sums.extend_from_slice(computed);
            self.windows
                .extend(runs.iter().map(|run| (run.start, run.end)));
        }
    }

    pub(super) fn into_materialized(self) -> Vec<(WindowKey, AccumulatorRow)> {
        let width = self.width();
        let live_windows = self.live_windows();
        let group_values: Vec<Arc<[Option<ScalarValue>]>> = self
            .groups
            .iter()
            .map(|group| Arc::from([Some(ScalarValue::String(group.raw.to_string()))]))
            .collect();
        let mut entries = Vec::with_capacity(live_windows.saturating_mul(width));
        for offset in 0..live_windows {
            let (start, end) = self.windows[self.head + offset];
            let row_base = (self.head + offset) * width;
            for (g, group) in self.groups.iter().enumerate() {
                let key = WindowKey {
                    start,
                    end,
                    stable_group_key: Arc::clone(&group.stable_key),
                };
                let row = AccumulatorRow {
                    group_values: Arc::clone(&group_values[g]),
                    aggregates: vec![AccumulatorValue::FloatSum(Some(self.sums[row_base + g]))],
                };
                entries.push((key, row));
            }
        }
        entries
    }

    fn build_chunk_batch(
        &mut self,
        win_offset: usize,
        win_count: usize,
        schema: &SchemaRef,
        operator_id: &str,
        sequence: u64,
    ) -> Result<Batch> {
        let width = self.width();
        let rows = win_count * width;
        let keys = self.build_repeated_string_array(win_count, rows, operator_id)?;
        let win_slice = &self.windows[self.head + win_offset..self.head + win_offset + win_count];
        let sum_start = (self.head + win_offset) * width;
        let sum_slice = &self.sums[sum_start..sum_start + rows];
        let (starts, ends) = build_timestamp_arrays(win_slice, width, rows);
        let totals: Vec<f64> = sum_slice.iter().map(|sum| sum.total()).collect();
        let arrays: Vec<ArrayRef> = vec![starts, ends, keys, Arc::new(Float64Array::from(totals))];
        let record = RecordBatch::try_new(Arc::clone(schema), arrays).map_err(|error| {
            operator_error(
                operator_id,
                &format!("window output RecordBatch construction failed: {error}"),
            )
        })?;
        let metadata = BatchMetadata::new(operator_id, sequence, BTreeMap::new())?;
        let batch = Batch::table(vec![record], metadata)?;
        let expected = rows * FIXED_ROW_BYTES + win_count * self.cycle_total_bytes + OFFSET_BYTES;
        if batch.estimated_bytes()? != expected {
            return Err(internal_error("window SUM output charge mismatch"));
        }
        Ok(batch)
    }

    fn build_repeated_string_array(
        &mut self,
        win_count: usize,
        rows: usize,
        operator_id: &str,
    ) -> Result<ArrayRef> {
        if let Some(reused) = self.try_reuse_cached_keys(win_count, rows) {
            return Ok(reused);
        }
        let array = build_string_cycles(
            &self.cycle_bytes,
            &self.cycle_lengths,
            win_count,
            rows,
            operator_id,
        )?;
        if win_count > self.cached_key_windows && rows <= MAX_CACHED_KEY_ROWS {
            self.cached_key_windows = win_count;
            self.cached_keys = Some(Arc::clone(&array));
        }
        Ok(array)
    }

    fn try_reuse_cached_keys(&self, win_count: usize, rows: usize) -> Option<ArrayRef> {
        let cached = self.cached_keys.as_ref()?;
        if win_count > self.cached_key_windows
            || win_count.saturating_mul(2) < self.cached_key_windows
        {
            return None;
        }
        if win_count == self.cached_key_windows {
            Some(Arc::clone(cached))
        } else {
            Some(cached.slice(0, rows))
        }
    }
}

fn build_string_cycles(
    cycle_bytes: &[u8],
    cycle_lengths: &[i32],
    win_count: usize,
    rows: usize,
    operator_id: &str,
) -> Result<ArrayRef> {
    let target_bytes = win_count * cycle_bytes.len();
    let mut values = Vec::with_capacity(target_bytes);
    if target_bytes > 0 {
        values.extend_from_slice(cycle_bytes);
        while values.len().saturating_mul(2) <= target_bytes {
            values.extend_from_within(..);
        }
        if values.len() < target_bytes {
            let rem = target_bytes - values.len();
            values.extend_from_within(..rem);
        }
    }
    let mut offsets = Vec::with_capacity(rows + 1);
    offsets.push(0_i32);
    let mut cursor = 0_i32;
    for _ in 0..win_count {
        for &len in cycle_lengths {
            cursor += len;
            offsets.push(cursor);
        }
    }
    let array = StringArray::try_new(
        OffsetBuffer::new(ScalarBuffer::from(offsets)),
        Buffer::from_vec(values),
        None,
    )
    .map_err(|error| operator_error(operator_id, &format!("window group output: {error}")))?;
    Ok(Arc::new(array))
}

fn build_timestamp_arrays(
    windows: &[(EventTime, EventTime)],
    width: usize,
    rows: usize,
) -> (ArrayRef, ArrayRef) {
    let mut starts = Vec::with_capacity(rows);
    let mut ends = Vec::with_capacity(rows);
    for &(start, end) in windows {
        starts.resize(starts.len() + width, start.as_micros());
        ends.resize(ends.len() + width, end.as_micros());
    }
    (
        Arc::new(TimestampMicrosecondArray::from(starts).with_timezone("UTC")),
        Arc::new(TimestampMicrosecondArray::from(ends).with_timezone("UTC")),
    )
}

fn slab_group_bytes(key_len: usize, raw_len: usize) -> u64 {
    WINDOW_ENTRY_BASE_BYTES
        .saturating_add(logical_length(key_len))
        .saturating_add(WINDOW_GROUP_VALUE_BYTES)
        .saturating_add(logical_length(raw_len))
        .saturating_add(WINDOW_AGGREGATE_BYTES)
}

fn ordered_times_slice(
    times: &[i64],
    range: Range<usize>,
    check: &impl Fn() -> Result<()>,
) -> Result<bool> {
    let mut start = range.start;
    while start < range.end {
        check()?;
        let end = (start + BLOCK_ROWS).min(range.end);
        if !times[start.saturating_sub(1)..end].is_sorted() {
            return Ok(false);
        }
        start = end;
    }
    Ok(true)
}

fn build_sorted_groups(
    columns: &RecordColumns<'_>,
    keys: &StringArray,
    period: usize,
    operator_id: &str,
    group_names: &[String],
) -> Result<Option<Vec<SlabGroup>>> {
    let mut groups = Vec::with_capacity(period);
    let mut encoded = Vec::new();
    for slot in 0..period {
        encode_group_key(columns, slot, operator_id, group_names, &mut encoded)?;
        let raw = keys.value(slot);
        let bytes = slab_group_bytes(encoded.len(), raw.len());
        groups.push(SlabGroup {
            slot,
            raw: Box::from(raw),
            stable_key: Arc::from(encoded.as_slice()),
            bytes,
        });
    }
    groups.sort_unstable_by(|a, b| a.stable_key.cmp(&b.stable_key));
    let distinct = groups
        .windows(2)
        .all(|pair| pair[0].stable_key < pair[1].stable_key);
    Ok(distinct.then_some(groups))
}

fn all_finite(sums: &[f64], corrs: &[f64]) -> bool {
    sums.iter().all(|v| v.is_finite()) && corrs.iter().all(|v| v.is_finite())
}

fn add_slice_soa(sums: &mut [f64], corrs: &mut [f64], values: &[f64]) {
    for ((sum, corr), &value) in sums.iter_mut().zip(corrs.iter_mut()).zip(values) {
        let s = *sum;
        let next = s + value;
        let big_s = (s - next) + value;
        let big_v = (value - next) + s;
        let err = if s.abs() >= value.abs() { big_s } else { big_v };
        *corr += err;
        *sum = next;
    }
}

fn add_slice_scalar(sums: &mut [f64], corrs: &mut [f64], values: &[f64]) {
    for ((sum, corr), &value) in sums.iter_mut().zip(corrs.iter_mut()).zip(values) {
        let mut acc = CompensatedSum {
            sum: *sum,
            correction: *corr,
        };
        acc.add(value);
        *sum = acc.sum;
        *corr = acc.correction;
    }
}

struct SoaScratch {
    sums: Vec<f64>,
    corrs: Vec<f64>,
    saved_sums: Vec<f64>,
    saved_corrs: Vec<f64>,
}

impl SoaScratch {
    fn new(len: usize) -> Self {
        Self {
            sums: vec![0.0; len],
            corrs: vec![0.0; len],
            saved_sums: vec![0.0; len],
            saved_corrs: vec![0.0; len],
        }
    }

    fn reset_zero(&mut self) {
        self.sums.fill(0.0);
        self.corrs.fill(0.0);
    }

    fn seed_slots(&mut self, slots: &[usize], seed: &[CompensatedSum]) {
        for (&slot, acc) in slots.iter().zip(seed) {
            self.sums[slot] = acc.sum;
            self.corrs[slot] = acc.correction;
        }
    }

    fn seed_range(&mut self, slot_range: Range<usize>, slots: &[usize], seed: &[CompensatedSum]) {
        self.reset_zero();
        for (&slot, acc) in slots.iter().zip(seed) {
            if slot_range.contains(&slot) {
                let idx = slot - slot_range.start;
                self.sums[idx] = acc.sum;
                self.corrs[idx] = acc.correction;
            }
        }
    }

    fn add_block(&mut self, block: &[f64], width: usize, slot_range: &Range<usize>) {
        if !all_finite(&self.sums, &self.corrs) {
            for cycle in block.chunks_exact(width) {
                add_slice_scalar(&mut self.sums, &mut self.corrs, &cycle[slot_range.clone()]);
            }
            return;
        }
        self.saved_sums.copy_from_slice(&self.sums);
        self.saved_corrs.copy_from_slice(&self.corrs);
        for cycle in block.chunks_exact(width) {
            add_slice_soa(&mut self.sums, &mut self.corrs, &cycle[slot_range.clone()]);
        }
        if !all_finite(&self.sums, &self.corrs) {
            self.sums.copy_from_slice(&self.saved_sums);
            self.corrs.copy_from_slice(&self.saved_corrs);
            for cycle in block.chunks_exact(width) {
                add_slice_scalar(&mut self.sums, &mut self.corrs, &cycle[slot_range.clone()]);
            }
        }
    }

    fn add_cycles(
        &mut self,
        prices: &[f64],
        width: usize,
        slot_range: Range<usize>,
        check: &impl Fn() -> Result<()>,
    ) -> Result<()> {
        let block_rows = (BLOCK_ROWS / width).max(1) * width;
        for block in prices.chunks(block_rows) {
            check()?;
            self.add_block(block, width, &slot_range);
        }
        Ok(())
    }
}

fn eval_window_chunk(
    prices: &[f64],
    runs: &[SlabRun],
    slots: &[usize],
    first_seed: Option<&[CompensatedSum]>,
    check: &impl Fn() -> Result<()>,
) -> Result<Vec<CompensatedSum>> {
    let width = slots.len();
    let mut scratch = SoaScratch::new(width);
    let mut out = Vec::with_capacity(runs.len() * width);
    for (idx, run) in runs.iter().enumerate() {
        if idx == 0
            && let Some(seed) = first_seed
        {
            scratch.seed_slots(slots, seed);
        } else {
            scratch.reset_zero();
        }
        scratch.add_cycles(&prices[run.pos..run.pos + run.rows], width, 0..width, check)?;
        for &slot in slots {
            out.push(CompensatedSum {
                sum: scratch.sums[slot],
                correction: scratch.corrs[slot],
            });
        }
    }
    Ok(out)
}

fn eval_slot_lane(
    prices: &[f64],
    run: SlabRun,
    slots: &[usize],
    slot_range: Range<usize>,
    first_seed: Option<&[CompensatedSum]>,
    check: &impl Fn() -> Result<()>,
) -> Result<Vec<CompensatedSum>> {
    let width = slots.len();
    let lane_width = slot_range.len();
    let mut scratch = SoaScratch::new(lane_width);
    if let Some(seed) = first_seed {
        scratch.seed_range(slot_range.clone(), slots, seed);
    }
    scratch.add_cycles(
        &prices[run.pos..run.pos + run.rows],
        width,
        slot_range,
        check,
    )?;
    let mut out = Vec::with_capacity(lane_width);
    for i in 0..lane_width {
        out.push(CompensatedSum {
            sum: scratch.sums[i],
            correction: scratch.corrs[i],
        });
    }
    Ok(out)
}

fn resolve_window_bounds(
    raw_micros: i64,
    geometry: CompiledWindowGeometry,
    watermark: Option<EventTime>,
    operator_id: &str,
    cache: &mut Option<(i128, i128)>,
    plan: &mut AssignmentPlan,
) -> Result<Option<(EventTime, EventTime)>> {
    let event_time = EventTime::from_micros(raw_micros);
    let latest = latest_window_start(event_time, geometry, cache);
    plan_assignments(plan, latest, geometry, watermark, operator_id)?;
    let &[(start, end)] = plan.open.as_slice() else {
        return Ok(None);
    };
    Ok(Some((start, end)))
}

fn plan_runs_in_slice(
    times: &[i64],
    range: Range<usize>,
    period: usize,
    geometry: CompiledWindowGeometry,
    watermark: Option<EventTime>,
    operator_id: &str,
    check: &impl Fn() -> Result<()>,
) -> Result<Option<Vec<SlabRun>>> {
    let mut cache = None;
    let mut plan = AssignmentPlan::default();
    let mut runs = Vec::new();
    let mut pos = range.start;
    while pos < range.end {
        check()?;
        let Some((start, end)) = resolve_window_bounds(
            times[pos],
            geometry,
            watermark,
            operator_id,
            &mut cache,
            &mut plan,
        )?
        else {
            return Ok(None);
        };
        let count = times[pos..range.end].partition_point(|&time| time < end.as_micros());
        if count == 0 || !count.is_multiple_of(period) {
            return Ok(None);
        }
        runs.push(SlabRun {
            start,
            end,
            pos,
            rows: count,
        });
        pos += count;
    }
    Ok((!runs.is_empty()).then_some(runs))
}

fn parallel_lanes(total_rows: usize, context: &StreamOperatorContext<'_>) -> usize {
    if total_rows < MIN_PARALLEL_ROWS {
        return 1;
    }
    let Some(owner) = context.job().morsel_owner() else {
        return 1;
    };
    let workers =
        tokio::runtime::Handle::try_current().map_or(1, |handle| handle.metrics().num_workers());
    let lanes = owner
        .parallelism(workers)
        .min(workers)
        .min(MAX_WINDOW_LANES);
    let chunk_rows = total_rows.div_ceil(lanes.max(1));
    let charge_bytes = chunk_rows.saturating_mul(8).saturating_add(4_096);
    if lanes >= 2 && owner.admits(chunk_rows, charge_bytes) {
        lanes
    } else {
        1
    }
}

fn map_worker_error(operator_id: &str, error: CalcFlowError) -> CalcFlowError {
    match error {
        CalcFlowError::Cancelled { .. } => error,
        other => operator_error(operator_id, &format!("window slab worker: {other}")),
    }
}

fn snap_window_cut(
    times: &[i64],
    approx: usize,
    prev: usize,
    period: usize,
    geometry: CompiledWindowGeometry,
) -> Option<usize> {
    if approx <= prev || approx >= times.len() {
        return None;
    }
    let mut cache = None;
    let mut plan = AssignmentPlan::default();
    let (_, end) =
        resolve_window_bounds(times[approx], geometry, None, "", &mut cache, &mut plan).ok()??;
    let cut = approx + times[approx..].partition_point(|&time| time < end.as_micros());
    (cut > prev && cut < times.len() && cut.is_multiple_of(period)).then_some(cut)
}

fn plan_window_cuts(
    times: &[i64],
    period: usize,
    geometry: CompiledWindowGeometry,
    lanes: usize,
) -> Option<Vec<usize>> {
    let total = times.len();
    let mut cuts = Vec::with_capacity(lanes + 1);
    cuts.push(0);
    for lane in 1..lanes {
        let approx = (lane * total / lanes) / period * period;
        let prev = *cuts.last().expect("cuts starts with 0");
        if let Some(cut) = snap_window_cut(times, approx, prev, period, geometry) {
            cuts.push(cut);
        }
    }
    cuts.push(total);
    (cuts.len() >= 3).then_some(cuts)
}

#[derive(Clone)]
struct FusedSliceCommon {
    record: RecordBatch,
    key_col: usize,
    time_col: usize,
    price_col: usize,
    period: usize,
    displacement: i32,
    geometry: CompiledWindowGeometry,
    watermark: Option<EventTime>,
    operator_id: Arc<str>,
    slots: Arc<[usize]>,
}

impl FusedSliceCommon {
    fn columns(&self) -> (&StringArray, &[i64], &[f64]) {
        let keys = self
            .record
            .column(self.key_col)
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("validated Utf8 key column");
        let times = self
            .record
            .column(self.time_col)
            .as_any()
            .downcast_ref::<TimestampMicrosecondArray>()
            .expect("validated TimestampMicrosecond column")
            .values();
        let prices = self
            .record
            .column(self.price_col)
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("validated Float64 price column")
            .values();
        (keys, times, prices)
    }

    fn verify_slice(
        &self,
        keys: &StringArray,
        times: &[i64],
        range: &Range<usize>,
        check: &impl Fn() -> Result<()>,
    ) -> Result<bool> {
        let keys_ok = periodic_utf8::verify_utf8_period_slice(
            keys,
            self.period,
            self.displacement,
            range.clone(),
        );
        Ok(keys_ok && ordered_times_slice(times, range.clone(), check)?)
    }
}

struct FusedWindowLane {
    common: FusedSliceCommon,
    range: Range<usize>,
    first_seed: Option<Vec<CompensatedSum>>,
}

fn run_fused_window_lane(
    job: FusedWindowLane,
    lease: &MorselLease,
) -> Result<Option<(Vec<SlabRun>, Vec<CompensatedSum>)>> {
    let (keys, times, prices) = job.common.columns();
    let check = || lease.check();
    if !job.common.verify_slice(keys, times, &job.range, &check)? {
        return Ok(None);
    }
    let Some(runs) = plan_runs_in_slice(
        times,
        job.range,
        job.common.period,
        job.common.geometry,
        job.common.watermark,
        &job.common.operator_id,
        &check,
    )?
    else {
        return Ok(None);
    };
    let sums = eval_window_chunk(
        prices,
        &runs,
        &job.common.slots,
        job.first_seed.as_deref(),
        &check,
    )?;
    Ok(Some((runs, sums)))
}

async fn execute_fused_windows_parallel(
    common: FusedSliceCommon,
    cuts: &[usize],
    first_seed: Option<Vec<CompensatedSum>>,
    context: &StreamOperatorContext<'_>,
) -> Result<Option<(Vec<SlabRun>, Vec<CompensatedSum>)>> {
    let lanes = cuts.len() - 1;
    let runner = ManagedMorselRunner::new(context.job(), Some(lanes))?;
    let operator_id = context.operator_id();
    let task_id = context.task_id();
    let mut seed = first_seed;
    let mut futures = Vec::with_capacity(lanes);
    for pair in cuts.windows(2) {
        let range = pair[0]..pair[1];
        let rows = range.len();
        let work = FusedWindowLane {
            common: common.clone(),
            range,
            first_seed: seed.take(),
        };
        let cost = MorselCost {
            rows,
            scratch_bytes: common.period * 32,
            output_bytes: rows / common.period * size_of::<CompensatedSum>(),
        };
        let morsel = ManagedMorsel::new(work, cost, run_fused_window_lane);
        futures.push(runner.execute(operator_id, task_id, morsel, |error| {
            map_worker_error(operator_id, error)
        }));
    }
    let parts = try_join_all(futures).await?;
    Ok(combine_window_lane_results(parts))
}

fn combine_window_lane_results(
    parts: Vec<Option<(Vec<SlabRun>, Vec<CompensatedSum>)>>,
) -> Option<(Vec<SlabRun>, Vec<CompensatedSum>)> {
    let mut all_runs: Vec<SlabRun> = Vec::new();
    let mut all_sums = Vec::new();
    for part in parts {
        let (runs, sums) = part?;
        if let (Some(prev), Some(next)) = (all_runs.last(), runs.first())
            && prev.end > next.start
        {
            return None;
        }
        all_runs.extend(runs);
        all_sums.extend(sums);
    }
    Some((all_runs, all_sums))
}

struct FusedSingleWindowLane {
    common: FusedSliceCommon,
    row_range: Range<usize>,
    slot_range: Range<usize>,
    window: (EventTime, EventTime),
    total_rows: usize,
    first_seed: Option<Arc<[CompensatedSum]>>,
}

fn run_fused_single_window_lane(
    job: FusedSingleWindowLane,
    lease: &MorselLease,
) -> Result<Option<Vec<CompensatedSum>>> {
    let (keys, times, prices) = job.common.columns();
    let check = || lease.check();
    if !job
        .common
        .verify_slice(keys, times, &job.row_range, &check)?
    {
        return Ok(None);
    }
    let (win_start, win_end) = job.window;
    let in_window = times[job.row_range.start] >= win_start.as_micros()
        && times[job.row_range.end - 1] < win_end.as_micros();
    if !in_window {
        return Ok(None);
    }
    let run = SlabRun {
        start: win_start,
        end: win_end,
        pos: 0,
        rows: job.total_rows,
    };
    let sums = eval_slot_lane(
        prices,
        run,
        &job.common.slots,
        job.slot_range,
        job.first_seed.as_deref(),
        &check,
    )?;
    Ok(Some(sums))
}

async fn execute_fused_single_window_parallel(
    common: FusedSliceCommon,
    window: (EventTime, EventTime),
    total_rows: usize,
    first_seed: Option<Vec<CompensatedSum>>,
    lanes: usize,
    context: &StreamOperatorContext<'_>,
) -> Result<Option<(Vec<SlabRun>, Vec<CompensatedSum>)>> {
    let width = common.period;
    let runner = ManagedMorselRunner::new(context.job(), Some(lanes))?;
    let shared_seed: Option<Arc<[CompensatedSum]>> = first_seed.map(Arc::from);
    let total_cycles = total_rows / width;
    let operator_id = context.operator_id();
    let task_id = context.task_id();
    let mut slot_ranges = Vec::with_capacity(lanes);
    let mut futures = Vec::with_capacity(lanes);
    for lane in 0..lanes {
        let row_start = (lane * total_cycles / lanes) * width;
        let row_end = ((lane + 1) * total_cycles / lanes) * width;
        let slot_start = lane * width / lanes;
        let slot_end = (lane + 1) * width / lanes;
        let slot_range = slot_start..slot_end;
        let work = FusedSingleWindowLane {
            common: common.clone(),
            row_range: row_start..row_end,
            slot_range: slot_range.clone(),
            window,
            total_rows,
            first_seed: shared_seed.clone(),
        };
        let cost = MorselCost {
            rows: (row_end - row_start).max(1),
            scratch_bytes: slot_range.len() * 32,
            output_bytes: slot_range.len() * size_of::<CompensatedSum>(),
        };
        let morsel = ManagedMorsel::new(work, cost, run_fused_single_window_lane);
        slot_ranges.push(slot_range);
        futures.push(runner.execute(operator_id, task_id, morsel, |error| {
            map_worker_error(operator_id, error)
        }));
    }
    let parts = try_join_all(futures).await?;
    let Some(lane_sums) = parts.into_iter().collect::<Option<Vec<_>>>() else {
        return Ok(None);
    };
    let run = SlabRun {
        start: window.0,
        end: window.1,
        pos: 0,
        rows: total_rows,
    };
    Ok(Some((
        vec![run],
        assemble_slot_lanes(&common.slots, &slot_ranges, &lane_sums),
    )))
}

fn assemble_slot_lanes(
    slots: &[usize],
    ranges: &[Range<usize>],
    parts: &[Vec<CompensatedSum>],
) -> Vec<CompensatedSum> {
    let width = slots.len();
    let mut slot_to_group = vec![0_usize; width];
    for (group_idx, &slot) in slots.iter().enumerate() {
        slot_to_group[slot] = group_idx;
    }
    let mut combined = vec![CompensatedSum::new(0.0); width];
    for (range, part) in ranges.iter().zip(parts) {
        for (offset, &value) in part.iter().enumerate() {
            combined[slot_to_group[range.start + offset]] = value;
        }
    }
    combined
}

enum SlabPlacement {
    Fresh,
    Append,
    ContinueLast,
}

fn classify_slab_placement(
    existing: Option<&PeriodicSumSlab>,
    groups: &[SlabGroup],
    first_window: (EventTime, EventTime),
) -> Option<SlabPlacement> {
    let Some(slab) = existing else {
        return Some(SlabPlacement::Fresh);
    };
    if !slab.same_groups(groups) {
        return None;
    }
    let Some((last_start, last_end)) = slab.last_window() else {
        return Some(SlabPlacement::Append);
    };
    if first_window.0 > last_start {
        Some(SlabPlacement::Append)
    } else if first_window.0 == last_start && first_window.1 == last_end {
        Some(SlabPlacement::ContinueLast)
    } else {
        None
    }
}

struct SlabHeader {
    record: RecordBatch,
    period: usize,
    displacement: i32,
    total_rows: usize,
    groups: Vec<SlabGroup>,
    first_window: (EventTime, EventTime),
    last_window: (EventTime, EventTime),
    placement: SlabPlacement,
}

impl WindowAggregateOperator {
    fn supports_slab_columns(&self, columns: &RecordColumns<'_>) -> bool {
        !self.use_rowwise_kernel()
            && matches!(self.spec.geometry, WindowGeometry::Tumbling { .. })
            && columns.event_time.unit == TimeUnit::Microsecond
            && columns.event_time.nulls.is_none()
            && self
                .spec
                .aggregates
                .first()
                .is_some_and(|agg| agg.function == AggregateFunction::Sum)
    }

    fn slab_sum_columns<'a>(
        &self,
        columns: &RecordColumns<'a>,
    ) -> Option<(&'a StringArray, &'a Float64Array)> {
        if !self.supports_slab_columns(columns) {
            return None;
        }
        match (columns.groups.as_slice(), columns.aggregates.as_slice()) {
            ([(group_col, _)], [(operand, _)]) => match (group_col.values, operand.values) {
                (TypedValues::Utf8(keys), TypedValues::Float64(prices))
                    if keys.null_count() == 0 && prices.null_count() == 0 =>
                {
                    Some((keys, prices))
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn periodic_key_span(keys: &StringArray) -> Option<(usize, i32)> {
        let period = periodic_utf8::utf8_period_candidate(keys)?;
        let offsets = keys.value_offsets();
        let displacement = offsets[period] - offsets[0];
        (keys.len().is_multiple_of(period) && displacement > 0).then_some((period, displacement))
    }

    fn inspect_slab_header(
        &self,
        batch: &Batch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<Option<SlabHeader>> {
        let [record] = batch.table_payload()?.batches() else {
            return Ok(None);
        };
        if !self.state.accumulators.is_empty() {
            return Ok(None);
        }
        let columns =
            RecordColumns::new(record, &self.spec, &self.compiled, context.operator_id())?;
        let Some((keys, (period, displacement))) = self
            .slab_sum_columns(&columns)
            .and_then(|(keys, _)| Self::periodic_key_span(keys).map(|span| (keys, span)))
        else {
            return Ok(None);
        };
        let Some(groups) = build_sorted_groups(
            &columns,
            keys,
            period,
            context.operator_id(),
            &self.spec.group_by,
        )?
        else {
            return Ok(None);
        };
        self.resolve_header_bounds(
            record,
            columns.event_time.values,
            period,
            displacement,
            groups,
            context,
        )
    }

    fn resolve_header_bounds(
        &self,
        record: &RecordBatch,
        times: &[i64],
        period: usize,
        displacement: i32,
        groups: Vec<SlabGroup>,
        context: &StreamOperatorContext<'_>,
    ) -> Result<Option<SlabHeader>> {
        let mut cache = None;
        let mut plan = AssignmentPlan::default();
        let id = context.operator_id();
        let wm = context.input_watermark();
        let Some(first_window) = resolve_window_bounds(
            times[0],
            self.compiled.geometry,
            wm,
            id,
            &mut cache,
            &mut plan,
        )?
        else {
            return Ok(None);
        };
        let Some(last_window) = resolve_window_bounds(
            times[times.len() - 1],
            self.compiled.geometry,
            wm,
            id,
            &mut cache,
            &mut plan,
        )?
        else {
            return Ok(None);
        };
        if self
            .state
            .last_input_watermark
            .is_some_and(|last_wm| first_window.1 <= last_wm)
        {
            return Ok(None);
        }
        let Some(placement) =
            classify_slab_placement(self.state.periodic_slab.as_ref(), &groups, first_window)
        else {
            return Ok(None);
        };
        Ok(Some(SlabHeader {
            record: record.clone(),
            period,
            displacement,
            total_rows: times.len(),
            groups,
            first_window,
            last_window,
            placement,
        }))
    }

    fn execute_slab_serial(
        &self,
        header: &SlabHeader,
        slots: &[usize],
        first_seed: Option<&[CompensatedSum]>,
        context: &StreamOperatorContext<'_>,
    ) -> Result<Option<(Vec<SlabRun>, Vec<CompensatedSum>)>> {
        let keys = header
            .record
            .column(self.compiled.group_columns[0].index)
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("validated Utf8 key column");
        let times = header
            .record
            .column(self.compiled.event_time_index)
            .as_any()
            .downcast_ref::<TimestampMicrosecondArray>()
            .expect("validated TimestampMicrosecond column")
            .values();
        let prices = header
            .record
            .column(self.compiled.aggregates[0].input_index)
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("validated Float64 price column")
            .values();
        let check = || context.check_cancelled();
        if periodic_utf8::repeated_utf8_period(keys) != Some(header.period)
            || !ordered_times_slice(times, 0..header.total_rows, &check)?
        {
            return Ok(None);
        }
        let Some(runs) = plan_runs_in_slice(
            times,
            0..header.total_rows,
            header.period,
            self.compiled.geometry,
            context.input_watermark(),
            context.operator_id(),
            &check,
        )?
        else {
            return Ok(None);
        };
        let sums = eval_window_chunk(prices, &runs, slots, first_seed, &check)?;
        Ok(Some((runs, sums)))
    }

    async fn execute_slab_header(
        &self,
        header: &SlabHeader,
        slots: Arc<[usize]>,
        first_seed: Option<Vec<CompensatedSum>>,
        context: &StreamOperatorContext<'_>,
    ) -> Result<Option<(Vec<SlabRun>, Vec<CompensatedSum>)>> {
        let lanes = parallel_lanes(header.total_rows, context);
        if lanes < 2 {
            return self.execute_slab_serial(header, &slots, first_seed.as_deref(), context);
        }
        let common = FusedSliceCommon {
            record: header.record.clone(),
            key_col: self.compiled.group_columns[0].index,
            time_col: self.compiled.event_time_index,
            price_col: self.compiled.aggregates[0].input_index,
            period: header.period,
            displacement: header.displacement,
            geometry: self.compiled.geometry,
            watermark: context.input_watermark(),
            operator_id: Arc::from(context.operator_id()),
            slots: Arc::clone(&slots),
        };
        if header.first_window == header.last_window {
            let slot_lanes = lanes.min(MAX_SLOT_LANES);
            if header.period >= slot_lanes * 2 {
                return execute_fused_single_window_parallel(
                    common,
                    header.first_window,
                    header.total_rows,
                    first_seed,
                    slot_lanes,
                    context,
                )
                .await;
            }
        } else {
            let times = header
                .record
                .column(self.compiled.event_time_index)
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()
                .expect("validated TimestampMicrosecond column")
                .values();
            if let Some(cuts) =
                plan_window_cuts(times, header.period, self.compiled.geometry, lanes)
            {
                return execute_fused_windows_parallel(common, &cuts, first_seed, context).await;
            }
        }
        self.execute_slab_serial(header, &slots, first_seed.as_deref(), context)
    }

    fn check_slab_budget(
        &self,
        groups: &[SlabGroup],
        period: usize,
        new_windows: usize,
    ) -> Option<u64> {
        let bytes_per_window = groups
            .iter()
            .map(|group| group.bytes)
            .fold(0_u64, u64::saturating_add);
        let next_rows = logical_length(self.live_row_count())
            .saturating_add(logical_length(new_windows).saturating_mul(logical_length(period)));
        let next_bytes = self
            .state
            .accumulator_bytes
            .saturating_add(logical_length(new_windows).saturating_mul(bytes_per_window));
        self.state_budget
            .allows(next_rows, next_bytes)
            .then_some(next_bytes)
    }

    fn install_slab_computed(
        &mut self,
        groups: Vec<SlabGroup>,
        runs: &[SlabRun],
        computed: &[CompensatedSum],
        has_continuation: bool,
        next_bytes: u64,
        context: &StreamOperatorContext<'_>,
    ) -> Result<bool> {
        let slab = if let Some(slab) = self.state.periodic_slab.as_mut() {
            slab
        } else {
            let Some(fresh) = PeriodicSumSlab::new(groups) else {
                return Ok(false);
            };
            self.state.periodic_slab.insert(fresh)
        };
        slab.append_computed(runs, computed, has_continuation);
        context.record_window_metrics(0, None, 0)?;
        self.install_context_identity(context);
        self.state.accumulator_bytes = next_bytes;
        Ok(true)
    }

    pub(super) async fn try_periodic_slab_batch(
        &mut self,
        batch: &Batch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<bool> {
        let Some(header) = self.inspect_slab_header(batch, context)? else {
            return Ok(false);
        };
        let has_continuation = matches!(header.placement, SlabPlacement::ContinueLast);
        let first_seed = has_continuation.then(|| {
            self.state
                .periodic_slab
                .as_ref()
                .expect("continuation requires existing slab")
                .last_window_sums()
                .to_vec()
        });
        let slots: Arc<[usize]> = header.groups.iter().map(|g| g.slot).collect();
        let Some((runs, computed)) = self
            .execute_slab_header(&header, slots, first_seed, context)
            .await?
        else {
            return Ok(false);
        };
        let new_windows = runs.len() - usize::from(has_continuation);
        let Some(next_bytes) = self.check_slab_budget(&header.groups, header.period, new_windows)
        else {
            return Ok(false);
        };
        self.install_slab_computed(
            header.groups,
            &runs,
            &computed,
            has_continuation,
            next_bytes,
            context,
        )
    }

    pub(super) async fn emit_slab_closed(
        &mut self,
        watermark: Option<EventTime>,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<SlabEmitOutcome> {
        let Some(slab) = self.state.periodic_slab.as_ref() else {
            return Ok(SlabEmitOutcome::Emitted);
        };
        let closed_windows = slab.closed_window_count(watermark);
        if closed_windows == 0 {
            return Ok(SlabEmitOutcome::Emitted);
        }
        let Some(chunk_windows) = slab.whole_window_chunk_capacity(context.output_budget()) else {
            return Ok(SlabEmitOutcome::NeedsMaterialize);
        };
        let id = context.operator_id();
        crate::operator::output_chunk::validate_output_sequence_range(
            id,
            self.state.next_output_sequence,
            closed_windows.div_ceil(chunk_windows),
        )?;
        self.deliver_slab_chunks(closed_windows, chunk_windows, id, output)
            .await?;
        let slab = self
            .state
            .periodic_slab
            .as_mut()
            .expect("slab remains live after emission");
        let released = logical_length(closed_windows).saturating_mul(slab.bytes_per_window);
        slab.drop_prefix(closed_windows);
        self.state.accumulator_bytes = self.state.accumulator_bytes.saturating_sub(released);
        Ok(SlabEmitOutcome::Emitted)
    }

    async fn deliver_slab_chunks(
        &mut self,
        closed_windows: usize,
        chunk_windows: usize,
        operator_id: &str,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        let schema = self.output_ports[0]
            .schema()
            .expect("window output always has an exact schema");
        let mut emitted = 0;
        while emitted < closed_windows {
            let count = (closed_windows - emitted).min(chunk_windows);
            let batch = self
                .state
                .periodic_slab
                .as_mut()
                .expect("slab remains live during emission")
                .build_chunk_batch(
                    emitted,
                    count,
                    schema,
                    operator_id,
                    self.state.next_output_sequence,
                )?;
            output.emit("output", batch).await?;
            self.state.next_output_sequence += 1;
            emitted += count;
        }
        Ok(())
    }
}
