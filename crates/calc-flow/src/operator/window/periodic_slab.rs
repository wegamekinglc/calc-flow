//! Dense columnar slab and fused 1-pass multi-lane parallel execution for
//! periodic UTF-8 tumbling multi-aggregate windows.
//!
//! Keeps open windows in flat row-major typed column storage in canonical
//! `WindowKey` order (`(window_start, window_end, stable_group_key)`), shares
//! one periodicity/order verification pass across all aggregates on `morsel_pool`,
//! caches the repeated output `StringArray` template, avoids `BTreeMap`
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
    AccumulatorRow, AssignmentPlan, Batch, CalcFlowError, CompensatedSum, CompiledWindowGeometry,
    EventTime, ManagedMorsel, MorselCost, MorselLease, RecordColumns, Result, ScalarValue,
    StreamCollector, StreamOperatorContext, TypedValues, WINDOW_AGGREGATE_BYTES,
    WINDOW_ENTRY_BASE_BYTES, WINDOW_GROUP_VALUE_BYTES, WindowAggregateOperator, WindowGeometry,
    WindowKey, encode_group_key, internal_error, latest_window_start, logical_length,
    operator_error,
    periodic_slab_columns::{
        FloatColKind, FloatColumnData, SlabColKind, SlabColumnState, assemble_slot_lanes,
        eval_columns_slot_lane, eval_columns_window_chunk,
    },
    plan_assignments,
};
use crate::{
    BatchMetadata, EdgeBudget, operator::periodic_utf8,
    runtime::streaming::morsel_pool::ManagedMorselRunner,
};

pub(super) const BLOCK_ROWS: usize = 4_096;
const MIN_PARALLEL_ROWS: usize = 65_536;
const MAX_WINDOW_LANES: usize = 8;
const MAX_SLOT_LANES: usize = 4;
const MAX_CACHED_KEY_ROWS: usize = 262_144;
const OFFSET_BYTES: usize = size_of::<i32>();

const fn fixed_row_bytes(agg_count: usize) -> usize {
    (2 + agg_count) * size_of::<i64>() + OFFSET_BYTES
}

pub(super) struct SlabGroup {
    slot: usize,
    raw: Box<str>,
    stable_key: Arc<[u8]>,
    bytes: u64,
}

#[derive(Clone, Copy)]
pub(super) struct SlabRun {
    pub(super) start: EventTime,
    pub(super) end: EventTime,
    pub(super) pos: usize,
    pub(super) rows: usize,
}

const EXACT_SCALE: f64 = 1024.0;
const MAX_EXACT_SCALED_SUM: f64 = 4_503_599_627_370_496.0;

#[allow(
    clippy::cast_precision_loss,
    reason = "conservative exact-binary64 upper bound"
)]
fn exact_abs_limit(max_terms: usize) -> f64 {
    (MAX_EXACT_SCALED_SUM / EXACT_SCALE) / max_terms.max(1) as f64
}

#[allow(
    clippy::float_cmp,
    reason = "exact binary fraction check requires strict IEEE-754 equality with trunc"
)]
#[inline]
fn is_exact_f64(v: f64, max_abs: f64) -> bool {
    (v * EXACT_SCALE).trunc() == v * EXACT_SCALE && v.abs() <= max_abs
}

#[allow(
    clippy::needless_bitwise_bool,
    reason = "branchless chunk checks enable SIMD vectorization across values"
)]
fn slice_all_exact_f64(values: &[f64], max_abs: f64) -> bool {
    let (chunks, tail) = values.as_chunks::<8>();
    for c in chunks {
        let ok = is_exact_f64(c[0], max_abs)
            & is_exact_f64(c[1], max_abs)
            & is_exact_f64(c[2], max_abs)
            & is_exact_f64(c[3], max_abs)
            & is_exact_f64(c[4], max_abs)
            & is_exact_f64(c[5], max_abs)
            & is_exact_f64(c[6], max_abs)
            & is_exact_f64(c[7], max_abs);
        if !ok {
            return false;
        }
    }
    tail.iter().all(|&v| is_exact_f64(v, max_abs))
}

#[cfg(test)]
pub(super) static EXACT_SUM_FAST_HITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Dense row-major multi-aggregate accumulator slab for periodic tumbling windows.
pub(super) struct PeriodicSlab {
    groups: Vec<SlabGroup>,
    cycle_bytes: Vec<u8>,
    cycle_lengths: Vec<i32>,
    cycle_total_bytes: usize,
    bytes_per_window: u64,
    windows: Vec<(EventTime, EventTime)>,
    columns: Vec<SlabColumnState>,
    head: usize,
    cached_key_windows: usize,
    cached_keys: Option<ArrayRef>,
}

pub(super) enum SlabEmitOutcome {
    Emitted,
    NeedsMaterialize,
}

impl PeriodicSlab {
    fn new(groups: Vec<SlabGroup>, specs: &[(usize, SlabColKind)]) -> Option<Self> {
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
        let columns = specs.iter().map(|&(_, kind)| kind.empty_state()).collect();
        Some(Self {
            groups,
            cycle_bytes,
            cycle_lengths,
            cycle_total_bytes,
            bytes_per_window,
            windows: Vec::new(),
            columns,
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

    fn last_window_seed(&self) -> Vec<SlabColumnState> {
        let width = self.width();
        self.columns
            .iter()
            .map(|col| col.last_window_seed(width))
            .collect()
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
        let row_bytes = fixed_row_bytes(self.columns.len());
        let window_bytes = width
            .checked_mul(row_bytes)?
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
            for col in &mut self.columns {
                col.clear();
            }
            self.head = 0;
            return;
        }
        if self.head * 2 >= self.windows.len() {
            let width = self.width();
            let head_cells = self.head * width;
            self.windows.copy_within(self.head.., 0);
            self.windows.truncate(self.windows.len() - self.head);
            let live_cells = self.windows.len() * width;
            for col in &mut self.columns {
                col.compact_prefix(head_cells, live_cells);
            }
            self.head = 0;
        }
    }

    fn append_computed(
        &mut self,
        runs: &[SlabRun],
        computed: &[SlabColumnState],
        has_continuation: bool,
    ) {
        let width = self.width();
        if self.live_windows() == 0 {
            self.windows.clear();
            for col in &mut self.columns {
                col.clear();
            }
            self.head = 0;
        }
        for (dst, src) in self.columns.iter_mut().zip(computed) {
            dst.append_computed(src, width, has_continuation);
        }
        let new_runs = if has_continuation { &runs[1..] } else { runs };
        self.windows
            .extend(new_runs.iter().map(|run| (run.start, run.end)));
    }

    pub(super) fn snapshot_materialized(&self) -> Vec<(WindowKey, AccumulatorRow)> {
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
                let aggregates = self
                    .columns
                    .iter()
                    .map(|col| col.materialize_at(row_base + g))
                    .collect();
                let row = AccumulatorRow {
                    group_values: Arc::clone(&group_values[g]),
                    aggregates,
                };
                entries.push((key, row));
            }
        }
        entries
    }

    pub(super) fn into_materialized(self) -> Vec<(WindowKey, AccumulatorRow)> {
        self.snapshot_materialized()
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
        let cell_start = (self.head + win_offset) * width;
        let (starts, ends) = build_timestamp_arrays(win_slice, width, rows);
        let mut arrays: Vec<ArrayRef> = Vec::with_capacity(3 + self.columns.len());
        arrays.push(starts);
        arrays.push(ends);
        arrays.push(keys);
        for col in &self.columns {
            arrays.push(col.build_output_array(cell_start, rows));
        }
        let record = RecordBatch::try_new(Arc::clone(schema), arrays).map_err(|error| {
            operator_error(
                operator_id,
                &format!("window output RecordBatch construction failed: {error}"),
            )
        })?;
        let metadata = BatchMetadata::new(operator_id, sequence, BTreeMap::new())?;
        let batch = Batch::table(vec![record], metadata)?;
        let expected = rows * fixed_row_bytes(self.columns.len())
            + win_count * self.cycle_total_bytes
            + OFFSET_BYTES;
        if batch.estimated_bytes()? != expected {
            return Err(internal_error("window slab output charge mismatch"));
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

fn slab_group_bytes(key_len: usize, raw_len: usize, agg_count: usize) -> u64 {
    WINDOW_ENTRY_BASE_BYTES
        .saturating_add(logical_length(key_len))
        .saturating_add(WINDOW_GROUP_VALUE_BYTES)
        .saturating_add(logical_length(raw_len))
        .saturating_add(logical_length(agg_count).saturating_mul(WINDOW_AGGREGATE_BYTES))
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
    agg_count: usize,
    operator_id: &str,
    group_names: &[String],
) -> Result<Option<Vec<SlabGroup>>> {
    let mut groups = Vec::with_capacity(period);
    let mut encoded = Vec::new();
    for slot in 0..period {
        encode_group_key(columns, slot, operator_id, group_names, &mut encoded)?;
        let raw = keys.value(slot);
        let bytes = slab_group_bytes(encoded.len(), raw.len(), agg_count);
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

pub(super) struct SoaScratch {
    pub(super) sums: Vec<f64>,
    pub(super) corrs: Vec<f64>,
    saved_sums: Vec<f64>,
    saved_corrs: Vec<f64>,
}

impl SoaScratch {
    pub(super) fn new(len: usize) -> Self {
        Self {
            sums: vec![0.0; len],
            corrs: vec![0.0; len],
            saved_sums: vec![0.0; len],
            saved_corrs: vec![0.0; len],
        }
    }

    pub(super) fn reset_zero(&mut self) {
        self.sums.fill(0.0);
        self.corrs.fill(0.0);
    }

    pub(super) fn seed_slots(&mut self, slots: &[usize], seed: &[CompensatedSum]) {
        for (&slot, acc) in slots.iter().zip(seed) {
            self.sums[slot] = acc.sum;
            self.corrs[slot] = acc.correction;
        }
    }

    pub(super) fn seed_range(
        &mut self,
        slot_range: Range<usize>,
        slots: &[usize],
        seed: &[CompensatedSum],
    ) {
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

    pub(super) fn add_cycles(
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
    let workers = tokio::runtime::Handle::try_current()
        .map_or(1, |handle| handle.metrics().num_workers())
        .min(context.job().morsel_worker_count());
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
    agg_specs: Arc<[(usize, SlabColKind)]>,
    period: usize,
    displacement: i32,
    geometry: CompiledWindowGeometry,
    watermark: Option<EventTime>,
    operator_id: Arc<str>,
    slots: Arc<[usize]>,
}

impl FusedSliceCommon {
    fn key_and_time(&self) -> (&StringArray, &[i64]) {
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
        (keys, times)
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

type ComputedSlab = (Vec<SlabRun>, Vec<SlabColumnState>);

struct FusedWindowLane {
    common: FusedSliceCommon,
    range: Range<usize>,
    first_seed: Option<Vec<SlabColumnState>>,
}

fn run_fused_window_lane(
    job: FusedWindowLane,
    lease: &MorselLease,
) -> Result<Option<ComputedSlab>> {
    let (keys, times) = job.common.key_and_time();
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
    let Some(cols) = eval_columns_window_chunk(
        &job.common.record,
        &job.common.agg_specs,
        &runs,
        &job.common.slots,
        job.first_seed.as_deref(),
        &check,
    )?
    else {
        return Ok(None);
    };
    Ok(Some((runs, cols)))
}

async fn execute_fused_windows_parallel(
    common: FusedSliceCommon,
    cuts: &[usize],
    first_seed: Option<Vec<SlabColumnState>>,
    context: &StreamOperatorContext<'_>,
) -> Result<Option<ComputedSlab>> {
    let lanes = cuts.len() - 1;
    let runner = ManagedMorselRunner::new(context.job(), Some(lanes))?;
    let operator_id = context.operator_id();
    let task_id = context.task_id();
    let agg_count = common.agg_specs.len();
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
            scratch_bytes: common.period * 32 * agg_count,
            output_bytes: rows / common.period * size_of::<CompensatedSum>() * agg_count,
        };
        let morsel = ManagedMorsel::new(work, cost, run_fused_window_lane);
        futures.push(runner.execute(operator_id, task_id, morsel, |error| {
            map_worker_error(operator_id, error)
        }));
    }
    let parts = try_join_all(futures).await?;
    Ok(combine_window_lane_results(parts))
}

fn combine_window_lane_results(parts: Vec<Option<ComputedSlab>>) -> Option<ComputedSlab> {
    let mut all_runs: Vec<SlabRun> = Vec::new();
    let mut all_cols: Vec<SlabColumnState> = Vec::new();
    for part in parts {
        let (runs, cols) = part?;
        if let (Some(prev), Some(next)) = (all_runs.last(), runs.first())
            && prev.end > next.start
        {
            return None;
        }
        all_runs.extend(runs);
        if all_cols.is_empty() {
            all_cols = cols;
        } else {
            for (dst, src) in all_cols.iter_mut().zip(cols) {
                dst.extend_from(src);
            }
        }
    }
    Some((all_runs, all_cols))
}

struct FusedSingleWindowLane {
    common: FusedSliceCommon,
    row_range: Range<usize>,
    slot_range: Range<usize>,
    window: (EventTime, EventTime),
    total_rows: usize,
    first_seed: Option<Arc<[SlabColumnState]>>,
}

fn run_fused_single_window_lane(
    job: FusedSingleWindowLane,
    lease: &MorselLease,
) -> Result<Option<Vec<SlabColumnState>>> {
    let (keys, times) = job.common.key_and_time();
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
    eval_columns_slot_lane(
        &job.common.record,
        &job.common.agg_specs,
        run,
        &job.common.slots,
        job.slot_range,
        job.first_seed.as_deref(),
        &check,
    )
}

struct RowPartitionedExactLane {
    common: FusedSliceCommon,
    row_range: Range<usize>,
    window: (EventTime, EventTime),
    max_abs: f64,
}

fn sum_exact_row_slice(
    values: &[f64],
    width: usize,
    max_abs: f64,
    check: &impl Fn() -> Result<()>,
) -> Result<Option<Vec<f64>>> {
    let mut sums = vec![0.0_f64; width];
    let block_rows = (BLOCK_ROWS / width).max(1) * width;
    for block in values.chunks(block_rows) {
        check()?;
        if !slice_all_exact_f64(block, max_abs) {
            return Ok(None);
        }
        for cycle in block.chunks_exact(width) {
            for (dst, &v) in sums.iter_mut().zip(cycle) {
                *dst += v;
            }
        }
    }
    Ok(Some(sums))
}

fn eval_exact_lane_cols(
    job: &RowPartitionedExactLane,
    check: &impl Fn() -> Result<()>,
) -> Result<Option<Vec<Vec<f64>>>> {
    let mut per_col = Vec::with_capacity(job.common.agg_specs.len());
    for &(col_idx, kind) in job.common.agg_specs.iter() {
        let SlabColKind::Float(FloatColKind::Sum | FloatColKind::Avg) = kind else {
            per_col.push(Vec::new());
            continue;
        };
        let vals = &job
            .common
            .record
            .column(col_idx)
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("validated Float64 slab column")
            .values()[job.row_range.clone()];
        let Some(sums) = sum_exact_row_slice(vals, job.common.period, job.max_abs, check)? else {
            return Ok(None);
        };
        per_col.push(sums);
    }
    Ok(Some(per_col))
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "ManagedMorsel worker callback takes job by value"
)]
fn run_row_partitioned_exact_lane(
    job: RowPartitionedExactLane,
    lease: &MorselLease,
) -> Result<Option<Vec<Vec<f64>>>> {
    let (keys, times) = job.common.key_and_time();
    let check = || lease.check();
    let (win_start, win_end) = job.window;
    let valid = job
        .common
        .verify_slice(keys, times, &job.row_range, &check)?
        && times[job.row_range.start] >= win_start.as_micros()
        && times[job.row_range.end - 1] < win_end.as_micros();
    if !valid {
        return Ok(None);
    }
    eval_exact_lane_cols(&job, &check)
}

fn seed_max_exact_abs(seeds: &[SlabColumnState]) -> Option<f64> {
    let max_limit = MAX_EXACT_SCALED_SUM / EXACT_SCALE;
    let mut max_abs = 0.0_f64;
    for seed in seeds {
        let SlabColumnState::Float(fdata) = seed else {
            continue;
        };
        let (FloatColumnData::Sum(sums) | FloatColumnData::Avg { sums, .. }) = fdata else {
            return None;
        };
        for s in sums {
            if s.correction != 0.0 || !is_exact_f64(s.sum, max_limit) {
                return None;
            }
            max_abs = max_abs.max(s.sum.abs());
        }
    }
    Some(max_abs)
}

fn exact_seed_headroom(
    agg_specs: &[(usize, SlabColKind)],
    first_seed: Option<&[SlabColumnState]>,
    total_cycles: usize,
) -> Option<f64> {
    let supported = agg_specs.iter().all(|&(_, kind)| {
        matches!(
            kind,
            SlabColKind::Float(FloatColKind::Sum | FloatColKind::Avg) | SlabColKind::Count
        )
    });
    if !supported
        || !agg_specs
            .iter()
            .any(|&(_, k)| matches!(k, SlabColKind::Float(_)))
    {
        return None;
    }
    let max_seed_abs = match first_seed {
        Some(seeds) => seed_max_exact_abs(seeds)?,
        None => 0.0,
    };
    let remaining = (MAX_EXACT_SCALED_SUM / EXACT_SCALE) - max_seed_abs;
    if remaining <= 0.0 {
        return None;
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "conservative exact-binary64 upper bound"
    )]
    let limit = (remaining / total_cycles.max(1) as f64).min(exact_abs_limit(total_cycles));
    Some(limit)
}

fn add_window_counts(prev: Option<&[u64]>, width: usize, cycles_u64: u64) -> Option<Vec<u64>> {
    match prev {
        Some(counts) => counts.iter().map(|&c| c.checked_add(cycles_u64)).collect(),
        None => Some(vec![cycles_u64; width]),
    }
}

fn finish_exact_float_col(
    fkind: FloatColKind,
    slots: &[usize],
    seed: Option<&SlabColumnState>,
    lane_parts: &[Vec<Vec<f64>>],
    col_idx: usize,
    cycles_u64: u64,
) -> Option<SlabColumnState> {
    let width = slots.len();
    let mut sums = vec![0.0_f64; width];
    for part in lane_parts {
        for (dst, &v) in sums.iter_mut().zip(&part[col_idx]) {
            *dst += v;
        }
    }
    let (prev_sums, prev_counts) = match seed {
        Some(SlabColumnState::Float(FloatColumnData::Sum(v))) => (Some(v.as_slice()), None),
        Some(SlabColumnState::Float(FloatColumnData::Avg { sums: v, counts })) => {
            (Some(v.as_slice()), Some(counts.as_slice()))
        }
        _ => (None, None),
    };
    let comp: Vec<CompensatedSum> = slots
        .iter()
        .enumerate()
        .map(|(g, &slot)| CompensatedSum::new(prev_sums.map_or(0.0, |p| p[g].sum) + sums[slot]))
        .collect();
    if fkind == FloatColKind::Sum {
        Some(SlabColumnState::Float(FloatColumnData::Sum(comp)))
    } else {
        let counts = add_window_counts(prev_counts, width, cycles_u64)?;
        Some(SlabColumnState::Float(FloatColumnData::Avg {
            sums: comp,
            counts,
        }))
    }
}

fn finish_row_partitioned_exact_columns(
    common: &FusedSliceCommon,
    first_seed: Option<&[SlabColumnState]>,
    lane_parts: &[Vec<Vec<f64>>],
    total_cycles: usize,
) -> Option<Vec<SlabColumnState>> {
    let cycles_u64 = u64::try_from(total_cycles).ok()?;
    let mut out = Vec::with_capacity(common.agg_specs.len());
    for (col_idx, &(_, kind)) in common.agg_specs.iter().enumerate() {
        let seed = first_seed.map(|s| &s[col_idx]);
        let col = match kind {
            SlabColKind::Count => {
                let prev = match seed {
                    Some(SlabColumnState::Count(c)) => Some(c.as_slice()),
                    _ => None,
                };
                SlabColumnState::Count(add_window_counts(prev, common.period, cycles_u64)?)
            }
            SlabColKind::Float(fkind @ (FloatColKind::Sum | FloatColKind::Avg)) => {
                finish_exact_float_col(fkind, &common.slots, seed, lane_parts, col_idx, cycles_u64)?
            }
            _ => return None,
        };
        out.push(col);
    }
    Some(out)
}

async fn try_execute_single_window_row_partitioned(
    common: &FusedSliceCommon,
    window: (EventTime, EventTime),
    total_rows: usize,
    first_seed: Option<&[SlabColumnState]>,
    lanes: usize,
    context: &StreamOperatorContext<'_>,
) -> Result<Option<ComputedSlab>> {
    let width = common.period;
    let total_cycles = total_rows / width;
    let Some(max_abs) = exact_seed_headroom(&common.agg_specs, first_seed, total_cycles) else {
        return Ok(None);
    };
    let runner = ManagedMorselRunner::new(context.job(), Some(lanes))?;
    let operator_id = context.operator_id();
    let task_id = context.task_id();
    let agg_count = common.agg_specs.len();
    let mut futures = Vec::with_capacity(lanes);
    for lane in 0..lanes {
        let row_start = (lane * total_cycles / lanes) * width;
        let row_end = ((lane + 1) * total_cycles / lanes) * width;
        let work = RowPartitionedExactLane {
            common: common.clone(),
            row_range: row_start..row_end,
            window,
            max_abs,
        };
        let cost = MorselCost {
            rows: (row_end - row_start).max(1),
            scratch_bytes: width * size_of::<f64>() * agg_count,
            output_bytes: width * size_of::<f64>() * agg_count,
        };
        let morsel = ManagedMorsel::new(work, cost, run_row_partitioned_exact_lane);
        futures.push(runner.execute(operator_id, task_id, morsel, |error| {
            map_worker_error(operator_id, error)
        }));
    }
    let parts = try_join_all(futures).await?;
    let Some(lane_parts) = parts.into_iter().collect::<Option<Vec<_>>>() else {
        return Ok(None);
    };
    let Some(cols) =
        finish_row_partitioned_exact_columns(common, first_seed, &lane_parts, total_cycles)
    else {
        return Ok(None);
    };
    #[cfg(test)]
    EXACT_SUM_FAST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let run = SlabRun {
        start: window.0,
        end: window.1,
        pos: 0,
        rows: total_rows,
    };
    Ok(Some((vec![run], cols)))
}

async fn execute_fused_single_window_parallel(
    common: FusedSliceCommon,
    window: (EventTime, EventTime),
    total_rows: usize,
    first_seed: Option<Vec<SlabColumnState>>,
    lanes: usize,
    context: &StreamOperatorContext<'_>,
) -> Result<Option<ComputedSlab>> {
    if let Some(hit) = try_execute_single_window_row_partitioned(
        &common,
        window,
        total_rows,
        first_seed.as_deref(),
        lanes,
        context,
    )
    .await?
    {
        return Ok(Some(hit));
    }
    let width = common.period;
    let agg_count = common.agg_specs.len();
    let runner = ManagedMorselRunner::new(context.job(), Some(lanes))?;
    let shared_seed: Option<Arc<[SlabColumnState]>> = first_seed.map(Arc::from);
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
            scratch_bytes: slot_range.len() * 32 * agg_count,
            output_bytes: slot_range.len() * size_of::<CompensatedSum>() * agg_count,
        };
        let morsel = ManagedMorsel::new(work, cost, run_fused_single_window_lane);
        slot_ranges.push(slot_range);
        futures.push(runner.execute(operator_id, task_id, morsel, |error| {
            map_worker_error(operator_id, error)
        }));
    }
    let parts = try_join_all(futures).await?;
    let Some(lane_cols) = parts.into_iter().collect::<Option<Vec<_>>>() else {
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
        assemble_slot_lanes(&common.slots, &slot_ranges, lane_cols),
    )))
}

enum SlabPlacement {
    Fresh,
    Append,
    ContinueLast,
}

fn classify_slab_placement(
    existing: Option<&PeriodicSlab>,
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

struct SlabHeaderLayout {
    period: usize,
    displacement: i32,
    groups: Vec<SlabGroup>,
    agg_specs: Arc<[(usize, SlabColKind)]>,
}

struct SlabInstall<'a> {
    groups: Vec<SlabGroup>,
    agg_specs: &'a [(usize, SlabColKind)],
    runs: &'a [SlabRun],
    computed: &'a [SlabColumnState],
    has_continuation: bool,
    next_bytes: u64,
}

struct SlabHeader {
    record: RecordBatch,
    period: usize,
    displacement: i32,
    total_rows: usize,
    groups: Vec<SlabGroup>,
    agg_specs: Arc<[(usize, SlabColKind)]>,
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
            && !self.spec.aggregates.is_empty()
    }

    fn slab_columns<'a>(
        &self,
        columns: &RecordColumns<'a>,
    ) -> Option<(&'a StringArray, Vec<(usize, SlabColKind)>)> {
        if !self.supports_slab_columns(columns) {
            return None;
        }
        let [(group_col, _)] = columns.groups.as_slice() else {
            return None;
        };
        let TypedValues::Utf8(keys) = group_col.values else {
            return None;
        };
        if keys.null_count() != 0 {
            return None;
        }
        let mut specs = Vec::with_capacity(self.spec.aggregates.len());
        for ((agg, compiled), (operand, _)) in self
            .spec
            .aggregates
            .iter()
            .zip(&self.compiled.aggregates)
            .zip(&columns.aggregates)
        {
            let kind = SlabColKind::classify(agg.function, operand)?;
            specs.push((compiled.input_index, kind));
        }
        Some((keys, specs))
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
        let Some((keys, agg_specs)) = self.slab_columns(&columns) else {
            return Ok(None);
        };
        let Some((period, displacement)) = Self::periodic_key_span(keys) else {
            return Ok(None);
        };
        let Some(groups) = build_sorted_groups(
            &columns,
            keys,
            period,
            agg_specs.len(),
            context.operator_id(),
            &self.spec.group_by,
        )?
        else {
            return Ok(None);
        };
        self.resolve_header_bounds(
            record,
            columns.event_time.values,
            SlabHeaderLayout {
                period,
                displacement,
                groups,
                agg_specs: Arc::from(agg_specs),
            },
            context,
        )
    }

    fn resolve_header_bounds(
        &self,
        record: &RecordBatch,
        times: &[i64],
        layout: SlabHeaderLayout,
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
        let Some(placement) = classify_slab_placement(
            self.state.periodic_slab.as_ref(),
            &layout.groups,
            first_window,
        ) else {
            return Ok(None);
        };
        Ok(Some(SlabHeader {
            record: record.clone(),
            period: layout.period,
            displacement: layout.displacement,
            total_rows: times.len(),
            groups: layout.groups,
            agg_specs: layout.agg_specs,
            first_window,
            last_window,
            placement,
        }))
    }

    fn execute_slab_serial(
        &self,
        header: &SlabHeader,
        slots: &[usize],
        first_seed: Option<&[SlabColumnState]>,
        context: &StreamOperatorContext<'_>,
    ) -> Result<Option<ComputedSlab>> {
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
        let Some(cols) = eval_columns_window_chunk(
            &header.record,
            &header.agg_specs,
            &runs,
            slots,
            first_seed,
            &check,
        )?
        else {
            return Ok(None);
        };
        Ok(Some((runs, cols)))
    }

    async fn execute_slab_header(
        &self,
        header: &SlabHeader,
        slots: Arc<[usize]>,
        first_seed: Option<Vec<SlabColumnState>>,
        context: &StreamOperatorContext<'_>,
    ) -> Result<Option<ComputedSlab>> {
        let lanes = parallel_lanes(header.total_rows, context);
        if lanes < 2 {
            return self.execute_slab_serial(header, &slots, first_seed.as_deref(), context);
        }
        let common = FusedSliceCommon {
            record: header.record.clone(),
            key_col: self.compiled.group_columns[0].index,
            time_col: self.compiled.event_time_index,
            agg_specs: Arc::clone(&header.agg_specs),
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
        install: SlabInstall<'_>,
        context: &StreamOperatorContext<'_>,
    ) -> Result<bool> {
        let slab = if let Some(slab) = self.state.periodic_slab.as_mut() {
            slab
        } else {
            let Some(fresh) = PeriodicSlab::new(install.groups, install.agg_specs) else {
                return Ok(false);
            };
            self.state.periodic_slab.insert(fresh)
        };
        slab.append_computed(install.runs, install.computed, install.has_continuation);
        self.state.slab_dirty_since_checkpoint = true;
        context.record_window_metrics(0, None, 0)?;
        self.install_context_identity(context);
        self.state.accumulator_bytes = install.next_bytes;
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
                .last_window_seed()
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
            SlabInstall {
                groups: header.groups,
                agg_specs: &header.agg_specs,
                runs: &runs,
                computed: &computed,
                has_continuation,
                next_bytes,
            },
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
        self.state.slab_dirty_since_checkpoint = true;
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::{
        array::{Float64Array, Int64Array, StringArray, TimestampMicrosecondArray},
        compute::concat_batches,
        datatypes::{DataType, Field, Schema, TimeUnit},
        record_batch::RecordBatch,
    };

    use crate::{
        Batch, BatchMetadata, CancellationToken, EdgeCollector, Epoch, EventTime, JsonMap,
        OperatorMetadata, StreamJobContext, StreamOperator, StreamOperatorContext,
        operator::window::{
            AggregateFunction, AggregateSpec, WindowAggregateOperator, WindowGeometry, WindowSpec,
        },
        runtime::streaming::{TaskId, morsel_pool::JobMorselOwner},
    };

    fn multi_agg_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("sym", DataType::Utf8, false),
            Field::new("price", DataType::Float64, false),
            Field::new("qty", DataType::Int64, false),
        ]))
    }

    fn multi_agg_spec(group_by: Vec<String>) -> WindowSpec {
        WindowSpec {
            event_time_column: "ts".into(),
            group_by,
            geometry: WindowGeometry::Tumbling {
                size_micros: 1_000_000,
            },
            aggregates: vec![
                AggregateSpec {
                    function: AggregateFunction::Sum,
                    column: "price".into(),
                    output: "sum_p".into(),
                },
                AggregateSpec {
                    function: AggregateFunction::Avg,
                    column: "price".into(),
                    output: "avg_p".into(),
                },
                AggregateSpec {
                    function: AggregateFunction::Min,
                    column: "price".into(),
                    output: "min_p".into(),
                },
                AggregateSpec {
                    function: AggregateFunction::Max,
                    column: "price".into(),
                    output: "max_p".into(),
                },
                AggregateSpec {
                    function: AggregateFunction::Sum,
                    column: "qty".into(),
                    output: "sum_q".into(),
                },
                AggregateSpec {
                    function: AggregateFunction::Min,
                    column: "qty".into(),
                    output: "min_q".into(),
                },
                AggregateSpec {
                    function: AggregateFunction::Max,
                    column: "qty".into(),
                    output: "max_q".into(),
                },
                AggregateSpec {
                    function: AggregateFunction::Count,
                    column: "qty".into(),
                    output: "cnt".into(),
                },
            ],
        }
    }

    fn periodic_batch(
        rows: usize,
        period: usize,
        start_micros: i64,
        step_micros: i64,
        prices_override: Option<Vec<f64>>,
        qtys_override: Option<Vec<i64>>,
    ) -> Batch {
        let times: Vec<i64> = (0..rows)
            .map(|r| start_micros + i64::try_from(r / period).unwrap() * step_micros)
            .collect();
        let syms: Vec<String> = (0..rows).map(|r| format!("S{:02}", r % period)).collect();
        let prices: Vec<f64> = prices_override.unwrap_or_else(|| {
            (0..rows)
                .map(|r| {
                    let base = f64::from(u32::try_from((r % 17) + 1).unwrap());
                    if r % 23 == 0 { -0.0 } else { base * 0.25 }
                })
                .collect()
        });
        let qtys: Vec<i64> = qtys_override.unwrap_or_else(|| {
            (0..rows)
                .map(|r| i64::try_from(r % 19).unwrap() - 7)
                .collect()
        });
        let record = RecordBatch::try_new(
            multi_agg_schema(),
            vec![
                Arc::new(TimestampMicrosecondArray::from(times).with_timezone("UTC")),
                Arc::new(StringArray::from(syms)),
                Arc::new(Float64Array::from(prices)),
                Arc::new(Int64Array::from(qtys)),
            ],
        )
        .unwrap();
        Batch::table(vec![record], BatchMetadata::default()).unwrap()
    }

    fn drain_concat(op: &WindowAggregateOperator, out: &mut EdgeCollector) -> RecordBatch {
        let schema = op.output_ports()[0].schema().unwrap().clone();
        let recs: Vec<RecordBatch> = out
            .drain("output")
            .into_iter()
            .flat_map(|m| {
                m.as_data()
                    .unwrap()
                    .table_payload()
                    .unwrap()
                    .batches()
                    .to_vec()
            })
            .collect();
        concat_batches(&schema, &recs).unwrap()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn multi_agg_periodic_slab_parallel_continuation_and_checkpoint_match_rowwise() {
        let schema = multi_agg_schema();
        let spec = multi_agg_spec(vec!["sym".into()]);
        let mut slab_op =
            WindowAggregateOperator::new("w", Arc::clone(&schema), spec.clone()).unwrap();
        let mut ref_op =
            WindowAggregateOperator::new("w", Arc::clone(&schema), spec.clone()).unwrap();
        ref_op.force_rowwise = true;

        let fp = "0".repeat(64);
        let owner = JobMorselOwner::new(9, 2, Arc::default());
        owner.set_worker_limit_for_test(2);
        let job = StreamJobContext::new(9, &fp, JsonMap::new(), None, CancellationToken::new())
            .with_morsel_owner(owner.clone());
        let ctx = StreamOperatorContext::new(&job, "w", None).with_task_id(Some(TaskId::new(1)));
        let mut slab_out = EdgeCollector::new(slab_op.output_ports().to_vec());
        let mut ref_out = EdgeCollector::new(ref_op.output_ports().to_vec());

        // Batch 1: 72,000 rows spanning multiple windows (hits multi-window parallel lane).
        let b1 = periodic_batch(72_000, 8, 0, 500, None, None);
        slab_op
            .process_data("input", b1.clone(), &ctx, &mut slab_out)
            .await
            .unwrap();
        ref_op
            .process_data("input", b1, &ctx, &mut ref_out)
            .await
            .unwrap();
        assert!(slab_op.state.periodic_slab.is_some());
        assert!(owner.started_workers() >= 2);

        // Batch 2: 65,536 rows all inside the last open window (hits single-window slot-lane continuation).
        let b2 = periodic_batch(65_536, 8, 4_000_000, 0, None, None);
        slab_op
            .process_data("input", b2.clone(), &ctx, &mut slab_out)
            .await
            .unwrap();
        ref_op
            .process_data("input", b2, &ctx, &mut ref_out)
            .await
            .unwrap();
        assert!(slab_op.state.periodic_slab.is_some());

        // Partial watermark closes early windows directly from slab.
        slab_op
            .on_watermark(EventTime::from_micros(2_000_000), &ctx, &mut slab_out)
            .await
            .unwrap();
        ref_op
            .on_watermark(EventTime::from_micros(2_000_000), &ctx, &mut ref_out)
            .await
            .unwrap();
        assert_eq!(
            drain_concat(&slab_op, &mut slab_out),
            drain_concat(&ref_op, &mut ref_out)
        );

        // Checkpoint & restore open windows: byte-identical state and final output!
        let snap = slab_op.checkpoint(Epoch::new(1).unwrap()).unwrap();
        let ref_snap = ref_op.checkpoint(Epoch::new(1).unwrap()).unwrap();
        assert_eq!(snap.inline_metadata, ref_snap.inline_metadata);
        let mut restored = WindowAggregateOperator::new("w", schema, spec).unwrap();
        restored.restore(&snap).unwrap();
        let mut restored_out = EdgeCollector::new(restored.output_ports().to_vec());
        let after = StreamOperatorContext::new(&job, "w", Some(EventTime::from_micros(2_000_000)));
        restored.on_end(&after, &mut restored_out).await.unwrap();
        ref_op.on_end(&after, &mut ref_out).await.unwrap();
        assert_eq!(
            drain_concat(&restored, &mut restored_out),
            drain_concat(&ref_op, &mut ref_out)
        );
        owner.close_and_drain().await.unwrap();
    }

    #[tokio::test]
    async fn multi_agg_periodic_slab_i64_overflow_falls_back_to_reference_error() {
        let schema = multi_agg_schema();
        let spec = multi_agg_spec(vec!["sym".into()]);
        let mut op = WindowAggregateOperator::new("w", schema, spec).unwrap();
        let job = StreamJobContext::new(10, "w", JsonMap::new(), None, CancellationToken::new());
        let ctx = StreamOperatorContext::new(&job, "w", None);
        let mut out = EdgeCollector::new(op.output_ports().to_vec());
        for rows in [8, 1_024] {
            let batch = periodic_batch(rows, 4, 0, 100, None, Some(vec![i64::MAX; rows]));
            assert_eq!(
                op.inspect_slab_header(&batch, &ctx).unwrap().is_some(),
                rows == 1_024
            );
            assert!(!op.try_periodic_slab_batch(&batch, &ctx).await.unwrap());
            let err = op
                .process_data("input", batch, &ctx, &mut out)
                .await
                .unwrap_err();
            assert!(
                matches!(err, crate::CalcFlowError::Operator { ref message, .. }
                if message.contains("overflow")),
                "{err}"
            );
            assert_eq!(op.live_row_count(), 0);
            assert_eq!(op.state.accumulator_bytes, 0);
            assert!(op.state.periodic_slab.is_none());
            assert!(out.drain("output").is_empty());
        }
        let valid = periodic_batch(1_024, 4, 0, 100, None, None);
        assert!(op.try_periodic_slab_batch(&valid, &ctx).await.unwrap());
        assert_eq!(op.live_row_count(), 4);
    }

    #[tokio::test]
    async fn ungrouped_tumbling_streaming_shortcut_matches_rowwise_with_late_rows() {
        let schema = multi_agg_schema();
        let spec = multi_agg_spec(vec![]);
        let mut fast =
            WindowAggregateOperator::new("w", Arc::clone(&schema), spec.clone()).unwrap();
        let mut reference = WindowAggregateOperator::new("w", schema, spec).unwrap();
        reference.force_rowwise = true;
        let job = StreamJobContext::new(11, "w", JsonMap::new(), None, CancellationToken::new());
        let mut fast_out = EdgeCollector::new(fast.output_ports().to_vec());
        let mut ref_out = EdgeCollector::new(reference.output_ports().to_vec());

        // Watermark at 1_000_000 closes [0, 1_000_000); mix late rows (ts < 1s) and open windows.
        let ctx = StreamOperatorContext::new(&job, "w", Some(EventTime::from_micros(1_000_000)));
        let b = periodic_batch(
            64,
            4,
            500_000,
            250_000,
            Some(
                (0..64)
                    .map(|i| if i == 20 { f64::NAN } else { f64::from(i) })
                    .collect(),
            ),
            None,
        );
        fast.process_data("input", b.clone(), &ctx, &mut fast_out)
            .await
            .unwrap();
        reference
            .process_data("input", b, &ctx, &mut ref_out)
            .await
            .unwrap();
        fast.on_end(&ctx, &mut fast_out).await.unwrap();
        reference.on_end(&ctx, &mut ref_out).await.unwrap();
        assert_eq!(
            drain_concat(&fast, &mut fast_out),
            drain_concat(&reference, &mut ref_out)
        );
    }

    #[allow(
        clippy::cast_possible_wrap,
        clippy::cast_precision_loss,
        reason = "small bounded test fixture indices"
    )]
    fn p11_s43_window_batch(
        schema: &Arc<Schema>,
        rows: usize,
        exact: bool,
        batch_idx: usize,
    ) -> Batch {
        let width = 64_usize;
        let base_tick = batch_idx * (rows / width);
        let keys: Vec<String> = (0..width).map(|i| format!("S{i:03}")).collect();
        let px: Vec<f64> = (0..rows)
            .map(|r| {
                if exact {
                    100.0 + ((r + batch_idx * 7) % 257) as f64 / 8.0 + (r % width) as f64 / 8.0
                } else {
                    100.0 + (r % 257) as f64 * 0.1 + (r % width) as f64 * 0.01
                }
            })
            .collect();
        let rec = RecordBatch::try_new(
            Arc::clone(schema),
            vec![
                Arc::new(
                    TimestampMicrosecondArray::from_iter_values(
                        (0..rows).map(|r| (base_tick + r / width) as i64 * 1_000_000),
                    )
                    .with_timezone("UTC"),
                ),
                Arc::new(StringArray::from_iter_values(
                    (0..rows).map(|r| keys[r % width].as_str()),
                )),
                Arc::new(Float64Array::from(px)),
            ],
        )
        .unwrap();
        Batch::table(vec![rec], BatchMetadata::default()).unwrap()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn p11_s43_single_window_parallel_exact_sum_and_fallback_match_rowwise() {
        use std::sync::atomic::{AtomicU64, Ordering};

        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("sym", DataType::Utf8, false),
            Field::new("px", DataType::Float64, false),
        ]));
        let spec = WindowSpec {
            event_time_column: "ts".into(),
            group_by: vec!["sym".into()],
            geometry: WindowGeometry::Tumbling {
                size_micros: 100_000_000_000,
            },
            aggregates: vec![
                AggregateSpec {
                    function: AggregateFunction::Sum,
                    column: "px".into(),
                    output: "sum_px".into(),
                },
                AggregateSpec {
                    function: AggregateFunction::Avg,
                    column: "px".into(),
                    output: "avg_px".into(),
                },
                AggregateSpec {
                    function: AggregateFunction::Count,
                    column: "px".into(),
                    output: "cnt_px".into(),
                },
            ],
        };

        for exact in [true, false] {
            let launches = Arc::new(AtomicU64::new(0));
            let owner = JobMorselOwner::new(935, 4, launches);
            let job = StreamJobContext::new(
                935,
                "p11-s43-win",
                JsonMap::new(),
                None,
                CancellationToken::new(),
            )
            .with_morsel_owner(owner.clone());
            let ctx = StreamOperatorContext::new(&job, "w", None);
            let mut fast =
                WindowAggregateOperator::new("w", Arc::clone(&schema), spec.clone()).unwrap();
            let mut reference =
                WindowAggregateOperator::new("w", Arc::clone(&schema), spec.clone()).unwrap();
            reference.force_rowwise = true;
            let mut fast_out = EdgeCollector::new(fast.output_ports().to_vec());
            let mut ref_out = EdgeCollector::new(reference.output_ports().to_vec());

            let before = super::EXACT_SUM_FAST_HITS.load(Ordering::Relaxed);
            for batch_idx in 0..2 {
                let batch = p11_s43_window_batch(&schema, 131_072, exact, batch_idx);
                fast.process_data("input", batch.clone(), &ctx, &mut fast_out)
                    .await
                    .unwrap();
                reference
                    .process_data("input", batch, &ctx, &mut ref_out)
                    .await
                    .unwrap();
            }
            let after = super::EXACT_SUM_FAST_HITS.load(Ordering::Relaxed);
            if exact {
                assert!(
                    after >= before + 2,
                    "expected exact-float row-partitioned window sum fast path hits >= 2 across unseeded+seeded batches, got {}",
                    after - before
                );
            }
            fast.on_end(&ctx, &mut fast_out).await.unwrap();
            reference.on_end(&ctx, &mut ref_out).await.unwrap();
            assert_eq!(
                drain_concat(&fast, &mut fast_out),
                drain_concat(&reference, &mut ref_out)
            );
            owner.close_and_drain().await.unwrap();
        }
    }
}
