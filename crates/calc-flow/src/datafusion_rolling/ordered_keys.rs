//! Shared validation, periodic key detection, and zero-copy projection helpers
//! for ordered finite SQL window plans.

use std::{
    collections::BTreeMap,
    ops::Range,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use ahash::RandomState;
use datafusion::{
    arrow::{
        array::{
            Array, ArrayRef, Float64Array, Int64Array, StringArray, TimestampMicrosecondArray,
            UInt64Array,
        },
        datatypes::{ArrowNativeType, DataType, SchemaRef},
        record_batch::RecordBatch,
    },
    common::{DataFusionError, Result as DataFusionResult, runtime::SpawnedTask},
    logical_expr::{Expr, TableScan},
    physical_plan::{SendableRecordBatchStream, stream::RecordBatchStreamAdapter},
};
use futures::{StreamExt, stream};
use hashbrown::{HashMap, HashSet};
use tokio_util::sync::CancellationToken;

use crate::{
    Batch,
    datafusion::{MAX_SQL_RESULT_BYTES, MAX_SQL_RESULT_ROWS},
};

pub(crate) const MAX_ENTITIES: usize = 4096;
pub(crate) const TILE_ROWS: usize = 8192;
pub(crate) const OUTPUT_BATCH_MAX_ROWS: usize = 65_536;
pub(crate) const MAX_PARALLELISM: usize = 8;
pub(crate) const CHUNK_ROWS: usize = 65_536;
pub(crate) const SUPER_CHUNK_ROWS: usize = 256_000;

/// Preserves explicit small `batch_size` configurations (e.g. unit tests)
/// while letting default `DataFusion` `8192`-row execution emit whole 65,536-row
/// batches without artificial 8x chunk fragmentation across Arrow FFI.
pub(crate) fn effective_emit_size(configured_batch_size: usize) -> usize {
    if configured_batch_size == TILE_ROWS {
        OUTPUT_BATCH_MAX_ROWS
    } else {
        configured_batch_size.clamp(1, OUTPUT_BATCH_MAX_ROWS)
    }
}

// Exactness bound: 2^52 / 2^10 = 2^42. Multiples of 2^-10 whose sum across all
// terms stays below 2^42 suffer zero IEEE-754 rounding error, making chunked
// priming and parallel prefix sums bit-identical to serial left-to-right order.
const EXACT_SCALE: f64 = 1024.0;
const MAX_EXACT_SCALED_SUM: f64 = 4_503_599_627_370_496.0;

#[derive(Clone, Copy, Debug)]
pub(crate) struct OrderedColumns {
    pub(crate) key: usize,
    pub(crate) time: usize,
    pub(crate) sequence: usize,
    pub(crate) value: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum OutputCol {
    Input(usize),
    Computed,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MultiOutputCol {
    Input(usize),
    Computed(usize),
}

#[derive(Debug)]
pub(crate) enum EntityLayout {
    Periodic {
        width: usize,
        exact_parallel: bool,
        batch_prefix_sums: Option<Arc<[Vec<f64>]>>,
    },
    Indexed {
        entities: usize,
        blocks: Vec<Vec<u16>>,
    },
}

#[derive(Debug)]
pub(crate) struct PreparedInput {
    pub(crate) batches: Arc<[RecordBatch]>,
    pub(crate) columns: OrderedColumns,
    pub(crate) layout: EntityLayout,
    pub(crate) total_rows: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ParallelExactKind {
    Bounded { max_window: usize },
    Cumulative,
    OrderOnly,
}

pub(crate) fn unalias(expr: &Expr) -> &Expr {
    match expr {
        Expr::Alias(alias) => &alias.expr,
        other => other,
    }
}

pub(crate) fn scan_input<'a>(
    scan: &TableScan,
    tables: &'a BTreeMap<String, Batch>,
    min_row_bytes: usize,
) -> Option<&'a Batch> {
    if scan.projection.is_some()
        || !scan.filters.is_empty()
        || scan.fetch.is_some()
        || scan.skip.is_some()
        || tables.len() != 1
    {
        return None;
    }
    let input = tables.get(scan.table_name.table())?;
    let limit = MAX_SQL_RESULT_ROWS.min(MAX_SQL_RESULT_BYTES / min_row_bytes.max(1));
    (1..=limit).contains(&input.num_rows()).then_some(input)
}

pub(crate) fn slice_batches(input: &Batch, chunk_rows: usize) -> Option<Vec<RecordBatch>> {
    let payload = input.table_payload().ok()?;
    let mut out = Vec::new();
    for batch in payload.batches() {
        push_sliced_batch(&mut out, batch, chunk_rows);
    }
    (!out.is_empty()).then_some(out)
}

fn push_sliced_batch(out: &mut Vec<RecordBatch>, batch: &RecordBatch, chunk_rows: usize) {
    let rows = batch.num_rows();
    if rows == 0 {
        return;
    }
    if rows <= chunk_rows {
        out.push(batch.clone());
        return;
    }
    for start in (0..rows).step_by(chunk_rows) {
        out.push(batch.slice(start, chunk_rows.min(rows - start)));
    }
}

pub(crate) fn chunk_lanes(batch_count: usize, total_rows: usize, partitions: usize) -> usize {
    if total_rows < TILE_ROWS * 2 || batch_count < 2 || partitions <= 1 {
        return 1;
    }
    partitions
        .clamp(1, MAX_PARALLELISM)
        .min(batch_count)
        .min(total_rows.div_ceil(TILE_ROWS))
        .max(1)
}

pub(crate) fn entity_lanes(entities: usize, total_rows: usize, partitions: usize) -> usize {
    if total_rows < TILE_ROWS * 2 || entities < 2 || partitions <= 1 {
        return 1;
    }
    partitions.clamp(1, MAX_PARALLELISM).min(entities)
}

pub(crate) fn split_ranges(total: usize, parts: usize) -> Vec<Range<usize>> {
    let parts = parts.clamp(1, total.max(1));
    let base = total / parts;
    let extra = total % parts;
    let mut ranges = Vec::with_capacity(parts);
    let mut start = 0;
    for index in 0..parts {
        let len = base + usize::from(index < extra);
        ranges.push(start..start + len);
        start += len;
    }
    ranges
}

pub(crate) fn work_stealing_ranges(
    total_batches: usize,
    lanes: usize,
    window: usize,
    width: usize,
) -> Vec<Range<usize>> {
    if total_batches == 0 {
        return Vec::new();
    }
    let min_batches = (window.saturating_mul(width).saturating_mul(8) / CHUNK_ROWS).max(1);
    let max_chunks = lanes.saturating_mul(4).min(total_batches).max(1);
    let min_chunks = lanes.min(total_batches).max(1);
    let chunks = (total_batches / min_batches).clamp(min_chunks, max_chunks);
    split_ranges(total_batches, chunks)
}

type SlotResult = Mutex<Option<DataFusionResult<Vec<RecordBatch>>>>;

fn run_work_stealing_worker<T, F>(
    chunks: &[T],
    next: &AtomicUsize,
    slots: &[SlotResult],
    stop: &CancellationToken,
    run_chunk: &F,
) where
    T: Sync,
    F: Fn(&T) -> DataFusionResult<Vec<RecordBatch>> + Sync,
{
    while !stop.is_cancelled() {
        let idx = next.fetch_add(1, Ordering::Relaxed);
        if idx >= chunks.len() {
            break;
        }
        let res = run_chunk(&chunks[idx]);
        let failed = res.is_err();
        *slots[idx].lock().expect("work-stealing slot lock") = Some(res);
        if failed {
            stop.cancel();
            break;
        }
    }
}

fn collect_work_stealing_slots(slots: Vec<SlotResult>) -> DataFusionResult<Vec<RecordBatch>> {
    let mut out = Vec::new();
    for slot in slots {
        let Some(res) = slot.into_inner().expect("work-stealing slot lock") else {
            return Err(DataFusionError::Execution(
                "ordered window cancelled".into(),
            ));
        };
        out.extend(res?);
    }
    Ok(out)
}

/// Executes independent work chunks across `lanes` threads (`lanes - 1` scoped
/// helpers plus the caller) with lock-free `AtomicUsize` work-stealing,
/// avoiding `.buffered(lanes)` head-of-line blocking and static straggler
/// tails while preserving deterministic chunk order.
pub(crate) fn run_work_stealing<T, F>(
    chunks: &[T],
    lanes: usize,
    stop: &CancellationToken,
    run_chunk: F,
) -> DataFusionResult<Vec<RecordBatch>>
where
    T: Sync,
    F: Fn(&T) -> DataFusionResult<Vec<RecordBatch>> + Sync,
{
    let workers = lanes.clamp(1, chunks.len().max(1));
    if workers <= 1 {
        let mut out = Vec::new();
        for chunk in chunks {
            if stop.is_cancelled() {
                return Err(DataFusionError::Execution(
                    "ordered window cancelled".into(),
                ));
            }
            out.extend(run_chunk(chunk)?);
        }
        return Ok(out);
    }
    let next = AtomicUsize::new(0);
    let slots: Vec<SlotResult> = (0..chunks.len()).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (1..workers)
            .map(|_| {
                scope.spawn(|| run_work_stealing_worker(chunks, &next, &slots, stop, &run_chunk))
            })
            .collect();
        run_work_stealing_worker(chunks, &next, &slots, stop, &run_chunk);
        for handle in handles {
            let _ = handle.join();
        }
    });
    collect_work_stealing_slots(slots)
}

/// Offloads batch evaluation to a blocking worker thread so Tokio executor
/// threads are never blocked, yielding once so single-worker callers can
/// cancel before draining and drop the cancellation guard on drop.
pub(crate) fn offloaded_batches_stream<F>(schema: SchemaRef, work: F) -> SendableRecordBatchStream
where
    F: FnOnce(&CancellationToken) -> DataFusionResult<Vec<RecordBatch>> + Send + 'static,
{
    let stop = CancellationToken::new();
    let worker_stop = stop.clone();
    let fut = async move {
        let _guard = stop.drop_guard();
        let handle = SpawnedTask::spawn_blocking(move || work(&worker_stop));
        tokio::task::yield_now().await;
        handle
            .await
            .map_err(|error| DataFusionError::Execution(error.to_string()))?
    };
    let stream = stream::once(fut).flat_map(|result| match result {
        Ok(batches) => stream::iter(batches.into_iter().map(Ok).collect::<Vec<_>>()),
        Err(error) => stream::iter(vec![Err(error)]),
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, stream))
}

/// Evaluates small non-offloaded inputs synchronously without thread-pool
/// spawn overhead.
pub(crate) fn inline_batches_stream<F>(schema: SchemaRef, work: F) -> SendableRecordBatchStream
where
    F: FnOnce() -> DataFusionResult<Vec<RecordBatch>> + Send + 'static,
{
    let fut = async move { work() };
    let stream = stream::once(fut).flat_map(|result| match result {
        Ok(batches) => stream::iter(batches.into_iter().map(Ok).collect::<Vec<_>>()),
        Err(error) => stream::iter(vec![Err(error)]),
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, stream))
}

pub(crate) fn build_super_chunks(batches: &[RecordBatch], lanes: usize) -> Vec<Range<usize>> {
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let target = (total_rows / (lanes * 4).max(1)).clamp(TILE_ROWS, SUPER_CHUNK_ROWS);
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < batches.len() {
        let mut end = start;
        let mut rows = 0;
        while end < batches.len() && (rows == 0 || rows + batches[end].num_rows() <= target) {
            rows += batches[end].num_rows();
            end += 1;
        }
        chunks.push(start..end);
        start = end;
    }
    chunks
}

pub(crate) fn tick_offsets(batches: &[RecordBatch], width: usize) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(batches.len());
    let mut ticks = 0_usize;
    for batch in batches {
        offsets.push(ticks);
        ticks += batch.num_rows() / width;
    }
    offsets
}

pub(crate) fn collect_tail_slices(
    batches: &[RecordBatch],
    start_batch: usize,
    width: usize,
    need: usize,
) -> Vec<(usize, Range<usize>)> {
    let mut slices = Vec::new();
    let mut remaining = need;
    for b_idx in (0..start_batch).rev() {
        if remaining == 0 {
            break;
        }
        let full = batches[b_idx].num_rows() / width;
        let take = full.min(remaining);
        slices.push((b_idx, (full - take)..full));
        remaining -= take;
    }
    slices.reverse();
    slices
}

pub(crate) fn project_slice(
    batch: &RecordBatch,
    output_cols: &[OutputCol],
    computed: &ArrayRef,
    start: usize,
    len: usize,
    schema: &SchemaRef,
) -> DataFusionResult<RecordBatch> {
    let mut columns = Vec::with_capacity(output_cols.len());
    for &col in output_cols {
        match col {
            OutputCol::Input(index) => columns.push(batch.column(index).slice(start, len)),
            OutputCol::Computed => columns.push(Arc::clone(computed)),
        }
    }
    Ok(RecordBatch::try_new(Arc::clone(schema), columns)?)
}

pub(crate) fn project_multi_slice(
    batch: &RecordBatch,
    output_cols: &[MultiOutputCol],
    computed: &[ArrayRef],
    start: usize,
    len: usize,
    schema: &SchemaRef,
) -> DataFusionResult<RecordBatch> {
    let mut columns = Vec::with_capacity(output_cols.len());
    for &col in output_cols {
        match col {
            MultiOutputCol::Input(index) => columns.push(batch.column(index).slice(start, len)),
            MultiOutputCol::Computed(idx) => columns.push(computed[idx].slice(start, len)),
        }
    }
    Ok(RecordBatch::try_new(Arc::clone(schema), columns)?)
}

#[derive(Clone, Copy)]
enum OrderedSeqs<'a> {
    Unsigned(&'a [u64]),
    Signed(&'a [i64]),
}

impl<'a> OrderedSeqs<'a> {
    fn from_array(array: &'a dyn Array) -> Option<Self> {
        if array.null_count() != 0 {
            return None;
        }
        match array.data_type() {
            DataType::UInt64 => array
                .as_any()
                .downcast_ref::<UInt64Array>()
                .map(|a| Self::Unsigned(a.values())),
            DataType::Int64 => array
                .as_any()
                .downcast_ref::<Int64Array>()
                .map(|a| Self::Signed(a.values())),
            _ => None,
        }
    }

    #[inline]
    fn ord_key(self, row: usize) -> u64 {
        match self {
            Self::Unsigned(v) => v[row],
            Self::Signed(v) => v[row].cast_unsigned() ^ (1_u64 << 63),
        }
    }
}

#[derive(Clone, Copy)]
enum OrderedKeys<'a> {
    Utf8(&'a StringArray),
    Signed(&'a [i64]),
    Unsigned(&'a [u64]),
}

impl<'a> OrderedKeys<'a> {
    fn from_array(array: &'a dyn Array) -> Option<Self> {
        if array.null_count() != 0 {
            return None;
        }
        match array.data_type() {
            DataType::Utf8 => array.as_any().downcast_ref::<StringArray>().map(Self::Utf8),
            DataType::Int64 => array
                .as_any()
                .downcast_ref::<Int64Array>()
                .map(|a| Self::Signed(a.values())),
            DataType::UInt64 => array
                .as_any()
                .downcast_ref::<UInt64Array>()
                .map(|a| Self::Unsigned(a.values())),
            _ => None,
        }
    }

    fn len(self) -> usize {
        match self {
            Self::Utf8(arr) => arr.len(),
            Self::Signed(vals) => vals.len(),
            Self::Unsigned(vals) => vals.len(),
        }
    }
}

#[derive(Clone, Copy)]
enum ValueCheck<'a> {
    Float64(&'a [f64]),
    Integer,
}

struct OrderedArrays<'a> {
    times: &'a [i64],
    seqs: OrderedSeqs<'a>,
    keys: OrderedKeys<'a>,
    value: ValueCheck<'a>,
    extra_floats: Vec<&'a [f64]>,
}

fn extract_value_check(array: &dyn Array, allow_integer: bool) -> Option<ValueCheck<'_>> {
    if array.null_count() != 0 {
        return None;
    }
    match array.data_type() {
        DataType::Float64 => array
            .as_any()
            .downcast_ref::<Float64Array>()
            .map(|a| ValueCheck::Float64(a.values())),
        DataType::Int64 | DataType::UInt64 if allow_integer => Some(ValueCheck::Integer),
        _ => None,
    }
}

fn extract_arrays<'a>(
    batch: &'a RecordBatch,
    columns: OrderedColumns,
    extra_value_cols: &[usize],
    allow_integer_value: bool,
) -> Option<OrderedArrays<'a>> {
    let times = batch
        .column(columns.time)
        .as_any()
        .downcast_ref::<TimestampMicrosecondArray>()
        .filter(|a| a.null_count() == 0)?;
    let seqs = OrderedSeqs::from_array(batch.column(columns.sequence).as_ref())?;
    let keys = OrderedKeys::from_array(batch.column(columns.key).as_ref())?;
    let value = extract_value_check(batch.column(columns.value).as_ref(), allow_integer_value)?;
    let mut extra_floats = Vec::with_capacity(extra_value_cols.len());
    for &col_idx in extra_value_cols {
        let arr = batch
            .column(col_idx)
            .as_any()
            .downcast_ref::<Float64Array>()
            .filter(|a| a.null_count() == 0)?;
        extra_floats.push(arr.values().as_ref());
    }
    Some(OrderedArrays {
        times: times.values(),
        seqs,
        keys,
        value,
        extra_floats,
    })
}

enum KeyPattern<'a> {
    Utf8 { bytes: &'a [u8], offsets: Vec<i32> },
    Signed(&'a [i64]),
    Unsigned(&'a [u64]),
}

// Check a bounded chunk without a branch after each comparison, so LLVM
// can combine adjacent comparisons. Cancellation stays between chunks.
fn all_in_chunk(checks: impl Iterator<Item = bool>) -> bool {
    checks.fold(true, std::ops::BitAnd::bitand)
}

impl<'a> KeyPattern<'a> {
    fn from_prefix(col: &'a dyn Array, width: usize) -> Option<Self> {
        match OrderedKeys::from_array(col)? {
            OrderedKeys::Utf8(keys) => {
                let raw = &keys.value_offsets()[0..=width];
                let base = raw[0];
                let bytes = &keys.value_data()[base.as_usize()..raw[width].as_usize()];
                let offsets = raw.iter().map(|&offset| offset - base).collect();
                Some(Self::Utf8 { bytes, offsets })
            }
            OrderedKeys::Signed(vals) => Some(Self::Signed(&vals[..width])),
            OrderedKeys::Unsigned(vals) => Some(Self::Unsigned(&vals[..width])),
        }
    }

    fn matches(&self, keys: OrderedKeys<'_>, row: usize, count: usize) -> bool {
        match (self, keys) {
            (Self::Utf8 { bytes, offsets }, OrderedKeys::Utf8(arr)) => {
                let raw = &arr.value_offsets()[row..=row + count];
                let base = raw[0];
                let data = &arr.value_data()[base.as_usize()..raw[count].as_usize()];
                let expected_bytes = &bytes[..offsets[count].as_usize()];
                data == expected_bytes && offsets_match_relative(raw, &offsets[..=count], base)
            }
            (Self::Signed(prefix), OrderedKeys::Signed(vals)) => {
                vals[row..row + count] == prefix[..count]
            }
            (Self::Unsigned(prefix), OrderedKeys::Unsigned(vals)) => {
                vals[row..row + count] == prefix[..count]
            }
            _ => false,
        }
    }
}

#[allow(
    clippy::needless_bitwise_bool,
    reason = "branchless chunk checks enable SIMD vectorization across offsets"
)]
fn offsets_match_relative(raw: &[i32], expected: &[i32], base: i32) -> bool {
    let (r_chunks, r_tail) = raw.as_chunks::<8>();
    let (e_chunks, e_tail) = expected.as_chunks::<8>();
    for (rc, ec) in r_chunks.iter().zip(e_chunks) {
        let ok = (rc[0] - base == ec[0])
            & (rc[1] - base == ec[1])
            & (rc[2] - base == ec[2])
            & (rc[3] - base == ec[3])
            & (rc[4] - base == ec[4])
            & (rc[5] - base == ec[5])
            & (rc[6] - base == ec[6])
            & (rc[7] - base == ec[7]);
        if !ok {
            return false;
        }
    }
    r_tail
        .iter()
        .zip(e_tail)
        .all(|(&actual, &exp)| actual - base == exp)
}

fn detect_period_iter<K: Copy + Eq + std::hash::Hash>(
    len: usize,
    mut key_at: impl FnMut(usize) -> K,
) -> Option<usize> {
    if len == 0 {
        return None;
    }
    let limit = len.min(MAX_ENTITIES);
    let first = key_at(0);
    let mut seen: HashSet<K, RandomState> = HashSet::with_hasher(RandomState::new());
    seen.insert(first);
    for index in 1..limit {
        let key = key_at(index);
        if !seen.insert(key) {
            return (key == first).then_some(index);
        }
    }
    (len <= MAX_ENTITIES).then_some(len)
}

fn detect_period(first: &RecordBatch, key_col: usize) -> Option<usize> {
    match OrderedKeys::from_array(first.column(key_col).as_ref())? {
        OrderedKeys::Utf8(keys) => detect_period_iter(keys.len(), |i| keys.value(i)),
        OrderedKeys::Signed(vals) => detect_period_iter(vals.len(), |i| vals[i]),
        OrderedKeys::Unsigned(vals) => detect_period_iter(vals.len(), |i| vals[i]),
    }
}

struct BatchMeta {
    first: (i64, u64),
    last: (i64, u64),
    exact: bool,
    entity_sums: Option<Vec<f64>>,
}

enum PeriodicStatus {
    Ready(PreparedInput),
    NonPeriodic,
    Invalid,
}

enum BatchCheck {
    Ok(BatchMeta),
    NonPeriodic,
    Invalid,
}

struct PeriodicSpec<'a> {
    columns: OrderedColumns,
    extra_value_cols: &'a [usize],
    allow_integer_value: bool,
    pattern: &'a KeyPattern<'a>,
    width: usize,
    total_batches: usize,
    max_exact_abs: f64,
    collect_sums: bool,
}

#[inline]
#[allow(
    clippy::needless_bitwise_bool,
    reason = "branchless predicate enables SIMD vectorization over float chunks"
)]
fn is_exact_value(value: f64, max_abs: f64) -> bool {
    let scaled = value * EXACT_SCALE;
    (value.abs() <= max_abs)
        & (value.to_bits() != (-0.0_f64).to_bits())
        & (scaled.trunc().to_bits() == scaled.to_bits())
}

#[allow(
    clippy::needless_bitwise_bool,
    reason = "branchless 8-wide check enables SIMD vectorization over float chunks"
)]
fn slice_all_exact(vals: &[f64], max_abs: f64) -> bool {
    let (chunks, tail) = vals.as_chunks::<8>();
    for chunk in chunks {
        let ok = is_exact_value(chunk[0], max_abs)
            & is_exact_value(chunk[1], max_abs)
            & is_exact_value(chunk[2], max_abs)
            & is_exact_value(chunk[3], max_abs)
            & is_exact_value(chunk[4], max_abs)
            & is_exact_value(chunk[5], max_abs)
            & is_exact_value(chunk[6], max_abs)
            & is_exact_value(chunk[7], max_abs);
        if !ok {
            return false;
        }
    }
    tail.iter().all(|&v| is_exact_value(v, max_abs))
}

fn chunk_strict_order(times: &[i64], seqs: OrderedSeqs<'_>, start: usize, end: usize) -> bool {
    // Choose the sequence type once per chunk.
    fn ordered<T: Ord>(times: &[i64], seqs: &[T]) -> bool {
        all_in_chunk(
            times
                .array_windows::<2>()
                .zip(seqs.array_windows::<2>())
                .map(|([t0, t1], [s0, s1])| (t0, s0) < (t1, s1)),
        )
    }
    let times = &times[start..end];
    match seqs {
        OrderedSeqs::Unsigned(values) => ordered(times, &values[start..end]),
        OrderedSeqs::Signed(values) => ordered(times, &values[start..end]),
    }
}

fn chunk_floats_finite(value: ValueCheck<'_>, extra: &[&[f64]], start: usize, end: usize) -> bool {
    let finite = |values: &[f64]| all_in_chunk(values[start..end].iter().map(|v| v.is_finite()));
    if let ValueCheck::Float64(vals) = value
        && !finite(vals)
    {
        return false;
    }
    extra.iter().all(|col| finite(col))
}

fn chunk_floats_exact(
    value: ValueCheck<'_>,
    extra: &[&[f64]],
    start: usize,
    end: usize,
    max_abs: f64,
) -> bool {
    if let ValueCheck::Float64(vals) = value
        && !slice_all_exact(&vals[start..end], max_abs)
    {
        return false;
    }
    extra
        .iter()
        .all(|col| slice_all_exact(&col[start..end], max_abs))
}

fn check_chunk_floats(
    value: ValueCheck<'_>,
    extra: &[&[f64]],
    start: usize,
    end: usize,
    max_abs: f64,
    exact: &mut bool,
) -> bool {
    // Passing `is_exact_value` (which requires `|v| <= max_abs`) already proves
    // finiteness, avoiding a second pass over the float column on exact inputs.
    if *exact {
        if chunk_floats_exact(value, extra, start, end, max_abs) {
            return true;
        }
        *exact = false;
    }
    chunk_floats_finite(value, extra, start, end)
}

fn validate_strict_and_finite(
    arrays: &OrderedArrays<'_>,
    max_exact_abs: f64,
    stop: &CancellationToken,
) -> Option<bool> {
    let mut exact = max_exact_abs > 0.0;
    let len = arrays.times.len();
    for start in (0..len).step_by(4096) {
        if stop.is_cancelled() {
            return None;
        }
        let end = (start + 4096).min(len);
        if start > 0
            && (arrays.times[start - 1], arrays.seqs.ord_key(start - 1))
                >= (arrays.times[start], arrays.seqs.ord_key(start))
        {
            return None;
        }
        if !chunk_strict_order(arrays.times, arrays.seqs, start, end)
            || !check_chunk_floats(
                arrays.value,
                &arrays.extra_floats,
                start,
                end,
                max_exact_abs,
                &mut exact,
            )
        {
            return None;
        }
    }
    Some(exact)
}

fn sum_periodic_entities(values: &[f64], width: usize) -> Vec<f64> {
    let mut sums = vec![0.0_f64; width];
    let full = values.len() / width;
    for tick in 0..full {
        let row = &values[tick * width..(tick + 1) * width];
        for (dst, &val) in sums.iter_mut().zip(row) {
            *dst += val;
        }
    }
    let rem = values.len() % width;
    for (dst, &val) in sums
        .iter_mut()
        .zip(&values[full * width..full * width + rem])
    {
        *dst += val;
    }
    sums
}

fn pattern_matches_batch(keys: OrderedKeys<'_>, pattern: &KeyPattern<'_>, width: usize) -> bool {
    let rows = keys.len();
    let full = rows / width;
    for tick in 0..full {
        if !pattern.matches(keys, tick * width, width) {
            return false;
        }
    }
    let rem = rows % width;
    rem == 0 || pattern.matches(keys, full * width, rem)
}

fn validate_periodic_batch(
    batch: &RecordBatch,
    spec: &PeriodicSpec<'_>,
    is_last: bool,
    stop: &CancellationToken,
) -> BatchCheck {
    let rows = batch.num_rows();
    let Some(arrays) = extract_arrays(
        batch,
        spec.columns,
        spec.extra_value_cols,
        spec.allow_integer_value,
    ) else {
        return BatchCheck::Invalid;
    };
    let Some(exact) = validate_strict_and_finite(&arrays, spec.max_exact_abs, stop) else {
        return BatchCheck::Invalid;
    };
    if (!is_last && !rows.is_multiple_of(spec.width))
        || !pattern_matches_batch(arrays.keys, spec.pattern, spec.width)
    {
        return BatchCheck::NonPeriodic;
    }
    let entity_sums = match arrays.value {
        ValueCheck::Float64(vals) if spec.collect_sums && exact => {
            Some(sum_periodic_entities(vals, spec.width))
        }
        _ => None,
    };
    BatchCheck::Ok(BatchMeta {
        first: (arrays.times[0], arrays.seqs.ord_key(0)),
        last: (arrays.times[rows - 1], arrays.seqs.ord_key(rows - 1)),
        exact,
        entity_sums,
    })
}

fn validate_periodic_slice(
    batches: &[RecordBatch],
    offset: usize,
    spec: &PeriodicSpec<'_>,
    stop: &CancellationToken,
) -> Result<Vec<BatchMeta>, bool> {
    let mut out = Vec::with_capacity(batches.len());
    for (local, batch) in batches.iter().enumerate() {
        let is_last = offset + local + 1 == spec.total_batches;
        match validate_periodic_batch(batch, spec, is_last, stop) {
            BatchCheck::Ok(meta) => out.push(meta),
            BatchCheck::NonPeriodic => return Err(false),
            BatchCheck::Invalid => return Err(true),
        }
    }
    Ok(out)
}

fn merge_slice_results(results: Vec<Result<Vec<BatchMeta>, bool>>) -> Result<Vec<BatchMeta>, bool> {
    let mut out = Vec::new();
    let mut non_periodic = false;
    for item in results {
        match item {
            Ok(part) => out.extend(part),
            Err(true) => return Err(true),
            Err(false) => non_periodic = true,
        }
    }
    if non_periodic {
        return Err(false);
    }
    Ok(out)
}

fn validate_periodic_all(
    batches: &[RecordBatch],
    spec: &PeriodicSpec<'_>,
    lanes: usize,
    stop: &CancellationToken,
) -> Result<Vec<BatchMeta>, bool> {
    if lanes <= 1 {
        return validate_periodic_slice(batches, 0, spec, stop);
    }
    let ranges = split_ranges(batches.len(), lanes);
    let parts = std::thread::scope(|scope| {
        let handles = ranges
            .into_iter()
            .map(|range| {
                let slice = &batches[range.clone()];
                let offset = range.start;
                scope.spawn(move || validate_periodic_slice(slice, offset, spec, stop))
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap_or(Err(true)))
            .collect::<Vec<_>>()
    });
    merge_slice_results(parts)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "conservative upper bound for exact binary64 summation"
)]
fn exact_abs_limit(kind: ParallelExactKind, total_rows: usize, width: usize) -> (f64, bool) {
    match kind {
        ParallelExactKind::OrderOnly => (0.0, false),
        ParallelExactKind::Bounded { max_window } => {
            let max_terms = max_window.saturating_add(1);
            (
                (MAX_EXACT_SCALED_SUM / EXACT_SCALE) / max_terms as f64,
                false,
            )
        }
        ParallelExactKind::Cumulative => {
            let max_terms = total_rows.div_ceil(width.max(1)).max(1);
            (
                (MAX_EXACT_SCALED_SUM / EXACT_SCALE) / max_terms as f64,
                true,
            )
        }
    }
}

fn build_prefix_sums(meta: &[BatchMeta], width: usize) -> Option<Arc<[Vec<f64>]>> {
    let mut prefix = Vec::with_capacity(meta.len());
    let mut running = vec![0.0_f64; width];
    for item in meta {
        prefix.push(running.clone());
        let sums = item.entity_sums.as_ref()?;
        for (dst, &val) in running.iter_mut().zip(sums) {
            *dst += val;
        }
    }
    Some(prefix.into())
}

fn try_prepare_periodic(
    input: &Batch,
    columns: OrderedColumns,
    extra_value_cols: &[usize],
    allow_integer_value: bool,
    kind: ParallelExactKind,
    partitions: usize,
    stop: &CancellationToken,
) -> PeriodicStatus {
    let Ok(payload) = input.table_payload() else {
        return PeriodicStatus::Invalid;
    };
    let Some(first) = payload.batches().iter().find(|b| b.num_rows() != 0) else {
        return PeriodicStatus::Invalid;
    };
    let Some(width) = detect_period(first, columns.key) else {
        return PeriodicStatus::NonPeriodic;
    };
    let chunk_rows = (CHUNK_ROWS / width).max(1) * width;
    let Some(batches) = slice_batches(input, chunk_rows) else {
        return PeriodicStatus::Invalid;
    };
    finish_periodic(
        batches,
        PeriodicPrep {
            columns,
            extra_value_cols,
            allow_integer_value,
            width,
            kind,
            partitions,
        },
        stop,
    )
}

#[derive(Clone, Copy)]
struct PeriodicPrep<'a> {
    columns: OrderedColumns,
    extra_value_cols: &'a [usize],
    allow_integer_value: bool,
    width: usize,
    kind: ParallelExactKind,
    partitions: usize,
}

#[derive(Clone, Copy)]
struct LayoutParams {
    columns: OrderedColumns,
    width: usize,
    total_rows: usize,
    lanes: usize,
    collect_sums: bool,
    order_only: bool,
}

fn finish_periodic_layout(
    batches: Vec<RecordBatch>,
    params: LayoutParams,
    meta: &[BatchMeta],
) -> PeriodicStatus {
    if !meta.windows(2).all(|pair| pair[0].last < pair[1].first) {
        return PeriodicStatus::Invalid;
    }
    let exact_parallel =
        params.lanes > 1 && (params.order_only || meta.iter().all(|item| item.exact));
    let batch_prefix_sums = (exact_parallel && params.collect_sums)
        .then(|| build_prefix_sums(meta, params.width))
        .flatten();
    PeriodicStatus::Ready(PreparedInput {
        batches: batches.into(),
        columns: params.columns,
        layout: EntityLayout::Periodic {
            width: params.width,
            exact_parallel,
            batch_prefix_sums,
        },
        total_rows: params.total_rows,
    })
}

fn finish_periodic(
    batches: Vec<RecordBatch>,
    prep: PeriodicPrep<'_>,
    stop: &CancellationToken,
) -> PeriodicStatus {
    let Some(pattern) =
        KeyPattern::from_prefix(batches[0].column(prep.columns.key).as_ref(), prep.width)
    else {
        return PeriodicStatus::Invalid;
    };
    let total_rows = batches.iter().map(RecordBatch::num_rows).sum();
    let lanes = chunk_lanes(batches.len(), total_rows, prep.partitions);
    let (max_exact_abs, collect_sums) = exact_abs_limit(prep.kind, total_rows, prep.width);
    let spec = PeriodicSpec {
        columns: prep.columns,
        extra_value_cols: prep.extra_value_cols,
        allow_integer_value: prep.allow_integer_value,
        pattern: &pattern,
        width: prep.width,
        total_batches: batches.len(),
        max_exact_abs: if lanes > 1 { max_exact_abs } else { 0.0 },
        collect_sums: collect_sums && lanes > 1,
    };
    match validate_periodic_all(&batches, &spec, lanes, stop) {
        Ok(meta) => finish_periodic_layout(
            batches,
            LayoutParams {
                columns: prep.columns,
                width: prep.width,
                total_rows,
                lanes,
                collect_sums,
                order_only: matches!(prep.kind, ParallelExactKind::OrderOnly),
            },
            &meta,
        ),
        Err(true) => PeriodicStatus::Invalid,
        Err(false) => PeriodicStatus::NonPeriodic,
    }
}

enum IndexedDict<'a> {
    Uninit,
    Utf8(HashMap<&'a str, u16, RandomState>),
    Signed(HashMap<i64, u16, RandomState>),
    Unsigned(HashMap<u64, u16, RandomState>),
}

impl<'a> IndexedDict<'a> {
    fn len(&self) -> usize {
        match self {
            Self::Uninit => 0,
            Self::Utf8(m) => m.len(),
            Self::Signed(m) => m.len(),
            Self::Unsigned(m) => m.len(),
        }
    }

    fn entity_utf8(&mut self, key: &'a str) -> Option<u16> {
        if matches!(self, Self::Uninit) {
            *self = Self::Utf8(HashMap::with_hasher(RandomState::new()));
        }
        let Self::Utf8(map) = self else { return None };
        let next = u16::try_from(map.len()).ok()?;
        let id = *map.entry(key).or_insert(next);
        (usize::from(id) < MAX_ENTITIES).then_some(id)
    }

    fn entity_signed(&mut self, key: i64) -> Option<u16> {
        if matches!(self, Self::Uninit) {
            *self = Self::Signed(HashMap::with_hasher(RandomState::new()));
        }
        let Self::Signed(map) = self else {
            return None;
        };
        let next = u16::try_from(map.len()).ok()?;
        let id = *map.entry(key).or_insert(next);
        (usize::from(id) < MAX_ENTITIES).then_some(id)
    }

    fn entity_unsigned(&mut self, key: u64) -> Option<u16> {
        if matches!(self, Self::Uninit) {
            *self = Self::Unsigned(HashMap::with_hasher(RandomState::new()));
        }
        let Self::Unsigned(map) = self else {
            return None;
        };
        let next = u16::try_from(map.len()).ok()?;
        let id = *map.entry(key).or_insert(next);
        (usize::from(id) < MAX_ENTITIES).then_some(id)
    }
}

struct IndexedEncoder<'a> {
    last: Option<(i64, u64)>,
    dict: IndexedDict<'a>,
}

impl<'a> IndexedEncoder<'a> {
    fn new() -> Self {
        Self {
            last: None,
            dict: IndexedDict::Uninit,
        }
    }

    fn encode_batch(
        &mut self,
        batch: &'a RecordBatch,
        columns: OrderedColumns,
        extra_value_cols: &[usize],
        allow_integer_value: bool,
        stop: &CancellationToken,
    ) -> Option<Vec<u16>> {
        let arrays = extract_arrays(batch, columns, extra_value_cols, allow_integer_value)?;
        self.encode_rows(&arrays, stop)
    }

    fn encode_key(&mut self, keys: OrderedKeys<'a>, row: usize) -> Option<u16> {
        match keys {
            OrderedKeys::Utf8(arr) => self.dict.entity_utf8(arr.value(row)),
            OrderedKeys::Signed(vals) => self.dict.entity_signed(vals[row]),
            OrderedKeys::Unsigned(vals) => self.dict.entity_unsigned(vals[row]),
        }
    }

    fn encode_rows(
        &mut self,
        arrays: &OrderedArrays<'a>,
        stop: &CancellationToken,
    ) -> Option<Vec<u16>> {
        let len = arrays.times.len();
        let mut out = Vec::with_capacity(len);
        for row in 0..len {
            let current = (arrays.times[row], arrays.seqs.ord_key(row));
            if self.last.is_some_and(|prev| prev >= current) || !row_floats_finite(arrays, row) {
                return None;
            }
            if row.is_multiple_of(4096) && stop.is_cancelled() {
                return None;
            }
            self.last = Some(current);
            out.push(self.encode_key(arrays.keys, row)?);
        }
        Some(out)
    }
}

fn row_floats_finite(arrays: &OrderedArrays<'_>, row: usize) -> bool {
    if let ValueCheck::Float64(vals) = arrays.value
        && !vals[row].is_finite()
    {
        return false;
    }
    arrays.extra_floats.iter().all(|col| col[row].is_finite())
}

fn prepare_indexed(
    input: &Batch,
    columns: OrderedColumns,
    extra_value_cols: &[usize],
    allow_integer_value: bool,
    stop: &CancellationToken,
) -> Option<PreparedInput> {
    let batches = slice_batches(input, CHUNK_ROWS)?;
    let mut encoder = IndexedEncoder::new();
    let mut blocks = Vec::with_capacity(batches.len());
    for batch in &batches {
        blocks.push(encoder.encode_batch(
            batch,
            columns,
            extra_value_cols,
            allow_integer_value,
            stop,
        )?);
    }
    let entities = encoder.dict.len();
    drop(encoder);
    let total_rows = batches.iter().map(RecordBatch::num_rows).sum();
    Some(PreparedInput {
        batches: batches.into(),
        columns,
        layout: EntityLayout::Indexed { entities, blocks },
        total_rows,
    })
}

pub(crate) fn prepare_ordered_input(
    input: &Batch,
    columns: OrderedColumns,
    kind: ParallelExactKind,
    partitions: usize,
    stop: &CancellationToken,
) -> Option<PreparedInput> {
    prepare_ordered_input_ext(input, columns, &[], false, kind, partitions, stop)
}

pub(crate) fn prepare_ordered_input_ext(
    input: &Batch,
    columns: OrderedColumns,
    extra_value_cols: &[usize],
    allow_integer_value: bool,
    kind: ParallelExactKind,
    partitions: usize,
    stop: &CancellationToken,
) -> Option<PreparedInput> {
    match try_prepare_periodic(
        input,
        columns,
        extra_value_cols,
        allow_integer_value,
        kind,
        partitions,
        stop,
    ) {
        PeriodicStatus::Ready(prepared) => Some(prepared),
        PeriodicStatus::Invalid => None,
        PeriodicStatus::NonPeriodic => {
            prepare_indexed(input, columns, extra_value_cols, allow_integer_value, stop)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CancellationToken, KeyPattern, OrderedArrays, OrderedKeys, OrderedSeqs, StringArray,
        ValueCheck, validate_strict_and_finite,
    };

    #[test]
    fn periodic_order_checks_signed_sequences_and_chunk_boundaries() {
        let mut times = vec![0; 4_100];
        let mut seqs = (-4_096_i64..4).collect::<Vec<_>>();
        let mut values = vec![1.0; times.len()];
        let stop = CancellationToken::new();
        let valid = |times: &[i64], seqs: &[i64], values: &[f64]| {
            let arrays = OrderedArrays {
                times,
                seqs: OrderedSeqs::Signed(seqs),
                keys: OrderedKeys::Signed(seqs),
                value: ValueCheck::Float64(values),
                extra_floats: Vec::new(),
            };
            validate_strict_and_finite(&arrays, 0.0, &stop).is_some()
        };
        assert!(valid(&times, &seqs, &values));
        seqs[4_096] = -1;
        assert!(!valid(&times, &seqs, &values));
        times[4_096..].fill(1);
        assert!(valid(&times, &seqs, &values));
        seqs[4_097] = -2;
        assert!(!valid(&times, &seqs, &values));
        seqs[4_097] = 1;
        values[4_099] = f64::INFINITY;
        assert!(!valid(&times, &seqs, &values));
    }

    #[test]
    fn repeated_utf8_keys_check_offsets_even_when_bytes_match() {
        let keys = StringArray::from(vec!["a", "bc", "a", "bc", "ab", "c"]);
        let pattern = KeyPattern::from_prefix(&keys, 2).unwrap();
        assert!(pattern.matches(OrderedKeys::Utf8(&keys), 2, 2));
        assert!(!pattern.matches(OrderedKeys::Utf8(&keys), 4, 2));
    }
}
