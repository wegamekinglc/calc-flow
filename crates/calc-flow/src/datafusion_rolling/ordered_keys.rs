//! Shared validation, periodic key detection, and zero-copy projection helpers
//! for ordered finite SQL window plans.

use std::{collections::BTreeMap, ops::Range, sync::Arc};

use ahash::RandomState;
use datafusion::{
    arrow::{
        array::{
            Array, ArrayRef, Float64Array, StringArray, TimestampMicrosecondArray, UInt64Array,
        },
        datatypes::{ArrowNativeType, SchemaRef},
        record_batch::RecordBatch,
    },
    common::Result as DataFusionResult,
    logical_expr::{Expr, TableScan},
};
use hashbrown::{HashMap, HashSet};
use tokio_util::sync::CancellationToken;

use crate::{
    Batch,
    datafusion::{MAX_SQL_RESULT_BYTES, MAX_SQL_RESULT_ROWS},
};

pub(crate) const MAX_ENTITIES: usize = 4096;
pub(crate) const TILE_ROWS: usize = 8192;
pub(crate) const MAX_PARALLELISM: usize = 8;
pub(crate) const CHUNK_ROWS: usize = 64_000;
pub(crate) const SUPER_CHUNK_ROWS: usize = 256_000;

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

struct OrderedArrays<'a> {
    times: &'a TimestampMicrosecondArray,
    seqs: &'a UInt64Array,
    keys: &'a StringArray,
    values: &'a Float64Array,
}

fn extract_arrays(batch: &RecordBatch, columns: OrderedColumns) -> Option<OrderedArrays<'_>> {
    let times = batch
        .column(columns.time)
        .as_any()
        .downcast_ref::<TimestampMicrosecondArray>()?;
    let seqs = batch
        .column(columns.sequence)
        .as_any()
        .downcast_ref::<UInt64Array>()?;
    let keys = batch
        .column(columns.key)
        .as_any()
        .downcast_ref::<StringArray>()?;
    let values = batch
        .column(columns.value)
        .as_any()
        .downcast_ref::<Float64Array>()?;
    let nulls = times.null_count() + seqs.null_count() + keys.null_count() + values.null_count();
    (nulls == 0).then_some(OrderedArrays {
        times,
        seqs,
        keys,
        values,
    })
}

struct KeyPattern<'a> {
    bytes: &'a [u8],
    offsets: Vec<i32>,
}

impl<'a> KeyPattern<'a> {
    fn from_prefix(keys: &'a StringArray, width: usize) -> Self {
        let raw = &keys.value_offsets()[0..=width];
        let base = raw[0];
        let bytes = &keys.value_data()[base.as_usize()..raw[width].as_usize()];
        let offsets = raw.iter().map(|&offset| offset - base).collect();
        Self { bytes, offsets }
    }

    fn matches(&self, keys: &StringArray, row: usize, count: usize) -> bool {
        let raw = &keys.value_offsets()[row..=row + count];
        let base = raw[0];
        let data = &keys.value_data()[base.as_usize()..raw[count].as_usize()];
        let expected_bytes = &self.bytes[..self.offsets[count].as_usize()];
        data == expected_bytes
            && raw
                .iter()
                .zip(&self.offsets[..=count])
                .all(|(&actual, &expected)| actual - base == expected)
    }
}

fn detect_period(first: &RecordBatch, key_col: usize) -> Option<usize> {
    let keys = first
        .column(key_col)
        .as_any()
        .downcast_ref::<StringArray>()?;
    if keys.null_count() != 0 || keys.is_empty() {
        return None;
    }
    let limit = keys.len().min(MAX_ENTITIES);
    let mut seen: HashSet<&str, RandomState> = HashSet::with_hasher(RandomState::new());
    for index in 0..limit {
        let key = keys.value(index);
        if !seen.insert(key) {
            return (key == keys.value(0)).then_some(index);
        }
    }
    (keys.len() <= MAX_ENTITIES).then_some(keys.len())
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
    pattern: &'a KeyPattern<'a>,
    width: usize,
    total_batches: usize,
    max_exact_abs: f64,
    collect_sums: bool,
}

#[inline]
fn is_exact_value(value: f64, max_abs: f64) -> bool {
    if value.abs() > max_abs || value.to_bits() == (-0.0_f64).to_bits() {
        return false;
    }
    let scaled = value * EXACT_SCALE;
    scaled.trunc().to_bits() == scaled.to_bits()
}

fn chunk_strict_and_finite(times: &[i64], seqs: &[u64], values: &[f64]) -> bool {
    if !values.iter().all(|v| v.is_finite()) {
        return false;
    }
    for i in 1..times.len() {
        let prev = (times[i - 1], seqs[i - 1]);
        let curr = (times[i], seqs[i]);
        if prev >= curr {
            return false;
        }
    }
    true
}

fn validate_strict_and_finite(
    times: &[i64],
    seqs: &[u64],
    values: &[f64],
    max_exact_abs: f64,
    stop: &CancellationToken,
) -> Option<bool> {
    let mut exact = max_exact_abs > 0.0;
    for start in (0..times.len()).step_by(4096) {
        if stop.is_cancelled() {
            return None;
        }
        let end = (start + 4096).min(times.len());
        if start > 0 && (times[start - 1], seqs[start - 1]) >= (times[start], seqs[start]) {
            return None;
        }
        if !chunk_strict_and_finite(&times[start..end], &seqs[start..end], &values[start..end]) {
            return None;
        }
        if exact {
            exact = values[start..end]
                .iter()
                .all(|&v| is_exact_value(v, max_exact_abs));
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

fn pattern_matches_batch(keys: &StringArray, pattern: &KeyPattern<'_>, width: usize) -> bool {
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
    let Some(arrays) = extract_arrays(batch, spec.columns) else {
        return BatchCheck::Invalid;
    };
    let Some(exact) = validate_strict_and_finite(
        arrays.times.values(),
        arrays.seqs.values(),
        arrays.values.values(),
        spec.max_exact_abs,
        stop,
    ) else {
        return BatchCheck::Invalid;
    };
    if (!is_last && !rows.is_multiple_of(spec.width))
        || !pattern_matches_batch(arrays.keys, spec.pattern, spec.width)
    {
        return BatchCheck::NonPeriodic;
    }
    let entity_sums = (spec.collect_sums && exact)
        .then(|| sum_periodic_entities(arrays.values.values(), spec.width));
    BatchCheck::Ok(BatchMeta {
        first: (arrays.times.value(0), arrays.seqs.value(0)),
        last: (arrays.times.value(rows - 1), arrays.seqs.value(rows - 1)),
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
    let max_terms = match kind {
        ParallelExactKind::Bounded { max_window } => max_window.saturating_add(1),
        ParallelExactKind::Cumulative => total_rows.div_ceil(width.max(1)).max(1),
    };
    let limit = (MAX_EXACT_SCALED_SUM / EXACT_SCALE) / max_terms as f64;
    (limit, matches!(kind, ParallelExactKind::Cumulative))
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
    finish_periodic(batches, columns, width, kind, partitions, stop)
}

fn finish_periodic_layout(
    batches: Vec<RecordBatch>,
    columns: OrderedColumns,
    width: usize,
    total_rows: usize,
    lanes: usize,
    collect_sums: bool,
    meta: &[BatchMeta],
) -> PeriodicStatus {
    if !meta.windows(2).all(|pair| pair[0].last < pair[1].first) {
        return PeriodicStatus::Invalid;
    }
    let exact_parallel = lanes > 1 && meta.iter().all(|item| item.exact);
    let batch_prefix_sums = (exact_parallel && collect_sums)
        .then(|| build_prefix_sums(meta, width))
        .flatten();
    PeriodicStatus::Ready(PreparedInput {
        batches: batches.into(),
        columns,
        layout: EntityLayout::Periodic {
            width,
            exact_parallel,
            batch_prefix_sums,
        },
        total_rows,
    })
}

fn finish_periodic(
    batches: Vec<RecordBatch>,
    columns: OrderedColumns,
    width: usize,
    kind: ParallelExactKind,
    partitions: usize,
    stop: &CancellationToken,
) -> PeriodicStatus {
    let Some(first_keys) = batches[0]
        .column(columns.key)
        .as_any()
        .downcast_ref::<StringArray>()
    else {
        return PeriodicStatus::Invalid;
    };
    let pattern = KeyPattern::from_prefix(first_keys, width);
    let total_rows = batches.iter().map(RecordBatch::num_rows).sum();
    let lanes = chunk_lanes(batches.len(), total_rows, partitions);
    let (max_exact_abs, collect_sums) = exact_abs_limit(kind, total_rows, width);
    let spec = PeriodicSpec {
        columns,
        pattern: &pattern,
        width,
        total_batches: batches.len(),
        max_exact_abs: if lanes > 1 { max_exact_abs } else { 0.0 },
        collect_sums: collect_sums && lanes > 1,
    };
    match validate_periodic_all(&batches, &spec, lanes, stop) {
        Ok(meta) => finish_periodic_layout(
            batches,
            columns,
            width,
            total_rows,
            lanes,
            collect_sums,
            &meta,
        ),
        Err(true) => PeriodicStatus::Invalid,
        Err(false) => PeriodicStatus::NonPeriodic,
    }
}

#[derive(Default)]
struct IndexedEncoder<'a> {
    last: Option<(i64, u64)>,
    dictionary: HashMap<&'a str, u16, RandomState>,
}

impl<'a> IndexedEncoder<'a> {
    fn entity(&mut self, key: &'a str) -> Option<u16> {
        let next = u16::try_from(self.dictionary.len()).ok()?;
        let id = *self.dictionary.entry(key).or_insert(next);
        (usize::from(id) < MAX_ENTITIES).then_some(id)
    }

    fn encode_batch(
        &mut self,
        batch: &'a RecordBatch,
        columns: OrderedColumns,
        stop: &CancellationToken,
    ) -> Option<Vec<u16>> {
        let arrays = extract_arrays(batch, columns)?;
        self.encode_rows(
            arrays.times.values(),
            arrays.seqs.values(),
            arrays.keys,
            arrays.values.values(),
            stop,
        )
    }

    fn encode_rows(
        &mut self,
        times: &[i64],
        seqs: &[u64],
        keys: &'a StringArray,
        values: &[f64],
        stop: &CancellationToken,
    ) -> Option<Vec<u16>> {
        let mut out = Vec::with_capacity(times.len());
        for row in 0..times.len() {
            let current = (times[row], seqs[row]);
            if self.last.is_some_and(|prev| prev >= current) || !values[row].is_finite() {
                return None;
            }
            if row.is_multiple_of(4096) && stop.is_cancelled() {
                return None;
            }
            self.last = Some(current);
            out.push(self.entity(keys.value(row))?);
        }
        Some(out)
    }
}

fn prepare_indexed(
    input: &Batch,
    columns: OrderedColumns,
    stop: &CancellationToken,
) -> Option<PreparedInput> {
    let batches = slice_batches(input, CHUNK_ROWS)?;
    let mut encoder = IndexedEncoder::default();
    let mut blocks = Vec::with_capacity(batches.len());
    for batch in &batches {
        blocks.push(encoder.encode_batch(batch, columns, stop)?);
    }
    let entities = encoder.dictionary.len();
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
    match try_prepare_periodic(input, columns, kind, partitions, stop) {
        PeriodicStatus::Ready(prepared) => Some(prepared),
        PeriodicStatus::Invalid => None,
        PeriodicStatus::NonPeriodic => prepare_indexed(input, columns, stop),
    }
}
