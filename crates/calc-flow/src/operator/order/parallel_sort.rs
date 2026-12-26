//! Zero-`concat_batches` parallel multi-batch sort for `BoundedOrderOperator`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::Arc;

use crate::operator::distinct::owned;
use crate::{NullPlacement, Result, SortDirection, SortKey, SortTies};
use datafusion::arrow::{
    array::{Array, BooleanArray, PrimitiveArray},
    compute::SortOptions,
    datatypes::{
        ArrowPrimitiveType, DataType, Date32Type, Date64Type, Int8Type, Int16Type, Int32Type,
        Int64Type, TimeUnit, TimestampMicrosecondType, TimestampMillisecondType, UInt8Type,
        UInt16Type, UInt32Type, UInt64Type,
    },
    record_batch::RecordBatch,
    row::{RowConverter, Rows, SortField},
};

use super::gather::RowLoc;

const PARALLEL_SORT_MIN_ROWS: usize = 16_384;
const MAX_SORT_LANES: usize = 8;

/// Resolved key column specification.
#[derive(Clone, Copy)]
pub(super) struct ResolvedKey {
    pub(super) col_idx: usize,
    pub(super) descending: bool,
    pub(super) nulls_first: bool,
}

impl ResolvedKey {
    fn sort_options(self) -> SortOptions {
        SortOptions {
            descending: self.descending,
            nulls_first: self.nulls_first,
        }
    }
}

pub(super) fn resolve_keys(
    schema: &datafusion::arrow::datatypes::Schema,
    by: &[SortKey],
    ties: &SortTies,
) -> Vec<ResolvedKey> {
    let mut keys: Vec<ResolvedKey> = by
        .iter()
        .map(|key| ResolvedKey {
            col_idx: schema.index_of(key.column()).unwrap(),
            descending: key.direction() == SortDirection::Descending,
            nulls_first: key.nulls() == NullPlacement::First,
        })
        .collect();
    if let SortTies::Sequence { columns } = ties {
        keys.extend(columns.iter().map(|name| ResolvedKey {
            col_idx: schema.index_of(name).unwrap(),
            descending: false,
            nulls_first: false,
        }));
    }
    keys
}

/// Returns sorted `RowLoc`s sliced to `[offset .. offset + count]`, without
/// calling `concat_batches`.
pub(super) fn sort_multi_batch_locs(
    batches: &[RecordBatch],
    keys: &[ResolvedKey],
    offset: usize,
    fetch: Option<usize>,
    threads: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<RowLoc>> {
    check()?;
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let start = offset.min(total_rows);
    let count = fetch.map_or(total_rows - start, |k| k.min(total_rows - start));
    if count == 0 {
        return Ok(Vec::new());
    }
    let end = start + count;
    let lanes = threads.clamp(1, MAX_SORT_LANES);
    if keys.len() <= 3 && all_fixed_keys(batches, keys) {
        return sort_fixed_keys(batches, keys, start, end, fetch.is_some(), lanes, check);
    }
    sort_row_converter_keys(batches, keys, start, end, lanes, check)
}

fn is_fixed_key_type(dtype: &DataType) -> bool {
    matches!(
        dtype,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Date32
            | DataType::Date64
            | DataType::Timestamp(TimeUnit::Millisecond | TimeUnit::Microsecond, _)
            | DataType::Boolean
    )
}

fn all_fixed_keys(batches: &[RecordBatch], keys: &[ResolvedKey]) -> bool {
    let Some(first) = batches.first() else {
        return false;
    };
    keys.iter()
        .all(|k| is_fixed_key_type(first.column(k.col_idx).data_type()))
}

/// Lossless order-preserving fixed key for up to 3 integer/temporal/boolean columns.
#[derive(Clone, Copy, Eq, PartialEq)]
struct FixedEntry {
    k0_null: u8,
    k1_null: u8,
    k2_null: u8,
    k0: u64,
    k1: u64,
    k2: u64,
    loc: RowLoc,
}

impl Ord for FixedEntry {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.k0_null
            .cmp(&other.k0_null)
            .then_with(|| self.k0.cmp(&other.k0))
            .then_with(|| self.k1_null.cmp(&other.k1_null))
            .then_with(|| self.k1.cmp(&other.k1))
            .then_with(|| self.k2_null.cmp(&other.k2_null))
            .then_with(|| self.k2.cmp(&other.k2))
            .then_with(|| self.loc.cmp(&other.loc))
    }
}

impl PartialOrd for FixedEntry {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
const fn null_rank(nulls_first: bool) -> u8 {
    if nulls_first { 0 } else { 2 }
}

fn encode_signed_col<T: ArrowPrimitiveType>(
    arr: &dyn Array,
    key: ResolvedKey,
    out: &mut [(u8, u64)],
) where
    T::Native: Into<i64>,
{
    let prim = arr.as_any().downcast_ref::<PrimitiveArray<T>>().unwrap();
    let nr = null_rank(key.nulls_first);
    let flip = if key.descending { u64::MAX } else { 0 };
    if prim.null_count() == 0 {
        for (dst, &v) in out.iter_mut().zip(prim.values().iter()) {
            let ord = (v.into().cast_unsigned() ^ (1_u64 << 63)) ^ flip;
            *dst = (1, ord);
        }
        return;
    }
    for (i, dst) in out.iter_mut().enumerate() {
        if prim.is_valid(i) {
            let ord = (prim.value(i).into().cast_unsigned() ^ (1_u64 << 63)) ^ flip;
            *dst = (1, ord);
        } else {
            *dst = (nr, 0);
        }
    }
}

fn encode_unsigned_col<T: ArrowPrimitiveType>(
    arr: &dyn Array,
    key: ResolvedKey,
    out: &mut [(u8, u64)],
) where
    T::Native: Into<u64>,
{
    let prim = arr.as_any().downcast_ref::<PrimitiveArray<T>>().unwrap();
    let nr = null_rank(key.nulls_first);
    let flip = if key.descending { u64::MAX } else { 0 };
    if prim.null_count() == 0 {
        for (dst, &v) in out.iter_mut().zip(prim.values().iter()) {
            *dst = (1, v.into() ^ flip);
        }
        return;
    }
    for (i, dst) in out.iter_mut().enumerate() {
        if prim.is_valid(i) {
            *dst = (1, prim.value(i).into() ^ flip);
        } else {
            *dst = (nr, 0);
        }
    }
}

fn encode_bool_col(arr: &dyn Array, key: ResolvedKey, out: &mut [(u8, u64)]) {
    let b = arr.as_any().downcast_ref::<BooleanArray>().unwrap();
    let nr = null_rank(key.nulls_first);
    let flip = u64::from(key.descending);
    for (i, dst) in out.iter_mut().enumerate() {
        if b.is_valid(i) {
            *dst = (1, u64::from(b.value(i)) ^ flip);
        } else {
            *dst = (nr, 0);
        }
    }
}

fn encode_fixed_column(arr: &dyn Array, key: ResolvedKey, out: &mut [(u8, u64)]) {
    match arr.data_type() {
        DataType::Int8 => encode_signed_col::<Int8Type>(arr, key, out),
        DataType::Int16 => encode_signed_col::<Int16Type>(arr, key, out),
        DataType::Int32 => encode_signed_col::<Int32Type>(arr, key, out),
        DataType::Int64 => encode_signed_col::<Int64Type>(arr, key, out),
        _ => encode_fixed_unsigned_or_temporal(arr, key, out),
    }
}

fn encode_fixed_unsigned_or_temporal(arr: &dyn Array, key: ResolvedKey, out: &mut [(u8, u64)]) {
    match arr.data_type() {
        DataType::UInt8 => encode_unsigned_col::<UInt8Type>(arr, key, out),
        DataType::UInt16 => encode_unsigned_col::<UInt16Type>(arr, key, out),
        DataType::UInt32 => encode_unsigned_col::<UInt32Type>(arr, key, out),
        DataType::UInt64 => encode_unsigned_col::<UInt64Type>(arr, key, out),
        _ => encode_fixed_temporal_or_bool(arr, key, out),
    }
}

fn encode_fixed_temporal_or_bool(arr: &dyn Array, key: ResolvedKey, out: &mut [(u8, u64)]) {
    match arr.data_type() {
        DataType::Date32 => encode_signed_col::<Date32Type>(arr, key, out),
        DataType::Date64 => encode_signed_col::<Date64Type>(arr, key, out),
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            encode_signed_col::<TimestampMillisecondType>(arr, key, out);
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            encode_signed_col::<TimestampMicrosecondType>(arr, key, out);
        }
        DataType::Boolean => encode_bool_col(arr, key, out),
        _ => unreachable!("checked by all_fixed_keys"),
    }
}

fn build_batch_entries(
    batch: &RecordBatch,
    batch_idx: u32,
    keys: &[ResolvedKey],
    out: &mut [FixedEntry],
) {
    let n = batch.num_rows();
    let mut k0 = vec![(1u8, 0u64); n];
    encode_fixed_column(batch.column(keys[0].col_idx).as_ref(), keys[0], &mut k0);
    let mut k1 = vec![(1u8, 0u64); n];
    if keys.len() >= 2 {
        encode_fixed_column(batch.column(keys[1].col_idx).as_ref(), keys[1], &mut k1);
    }
    let mut k2 = vec![(1u8, 0u64); n];
    if keys.len() >= 3 {
        encode_fixed_column(batch.column(keys[2].col_idx).as_ref(), keys[2], &mut k2);
    }
    for i in 0..n {
        out[i] = FixedEntry {
            k0_null: k0[i].0,
            k1_null: k1[i].0,
            k2_null: k2[i].0,
            k0: k0[i].1,
            k1: k1[i].1,
            k2: k2[i].1,
            loc: RowLoc {
                batch: batch_idx,
                row: u32::try_from(i).unwrap(),
            },
        };
    }
}

fn top_k_batch_fixed(
    batch: &RecordBatch,
    batch_idx: u32,
    keys: &[ResolvedKey],
    end: usize,
) -> Vec<FixedEntry> {
    let n = batch.num_rows();
    if n == 0 {
        return Vec::new();
    }
    let mut entries = vec![
        FixedEntry {
            k0_null: 1,
            k1_null: 1,
            k2_null: 1,
            k0: 0,
            k1: 0,
            k2: 0,
            loc: RowLoc { batch: 0, row: 0 },
        };
        n
    ];
    build_batch_entries(batch, batch_idx, keys, &mut entries);
    let mut heap = BinaryHeap::with_capacity(end + 1);
    for entry in entries {
        if heap.len() < end {
            heap.push(entry);
        } else if let Some(&max_val) = heap.peek()
            && entry < max_val
        {
            heap.pop();
            heap.push(entry);
        }
    }
    heap.into_vec()
}

fn top_k_slice_fixed(
    slice: &[RecordBatch],
    base: usize,
    keys: &[ResolvedKey],
    end: usize,
) -> Vec<FixedEntry> {
    let mut local = Vec::new();
    for (off, b) in slice.iter().enumerate() {
        local.extend(top_k_batch_fixed(
            b,
            u32::try_from(base + off).unwrap(),
            keys,
            end,
        ));
    }
    local
}

fn sort_fixed_top_k(
    batches: &[RecordBatch],
    keys: &[ResolvedKey],
    start: usize,
    end: usize,
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<RowLoc>> {
    check()?;
    let mut candidates = if lanes > 1 && batches.len() >= 2 {
        let chunk = batches.len().div_ceil(lanes);
        let chunks: Vec<Vec<FixedEntry>> = std::thread::scope(|scope| {
            let hs: Vec<_> = batches
                .chunks(chunk)
                .enumerate()
                .map(|(c_idx, slice)| {
                    scope.spawn(move || top_k_slice_fixed(slice, c_idx * chunk, keys, end))
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        chunks.into_iter().flatten().collect()
    } else {
        top_k_slice_fixed(batches, 0, keys, end)
    };
    check()?;
    candidates.sort_unstable();
    Ok(candidates[start..end].iter().map(|e| e.loc).collect())
}

fn sort_fixed_keys(
    batches: &[RecordBatch],
    keys: &[ResolvedKey],
    start: usize,
    end: usize,
    has_fetch: bool,
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<RowLoc>> {
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    if has_fetch && end <= 256 && total_rows >= 4_096 {
        return sort_fixed_top_k(batches, keys, start, end, lanes, check);
    }
    let mut entries = vec![
        FixedEntry {
            k0_null: 1,
            k1_null: 1,
            k2_null: 1,
            k0: 0,
            k1: 0,
            k2: 0,
            loc: RowLoc { batch: 0, row: 0 },
        };
        total_rows
    ];
    fill_all_entries(batches, keys, &mut entries, lanes);
    check()?;
    let sorted = parallel_sort_vec(entries, lanes);
    check()?;
    Ok(sorted[start..end].iter().map(|e| e.loc).collect())
}

fn fill_entries_serial(batches: &[RecordBatch], keys: &[ResolvedKey], entries: &mut [FixedEntry]) {
    let mut cursor = 0usize;
    for (bi, batch) in batches.iter().enumerate() {
        let n = batch.num_rows();
        build_batch_entries(
            batch,
            u32::try_from(bi).unwrap(),
            keys,
            &mut entries[cursor..cursor + n],
        );
        cursor += n;
    }
}

fn fill_all_entries(
    batches: &[RecordBatch],
    keys: &[ResolvedKey],
    entries: &mut [FixedEntry],
    lanes: usize,
) {
    if lanes <= 1 || batches.len() < 2 || entries.len() < PARALLEL_SORT_MIN_ROWS {
        fill_entries_serial(batches, keys, entries);
        return;
    }
    let mut spans = Vec::with_capacity(batches.len());
    let mut rest = entries;
    for (bi, batch) in batches.iter().enumerate() {
        let (part, next) = rest.split_at_mut(batch.num_rows());
        spans.push((u32::try_from(bi).unwrap(), batch, part));
        rest = next;
    }
    let chunk = spans.len().div_ceil(lanes);
    std::thread::scope(|scope| {
        for group in spans.chunks_mut(chunk) {
            scope.spawn(move || {
                for (bi, batch, dst) in group.iter_mut() {
                    build_batch_entries(batch, *bi, keys, dst);
                }
            });
        }
    });
}

/// Deterministic parallel sample-split merge sort (zero extra crates).
pub(in crate::operator) fn parallel_sort_vec<T: Ord + Copy + Send + Sync>(
    mut data: Vec<T>,
    lanes: usize,
) -> Vec<T> {
    let p = lanes.clamp(1, MAX_SORT_LANES);
    if p <= 1 || data.len() < PARALLEL_SORT_MIN_ROWS {
        data.sort_unstable();
        return data;
    }
    let chunk = data.len().div_ceil(p);
    std::thread::scope(|scope| {
        for part in data.chunks_mut(chunk) {
            scope.spawn(move || part.sort_unstable());
        }
    });
    let runs: Vec<&[T]> = data.chunks(chunk).collect();
    let splitters = choose_splitters(&runs, p);
    let ranges = partition_runs(&runs, &splitters);
    let bucket_lens: Vec<usize> = (0..runs.len())
        .map(|b| ranges.iter().map(|r| r[b].1 - r[b].0).sum::<usize>())
        .collect();
    let mut out = vec![data[0]; data.len()];
    std::thread::scope(|scope| {
        let mut rest = &mut out[..];
        for (b, &len) in bucket_lens.iter().enumerate() {
            let (dst, next) = rest.split_at_mut(len);
            let runs_ref = &runs;
            let ranges_ref = &ranges;
            scope.spawn(move || merge_bucket(runs_ref, ranges_ref, b, dst));
            rest = next;
        }
    });
    out
}

fn choose_splitters<T: Ord + Copy>(runs: &[&[T]], p: usize) -> Vec<T> {
    let mut samples = Vec::with_capacity(runs.len() * p);
    for run in runs {
        if run.is_empty() {
            continue;
        }
        for k in 1..=p {
            let idx = (k * run.len() / (p + 1)).min(run.len() - 1);
            samples.push(run[idx]);
        }
    }
    samples.sort_unstable();
    let mut splitters = Vec::with_capacity(runs.len().saturating_sub(1));
    for b in 1..runs.len() {
        let idx = (b * samples.len() / runs.len()).min(samples.len() - 1);
        splitters.push(samples[idx]);
    }
    splitters
}

fn partition_runs<T: Ord>(runs: &[&[T]], splitters: &[T]) -> Vec<Vec<(usize, usize)>> {
    let buckets = splitters.len() + 1;
    runs.iter()
        .map(|run| {
            let mut res = Vec::with_capacity(buckets);
            let mut prev = 0usize;
            for sp in splitters {
                let pos = run.partition_point(|x| x <= sp);
                res.push((prev, pos));
                prev = pos;
            }
            res.push((prev, run.len()));
            res
        })
        .collect()
}

fn merge_bucket<T: Ord + Copy>(
    runs: &[&[T]],
    ranges: &[Vec<(usize, usize)>],
    bucket: usize,
    dst: &mut [T],
) {
    let mut cursors: Vec<(&[T], usize)> = runs
        .iter()
        .zip(ranges)
        .filter_map(|(run, r)| {
            let (s, e) = r[bucket];
            (s < e).then_some((&run[s..e], 0usize))
        })
        .collect();
    if cursors.len() == 1 {
        dst.copy_from_slice(cursors[0].0);
        return;
    }
    for slot in dst.iter_mut() {
        let mut best = 0usize;
        let mut best_val = cursors[0].0[cursors[0].1];
        for (i, (slice, pos)) in cursors.iter().enumerate().skip(1) {
            let v = slice[*pos];
            if v < best_val {
                best_val = v;
                best = i;
            }
        }
        *slot = best_val;
        cursors[best].1 += 1;
        if cursors[best].1 == cursors[best].0.len() {
            cursors.swap_remove(best);
        }
    }
}

// ---------- General RowConverter fallback (Utf8 / > 3 keys) ----------

fn sort_row_converter_keys(
    batches: &[RecordBatch],
    keys: &[ResolvedKey],
    start: usize,
    end: usize,
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<RowLoc>> {
    let fields: Vec<SortField> = keys
        .iter()
        .map(|k| {
            SortField::new_with_options(
                batches[0].column(k.col_idx).data_type().clone(),
                k.sort_options(),
            )
        })
        .collect();
    let converter = Arc::new(RowConverter::new(fields).map_err(owned::error)?);
    let rows_per_batch = convert_rows_parallel(batches, keys, &converter, lanes)?;
    check()?;
    let total: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let mut locs = Vec::with_capacity(total);
    for (bi, b) in batches.iter().enumerate() {
        let b_u32 = u32::try_from(bi).unwrap();
        for r in 0..b.num_rows() {
            locs.push(RowLoc {
                batch: b_u32,
                row: u32::try_from(r).unwrap(),
            });
        }
    }
    let cmp = |a: &RowLoc, b: &RowLoc| {
        let ra = rows_per_batch[a.batch as usize].row(a.row as usize);
        let rb = rows_per_batch[b.batch as usize].row(b.row as usize);
        ra.cmp(&rb).then_with(|| a.cmp(b))
    };
    Ok(sort_locs_by(locs, cmp, lanes, start, end))
}

fn convert_rows_parallel(
    batches: &[RecordBatch],
    keys: &[ResolvedKey],
    converter: &Arc<RowConverter>,
    lanes: usize,
) -> Result<Vec<Rows>> {
    if lanes <= 1 || batches.len() < 2 {
        return batches
            .iter()
            .map(|b| {
                let cols: Vec<_> = keys.iter().map(|k| b.column(k.col_idx).clone()).collect();
                converter.convert_columns(&cols).map_err(owned::error)
            })
            .collect();
    }
    std::thread::scope(|scope| {
        let hs: Vec<_> = batches
            .iter()
            .map(|b| {
                let conv = Arc::clone(converter);
                scope.spawn(move || {
                    let cols: Vec<_> = keys.iter().map(|k| b.column(k.col_idx).clone()).collect();
                    conv.convert_columns(&cols).map_err(owned::error)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

fn sort_locs_by<F>(
    mut locs: Vec<RowLoc>,
    cmp: F,
    lanes: usize,
    start: usize,
    end: usize,
) -> Vec<RowLoc>
where
    F: Fn(&RowLoc, &RowLoc) -> Ordering + Sync,
{
    let p = lanes.clamp(1, MAX_SORT_LANES);
    if p <= 1 || locs.len() < PARALLEL_SORT_MIN_ROWS {
        locs.sort_unstable_by(&cmp);
        return locs[start..end].to_vec();
    }
    let chunk = locs.len().div_ceil(p);
    std::thread::scope(|scope| {
        for part in locs.chunks_mut(chunk) {
            let cmp_ref = &cmp;
            scope.spawn(move || part.sort_unstable_by(cmp_ref));
        }
    });
    let runs: Vec<&[RowLoc]> = locs.chunks(chunk).collect();
    kway_merge_by(&runs, &cmp, start, end)
}

fn kway_merge_by<F>(runs: &[&[RowLoc]], cmp: &F, start: usize, end: usize) -> Vec<RowLoc>
where
    F: Fn(&RowLoc, &RowLoc) -> Ordering,
{
    let mut cursors: Vec<(&[RowLoc], usize)> = runs
        .iter()
        .filter(|r| !r.is_empty())
        .map(|&r| (r, 0usize))
        .collect();
    let mut out = Vec::with_capacity(end - start);
    for idx in 0..end {
        let mut best = 0usize;
        let mut best_val = cursors[0].0[cursors[0].1];
        for (i, (s, pos)) in cursors.iter().enumerate().skip(1) {
            let v = s[*pos];
            if cmp(&v, &best_val).is_lt() {
                best_val = v;
                best = i;
            }
        }
        if idx >= start {
            out.push(best_val);
        }
        cursors[best].1 += 1;
        if cursors[best].1 == cursors[best].0.len() {
            cursors.swap_remove(best);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{
        Date32Array, Date64Array, Int8Array, Int16Array, Int32Array, Int64Array, StringArray,
        TimestampMicrosecondArray, TimestampMillisecondArray, UInt8Array, UInt16Array, UInt32Array,
        UInt64Array,
    };
    use datafusion::arrow::datatypes::{Field, Schema};

    fn key(col_idx: usize, descending: bool, nulls_first: bool) -> ResolvedKey {
        ResolvedKey {
            col_idx,
            descending,
            nulls_first,
        }
    }

    fn fixed_batches(rows_per_batch: usize) -> Vec<RecordBatch> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("i8", DataType::Int8, true),
            Field::new("i16", DataType::Int16, false),
            Field::new("i32", DataType::Int32, false),
            Field::new("i64", DataType::Int64, true),
            Field::new("u8", DataType::UInt8, false),
            Field::new("u16", DataType::UInt16, false),
            Field::new("u32", DataType::UInt32, false),
            Field::new("u64", DataType::UInt64, true),
            Field::new("d32", DataType::Date32, false),
            Field::new("d64", DataType::Date64, false),
            Field::new(
                "ts_ms",
                DataType::Timestamp(TimeUnit::Millisecond, None),
                false,
            ),
            Field::new(
                "ts_us",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            ),
            Field::new("b", DataType::Boolean, true),
            Field::new("s", DataType::Utf8, true),
        ]));
        (0..2)
            .map(|bi| {
                let base = bi * rows_per_batch;
                let vals: Vec<usize> = (0..rows_per_batch)
                    .map(|i| (base + i).wrapping_mul(37) % 1009)
                    .collect();
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(
                            vals.iter()
                                .map(|&v| (v % 13 != 0).then(|| i8::try_from(v % 100).unwrap()))
                                .collect::<Int8Array>(),
                        ),
                        Arc::new(Int16Array::from_iter_values(
                            vals.iter().map(|&v| i16::try_from(v).unwrap()),
                        )),
                        Arc::new(Int32Array::from_iter_values(
                            vals.iter().map(|&v| i32::try_from(v).unwrap()),
                        )),
                        Arc::new(
                            vals.iter()
                                .map(|&v| (v % 19 != 0).then(|| i64::try_from(v).unwrap()))
                                .collect::<Int64Array>(),
                        ),
                        Arc::new(UInt8Array::from_iter_values(
                            vals.iter().map(|&v| u8::try_from(v % 200).unwrap()),
                        )),
                        Arc::new(UInt16Array::from_iter_values(
                            vals.iter().map(|&v| u16::try_from(v).unwrap()),
                        )),
                        Arc::new(UInt32Array::from_iter_values(
                            vals.iter().map(|&v| u32::try_from(v).unwrap()),
                        )),
                        Arc::new(
                            vals.iter()
                                .map(|&v| (v % 23 != 0).then(|| u64::try_from(v).unwrap()))
                                .collect::<UInt64Array>(),
                        ),
                        Arc::new(Date32Array::from_iter_values(
                            vals.iter().map(|&v| i32::try_from(v).unwrap()),
                        )),
                        Arc::new(Date64Array::from_iter_values(
                            vals.iter().map(|&v| i64::try_from(v).unwrap()),
                        )),
                        Arc::new(TimestampMillisecondArray::from_iter_values(
                            vals.iter().map(|&v| i64::try_from(v).unwrap()),
                        )),
                        Arc::new(TimestampMicrosecondArray::from_iter_values(
                            vals.iter().map(|&v| i64::try_from(v).unwrap()),
                        )),
                        Arc::new(
                            vals.iter()
                                .map(|&v| (v % 11 != 0).then_some(v % 2 == 0))
                                .collect::<BooleanArray>(),
                        ),
                        Arc::new(
                            vals.iter()
                                .map(|&v| (v % 17 != 0).then(|| format!("k{v:04}")))
                                .collect::<StringArray>(),
                        ),
                    ],
                )
                .unwrap()
            })
            .collect()
    }

    #[test]
    fn fixed_parallel_and_top_k_sort_match_serial_across_all_fixed_types() {
        let batches = fixed_batches(10_000);
        let key_sets = [
            vec![
                key(0, true, true),
                key(1, false, false),
                key(2, true, false),
            ],
            vec![
                key(3, false, true),
                key(4, true, false),
                key(5, false, false),
            ],
            vec![
                key(6, true, false),
                key(7, false, true),
                key(8, true, false),
            ],
            vec![
                key(9, false, false),
                key(10, true, false),
                key(11, false, false),
            ],
            vec![key(12, true, true), key(3, false, false)],
        ];
        for keys in &key_sets {
            let s1 = sort_multi_batch_locs(&batches, keys, 0, None, 1, &|| Ok(())).unwrap();
            let s4 = sort_multi_batch_locs(&batches, keys, 0, None, 4, &|| Ok(())).unwrap();
            assert_eq!(s1, s4);
            let tk1 = sort_multi_batch_locs(&batches, keys, 5, Some(32), 1, &|| Ok(())).unwrap();
            let tk4 = sort_multi_batch_locs(&batches, keys, 5, Some(32), 4, &|| Ok(())).unwrap();
            assert_eq!(tk1, s1[5..37]);
            assert_eq!(tk4, s1[5..37]);
        }
    }

    #[test]
    fn row_converter_parallel_fallback_matches_serial_for_utf8_and_four_keys() {
        let batches = fixed_batches(10_000);
        let utf8_keys = vec![key(13, false, true), key(3, true, false)];
        let s1 = sort_multi_batch_locs(&batches, &utf8_keys, 0, None, 1, &|| Ok(())).unwrap();
        let s4 = sort_multi_batch_locs(&batches, &utf8_keys, 0, None, 4, &|| Ok(())).unwrap();
        assert_eq!(s1, s4);
        let four_keys = vec![
            key(0, false, false),
            key(1, true, false),
            key(2, false, false),
            key(3, true, true),
        ];
        let f1 = sort_multi_batch_locs(&batches, &four_keys, 10, Some(25), 1, &|| Ok(())).unwrap();
        let f4 = sort_multi_batch_locs(&batches, &four_keys, 10, Some(25), 4, &|| Ok(())).unwrap();
        assert_eq!(f1, f4);
        assert!(
            sort_multi_batch_locs(&batches, &utf8_keys, 99_999, Some(10), 4, &|| Ok(()))
                .unwrap()
                .is_empty()
        );
    }
}
