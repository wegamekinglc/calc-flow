//! Native parallel hash deduplication for `DistinctOperator` (zero `DataFusion` spin-up).

use std::sync::Arc;

use ahash::RandomState;
use datafusion::{
    arrow::{
        array::{
            Array, ArrayRef, BooleanArray, GenericStringArray, LargeStringArray, OffsetSizeTrait,
            PrimitiveArray, StringArray,
        },
        buffer::{BooleanBuffer, MutableBuffer, NullBuffer, OffsetBuffer, ScalarBuffer},
        datatypes::{
            ArrowPrimitiveType, DataType, Date32Type, Date64Type, Int8Type, Int16Type, Int32Type,
            Int64Type, SchemaRef, TimeUnit, TimestampMicrosecondType, TimestampMillisecondType,
            UInt8Type, UInt16Type, UInt32Type, UInt64Type,
        },
        record_batch::RecordBatch,
        row::{RowConverter, Rows, SortField},
    },
    execution::memory_pool::MemoryPool,
};
use hashbrown::HashTable;

use super::owned;
use crate::operator::order::gather::{RowLoc, gather_batch_parallel};
use crate::{Batch, BatchMetadata, JsonMap, Result};

const PARALLEL_DISTINCT_ROWS: usize = 32_768;
const MAX_DISTINCT_LANES: usize = 8;

#[inline]
const fn mix64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

/// Native workspace reservation bound (~3x history, replacing `DataFusion`'s 16x bound).
pub(super) fn native_workspace_bound(history_charge: usize, rows: usize) -> Result<usize> {
    let table_est = owned::mul(rows.max(16), 32)?;
    let base = owned::add(history_charge, table_est)?;
    owned::add(base, 8192)
}

struct DistinctCtx<'a> {
    batches: &'a [RecordBatch],
    output_schema: &'a SchemaRef,
    columns: &'a [String],
    metadata: &'a BatchMetadata,
    pool: &'a Arc<dyn MemoryPool>,
    lanes: usize,
    check: &'a (dyn Fn() -> Result<()> + Sync),
}

fn resolve_col_indices(
    schema: &datafusion::arrow::datatypes::Schema,
    columns: &[String],
) -> Result<Vec<usize>> {
    columns
        .iter()
        .map(|c| schema.index_of(c).map_err(owned::error))
        .collect()
}

fn dispatch_non_empty_distinct(
    ctx: &DistinctCtx<'_>,
    col_indices: &[usize],
) -> Result<owned::OwnedBatch> {
    if let [col_idx] = col_indices
        && let Some(res) = try_single_prim_distinct(ctx, *col_idx)?
    {
        return Ok(res);
    }
    if let Some(res) = try_inline_utf8_i64_distinct(ctx, col_indices)? {
        return Ok(res);
    }
    general_distinct(ctx, col_indices)
}

/// Deduplicates `history` over `columns` natively (1T or multi-threaded),
/// preserving `OwnedStatePool` prepaid budgets and `TARGET_ALLOCATIONS` invariants.
pub(super) fn execute_native_distinct(
    name: &str,
    history: &owned::OwnedBatch,
    columns: &[String],
    output_schema: &SchemaRef,
    pool: &Arc<dyn MemoryPool>,
    threads: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<owned::OwnedBatch> {
    check()?;
    let table = history.batch.table_payload()?;
    let batches = table.batches();
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let _workspace = owned::reserve(
        pool,
        native_workspace_bound(history.charge(), total_rows)?,
        "native distinct workspace",
    )?;
    let metadata = BatchMetadata::new(name, 0, JsonMap::new())?;
    if total_rows == 0 {
        return empty_distinct_output(output_schema, columns, &metadata, pool);
    }
    let col_indices = resolve_col_indices(table.schema(), columns)?;
    let ctx = DistinctCtx {
        batches,
        output_schema,
        columns,
        metadata: &metadata,
        pool,
        lanes: threads.clamp(1, MAX_DISTINCT_LANES),
        check,
    };
    dispatch_non_empty_distinct(&ctx, &col_indices)
}

fn empty_distinct_output(
    output_schema: &SchemaRef,
    columns: &[String],
    metadata: &BatchMetadata,
    pool: &Arc<dyn MemoryPool>,
) -> Result<owned::OwnedBatch> {
    let zeros = vec![0usize; columns.len()];
    let no_nulls = vec![false; columns.len()];
    let (data_lease, meta_lease) = owned::reserve_detached_output(
        output_schema,
        columns,
        0,
        &zeros,
        &no_nulls,
        metadata,
        pool,
    )?;
    owned::record_target_allocation();
    let schema = owned::fresh_schema(output_schema);
    for _ in columns {
        owned::record_target_allocation();
    }
    let batch = Batch::table(vec![RecordBatch::new_empty(schema)], metadata.clone())?;
    owned::finish_adopted_output(batch, data_lease, meta_lease)
}

// ---------- Fast single-column primitive distinct ----------

fn try_single_prim_distinct(
    ctx: &DistinctCtx<'_>,
    col_idx: usize,
) -> Result<Option<owned::OwnedBatch>> {
    match ctx.batches[0].column(col_idx).data_type() {
        DataType::Int64 => dedup_prim::<Int64Type>(ctx, col_idx, i64::cast_unsigned).map(Some),
        DataType::UInt64 => dedup_prim::<UInt64Type>(ctx, col_idx, |v| v).map(Some),
        DataType::Int32 => {
            dedup_prim::<Int32Type>(ctx, col_idx, |v| i64::from(v).cast_unsigned()).map(Some)
        }
        DataType::UInt32 => dedup_prim::<UInt32Type>(ctx, col_idx, u64::from).map(Some),
        _ => try_single_prim_extra(ctx, col_idx),
    }
}

fn try_single_prim_extra(
    ctx: &DistinctCtx<'_>,
    col_idx: usize,
) -> Result<Option<owned::OwnedBatch>> {
    match ctx.batches[0].column(col_idx).data_type() {
        DataType::Int8 => {
            dedup_prim::<Int8Type>(ctx, col_idx, |v| i64::from(v).cast_unsigned()).map(Some)
        }
        DataType::Int16 => {
            dedup_prim::<Int16Type>(ctx, col_idx, |v| i64::from(v).cast_unsigned()).map(Some)
        }
        DataType::UInt8 => dedup_prim::<UInt8Type>(ctx, col_idx, u64::from).map(Some),
        DataType::UInt16 => dedup_prim::<UInt16Type>(ctx, col_idx, u64::from).map(Some),
        _ => try_single_prim_temporal(ctx, col_idx),
    }
}

fn try_single_prim_temporal(
    ctx: &DistinctCtx<'_>,
    col_idx: usize,
) -> Result<Option<owned::OwnedBatch>> {
    match ctx.batches[0].column(col_idx).data_type() {
        DataType::Date32 => {
            dedup_prim::<Date32Type>(ctx, col_idx, |v| i64::from(v).cast_unsigned()).map(Some)
        }
        DataType::Date64 => dedup_prim::<Date64Type>(ctx, col_idx, i64::cast_unsigned).map(Some),
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            dedup_prim::<TimestampMillisecondType>(ctx, col_idx, i64::cast_unsigned).map(Some)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            dedup_prim::<TimestampMicrosecondType>(ctx, col_idx, i64::cast_unsigned).map(Some)
        }
        _ => Ok(None),
    }
}

fn dedup_prim<T: ArrowPrimitiveType>(
    ctx: &DistinctCtx<'_>,
    col_idx: usize,
    to_u64: fn(T::Native) -> u64,
) -> Result<owned::OwnedBatch>
where
    T::Native: Eq + Copy + Send + Sync,
{
    let total_rows: usize = ctx.batches.iter().map(RecordBatch::num_rows).sum();
    let (uniques, has_null) = if ctx.lanes > 1 && total_rows >= PARALLEL_DISTINCT_ROWS {
        dedup_prim_parallel::<T>(ctx.batches, col_idx, ctx.lanes, to_u64, ctx.check)?
    } else {
        dedup_prim_serial::<T>(ctx.batches, col_idx, to_u64, ctx.check)?
    };
    materialize_prim_distinct::<T>(ctx, col_idx, uniques, has_null)
}

fn materialize_prim_distinct<T: ArrowPrimitiveType>(
    ctx: &DistinctCtx<'_>,
    col_idx: usize,
    mut uniques: Vec<T::Native>,
    has_null: bool,
) -> Result<owned::OwnedBatch> {
    let out_rows = uniques.len() + usize::from(has_null);
    let (data_lease, meta_lease) = owned::reserve_detached_output(
        ctx.output_schema,
        ctx.columns,
        out_rows,
        &[0],
        &[has_null],
        ctx.metadata,
        ctx.pool,
    )?;
    owned::record_target_allocation();
    let schema = owned::fresh_schema(ctx.output_schema);
    owned::record_target_allocation();
    let nulls = build_prim_distinct_nulls(&mut uniques, has_null);
    let dtype = owned::own_dtype(ctx.batches[0].column(col_idx).data_type());
    let mut buf = MutableBuffer::with_capacity(uniques.len() * size_of::<T::Native>());
    buf.extend_from_slice(&uniques);
    let values = ScalarBuffer::<T::Native>::new(buf.into(), 0, uniques.len());
    let array: ArrayRef = Arc::new(PrimitiveArray::<T>::new(values, nulls).with_data_type(dtype));
    let record = RecordBatch::try_new(schema, vec![array]).map_err(owned::error)?;
    let batch = Batch::table(vec![record], ctx.metadata.clone())?;
    owned::finish_adopted_output(batch, data_lease, meta_lease)
}

fn build_prim_distinct_nulls<N: Default>(
    uniques: &mut Vec<N>,
    has_null: bool,
) -> Option<NullBuffer> {
    if !has_null {
        return None;
    }
    let valid_len = uniques.len();
    uniques.push(N::default());
    let total = uniques.len();
    let mut bits = MutableBuffer::from_len_zeroed(total.div_ceil(8));
    let slice = bits.as_slice_mut();
    for i in 0..valid_len {
        slice[i / 8] |= 1 << (i % 8);
    }
    Some(NullBuffer::new(BooleanBuffer::new(bits.into(), 0, total)))
}

fn dedup_prim_serial<T: ArrowPrimitiveType>(
    batches: &[RecordBatch],
    col_idx: usize,
    to_u64: fn(T::Native) -> u64,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<(Vec<T::Native>, bool)>
where
    T::Native: Eq + Copy,
{
    let total: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let est = (total / 4).min(65_536);
    let mut table: HashTable<T::Native> = HashTable::with_capacity(est);
    let mut uniques = Vec::with_capacity(est);
    let mut has_null = false;
    for batch in batches {
        let arr = batch
            .column(col_idx)
            .as_any()
            .downcast_ref::<PrimitiveArray<T>>()
            .unwrap();
        has_null |= insert_prim_array(arr, &mut table, &mut uniques, to_u64, check)?;
    }
    Ok((uniques, has_null))
}

fn insert_prim_val<N: Eq + Copy>(
    v: N,
    table: &mut HashTable<N>,
    uniques: &mut Vec<N>,
    to_u64: fn(N) -> u64,
) {
    let h = mix64(to_u64(v));
    if table.find(h, |&x| x == v).is_none() {
        table.insert_unique(h, v, |&x| mix64(to_u64(x)));
        uniques.push(v);
    }
}

fn insert_prim_array<T: ArrowPrimitiveType>(
    arr: &PrimitiveArray<T>,
    table: &mut HashTable<T::Native>,
    uniques: &mut Vec<T::Native>,
    to_u64: fn(T::Native) -> u64,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<bool>
where
    T::Native: Eq + Copy,
{
    let vals = arr.values().as_ref();
    if arr.null_count() == 0 {
        for (i, &v) in vals.iter().enumerate() {
            owned::check_row(i, check)?;
            insert_prim_val(v, table, uniques, to_u64);
        }
        return Ok(false);
    }
    let mut has_null = false;
    for (i, &v) in vals.iter().enumerate() {
        owned::check_row(i, check)?;
        if arr.is_valid(i) {
            insert_prim_val(v, table, uniques, to_u64);
        } else {
            has_null = true;
        }
    }
    Ok(has_null)
}

fn dedup_prim_parallel<T: ArrowPrimitiveType>(
    batches: &[RecordBatch],
    col_idx: usize,
    lanes: usize,
    to_u64: fn(T::Native) -> u64,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<(Vec<T::Native>, bool)>
where
    T::Native: Eq + Copy + Send + Sync,
{
    let parts = lanes.next_power_of_two().min(MAX_DISTINCT_LANES);
    let mask = parts - 1;
    let scattered: Vec<(Vec<Vec<T::Native>>, bool)> = std::thread::scope(|scope| {
        let chunk = batches.len().div_ceil(parts).max(1);
        let hs: Vec<_> = batches
            .chunks(chunk)
            .map(|slice| {
                scope.spawn(move || scatter_prim_chunk::<T>(slice, col_idx, parts, mask, to_u64))
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    check()?;
    let has_null = scattered.iter().any(|(_, n)| *n);
    let per_part: Vec<Vec<T::Native>> = std::thread::scope(|scope| {
        let hs: Vec<_> = (0..parts)
            .map(|p| {
                let scattered_ref = &scattered;
                scope.spawn(move || dedup_prim_partition::<T>(scattered_ref, p, to_u64))
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    check()?;
    let total_unique: usize = per_part.iter().map(Vec::len).sum();
    let mut uniques = Vec::with_capacity(total_unique + usize::from(has_null));
    for part in per_part {
        uniques.extend(part);
    }
    Ok((uniques, has_null))
}

fn scatter_prim_chunk<T: ArrowPrimitiveType>(
    batches: &[RecordBatch],
    col_idx: usize,
    parts: usize,
    mask: usize,
    to_u64: fn(T::Native) -> u64,
) -> (Vec<Vec<T::Native>>, bool)
where
    T::Native: Copy,
{
    let slice_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let cap = (slice_rows / parts).saturating_add(64);
    let mut buckets: Vec<Vec<T::Native>> = (0..parts).map(|_| Vec::with_capacity(cap)).collect();
    let mut has_null = false;
    let mask_u64 = u64::try_from(mask).unwrap();
    for batch in batches {
        let arr = batch
            .column(col_idx)
            .as_any()
            .downcast_ref::<PrimitiveArray<T>>()
            .unwrap();
        let vals = arr.values().as_ref();
        if arr.null_count() == 0 {
            for &v in vals {
                let p = usize::try_from(mix64(to_u64(v)) & mask_u64).unwrap();
                buckets[p].push(v);
            }
        } else {
            for (i, &v) in vals.iter().enumerate() {
                if arr.is_valid(i) {
                    let p = usize::try_from(mix64(to_u64(v)) & mask_u64).unwrap();
                    buckets[p].push(v);
                } else {
                    has_null = true;
                }
            }
        }
    }
    (buckets, has_null)
}

fn dedup_prim_partition<T: ArrowPrimitiveType>(
    scattered: &[(Vec<Vec<T::Native>>, bool)],
    part: usize,
    to_u64: fn(T::Native) -> u64,
) -> Vec<T::Native>
where
    T::Native: Eq + Copy,
{
    let est: usize = scattered.iter().map(|(b, _)| b[part].len()).sum();
    let mut table: HashTable<T::Native> = HashTable::with_capacity(est / 4);
    let mut out = Vec::with_capacity(est / 4);
    for (buckets, _) in scattered {
        for &v in &buckets[part] {
            let h = mix64(to_u64(v));
            if table.find(h, |&x| x == v).is_none() {
                table.insert_unique(h, v, |&x| mix64(to_u64(x)));
                out.push(v);
            }
        }
    }
    out
}

// ---------- Inline SSO 2-col (Utf8, Int64) / (Int64, Utf8) distinct ----------

const INLINE_STR_MAX: usize = 16;

#[derive(Copy, Clone, Eq, PartialEq)]
struct StrIntKey {
    val: u64,
    bytes: [u8; INLINE_STR_MAX],
    len: u8,
    flags: u8,
}

impl StrIntKey {
    #[inline]
    fn hash64(self) -> u64 {
        let lo = u64::from_le_bytes(self.bytes[0..8].try_into().unwrap());
        let hi = u64::from_le_bytes(self.bytes[8..16].try_into().unwrap());
        let meta = (u64::from(self.len) << 8) | u64::from(self.flags);
        mix64(lo ^ mix64(hi ^ mix64(self.val ^ meta)))
    }
}

#[inline]
fn build_str_int_key(
    s_arr: &StringArray,
    i_arr: &PrimitiveArray<Int64Type>,
    row: usize,
) -> Option<StrIntKey> {
    let mut bytes = [0u8; INLINE_STR_MAX];
    let mut len = 0u8;
    let mut flags = 0u8;
    if s_arr.null_count() == 0 || s_arr.is_valid(row) {
        let s = s_arr.value(row).as_bytes();
        if s.len() > INLINE_STR_MAX {
            return None;
        }
        bytes[..s.len()].copy_from_slice(s);
        len = u8::try_from(s.len()).unwrap();
        flags |= 1;
    }
    let val = if i_arr.null_count() == 0 || i_arr.is_valid(row) {
        flags |= 2;
        i_arr.value(row).cast_unsigned()
    } else {
        0
    };
    Some(StrIntKey {
        val,
        bytes,
        len,
        flags,
    })
}

fn match_utf8_i64_pair(
    batches: &[RecordBatch],
    col_indices: &[usize],
) -> Option<(usize, usize, bool)> {
    if col_indices.len() != 2 {
        return None;
    }
    let dt0 = batches[0].column(col_indices[0]).data_type();
    let dt1 = batches[0].column(col_indices[1]).data_type();
    match (dt0, dt1) {
        (DataType::Utf8, DataType::Int64) => Some((col_indices[0], col_indices[1], false)),
        (DataType::Int64, DataType::Utf8) => Some((col_indices[1], col_indices[0], true)),
        _ => None,
    }
}

fn try_inline_utf8_i64_distinct(
    ctx: &DistinctCtx<'_>,
    col_indices: &[usize],
) -> Result<Option<owned::OwnedBatch>> {
    let Some((str_col, int_col, swapped)) = match_utf8_i64_pair(ctx.batches, col_indices) else {
        return Ok(None);
    };
    let total_rows: usize = ctx.batches.iter().map(RecordBatch::num_rows).sum();
    let maybe_uniques = if ctx.lanes > 1 && total_rows >= PARALLEL_DISTINCT_ROWS {
        dedup_str_int_parallel(ctx.batches, str_col, int_col, ctx.lanes, ctx.check)?
    } else {
        dedup_str_int_serial(ctx.batches, str_col, int_col, total_rows, ctx.check)?
    };
    let Some(uniques) = maybe_uniques else {
        return Ok(None);
    };
    materialize_str_int(ctx, &uniques, swapped).map(Some)
}

fn dedup_str_int_serial(
    batches: &[RecordBatch],
    str_col: usize,
    int_col: usize,
    total_rows: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Option<Vec<StrIntKey>>> {
    let est = (total_rows / 4).min(65_536);
    let mut table: HashTable<(u64, StrIntKey)> = HashTable::with_capacity(est);
    let mut out = Vec::with_capacity(est);
    for batch in batches {
        let s_arr = batch
            .column(str_col)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let i_arr = batch
            .column(int_col)
            .as_any()
            .downcast_ref::<PrimitiveArray<Int64Type>>()
            .unwrap();
        if !insert_str_int_batch(s_arr, i_arr, &mut table, &mut out, check)? {
            return Ok(None);
        }
    }
    Ok(Some(out))
}

fn insert_str_int_batch(
    s_arr: &StringArray,
    i_arr: &PrimitiveArray<Int64Type>,
    table: &mut HashTable<(u64, StrIntKey)>,
    out: &mut Vec<StrIntKey>,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<bool> {
    for r in 0..s_arr.len() {
        owned::check_row(r, check)?;
        let Some(key) = build_str_int_key(s_arr, i_arr, r) else {
            return Ok(false);
        };
        let h = key.hash64();
        if table.find(h, |&(eh, ek)| eh == h && ek == key).is_none() {
            table.insert_unique(h, (h, key), |&(eh, _)| eh);
            out.push(key);
        }
    }
    Ok(true)
}

fn scatter_str_int_slice(
    batches: &[RecordBatch],
    str_col: usize,
    int_col: usize,
    parts: usize,
    mask: usize,
) -> Option<Vec<Vec<(u64, StrIntKey)>>> {
    let mask_u64 = u64::try_from(mask).unwrap();
    let total: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let cap = (total / parts).saturating_add(64);
    let mut buckets: Vec<Vec<(u64, StrIntKey)>> =
        (0..parts).map(|_| Vec::with_capacity(cap)).collect();
    for batch in batches {
        let s_arr = batch
            .column(str_col)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let i_arr = batch
            .column(int_col)
            .as_any()
            .downcast_ref::<PrimitiveArray<Int64Type>>()
            .unwrap();
        for r in 0..s_arr.len() {
            let key = build_str_int_key(s_arr, i_arr, r)?;
            let h = key.hash64();
            let p = usize::try_from(h & mask_u64).unwrap();
            buckets[p].push((h, key));
        }
    }
    Some(buckets)
}

fn dedup_str_int_partition(
    scattered: &[Vec<Vec<(u64, StrIntKey)>>],
    part: usize,
) -> Vec<StrIntKey> {
    let est: usize = scattered.iter().map(|b| b[part].len()).sum();
    let mut table: HashTable<(u64, StrIntKey)> = HashTable::with_capacity(est / 4);
    let mut out = Vec::with_capacity(est / 4);
    for buckets in scattered {
        for &(h, key) in &buckets[part] {
            if table.find(h, |&(eh, ek)| eh == h && ek == key).is_none() {
                table.insert_unique(h, (h, key), |&(eh, _)| eh);
                out.push(key);
            }
        }
    }
    out
}

type StrIntBuckets = Vec<Vec<(u64, StrIntKey)>>;

fn dedup_str_int_parallel(
    batches: &[RecordBatch],
    str_col: usize,
    int_col: usize,
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Option<Vec<StrIntKey>>> {
    let parts = lanes.next_power_of_two().min(MAX_DISTINCT_LANES);
    let mask = parts - 1;
    let chunk = batches.len().div_ceil(parts).max(1);
    let scattered_opt: Vec<Option<StrIntBuckets>> = std::thread::scope(|scope| {
        let hs: Vec<_> = batches
            .chunks(chunk)
            .map(|slice| {
                scope.spawn(move || scatter_str_int_slice(slice, str_col, int_col, parts, mask))
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    check()?;
    let Some(scattered) = scattered_opt.into_iter().collect::<Option<Vec<_>>>() else {
        return Ok(None);
    };
    let per_part: Vec<Vec<StrIntKey>> = std::thread::scope(|scope| {
        let hs: Vec<_> = (0..parts)
            .map(|p| {
                let scat_ref = &scattered;
                scope.spawn(move || dedup_str_int_partition(scat_ref, p))
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    check()?;
    let total_out: usize = per_part.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total_out);
    for part in per_part {
        out.extend(part);
    }
    Ok(Some(out))
}

fn build_str_int_nulls(uniques: &[StrIntKey], flag_bit: u8) -> Option<NullBuffer> {
    if !uniques.iter().any(|k| (k.flags & flag_bit) == 0) {
        return None;
    }
    let mut bits = MutableBuffer::from_len_zeroed(uniques.len().div_ceil(8));
    let slice = bits.as_slice_mut();
    for (i, k) in uniques.iter().enumerate() {
        if (k.flags & flag_bit) != 0 {
            slice[i / 8] |= 1 << (i % 8);
        }
    }
    Some(NullBuffer::new(BooleanBuffer::new(
        bits.into(),
        0,
        uniques.len(),
    )))
}

fn build_str_from_keys(uniques: &[StrIntKey], str_bytes: usize) -> Result<ArrayRef> {
    let n = uniques.len();
    let mut offsets =
        MutableBuffer::with_capacity(owned::mul(owned::add(n, 1)?, size_of::<i32>())?);
    let mut data = MutableBuffer::with_capacity(str_bytes);
    offsets.push(0_i32);
    for k in uniques {
        if (k.flags & 1) != 0 {
            let l = usize::from(k.len);
            data.extend_from_slice(&k.bytes[..l]);
        }
        offsets
            .push(i32::try_from(data.len()).map_err(|_| owned::error("string offset overflow"))?);
    }
    let nulls = build_str_int_nulls(uniques, 1);
    Ok(Arc::new(StringArray::new(
        OffsetBuffer::new(ScalarBuffer::new(offsets.into(), 0, n + 1)),
        data.into(),
        nulls,
    )))
}

fn build_i64_from_keys(uniques: &[StrIntKey]) -> ArrayRef {
    let n = uniques.len();
    let mut buf = MutableBuffer::with_capacity(n * size_of::<i64>());
    for k in uniques {
        buf.push(k.val.cast_signed());
    }
    let nulls = build_str_int_nulls(uniques, 2);
    Arc::new(PrimitiveArray::<Int64Type>::new(
        ScalarBuffer::new(buf.into(), 0, n),
        nulls,
    ))
}

fn measure_str_int_keys(uniques: &[StrIntKey]) -> Result<(usize, bool, bool)> {
    let mut total_str_bytes = 0usize;
    let mut str_has_null = false;
    let mut int_has_null = false;
    for k in uniques {
        if (k.flags & 1) == 0 {
            str_has_null = true;
        } else {
            total_str_bytes = owned::add(total_str_bytes, usize::from(k.len))?;
        }
        int_has_null |= (k.flags & 2) == 0;
    }
    Ok((total_str_bytes, str_has_null, int_has_null))
}

fn order_pair<T>(a: T, b: T, swapped: bool) -> [T; 2] {
    if swapped { [b, a] } else { [a, b] }
}

fn materialize_str_int(
    ctx: &DistinctCtx<'_>,
    uniques: &[StrIntKey],
    swapped: bool,
) -> Result<owned::OwnedBatch> {
    let (total_str_bytes, str_has_null, int_has_null) = measure_str_int_keys(uniques)?;
    let str_bytes = order_pair(total_str_bytes, 0, swapped);
    let has_nulls = order_pair(str_has_null, int_has_null, swapped);
    let (data_lease, meta_lease) = owned::reserve_detached_output(
        ctx.output_schema,
        ctx.columns,
        uniques.len(),
        &str_bytes,
        &has_nulls,
        ctx.metadata,
        ctx.pool,
    )?;
    owned::record_target_allocation();
    let schema = owned::fresh_schema(ctx.output_schema);
    owned::record_target_allocation();
    owned::record_target_allocation();
    let str_arr = build_str_from_keys(uniques, total_str_bytes)?;
    let int_arr = build_i64_from_keys(uniques);
    let arrays = order_pair(str_arr, int_arr, swapped).to_vec();
    let record = RecordBatch::try_new(schema, arrays).map_err(owned::error)?;
    let batch = Batch::table(vec![record], ctx.metadata.clone())?;
    owned::finish_adopted_output(batch, data_lease, meta_lease)
}

// ---------- Vectorized columnar direct-hash distinct (zero RowConverter) ----------

const HASH_SEED: u64 = 0x517c_c1b7_2722_0a95;
const NULL_HASH_SENTINEL: u64 = 0x9e37_79b9_7f4a_7c15;

#[derive(Copy, Clone)]
enum FastKeyCol<'a> {
    I64(&'a PrimitiveArray<Int64Type>),
    I32(&'a PrimitiveArray<Int32Type>),
    U64(&'a PrimitiveArray<UInt64Type>),
    U32(&'a PrimitiveArray<UInt32Type>),
    Utf8(&'a StringArray),
    LargeUtf8(&'a LargeStringArray),
    Bool(&'a BooleanArray),
}

fn extract_fast_col(arr: &ArrayRef) -> Option<FastKeyCol<'_>> {
    match arr.data_type() {
        DataType::Int64 => arr
            .as_any()
            .downcast_ref::<PrimitiveArray<Int64Type>>()
            .map(FastKeyCol::I64),
        DataType::Int32 => arr
            .as_any()
            .downcast_ref::<PrimitiveArray<Int32Type>>()
            .map(FastKeyCol::I32),
        DataType::UInt64 => arr
            .as_any()
            .downcast_ref::<PrimitiveArray<UInt64Type>>()
            .map(FastKeyCol::U64),
        DataType::UInt32 => arr
            .as_any()
            .downcast_ref::<PrimitiveArray<UInt32Type>>()
            .map(FastKeyCol::U32),
        _ => extract_fast_col_extra(arr),
    }
}

fn extract_fast_col_extra(arr: &ArrayRef) -> Option<FastKeyCol<'_>> {
    match arr.data_type() {
        DataType::Utf8 => arr
            .as_any()
            .downcast_ref::<StringArray>()
            .map(FastKeyCol::Utf8),
        DataType::LargeUtf8 => arr
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .map(FastKeyCol::LargeUtf8),
        DataType::Boolean => arr
            .as_any()
            .downcast_ref::<BooleanArray>()
            .map(FastKeyCol::Bool),
        _ => None,
    }
}

fn extract_fast_key_batches<'a>(
    batches: &'a [RecordBatch],
    col_indices: &[usize],
) -> Option<Vec<Vec<FastKeyCol<'a>>>> {
    batches
        .iter()
        .map(|b| {
            col_indices
                .iter()
                .map(|&idx| extract_fast_col(b.column(idx)))
                .collect::<Option<Vec<_>>>()
        })
        .collect()
}

fn mix_prim_hashes<T: ArrowPrimitiveType>(
    arr: &PrimitiveArray<T>,
    hashes: &mut [u64],
    to_u64: fn(T::Native) -> u64,
) where
    T::Native: Copy,
{
    let vals = arr.values().as_ref();
    if arr.null_count() == 0 {
        for (h, &v) in hashes.iter_mut().zip(vals) {
            *h = mix64(*h ^ to_u64(v));
        }
        return;
    }
    for (i, (h, &v)) in hashes.iter_mut().zip(vals).enumerate() {
        let bits = if arr.is_valid(i) {
            to_u64(v)
        } else {
            NULL_HASH_SENTINEL
        };
        *h = mix64(*h ^ bits);
    }
}

fn mix_utf8_hashes<O: OffsetSizeTrait>(
    arr: &GenericStringArray<O>,
    hashes: &mut [u64],
    state: &RandomState,
) {
    let offsets = arr.value_offsets();
    let data = arr.value_data();
    if arr.null_count() == 0 {
        for (i, h) in hashes.iter_mut().enumerate() {
            let s = &data[offsets[i].as_usize()..offsets[i + 1].as_usize()];
            *h = mix64(*h ^ state.hash_one(s));
        }
        return;
    }
    for (i, h) in hashes.iter_mut().enumerate() {
        let bits = if arr.is_valid(i) {
            let s = &data[offsets[i].as_usize()..offsets[i + 1].as_usize()];
            state.hash_one(s)
        } else {
            NULL_HASH_SENTINEL
        };
        *h = mix64(*h ^ bits);
    }
}

fn mix_bool_hashes(arr: &BooleanArray, hashes: &mut [u64]) {
    if arr.null_count() == 0 {
        for (i, h) in hashes.iter_mut().enumerate() {
            *h = mix64(*h ^ u64::from(arr.value(i)));
        }
        return;
    }
    for (i, h) in hashes.iter_mut().enumerate() {
        let bits = if arr.is_valid(i) {
            u64::from(arr.value(i))
        } else {
            NULL_HASH_SENTINEL
        };
        *h = mix64(*h ^ bits);
    }
}

fn mix_fast_col(col: FastKeyCol<'_>, hashes: &mut [u64], state: &RandomState) {
    match col {
        FastKeyCol::I64(a) => mix_prim_hashes(a, hashes, i64::cast_unsigned),
        FastKeyCol::I32(a) => mix_prim_hashes(a, hashes, |v| i64::from(v).cast_unsigned()),
        FastKeyCol::U64(a) => mix_prim_hashes(a, hashes, |v| v),
        FastKeyCol::U32(a) => mix_prim_hashes(a, hashes, u64::from),
        _ => mix_fast_col_extra(col, hashes, state),
    }
}

fn mix_fast_col_extra(col: FastKeyCol<'_>, hashes: &mut [u64], state: &RandomState) {
    match col {
        FastKeyCol::Utf8(a) => mix_utf8_hashes(a, hashes, state),
        FastKeyCol::LargeUtf8(a) => mix_utf8_hashes(a, hashes, state),
        FastKeyCol::Bool(a) => mix_bool_hashes(a, hashes),
        _ => {}
    }
}

fn hash_fast_batch(cols: &[FastKeyCol<'_>], hashes: &mut [u64], state: &RandomState) {
    hashes.fill(HASH_SEED);
    for &col in cols {
        mix_fast_col(col, hashes, state);
    }
}

fn prim_eq<T: ArrowPrimitiveType>(
    a: &PrimitiveArray<T>,
    ra: usize,
    b: &PrimitiveArray<T>,
    rb: usize,
) -> bool
where
    T::Native: Eq + Copy,
{
    let va = a.null_count() == 0 || a.is_valid(ra);
    let vb = b.null_count() == 0 || b.is_valid(rb);
    if !va || !vb {
        return va == vb;
    }
    a.value(ra) == b.value(rb)
}

fn utf8_eq<O: OffsetSizeTrait>(
    a: &GenericStringArray<O>,
    ra: usize,
    b: &GenericStringArray<O>,
    rb: usize,
) -> bool {
    let va = a.null_count() == 0 || a.is_valid(ra);
    let vb = b.null_count() == 0 || b.is_valid(rb);
    if !va || !vb {
        return va == vb;
    }
    a.value(ra) == b.value(rb)
}

fn bool_eq(a: &BooleanArray, ra: usize, b: &BooleanArray, rb: usize) -> bool {
    let va = a.null_count() == 0 || a.is_valid(ra);
    let vb = b.null_count() == 0 || b.is_valid(rb);
    if !va || !vb {
        return va == vb;
    }
    a.value(ra) == b.value(rb)
}

fn fast_col_eq(a: FastKeyCol<'_>, ra: usize, b: FastKeyCol<'_>, rb: usize) -> bool {
    match (a, b) {
        (FastKeyCol::I64(x), FastKeyCol::I64(y)) => prim_eq(x, ra, y, rb),
        (FastKeyCol::I32(x), FastKeyCol::I32(y)) => prim_eq(x, ra, y, rb),
        (FastKeyCol::U64(x), FastKeyCol::U64(y)) => prim_eq(x, ra, y, rb),
        (FastKeyCol::U32(x), FastKeyCol::U32(y)) => prim_eq(x, ra, y, rb),
        _ => fast_col_eq_extra(a, ra, b, rb),
    }
}

fn fast_col_eq_extra(a: FastKeyCol<'_>, ra: usize, b: FastKeyCol<'_>, rb: usize) -> bool {
    match (a, b) {
        (FastKeyCol::Utf8(x), FastKeyCol::Utf8(y)) => utf8_eq(x, ra, y, rb),
        (FastKeyCol::LargeUtf8(x), FastKeyCol::LargeUtf8(y)) => utf8_eq(x, ra, y, rb),
        (FastKeyCol::Bool(x), FastKeyCol::Bool(y)) => bool_eq(x, ra, y, rb),
        _ => false,
    }
}

fn fast_rows_equal(key_batches: &[Vec<FastKeyCol<'_>>], a: RowLoc, b: RowLoc) -> bool {
    let cols_a = &key_batches[a.batch as usize];
    let cols_b = &key_batches[b.batch as usize];
    let ra = a.row as usize;
    let rb = b.row as usize;
    for (&ca, &cb) in cols_a.iter().zip(cols_b) {
        if !fast_col_eq(ca, ra, cb, rb) {
            return false;
        }
    }
    true
}

fn dedup_fast_serial(
    key_batches: &[Vec<FastKeyCol<'_>>],
    batch_lens: &[usize],
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<RowLoc>> {
    let total: usize = batch_lens.iter().sum();
    let est = (total / 4).min(65_536);
    let state = RandomState::with_seeds(HASH_SEED, NULL_HASH_SENTINEL, 1, 2);
    let mut table: HashTable<(u64, RowLoc)> = HashTable::with_capacity(est);
    let mut out = Vec::with_capacity(est);
    let mut hashes = Vec::new();
    for (bi, (cols, &n)) in key_batches.iter().zip(batch_lens).enumerate() {
        check()?;
        hashes.resize(n, 0);
        hash_fast_batch(cols, &mut hashes, &state);
        insert_fast_batch(
            key_batches,
            u32::try_from(bi).unwrap(),
            &hashes,
            &mut table,
            &mut out,
            check,
        )?;
    }
    Ok(out)
}

fn insert_fast_batch(
    key_batches: &[Vec<FastKeyCol<'_>>],
    batch_idx: u32,
    hashes: &[u64],
    table: &mut HashTable<(u64, RowLoc)>,
    out: &mut Vec<RowLoc>,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<()> {
    for (r, &h) in hashes.iter().enumerate() {
        owned::check_row(r, check)?;
        let loc = RowLoc {
            batch: batch_idx,
            row: u32::try_from(r).unwrap(),
        };
        if table
            .find(h, |&(eh, eloc)| {
                eh == h && fast_rows_equal(key_batches, eloc, loc)
            })
            .is_none()
        {
            table.insert_unique(h, (h, loc), |&(eh, _)| eh);
            out.push(loc);
        }
    }
    Ok(())
}

fn scatter_fast_slice(
    key_slice: &[Vec<FastKeyCol<'_>>],
    len_slice: &[usize],
    base: usize,
    parts: usize,
    mask: usize,
    state: &RandomState,
) -> Vec<Vec<(u64, RowLoc)>> {
    let mask_u64 = u64::try_from(mask).unwrap();
    let total: usize = len_slice.iter().sum();
    let cap = (total / parts).saturating_add(64);
    let mut buckets: Vec<Vec<(u64, RowLoc)>> =
        (0..parts).map(|_| Vec::with_capacity(cap)).collect();
    let mut hashes = Vec::new();
    for (off, (cols, &n)) in key_slice.iter().zip(len_slice).enumerate() {
        hashes.resize(n, 0);
        hash_fast_batch(cols, &mut hashes, state);
        let b_u32 = u32::try_from(base + off).unwrap();
        for (r, &h) in hashes.iter().enumerate() {
            let p = usize::try_from(h & mask_u64).unwrap();
            buckets[p].push((
                h,
                RowLoc {
                    batch: b_u32,
                    row: u32::try_from(r).unwrap(),
                },
            ));
        }
    }
    buckets
}

fn dedup_fast_partition(
    key_batches: &[Vec<FastKeyCol<'_>>],
    scattered: &[Vec<Vec<(u64, RowLoc)>>],
    part: usize,
) -> Vec<RowLoc> {
    let est: usize = scattered.iter().map(|b| b[part].len()).sum();
    let mut table: HashTable<(u64, RowLoc)> = HashTable::with_capacity(est / 4);
    let mut out = Vec::with_capacity(est / 4);
    for buckets in scattered {
        for &(h, loc) in &buckets[part] {
            if table
                .find(h, |&(eh, eloc)| {
                    eh == h && fast_rows_equal(key_batches, eloc, loc)
                })
                .is_none()
            {
                table.insert_unique(h, (h, loc), |&(eh, _)| eh);
                out.push(loc);
            }
        }
    }
    out
}

fn dedup_fast_parallel(
    key_batches: &[Vec<FastKeyCol<'_>>],
    batch_lens: &[usize],
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<RowLoc>> {
    let parts = lanes.next_power_of_two().min(MAX_DISTINCT_LANES);
    let mask = parts - 1;
    let hasher = RandomState::with_seeds(HASH_SEED, NULL_HASH_SENTINEL, 1, 2);
    let chunk = key_batches.len().div_ceil(parts).max(1);
    let scattered: Vec<Vec<Vec<(u64, RowLoc)>>> = std::thread::scope(|scope| {
        let hs: Vec<_> = key_batches
            .chunks(chunk)
            .zip(batch_lens.chunks(chunk))
            .enumerate()
            .map(|(ci, (ks, ls))| {
                let h_ref = &hasher;
                scope.spawn(move || scatter_fast_slice(ks, ls, ci * chunk, parts, mask, h_ref))
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    check()?;
    let per_part: Vec<Vec<RowLoc>> = std::thread::scope(|scope| {
        let hs: Vec<_> = (0..parts)
            .map(|p| {
                let scat_ref = &scattered;
                scope.spawn(move || dedup_fast_partition(key_batches, scat_ref, p))
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    check()?;
    Ok(per_part.into_iter().flatten().collect())
}

fn try_fast_composite_locs(
    ctx: &DistinctCtx<'_>,
    col_indices: &[usize],
) -> Result<Option<Vec<RowLoc>>> {
    let Some(key_batches) = extract_fast_key_batches(ctx.batches, col_indices) else {
        return Ok(None);
    };
    let batch_lens: Vec<usize> = ctx.batches.iter().map(RecordBatch::num_rows).collect();
    let total_rows: usize = batch_lens.iter().sum();
    if ctx.lanes > 1 && total_rows >= PARALLEL_DISTINCT_ROWS {
        dedup_fast_parallel(&key_batches, &batch_lens, ctx.lanes, ctx.check).map(Some)
    } else {
        dedup_fast_serial(&key_batches, &batch_lens, ctx.check).map(Some)
    }
}

// ---------- General composite & Utf8/Boolean distinct ----------

fn compute_general_locs(ctx: &DistinctCtx<'_>, col_indices: &[usize]) -> Result<Vec<RowLoc>> {
    if let Some(locs) = try_fast_composite_locs(ctx, col_indices)? {
        return Ok(locs);
    }
    let fields: Vec<SortField> = col_indices
        .iter()
        .map(|&idx| SortField::new(ctx.batches[0].column(idx).data_type().clone()))
        .collect();
    let converter = Arc::new(RowConverter::new(fields).map_err(owned::error)?);
    let rows_per_batch = encode_key_rows(ctx.batches, col_indices, &converter, ctx.lanes)?;
    (ctx.check)()?;
    let total_rows: usize = ctx.batches.iter().map(RecordBatch::num_rows).sum();
    if ctx.lanes > 1 && total_rows >= PARALLEL_DISTINCT_ROWS {
        dedup_rows_parallel(&rows_per_batch, ctx.lanes, ctx.check)
    } else {
        dedup_rows_serial(&rows_per_batch, ctx.check)
    }
}

fn general_distinct(ctx: &DistinctCtx<'_>, col_indices: &[usize]) -> Result<owned::OwnedBatch> {
    let locs = compute_general_locs(ctx, col_indices)?;
    let (str_bytes, has_nulls) =
        measure_gathered_columns(ctx.batches, col_indices, &locs, ctx.check)?;
    let (data_lease, meta_lease) = owned::reserve_detached_output(
        ctx.output_schema,
        ctx.columns,
        locs.len(),
        &str_bytes,
        &has_nulls,
        ctx.metadata,
        ctx.pool,
    )?;
    owned::record_target_allocation();
    let schema = owned::fresh_schema(ctx.output_schema);
    for _ in ctx.columns {
        owned::record_target_allocation();
    }
    let record = gather_batch_parallel(
        ctx.batches,
        col_indices,
        &schema,
        &locs,
        ctx.lanes,
        ctx.check,
    )?;
    let batch = Batch::table(vec![record], ctx.metadata.clone())?;
    owned::finish_adopted_output(batch, data_lease, meta_lease)
}

fn encode_key_rows(
    batches: &[RecordBatch],
    col_indices: &[usize],
    converter: &Arc<RowConverter>,
    lanes: usize,
) -> Result<Vec<Rows>> {
    if lanes <= 1 || batches.len() < 2 {
        return batches
            .iter()
            .map(|b| {
                let cols: Vec<_> = col_indices.iter().map(|&i| b.column(i).clone()).collect();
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
                    let cols: Vec<_> = col_indices.iter().map(|&i| b.column(i).clone()).collect();
                    conv.convert_columns(&cols).map_err(owned::error)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

fn dedup_rows_serial(
    rows_per_batch: &[Rows],
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<RowLoc>> {
    let hasher = RandomState::with_seeds(0x517c_c1b7_2722_0a95, 0x9e37_79b9_7f4a_7c15, 1, 2);
    let mut table: HashTable<(u64, RowLoc)> = HashTable::new();
    let mut out = Vec::new();
    for (bi, rows) in rows_per_batch.iter().enumerate() {
        let b_u32 = u32::try_from(bi).unwrap();
        for r in 0..rows.num_rows() {
            owned::check_row(r, check)?;
            let row = rows.row(r);
            let bytes = row.as_ref();
            let h = hasher.hash_one(bytes);
            if table
                .find(h, |&(eh, loc)| {
                    eh == h
                        && rows_per_batch[loc.batch as usize]
                            .row(loc.row as usize)
                            .as_ref()
                            == bytes
                })
                .is_none()
            {
                let loc = RowLoc {
                    batch: b_u32,
                    row: u32::try_from(r).unwrap(),
                };
                table.insert_unique(h, (h, loc), |&(eh, _)| eh);
                out.push(loc);
            }
        }
    }
    Ok(out)
}

fn scatter_rows_slice(
    slice: &[Rows],
    base: usize,
    parts: usize,
    mask: usize,
    hasher: &RandomState,
) -> Vec<Vec<(u64, RowLoc)>> {
    let mask_u64 = u64::try_from(mask).unwrap();
    let mut buckets: Vec<Vec<(u64, RowLoc)>> = (0..parts).map(|_| Vec::new()).collect();
    for (off, rows) in slice.iter().enumerate() {
        let b_u32 = u32::try_from(base + off).unwrap();
        for r in 0..rows.num_rows() {
            let h = hasher.hash_one(rows.row(r).as_ref());
            let p = usize::try_from(h & mask_u64).unwrap();
            buckets[p].push((
                h,
                RowLoc {
                    batch: b_u32,
                    row: u32::try_from(r).unwrap(),
                },
            ));
        }
    }
    buckets
}

fn dedup_rows_parallel(
    rows_per_batch: &[Rows],
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<RowLoc>> {
    let parts = lanes.next_power_of_two().min(MAX_DISTINCT_LANES);
    let mask = parts - 1;
    let hasher = RandomState::with_seeds(0x517c_c1b7_2722_0a95, 0x9e37_79b9_7f4a_7c15, 1, 2);
    let chunk = rows_per_batch.len().div_ceil(parts).max(1);
    let scattered: Vec<Vec<Vec<(u64, RowLoc)>>> = std::thread::scope(|scope| {
        let hs: Vec<_> = rows_per_batch
            .chunks(chunk)
            .enumerate()
            .map(|(ci, slice)| {
                let h_ref = &hasher;
                scope.spawn(move || scatter_rows_slice(slice, ci * chunk, parts, mask, h_ref))
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    check()?;
    let per_part: Vec<Vec<RowLoc>> = std::thread::scope(|scope| {
        let hs: Vec<_> = (0..parts)
            .map(|p| {
                let scat_ref = &scattered;
                scope.spawn(move || dedup_row_partition(rows_per_batch, scat_ref, p))
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    check()?;
    Ok(per_part.into_iter().flatten().collect())
}

fn dedup_row_partition(
    rows_per_batch: &[Rows],
    scattered: &[Vec<Vec<(u64, RowLoc)>>],
    part: usize,
) -> Vec<RowLoc> {
    let est: usize = scattered.iter().map(|b| b[part].len()).sum();
    let mut table: HashTable<(u64, RowLoc)> = HashTable::with_capacity(est / 4);
    let mut out = Vec::with_capacity(est / 4);
    for buckets in scattered {
        for &(h, loc) in &buckets[part] {
            let bytes = rows_per_batch[loc.batch as usize].row(loc.row as usize);
            if table
                .find(h, |&(eh, eloc)| {
                    eh == h
                        && rows_per_batch[eloc.batch as usize]
                            .row(eloc.row as usize)
                            .as_ref()
                            == bytes.as_ref()
                })
                .is_none()
            {
                table.insert_unique(h, (h, loc), |&(eh, _)| eh);
                out.push(loc);
            }
        }
    }
    out
}

fn measure_gathered_columns(
    batches: &[RecordBatch],
    col_indices: &[usize],
    locs: &[RowLoc],
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<(Vec<usize>, Vec<bool>)> {
    let mut str_bytes = vec![0usize; col_indices.len()];
    let mut has_nulls = vec![false; col_indices.len()];
    for (out_i, &col_idx) in col_indices.iter().enumerate() {
        check()?;
        let any_null = batches.iter().any(|b| b.column(col_idx).null_count() > 0);
        has_nulls[out_i] = any_null;
        match batches[0].column(col_idx).data_type() {
            DataType::Utf8 => {
                str_bytes[out_i] = sum_utf8_bytes::<i32>(batches, col_idx, locs, any_null)?;
            }
            DataType::LargeUtf8 => {
                str_bytes[out_i] = sum_utf8_bytes::<i64>(batches, col_idx, locs, any_null)?;
            }
            _ => {}
        }
    }
    Ok((str_bytes, has_nulls))
}

fn sum_utf8_bytes<O: OffsetSizeTrait>(
    batches: &[RecordBatch],
    col_idx: usize,
    locs: &[RowLoc],
    any_null: bool,
) -> Result<usize> {
    let cols: Vec<&GenericStringArray<O>> = batches
        .iter()
        .map(|b| {
            b.column(col_idx)
                .as_any()
                .downcast_ref::<GenericStringArray<O>>()
                .unwrap()
        })
        .collect();
    let mut total = 0usize;
    for loc in locs {
        let arr = cols[loc.batch as usize];
        let r = loc.row as usize;
        if !any_null || arr.is_valid(r) {
            total = owned::add(total, arr.value(r).len())?;
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{
        Date32Array, Date64Array, Int8Array, Int16Array, Int32Array, Int64Array,
        TimestampMicrosecondArray, TimestampMillisecondArray, UInt8Array, UInt16Array, UInt32Array,
        UInt64Array,
    };
    use datafusion::arrow::datatypes::Field;
    use datafusion::execution::memory_pool::GreedyMemoryPool;

    fn run_distinct(batches: Vec<RecordBatch>, cols: &[&str], threads: usize) -> Batch {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(512 * 1024 * 1024));
        let col_names: Vec<String> = cols.iter().map(|s| (*s).to_owned()).collect();
        let in_schema = batches[0].schema();
        let out_fields: Vec<Arc<Field>> = col_names
            .iter()
            .map(|c| Arc::new(in_schema.field_with_name(c).unwrap().clone()))
            .collect();
        let out_schema = Arc::new(datafusion::arrow::datatypes::Schema::new(out_fields));
        let raw = Batch::table(batches, BatchMetadata::default()).unwrap();
        let counts = owned::counts(&raw, None, &|| Ok(())).unwrap();
        let history =
            owned::normalize_with_counts(&raw, &col_names, &pool, None, &counts, &|| Ok(()))
                .unwrap();
        execute_native_distinct(
            "d",
            &history,
            &col_names,
            &out_schema,
            &pool,
            threads,
            &|| Ok(()),
        )
        .unwrap()
        .batch
    }

    fn single_prim_batches(rows_per_batch: usize) -> Vec<RecordBatch> {
        let schema = Arc::new(datafusion::arrow::datatypes::Schema::new(vec![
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
        ]));
        (0..2)
            .map(|_| {
                let vals: Vec<usize> = (0..rows_per_batch).map(|i| i % 50).collect();
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(
                            vals.iter()
                                .map(|&v| (v != 0).then(|| i8::try_from(v).unwrap()))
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
                                .map(|&v| (v != 0).then(|| i64::try_from(v).unwrap()))
                                .collect::<Int64Array>(),
                        ),
                        Arc::new(UInt8Array::from_iter_values(
                            vals.iter().map(|&v| u8::try_from(v).unwrap()),
                        )),
                        Arc::new(UInt16Array::from_iter_values(
                            vals.iter().map(|&v| u16::try_from(v).unwrap()),
                        )),
                        Arc::new(UInt32Array::from_iter_values(
                            vals.iter().map(|&v| u32::try_from(v).unwrap()),
                        )),
                        Arc::new(
                            vals.iter()
                                .map(|&v| (v != 0).then(|| u64::try_from(v).unwrap()))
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
                    ],
                )
                .unwrap()
            })
            .collect()
    }

    #[test]
    fn native_distinct_covers_all_single_primitive_types_serial_and_parallel() {
        let batches = single_prim_batches(18_000);
        for col in [
            "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "d32", "d64", "ts_ms", "ts_us",
        ] {
            let r1 = run_distinct(batches.clone(), &[col], 1);
            let r4 = run_distinct(batches.clone(), &[col], 4);
            assert_eq!(r1.num_rows(), 50);
            assert_eq!(r4.num_rows(), 50);
        }
        let empty = single_prim_batches(0);
        assert_eq!(run_distinct(empty, &["i64"], 4).num_rows(), 0);
    }

    #[test]
    fn native_distinct_covers_inline_sso_fast_composite_and_row_converter_paths() {
        let schema = Arc::new(datafusion::arrow::datatypes::Schema::new(vec![
            Field::new("short_s", DataType::Utf8, true),
            Field::new("long_s", DataType::Utf8, true),
            Field::new("ls", DataType::LargeUtf8, true),
            Field::new("k64", DataType::Int64, true),
            Field::new("k32", DataType::Int32, false),
            Field::new("u64", DataType::UInt64, false),
            Field::new("u32", DataType::UInt32, false),
            Field::new("flag", DataType::Boolean, true),
            Field::new("dt32", DataType::Date32, true),
        ]));
        let batches: Vec<RecordBatch> = (0..2)
            .map(|_| {
                let n = 18_000usize;
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(
                            (0..n)
                                .map(|i| (i % 40 != 0).then(|| format!("S{}", i % 20)))
                                .collect::<StringArray>(),
                        ),
                        Arc::new(
                            (0..n)
                                .map(|i| {
                                    (i % 40 != 0).then(|| {
                                        format!("LONG_STRING_VALUE_EXCEEDING_16_{}", i % 20)
                                    })
                                })
                                .collect::<StringArray>(),
                        ),
                        Arc::new(
                            (0..n)
                                .map(|i| (i % 40 != 0).then(|| format!("LS{}", i % 10)))
                                .collect::<LargeStringArray>(),
                        ),
                        Arc::new(
                            (0..n)
                                .map(|i| (i % 30 != 0).then(|| i64::try_from(i % 15).unwrap()))
                                .collect::<Int64Array>(),
                        ),
                        Arc::new(Int32Array::from_iter_values(
                            (0..n).map(|i| i32::try_from(i % 10).unwrap()),
                        )),
                        Arc::new(UInt64Array::from_iter_values(
                            (0..n).map(|i| u64::try_from(i % 10).unwrap()),
                        )),
                        Arc::new(UInt32Array::from_iter_values(
                            (0..n).map(|i| u32::try_from(i % 10).unwrap()),
                        )),
                        Arc::new(
                            (0..n)
                                .map(|i| (i % 15 != 0).then_some(i % 2 == 0))
                                .collect::<BooleanArray>(),
                        ),
                        Arc::new(
                            (0..n)
                                .map(|i| (i % 25 != 0).then(|| i32::try_from(i % 12).unwrap()))
                                .collect::<Date32Array>(),
                        ),
                    ],
                )
                .unwrap()
            })
            .collect();
        for cols in [
            &["short_s", "k64"][..],
            &["k64", "short_s"][..],
            &["long_s", "k64"][..],
            &["ls", "k32", "u64", "u32", "flag"][..],
            &["short_s", "dt32"][..],
        ] {
            let r1 = run_distinct(batches.clone(), cols, 1);
            let r4 = run_distinct(batches.clone(), cols, 4);
            assert_eq!(r1.num_rows(), r4.num_rows());
            assert!(r1.num_rows() > 0);
        }
    }
}
