//! Zero-`concat_batches` parallel per-column gather from `&[RecordBatch]`
//! producing freshly allocated, detached (`strong_count == 1`) Arrow arrays.

use std::sync::Arc;

use crate::Result;
use crate::operator::distinct::owned;
use datafusion::arrow::{
    array::{Array, ArrayRef, BooleanArray, GenericStringArray, OffsetSizeTrait, PrimitiveArray},
    buffer::{BooleanBuffer, MutableBuffer, NullBuffer, OffsetBuffer, ScalarBuffer},
    compute::interleave,
    datatypes::{
        ArrowPrimitiveType, DataType, Date32Type, Date64Type, Float32Type, Float64Type, Int8Type,
        Int16Type, Int32Type, Int64Type, SchemaRef, TimeUnit, TimestampMicrosecondType,
        TimestampMillisecondType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
    },
    record_batch::RecordBatch,
};

const PARALLEL_GATHER_ROWS: usize = 32_768;
const MAX_GATHER_LANES: usize = 8;

/// Row locator indexing directly into `&[RecordBatch]` without `concat_batches`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) struct RowLoc {
    pub(crate) batch: u32,
    pub(crate) row: u32,
}

/// Gathers `col_indices` from `batches` according to `locs` into one freshly
/// allocated, detached `RecordBatch` with `output_schema`.
pub(crate) fn gather_batch_parallel(
    batches: &[RecordBatch],
    col_indices: &[usize],
    output_schema: &SchemaRef,
    locs: &[RowLoc],
    threads: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<RecordBatch> {
    check()?;
    if locs.is_empty() {
        return Ok(RecordBatch::new_empty(Arc::clone(output_schema)));
    }
    let lanes = threads.clamp(1, MAX_GATHER_LANES);
    let arrays = if lanes > 1 && col_indices.len() >= 2 && locs.len() >= 8_192 {
        gather_columns_scoped(batches, col_indices, locs, lanes, check)?
    } else {
        col_indices
            .iter()
            .map(|&col_idx| gather_one_column(batches, col_idx, locs, lanes, check))
            .collect::<Result<Vec<_>>>()?
    };
    RecordBatch::try_new(Arc::clone(output_schema), arrays).map_err(owned::error)
}

fn gather_columns_scoped(
    batches: &[RecordBatch],
    col_indices: &[usize],
    locs: &[RowLoc],
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<ArrayRef>> {
    let inner_lanes = (lanes / col_indices.len().max(1)).max(1);
    std::thread::scope(|scope| {
        let handles: Vec<_> = col_indices
            .iter()
            .map(|&col_idx| {
                scope.spawn(move || gather_one_column(batches, col_idx, locs, inner_lanes, check))
            })
            .collect();
        let mut out = Vec::with_capacity(handles.len());
        for handle in handles {
            let res = handle
                .join()
                .map_err(|_| owned::error("parallel gather worker panicked"))??;
            out.push(res);
        }
        Ok(out)
    })
}

pub(in crate::operator) fn gather_one_column(
    batches: &[RecordBatch],
    col_idx: usize,
    locs: &[RowLoc],
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ArrayRef> {
    check()?;
    let dtype = batches[0].column(col_idx).data_type();
    match dtype {
        DataType::Int8 => gather_prim::<Int8Type>(batches, col_idx, locs, lanes, check),
        DataType::Int16 => gather_prim::<Int16Type>(batches, col_idx, locs, lanes, check),
        DataType::Int32 => gather_prim::<Int32Type>(batches, col_idx, locs, lanes, check),
        DataType::Int64 => gather_prim::<Int64Type>(batches, col_idx, locs, lanes, check),
        _ => gather_unsigned(batches, col_idx, locs, lanes, check),
    }
}

fn gather_unsigned(
    batches: &[RecordBatch],
    col_idx: usize,
    locs: &[RowLoc],
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ArrayRef> {
    match batches[0].column(col_idx).data_type() {
        DataType::UInt8 => gather_prim::<UInt8Type>(batches, col_idx, locs, lanes, check),
        DataType::UInt16 => gather_prim::<UInt16Type>(batches, col_idx, locs, lanes, check),
        DataType::UInt32 => gather_prim::<UInt32Type>(batches, col_idx, locs, lanes, check),
        DataType::UInt64 => gather_prim::<UInt64Type>(batches, col_idx, locs, lanes, check),
        _ => gather_float(batches, col_idx, locs, lanes, check),
    }
}

fn gather_float(
    batches: &[RecordBatch],
    col_idx: usize,
    locs: &[RowLoc],
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ArrayRef> {
    match batches[0].column(col_idx).data_type() {
        DataType::Float32 => gather_prim::<Float32Type>(batches, col_idx, locs, lanes, check),
        DataType::Float64 => gather_prim::<Float64Type>(batches, col_idx, locs, lanes, check),
        _ => gather_temporal(batches, col_idx, locs, lanes, check),
    }
}

fn gather_temporal(
    batches: &[RecordBatch],
    col_idx: usize,
    locs: &[RowLoc],
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ArrayRef> {
    match batches[0].column(col_idx).data_type() {
        DataType::Date32 => gather_prim::<Date32Type>(batches, col_idx, locs, lanes, check),
        DataType::Date64 => gather_prim::<Date64Type>(batches, col_idx, locs, lanes, check),
        DataType::Timestamp(TimeUnit::Millisecond, None) => {
            gather_prim::<TimestampMillisecondType>(batches, col_idx, locs, lanes, check)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            gather_prim::<TimestampMicrosecondType>(batches, col_idx, locs, lanes, check)
        }
        _ => gather_variable(batches, col_idx, locs, lanes, check),
    }
}

fn gather_variable(
    batches: &[RecordBatch],
    col_idx: usize,
    locs: &[RowLoc],
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ArrayRef> {
    match batches[0].column(col_idx).data_type() {
        DataType::Utf8 => gather_string::<i32>(batches, col_idx, locs, lanes, check),
        DataType::LargeUtf8 => gather_string::<i64>(batches, col_idx, locs, lanes, check),
        DataType::Boolean => gather_boolean(batches, col_idx, locs, check),
        _ => gather_interleave_fallback(batches, col_idx, locs),
    }
}

fn gather_interleave_fallback(
    batches: &[RecordBatch],
    col_idx: usize,
    locs: &[RowLoc],
) -> Result<ArrayRef> {
    let refs: Vec<&dyn Array> = batches.iter().map(|b| b.column(col_idx).as_ref()).collect();
    let idx: Vec<(usize, usize)> = locs
        .iter()
        .map(|l| (l.batch as usize, l.row as usize))
        .collect();
    interleave(&refs, &idx).map_err(owned::error)
}

fn gather_prim<T: ArrowPrimitiveType>(
    batches: &[RecordBatch],
    col_idx: usize,
    locs: &[RowLoc],
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ArrayRef> {
    let cols: Vec<&PrimitiveArray<T>> = batches
        .iter()
        .map(|b| {
            b.column(col_idx)
                .as_any()
                .downcast_ref::<PrimitiveArray<T>>()
                .unwrap()
        })
        .collect();
    let any_nulls = cols.iter().any(|c| c.null_count() > 0);
    let dtype = owned::own_dtype(batches[0].column(col_idx).data_type());
    if !any_nulls {
        return gather_prim_dense::<T>(&cols, locs, lanes, dtype, check);
    }
    gather_prim_nullable::<T>(&cols, locs, dtype, check)
}

fn gather_prim_dense<T: ArrowPrimitiveType>(
    cols: &[&PrimitiveArray<T>],
    locs: &[RowLoc],
    lanes: usize,
    dtype: DataType,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ArrayRef> {
    let slices: Vec<&[T::Native]> = cols.iter().map(|c| c.values().as_ref()).collect();
    let mut out = vec![T::Native::default(); locs.len()];
    if lanes > 1 && locs.len() >= PARALLEL_GATHER_ROWS {
        let chunk = locs.len().div_ceil(lanes);
        std::thread::scope(|scope| {
            for (dst, src_locs) in out.chunks_mut(chunk).zip(locs.chunks(chunk)) {
                let slices_ref = &slices;
                scope.spawn(move || fill_prim_dense(dst, src_locs, slices_ref));
            }
        });
    } else {
        fill_prim_dense(&mut out, locs, &slices);
    }
    check()?;
    Ok(Arc::new(
        PrimitiveArray::<T>::new(ScalarBuffer::from(out), None).with_data_type(dtype),
    ))
}

fn fill_prim_dense<N: Copy>(dst: &mut [N], locs: &[RowLoc], slices: &[&[N]]) {
    for (slot, loc) in dst.iter_mut().zip(locs) {
        *slot = slices[loc.batch as usize][loc.row as usize];
    }
}

fn gather_prim_nullable<T: ArrowPrimitiveType>(
    cols: &[&PrimitiveArray<T>],
    locs: &[RowLoc],
    dtype: DataType,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ArrayRef> {
    let n = locs.len();
    let mut vals = Vec::with_capacity(n);
    let mut valid_bits = MutableBuffer::from_len_zeroed(n.div_ceil(8));
    let mut null_count = 0usize;
    let bits = valid_bits.as_slice_mut();
    for (i, loc) in locs.iter().enumerate() {
        owned::check_row(i, check)?;
        let arr = cols[loc.batch as usize];
        let r = loc.row as usize;
        if arr.is_valid(r) {
            vals.push(arr.value(r));
            bits[i / 8] |= 1 << (i % 8);
        } else {
            vals.push(T::Native::default());
            null_count += 1;
        }
    }
    let nulls =
        (null_count > 0).then(|| NullBuffer::new(BooleanBuffer::new(valid_bits.into(), 0, n)));
    Ok(Arc::new(
        PrimitiveArray::<T>::new(ScalarBuffer::from(vals), nulls).with_data_type(dtype),
    ))
}

fn gather_boolean(
    batches: &[RecordBatch],
    col_idx: usize,
    locs: &[RowLoc],
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ArrayRef> {
    let cols: Vec<&BooleanArray> = batches
        .iter()
        .map(|b| {
            b.column(col_idx)
                .as_any()
                .downcast_ref::<BooleanArray>()
                .unwrap()
        })
        .collect();
    let n = locs.len();
    let mut vals = MutableBuffer::from_len_zeroed(n.div_ceil(8));
    let mut valid = MutableBuffer::from_len_zeroed(n.div_ceil(8));
    let mut null_count = 0usize;
    let vbits = vals.as_slice_mut();
    let nbits = valid.as_slice_mut();
    for (i, loc) in locs.iter().enumerate() {
        owned::check_row(i, check)?;
        let arr = cols[loc.batch as usize];
        let r = loc.row as usize;
        if arr.is_valid(r) {
            nbits[i / 8] |= 1 << (i % 8);
            if arr.value(r) {
                vbits[i / 8] |= 1 << (i % 8);
            }
        } else {
            null_count += 1;
        }
    }
    let nulls = (null_count > 0).then(|| NullBuffer::new(BooleanBuffer::new(valid.into(), 0, n)));
    Ok(Arc::new(BooleanArray::new(
        BooleanBuffer::new(vals.into(), 0, n),
        nulls,
    )))
}

fn gather_string<O: OffsetSizeTrait>(
    batches: &[RecordBatch],
    col_idx: usize,
    locs: &[RowLoc],
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ArrayRef> {
    let cols: Vec<&GenericStringArray<O>> = batches
        .iter()
        .map(|b| {
            b.column(col_idx)
                .as_any()
                .downcast_ref::<GenericStringArray<O>>()
                .unwrap()
        })
        .collect();
    let any_nulls = cols.iter().any(|c| c.null_count() > 0);
    if !any_nulls && lanes > 1 && locs.len() >= PARALLEL_GATHER_ROWS {
        return gather_string_dense_parallel::<O>(&cols, locs, lanes, check);
    }
    gather_string_serial::<O>(&cols, locs, any_nulls, check)
}

fn sum_dense_string_bytes<O: OffsetSizeTrait>(
    cols: &[&GenericStringArray<O>],
    locs: &[RowLoc],
) -> usize {
    let mut total = 0usize;
    for loc in locs {
        let offsets = cols[loc.batch as usize].value_offsets();
        let r = loc.row as usize;
        total += offsets[r + 1].as_usize() - offsets[r].as_usize();
    }
    total
}

fn fill_dense_string_chunk<O: OffsetSizeTrait>(
    cols: &[&GenericStringArray<O>],
    locs: &[RowLoc],
    dst_offsets: &mut [O],
    dst_bytes: &mut [u8],
    mut byte_pos: usize,
) {
    let mut local = 0usize;
    for (out_off, loc) in dst_offsets.iter_mut().zip(locs) {
        let arr = cols[loc.batch as usize];
        let bytes = arr.value(loc.row as usize).as_bytes();
        let len = bytes.len();
        dst_bytes[local..local + len].copy_from_slice(bytes);
        local += len;
        byte_pos += len;
        *out_off = O::from_usize(byte_pos).unwrap();
    }
}

fn gather_string_dense_parallel<O: OffsetSizeTrait>(
    cols: &[&GenericStringArray<O>],
    locs: &[RowLoc],
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ArrayRef> {
    let chunk = locs.len().div_ceil(lanes);
    let chunk_bytes: Vec<usize> = std::thread::scope(|scope| {
        let hs: Vec<_> = locs
            .chunks(chunk)
            .map(|c| scope.spawn(move || sum_dense_string_bytes(cols, c)))
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let total_bytes: usize = chunk_bytes.iter().sum();
    if O::from_usize(total_bytes).is_none() {
        return Err(owned::error("string offset overflow"));
    }
    let mut offsets = vec![O::default(); locs.len() + 1];
    let mut data = vec![0u8; total_bytes];
    std::thread::scope(|scope| {
        let mut off_rest = &mut offsets[1..];
        let mut data_rest = &mut data[..];
        let mut byte_cursor = 0usize;
        for (loc_chunk, &bytes_len) in locs.chunks(chunk).zip(&chunk_bytes) {
            let (off_part, next_off) = off_rest.split_at_mut(loc_chunk.len());
            let (data_part, next_data) = data_rest.split_at_mut(bytes_len);
            let start_pos = byte_cursor;
            scope.spawn(move || {
                fill_dense_string_chunk(cols, loc_chunk, off_part, data_part, start_pos);
            });
            off_rest = next_off;
            data_rest = next_data;
            byte_cursor += bytes_len;
        }
    });
    check()?;
    Ok(Arc::new(GenericStringArray::<O>::new(
        OffsetBuffer::new(ScalarBuffer::from(offsets)),
        data.into(),
        None,
    )))
}

fn append_string_loc<O: OffsetSizeTrait>(
    arr: &GenericStringArray<O>,
    row: usize,
    out_idx: usize,
    any_nulls: bool,
    valid: &mut Option<MutableBuffer>,
    data: &mut Vec<u8>,
) -> bool {
    if !any_nulls || arr.is_valid(row) {
        if let Some(buf) = valid.as_mut() {
            buf.as_slice_mut()[out_idx / 8] |= 1 << (out_idx % 8);
        }
        data.extend_from_slice(arr.value(row).as_bytes());
        false
    } else {
        true
    }
}

fn gather_string_serial<O: OffsetSizeTrait>(
    cols: &[&GenericStringArray<O>],
    locs: &[RowLoc],
    any_nulls: bool,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ArrayRef> {
    let n = locs.len();
    let total_bytes = count_string_bytes_serial(cols, locs, any_nulls, check)?;
    let mut offsets = Vec::with_capacity(n + 1);
    offsets.push(O::default());
    let mut data = Vec::with_capacity(total_bytes);
    let mut valid = any_nulls.then(|| MutableBuffer::from_len_zeroed(n.div_ceil(8)));
    let mut null_count = 0usize;
    for (i, loc) in locs.iter().enumerate() {
        owned::check_row(i, check)?;
        let is_null = append_string_loc(
            cols[loc.batch as usize],
            loc.row as usize,
            i,
            any_nulls,
            &mut valid,
            &mut data,
        );
        null_count += usize::from(is_null);
        offsets
            .push(O::from_usize(data.len()).ok_or_else(|| owned::error("string offset overflow"))?);
    }
    let nulls = valid
        .filter(|_| null_count > 0)
        .map(|buf| NullBuffer::new(BooleanBuffer::new(buf.into(), 0, n)));
    Ok(Arc::new(GenericStringArray::<O>::new(
        OffsetBuffer::new(ScalarBuffer::from(offsets)),
        data.into(),
        nulls,
    )))
}

fn count_string_bytes_serial<O: OffsetSizeTrait>(
    cols: &[&GenericStringArray<O>],
    locs: &[RowLoc],
    any_nulls: bool,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<usize> {
    let mut total = 0usize;
    for (i, loc) in locs.iter().enumerate() {
        owned::check_row(i, check)?;
        let arr = cols[loc.batch as usize];
        let r = loc.row as usize;
        if !any_nulls || arr.is_valid(r) {
            total = owned::add(total, arr.value(r).len())?;
        }
    }
    if O::from_usize(total).is_none() {
        return Err(owned::error("string offset overflow"));
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{
        Date32Array, Date64Array, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array,
        Int64Array, LargeStringArray, StringArray, TimestampMicrosecondArray,
        TimestampMillisecondArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
    };
    use datafusion::arrow::datatypes::{Field, Schema};

    fn all_types_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("i8", DataType::Int8, true),
            Field::new("i16", DataType::Int16, false),
            Field::new("i32", DataType::Int32, false),
            Field::new("i64", DataType::Int64, true),
            Field::new("u8", DataType::UInt8, false),
            Field::new("u16", DataType::UInt16, false),
            Field::new("u32", DataType::UInt32, false),
            Field::new("u64", DataType::UInt64, false),
            Field::new("f32", DataType::Float32, false),
            Field::new("f64", DataType::Float64, true),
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
            Field::new("flag", DataType::Boolean, true),
            Field::new("s_dense", DataType::Utf8, false),
            Field::new("s_null", DataType::Utf8, true),
            Field::new("ls_dense", DataType::LargeUtf8, false),
            Field::new("ls_null", DataType::LargeUtf8, true),
        ]))
    }

    fn all_types_batch(rows: usize, offset: i64) -> RecordBatch {
        let schema = all_types_schema();
        let idx: Vec<i64> = (0..rows)
            .map(|i| offset + i64::try_from(i).unwrap())
            .collect();
        let cols: Vec<ArrayRef> = vec![
            Arc::new(
                idx.iter()
                    .map(|&v| (v % 11 != 0).then(|| i8::try_from(v % 120).unwrap()))
                    .collect::<Int8Array>(),
            ),
            Arc::new(Int16Array::from_iter_values(
                idx.iter().map(|&v| i16::try_from(v % 1000).unwrap()),
            )),
            Arc::new(Int32Array::from_iter_values(
                idx.iter().map(|&v| i32::try_from(v).unwrap()),
            )),
            Arc::new(
                idx.iter()
                    .map(|&v| (v % 17 != 0).then_some(v))
                    .collect::<Int64Array>(),
            ),
            Arc::new(UInt8Array::from_iter_values(
                idx.iter()
                    .map(|&v| u8::try_from(v.rem_euclid(200)).unwrap()),
            )),
            Arc::new(UInt16Array::from_iter_values(
                idx.iter()
                    .map(|&v| u16::try_from(v.rem_euclid(5000)).unwrap()),
            )),
            Arc::new(UInt32Array::from_iter_values(
                idx.iter().map(|&v| u32::try_from(v).unwrap()),
            )),
            Arc::new(UInt64Array::from_iter_values(
                idx.iter().map(|&v| u64::try_from(v).unwrap()),
            )),
            Arc::new(Float32Array::from_iter_values(
                idx.iter()
                    .map(|&v| f32::from(i16::try_from(v % 1000).unwrap())),
            )),
            Arc::new(
                idx.iter()
                    .map(|&v| (v % 13 != 0).then(|| f64::from(i32::try_from(v).unwrap())))
                    .collect::<Float64Array>(),
            ),
            Arc::new(Date32Array::from_iter_values(
                idx.iter().map(|&v| i32::try_from(v % 10_000).unwrap()),
            )),
            Arc::new(Date64Array::from_iter_values(idx.iter().copied())),
            Arc::new(TimestampMillisecondArray::from_iter_values(
                idx.iter().copied(),
            )),
            Arc::new(TimestampMicrosecondArray::from_iter_values(
                idx.iter().copied(),
            )),
            Arc::new(
                idx.iter()
                    .map(|&v| (v % 9 != 0).then_some(v % 2 == 0))
                    .collect::<BooleanArray>(),
            ),
            Arc::new(StringArray::from_iter_values(
                idx.iter().map(|v| format!("s{v}")),
            )),
            Arc::new(
                idx.iter()
                    .map(|&v| (v % 7 != 0).then(|| format!("n{v}")))
                    .collect::<StringArray>(),
            ),
            Arc::new(LargeStringArray::from_iter_values(
                idx.iter().map(|v| format!("ls{v}")),
            )),
            Arc::new(
                idx.iter()
                    .map(|&v| (v % 5 != 0).then(|| format!("ln{v}")))
                    .collect::<LargeStringArray>(),
            ),
        ];
        RecordBatch::try_new(schema, cols).unwrap()
    }

    #[test]
    fn gather_batch_parallel_matches_serial_across_all_types_and_detaches_buffers() {
        let b0 = all_types_batch(20_000, 0);
        let b1 = all_types_batch(20_000, 20_000);
        let schema = b0.schema();
        let col_indices: Vec<usize> = (0..schema.fields().len()).collect();
        let locs: Vec<RowLoc> = (0_u32..20_000)
            .rev()
            .flat_map(|r| [RowLoc { batch: 1, row: r }, RowLoc { batch: 0, row: r }])
            .collect();
        let serial = gather_batch_parallel(
            &[b0.clone(), b1.clone()],
            &col_indices,
            &schema,
            &locs,
            1,
            &|| Ok(()),
        )
        .unwrap();
        let parallel =
            gather_batch_parallel(&[b0, b1], &col_indices, &schema, &locs, 4, &|| Ok(())).unwrap();
        assert_eq!(serial, parallel);
        assert_eq!(parallel.num_rows(), 40_000);
        let detached = parallel
            .column(3)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values()
            .inner()
            .strong_count();
        assert_eq!(detached, 1);
    }

    #[test]
    fn gather_batch_empty_locs_returns_empty_detached_record() {
        let b0 = all_types_batch(4, 0);
        let schema = b0.schema();
        let col_indices: Vec<usize> = (0..schema.fields().len()).collect();
        let empty =
            gather_batch_parallel(&[b0], &col_indices, &schema, &[], 4, &|| Ok(())).unwrap();
        assert_eq!(empty.num_rows(), 0);
        assert_eq!(empty.num_columns(), schema.fields().len());
    }
}
