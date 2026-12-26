//! Partition-parallel, typed analytic evaluation (`ROW_NUMBER`, `LAG`, `SUM`).

use std::sync::Arc;

use super::{AnalyticExpr, Declaration, RowsFrame, spec::AnalyticKind};
use crate::{Batch, Result, dataframe::invalid, operator::distinct::owned};
use datafusion::arrow::{
    array::{Array, ArrayRef, PrimitiveArray, StringArray, UInt32Builder, UInt64Array},
    buffer::{BooleanBuffer, MutableBuffer, NullBuffer, ScalarBuffer},
    compute::{LexicographicalComparator, SortColumn, SortOptions, take},
    datatypes::{
        ArrowPrimitiveType, DataType, Date32Type, Date64Type, Int8Type, Int16Type, Int32Type,
        Int64Type, TimeUnit, TimestampMicrosecondType, TimestampMillisecondType, UInt8Type,
        UInt16Type, UInt32Type, UInt64Type,
    },
    record_batch::RecordBatch,
};

const PARALLEL_OVER_ROWS: usize = 16_384;
const MAX_OVER_LANES: usize = 8;

pub(crate) fn evaluate_record(
    record: RecordBatch,
    declaration: &Declaration,
    threads: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Batch> {
    let ranges = partition_ranges(&record, declaration, check)?;
    let lanes = threads.clamp(1, MAX_OVER_LANES);
    let computed = evaluate_all_expressions(&record, declaration, &ranges, lanes, check)?;
    let schema = super::schema::output_schema(
        &record.schema(),
        &declaration.expressions,
        &declaration.spec,
    )?;
    let (_, mut arrays, _) = record.into_parts();
    arrays.extend(computed);
    let result = RecordBatch::try_new(schema, arrays).map_err(owned::error)?;
    Batch::table(vec![result], crate::BatchMetadata::default())
}

fn evaluate_expressions_scoped(
    record: &RecordBatch,
    exprs: &[AnalyticExpr],
    ranges: &[(usize, usize)],
    per_expr_lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<ArrayRef>> {
    std::thread::scope(|scope| {
        let hs: Vec<_> = exprs
            .iter()
            .enumerate()
            .map(|(idx, expr)| {
                scope.spawn(move || {
                    evaluate_expression(record, expr, ranges, idx, per_expr_lanes, check)
                })
            })
            .collect();
        let mut out = Vec::with_capacity(hs.len());
        for h in hs {
            out.push(
                h.join()
                    .map_err(|_| owned::error("analytic worker panicked"))??,
            );
        }
        Ok(out)
    })
}

fn evaluate_all_expressions(
    record: &RecordBatch,
    declaration: &Declaration,
    ranges: &[(usize, usize)],
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<ArrayRef>> {
    let exprs = &declaration.expressions;
    if lanes > 1 && exprs.len() >= 2 && record.num_rows() >= PARALLEL_OVER_ROWS {
        return evaluate_expressions_scoped(
            record,
            exprs,
            ranges,
            (lanes / exprs.len()).max(1),
            check,
        );
    }
    exprs
        .iter()
        .enumerate()
        .map(|(idx, expr)| {
            check()?;
            evaluate_expression(record, expr, ranges, idx, lanes, check)
        })
        .collect()
}

fn evaluate_expression(
    record: &RecordBatch,
    expression: &AnalyticExpr,
    ranges: &[(usize, usize)],
    index: usize,
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ArrayRef> {
    let n = record.num_rows();
    match &expression.0 {
        AnalyticKind::RowNumber { .. } => row_numbers(n, ranges, lanes, check),
        AnalyticKind::Lag { column, .. } => {
            lag(record.column_by_name(column).unwrap(), ranges, lanes, check)
        }
        AnalyticKind::Sum { column, frame, .. } => checked_sum(
            record.column_by_name(column).unwrap(),
            frame,
            ranges,
            index,
            lanes,
            check,
        ),
    }
}

// ---------- Partition boundary scanning (compact 8*P bytes) ----------

fn partition_ranges(
    record: &RecordBatch,
    declaration: &Declaration,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<(usize, usize)>> {
    let n = record.num_rows();
    if n == 0 {
        return Ok(Vec::new());
    }
    let part_cols = declaration.spec.order().partition_by();
    if part_cols.is_empty() {
        check()?;
        return Ok(vec![(0, n)]);
    }
    if let [col_name] = part_cols {
        let col = record.column_by_name(col_name).unwrap();
        if let Some(ranges) = try_single_col_ranges(col, check)? {
            return Ok(ranges);
        }
    }
    general_partition_ranges(record, part_cols, check)
}

fn try_single_col_ranges(
    col: &ArrayRef,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Option<Vec<(usize, usize)>>> {
    match col.data_type() {
        DataType::Int64 => prim_ranges::<Int64Type>(col, check).map(Some),
        DataType::UInt64 => prim_ranges::<UInt64Type>(col, check).map(Some),
        DataType::Int32 => prim_ranges::<Int32Type>(col, check).map(Some),
        DataType::UInt32 => prim_ranges::<UInt32Type>(col, check).map(Some),
        DataType::Utf8 => utf8_ranges(col, check).map(Some),
        _ => Ok(None),
    }
}

fn prim_ranges_dense<N: Eq>(
    vals: &[N],
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<(usize, usize)>> {
    let mut ranges = Vec::new();
    let mut start = 0usize;
    for i in 1..vals.len() {
        owned::check_row(i, check)?;
        if vals[i] != vals[i - 1] {
            ranges.push((start, i));
            start = i;
        }
    }
    ranges.push((start, vals.len()));
    Ok(ranges)
}

fn prim_ranges<T: ArrowPrimitiveType>(
    col: &ArrayRef,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<(usize, usize)>>
where
    T::Native: Eq,
{
    let arr = col.as_any().downcast_ref::<PrimitiveArray<T>>().unwrap();
    if arr.null_count() == 0 {
        return prim_ranges_dense(arr.values(), check);
    }
    let mut ranges = Vec::new();
    let mut start = 0usize;
    for i in 1..arr.len() {
        owned::check_row(i, check)?;
        let eq = arr.is_valid(i - 1) == arr.is_valid(i)
            && (!arr.is_valid(i) || arr.value(i - 1) == arr.value(i));
        if !eq {
            ranges.push((start, i));
            start = i;
        }
    }
    ranges.push((start, arr.len()));
    Ok(ranges)
}

fn utf8_ranges(
    col: &ArrayRef,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<(usize, usize)>> {
    let arr = col.as_any().downcast_ref::<StringArray>().unwrap();
    let n = arr.len();
    let mut ranges = Vec::new();
    let mut start = 0usize;
    for i in 1..n {
        owned::check_row(i, check)?;
        let eq = match (arr.is_valid(i - 1), arr.is_valid(i)) {
            (false, false) => true,
            (true, true) => arr.value(i - 1) == arr.value(i),
            _ => false,
        };
        if !eq {
            ranges.push((start, i));
            start = i;
        }
    }
    ranges.push((start, n));
    Ok(ranges)
}

fn general_partition_ranges(
    record: &RecordBatch,
    part_cols: &[String],
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<(usize, usize)>> {
    let keys: Vec<SortColumn> = part_cols
        .iter()
        .map(|name| SortColumn {
            values: record.column_by_name(name).unwrap().clone(),
            options: Some(SortOptions {
                descending: false,
                nulls_first: false,
            }),
        })
        .collect();
    let compare = LexicographicalComparator::try_new(&keys).map_err(owned::error)?;
    let n = record.num_rows();
    let mut ranges = Vec::new();
    let mut start = 0usize;
    for row in 1..n {
        owned::check_row(row, check)?;
        if !compare.compare(row - 1, row).is_eq() {
            ranges.push((start, row));
            start = row;
        }
    }
    ranges.push((start, n));
    Ok(ranges)
}

// ---------- Partition chunking helper for parallel lanes ----------

fn split_partition_chunks(
    ranges: &[(usize, usize)],
    total_rows: usize,
    lanes: usize,
) -> Vec<&[(usize, usize)]> {
    if lanes <= 1 || ranges.len() < 2 || total_rows < PARALLEL_OVER_ROWS {
        return vec![ranges];
    }
    let target = total_rows.div_ceil(lanes);
    let mut chunks = Vec::with_capacity(lanes);
    let mut start_idx = 0usize;
    let mut acc = 0usize;
    for (idx, &(s, e)) in ranges.iter().enumerate() {
        acc += e - s;
        if acc >= target && idx + 1 < ranges.len() {
            chunks.push(&ranges[start_idx..=idx]);
            start_idx = idx + 1;
            acc = 0;
        }
    }
    if start_idx < ranges.len() {
        chunks.push(&ranges[start_idx..]);
    }
    chunks
}

// ---------- ROW_NUMBER ----------

fn fill_row_numbers_scoped(
    chunks: &[&[(usize, usize)]],
    out: &mut [u64],
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<()> {
    std::thread::scope(|scope| {
        let mut rest = out;
        let mut handles = Vec::with_capacity(chunks.len());
        for &chunk in chunks {
            let base = chunk[0].0;
            let span = chunk.last().unwrap().1 - base;
            let (dst, next) = rest.split_at_mut(span);
            handles.push(scope.spawn(move || fill_row_numbers(chunk, base, dst, check)));
            rest = next;
        }
        for h in handles {
            h.join()
                .map_err(|_| owned::error("row_number worker panicked"))??;
        }
        Ok(())
    })
}

fn row_numbers(
    n: usize,
    ranges: &[(usize, usize)],
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ArrayRef> {
    check()?;
    let mut out = vec![0_u64; n];
    let chunks = split_partition_chunks(ranges, n, lanes);
    if chunks.len() == 1 {
        fill_row_numbers(ranges, 0, &mut out, check)?;
    } else {
        fill_row_numbers_scoped(&chunks, &mut out, check)?;
    }
    Ok(Arc::new(UInt64Array::new(ScalarBuffer::from(out), None)))
}

fn fill_row_numbers(
    ranges: &[(usize, usize)],
    base: usize,
    dst: &mut [u64],
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<()> {
    for &(s, e) in ranges {
        check()?;
        let local = &mut dst[s - base..e - base];
        for (i, slot) in local.iter_mut().enumerate() {
            *slot = (i + 1) as u64;
        }
    }
    Ok(())
}

// ---------- LAG (slice shift for primitives, take fallback for variable types) ----------

fn lag(
    values: &ArrayRef,
    ranges: &[(usize, usize)],
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ArrayRef> {
    match values.data_type() {
        DataType::Int8 => lag_prim::<Int8Type>(values, ranges, lanes, check),
        DataType::Int16 => lag_prim::<Int16Type>(values, ranges, lanes, check),
        DataType::Int32 => lag_prim::<Int32Type>(values, ranges, lanes, check),
        DataType::Int64 => lag_prim::<Int64Type>(values, ranges, lanes, check),
        _ => lag_unsigned(values, ranges, lanes, check),
    }
}

fn lag_unsigned(
    values: &ArrayRef,
    ranges: &[(usize, usize)],
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ArrayRef> {
    match values.data_type() {
        DataType::UInt8 => lag_prim::<UInt8Type>(values, ranges, lanes, check),
        DataType::UInt16 => lag_prim::<UInt16Type>(values, ranges, lanes, check),
        DataType::UInt32 => lag_prim::<UInt32Type>(values, ranges, lanes, check),
        DataType::UInt64 => lag_prim::<UInt64Type>(values, ranges, lanes, check),
        _ => lag_temporal_or_take(values, ranges, lanes, check),
    }
}

fn lag_temporal_or_take(
    values: &ArrayRef,
    ranges: &[(usize, usize)],
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ArrayRef> {
    match values.data_type() {
        DataType::Date32 => lag_prim::<Date32Type>(values, ranges, lanes, check),
        DataType::Date64 => lag_prim::<Date64Type>(values, ranges, lanes, check),
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            lag_prim::<TimestampMillisecondType>(values, ranges, lanes, check)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            lag_prim::<TimestampMicrosecondType>(values, ranges, lanes, check)
        }
        _ => lag_take(values, ranges, check),
    }
}

fn lag_prim<T: ArrowPrimitiveType>(
    values: &ArrayRef,
    ranges: &[(usize, usize)],
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ArrayRef> {
    let arr = values.as_any().downcast_ref::<PrimitiveArray<T>>().unwrap();
    let n = arr.len();
    let dtype = owned::own_dtype(values.data_type());
    if n == 0 {
        return Ok(Arc::new(
            PrimitiveArray::<T>::new(ScalarBuffer::from(Vec::<T::Native>::new()), None)
                .with_data_type(dtype),
        ));
    }
    let src = arr.values().as_ref();
    let mut dst = vec![T::Native::default(); n];
    let chunks = split_partition_chunks(ranges, n, lanes);
    if chunks.len() == 1 {
        shift_prim_ranges(src, ranges, 0, &mut dst);
    } else {
        std::thread::scope(|scope| {
            let mut rest = &mut dst[..];
            for chunk in chunks {
                let base = chunk[0].0;
                let span = chunk.last().unwrap().1 - base;
                let (part, next) = rest.split_at_mut(span);
                scope.spawn(move || shift_prim_ranges(src, chunk, base, part));
                rest = next;
            }
        });
    }
    check()?;
    let nulls = build_lag_nulls(arr, ranges, n, check)?;
    Ok(Arc::new(
        PrimitiveArray::<T>::new(ScalarBuffer::from(dst), Some(nulls)).with_data_type(dtype),
    ))
}

fn shift_prim_ranges<N: Copy>(src: &[N], ranges: &[(usize, usize)], base: usize, dst: &mut [N]) {
    for &(s, e) in ranges {
        if e - s > 1 {
            dst[s - base + 1..e - base].copy_from_slice(&src[s..e - 1]);
        }
    }
}

fn build_lag_nulls(
    arr: &dyn Array,
    ranges: &[(usize, usize)],
    n: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<NullBuffer> {
    if arr.null_count() == 0 {
        let mut bits = vec![0xff_u8; n.div_ceil(8)];
        for &(s, _) in ranges {
            bits[s / 8] &= !(1 << (s % 8));
        }
        return Ok(NullBuffer::new(BooleanBuffer::new(bits.into(), 0, n)));
    }
    let mut bits = MutableBuffer::from_len_zeroed(n.div_ceil(8));
    let slice = bits.as_slice_mut();
    for &(s, e) in ranges {
        for r in (s + 1)..e {
            owned::check_row(r, check)?;
            if arr.is_valid(r - 1) {
                slice[r / 8] |= 1 << (r % 8);
            }
        }
    }
    Ok(NullBuffer::new(BooleanBuffer::new(bits.into(), 0, n)))
}

fn lag_take(
    values: &ArrayRef,
    ranges: &[(usize, usize)],
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ArrayRef> {
    let mut indices = UInt32Builder::with_capacity(values.len());
    for &(s, e) in ranges {
        indices.append_null();
        for row in (s + 1)..e {
            owned::check_row(row, check)?;
            indices.append_value(u32::try_from(row - 1).map_err(owned::error)?);
        }
    }
    take(values.as_ref(), &indices.finish(), None).map_err(owned::error)
}

// ---------- Monomorphized partition-parallel checked SUM ----------

struct SumSpec<'a> {
    frame: &'a RowsFrame,
    ranges: &'a [(usize, usize)],
    index: usize,
    lanes: usize,
    check: &'a (dyn Fn() -> Result<()> + Sync),
}

fn checked_sum(
    values: &ArrayRef,
    frame: &RowsFrame,
    ranges: &[(usize, usize)],
    index: usize,
    lanes: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<ArrayRef> {
    let signed =
        super::schema::sum_type(values.data_type(), "over.expressions.column")? == DataType::Int64;
    let spec = SumSpec {
        frame,
        ranges,
        index,
        lanes,
        check,
    };
    if signed {
        sum_signed_dispatch(values, &spec)
    } else {
        sum_unsigned_dispatch(values, &spec)
    }
}

fn sum_signed_dispatch(values: &ArrayRef, spec: &SumSpec<'_>) -> Result<ArrayRef> {
    match values.data_type() {
        DataType::Int8 => eval_sum_signed::<Int8Type>(values, spec),
        DataType::Int16 => eval_sum_signed::<Int16Type>(values, spec),
        DataType::Int32 => eval_sum_signed::<Int32Type>(values, spec),
        DataType::Int64 => eval_sum_signed::<Int64Type>(values, spec),
        _ => unreachable!("schema admitted signed integers"),
    }
}

fn sum_unsigned_dispatch(values: &ArrayRef, spec: &SumSpec<'_>) -> Result<ArrayRef> {
    match values.data_type() {
        DataType::UInt8 => eval_sum_unsigned::<UInt8Type>(values, spec),
        DataType::UInt16 => eval_sum_unsigned::<UInt16Type>(values, spec),
        DataType::UInt32 => eval_sum_unsigned::<UInt32Type>(values, spec),
        DataType::UInt64 => eval_sum_unsigned::<UInt64Type>(values, spec),
        _ => unreachable!("schema admitted unsigned integers"),
    }
}

fn overflow_error(
    dtype: &DataType,
    frame: &RowsFrame,
    index: usize,
    signed: bool,
) -> crate::CalcFlowError {
    invalid(
        &format!("over.expressions[{index}].frame"),
        "arithmetic_overflow",
        format!(
            "SUM operand dtype {dtype} with frame {frame:?} must fit {} at every output",
            if signed { "Int64" } else { "UInt64" }
        ),
    )
}

fn eval_sum_signed<T: ArrowPrimitiveType>(values: &ArrayRef, spec: &SumSpec<'_>) -> Result<ArrayRef>
where
    T::Native: Into<i128>,
{
    let arr = values.as_any().downcast_ref::<PrimitiveArray<T>>().unwrap();
    let n = arr.len();
    let has_nulls = arr.null_count() > 0;
    let mut out = vec![0_i64; n];
    let mut valid_flags = if has_nulls { vec![0_u8; n] } else { Vec::new() };
    run_sum_chunks(arr, spec, &mut out, &mut valid_flags, |v| {
        i64::try_from(v)
            .map_err(|_| overflow_error(values.data_type(), spec.frame, spec.index, true))
    })?;
    let nulls = pack_valid_flags(&valid_flags);
    Ok(Arc::new(PrimitiveArray::<Int64Type>::new(
        ScalarBuffer::from(out),
        nulls,
    )))
}

fn eval_sum_unsigned<T: ArrowPrimitiveType>(
    values: &ArrayRef,
    spec: &SumSpec<'_>,
) -> Result<ArrayRef>
where
    T::Native: Into<i128>,
{
    let arr = values.as_any().downcast_ref::<PrimitiveArray<T>>().unwrap();
    let n = arr.len();
    let has_nulls = arr.null_count() > 0;
    let mut out = vec![0_u64; n];
    let mut valid_flags = if has_nulls { vec![0_u8; n] } else { Vec::new() };
    run_sum_chunks(arr, spec, &mut out, &mut valid_flags, |v| {
        u64::try_from(v)
            .map_err(|_| overflow_error(values.data_type(), spec.frame, spec.index, false))
    })?;
    let nulls = pack_valid_flags(&valid_flags);
    Ok(Arc::new(PrimitiveArray::<UInt64Type>::new(
        ScalarBuffer::from(out),
        nulls,
    )))
}

struct SumChunkTarget<'a, O> {
    ranges: &'a [(usize, usize)],
    base: usize,
    out: &'a mut [O],
    valid_flags: &'a mut [u8],
}

fn run_sum_chunks<T, O, F>(
    arr: &PrimitiveArray<T>,
    spec: &SumSpec<'_>,
    out: &mut [O],
    valid_flags: &mut [u8],
    convert: F,
) -> Result<()>
where
    T: ArrowPrimitiveType,
    T::Native: Into<i128>,
    O: Copy + Default + Send,
    F: Fn(i128) -> Result<O> + Sync,
{
    let chunks = split_partition_chunks(spec.ranges, arr.len(), spec.lanes);
    if chunks.len() == 1 {
        let mut target = SumChunkTarget {
            ranges: spec.ranges,
            base: 0,
            out,
            valid_flags,
        };
        return eval_sum_ranges(arr, spec, &mut target, &convert);
    }
    let has_flags = !valid_flags.is_empty();
    std::thread::scope(|scope| {
        let mut out_rest = out;
        let mut flag_rest = valid_flags;
        let mut handles = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let base = chunk[0].0;
            let span = chunk.last().unwrap().1 - base;
            let (out_part, next_out) = out_rest.split_at_mut(span);
            let (flag_part, next_flag) = if has_flags {
                flag_rest.split_at_mut(span)
            } else {
                (&mut [][..], flag_rest)
            };
            let conv_ref = &convert;
            handles.push(scope.spawn(move || {
                let mut target = SumChunkTarget {
                    ranges: chunk,
                    base,
                    out: out_part,
                    valid_flags: flag_part,
                };
                eval_sum_ranges(arr, spec, &mut target, conv_ref)
            }));
            out_rest = next_out;
            flag_rest = next_flag;
        }
        for h in handles {
            h.join()
                .map_err(|_| owned::error("sum worker panicked"))??;
        }
        Ok(())
    })
}

fn eval_sum_ranges<T, O, F>(
    arr: &PrimitiveArray<T>,
    spec: &SumSpec<'_>,
    target: &mut SumChunkTarget<'_, O>,
    convert: &F,
) -> Result<()>
where
    T: ArrowPrimitiveType,
    T::Native: Into<i128>,
    O: Copy + Default,
    F: Fn(i128) -> Result<O>,
{
    let vals = arr.values().as_ref();
    if arr.null_count() == 0 {
        return eval_sum_ranges_dense(vals, spec, target, convert);
    }
    eval_sum_ranges_nullable(arr, vals, spec, target, convert)
}

fn eval_sum_ranges_dense<N, O, F>(
    vals: &[N],
    spec: &SumSpec<'_>,
    target: &mut SumChunkTarget<'_, O>,
    convert: &F,
) -> Result<()>
where
    N: Copy + Into<i128>,
    O: Copy,
    F: Fn(i128) -> Result<O>,
{
    for &(s, e) in target.ranges {
        let mut sum = 0_i128;
        let mut lower = s;
        for row in s..e {
            owned::check_row(row, spec.check)?;
            let start = spec.frame.start(row, s);
            while lower < start {
                sum -= vals[lower].into();
                lower += 1;
            }
            sum += vals[row].into();
            target.out[row - target.base] = convert(sum)?;
        }
    }
    Ok(())
}

#[inline]
fn advance_nullable_lower<T: ArrowPrimitiveType>(
    arr: &PrimitiveArray<T>,
    vals: &[T::Native],
    lower: &mut usize,
    start: usize,
    sum: &mut i128,
    count: &mut usize,
) where
    T::Native: Into<i128>,
{
    while *lower < start {
        if arr.is_valid(*lower) {
            *sum -= vals[*lower].into();
            *count -= 1;
        }
        *lower += 1;
    }
}

fn eval_sum_one_nullable_partition<T, O, F>(
    arr: &PrimitiveArray<T>,
    vals: &[T::Native],
    spec: &SumSpec<'_>,
    range: (usize, usize),
    target: &mut SumChunkTarget<'_, O>,
    convert: &F,
) -> Result<()>
where
    T: ArrowPrimitiveType,
    T::Native: Into<i128>,
    O: Copy + Default,
    F: Fn(i128) -> Result<O>,
{
    let (s, e) = range;
    let mut sum = 0_i128;
    let mut count = 0_usize;
    let mut lower = s;
    for row in s..e {
        owned::check_row(row, spec.check)?;
        let start = spec.frame.start(row, s);
        advance_nullable_lower(arr, vals, &mut lower, start, &mut sum, &mut count);
        if arr.is_valid(row) {
            sum += vals[row].into();
            count += 1;
        }
        if count > 0 {
            let local = row - target.base;
            target.out[local] = convert(sum)?;
            target.valid_flags[local] = 1;
        }
    }
    Ok(())
}

fn eval_sum_ranges_nullable<T, O, F>(
    arr: &PrimitiveArray<T>,
    vals: &[T::Native],
    spec: &SumSpec<'_>,
    target: &mut SumChunkTarget<'_, O>,
    convert: &F,
) -> Result<()>
where
    T: ArrowPrimitiveType,
    T::Native: Into<i128>,
    O: Copy + Default,
    F: Fn(i128) -> Result<O>,
{
    for &range in target.ranges {
        eval_sum_one_nullable_partition(arr, vals, spec, range, target, convert)?;
    }
    Ok(())
}

fn pack_valid_flags(flags: &[u8]) -> Option<NullBuffer> {
    if flags.is_empty() || flags.iter().all(|&f| f != 0) {
        return None;
    }
    let mut bits = MutableBuffer::from_len_zeroed(flags.len().div_ceil(8));
    let dst = bits.as_slice_mut();
    for (i, &f) in flags.iter().enumerate() {
        if f != 0 {
            dst[i / 8] |= 1 << (i % 8);
        }
    }
    Some(NullBuffer::new(BooleanBuffer::new(
        bits.into(),
        0,
        flags.len(),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operator::over::{OverOrder, OverSpec};
    use crate::{NullPlacement, SortDirection, SortKey, StateBudget};
    use datafusion::arrow::array::{
        Int8Array, Int16Array, Int32Array, Int64Array, UInt8Array, UInt16Array, UInt32Array,
    };
    use datafusion::arrow::datatypes::{Field, Schema};

    fn sorted_over_batch(rows: usize) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("p_i64", DataType::Int64, false),
            Field::new("p_u64", DataType::UInt64, false),
            Field::new("p_str", DataType::Utf8, false),
            Field::new("v_i8", DataType::Int8, false),
            Field::new("v_i16", DataType::Int16, true),
            Field::new("v_i32", DataType::Int32, false),
            Field::new("v_i64", DataType::Int64, true),
            Field::new("v_u8", DataType::UInt8, false),
            Field::new("v_u16", DataType::UInt16, true),
            Field::new("v_u32", DataType::UInt32, false),
            Field::new("v_u64", DataType::UInt64, false),
            Field::new("seq", DataType::UInt64, false),
        ]));
        let parts: Vec<i64> = (0..rows).map(|i| i64::try_from(i / 64).unwrap()).collect();
        let cols: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from_iter_values(parts.iter().copied())),
            Arc::new(UInt64Array::from_iter_values(
                parts.iter().map(|&p| p.cast_unsigned()),
            )),
            Arc::new(StringArray::from_iter_values(
                parts.iter().map(|p| format!("P{p:04}")),
            )),
            Arc::new(Int8Array::from_iter_values(
                (0..rows).map(|i| i8::try_from(i % 10).unwrap()),
            )),
            Arc::new(
                (0..rows)
                    .map(|i| (i % 7 != 0).then(|| i16::try_from(i % 50).unwrap()))
                    .collect::<Int16Array>(),
            ),
            Arc::new(Int32Array::from_iter_values(
                (0..rows).map(|i| i32::try_from(i % 100).unwrap()),
            )),
            Arc::new(
                (0..rows)
                    .map(|i| (i % 5 != 0).then(|| i64::try_from(i % 100).unwrap()))
                    .collect::<Int64Array>(),
            ),
            Arc::new(UInt8Array::from_iter_values(
                (0..rows).map(|i| u8::try_from(i % 10).unwrap()),
            )),
            Arc::new(
                (0..rows)
                    .map(|i| (i % 9 != 0).then(|| u16::try_from(i % 50).unwrap()))
                    .collect::<UInt16Array>(),
            ),
            Arc::new(UInt32Array::from_iter_values(
                (0..rows).map(|i| u32::try_from(i % 100).unwrap()),
            )),
            Arc::new(UInt64Array::from_iter_values(
                (0..rows).map(|i| u64::try_from(i % 100).unwrap()),
            )),
            Arc::new(UInt64Array::from_iter_values(
                (0..rows).map(|i| u64::try_from(i).unwrap()),
            )),
        ];
        RecordBatch::try_new(schema, cols).unwrap()
    }

    fn make_decl(partition_by: Vec<&str>, exprs: Vec<AnalyticExpr>) -> Declaration {
        let order = OverOrder::new(
            partition_by.into_iter().map(str::to_owned).collect(),
            vec![SortKey::new("v_i32", SortDirection::Ascending, NullPlacement::Last).unwrap()],
            vec!["seq".into()],
        )
        .unwrap();
        let spec =
            OverSpec::bounded_source(order, StateBudget::new(100_000, 128 << 20).unwrap()).unwrap();
        Declaration {
            spec,
            expressions: exprs,
        }
    }

    #[test]
    fn parallel_over_matches_serial_across_partition_types_and_signed_unsigned_sums() {
        let record = sorted_over_batch(20_000);
        let frame = RowsFrame::preceding(3).unwrap();
        let exprs = vec![
            AnalyticExpr::row_number("rn").unwrap(),
            AnalyticExpr::lag("v_i64", "lag_i64").unwrap(),
            AnalyticExpr::lag("p_str", "lag_str").unwrap(),
            AnalyticExpr::sum("v_i8", frame.clone(), "s_i8").unwrap(),
            AnalyticExpr::sum("v_i16", frame.clone(), "s_i16").unwrap(),
            AnalyticExpr::sum("v_i32", frame.clone(), "s_i32").unwrap(),
            AnalyticExpr::sum("v_i64", frame.clone(), "s_i64").unwrap(),
            AnalyticExpr::sum("v_u8", frame.clone(), "s_u8").unwrap(),
            AnalyticExpr::sum("v_u16", frame.clone(), "s_u16").unwrap(),
            AnalyticExpr::sum("v_u32", frame.clone(), "s_u32").unwrap(),
            AnalyticExpr::sum("v_u64", frame, "s_u64").unwrap(),
        ];
        for parts in [
            vec!["p_i64"],
            vec!["p_u64"],
            vec!["p_str"],
            vec!["p_i64", "p_str"],
            vec![],
        ] {
            let decl = make_decl(parts, exprs.clone());
            let b1 = evaluate_record(record.clone(), &decl, 1, &|| Ok(())).unwrap();
            let b4 = evaluate_record(record.clone(), &decl, 4, &|| Ok(())).unwrap();
            assert_eq!(
                b1.table_payload().unwrap().batches(),
                b4.table_payload().unwrap().batches()
            );
        }
    }
}
