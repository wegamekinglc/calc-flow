//! Direct typed columnar tail gather for rolling retained history updates.
//!
//! Downcasts each column once per batch instead of dispatching `arrow::compute::take`
//! per entity and column, while keeping each entity's output arrays privately owned
//! so memory-budget accounting and checkpoint serialization remain identical.

use std::{collections::VecDeque, sync::Arc};

use datafusion::arrow::{
    array::{
        Array, ArrayRef, ArrowPrimitiveType, BooleanArray, BooleanBufferBuilder, PrimitiveArray,
        StringArray, StringBuilder,
    },
    buffer::{Buffer, NullBuffer, OffsetBuffer, ScalarBuffer},
    datatypes::{
        DataType, Float32Type, Float64Type, Int32Type, Int64Type, TimeUnit,
        TimestampMicrosecondType, UInt32Type, UInt64Type,
    },
    record_batch::{RecordBatch, RecordBatchOptions},
};

use super::operator_error;
use crate::Result;

fn is_supported_type(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Float64
            | DataType::Float32
            | DataType::Int64
            | DataType::Int32
            | DataType::UInt64
            | DataType::UInt32
            | DataType::Timestamp(TimeUnit::Microsecond, _)
            | DataType::Boolean
            | DataType::Utf8
    )
}

fn gather_primitive_nonnull<T: ArrowPrimitiveType>(
    arr: &PrimitiveArray<T>,
    tails: &[&VecDeque<usize>],
    out: &mut [Vec<ArrayRef>],
) {
    let values = arr.values();
    let data_type = arr.data_type();
    for (dst, rows) in out.iter_mut().zip(tails) {
        let (front, back) = rows.as_slices();
        let mut buf = Vec::with_capacity(rows.len());
        buf.extend(front.iter().chain(back.iter()).map(|&row| values[row]));
        let array = PrimitiveArray::<T>::new(ScalarBuffer::from(buf), None)
            .with_data_type(data_type.clone());
        dst.push(Arc::new(array));
    }
}

fn gather_primitive_nullable<T: ArrowPrimitiveType>(
    arr: &PrimitiveArray<T>,
    tails: &[&VecDeque<usize>],
    out: &mut [Vec<ArrayRef>],
) {
    let values = arr.values();
    let data_type = arr.data_type();
    for (dst, rows) in out.iter_mut().zip(tails) {
        let (front, back) = rows.as_slices();
        let mut buf = Vec::with_capacity(rows.len());
        let mut valid = BooleanBufferBuilder::new(rows.len());
        let mut has_null = false;
        for &row in front.iter().chain(back.iter()) {
            let is_valid = arr.is_valid(row);
            has_null |= !is_valid;
            valid.append(is_valid);
            buf.push(if is_valid {
                values[row]
            } else {
                T::Native::default()
            });
        }
        let nulls = has_null.then(|| NullBuffer::new(valid.finish()));
        let array = PrimitiveArray::<T>::new(ScalarBuffer::from(buf), nulls)
            .with_data_type(data_type.clone());
        dst.push(Arc::new(array));
    }
}

fn gather_primitive<T: ArrowPrimitiveType>(
    col: &ArrayRef,
    tails: &[&VecDeque<usize>],
    out: &mut [Vec<ArrayRef>],
) {
    let arr = col
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .expect("validated primitive column");
    if arr.null_count() == 0 {
        gather_primitive_nonnull(arr, tails, out);
    } else {
        gather_primitive_nullable(arr, tails, out);
    }
}

fn gather_boolean_one(arr: &BooleanArray, rows: &VecDeque<usize>, check_nulls: bool) -> ArrayRef {
    let (front, back) = rows.as_slices();
    let mut vals = BooleanBufferBuilder::new(rows.len());
    let mut valid = check_nulls.then(|| BooleanBufferBuilder::new(rows.len()));
    let mut has_null = false;
    for &row in front.iter().chain(back.iter()) {
        let is_valid = !check_nulls || arr.is_valid(row);
        has_null |= !is_valid;
        if let Some(mask) = &mut valid {
            mask.append(is_valid);
        }
        vals.append(is_valid && arr.value(row));
    }
    let nulls = has_null.then(|| NullBuffer::new(valid.expect("mask initialized").finish()));
    Arc::new(BooleanArray::new(vals.finish(), nulls))
}

fn gather_boolean(col: &ArrayRef, tails: &[&VecDeque<usize>], out: &mut [Vec<ArrayRef>]) {
    let arr = col
        .as_any()
        .downcast_ref::<BooleanArray>()
        .expect("validated Boolean column");
    let check_nulls = arr.null_count() != 0;
    for (dst, rows) in out.iter_mut().zip(tails) {
        dst.push(gather_boolean_one(arr, rows, check_nulls));
    }
}

fn gather_utf8_one(arr: &StringArray, rows: &VecDeque<usize>, check_nulls: bool) -> ArrayRef {
    let (front, back) = rows.as_slices();
    let bytes: usize = front
        .iter()
        .chain(back.iter())
        .map(|&row| {
            if !check_nulls || arr.is_valid(row) {
                arr.value(row).len()
            } else {
                0
            }
        })
        .sum();
    let mut builder = StringBuilder::with_capacity(rows.len(), bytes);
    for &row in front.iter().chain(back.iter()) {
        if !check_nulls || arr.is_valid(row) {
            builder.append_value(arr.value(row));
        } else {
            builder.append_null();
        }
    }
    Arc::new(builder.finish())
}

fn gather_utf8(col: &ArrayRef, tails: &[&VecDeque<usize>], out: &mut [Vec<ArrayRef>]) {
    let arr = col
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("validated Utf8 column");
    let check_nulls = arr.null_count() != 0;
    for (dst, rows) in out.iter_mut().zip(tails) {
        dst.push(gather_utf8_one(arr, rows, check_nulls));
    }
}

fn gather_numeric_column(col: &ArrayRef, tails: &[&VecDeque<usize>], out: &mut [Vec<ArrayRef>]) {
    match col.data_type() {
        DataType::Float64 => gather_primitive::<Float64Type>(col, tails, out),
        DataType::Float32 => gather_primitive::<Float32Type>(col, tails, out),
        DataType::Int64 => gather_primitive::<Int64Type>(col, tails, out),
        DataType::Int32 => gather_primitive::<Int32Type>(col, tails, out),
        DataType::UInt64 => gather_primitive::<UInt64Type>(col, tails, out),
        DataType::UInt32 => gather_primitive::<UInt32Type>(col, tails, out),
        _ => unreachable!("checked numeric type"),
    }
}

fn gather_column(col: &ArrayRef, tails: &[&VecDeque<usize>], out: &mut [Vec<ArrayRef>]) {
    match col.data_type() {
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            gather_primitive::<TimestampMicrosecondType>(col, tails, out);
        }
        DataType::Boolean => gather_boolean(col, tails, out),
        DataType::Utf8 => gather_utf8(col, tails, out),
        _ => gather_numeric_column(col, tails, out),
    }
}

/// Gathers privately-owned tail `RecordBatch`es for every columnar entity tail
/// in one pass per column. Returns `Ok(None)` if any column has an unsupported type.
pub(super) fn try_gather_entity_records(
    input: &RecordBatch,
    tails: &[&VecDeque<usize>],
    node_id: &str,
) -> Result<Option<Vec<RecordBatch>>> {
    if tails.is_empty()
        || !input
            .schema()
            .fields()
            .iter()
            .all(|field| is_supported_type(field.data_type()))
    {
        return Ok(None);
    }
    let num_cols = input.num_columns();
    let mut per_entity: Vec<Vec<ArrayRef>> = (0..tails.len())
        .map(|_| Vec::with_capacity(num_cols))
        .collect();
    for col in input.columns() {
        gather_column(col, tails, &mut per_entity);
    }
    let schema = input.schema();
    per_entity
        .into_iter()
        .zip(tails)
        .map(|(columns, rows)| {
            RecordBatch::try_new_with_options(
                Arc::clone(&schema),
                columns,
                &RecordBatchOptions::new().with_row_count(Some(rows.len())),
            )
            .map_err(|error| operator_error(node_id, &error.to_string()))
        })
        .collect::<Result<Vec<_>>>()
        .map(Some)
}

fn copy_nulls_range(nulls: Option<&NullBuffer>, start: usize, len: usize) -> Option<NullBuffer> {
    let mask = nulls?;
    if mask.null_count() == 0 {
        return None;
    }
    let mut builder = BooleanBufferBuilder::new(len);
    let mut has_null = false;
    for row in start..start + len {
        let valid = mask.is_valid(row);
        has_null |= !valid;
        builder.append(valid);
    }
    has_null.then(|| NullBuffer::new(builder.finish()))
}

fn slice_compact_primitive<T: ArrowPrimitiveType>(
    col: &ArrayRef,
    start: usize,
    len: usize,
) -> ArrayRef {
    let arr = col
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .expect("validated primitive column");
    let buf = arr.values()[start..start + len].to_vec();
    let nulls = copy_nulls_range(arr.nulls(), start, len);
    Arc::new(
        PrimitiveArray::<T>::new(ScalarBuffer::from(buf), nulls)
            .with_data_type(arr.data_type().clone()),
    )
}

fn slice_compact_boolean(col: &ArrayRef, start: usize, len: usize) -> ArrayRef {
    let arr = col
        .as_any()
        .downcast_ref::<BooleanArray>()
        .expect("validated Boolean column");
    let mut vals = BooleanBufferBuilder::new(len);
    for row in start..start + len {
        vals.append(arr.value(row));
    }
    let nulls = copy_nulls_range(arr.nulls(), start, len);
    Arc::new(BooleanArray::new(vals.finish(), nulls))
}

fn slice_compact_utf8(col: &ArrayRef, start: usize, len: usize) -> ArrayRef {
    let arr = col
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("validated Utf8 column");
    if arr.null_count() == 0 {
        let src_offsets = arr.value_offsets();
        let base = src_offsets[start];
        let base_u = usize::try_from(base).expect("non-negative Arrow offset");
        let end_u = usize::try_from(src_offsets[start + len]).expect("non-negative Arrow offset");
        let bytes = arr.value_data()[base_u..end_u].to_vec();
        let offsets: Vec<i32> = src_offsets[start..=start + len]
            .iter()
            .map(|&off| off - base)
            .collect();
        return Arc::new(StringArray::new(
            OffsetBuffer::new(ScalarBuffer::from(offsets)),
            Buffer::from_vec(bytes),
            None,
        ));
    }
    let bytes: usize = (start..start + len)
        .map(|row| {
            if arr.is_valid(row) {
                arr.value(row).len()
            } else {
                0
            }
        })
        .sum();
    let mut builder = StringBuilder::with_capacity(len, bytes);
    for row in start..start + len {
        if arr.is_valid(row) {
            builder.append_value(arr.value(row));
        } else {
            builder.append_null();
        }
    }
    Arc::new(builder.finish())
}

fn slice_compact_numeric(col: &ArrayRef, start: usize, len: usize) -> ArrayRef {
    match col.data_type() {
        DataType::Float64 => slice_compact_primitive::<Float64Type>(col, start, len),
        DataType::Float32 => slice_compact_primitive::<Float32Type>(col, start, len),
        DataType::Int64 => slice_compact_primitive::<Int64Type>(col, start, len),
        DataType::Int32 => slice_compact_primitive::<Int32Type>(col, start, len),
        DataType::UInt64 => slice_compact_primitive::<UInt64Type>(col, start, len),
        DataType::UInt32 => slice_compact_primitive::<UInt32Type>(col, start, len),
        _ => unreachable!("checked numeric type"),
    }
}

fn slice_compact_column(col: &ArrayRef, start: usize, len: usize) -> ArrayRef {
    match col.data_type() {
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            slice_compact_primitive::<TimestampMicrosecondType>(col, start, len)
        }
        DataType::Boolean => slice_compact_boolean(col, start, len),
        DataType::Utf8 => slice_compact_utf8(col, start, len),
        _ => slice_compact_numeric(col, start, len),
    }
}

/// Copies a contiguous row range `[start, start + len)` into a single freshly
/// owned `RecordBatch` so shared retained tails never pin larger input batches.
pub(super) fn try_slice_compact_batch(
    input: &RecordBatch,
    start: usize,
    len: usize,
    node_id: &str,
) -> Result<Option<RecordBatch>> {
    if len == 0
        || !input
            .schema()
            .fields()
            .iter()
            .all(|field| is_supported_type(field.data_type()))
    {
        return Ok(None);
    }
    let columns: Vec<ArrayRef> = input
        .columns()
        .iter()
        .map(|col| slice_compact_column(col, start, len))
        .collect();
    RecordBatch::try_new_with_options(
        input.schema(),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(len)),
    )
    .map(Some)
    .map_err(|error| operator_error(node_id, &error.to_string()))
}
