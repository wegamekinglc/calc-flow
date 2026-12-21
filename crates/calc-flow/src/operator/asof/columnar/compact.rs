//! Detach accepted payload rows from their source buffers before retaining them.

use crate::{
    Result,
    operator::asof::{admission::AcceptedRows, arrow_error},
};
use datafusion::arrow::{
    array::{Array, ArrayRef, AsArray, GenericByteArray, PrimitiveArray, UInt32Array},
    buffer::{Buffer, OffsetBuffer},
    compute::take,
    datatypes::{ArrowNativeType, ArrowPrimitiveType, ByteArrayType, DataType},
    downcast_primitive_array,
    error::ArrowError,
    record_batch::RecordBatch,
};
use std::sync::Arc;

pub(super) fn compact_accepted(
    record: &RecordBatch,
    accepted: &AcceptedRows,
) -> Result<RecordBatch> {
    let selected_rows = accepted.count;
    let full = selected_rows == record.num_rows()
        && u32::try_from(selected_rows.saturating_sub(1)).is_ok()
        && record.columns().iter().all(can_copy_full_column);
    if full && record.columns().iter().all(is_exact_compact_column) {
        return Ok(record.clone());
    }
    let columns = if full {
        record
            .columns()
            .iter()
            .map(copy_full_column)
            .collect::<Result<_>>()?
    } else {
        copy_selected_rows(record, accepted)?
    };
    RecordBatch::try_new(record.schema(), columns).map_err(|error| arrow_error(&error))
}

fn copy_selected_rows(record: &RecordBatch, accepted: &AcceptedRows) -> Result<Vec<ArrayRef>> {
    let rows = (0..record.num_rows())
        .filter(|&row| accepted.mask.as_ref().is_none_or(|mask| mask[row]))
        .map(|row| {
            u32::try_from(row).map_err(|_| {
                arrow_error(&ArrowError::InvalidArgumentError(
                    "ASOF accepted row exceeds UInt32".into(),
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let indices = UInt32Array::from(rows);
    record
        .columns()
        .iter()
        .map(|column| take(column.as_ref(), &indices, None).map_err(|error| arrow_error(&error)))
        .collect()
}

const COMPACT_VALUE_PADDING_BYTES: usize = 64;

fn exact_buffer_is_compact(buffer: &Buffer, logical_bytes: usize) -> bool {
    buffer.len() == logical_bytes && buffer.capacity() == logical_bytes
}

fn value_buffer_is_compact(buffer: &Buffer, logical_bytes: usize) -> bool {
    let max_capacity = logical_bytes
        .saturating_mul(2)
        .saturating_add(COMPACT_VALUE_PADDING_BYTES);
    buffer.len() == logical_bytes && buffer.capacity() <= max_capacity
}

fn byte_column_is_compact<T: ByteArrayType>(array: &GenericByteArray<T>) -> bool {
    let offsets = array.value_offsets();
    if offsets[0].as_usize() != 0 {
        return false;
    }
    let data = array.to_data();
    let logical_offsets = (array.len() + 1) * size_of::<T::Offset>();
    let logical_bytes = offsets[array.len()].as_usize();
    value_buffer_is_compact(&data.buffers()[0], logical_offsets)
        && value_buffer_is_compact(&data.buffers()[1], logical_bytes)
}

fn is_exact_compact_bytes(column: &ArrayRef) -> bool {
    match column.data_type() {
        DataType::Utf8 => byte_column_is_compact(column.as_string::<i32>()),
        DataType::LargeUtf8 => byte_column_is_compact(column.as_string::<i64>()),
        DataType::Binary => byte_column_is_compact(column.as_binary::<i32>()),
        DataType::LargeBinary => byte_column_is_compact(column.as_binary::<i64>()),
        _ => false,
    }
}

fn is_exact_compact_column(column: &ArrayRef) -> bool {
    if column.null_count() != 0 || column.offset() != 0 {
        return false;
    }
    if let Some(width) = column.data_type().primitive_width() {
        let data = column.to_data();
        return data.buffers().len() == 1
            && exact_buffer_is_compact(&data.buffers()[0], column.len().saturating_mul(width));
    }
    is_exact_compact_bytes(column)
}

fn can_copy_full_column(column: &ArrayRef) -> bool {
    column.null_count() == 0
        && (column.data_type().is_primitive()
            || matches!(
                column.data_type(),
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary
            ))
}

fn copy_full_column(column: &ArrayRef) -> Result<ArrayRef> {
    if is_exact_compact_column(column) {
        return Ok(Arc::clone(column));
    }
    let column = column.as_ref();
    downcast_primitive_array!(
        column => Ok(copy_primitive(column)),
        DataType::Utf8 => copy_bytes(column.as_string::<i32>()),
        DataType::LargeUtf8 => copy_bytes(column.as_string::<i64>()),
        DataType::Binary => copy_bytes(column.as_binary::<i32>()),
        DataType::LargeBinary => copy_bytes(column.as_binary::<i64>()),
        _ => unreachable!("full column copy requires a primitive or byte array")
    )
}

fn copy_primitive<T: ArrowPrimitiveType>(values: &PrimitiveArray<T>) -> ArrayRef {
    Arc::new(
        PrimitiveArray::<T>::new(values.values().to_vec().into(), None)
            .with_data_type(values.data_type().clone()),
    )
}

fn copy_bytes<T: ByteArrayType>(array: &GenericByteArray<T>) -> Result<ArrayRef> {
    let offsets = array.value_offsets();
    let base = offsets[0];
    let end = offsets[array.len()].as_usize();
    let bytes = Buffer::from_vec(array.value_data()[base.as_usize()..end].to_vec());
    let offsets = offsets
        .iter()
        .map(|&offset| offset - base)
        .collect::<Vec<_>>();
    let copied = GenericByteArray::<T>::try_new(OffsetBuffer::new(offsets.into()), bytes, None)
        .map_err(|error| arrow_error(&error))?;
    Ok(Arc::new(copied))
}

#[cfg(test)]
mod tests;
