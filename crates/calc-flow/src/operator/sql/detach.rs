//! Copy only the visible fixed-width values and validity bits of retained SQL slices.
use datafusion::arrow::{
    array::{Array, ArrayRef, PrimitiveArray},
    buffer::{BooleanBuffer, Buffer, ScalarBuffer},
    datatypes::ArrowPrimitiveType,
    downcast_primitive_array,
    record_batch::RecordBatch,
};
use std::sync::Arc;

use super::{incremental, sql_state_error};
use crate::{Result, TableBatch};

pub(super) fn primitive_bound(table: &TableBatch) -> Result<Option<usize>> {
    let fields = table.schema().fields();
    if fields.is_empty() || fields.iter().any(|field| !field.data_type().is_primitive()) {
        return Ok(None);
    }
    let batches = table.batches().len();
    let arrays = batches
        .checked_mul(fields.len())
        .ok_or_else(|| sql_state_error("SQL detached array count overflowed"))?;
    // Charge visible values and validity, plus 512 bytes per array for the
    // primitive header, shared owners, buffer descriptors and bitmap padding.
    // Even a zero-row fragment needs these objects. Keep half the reservation
    // for construction overhead as required by validate_detached_bytes.
    incremental::checked_bytes(
        8192,
        [
            (table.estimated_bytes()?, 2),
            (arrays, 1024),
            (batches, 256),
        ],
        "SQL primitive detachment",
    )
    .map(Some)
}

type CopiedRecords = (Vec<RecordBatch>, usize);

pub(super) fn primitive_records(table: &TableBatch, bound: usize) -> Result<Option<CopiedRecords>> {
    let Some(required) = primitive_bound(table)? else {
        return Ok(None);
    };
    if required > bound {
        return Err(sql_state_error(
            "SQL primitive copy exceeds its prepaid bound",
        ));
    }
    if let Some(result) = overlapping_records(table) {
        return result.map(Some);
    }
    table
        .batches()
        .iter()
        .map(copy_record)
        .collect::<Result<Vec<_>>>()
        .map(|records| Some((records, 0)))
}

// Only the value allocation is shared. Each fragment owns its validity
// bitmap, which can differ even for identical value ranges.
fn overlapping_records(table: &TableBatch) -> Option<Result<CopiedRecords>> {
    if table.batches().len() < 2 || table.schema().fields().len() != 1 {
        return None;
    }
    let first = table.batches()[0].column(0).as_ref();
    downcast_primitive_array!(
        first => pack_overlaps(table, first),
        _ => None
    )
}

fn pack_overlaps<T: ArrowPrimitiveType>(
    table: &TableBatch,
    first: &PrimitiveArray<T>,
) -> Option<Result<CopiedRecords>> {
    let origin = first.values().inner();
    let mut parts = Vec::with_capacity(table.batches().len());
    let mut covered = 0;
    let mut rows = 0_usize;
    for record in table.batches() {
        let array = record
            .column(0)
            .as_any()
            .downcast_ref::<PrimitiveArray<T>>()?;
        let offset = relative_offset(origin, array)?;
        if offset > covered {
            return None;
        }
        covered = covered.max(offset.checked_add(array.len())?);
        rows = rows.checked_add(array.len())?;
        parts.push((offset, array));
    }
    (covered != 0 && covered <= rows / 2).then(|| copy_union(table, parts, covered))
}

fn copy_union<T: ArrowPrimitiveType>(
    table: &TableBatch,
    parts: Vec<(usize, &PrimitiveArray<T>)>,
    covered: usize,
) -> Result<CopiedRecords> {
    // Copy each visible position once. No reads outside a fragment, even
    // if its parent buffer also holds unrelated data.
    let mut values = Vec::with_capacity(covered);
    for &(offset, array) in &parts {
        let skip = values.len() - offset;
        if skip < array.len() {
            values.extend_from_slice(&array.values()[skip..]);
        }
    }
    let shared = ScalarBuffer::from(values);
    let capacity = shared.inner().capacity();
    let records = parts
        .into_iter()
        .map(|(offset, array)| {
            let column = detached_array(array, shared.slice(offset, array.len()));
            RecordBatch::try_new(Arc::clone(table.schema()), vec![column]).map_err(|error| {
                sql_state_error(&format!("SQL detached record is invalid: {error}"))
            })
        })
        .collect::<Result<Vec<_>>>();
    records.map(|records| (records, capacity))
}

fn relative_offset<T: ArrowPrimitiveType>(
    origin: &Buffer,
    array: &PrimitiveArray<T>,
) -> Option<usize> {
    let buffer = array.values().inner();
    if origin.data_ptr() != buffer.data_ptr() {
        return None;
    }
    let bytes = buffer.ptr_offset().checked_sub(origin.ptr_offset())?;
    let width = size_of::<T::Native>();
    bytes.is_multiple_of(width).then_some(bytes / width)
}

fn copy_record(record: &RecordBatch) -> Result<RecordBatch> {
    let columns = record
        .columns()
        .iter()
        .map(|column| {
            let array = column.as_ref();
            downcast_primitive_array!(
                array => Ok(copy_values(array)),
                _ => Err(sql_state_error("SQL primitive type is unsupported"))
            )
        })
        .collect::<Result<_>>()?;
    RecordBatch::try_new(record.schema(), columns)
        .map_err(|error| sql_state_error(&format!("SQL detached record is invalid: {error}")))
}

fn copy_values<T: ArrowPrimitiveType>(array: &PrimitiveArray<T>) -> ArrayRef {
    detached_array(array, array.values().to_vec().into())
}

fn detached_array<T: ArrowPrimitiveType>(
    array: &PrimitiveArray<T>,
    values: ScalarBuffer<T::Native>,
) -> ArrayRef {
    let nulls = array
        .nulls()
        .filter(|bits| bits.null_count() > 0)
        .map(|bits| {
            // Match the IPC writer, including padding in the last byte. Arrow
            // shares aligned slices and allocates for shifted slices.
            let sliced = bits.inner().sliced();
            let bytes = if bits.offset().is_multiple_of(8) {
                Buffer::from_slice_ref(sliced.as_slice())
            } else {
                sliced
            };
            BooleanBuffer::new(bytes, 0, array.len()).into()
        });
    Arc::new(PrimitiveArray::<T>::new(values, nulls).with_data_type(array.data_type().clone()))
}
