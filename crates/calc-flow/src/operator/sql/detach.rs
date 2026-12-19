//! Copy only the visible fixed-width values and validity bits of retained SQL slices.
use datafusion::arrow::{
    array::{Array, ArrayRef, PrimitiveArray},
    buffer::{BooleanBuffer, Buffer},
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

pub(super) fn primitive_records(
    table: &TableBatch,
    bound: usize,
) -> Result<Option<Vec<RecordBatch>>> {
    let Some(required) = primitive_bound(table)? else {
        return Ok(None);
    };
    if required > bound {
        return Err(sql_state_error(
            "SQL primitive copy exceeds its prepaid bound",
        ));
    }
    table
        .batches()
        .iter()
        .map(copy_record)
        .collect::<Result<Vec<_>>>()
        .map(Some)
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
    Arc::new(
        PrimitiveArray::<T>::new(array.values().to_vec().into(), nulls)
            .with_data_type(array.data_type().clone()),
    )
}
