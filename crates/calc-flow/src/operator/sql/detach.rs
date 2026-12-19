//! Copy only the visible fixed-width values and validity bits of retained SQL slices.
use datafusion::arrow::{
    array::{Array, ArrayRef, BooleanBufferBuilder, PrimitiveArray},
    datatypes::ArrowPrimitiveType,
    downcast_primitive_array,
    record_batch::RecordBatch,
};
use std::sync::Arc;

use super::sql_state_error;
use crate::{Result, TableBatch};

pub(super) fn primitive_records(table: &TableBatch) -> Result<Option<Vec<RecordBatch>>> {
    let fields = table.schema().fields();
    if fields.is_empty() || fields.iter().any(|field| !field.data_type().is_primitive()) {
        return Ok(None);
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
            let mut copy = BooleanBufferBuilder::new(array.len());
            copy.append_buffer(bits.inner());
            copy.finish().into()
        });
    Arc::new(
        PrimitiveArray::<T>::new(array.values().to_vec().into(), nulls)
            .with_data_type(array.data_type().clone()),
    )
}
