//! Bounded materialization for a single UTF-8 group and a numeric SUM.
//!
//! Non-null groups and sums have the same exact byte charge whether built
//! separately or sliced from a single record. Validate every boundary before
//! the first send, then borrow the ordered state one chunk at a time.

use std::{
    collections::{BTreeMap, btree_map},
    sync::Arc,
};

use datafusion::arrow::{
    array::{ArrayRef, StringBuilder, TimestampMicrosecondArray},
    datatypes::{DataType, SchemaRef},
    record_batch::RecordBatch,
};

use super::{
    AccumulatorRow, AccumulatorValue, AggregateFunction, ScalarValue, WindowAggregateOperator,
    WindowKey, borrowed_group_string, finalize_accumulator, internal_error, operator_error,
    scalar_array,
};
use crate::{Batch, BatchMetadata, EdgeBudget, Result};

// Two timestamps, a widened numeric SUM and one UTF-8 offset per row.
// Each chunk also owns a terminal offset.
const OFFSET: usize = size_of::<i32>();
const FIXED: usize = 3 * size_of::<i64>() + OFFSET;

#[derive(Default)]
pub(super) struct Chunk {
    rows: usize,
    string_bytes: usize,
}

impl Chunk {
    fn bytes(&self) -> usize {
        self.rows * FIXED + self.string_bytes + OFFSET
    }

    pub(super) fn build(
        self,
        entries: &mut btree_map::Iter<'_, WindowKey, AccumulatorRow>,
        schema: &SchemaRef,
        operator_id: &str,
        sequence: u64,
    ) -> Result<Batch> {
        let mut starts = Vec::with_capacity(self.rows);
        let mut ends = Vec::with_capacity(self.rows);
        let mut groups = StringBuilder::with_capacity(self.rows, self.string_bytes);
        let mut sums = Vec::with_capacity(self.rows);
        for (key, entry) in entries.take(self.rows) {
            starts.push(key.start.as_micros());
            ends.push(key.end.as_micros());
            groups.append_value(
                borrowed_group_string(entry, 0)?.expect("non-null groups were prevalidated"),
            );
            sums.push(finalize_accumulator(&entry.aggregates[0])?);
        }
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(TimestampMicrosecondArray::from(starts).with_timezone("UTC")),
            Arc::new(TimestampMicrosecondArray::from(ends).with_timezone("UTC")),
            Arc::new(groups.finish()),
            scalar_array(schema.field(3).data_type(), &sums, operator_id)?,
        ];
        let record = RecordBatch::try_new(Arc::clone(schema), arrays).map_err(|error| {
            operator_error(
                operator_id,
                &format!("window output RecordBatch construction failed: {error}"),
            )
        })?;
        let metadata = BatchMetadata::new(operator_id, sequence, BTreeMap::new())?;
        let batch = Batch::table(vec![record], metadata)?;
        if batch.estimated_bytes()? != self.bytes() {
            return Err(internal_error("window SUM output charge mismatch"));
        }
        Ok(batch)
    }
}

/// The general chunker owns null bitmaps, unsupported shapes and diagnostics
/// for a row that cannot fit. In all those cases leave the full prefix intact.
pub(super) fn plan<'a>(
    operator: &WindowAggregateOperator,
    entries: impl Iterator<Item = &'a AccumulatorRow>,
    budget: EdgeBudget,
) -> Option<Vec<Chunk>> {
    if budget.max_rows == 0
        || operator.compiled.group_columns.len() != 1
        || operator.compiled.group_columns[0].data_type != DataType::Utf8
        || operator.spec.aggregates.len() != 1
        || operator.spec.aggregates[0].function != AggregateFunction::Sum
    {
        return None;
    }
    let mut chunks = Vec::new();
    let mut current = Chunk::default();
    for entry in entries {
        let Some(ScalarValue::String(group)) = &entry.group_values[0] else {
            return None;
        };
        match entry.aggregates[0] {
            AccumulatorValue::SignedSum(Some(value)) if i64::try_from(value).is_ok() => {}
            AccumulatorValue::UnsignedSum(Some(value)) if u64::try_from(value).is_ok() => {}
            AccumulatorValue::FloatSum(Some(_)) => {}
            _ => return None,
        }
        let row_bytes = FIXED + group.len();
        if row_bytes + OFFSET > budget.max_bytes {
            return None;
        }
        // The group key size bound guarantees each key fits a UTF-8 offset.
        // Also split when a very large row budget would overflow a group buffer.
        if current.rows == budget.max_rows
            || current.bytes() > budget.max_bytes - row_bytes
            || i32::try_from(current.string_bytes + group.len()).is_err()
        {
            chunks.push(std::mem::take(&mut current));
        }
        current.rows += 1;
        current.string_bytes += group.len();
    }
    chunks.push(current);
    Some(chunks)
}
