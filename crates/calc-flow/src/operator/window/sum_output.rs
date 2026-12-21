//! Bounded materialization for a single UTF-8 group and a numeric SUM.
//!
//! Non-null groups and sums have the same exact byte charge whether built
//! separately or sliced from a single record. Validate every boundary before
//! the first send, then borrow the ordered state one chunk at a time.

use std::{collections::BTreeMap, sync::Arc};

use datafusion::arrow::{
    array::{
        ArrayRef, Float64Array, Int64Array, StringBuilder, TimestampMicrosecondArray, UInt64Array,
    },
    datatypes::{DataType, SchemaRef},
    record_batch::RecordBatch,
};

use super::{
    AccumulatorRow, AccumulatorValue, AggregateFunction, ScalarValue, WINDOW_AGGREGATE_BYTES,
    WINDOW_ENTRY_BASE_BYTES, WINDOW_GROUP_VALUE_BYTES, WindowAggregateOperator, WindowKey,
    borrowed_group_string, internal_error, logical_length, operator_error,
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

pub(super) struct SumOutputPlan {
    pub(super) chunks: Vec<Chunk>,
    pub(super) closed_bytes: u64,
}

enum TypedSumVec {
    Float(Vec<f64>),
    Signed(Vec<i64>),
    Unsigned(Vec<u64>),
}

impl TypedSumVec {
    fn with_capacity(data_type: &DataType, rows: usize, operator_id: &str) -> Result<Self> {
        match data_type {
            DataType::Float64 => Ok(Self::Float(Vec::with_capacity(rows))),
            DataType::Int64 => Ok(Self::Signed(Vec::with_capacity(rows))),
            DataType::UInt64 => Ok(Self::Unsigned(Vec::with_capacity(rows))),
            _ => Err(operator_error(
                operator_id,
                "unsupported window SUM output type",
            )),
        }
    }

    fn push(&mut self, value: &AccumulatorValue, operator_id: &str) -> Result<()> {
        match (self, value) {
            (Self::Float(values), AccumulatorValue::FloatSum(Some(sum))) => {
                values.push(sum.total());
                Ok(())
            }
            (Self::Signed(values), AccumulatorValue::SignedSum(Some(total))) => {
                let widened = i64::try_from(*total)
                    .map_err(|_| operator_error(operator_id, "window SUM overflowed Int64"))?;
                values.push(widened);
                Ok(())
            }
            (Self::Unsigned(values), AccumulatorValue::UnsignedSum(Some(total))) => {
                let widened = u64::try_from(*total)
                    .map_err(|_| operator_error(operator_id, "window SUM overflowed UInt64"))?;
                values.push(widened);
                Ok(())
            }
            _ => Err(internal_error("window SUM accumulator mismatch")),
        }
    }

    fn finish(self) -> ArrayRef {
        match self {
            Self::Float(values) => Arc::new(Float64Array::from(values)),
            Self::Signed(values) => Arc::new(Int64Array::from(values)),
            Self::Unsigned(values) => Arc::new(UInt64Array::from(values)),
        }
    }
}

impl Chunk {
    fn bytes(&self) -> usize {
        self.rows * FIXED + self.string_bytes + OFFSET
    }

    fn would_overflow(&self, string_bytes: usize, budget: EdgeBudget) -> bool {
        let row_bytes = FIXED + string_bytes;
        self.rows == budget.max_rows
            || self.bytes() > budget.max_bytes - row_bytes
            || i32::try_from(self.string_bytes + string_bytes).is_err()
    }

    fn columns<'a>(
        &self,
        entries: &mut impl Iterator<Item = (&'a WindowKey, &'a AccumulatorRow)>,
        schema: &SchemaRef,
        operator_id: &str,
    ) -> Result<Vec<ArrayRef>> {
        let mut starts = Vec::with_capacity(self.rows);
        let mut ends = Vec::with_capacity(self.rows);
        let mut groups = StringBuilder::with_capacity(self.rows, self.string_bytes);
        let mut sums =
            TypedSumVec::with_capacity(schema.field(3).data_type(), self.rows, operator_id)?;
        for (key, entry) in entries.take(self.rows) {
            starts.push(key.start.as_micros());
            ends.push(key.end.as_micros());
            groups.append_value(
                borrowed_group_string(entry, 0)?.expect("non-null groups were prevalidated"),
            );
            sums.push(&entry.aggregates[0], operator_id)?;
        }
        Ok(vec![
            Arc::new(TimestampMicrosecondArray::from(starts).with_timezone("UTC")),
            Arc::new(TimestampMicrosecondArray::from(ends).with_timezone("UTC")),
            Arc::new(groups.finish()),
            sums.finish(),
        ])
    }

    pub(super) fn build<'a>(
        self,
        entries: &mut impl Iterator<Item = (&'a WindowKey, &'a AccumulatorRow)>,
        schema: &SchemaRef,
        operator_id: &str,
        sequence: u64,
    ) -> Result<Batch> {
        let arrays = self.columns(entries, schema, operator_id)?;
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

fn supports(operator: &WindowAggregateOperator) -> bool {
    matches!(operator.compiled.group_columns.as_slice(), [group] if group.data_type == DataType::Utf8)
        && matches!(operator.spec.aggregates.as_slice(), [aggregate] if aggregate.function == AggregateFunction::Sum)
}

/// Check both SUM conversion and admission of the row in an empty chunk.
fn group_bytes(entry: &AccumulatorRow, max_bytes: usize) -> Option<usize> {
    let Some(ScalarValue::String(group)) = &entry.group_values[0] else {
        return None;
    };
    match entry.aggregates[0] {
        AccumulatorValue::SignedSum(Some(value)) if i64::try_from(value).is_ok() => {}
        AccumulatorValue::UnsignedSum(Some(value)) if u64::try_from(value).is_ok() => {}
        AccumulatorValue::FloatSum(Some(_)) => {}
        _ => return None,
    }
    (FIXED + group.len() + OFFSET <= max_bytes).then_some(group.len())
}

fn entry_charge(key_len: usize, string_bytes: usize) -> u64 {
    WINDOW_ENTRY_BASE_BYTES
        .saturating_add(logical_length(key_len))
        .saturating_add(WINDOW_GROUP_VALUE_BYTES)
        .saturating_add(logical_length(string_bytes))
        .saturating_add(WINDOW_AGGREGATE_BYTES)
}

/// The general chunker owns null bitmaps, unsupported shapes and diagnostics
/// for a row that cannot fit. In all those cases leave the full prefix intact.
pub(super) fn plan<'a>(
    operator: &WindowAggregateOperator,
    entries: impl Iterator<Item = (&'a WindowKey, &'a AccumulatorRow)>,
    budget: EdgeBudget,
) -> Option<SumOutputPlan> {
    if budget.max_rows == 0 || !supports(operator) {
        return None;
    }
    let mut chunks = Vec::new();
    let mut current = Chunk::default();
    let mut closed_bytes = 0_u64;
    for (key, entry) in entries {
        let string_bytes = group_bytes(entry, budget.max_bytes)?;
        closed_bytes =
            closed_bytes.saturating_add(entry_charge(key.stable_group_key.len(), string_bytes));
        if current.would_overflow(string_bytes, budget) {
            chunks.push(std::mem::take(&mut current));
        }
        current.rows += 1;
        current.string_bytes += string_bytes;
    }
    chunks.push(current);
    Some(SumOutputPlan {
        chunks,
        closed_bytes,
    })
}
