//! Greedily pack whole event times across existing Arrow chunks. A cut
//! describes slices of the original input, never a copy of the table.

use std::sync::Arc;

use calc_flow::{Batch, BatchMetadata, EdgeBudget, EventTime, Result};
use datafusion::arrow::{
    array::AsArray,
    datatypes::{DataType, TimeUnit, TimestampMicrosecondType},
    record_batch::RecordBatch,
};

use super::{invalid, last_ordered_time};

pub(super) type Cuts = Arc<[(usize, EventTime)]>;

pub(super) fn plan(batch: &Batch, column: &str, budget: EdgeBudget) -> Result<Cuts> {
    let table = batch.table_payload()?;
    let path = "source.complete_ticks.event_time";
    let index = table
        .schema()
        .index_of(column)
        .map_err(|_| invalid(path, "missing column"))?;
    if !matches!(
        table.schema().field(index).data_type(),
        DataType::Timestamp(TimeUnit::Microsecond, _)
    ) {
        return Err(invalid(path, "expected microsecond timestamp"));
    }
    last_ordered_time(batch, column, None).map_err(|message| invalid(path, message))?;
    let records = table
        .batches()
        .iter()
        .filter(|r| r.num_rows() != 0)
        .collect::<Vec<_>>();
    let mut start = Position::default();
    let mut cuts = Vec::new();
    while start.record < records.len() {
        let (end, rows, time) = next_cut(&records, start, index, budget, batch.metadata())?;
        cuts.push((rows, EventTime::from_micros(time)));
        start = end;
    }
    Ok(cuts.into())
}

#[derive(Clone, Copy, Default)]
struct Position {
    record: usize,
    row: usize,
}

impl Position {
    fn advance(&self, length: usize, rows: usize) -> Self {
        if self.row + rows == length {
            Self {
                record: self.record + 1,
                row: 0,
            }
        } else {
            Self {
                record: self.record,
                row: self.row + rows,
            }
        }
    }
}

fn times(record: &RecordBatch, index: usize) -> &[i64] {
    record
        .column(index)
        .as_primitive::<TimestampMicrosecondType>()
        .values()
}

// A timestamp can span many chunks. If the next row shares the last
// timestamp, retain only the earlier, complete groups in this slice.
fn complete_prefix(values: &[i64], after: Option<i64>) -> Option<(usize, i64)> {
    let &last = values.last()?;
    let count = if after == Some(last) {
        values.partition_point(|&time| time < last)
    } else {
        values.len()
    };
    (count > 0).then(|| (count, values[count - 1]))
}

fn next_cut(
    records: &[&RecordBatch],
    start: Position,
    index: usize,
    budget: EdgeBudget,
    metadata: &BatchMetadata,
) -> Result<(Position, usize, i64)> {
    let mut position = start;
    let mut rows = 0;
    let mut bytes = budget.max_bytes;
    let mut cut = None;
    while let Some(record) = records.get(position.record) {
        let remaining = record.num_rows() - position.row;
        let limit = remaining.min(budget.max_rows - rows);
        let cost = |n| {
            Batch::table(vec![record.slice(position.row, n)], metadata.clone())?.estimated_bytes()
        };
        let length = super::fitting_prefix_rows(limit, bytes, cost)?;
        let values = &times(record, index)[position.row..position.row + length];
        let end = position.advance(record.num_rows(), length);
        let after = records.get(end.record).map(|r| times(r, index)[end.row]);
        if let Some((complete, time)) = complete_prefix(values, after) {
            cut = Some((
                position.advance(record.num_rows(), complete),
                rows + complete,
                time,
            ));
        }
        if length < remaining || rows + length == budget.max_rows {
            break;
        }
        bytes -= cost(length)?;
        rows += length;
        position = end;
    }
    cut.ok_or_else(|| {
        invalid(
            "source.complete_ticks.budget",
            "one timestamp exceeds the row or byte budget",
        )
    })
}
