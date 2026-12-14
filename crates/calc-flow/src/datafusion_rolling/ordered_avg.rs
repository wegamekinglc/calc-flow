//! Finite cumulative AVG over a proven global (time, sequence) order.
//! Per-entity order follows from this stronger condition. Reject ties so the
//! general engine remains responsible for resolving unspecified peer order.

use std::{collections::BTreeMap, sync::Arc};

use ahash::RandomState;
use datafusion::{
    arrow::{
        array::{Array, Float64Array, StringArray, TimestampMicrosecondArray, UInt64Array},
        datatypes::SchemaRef,
        record_batch::RecordBatch,
    },
    logical_expr::{Expr, LogicalPlan, WindowFrameBound, WindowFrameUnits},
    physical_plan::{
        SendableRecordBatchStream, metrics::BaselineMetrics, stream::RecordBatchStreamAdapter,
    },
};
use futures::{StreamExt, stream};
use hashbrown::HashMap;
use tokio_util::sync::CancellationToken;

use super::{
    AggregateKind, inspect_logical_aggregate, logical_options_supported, logical_window_function,
};
use crate::{
    Batch,
    datafusion::{MAX_SQL_RESULT_BYTES, MAX_SQL_RESULT_ROWS},
};

// Bound the entity dictionary independently of row count. Only two bytes
// per row survive dictionary construction alongside the Arrow handles.
const MAX_ENTITIES: usize = 4096;

#[derive(Clone, Copy)]
pub(crate) struct Columns {
    key: usize,
    time: usize,
    sequence: usize,
    value: usize,
}

#[derive(Debug)]
struct Block {
    sequence: UInt64Array,
    values: Float64Array,
    entities: Vec<u16>,
}

#[derive(Debug)]
pub(crate) struct OrderedAvg {
    blocks: Arc<[Block]>,
    entities: usize,
}

fn unalias(expr: &Expr) -> &Expr {
    match expr {
        Expr::Alias(alias) => &alias.expr,
        other => other,
    }
}

impl OrderedAvg {
    pub(crate) fn columns<'a>(
        logical: &LogicalPlan,
        tables: &'a BTreeMap<String, Batch>,
    ) -> Option<(Columns, &'a Batch)> {
        let LogicalPlan::Projection(projection) = logical else {
            return None;
        };
        let LogicalPlan::Window(window) = projection.input.as_ref() else {
            return None;
        };
        let LogicalPlan::TableScan(scan) = window.input.as_ref() else {
            return None;
        };
        if scan.projection.is_some()
            || !scan.filters.is_empty()
            || scan.fetch.is_some()
            || scan.skip.is_some()
            || tables.len() != 1
        {
            return None;
        }
        let [first, second] = projection.expr.as_slice() else {
            return None;
        };
        let (Expr::Column(first), Expr::Column(second)) = (unalias(first), unalias(second)) else {
            return None;
        };
        let [one] = window.window_expr.as_slice() else {
            return None;
        };
        let function = logical_window_function(one).ok()?;
        let params = &function.params;
        let frame = &params.window_frame;
        if inspect_logical_aggregate(function).ok()? != AggregateKind::Average
            || !logical_options_supported(params)
            || frame.units != WindowFrameUnits::Rows
            || !matches!(&frame.start_bound, WindowFrameBound::Preceding(value) if value.is_null())
            || frame.end_bound != WindowFrameBound::CurrentRow
        {
            return None;
        }
        let ([Expr::Column(key)], [Expr::Column(value)], [time, seq]) = (
            params.partition_by.as_slice(),
            params.args.as_slice(),
            params.order_by.as_slice(),
        ) else {
            return None;
        };
        let (Expr::Column(stamp), Expr::Column(sequence)) = (&time.expr, &seq.expr) else {
            return None;
        };
        if !time.asc
            || !seq.asc
            || first != sequence
            || window.schema.index_of_column(second).ok()? != scan.projected_schema.fields().len()
        {
            return None;
        }
        let schema = &scan.projected_schema;
        let input = tables.get(scan.table_name.table())?;
        let rows = input.num_rows();
        if rows > MAX_SQL_RESULT_ROWS.min(MAX_SQL_RESULT_BYTES / 16) || rows == 0 {
            return None;
        }
        let columns = Columns {
            key: schema.index_of_column(key).ok()?,
            time: schema.index_of_column(stamp).ok()?,
            sequence: schema.index_of_column(sequence).ok()?,
            value: schema.index_of_column(value).ok()?,
        };
        Some((columns, input))
    }

    pub(crate) fn try_new(
        columns: Columns,
        input: &Batch,
        stop: &CancellationToken,
    ) -> Option<Self> {
        let mut blocks = Vec::new();
        let mut last = None;
        let mut dictionary = HashMap::<&str, u16, RandomState>::with_hasher(RandomState::new());
        for batch in input.table_payload().ok()?.batches() {
            if batch.num_rows() == 0 {
                continue;
            }
            let times = batch
                .column(columns.time)
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()?;
            let sequence = batch
                .column(columns.sequence)
                .as_any()
                .downcast_ref::<UInt64Array>()?;
            let keys = batch
                .column(columns.key)
                .as_any()
                .downcast_ref::<StringArray>()?;
            let values = batch
                .column(columns.value)
                .as_any()
                .downcast_ref::<Float64Array>()?;
            if times.null_count() + sequence.null_count() + keys.null_count() + values.null_count()
                != 0
            {
                return None;
            }
            let mut entities = Vec::with_capacity(batch.num_rows());
            for row in 0..batch.num_rows() {
                let current = (times.value(row), sequence.value(row));
                if last.is_some_and(|prev| prev >= current)
                    || !values.value(row).is_finite()
                    || (row.is_multiple_of(4096) && stop.is_cancelled())
                {
                    return None;
                }
                last = Some(current);
                let next = u16::try_from(dictionary.len()).ok()?;
                let id = *dictionary.entry(keys.value(row)).or_insert(next);
                if usize::from(id) >= MAX_ENTITIES {
                    return None;
                }
                entities.push(id);
            }
            blocks.push(Block {
                sequence: sequence.clone(),
                values: values.clone(),
                entities,
            });
        }
        Some(Self {
            blocks: blocks.into(),
            entities: dictionary.len(),
        })
    }

    pub(crate) fn execute(
        &self,
        schema: SchemaRef,
        size: usize,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let blocks = Arc::clone(&self.blocks);
        let mut states = vec![(0.0_f64, 0.0_f64); self.entities];
        let output = Arc::clone(&schema);
        let size = size.min(8192);
        let chunks = (0..blocks.len()).flat_map({
            let blocks = Arc::clone(&blocks);
            move |index| {
                (0..blocks[index].entities.len())
                    .step_by(size)
                    .map(move |offset| (index, offset))
            }
        });
        // A ready iterator can otherwise monopolize the caller for the full
        // scan. Yield before continuing after each tile, even on one worker.
        let per_turn = 8192 / size;
        let batches = stream::iter(chunks)
            .enumerate()
            .then(move |(index, chunk)| async move {
                if index != 0 && index.is_multiple_of(per_turn) {
                    tokio::task::yield_now().await;
                }
                chunk
            })
            .map(move |(index, start)| {
                let timer = metrics.elapsed_compute().timer();
                let block = &blocks[index];
                let end = (start + size).min(block.entities.len());
                let means = Float64Array::from_iter_values((start..end).map(|i| {
                    let (sum, count) = &mut states[usize::from(block.entities[i])];
                    *sum += block.values.value(i);
                    // The finite result row limit is well below 2^53.
                    *count += 1.0;
                    *sum / *count
                }));
                let sequence = block.sequence.slice(start, end - start);
                let record = RecordBatch::try_new(
                    Arc::clone(&output),
                    vec![Arc::new(sequence), Arc::new(means)],
                )?;
                metrics.record_output(record.num_rows());
                timer.done();
                Ok(record)
            });
        Box::pin(RecordBatchStreamAdapter::new(schema, batches))
    }
}
