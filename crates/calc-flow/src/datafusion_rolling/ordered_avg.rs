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
    common::{Column, DFSchema},
    logical_expr::{
        Expr, LogicalPlan, Projection, TableScan, Window, WindowFrame, WindowFrameBound,
        WindowFrameUnits, expr::WindowFunctionParams,
    },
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

fn scan_input<'a>(scan: &TableScan, tables: &'a BTreeMap<String, Batch>) -> Option<&'a Batch> {
    if scan.projection.is_some()
        || !scan.filters.is_empty()
        || scan.fetch.is_some()
        || scan.skip.is_some()
        || tables.len() != 1
    {
        return None;
    }
    let input = tables.get(scan.table_name.table())?;
    let limit = MAX_SQL_RESULT_ROWS.min(MAX_SQL_RESULT_BYTES / 16);
    (1..=limit).contains(&input.num_rows()).then_some(input)
}

// The output must be exactly the ordering sequence and the sole window result.
fn projected_sequence<'a>(projection: &'a Projection, window: &Window) -> Option<&'a Column> {
    let [first, second] = projection.expr.as_slice() else {
        return None;
    };
    let (Expr::Column(first), Expr::Column(second)) = (unalias(first), unalias(second)) else {
        return None;
    };
    let position = window.schema.index_of_column(second).ok()?;
    (position == window.input.schema().fields().len()).then_some(first)
}

fn cumulative_average(window: &Window) -> Option<&WindowFunctionParams> {
    let [one] = window.window_expr.as_slice() else {
        return None;
    };
    let function = logical_window_function(one).ok()?;
    if inspect_logical_aggregate(function).ok()? != AggregateKind::Average {
        return None;
    }
    let params = &function.params;
    (logical_options_supported(params) && cumulative_frame(&params.window_frame)).then_some(params)
}

fn cumulative_frame(frame: &WindowFrame) -> bool {
    frame.units == WindowFrameUnits::Rows
        && matches!(&frame.start_bound, WindowFrameBound::Preceding(value) if value.is_null())
        && frame.end_bound == WindowFrameBound::CurrentRow
}

fn ascending_order<'a>(
    params: &'a WindowFunctionParams,
    projected: &Column,
) -> Option<(&'a Column, &'a Column)> {
    let [time, seq] = params.order_by.as_slice() else {
        return None;
    };
    let (Expr::Column(stamp), Expr::Column(sequence)) = (&time.expr, &seq.expr) else {
        return None;
    };
    (time.asc && seq.asc && projected == sequence).then_some((stamp, sequence))
}

impl Columns {
    fn resolve(
        schema: &DFSchema,
        params: &WindowFunctionParams,
        projected: &Column,
    ) -> Option<Self> {
        let ([Expr::Column(key)], [Expr::Column(value)]) =
            (params.partition_by.as_slice(), params.args.as_slice())
        else {
            return None;
        };
        let (stamp, sequence) = ascending_order(params, projected)?;
        Some(Self {
            key: schema.index_of_column(key).ok()?,
            time: schema.index_of_column(stamp).ok()?,
            sequence: schema.index_of_column(sequence).ok()?,
            value: schema.index_of_column(value).ok()?,
        })
    }
}

// Keep the last ordering key and the same entity IDs across Arrow batches.
// The borrowed keys are discarded once all blocks have been prepared.
#[derive(Default)]
struct Encoder<'a> {
    last: Option<(i64, u64)>,
    dictionary: HashMap<&'a str, u16, RandomState>,
}

impl<'a> Encoder<'a> {
    fn entity(&mut self, key: &'a str) -> Option<u16> {
        let next = u16::try_from(self.dictionary.len()).ok()?;
        let id = *self.dictionary.entry(key).or_insert(next);
        (usize::from(id) < MAX_ENTITIES).then_some(id)
    }

    fn encode(
        &mut self,
        times: &TimestampMicrosecondArray,
        sequence: &UInt64Array,
        keys: &'a StringArray,
        values: &Float64Array,
        stop: &CancellationToken,
    ) -> Option<Vec<u16>> {
        let mut entities = Vec::with_capacity(times.len());
        for row in 0..times.len() {
            let current = (times.value(row), sequence.value(row));
            if self.last.is_some_and(|prev| prev >= current)
                || !values.value(row).is_finite()
                || (row.is_multiple_of(4096) && stop.is_cancelled())
            {
                return None;
            }
            self.last = Some(current);
            entities.push(self.entity(keys.value(row))?);
        }
        Some(entities)
    }

    fn block(
        &mut self,
        batch: &'a RecordBatch,
        columns: Columns,
        stop: &CancellationToken,
    ) -> Option<Block> {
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
        if times.null_count() + sequence.null_count() + keys.null_count() + values.null_count() != 0
        {
            return None;
        }
        let entities = self.encode(times, sequence, keys, values, stop)?;
        Some(Block {
            sequence: sequence.clone(),
            values: values.clone(),
            entities,
        })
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
        let input = scan_input(scan, tables)?;
        let projected = projected_sequence(projection, window)?;
        let params = cumulative_average(window)?;
        let columns = Columns::resolve(&scan.projected_schema, params, projected)?;
        Some((columns, input))
    }

    pub(crate) fn try_new(
        columns: Columns,
        input: &Batch,
        stop: &CancellationToken,
    ) -> Option<Self> {
        let mut blocks = Vec::new();
        let mut encoder = Encoder::default();
        for batch in input.table_payload().ok()?.batches() {
            if batch.num_rows() != 0 {
                blocks.push(encoder.block(batch, columns, stop)?);
            }
        }
        Some(Self {
            blocks: blocks.into(),
            entities: encoder.dictionary.len(),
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
