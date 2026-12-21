//! Finite cumulative AVG over a proven global (time, sequence) order.
//! Per-entity order follows from this stronger condition. Reject ties so the
//! general engine remains responsible for resolving unspecified peer order.

use std::{collections::BTreeMap, sync::Arc};

use datafusion::{
    arrow::{
        array::{Float64Array, UInt64Array},
        datatypes::SchemaRef,
        record_batch::RecordBatch,
    },
    common::{Column, DFSchema},
    logical_expr::{
        Expr, LogicalPlan, Projection, Window, WindowFrame, WindowFrameBound, WindowFrameUnits,
        expr::WindowFunctionParams,
    },
    physical_plan::{
        SendableRecordBatchStream, metrics::BaselineMetrics, stream::RecordBatchStreamAdapter,
    },
};
use futures::{StreamExt, stream};
use tokio_util::sync::CancellationToken;

use super::{
    AggregateKind, inspect_logical_aggregate, logical_options_supported, logical_window_function,
    ordered_keys::{
        EntityLayout, OrderedColumns, OutputCol, ParallelExactKind, PreparedInput, TILE_ROWS,
        chunk_lanes, prepare_ordered_input, scan_input, unalias,
    },
    ordered_periodic::{PeriodicOp, PeriodicPlan},
};
use crate::Batch;

#[derive(Debug)]
struct IndexedAvgBlock {
    sequence: UInt64Array,
    values: Float64Array,
    entities: Vec<u16>,
}

#[derive(Debug)]
enum AvgExec {
    Periodic(Arc<PeriodicPlan>),
    Indexed {
        blocks: Arc<[IndexedAvgBlock]>,
        entities: usize,
    },
}

#[derive(Debug)]
pub(crate) struct OrderedAvg {
    exec: AvgExec,
    lanes: usize,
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

fn resolve_columns(
    schema: &DFSchema,
    params: &WindowFunctionParams,
    projected: &Column,
) -> Option<OrderedColumns> {
    let ([Expr::Column(key)], [Expr::Column(value)]) =
        (params.partition_by.as_slice(), params.args.as_slice())
    else {
        return None;
    };
    let (stamp, sequence) = ascending_order(params, projected)?;
    Some(OrderedColumns {
        key: schema.index_of_column(key).ok()?,
        time: schema.index_of_column(stamp).ok()?,
        sequence: schema.index_of_column(sequence).ok()?,
        value: schema.index_of_column(value).ok()?,
    })
}

fn build_avg_exec(prepared: PreparedInput, partitions: usize) -> (AvgExec, usize) {
    match prepared.layout {
        EntityLayout::Periodic {
            width,
            exact_parallel,
            batch_prefix_sums,
        } => {
            let lanes = if exact_parallel && batch_prefix_sums.is_some() {
                chunk_lanes(prepared.batches.len(), prepared.total_rows, partitions)
            } else {
                1
            };
            let output_cols = Arc::from([
                OutputCol::Input(prepared.columns.sequence),
                OutputCol::Computed,
            ]);
            let plan = Arc::new(PeriodicPlan {
                batches: prepared.batches,
                value_col: prepared.columns.value,
                output_cols,
                width,
                op: PeriodicOp::Cumulative,
                lanes,
                offload: prepared.total_rows >= TILE_ROWS,
                batch_prefix_sums,
            });
            (AvgExec::Periodic(plan), lanes)
        }
        EntityLayout::Indexed { entities, blocks } => {
            let avg_blocks = prepared
                .batches
                .iter()
                .zip(blocks)
                .map(|(batch, entity_ids)| IndexedAvgBlock {
                    sequence: batch
                        .column(prepared.columns.sequence)
                        .as_any()
                        .downcast_ref::<UInt64Array>()
                        .expect("validated UInt64Array")
                        .clone(),
                    values: batch
                        .column(prepared.columns.value)
                        .as_any()
                        .downcast_ref::<Float64Array>()
                        .expect("validated Float64Array")
                        .clone(),
                    entities: entity_ids,
                })
                .collect::<Vec<_>>();
            (
                AvgExec::Indexed {
                    blocks: avg_blocks.into(),
                    entities,
                },
                1,
            )
        }
    }
}

fn execute_indexed(
    blocks: Arc<[IndexedAvgBlock]>,
    entities: usize,
    schema: SchemaRef,
    size: usize,
    metrics: BaselineMetrics,
) -> SendableRecordBatchStream {
    let mut states = vec![(0.0_f64, 0.0_f64); entities];
    let output = Arc::clone(&schema);
    let size = size.clamp(1, TILE_ROWS);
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
    let per_turn = (TILE_ROWS / size).max(1);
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

impl OrderedAvg {
    pub(crate) fn columns<'a>(
        logical: &LogicalPlan,
        tables: &'a BTreeMap<String, Batch>,
    ) -> Option<(OrderedColumns, &'a Batch)> {
        let LogicalPlan::Projection(projection) = logical else {
            return None;
        };
        let LogicalPlan::Window(window) = projection.input.as_ref() else {
            return None;
        };
        let LogicalPlan::TableScan(scan) = window.input.as_ref() else {
            return None;
        };
        let input = scan_input(scan, tables, 16)?;
        let projected = projected_sequence(projection, window)?;
        let params = cumulative_average(window)?;
        let columns = resolve_columns(&scan.projected_schema, params, projected)?;
        Some((columns, input))
    }

    pub(crate) fn try_new(
        columns: OrderedColumns,
        input: &Batch,
        partitions: usize,
        stop: &CancellationToken,
    ) -> Option<Self> {
        let prepared = prepare_ordered_input(
            input,
            columns,
            ParallelExactKind::Cumulative,
            partitions,
            stop,
        )?;
        let (exec, lanes) = build_avg_exec(prepared, partitions);
        Some(Self { exec, lanes })
    }

    pub(crate) fn parallelism(&self) -> usize {
        self.lanes
    }

    pub(crate) fn execute(
        &self,
        schema: SchemaRef,
        size: usize,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        match &self.exec {
            AvgExec::Periodic(plan) => plan.execute(schema, size, metrics),
            AvgExec::Indexed { blocks, entities } => {
                execute_indexed(Arc::clone(blocks), *entities, schema, size, metrics)
            }
        }
    }
}
