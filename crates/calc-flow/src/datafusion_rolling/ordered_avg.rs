//! Finite cumulative AVG over a proven global (time, sequence) order.
//! Per-entity order follows from this stronger condition. Reject ties so the
//! general engine remains responsible for resolving unspecified peer order.

use std::{collections::BTreeMap, sync::Arc};

use datafusion::{
    arrow::{
        array::{ArrayRef, Float64Array},
        datatypes::SchemaRef,
        record_batch::RecordBatch,
    },
    common::{Column, DFSchema, Result as DataFusionResult, runtime::SpawnedTask},
    logical_expr::{
        Expr, LogicalPlan, Projection, Window, WindowFrame, WindowFrameBound, WindowFrameUnits,
        expr::WindowFunctionParams,
    },
    physical_plan::{
        SendableRecordBatchStream, metrics::BaselineMetrics, stream::RecordBatchStreamAdapter,
    },
};
use futures::{StreamExt, stream};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use super::{
    AggregateKind, inspect_logical_aggregate, logical_options_supported, logical_window_function,
    ordered_keys::{
        EntityLayout, MultiOutputCol, OrderedColumns, ParallelExactKind, PreparedInput, TILE_ROWS,
        build_super_chunks, chunk_lanes, entity_lanes, prepare_ordered_input, scan_input, unalias,
    },
    ordered_periodic::PeriodicPlan,
    ordered_periodic_ops::{PeriodicExecMode, PeriodicOp, PeriodicWindowOp},
};
use crate::Batch;

#[derive(Debug)]
struct IndexedAvgBlock {
    sequence: ArrayRef,
    values: Float64Array,
    entities: Vec<u16>,
}

#[derive(Debug)]
struct IndexedAvgPlan {
    batches: Arc<[RecordBatch]>,
    blocks: Arc<[IndexedAvgBlock]>,
    entities: usize,
    lanes: usize,
}

#[derive(Debug)]
enum AvgExec {
    Periodic(Arc<PeriodicPlan>),
    Indexed(Arc<IndexedAvgPlan>),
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
            let (mode, lanes) = if exact_parallel && batch_prefix_sums.is_some() {
                (
                    PeriodicExecMode::ChunkParallel,
                    chunk_lanes(prepared.batches.len(), prepared.total_rows, partitions),
                )
            } else {
                let lanes = entity_lanes(width, prepared.total_rows, partitions);
                let mode = if lanes >= 2 {
                    PeriodicExecMode::EntityLanes
                } else {
                    PeriodicExecMode::Serial
                };
                (mode, lanes)
            };
            let output_cols = Arc::from([
                MultiOutputCol::Input(prepared.columns.sequence),
                MultiOutputCol::Computed(0),
            ]);
            let ops = Arc::from([PeriodicWindowOp {
                value_col: prepared.columns.value,
                op: PeriodicOp::Cumulative,
            }]);
            let plan = Arc::new(PeriodicPlan {
                mean_buffers: None,
                batches: prepared.batches,
                ops,
                output_cols,
                width,
                mode,
                lanes,
                offload: prepared.total_rows >= TILE_ROWS,
                batch_prefix_sums,
            });
            (AvgExec::Periodic(plan), lanes)
        }
        EntityLayout::Indexed { entities, blocks } => {
            let lanes = entity_lanes(entities, prepared.total_rows, partitions);
            let avg_blocks: Vec<IndexedAvgBlock> = prepared
                .batches
                .iter()
                .zip(blocks)
                .map(|(batch, entity_ids)| IndexedAvgBlock {
                    sequence: Arc::clone(batch.column(prepared.columns.sequence)),
                    values: batch
                        .column(prepared.columns.value)
                        .as_any()
                        .downcast_ref::<Float64Array>()
                        .expect("validated Float64Array")
                        .clone(),
                    entities: entity_ids,
                })
                .collect();
            let plan = Arc::new(IndexedAvgPlan {
                batches: prepared.batches,
                blocks: avg_blocks.into(),
                entities,
                lanes,
            });
            (AvgExec::Indexed(plan), lanes)
        }
    }
}

fn execute_indexed_serial(
    plan: Arc<IndexedAvgPlan>,
    schema: SchemaRef,
    size: usize,
    metrics: BaselineMetrics,
) -> SendableRecordBatchStream {
    let mut states = vec![(0.0_f64, 0.0_f64); plan.entities];
    let output = Arc::clone(&schema);
    let size = size.clamp(1, TILE_ROWS);
    let chunks: Vec<(usize, usize)> = (0..plan.blocks.len())
        .flat_map(|index| {
            (0..plan.blocks[index].entities.len())
                .step_by(size)
                .map(move |offset| (index, offset))
        })
        .collect();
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
            let block = &plan.blocks[index];
            let end = (start + size).min(block.entities.len());
            let means = Float64Array::from_iter_values((start..end).map(|i| {
                let (sum, count) = &mut states[usize::from(block.entities[i])];
                *sum += block.values.value(i);
                *count += 1.0;
                *sum / *count
            }));
            let sequence = block.sequence.slice(start, end - start);
            let record =
                RecordBatch::try_new(Arc::clone(&output), vec![sequence, Arc::new(means)])?;
            metrics.record_output(record.num_rows());
            timer.done();
            Ok(record)
        });
    Box::pin(RecordBatchStreamAdapter::new(schema, batches))
}

fn eval_indexed_lane_chunk(
    blocks: &[IndexedAvgBlock],
    lane: usize,
    lanes: usize,
    states: &mut [(f64, f64)],
    stop: &CancellationToken,
) -> Option<Vec<Vec<(u32, f64)>>> {
    let mut out = Vec::with_capacity(blocks.len());
    for block in blocks {
        if stop.is_cancelled() {
            return None;
        }
        let values = block.values.values();
        let mut pairs = Vec::with_capacity(block.entities.len() / lanes + 16);
        for (row, &eid) in block.entities.iter().enumerate() {
            let e = usize::from(eid);
            if e % lanes == lane {
                let (sum, count) = &mut states[e / lanes];
                *sum += values[row];
                *count += 1.0;
                pairs.push((
                    u32::try_from(row).expect("batch row fits u32"),
                    *sum / *count,
                ));
            }
        }
        out.push(pairs);
    }
    Some(out)
}

fn emit_indexed_parallel_batch(
    block: &IndexedAvgBlock,
    lane_pairs: &[&Vec<(u32, f64)>],
    size: usize,
    schema: &SchemaRef,
    tx: &mpsc::Sender<DataFusionResult<RecordBatch>>,
    metrics: &BaselineMetrics,
    stop: &CancellationToken,
) -> bool {
    let rows = block.entities.len();
    let mut merged = vec![0.0_f64; rows];
    for pairs in lane_pairs {
        for &(row, val) in *pairs {
            merged[row as usize] = val;
        }
    }
    let arr: ArrayRef = Arc::new(Float64Array::new(merged.into(), None));
    for start in (0..rows).step_by(size) {
        if stop.is_cancelled() {
            return false;
        }
        let len = size.min(rows - start);
        let record = match RecordBatch::try_new(
            Arc::clone(schema),
            vec![block.sequence.slice(start, len), arr.slice(start, len)],
        ) {
            Ok(r) => r,
            Err(err) => {
                let _ = tx.blocking_send(Err(err.into()));
                return false;
            }
        };
        if tx.blocking_send(Ok(record)).is_err() {
            return false;
        }
        metrics.record_output(len);
    }
    true
}

fn run_indexed_parallel_producer(
    plan: &IndexedAvgPlan,
    schema: &SchemaRef,
    size: usize,
    metrics: &BaselineMetrics,
    tx: &mpsc::Sender<DataFusionResult<RecordBatch>>,
    stop: &CancellationToken,
) {
    let timer = metrics.elapsed_compute().timer();
    let lanes = plan.lanes;
    let per_lane = plan.entities.div_ceil(lanes);
    let mut lane_states = vec![vec![(0.0_f64, 0.0_f64); per_lane]; lanes];
    for range in build_super_chunks(&plan.batches, 1) {
        if stop.is_cancelled() {
            break;
        }
        let slice = &plan.blocks[range];
        let results: Option<Vec<_>> = std::thread::scope(|scope| {
            let handles: Vec<_> = lane_states
                .iter_mut()
                .enumerate()
                .map(|(lane, st)| {
                    scope.spawn(move || eval_indexed_lane_chunk(slice, lane, lanes, st, stop))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().ok().flatten())
                .collect()
        });
        let Some(lane_chunks) = results else {
            break;
        };
        for (local, block) in slice.iter().enumerate() {
            let refs: Vec<&Vec<(u32, f64)>> = lane_chunks.iter().map(|c| &c[local]).collect();
            if !emit_indexed_parallel_batch(block, &refs, size, schema, tx, metrics, stop) {
                timer.done();
                return;
            }
        }
    }
    timer.done();
}

fn execute_indexed_parallel(
    plan: Arc<IndexedAvgPlan>,
    schema: SchemaRef,
    size: usize,
    metrics: BaselineMetrics,
) -> SendableRecordBatchStream {
    let size = size.clamp(1, TILE_ROWS);
    let (tx, rx) = mpsc::channel(32);
    let output = Arc::clone(&schema);
    let stop = CancellationToken::new();
    let worker_stop = stop.clone();
    let handle = SpawnedTask::spawn_blocking(move || {
        run_indexed_parallel_producer(&plan, &output, size, &metrics, &tx, &worker_stop);
    });
    let guard = Arc::new(stop.drop_guard());
    let stream = stream::unfold((rx, guard, handle), |(mut rx, guard, handle)| async move {
        rx.recv().await.map(|item| (item, (rx, guard, handle)))
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, stream))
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
            AvgExec::Indexed(plan) if plan.lanes >= 2 => {
                execute_indexed_parallel(Arc::clone(plan), schema, size, metrics)
            }
            AvgExec::Indexed(plan) => {
                execute_indexed_serial(Arc::clone(plan), schema, size, metrics)
            }
        }
    }
}
