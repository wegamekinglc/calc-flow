//! Zero-barrier periodic execution engine shared by `OrderedAvg` and
//! `OrderedRolling`. Exact-sum and order-only ops run chunk-parallel via
//! `.buffered(lanes)`; non-exact float ops and `STDDEV` run entity-lane
//! parallel with zero float reassociation.

use std::{ops::Range, sync::Arc};

use datafusion::{
    arrow::{
        array::{ArrayRef, BooleanBufferBuilder, Float64Array},
        buffer::NullBuffer,
        datatypes::SchemaRef,
        record_batch::RecordBatch,
    },
    common::{DataFusionError, Result as DataFusionResult, runtime::SpawnedTask},
    physical_plan::{
        SendableRecordBatchStream, metrics::BaselineMetrics, stream::RecordBatchStreamAdapter,
    },
};
use futures::{StreamExt, stream};
use smallvec::SmallVec;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use super::{
    ordered_keys::{
        MultiOutputCol, TILE_ROWS, build_super_chunks, project_multi_slice, split_ranges,
        tick_offsets,
    },
    ordered_periodic_ops::{OpLaneState, PeriodicExecMode, PeriodicWindowOp, batch_values},
};

#[derive(Debug)]
pub(crate) struct PeriodicPlan {
    pub(crate) batches: Arc<[RecordBatch]>,
    pub(crate) ops: Arc<[PeriodicWindowOp]>,
    pub(crate) output_cols: Arc<[MultiOutputCol]>,
    pub(crate) width: usize,
    pub(crate) mode: PeriodicExecMode,
    pub(crate) lanes: usize,
    pub(crate) offload: bool,
    pub(crate) batch_prefix_sums: Option<Arc<[Vec<f64>]>>,
}

fn slice_nulls(
    base_tick: usize,
    width: usize,
    min_periods: usize,
    start_row: usize,
    len: usize,
) -> Option<NullBuffer> {
    let null_ticks = min_periods.saturating_sub(1).saturating_sub(base_tick);
    let null_rows = null_ticks.saturating_mul(width);
    if start_row >= null_rows {
        return None;
    }
    let local_nulls = (null_rows - start_row).min(len);
    let mut builder = BooleanBufferBuilder::new(len);
    builder.append_n(local_nulls, false);
    builder.append_n(len - local_nulls, true);
    Some(NullBuffer::new(builder.finish()))
}

fn build_computed_arrays(
    plan: &PeriodicPlan,
    op_vals: impl IntoIterator<Item = Vec<f64>>,
    base_tick: usize,
    rows: usize,
) -> SmallVec<[ArrayRef; 1]> {
    plan.ops
        .iter()
        .zip(op_vals)
        .map(|(wop, vals)| {
            let nulls = slice_nulls(
                base_tick,
                plan.width,
                wop.op.effective_min_periods(),
                0,
                rows,
            );
            Arc::new(Float64Array::new(vals.into(), nulls)) as ArrayRef
        })
        .collect()
}

fn emit_batch_slices(
    plan: &PeriodicPlan,
    batch: &RecordBatch,
    op_vals: impl IntoIterator<Item = Vec<f64>>,
    base_tick: usize,
    size: usize,
    schema: &SchemaRef,
) -> DataFusionResult<Vec<RecordBatch>> {
    let rows = batch.num_rows();
    let computed = build_computed_arrays(plan, op_vals, base_tick, rows);
    let mut emitted = Vec::with_capacity(rows.div_ceil(size));
    for start in (0..rows).step_by(size) {
        let len = size.min(rows - start);
        emitted.push(project_multi_slice(
            batch,
            &plan.output_cols,
            &computed,
            start,
            len,
            schema,
        )?);
    }
    Ok(emitted)
}

fn make_op_states(plan: &PeriodicPlan, entities: Range<usize>) -> Vec<OpLaneState> {
    plan.ops
        .iter()
        .map(|wop| OpLaneState::new(wop.op, entities.clone(), plan.width))
        .collect()
}

fn eval_batch_all_ops(
    plan: &PeriodicPlan,
    states: &mut [OpLaneState],
    batch: &RecordBatch,
) -> impl Iterator<Item = Vec<f64>> {
    // Full-width results go straight into Arrow. Only split entity lanes
    // need to retain intermediate values until the other lanes finish.
    plan.ops.iter().zip(states).map(|(wop, state)| {
        let mut out = Vec::new();
        state.eval_batch(batch_values(batch, wop.value_col), &mut out);
        out
    })
}

fn run_parallel_chunk(
    plan: &PeriodicPlan,
    range: Range<usize>,
    base_tick: usize,
    size: usize,
    schema: &SchemaRef,
    metrics: &BaselineMetrics,
    stop: &CancellationToken,
) -> DataFusionResult<Vec<RecordBatch>> {
    let timer = metrics.elapsed_compute().timer();
    let mut states = make_op_states(plan, 0..plan.width);
    for (wop, state) in plan.ops.iter().zip(states.iter_mut()) {
        state.prime_for_batch(
            &plan.batches,
            wop.value_col,
            range.start,
            base_tick,
            plan.batch_prefix_sums.as_deref(),
        );
    }
    let mut out = Vec::new();
    let mut cur_tick = base_tick;
    for b_idx in range {
        if stop.is_cancelled() {
            return Err(DataFusionError::Execution(
                "ordered periodic window cancelled".into(),
            ));
        }
        let batch = &plan.batches[b_idx];
        let op_vals = eval_batch_all_ops(plan, &mut states, batch);
        out.extend(emit_batch_slices(
            plan, batch, op_vals, cur_tick, size, schema,
        )?);
        cur_tick += batch.num_rows() / plan.width;
    }
    let rows: usize = out.iter().map(RecordBatch::num_rows).sum();
    metrics.record_output(rows);
    timer.done();
    Ok(out)
}

fn run_serial_producer(
    plan: &PeriodicPlan,
    schema: &SchemaRef,
    size: usize,
    metrics: &BaselineMetrics,
    tx: &mpsc::Sender<DataFusionResult<RecordBatch>>,
    stop: &CancellationToken,
) {
    let timer = metrics.elapsed_compute().timer();
    let mut states = make_op_states(plan, 0..plan.width);
    let mut base_tick = 0_usize;
    for batch in plan.batches.iter() {
        if stop.is_cancelled() {
            break;
        }
        let op_vals = eval_batch_all_ops(plan, &mut states, batch);
        match emit_batch_slices(plan, batch, op_vals, base_tick, size, schema) {
            Ok(emitted) => {
                if !send_batches(emitted, tx, metrics, stop) {
                    break;
                }
            }
            Err(error) => {
                let _ = tx.blocking_send(Err(error));
                break;
            }
        }
        base_tick += batch.num_rows() / plan.width;
    }
    timer.done();
}

/// Evaluates one super-chunk of batches for one entity lane sequentially.
fn eval_lane_super_chunk(
    plan: &PeriodicPlan,
    states: &mut [OpLaneState],
    batches: &[RecordBatch],
    stop: &CancellationToken,
) -> Option<Vec<Vec<Vec<f64>>>> {
    let mut per_batch = Vec::with_capacity(batches.len());
    for batch in batches {
        if stop.is_cancelled() {
            return None;
        }
        per_batch.push(eval_batch_all_ops(plan, states, batch).collect());
    }
    Some(per_batch)
}

/// Stitches per-lane outputs for one batch back into full-width row order.
fn stitch_lane_batch(
    lane_outputs: &[&Vec<Vec<f64>>],
    ranges: &[Range<usize>],
    op_count: usize,
    rows: usize,
    width: usize,
) -> Vec<Vec<f64>> {
    let full_ticks = rows / width;
    let rem = rows % width;
    (0..op_count)
        .map(|op_idx| {
            let mut merged = vec![0.0_f64; rows];
            for (lane_idx, range) in ranges.iter().enumerate() {
                copy_lane_op_slice(
                    &mut merged,
                    &lane_outputs[lane_idx][op_idx],
                    range,
                    full_ticks,
                    rem,
                    width,
                );
            }
            merged
        })
        .collect()
}

fn copy_lane_op_slice(
    merged: &mut [f64],
    src: &[f64],
    range: &Range<usize>,
    full_ticks: usize,
    rem: usize,
    width: usize,
) {
    let lane_w = range.len();
    for tick in 0..full_ticks {
        let dst = tick * width + range.start;
        let off = tick * lane_w;
        merged[dst..dst + lane_w].copy_from_slice(&src[off..off + lane_w]);
    }
    let rem_in_lane = rem.saturating_sub(range.start).min(lane_w);
    if rem_in_lane > 0 {
        let dst = full_ticks * width + range.start;
        let off = full_ticks * lane_w;
        merged[dst..dst + rem_in_lane].copy_from_slice(&src[off..off + rem_in_lane]);
    }
}

fn stitch_batch_range(
    plan: &PeriodicPlan,
    lane_results: &[Vec<Vec<Vec<f64>>>],
    ranges: &[Range<usize>],
    offsets: &[usize],
    batch_range: Range<usize>,
    size: usize,
    schema: &SchemaRef,
) -> DataFusionResult<Vec<RecordBatch>> {
    let mut out = Vec::new();
    for b_idx in batch_range {
        let batch = &plan.batches[b_idx];
        let refs: Vec<&Vec<Vec<f64>>> = lane_results.iter().map(|r| &r[b_idx]).collect();
        let op_vals =
            stitch_lane_batch(&refs, ranges, plan.ops.len(), batch.num_rows(), plan.width);
        out.extend(emit_batch_slices(
            plan,
            batch,
            op_vals,
            offsets[b_idx],
            size,
            schema,
        )?);
    }
    Ok(out)
}

fn eval_entity_lanes_all(
    plan: &PeriodicPlan,
    schema: &SchemaRef,
    size: usize,
    stop: &CancellationToken,
) -> DataFusionResult<Vec<RecordBatch>> {
    let ranges = split_ranges(plan.width, plan.lanes);
    let mut lane_states: Vec<Vec<OpLaneState>> = ranges
        .iter()
        .map(|range| make_op_states(plan, range.clone()))
        .collect();
    let lane_results = run_lanes_super_chunk(plan, &mut lane_states, &plan.batches, stop)
        .ok_or_else(|| DataFusionError::Execution("ordered periodic window cancelled".into()))?;
    let offsets = tick_offsets(&plan.batches, plan.width);
    let stitch_lanes = plan.lanes.min(plan.batches.len()).max(1);
    if stitch_lanes <= 1 {
        return stitch_batch_range(
            plan,
            &lane_results,
            &ranges,
            &offsets,
            0..plan.batches.len(),
            size,
            schema,
        );
    }
    let batch_ranges = split_ranges(plan.batches.len(), stitch_lanes);
    let parts: Vec<DataFusionResult<Vec<RecordBatch>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = batch_ranges
            .into_iter()
            .map(|br| {
                let lane_ref = &lane_results;
                let range_ref = &ranges;
                let off_ref = &offsets;
                scope.spawn(move || {
                    stitch_batch_range(plan, lane_ref, range_ref, off_ref, br, size, schema)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(DataFusionError::Execution("stitch lane panicked".into()))
                })
            })
            .collect()
    });
    let mut out = Vec::new();
    for part in parts {
        out.extend(part?);
    }
    Ok(out)
}

fn run_lanes_super_chunk(
    plan: &PeriodicPlan,
    lane_states: &mut [Vec<OpLaneState>],
    slice: &[RecordBatch],
    stop: &CancellationToken,
) -> Option<Vec<Vec<Vec<Vec<f64>>>>> {
    std::thread::scope(|scope| {
        let handles: Vec<_> = lane_states
            .iter_mut()
            .map(|states| scope.spawn(move || eval_lane_super_chunk(plan, states, slice, stop)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().ok().flatten())
            .collect()
    })
}

fn send_batches(
    batches: Vec<RecordBatch>,
    sender: &mpsc::Sender<DataFusionResult<RecordBatch>>,
    metrics: &BaselineMetrics,
    stop: &CancellationToken,
) -> bool {
    for batch in batches {
        if stop.is_cancelled() {
            return false;
        }
        let rows = batch.num_rows();
        if sender.blocking_send(Ok(batch)).is_err() {
            return false;
        }
        metrics.record_output(rows);
    }
    true
}

impl PeriodicPlan {
    pub(crate) fn execute(
        self: &Arc<Self>,
        schema: SchemaRef,
        size: usize,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let size = size.clamp(1, TILE_ROWS);
        if !self.offload {
            return self.execute_inline(schema, size, metrics);
        }
        match self.mode {
            PeriodicExecMode::ChunkParallel if self.lanes >= 2 => {
                self.execute_parallel_chunks(schema, size, metrics)
            }
            PeriodicExecMode::EntityLanes if self.lanes >= 2 => {
                self.execute_entity_lanes(schema, size, metrics)
            }
            _ => self.execute_offload(schema, size, metrics),
        }
    }

    fn execute_entity_lanes(
        self: &Arc<Self>,
        schema: SchemaRef,
        size: usize,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let plan = Arc::clone(self);
        let output = Arc::clone(&schema);
        let stop = CancellationToken::new();
        let worker_stop = stop.clone();
        let fut = async move {
            let _guard = stop.drop_guard();
            SpawnedTask::spawn_blocking(move || {
                let timer = metrics.elapsed_compute().timer();
                let res = eval_entity_lanes_all(&plan, &output, size, &worker_stop)?;
                let rows: usize = res.iter().map(RecordBatch::num_rows).sum();
                metrics.record_output(rows);
                timer.done();
                Ok::<_, DataFusionError>(res)
            })
            .await
            .map_err(|error| DataFusionError::Execution(error.to_string()))?
        };
        let s = stream::once(fut).flat_map(|res| match res {
            Ok(batches) => stream::iter(batches.into_iter().map(Ok).collect::<Vec<_>>()),
            Err(err) => stream::iter(vec![Err(err)]),
        });
        Box::pin(RecordBatchStreamAdapter::new(schema, s))
    }

    fn execute_parallel_chunks(
        self: &Arc<Self>,
        schema: SchemaRef,
        size: usize,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let offsets = tick_offsets(&self.batches, self.width);
        let chunks: Vec<(Range<usize>, usize)> = build_super_chunks(&self.batches, self.lanes)
            .into_iter()
            .map(|range| {
                let base = offsets[range.start];
                (range, base)
            })
            .collect();
        let plan = Arc::clone(self);
        let output = Arc::clone(&schema);
        let metrics = Arc::new(metrics);
        let lanes = self.lanes;
        let stream = stream::iter(chunks)
            .map(move |(range, base_tick)| {
                let plan = Arc::clone(&plan);
                let output = Arc::clone(&output);
                let metrics = Arc::clone(&metrics);
                async move {
                    let stop = CancellationToken::new();
                    let _guard = stop.clone().drop_guard();
                    SpawnedTask::spawn_blocking(move || {
                        run_parallel_chunk(&plan, range, base_tick, size, &output, &metrics, &stop)
                    })
                    .await
                    .map_err(|error| DataFusionError::Execution(error.to_string()))?
                }
            })
            .buffered(lanes)
            .flat_map(|result| match result {
                Ok(batches) => stream::iter(batches.into_iter().map(Ok).collect::<Vec<_>>()),
                Err(error) => stream::iter(vec![Err(error)]),
            });
        Box::pin(RecordBatchStreamAdapter::new(schema, stream))
    }

    fn execute_offload(
        self: &Arc<Self>,
        schema: SchemaRef,
        size: usize,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let (tx, rx) = mpsc::channel(32);
        let plan = Arc::clone(self);
        let output = Arc::clone(&schema);
        let stop = CancellationToken::new();
        let worker_stop = stop.clone();
        let handle = SpawnedTask::spawn_blocking(move || {
            run_serial_producer(&plan, &output, size, &metrics, &tx, &worker_stop);
        });
        let guard = Arc::new(stop.drop_guard());
        let stream = stream::unfold((rx, guard, handle), |(mut rx, guard, handle)| async move {
            rx.recv().await.map(|item| (item, (rx, guard, handle)))
        });
        Box::pin(RecordBatchStreamAdapter::new(schema, stream))
    }

    fn execute_inline(
        self: &Arc<Self>,
        schema: SchemaRef,
        size: usize,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let plan = Arc::clone(self);
        let output = Arc::clone(&schema);
        let mut states = make_op_states(&plan, 0..plan.width);
        let mut base_tick = 0_usize;
        let batches = stream::iter(0..plan.batches.len())
            .then(move |idx| async move {
                if idx != 0 {
                    tokio::task::yield_now().await;
                }
                idx
            })
            .flat_map(move |idx| {
                let timer = metrics.elapsed_compute().timer();
                let batch = &plan.batches[idx];
                let op_vals = eval_batch_all_ops(&plan, &mut states, batch);
                let result = emit_batch_slices(&plan, batch, op_vals, base_tick, size, &output);
                base_tick += batch.num_rows() / plan.width;
                let items: Vec<DataFusionResult<RecordBatch>> = match result {
                    Ok(emitted) => {
                        let rows: usize = emitted.iter().map(RecordBatch::num_rows).sum();
                        metrics.record_output(rows);
                        emitted.into_iter().map(Ok).collect()
                    }
                    Err(error) => vec![Err(error)],
                };
                timer.done();
                stream::iter(items)
            });
        Box::pin(RecordBatchStreamAdapter::new(schema, batches))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ArrayRef, Float64Array, MultiOutputCol, PeriodicExecMode, PeriodicPlan, PeriodicWindowOp,
        RecordBatch, eval_batch_all_ops, make_op_states,
    };
    use crate::datafusion_rolling::ordered_periodic_ops::PeriodicOp;
    use std::sync::Arc;

    #[test]
    fn serial_mean_windows_allocate_only_the_result_values() {
        let prices = Float64Array::from_iter_values((0..20).map(f64::from));
        let batch = RecordBatch::try_from_iter([("price", Arc::new(prices) as ArrayRef)]).unwrap();
        for (op, tail) in [
            (PeriodicOp::Cumulative, [9.0, 10.0]),
            (
                PeriodicOp::Single {
                    window: 3,
                    min_periods: 3,
                },
                [15.0, 16.0],
            ),
            (
                PeriodicOp::Diff {
                    fast: 2,
                    slow: 3,
                    min_periods: 3,
                },
                [1.5, 1.5],
            ),
        ] {
            let plan = PeriodicPlan {
                batches: Arc::from([batch.clone()]),
                ops: Arc::from([PeriodicWindowOp { value_col: 0, op }]),
                output_cols: Arc::from([MultiOutputCol::Computed(0)]),
                width: 3,
                mode: PeriodicExecMode::Serial,
                lanes: 1,
                offload: false,
                batch_prefix_sums: None,
            };
            let mut states = make_op_states(&plan, 0..plan.width);
            let mut result = Vec::new();
            let allocations = allocation_counter::measure(|| {
                for column in eval_batch_all_ops(&plan, &mut states, &batch) {
                    result = column;
                }
            });
            assert_eq!(result.len(), batch.num_rows());
            assert_eq!(&result[18..], &tail);
            assert_eq!(allocations.count_total, 1, "{op:?}: {allocations:?}");
        }
    }
}
