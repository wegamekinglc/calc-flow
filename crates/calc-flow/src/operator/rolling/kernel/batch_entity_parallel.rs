//! Entity-partitioned parallel batch execution for general typed rolling kernels.
//!
//! Disjoint entities are partitioned across `std::thread::scope` lanes in
//! ascending original row order. Each lane updates its entities with the exact
//! serial [`super::update_typed_groups`] and [`super::append_typed_outputs`]
//! transitions, preserving bit-exact arithmetic and deterministic error
//! selection across every [`super::TypedGroupPlan`] variant.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Instant,
};

use datafusion::arrow::{
    array::{Array, ArrayRef, PrimitiveArray, StringArray, StringBuilder},
    buffer::{BooleanBuffer, MutableBuffer, NullBuffer, ScalarBuffer},
    compute::interleave,
    datatypes::{
        ArrowPrimitiveType, DataType, Date32Type, Date64Type, DurationMicrosecondType, Float32Type,
        Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, Time64MicrosecondType, TimeUnit,
        TimestampMicrosecondType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
    },
};

use super::super::indicators::{Coordinate, numeric_error};
use super::{
    DerivedBuilder, RollingKernelPlan, TypedEntityState, TypedRowInputs, append_typed_outputs,
    internal_error, nanos, numeric_rows, operator_error, update_typed_groups,
};
use crate::{CalcFlowError, Result};

pub(super) const BATCH_ENTITY_PARALLEL_MIN_ROWS: usize = 16_384;
const CANCEL_CHECK_INTERVAL: usize = 4_096;

pub(super) struct ParallelFillOptions<'a> {
    pub(super) workers: usize,
    pub(super) indicator_ordered_errors: bool,
    pub(super) cancel: Option<&'a (dyn Fn() -> Result<()> + Sync)>,
}

pub(super) struct ParallelFillOutput {
    pub(super) columns: Vec<ArrayRef>,
    pub(super) kernel_ns: u64,
    pub(super) output_build_ns: u64,
}

struct LanePartition {
    lanes: usize,
    entity_lane: Vec<usize>,
    entity_local: Vec<usize>,
    lane_entities: Vec<Vec<usize>>,
    lane_rows: Vec<Vec<u32>>,
}

struct LaneWork<'a> {
    rows: &'a [u32],
    states: Vec<Arc<TypedEntityState>>,
}

enum LaneOutcome {
    Complete {
        states: Vec<Arc<TypedEntityState>>,
        columns: Vec<ArrayRef>,
    },
    RowError(usize, CalcFlowError),
    Cancelled(CalcFlowError),
}

struct SharedStop<'a> {
    earliest_error: AtomicUsize,
    cancelled: AtomicBool,
    cancel_fn: Option<&'a (dyn Fn() -> Result<()> + Sync)>,
}

impl SharedStop<'_> {
    fn check_stop(&self, row_index: usize, local_step: usize) -> std::result::Result<(), StopKind> {
        if self.cancelled.load(Ordering::Relaxed) {
            return Err(StopKind::OtherCancelled);
        }
        if row_index >= self.earliest_error.load(Ordering::Relaxed) {
            return Err(StopKind::EarlierError);
        }
        if local_step.is_multiple_of(CANCEL_CHECK_INTERVAL)
            && let Some(check) = self.cancel_fn
            && let Err(err) = check()
        {
            self.cancelled.store(true, Ordering::Relaxed);
            return Err(StopKind::Cancelled(err));
        }
        Ok(())
    }

    fn record_row_error(&self, row_index: usize) {
        self.earliest_error.fetch_min(row_index, Ordering::Relaxed);
    }
}

enum StopKind {
    Cancelled(CalcFlowError),
    OtherCancelled,
    EarlierError,
}

pub(super) fn should_run_parallel(workers: usize, row_count: usize, entity_count: usize) -> bool {
    workers >= 2
        && row_count >= BATCH_ENTITY_PARALLEL_MIN_ROWS
        && entity_count >= 2
        && u32::try_from(row_count).is_ok()
}

pub(super) fn fill_parallel(
    plan: &RollingKernelPlan,
    inputs: TypedRowInputs<'_>,
    states: &mut Vec<Arc<TypedEntityState>>,
    node_id: &str,
    options: &ParallelFillOptions<'_>,
) -> Result<ParallelFillOutput> {
    numeric_rows::prepare_typed_entities(plan.shared_rows, states, inputs.entity_ids, None);
    let num_entities = states.len();
    let partition = partition_entities(inputs.entity_ids, num_entities, options.workers);
    let work_items = take_lane_work(&partition, states);
    let kernel_start = Instant::now();
    let outcomes = run_lanes(plan, inputs, &partition, work_items, node_id, options);
    let kernel_ns = nanos(kernel_start.elapsed());

    let output_start = Instant::now();
    let lane_columns =
        collect_lane_results(outcomes, &partition.lane_entities, num_entities, states)?;
    let columns = reassemble_columns(
        plan,
        lane_columns,
        &partition,
        inputs.entity_ids,
        options.workers,
    )?;
    let output_build_ns = nanos(output_start.elapsed());
    Ok(ParallelFillOutput {
        columns,
        kernel_ns,
        output_build_ns,
    })
}

fn partition_entities(entity_ids: &[usize], num_entities: usize, workers: usize) -> LanePartition {
    let lanes = workers.min(num_entities).max(1);
    let mut counts = vec![0usize; num_entities];
    for &eid in entity_ids {
        counts[eid] += 1;
    }
    let mut order: Vec<usize> = (0..num_entities).collect();
    order.sort_unstable_by(|&a, &b| counts[b].cmp(&counts[a]).then_with(|| a.cmp(&b)));

    let mut lane_loads = vec![0usize; lanes];
    let mut entity_lane = vec![0usize; num_entities];
    let mut entity_local = vec![0usize; num_entities];
    let mut lane_entities: Vec<Vec<usize>> = (0..lanes).map(|_| Vec::new()).collect();
    for eid in order {
        let best = lane_loads
            .iter()
            .enumerate()
            .min_by_key(|&(_, load)| *load)
            .map_or(0, |(idx, _)| idx);
        entity_lane[eid] = best;
        entity_local[eid] = lane_entities[best].len();
        lane_entities[best].push(eid);
        lane_loads[best] += counts[eid];
    }

    let mut lane_rows: Vec<Vec<u32>> = lane_loads.iter().map(|&c| Vec::with_capacity(c)).collect();
    for (row_idx, &eid) in entity_ids.iter().enumerate() {
        lane_rows[entity_lane[eid]].push(u32::try_from(row_idx).expect("row index fits u32"));
    }
    LanePartition {
        lanes,
        entity_lane,
        entity_local,
        lane_entities,
        lane_rows,
    }
}

fn take_lane_work<'a>(
    partition: &'a LanePartition,
    states: &mut Vec<Arc<TypedEntityState>>,
) -> Vec<LaneWork<'a>> {
    let mut slots: Vec<Option<Arc<TypedEntityState>>> =
        std::mem::take(states).into_iter().map(Some).collect();
    partition
        .lane_entities
        .iter()
        .zip(&partition.lane_rows)
        .map(|(entities, rows)| {
            let lane_states = entities
                .iter()
                .map(|&eid| slots[eid].take().expect("entity assigned to one lane"))
                .collect();
            LaneWork {
                rows: rows.as_slice(),
                states: lane_states,
            }
        })
        .collect()
}

fn run_lanes(
    plan: &RollingKernelPlan,
    inputs: TypedRowInputs<'_>,
    partition: &LanePartition,
    work_items: Vec<LaneWork<'_>>,
    node_id: &str,
    options: &ParallelFillOptions<'_>,
) -> Vec<LaneOutcome> {
    let stop = SharedStop {
        earliest_error: AtomicUsize::new(usize::MAX),
        cancelled: AtomicBool::new(false),
        cancel_fn: options.cancel,
    };
    let entity_local = &partition.entity_local;
    std::thread::scope(|scope| {
        let handles: Vec<_> = work_items
            .into_iter()
            .map(|work| {
                let stop_ref = &stop;
                scope.spawn(move || {
                    execute_one_lane(
                        plan,
                        inputs,
                        entity_local,
                        work,
                        node_id,
                        options.indicator_ordered_errors,
                        stop_ref,
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    LaneOutcome::RowError(
                        0,
                        internal_error("batch entity-parallel rolling worker panicked"),
                    )
                })
            })
            .collect()
    })
}

fn execute_one_lane(
    plan: &RollingKernelPlan,
    inputs: TypedRowInputs<'_>,
    entity_local: &[usize],
    mut work: LaneWork<'_>,
    node_id: &str,
    indicator_ordered_errors: bool,
    stop: &SharedStop<'_>,
) -> LaneOutcome {
    let mut builders = match init_lane_builders(plan, work.rows.len(), inputs.columns) {
        Ok(b) => b,
        Err(err) => {
            stop.record_row_error(0);
            return LaneOutcome::RowError(0, err);
        }
    };
    let has_decay = plan.decay_pool.is_some();
    for (step, &row_u32) in work.rows.iter().enumerate() {
        let row_index = row_u32 as usize;
        if let Err(kind) = stop.check_stop(row_index, step) {
            return match kind {
                StopKind::Cancelled(err) => LaneOutcome::Cancelled(err),
                StopKind::OtherCancelled | StopKind::EarlierError => LaneOutcome::Complete {
                    states: work.states,
                    columns: Vec::new(),
                },
            };
        }
        let local_id = entity_local[inputs.entity_ids[row_index]];
        let entity = Arc::make_mut(&mut work.states[local_id]);
        let row_ctx = StepRowCtx {
            plan,
            inputs,
            node_id,
            has_decay,
            indicator_ordered_errors,
        };
        if let Err(err) = step_lane_row(&row_ctx, entity, &mut builders, row_index) {
            stop.record_row_error(row_index);
            return LaneOutcome::RowError(row_index, err);
        }
    }
    finish_lane_builders(builders, work.states, stop)
}

fn init_lane_builders(
    plan: &RollingKernelPlan,
    row_count: usize,
    columns: &[super::TypedGroupInput],
) -> Result<Vec<DerivedBuilder>> {
    plan.outputs
        .iter()
        .map(|output| DerivedBuilder::new_with_inputs(*output, row_count, columns))
        .collect()
}

fn finish_lane_builders(
    builders: Vec<DerivedBuilder>,
    states: Vec<Arc<TypedEntityState>>,
    stop: &SharedStop<'_>,
) -> LaneOutcome {
    let mut columns = Vec::with_capacity(builders.len());
    for builder in builders {
        match builder.finish() {
            Ok(col) => columns.push(col),
            Err(err) => {
                stop.record_row_error(0);
                return LaneOutcome::RowError(0, err);
            }
        }
    }
    LaneOutcome::Complete { states, columns }
}

struct StepRowCtx<'a> {
    plan: &'a RollingKernelPlan,
    inputs: TypedRowInputs<'a>,
    node_id: &'a str,
    has_decay: bool,
    indicator_ordered_errors: bool,
}

fn step_lane_row(
    ctx: &StepRowCtx<'_>,
    entity: &mut TypedEntityState,
    builders: &mut [DerivedBuilder],
    row_index: usize,
) -> Result<()> {
    entity.transition_count = entity
        .transition_count
        .checked_add(1)
        .ok_or_else(|| operator_error(ctx.node_id, "rolling entity transition count overflowed"))?;
    let update_res = update_typed_groups(
        ctx.inputs.columns,
        ctx.inputs.event_times.value(row_index),
        entity,
        row_index,
        ctx.plan.nan_as_value,
        ctx.node_id,
    );
    if let Err(err) = update_res {
        return Err(map_update_error(
            err,
            ctx.node_id,
            entity.transition_count - 1,
            ctx.indicator_ordered_errors,
        ));
    }
    if ctx.has_decay {
        append_typed_outputs::<true>(
            &ctx.plan.outputs,
            builders,
            entity,
            ctx.inputs.columns,
            row_index,
            ctx.node_id,
        )
    } else {
        append_typed_outputs::<false>(
            &ctx.plan.outputs,
            builders,
            entity,
            ctx.inputs.columns,
            row_index,
            ctx.node_id,
        )
    }
}

fn map_update_error(
    err: CalcFlowError,
    node_id: &str,
    ordered_position: u64,
    indicator_ordered_errors: bool,
) -> CalcFlowError {
    if indicator_ordered_errors {
        numeric_error(err, node_id, Coordinate::OrderedPosition(ordered_position))
    } else {
        err
    }
}

fn record_lane_outcome(
    outcome: LaneOutcome,
    entities: &[usize],
    cancelled: &mut Option<CalcFlowError>,
    earliest: &mut Option<(usize, CalcFlowError)>,
    restored: &mut [Option<Arc<TypedEntityState>>],
    lane_columns: &mut Vec<Vec<ArrayRef>>,
) {
    match outcome {
        LaneOutcome::Cancelled(err) => {
            if cancelled.is_none() {
                *cancelled = Some(err);
            }
        }
        LaneOutcome::RowError(row, err) => {
            if earliest.as_ref().is_none_or(|(best, _)| row < *best) {
                *earliest = Some((row, err));
            }
        }
        LaneOutcome::Complete {
            states: lane_states,
            columns,
        } => {
            for (&eid, state) in entities.iter().zip(lane_states) {
                restored[eid] = Some(state);
            }
            lane_columns.push(columns);
        }
    }
}

fn collect_lane_results(
    outcomes: Vec<LaneOutcome>,
    lane_entities: &[Vec<usize>],
    num_entities: usize,
    states: &mut Vec<Arc<TypedEntityState>>,
) -> Result<Vec<Vec<ArrayRef>>> {
    let mut cancelled = None;
    let mut earliest = None;
    let mut lane_columns = Vec::with_capacity(outcomes.len());
    let mut restored: Vec<Option<Arc<TypedEntityState>>> = vec![None; num_entities];
    for (outcome, entities) in outcomes.into_iter().zip(lane_entities) {
        record_lane_outcome(
            outcome,
            entities,
            &mut cancelled,
            &mut earliest,
            &mut restored,
            &mut lane_columns,
        );
    }
    if let Some(err) = cancelled.or_else(|| earliest.map(|(_, e)| e)) {
        return Err(err);
    }
    *states = restored
        .into_iter()
        .map(|slot| slot.expect("every entity returned from its lane"))
        .collect();
    Ok(lane_columns)
}

fn transpose_lane_columns(
    mut lane_columns: Vec<Vec<ArrayRef>>,
    num_outputs: usize,
) -> Vec<Vec<ArrayRef>> {
    let lanes = lane_columns.len();
    let mut by_column: Vec<Vec<ArrayRef>> = (0..num_outputs)
        .map(|_| Vec::with_capacity(lanes))
        .collect();
    for cols in &mut lane_columns {
        for (col_idx, array) in cols.drain(..).enumerate() {
            by_column[col_idx].push(array);
        }
    }
    by_column
}

fn reassemble_columns(
    plan: &RollingKernelPlan,
    lane_columns: Vec<Vec<ArrayRef>>,
    partition: &LanePartition,
    entity_ids: &[usize],
    workers: usize,
) -> Result<Vec<ArrayRef>> {
    let num_outputs = plan.outputs.len();
    if num_outputs == 0 {
        return Ok(Vec::new());
    }
    let row_count = entity_ids.len();
    let by_column = transpose_lane_columns(lane_columns, num_outputs);
    if num_outputs >= 2 && workers >= 2 {
        return reassemble_columns_scoped(by_column, partition, entity_ids, row_count);
    }
    by_column
        .into_iter()
        .map(|per_lane| {
            let array = reassemble_one_column(&per_lane, partition, entity_ids, row_count);
            drop(per_lane);
            array
        })
        .collect()
}

fn reassemble_columns_scoped(
    by_column: Vec<Vec<ArrayRef>>,
    partition: &LanePartition,
    entity_ids: &[usize],
    row_count: usize,
) -> Result<Vec<ArrayRef>> {
    std::thread::scope(|scope| {
        let handles: Vec<_> = by_column
            .into_iter()
            .map(|per_lane| {
                scope.spawn(move || {
                    let array = reassemble_one_column(&per_lane, partition, entity_ids, row_count);
                    drop(per_lane);
                    array
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(internal_error(
                        "batch entity-parallel column assembly panicked",
                    ))
                })
            })
            .collect()
    })
}

fn reassemble_one_column(
    per_lane_owned: &[ArrayRef],
    partition: &LanePartition,
    entity_ids: &[usize],
    row_count: usize,
) -> Result<ArrayRef> {
    let per_lane: Vec<&ArrayRef> = per_lane_owned.iter().collect();
    let dtype = per_lane[0].data_type();
    if let Some(arr) = try_scatter_signed(&per_lane, &partition.lane_rows, row_count, dtype) {
        return Ok(arr);
    }
    if let Some(arr) = try_scatter_unsigned_float(&per_lane, &partition.lane_rows, row_count, dtype)
    {
        return Ok(arr);
    }
    if let Some(arr) = try_scatter_temporal(&per_lane, &partition.lane_rows, row_count, dtype) {
        return Ok(arr);
    }
    if matches!(dtype, DataType::Utf8) {
        return Ok(merge_utf8(
            &per_lane,
            &partition.entity_lane,
            entity_ids,
            partition.lanes,
        ));
    }
    merge_interleave(
        &per_lane,
        &partition.entity_lane,
        entity_ids,
        partition.lanes,
    )
}

fn try_scatter_signed(
    per_lane: &[&ArrayRef],
    lane_rows: &[Vec<u32>],
    row_count: usize,
    dtype: &DataType,
) -> Option<ArrayRef> {
    match dtype {
        DataType::Int8 => Some(scatter_prim::<Int8Type>(
            per_lane, lane_rows, row_count, dtype,
        )),
        DataType::Int16 => Some(scatter_prim::<Int16Type>(
            per_lane, lane_rows, row_count, dtype,
        )),
        DataType::Int32 => Some(scatter_prim::<Int32Type>(
            per_lane, lane_rows, row_count, dtype,
        )),
        DataType::Int64 => Some(scatter_prim::<Int64Type>(
            per_lane, lane_rows, row_count, dtype,
        )),
        _ => None,
    }
}

fn try_scatter_unsigned_float(
    per_lane: &[&ArrayRef],
    lane_rows: &[Vec<u32>],
    row_count: usize,
    dtype: &DataType,
) -> Option<ArrayRef> {
    match dtype {
        DataType::UInt8 => Some(scatter_prim::<UInt8Type>(
            per_lane, lane_rows, row_count, dtype,
        )),
        DataType::UInt16 => Some(scatter_prim::<UInt16Type>(
            per_lane, lane_rows, row_count, dtype,
        )),
        DataType::UInt32 => Some(scatter_prim::<UInt32Type>(
            per_lane, lane_rows, row_count, dtype,
        )),
        DataType::UInt64 => Some(scatter_prim::<UInt64Type>(
            per_lane, lane_rows, row_count, dtype,
        )),
        DataType::Float32 => Some(scatter_prim::<Float32Type>(
            per_lane, lane_rows, row_count, dtype,
        )),
        DataType::Float64 => Some(scatter_prim::<Float64Type>(
            per_lane, lane_rows, row_count, dtype,
        )),
        _ => None,
    }
}

fn try_scatter_temporal(
    per_lane: &[&ArrayRef],
    lane_rows: &[Vec<u32>],
    row_count: usize,
    dtype: &DataType,
) -> Option<ArrayRef> {
    match dtype {
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            Some(scatter_prim::<TimestampMicrosecondType>(
                per_lane, lane_rows, row_count, dtype,
            ))
        }
        DataType::Date32 => Some(scatter_prim::<Date32Type>(
            per_lane, lane_rows, row_count, dtype,
        )),
        DataType::Date64 => Some(scatter_prim::<Date64Type>(
            per_lane, lane_rows, row_count, dtype,
        )),
        DataType::Time64(TimeUnit::Microsecond) => Some(scatter_prim::<Time64MicrosecondType>(
            per_lane, lane_rows, row_count, dtype,
        )),
        DataType::Duration(TimeUnit::Microsecond) => Some(scatter_prim::<DurationMicrosecondType>(
            per_lane, lane_rows, row_count, dtype,
        )),
        _ => None,
    }
}

fn scatter_prim<T: ArrowPrimitiveType>(
    per_lane: &[&ArrayRef],
    lane_rows: &[Vec<u32>],
    row_count: usize,
    dtype: &DataType,
) -> ArrayRef {
    let any_nulls = per_lane.iter().any(|arr| arr.null_count() > 0);
    let mut values = vec![T::Native::default(); row_count];
    if !any_nulls {
        for (arr, rows) in per_lane.iter().zip(lane_rows) {
            let src = arr
                .as_any()
                .downcast_ref::<PrimitiveArray<T>>()
                .expect("matched primitive type")
                .values();
            for (&val, &orig) in src.iter().zip(rows) {
                values[orig as usize] = val;
            }
        }
        return Arc::new(
            PrimitiveArray::<T>::new(ScalarBuffer::from(values), None)
                .with_data_type(dtype.clone()),
        );
    }
    let mut valid = MutableBuffer::from_len_zeroed(row_count.div_ceil(8));
    let bits = valid.as_slice_mut();
    for (arr, rows) in per_lane.iter().zip(lane_rows) {
        let prim = arr
            .as_any()
            .downcast_ref::<PrimitiveArray<T>>()
            .expect("matched primitive type");
        scatter_prim_nullable(prim, rows, &mut values, bits);
    }
    let nulls = NullBuffer::new(BooleanBuffer::new(valid.into(), 0, row_count));
    Arc::new(
        PrimitiveArray::<T>::new(ScalarBuffer::from(values), Some(nulls))
            .with_data_type(dtype.clone()),
    )
}

fn scatter_prim_nullable<T: ArrowPrimitiveType>(
    prim: &PrimitiveArray<T>,
    rows: &[u32],
    values: &mut [T::Native],
    bits: &mut [u8],
) {
    let src = prim.values();
    if prim.null_count() == 0 {
        for (&val, &orig) in src.iter().zip(rows) {
            let idx = orig as usize;
            values[idx] = val;
            bits[idx / 8] |= 1 << (idx % 8);
        }
        return;
    }
    for (local, &orig) in rows.iter().enumerate() {
        if prim.is_valid(local) {
            let idx = orig as usize;
            values[idx] = src[local];
            bits[idx / 8] |= 1 << (idx % 8);
        }
    }
}

fn merge_utf8(
    per_lane: &[&ArrayRef],
    entity_lane: &[usize],
    entity_ids: &[usize],
    lanes: usize,
) -> ArrayRef {
    let arrays: Vec<&StringArray> = per_lane
        .iter()
        .map(|arr| {
            arr.as_any()
                .downcast_ref::<StringArray>()
                .expect("matched Utf8 array")
        })
        .collect();
    let total_bytes: usize = arrays.iter().map(|a| a.value_data().len()).sum();
    let mut builder = StringBuilder::with_capacity(entity_ids.len(), total_bytes);
    let mut cursors = vec![0usize; lanes];
    for &eid in entity_ids {
        let lane = entity_lane[eid];
        let pos = cursors[lane];
        cursors[lane] = pos + 1;
        let arr = arrays[lane];
        if arr.is_valid(pos) {
            builder.append_value(arr.value(pos));
        } else {
            builder.append_null();
        }
    }
    Arc::new(builder.finish())
}

fn merge_interleave(
    per_lane: &[&ArrayRef],
    entity_lane: &[usize],
    entity_ids: &[usize],
    lanes: usize,
) -> Result<ArrayRef> {
    let refs: Vec<&dyn Array> = per_lane.iter().map(AsRef::as_ref).collect();
    let mut cursors = vec![0usize; lanes];
    let mut indices = Vec::with_capacity(entity_ids.len());
    for &eid in entity_ids {
        let lane = entity_lane[eid];
        let pos = cursors[lane];
        cursors[lane] = pos + 1;
        indices.push((lane, pos));
    }
    interleave(&refs, &indices).map_err(|error| {
        internal_error(format!(
            "batch entity-parallel value interleave failed: {error}"
        ))
    })
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, sync::Arc};

    use datafusion::arrow::{
        array::{
            Array, ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray,
            TimestampMicrosecondArray, UInt64Array,
        },
        compute::concat_batches,
        datatypes::{DataType, Field, Schema, TimeUnit},
        record_batch::RecordBatch,
    };
    use serde_json::json;

    use crate::{
        Batch, BatchMetadata, BatchOperator, BatchOperatorContext, CalcFlowError,
        CancellationToken, JsonMap, RollingOperator, RollingSpec, RunContext,
    };

    fn assert_batches_bit_exact(actual: &Batch, expected: &Batch) {
        let at = actual.table_payload().unwrap();
        let et = expected.table_payload().unwrap();
        let a = concat_batches(at.schema(), at.batches()).unwrap();
        let e = concat_batches(et.schema(), et.batches()).unwrap();
        assert_eq!(a.schema(), e.schema());
        assert_eq!(a.num_rows(), e.num_rows());
        for c in 0..a.num_columns() {
            let ca = a.column(c);
            let ce = e.column(c);
            if let (Some(fa), Some(fe)) = (
                ca.as_any().downcast_ref::<Float64Array>(),
                ce.as_any().downcast_ref::<Float64Array>(),
            ) {
                for r in 0..a.num_rows() {
                    assert_eq!(fa.is_null(r), fe.is_null(r), "col={c} row={r}");
                    if !fa.is_null(r) {
                        assert_eq!(
                            fa.value(r).to_bits(),
                            fe.value(r).to_bits(),
                            "col={c} row={r} left={} right={}",
                            fa.value(r),
                            fe.value(r)
                        );
                    }
                }
            } else {
                assert_eq!(ca.as_ref(), ce.as_ref(), "col={c}");
            }
        }
    }

    async fn run_batch(op: &mut RollingOperator, input: Batch) -> crate::Result<Batch> {
        let run = RunContext::new(JsonMap::new(), None, CancellationToken::new()).unwrap();
        let out = op
            .process(
                &BTreeMap::from([("input".into(), input)]),
                &BatchOperatorContext { run: &run },
            )
            .await?;
        Ok(out["output"].clone())
    }

    fn build_all_families_record(schema: &Arc<Schema>, rows: usize) -> RecordBatch {
        let entities = ["E0", "E1", "E2", "E3", "E4", "E5"];
        let mut ts = Vec::with_capacity(rows);
        let mut ent = Vec::with_capacity(rows);
        let mut seq = Vec::with_capacity(rows);
        let mut price = Vec::with_capacity(rows);
        let mut vol = Vec::with_capacity(rows);
        let mut sqty = Vec::with_capacity(rows);
        let mut uqty = Vec::with_capacity(rows);
        let mut label = Vec::with_capacity(rows);
        let mut flag = Vec::with_capacity(rows);
        for i in 0..rows {
            // Irregular entity assignment forces non-periodic Tier 3 -> batch_entity_parallel.
            let e = entities[(i * 7 + (i / 13)) % entities.len()];
            ts.push(i64::try_from(i).unwrap());
            ent.push(e);
            seq.push(u64::try_from(i).unwrap());
            let p = match i % 29 {
                0 => None,
                1 => Some(f64::NAN),
                2 => Some(-0.0),
                _ => Some((f64::from(u32::try_from(i % 97).unwrap()) - 40.0) * 0.37),
            };
            price.push(p);
            vol.push((i % 23 != 0).then(|| f64::from(u32::try_from(i % 53).unwrap()) * 1.1));
            sqty.push((i % 19 != 0).then(|| i64::try_from(i % 41).unwrap() - 20));
            uqty.push((i % 17 != 0).then(|| u64::try_from(i % 31).unwrap()));
            label.push((i % 11 != 0).then(|| format!("lbl_{}", i % 13)));
            flag.push((i % 7 != 0).then_some(i % 2 == 0));
        }
        RecordBatch::try_new(
            Arc::clone(schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(ts).with_timezone("UTC")) as ArrayRef,
                Arc::new(StringArray::from(ent)),
                Arc::new(UInt64Array::from(seq)),
                Arc::new(Float64Array::from(price)),
                Arc::new(Float64Array::from(vol)),
                Arc::new(Int64Array::from(sqty)),
                Arc::new(UInt64Array::from(uqty)),
                Arc::new(StringArray::from(label)),
                Arc::new(BooleanArray::from(flag)),
            ],
        )
        .unwrap()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_batch_entity_parallel_all_families_duration_nulls_and_utf8_lag() {
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("entity", DataType::Utf8, false),
            Field::new("seq", DataType::UInt64, false),
            Field::new("price", DataType::Float64, true),
            Field::new("volume", DataType::Float64, true),
            Field::new("signed_qty", DataType::Int64, true),
            Field::new("u_qty", DataType::UInt64, true),
            Field::new("label", DataType::Utf8, true),
            Field::new("flag", DataType::Boolean, true),
        ]));
        let spec: RollingSpec = serde_json::from_value(json!({
            "configuration_version": 1,
            "state_layout_version": 2,
            "partition_by": ["entity"],
            "event_time": "ts",
            "sequence_by": ["seq"],
            "outputs": [
                {"kind": "mean", "primitive_version": 1, "input": "price", "output": "dur_mean", "frame": {"kind": "duration", "micros": 5}, "min_periods": 1},
                {"kind": "stddev", "primitive_version": 1, "input": "price", "output": "row_std", "frame": {"kind": "rows", "size": 8}, "min_periods": 2, "ddof": 1},
                {"kind": "sum", "primitive_version": 1, "input": "signed_qty", "output": "i_sum", "frame": {"kind": "rows", "size": 5}, "min_periods": 1},
                {"kind": "sum", "primitive_version": 1, "input": "u_qty", "output": "u_sum", "frame": {"kind": "rows", "size": 5}, "min_periods": 1},
                {"kind": "max", "primitive_version": 1, "input": "price", "output": "f_max", "frame": {"kind": "rows", "size": 6}, "min_periods": 1},
                {"kind": "count", "primitive_version": 1, "input": "label", "output": "l_cnt", "frame": {"kind": "rows", "size": 6}, "min_periods": 1},
                {"kind": "argmax", "primitive_version": 1, "input": "price", "output": "f_argmax", "frame": {"kind": "rows", "size": 6}, "min_periods": 1},
                {"kind": "correlation", "primitive_version": 1, "left": "price", "right": "volume", "output": "pv_corr", "frame": {"kind": "rows", "size": 8}, "min_periods": 2, "ddof": 1},
                {"kind": "ewma", "primitive_version": 1, "input": "price", "output": "f_ewma", "span": 4, "min_periods": 1},
                {"kind": "lag", "primitive_version": 1, "input": "label", "output": "l_lag", "periods": 2},
                {"kind": "lag", "primitive_version": 1, "input": "flag", "output": "b_lag", "periods": 1}
            ],
            "allowed_lateness_micros": 0,
            "late_policy": {"kind": "error", "scope": "envelope"},
            "value_policy": "stateful_numeric_v1"
        }))
        .unwrap();

        let rec = build_all_families_record(&schema, 18_000);
        let input = Batch::table(vec![rec.clone()], BatchMetadata::default()).unwrap();

        let mut op_par = RollingOperator::new("r", Arc::clone(&schema), spec.clone()).unwrap();
        let par_out = run_batch(&mut op_par, input).await.unwrap();

        // Serial oracle via single-worker open_and_fill_canonical.
        let op_ref = RollingOperator::new("r", schema, spec).unwrap();
        let serial_exec = op_ref
            .compiled
            .kernel_plan
            .open_and_fill_canonical(
                &rec,
                "r",
                &super::super::BatchFillOptions {
                    workers: 1,
                    indicator_ordered_errors: false,
                    cancel: None,
                },
            )
            .unwrap();
        let mut ref_cols = rec.columns().to_vec();
        ref_cols.extend(serial_exec.columns);
        let ref_rec = RecordBatch::try_new(
            Arc::clone(op_ref.output_ports[0].schema().unwrap()),
            ref_cols,
        )
        .unwrap();
        let ref_batch = Batch::table(vec![ref_rec], BatchMetadata::default()).unwrap();
        assert_batches_bit_exact(&par_out, &ref_batch);
    }

    fn build_int_key_pair(
        schema: &Arc<Schema>,
        entities: usize,
        ticks: usize,
        is_signed: bool,
    ) -> (RecordBatch, RecordBatch) {
        let total = entities * ticks;
        let mut ts_canon = Vec::with_capacity(total);
        let mut seq_canon = Vec::with_capacity(total);
        let mut price_canon = Vec::with_capacity(total);
        let mut signed_canon = Vec::with_capacity(total);
        let mut unsigned_canon = Vec::with_capacity(total);
        for t in 0..ticks {
            for e in 0..entities {
                let row_seq = u64::try_from(t * entities + e).unwrap();
                ts_canon.push(i64::try_from(t).unwrap() * 1_000);
                seq_canon.push(row_seq);
                price_canon.push(f64::from(u32::try_from((t * 13 + e * 7) % 101).unwrap()) * 0.25);
                signed_canon.push(i64::try_from(e).unwrap() - 4);
                unsigned_canon.push(u64::try_from(e).unwrap() + 100);
            }
        }
        let mut ts_es = Vec::with_capacity(total);
        let mut seq_es = Vec::with_capacity(total);
        let mut price_es = Vec::with_capacity(total);
        let mut signed_es = Vec::with_capacity(total);
        let mut unsigned_es = Vec::with_capacity(total);
        for e in (0..entities).rev() {
            for t in 0..ticks {
                let row_seq = u64::try_from(t * entities + e).unwrap();
                ts_es.push(i64::try_from(t).unwrap() * 1_000);
                seq_es.push(row_seq);
                price_es.push(f64::from(u32::try_from((t * 13 + e * 7) % 101).unwrap()) * 0.25);
                signed_es.push(i64::try_from(e).unwrap() - 4);
                unsigned_es.push(u64::try_from(e).unwrap() + 100);
            }
        }
        let ent_c: ArrayRef = if is_signed {
            Arc::new(Int64Array::from(signed_canon))
        } else {
            Arc::new(UInt64Array::from(unsigned_canon))
        };
        let ent_es: ArrayRef = if is_signed {
            Arc::new(Int64Array::from(signed_es))
        } else {
            Arc::new(UInt64Array::from(unsigned_es))
        };
        let rec_c = RecordBatch::try_new(
            Arc::clone(schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(ts_canon).with_timezone("UTC")),
                ent_c,
                Arc::new(UInt64Array::from(seq_canon)),
                Arc::new(Float64Array::from(price_canon)),
            ],
        )
        .unwrap();
        let rec_es = RecordBatch::try_new(
            Arc::clone(schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(ts_es).with_timezone("UTC")),
                ent_es,
                Arc::new(UInt64Array::from(seq_es)),
                Arc::new(Float64Array::from(price_es)),
            ],
        )
        .unwrap();
        (rec_c, rec_es)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_direct_int64_and_uint64_entity_keys_periodic_and_entity_sorted() {
        for (entity_type, is_signed) in [(DataType::Int64, true), (DataType::UInt64, false)] {
            let schema = Arc::new(Schema::new(vec![
                Field::new(
                    "ts",
                    DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                    false,
                ),
                Field::new("entity", entity_type, false),
                Field::new("seq", DataType::UInt64, false),
                Field::new("price", DataType::Float64, false),
            ]));
            let spec: RollingSpec = serde_json::from_value(json!({
                "configuration_version": 1,
                "state_layout_version": 2,
                "partition_by": ["entity"],
                "event_time": "ts",
                "sequence_by": ["seq"],
                "outputs": [
                    {"kind": "mean", "primitive_version": 1, "input": "price", "output": "sma10", "frame": {"kind": "rows", "size": 10}, "min_periods": 2},
                    {"kind": "ewma", "primitive_version": 1, "input": "price", "output": "ewma", "span": 6, "min_periods": 1},
                    {"kind": "rank", "primitive_version": 1, "input": "price", "output": "rk", "frame": {"kind": "rows", "size": 8}, "min_periods": 1}
                ],
                "allowed_lateness_micros": 0,
                "late_policy": {"kind": "error", "scope": "envelope"},
                "value_policy": "stateful_numeric_v1"
            }))
            .unwrap();

            let (rec_c, rec_es) = build_int_key_pair(&schema, 8, 2_500, is_signed);
            let mut op1 = RollingOperator::new("r", Arc::clone(&schema), spec.clone()).unwrap();
            let mut op2 = RollingOperator::new("r", Arc::clone(&schema), spec).unwrap();
            let out_periodic = run_batch(
                &mut op1,
                Batch::table(vec![rec_c], BatchMetadata::default()).unwrap(),
            )
            .await
            .unwrap();
            let out_entity_sorted = run_batch(
                &mut op2,
                Batch::table(vec![rec_es], BatchMetadata::default()).unwrap(),
            )
            .await
            .unwrap();
            assert_batches_bit_exact(&out_entity_sorted, &out_periodic);

            // Verify duplicate identity rejection on unsorted input.
            let dup_rec = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(TimestampMicrosecondArray::from(vec![20, 10, 20]).with_timezone("UTC"))
                        as ArrayRef,
                    if is_signed {
                        Arc::new(Int64Array::from(vec![1, 1, 1])) as ArrayRef
                    } else {
                        Arc::new(UInt64Array::from(vec![1, 1, 1])) as ArrayRef
                    },
                    Arc::new(UInt64Array::from(vec![2, 1, 2])),
                    Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0])),
                ],
            )
            .unwrap();
            let err = run_batch(
                &mut op1,
                Batch::table(vec![dup_rec], BatchMetadata::default()).unwrap(),
            )
            .await
            .unwrap_err();
            assert!(
                matches!(err, CalcFlowError::Operator { ref message, .. } if message.contains("duplicate row identity at event_time_micros=20")),
                "unexpected error: {err:?}"
            );
        }
    }

    fn build_indicator_test_record(schema: &Arc<Schema>, rows: usize) -> RecordBatch {
        let entities = ["A", "B", "C", "D"];
        let mut ts = Vec::with_capacity(rows);
        let mut ent = Vec::with_capacity(rows);
        let mut seq = Vec::with_capacity(rows);
        let mut high = Vec::with_capacity(rows);
        let mut low = Vec::with_capacity(rows);
        let mut close = Vec::with_capacity(rows);
        for (e, &name) in entities.iter().enumerate().rev() {
            for t in 0..(rows / entities.len()) {
                let idx = t * entities.len() + e;
                ts.push(i64::try_from(idx).unwrap());
                ent.push(name);
                seq.push(u64::try_from(idx).unwrap());
                if t % 50 == 17 {
                    high.push(None);
                    low.push(None);
                    close.push(None);
                } else {
                    let base = 100.0 + f64::from(u32::try_from((t * 11 + e * 5) % 40).unwrap());
                    low.push(Some(base - 1.5));
                    high.push(Some(base + 2.0));
                    close.push(Some(base + 0.5));
                }
            }
        }
        let tags = datafusion::arrow::array::new_null_array(schema.field(6).data_type(), rows);
        RecordBatch::try_new(
            Arc::clone(schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(ts).with_timezone("UTC")) as ArrayRef,
                Arc::new(StringArray::from(ent)),
                Arc::new(UInt64Array::from(seq)),
                Arc::new(Float64Array::from(high)),
                Arc::new(Float64Array::from(low)),
                Arc::new(Float64Array::from(close)),
                tags,
            ],
        )
        .unwrap()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_non_periodic_indicators_parallel_and_error_coordinates() {
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("entity", DataType::Utf8, false),
            Field::new("seq", DataType::UInt64, false),
            Field::new("high", DataType::Float64, true),
            Field::new("low", DataType::Float64, true),
            Field::new("close", DataType::Float64, true),
            // Non-flat extra column forces indicator_resources (Work::run_checked)!
            Field::new(
                "tags",
                DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
                true,
            ),
        ]));
        let spec: RollingSpec = serde_json::from_value(json!({
            "configuration_version": 1,
            "state_layout_version": 6,
            "partition_by": ["entity"],
            "event_time": "ts",
            "sequence_by": ["seq"],
            "outputs": [
                {"kind": "rsi", "primitive_version": 1, "input": "close", "output": "rsi", "period": 4},
                {"kind": "atr", "primitive_version": 1, "high": "high", "low": "low", "close": "close", "output": "atr", "period": 4},
                {"kind": "macd_component", "primitive_version": 1, "input": "close", "output": "macd_line", "fast_span": 3, "slow_span": 6, "signal_span": 3, "component": "line", "min_periods": 6}
            ],
            "allowed_lateness_micros": 0,
            "late_policy": {"kind": "error", "scope": "envelope"},
            "value_policy": "stateful_numeric_v1"
        }))
        .unwrap();

        let rows = 17_000_usize;
        let rec = build_indicator_test_record(&schema, rows);
        let mut op = RollingOperator::new("ind", Arc::clone(&schema), spec).unwrap();
        assert!(op.indicator_resources.is_some());
        let actual = run_batch(
            &mut op,
            Batch::table(vec![rec], BatchMetadata::default()).unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(actual.num_rows(), rows);

        // Verify exact Coordinate::OrderedPosition error parity when recurrence overflows.
        let overflow_tags =
            datafusion::arrow::array::new_null_array(schema.field(6).data_type(), 2);
        let overflow_rec = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(vec![2, 1]).with_timezone("UTC"))
                    as ArrayRef,
                Arc::new(StringArray::from(vec!["A", "A"])),
                Arc::new(UInt64Array::from(vec![2, 1])),
                Arc::new(Float64Array::from(vec![1.0, 1.0])),
                Arc::new(Float64Array::from(vec![-1.0, -1.0])),
                Arc::new(Float64Array::from(vec![-f64::MAX, f64::MAX])),
                overflow_tags,
            ],
        )
        .unwrap();
        let err = run_batch(
            &mut op,
            Batch::table(vec![overflow_rec], BatchMetadata::default()).unwrap(),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, CalcFlowError::Operator { ref message, .. } if message.contains("ordered position 1")),
            "expected ordered position 1 error, got: {err:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_batch_entity_parallel_picks_smallest_row_error_deterministically() {
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("entity", DataType::Utf8, false),
            Field::new("seq", DataType::UInt64, false),
            Field::new("price", DataType::Float64, false),
        ]));
        let spec: RollingSpec = serde_json::from_value(json!({
            "configuration_version": 1,
            "state_layout_version": 5,
            "partition_by": ["entity"],
            "event_time": "ts",
            "sequence_by": ["seq"],
            "outputs": [
                {"kind": "rsi", "primitive_version": 1, "input": "price", "output": "rsi", "period": 1}
            ],
            "allowed_lateness_micros": 0,
            "late_policy": {"kind": "error", "scope": "envelope"},
            "value_policy": "stateful_numeric_v1"
        }))
        .unwrap();
        let rows = 16_400_usize;
        let entities = ["A", "B", "C", "D"];
        let mut ts = Vec::with_capacity(rows);
        let mut ent = Vec::with_capacity(rows);
        let mut seq = Vec::with_capacity(rows);
        let mut price = Vec::with_capacity(rows);
        for i in 0..rows {
            ts.push(i64::try_from(i).unwrap());
            ent.push(entities[i % 4]);
            seq.push(u64::try_from(i).unwrap());
            // Entity B overflows at row 5 (its 2nd row, ordered position 1).
            // Entity D overflows later at row 15 (its 4th row, ordered position 3).
            let val = match i {
                1 | 11 => f64::MAX,
                5 | 15 => -f64::MAX,
                _ => 10.0,
            };
            price.push(val);
        }
        let rec = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(ts).with_timezone("UTC")) as ArrayRef,
                Arc::new(StringArray::from(ent)),
                Arc::new(UInt64Array::from(seq)),
                Arc::new(Float64Array::from(price)),
            ],
        )
        .unwrap();
        let op = RollingOperator::new("r", schema, spec).unwrap();
        let err = op
            .compiled
            .kernel_plan
            .open_and_fill_canonical(
                &rec,
                "r",
                &super::super::BatchFillOptions {
                    workers: 4,
                    indicator_ordered_errors: true,
                    cancel: None,
                },
            )
            .unwrap_err();
        assert!(
            matches!(err, CalcFlowError::InvalidArgument { ref message, .. } if message.contains("ordered position 1")),
            "expected earliest error at ordered position 1, got: {err:?}"
        );
    }
}
