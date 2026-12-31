//! Native finite rolling `ARGMAX`/`ARGMIN` age executor over a proven global
//! `(event_time, sequence)` order.
//!
//! Matches [`super::argmax::SqlExtremumAgeAccumulator`] semantics bit-for-bit
//! (`f64::total_cmp` strictly greater/less, oldest tie wins, `Float64` output)
//! using chunk-parallel tail-primed [`MonoDeque`] on periodic layouts and
//! entity-lane parallel execution on irregular indexed layouts.

use std::{collections::BTreeMap, ops::Range, sync::Arc};

use datafusion::{
    arrow::{
        array::{ArrayRef, Float64Array},
        datatypes::{DataType, SchemaRef},
        record_batch::RecordBatch,
    },
    common::{DataFusionError, Result as DataFusionResult, runtime::SpawnedTask},
    logical_expr::{Expr, LogicalPlan, WindowFrameBound, WindowFrameUnits},
    physical_plan::{
        SendableRecordBatchStream, metrics::BaselineMetrics, stream::RecordBatchStreamAdapter,
    },
};
use futures::{StreamExt, stream};
use tokio_util::sync::CancellationToken;

use super::{
    argmax::{SqlExtremum, match_logical_argmax},
    bounded_preceding_rows,
    ordered_keys::{
        EntityLayout, OrderedColumns, OutputCol, ParallelExactKind, PreparedInput, TILE_ROWS,
        chunk_lanes, collect_tail_slices, effective_emit_size, entity_lanes, prepare_ordered_input,
        project_slice, run_work_stealing, scan_input, split_ranges, tick_offsets, unalias,
        work_stealing_ranges,
    },
};
use crate::{Batch, operator::rolling::MonoDeque};

const MAX_ARG_WINDOW: usize = 4096;
const STRIP: usize = 8;
const FULL_STATE_BUDGET: usize = 65_536;
const FALLBACK_SUBCHUNK_BATCHES: usize = 4;

#[derive(Clone, Debug)]
pub(crate) struct ArgExtremaSpec {
    columns: OrderedColumns,
    output_cols: Arc<[OutputCol]>,
    window: usize,
    maximum: bool,
}

#[derive(Debug)]
struct PeriodicArgPlan {
    batches: Arc<[RecordBatch]>,
    value_col: usize,
    output_cols: Arc<[OutputCol]>,
    width: usize,
    window: usize,
    maximum: bool,
    lanes: usize,
    offload: bool,
}

#[derive(Debug)]
struct IndexedArgPlan {
    batches: Arc<[RecordBatch]>,
    blocks: Arc<[Vec<u16>]>,
    entities: usize,
    value_col: usize,
    output_cols: Arc<[OutputCol]>,
    window: usize,
    maximum: bool,
    lanes: usize,
}

#[derive(Debug)]
enum ArgExec {
    Periodic(Arc<PeriodicArgPlan>),
    Indexed(Arc<IndexedArgPlan>),
}

#[derive(Debug)]
pub(crate) struct OrderedArgExtrema {
    exec: ArgExec,
    lanes: usize,
}

fn batch_values(batch: &RecordBatch, col: usize) -> &[f64] {
    batch
        .column(col)
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("validated Float64Array")
        .values()
}

fn arg_order_cols(
    schema: &datafusion::common::DFSchema,
    params: &datafusion::logical_expr::expr::WindowFunctionParams,
) -> Option<(usize, usize)> {
    let [time, seq] = params.order_by.as_slice() else {
        return None;
    };
    let (Expr::Column(stamp), Expr::Column(sequence)) = (&time.expr, &seq.expr) else {
        return None;
    };
    if !time.asc || !seq.asc {
        return None;
    }
    Some((
        schema.index_of_column(stamp).ok()?,
        schema.index_of_column(sequence).ok()?,
    ))
}

fn arg_window_rows(params: &datafusion::logical_expr::expr::WindowFunctionParams) -> Option<usize> {
    if params.window_frame.units != WindowFrameUnits::Rows
        || !matches!(params.window_frame.end_bound, WindowFrameBound::CurrentRow)
    {
        return None;
    }
    let window = usize::try_from(bounded_preceding_rows(&params.window_frame.start_bound)?).ok()?;
    (1..=MAX_ARG_WINDOW).contains(&window).then_some(window)
}

fn resolve_arg_columns(
    schema: &datafusion::common::DFSchema,
    params: &datafusion::logical_expr::expr::WindowFunctionParams,
    input_col: &datafusion::common::Column,
) -> Option<(OrderedColumns, usize)> {
    let window = arg_window_rows(params)?;
    let [Expr::Column(key)] = params.partition_by.as_slice() else {
        return None;
    };
    let (time, sequence) = arg_order_cols(schema, params)?;
    Some((
        OrderedColumns {
            key: schema.index_of_column(key).ok()?,
            time,
            sequence,
            value: schema.index_of_column(input_col).ok()?,
        },
        window,
    ))
}

fn resolve_arg_projection(
    projection: &datafusion::logical_expr::Projection,
    scan_schema: &datafusion::common::DFSchema,
    output_index: usize,
) -> Option<Arc<[OutputCol]>> {
    if projection.schema.field(output_index).data_type() != &DataType::Float64 {
        return None;
    }
    let mut cols = Vec::with_capacity(projection.expr.len());
    for (idx, expr) in projection.expr.iter().enumerate() {
        if idx == output_index {
            cols.push(OutputCol::Computed);
            continue;
        }
        let Expr::Column(col) = unalias(expr) else {
            return None;
        };
        cols.push(OutputCol::Input(scan_schema.index_of_column(col).ok()?));
    }
    Some(cols.into())
}

impl OrderedArgExtrema {
    pub(crate) fn spec<'a>(
        logical: &LogicalPlan,
        tables: &'a BTreeMap<String, Batch>,
    ) -> Option<(ArgExtremaSpec, &'a Batch)> {
        let matched = match_logical_argmax(logical)?;
        let LogicalPlan::TableScan(scan) = matched.window.input.as_ref() else {
            return None;
        };
        let (columns, window) =
            resolve_arg_columns(&scan.projected_schema, &matched.parameters, &matched.input)?;
        let output_cols = resolve_arg_projection(
            matched.projection,
            &scan.projected_schema,
            matched.output_index,
        )?;
        let min_bytes = output_cols.len().saturating_mul(8).max(16);
        let input = scan_input(scan, tables, min_bytes)?;
        Some((
            ArgExtremaSpec {
                columns,
                output_cols,
                window,
                maximum: matched.extremum == SqlExtremum::Maximum,
            },
            input,
        ))
    }

    pub(crate) fn try_new(
        spec: ArgExtremaSpec,
        input: &Batch,
        partitions: usize,
        stop: &CancellationToken,
    ) -> Option<Self> {
        let prepared = prepare_ordered_input(
            input,
            spec.columns,
            ParallelExactKind::OrderOnly,
            partitions,
            stop,
        )?;
        let (exec, lanes) = build_arg_exec(prepared, spec, partitions);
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
            ArgExec::Periodic(plan) => plan.execute(schema, size, metrics),
            ArgExec::Indexed(plan) => plan.execute(schema, size, metrics),
        }
    }
}

fn build_arg_exec(
    prepared: PreparedInput,
    spec: ArgExtremaSpec,
    partitions: usize,
) -> (ArgExec, usize) {
    match prepared.layout {
        EntityLayout::Periodic { width, .. } => {
            let lanes = chunk_lanes(prepared.batches.len(), prepared.total_rows, partitions);
            let plan = Arc::new(PeriodicArgPlan {
                batches: prepared.batches,
                value_col: prepared.columns.value,
                output_cols: spec.output_cols,
                width,
                window: spec.window,
                maximum: spec.maximum,
                lanes,
                offload: prepared.total_rows >= TILE_ROWS,
            });
            (ArgExec::Periodic(plan), lanes)
        }
        EntityLayout::Indexed { entities, blocks } => {
            let lanes = entity_lanes(entities, prepared.total_rows, partitions);
            let plan = Arc::new(IndexedArgPlan {
                batches: prepared.batches,
                blocks: blocks.into(),
                entities,
                value_col: prepared.columns.value,
                output_cols: spec.output_cols,
                window: spec.window,
                maximum: spec.maximum,
                lanes,
            });
            (ArgExec::Indexed(plan), lanes)
        }
    }
}

fn prime_arg_strip(
    plan: &PeriodicArgPlan,
    tail: &[(usize, Range<usize>)],
    start_tick: usize,
    j0: usize,
    deques: &mut [MonoDeque],
) {
    let sw = deques.len();
    let mut tick = start_tick;
    for (b_idx, range) in tail {
        let vals = batch_values(&plan.batches[*b_idx], plan.value_col);
        for local in range.clone() {
            let slice = &vals[local * plan.width + j0..][..sw];
            for (dq, &v) in deques.iter_mut().zip(slice) {
                let _ = dq.push_arg_total_cmp(tick, v, plan.window, plan.maximum);
            }
            tick += 1;
        }
    }
}

fn eval_arg_batch_strip(
    vals: &[f64],
    out: &mut [f64],
    plan: &PeriodicArgPlan,
    j0: usize,
    base_tick: usize,
    deques: &mut [MonoDeque],
) -> usize {
    let sw = deques.len();
    let full_ticks = vals.len() / plan.width;
    for local in 0..full_ticks {
        let tick = base_tick + local;
        let off = local * plan.width + j0;
        for ((dq, &v), slot) in deques
            .iter_mut()
            .zip(&vals[off..off + sw])
            .zip(&mut out[off..off + sw])
        {
            *slot = dq.push_arg_total_cmp(tick, v, plan.window, plan.maximum);
        }
    }
    let rem = vals.len() % plan.width;
    let take = rem.saturating_sub(j0).min(sw);
    if take > 0 {
        let off = full_ticks * plan.width + j0;
        let tick = base_tick + full_ticks;
        for ((dq, &v), slot) in deques[..take]
            .iter_mut()
            .zip(&vals[off..off + take])
            .zip(&mut out[off..off + take])
        {
            *slot = dq.push_arg_total_cmp(tick, v, plan.window, plan.maximum);
        }
    }
    base_tick + full_ticks
}

fn emit_single_arg_batch(
    plan: &PeriodicArgPlan,
    b_idx: usize,
    vals: Vec<f64>,
    size: usize,
    schema: &SchemaRef,
    emitted: &mut Vec<RecordBatch>,
) -> DataFusionResult<()> {
    let batch = &plan.batches[b_idx];
    let rows = batch.num_rows();
    let arr = Float64Array::new(vals.into(), None);
    for start in (0..rows).step_by(size) {
        let len = size.min(rows - start);
        let computed: ArrayRef = Arc::new(arr.slice(start, len));
        emitted.push(project_slice(
            batch,
            &plan.output_cols,
            &computed,
            start,
            len,
            schema,
        )?);
    }
    Ok(())
}

fn eval_periodic_arg_batchwise(
    plan: &PeriodicArgPlan,
    range: Range<usize>,
    base_tick: usize,
    size: usize,
    schema: &SchemaRef,
    stop: &CancellationToken,
) -> DataFusionResult<Vec<RecordBatch>> {
    let need = (plan.window - 1).min(base_tick);
    let tail = collect_tail_slices(&plan.batches, range.start, plan.width, need);
    let mut deques: Vec<MonoDeque> = (0..plan.width)
        .map(|_| MonoDeque::new(plan.window))
        .collect();
    prime_arg_strip(plan, &tail, base_tick - need, 0, &mut deques);
    let mut emitted = Vec::with_capacity(range.len());
    let mut cur_tick = base_tick;
    for b_idx in range {
        if stop.is_cancelled() {
            return Err(DataFusionError::Execution(
                "ordered argmax cancelled".into(),
            ));
        }
        let vals = batch_values(&plan.batches[b_idx], plan.value_col);
        let mut out = vec![0.0_f64; vals.len()];
        for j0 in (0..plan.width).step_by(STRIP) {
            let sw = STRIP.min(plan.width - j0);
            let _ =
                eval_arg_batch_strip(vals, &mut out, plan, j0, cur_tick, &mut deques[j0..j0 + sw]);
        }
        cur_tick += vals.len() / plan.width;
        emit_single_arg_batch(plan, b_idx, out, size, schema, &mut emitted)?;
    }
    Ok(emitted)
}

fn eval_periodic_arg_subchunk(
    plan: &PeriodicArgPlan,
    range: Range<usize>,
    base_tick: usize,
    size: usize,
    schema: &SchemaRef,
    stop: &CancellationToken,
) -> DataFusionResult<Vec<RecordBatch>> {
    let need = (plan.window - 1).min(base_tick);
    let tail = collect_tail_slices(&plan.batches, range.start, plan.width, need);
    let mut outs: Vec<Vec<f64>> = range
        .clone()
        .map(|i| vec![0.0_f64; plan.batches[i].num_rows()])
        .collect();
    let mut deques: Vec<MonoDeque> = (0..STRIP).map(|_| MonoDeque::new(plan.window)).collect();
    for j0 in (0..plan.width).step_by(STRIP) {
        if stop.is_cancelled() {
            return Err(DataFusionError::Execution(
                "ordered argmax cancelled".into(),
            ));
        }
        let sw = STRIP.min(plan.width - j0);
        for dq in &mut deques[..sw] {
            dq.clear();
        }
        prime_arg_strip(plan, &tail, base_tick - need, j0, &mut deques[..sw]);
        let mut cur_tick = base_tick;
        for (local_idx, b_idx) in range.clone().enumerate() {
            let vals = batch_values(&plan.batches[b_idx], plan.value_col);
            cur_tick = eval_arg_batch_strip(
                vals,
                &mut outs[local_idx],
                plan,
                j0,
                cur_tick,
                &mut deques[..sw],
            );
        }
    }
    let mut emitted = Vec::with_capacity(range.len());
    for (b_idx, vals) in range.zip(outs) {
        emit_single_arg_batch(plan, b_idx, vals, size, schema, &mut emitted)?;
    }
    Ok(emitted)
}

fn eval_periodic_arg_chunk(
    plan: &PeriodicArgPlan,
    range: Range<usize>,
    base_tick: usize,
    size: usize,
    schema: &SchemaRef,
    stop: &CancellationToken,
) -> DataFusionResult<Vec<RecordBatch>> {
    if plan.width.saturating_mul(plan.window) <= FULL_STATE_BUDGET {
        return eval_periodic_arg_batchwise(plan, range, base_tick, size, schema, stop);
    }
    let mut emitted = Vec::with_capacity(range.len());
    let mut cur_tick = base_tick;
    let mut pos = range.start;
    while pos < range.end {
        let end = (pos + FALLBACK_SUBCHUNK_BATCHES).min(range.end);
        emitted.extend(eval_periodic_arg_subchunk(
            plan,
            pos..end,
            cur_tick,
            size,
            schema,
            stop,
        )?);
        for b_idx in pos..end {
            cur_tick += plan.batches[b_idx].num_rows() / plan.width;
        }
        pos = end;
    }
    Ok(emitted)
}

impl PeriodicArgPlan {
    fn execute(
        self: &Arc<Self>,
        schema: SchemaRef,
        size: usize,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let size = effective_emit_size(size);
        if !self.offload || self.lanes <= 1 {
            return self.execute_single(schema, size, metrics);
        }
        let offsets = tick_offsets(&self.batches, self.width);
        let chunks: Vec<(Range<usize>, usize)> =
            work_stealing_ranges(self.batches.len(), self.lanes, self.window, self.width)
                .into_iter()
                .map(|r| (r.clone(), offsets[r.start]))
                .collect();
        let plan = Arc::clone(self);
        let output = Arc::clone(&schema);
        let lanes = self.lanes;
        let stop = CancellationToken::new();
        let worker_stop = stop.clone();
        let fut = async move {
            let _guard = stop.drop_guard();
            SpawnedTask::spawn_blocking(move || {
                run_work_stealing(&chunks, lanes, &worker_stop, |&(ref range, base_tick)| {
                    let timer = metrics.elapsed_compute().timer();
                    let res = eval_periodic_arg_chunk(
                        &plan,
                        range.clone(),
                        base_tick,
                        size,
                        &output,
                        &worker_stop,
                    )?;
                    let rows: usize = res.iter().map(RecordBatch::num_rows).sum();
                    metrics.record_output(rows);
                    timer.done();
                    Ok(res)
                })
            })
            .await
            .map_err(|e| DataFusionError::Execution(e.to_string()))?
        };
        let s = stream::once(fut).flat_map(|res| match res {
            Ok(batches) => stream::iter(batches.into_iter().map(Ok).collect::<Vec<_>>()),
            Err(err) => stream::iter(vec![Err(err)]),
        });
        Box::pin(RecordBatchStreamAdapter::new(schema, s))
    }

    fn execute_single(
        self: &Arc<Self>,
        schema: SchemaRef,
        size: usize,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let plan = Arc::clone(self);
        let output = Arc::clone(&schema);
        let fut = async move {
            let stop = CancellationToken::new();
            let timer = metrics.elapsed_compute().timer();
            let res =
                eval_periodic_arg_chunk(&plan, 0..plan.batches.len(), 0, size, &output, &stop)?;
            let rows: usize = res.iter().map(RecordBatch::num_rows).sum();
            metrics.record_output(rows);
            timer.done();
            Ok::<_, DataFusionError>(res)
        };
        let s = stream::once(fut).flat_map(|res| match res {
            Ok(batches) => stream::iter(batches.into_iter().map(Ok).collect::<Vec<_>>()),
            Err(err) => stream::iter(vec![Err(err)]),
        });
        Box::pin(RecordBatchStreamAdapter::new(schema, s))
    }
}

fn eval_indexed_arg_lane(
    plan: &IndexedArgPlan,
    entity_range: Range<usize>,
) -> Vec<(usize, Vec<(u32, f64)>)> {
    let mut deques: Vec<MonoDeque> = (0..entity_range.len())
        .map(|_| MonoDeque::new(plan.window))
        .collect();
    let mut ticks = vec![0_usize; entity_range.len()];
    let mut per_batch = Vec::with_capacity(plan.batches.len());
    for (b_idx, (batch, block)) in plan.batches.iter().zip(plan.blocks.iter()).enumerate() {
        let vals = batch_values(batch, plan.value_col);
        let mut pairs = Vec::new();
        for (row, &eid_u16) in block.iter().enumerate() {
            let eid = usize::from(eid_u16);
            if entity_range.contains(&eid) {
                let local = eid - entity_range.start;
                let tick = ticks[local];
                ticks[local] = tick + 1;
                let age =
                    deques[local].push_arg_total_cmp(tick, vals[row], plan.window, plan.maximum);
                pairs.push((u32::try_from(row).expect("batch fits u32"), age));
            }
        }
        per_batch.push((b_idx, pairs));
    }
    per_batch
}

fn compute_indexed_arg_vals(plan: &IndexedArgPlan) -> Vec<Vec<f64>> {
    let mut per_batch_vals: Vec<Vec<f64>> = plan
        .batches
        .iter()
        .map(|b| vec![0.0_f64; b.num_rows()])
        .collect();
    if plan.lanes <= 1 {
        let mut deques: Vec<MonoDeque> = (0..plan.entities)
            .map(|_| MonoDeque::new(plan.window))
            .collect();
        let mut ticks = vec![0_usize; plan.entities];
        for (b_idx, (batch, block)) in plan.batches.iter().zip(plan.blocks.iter()).enumerate() {
            let vals = batch_values(batch, plan.value_col);
            let dst = &mut per_batch_vals[b_idx];
            for (row, &eid_u16) in block.iter().enumerate() {
                let eid = usize::from(eid_u16);
                let tick = ticks[eid];
                ticks[eid] = tick + 1;
                dst[row] =
                    deques[eid].push_arg_total_cmp(tick, vals[row], plan.window, plan.maximum);
            }
        }
        return per_batch_vals;
    }
    let ranges = split_ranges(plan.entities, plan.lanes);
    let lane_outs: Vec<_> = std::thread::scope(|scope| {
        let hs: Vec<_> = ranges
            .into_iter()
            .map(|r| scope.spawn(move || eval_indexed_arg_lane(plan, r)))
            .collect();
        hs.into_iter()
            .map(|h| h.join().expect("indexed arg lane"))
            .collect()
    });
    scatter_arg_lanes(lane_outs, &mut per_batch_vals);
    per_batch_vals
}

type ArgLaneOutput = Vec<(usize, Vec<(u32, f64)>)>;

fn scatter_arg_lanes(lane_outs: Vec<ArgLaneOutput>, dsts: &mut [Vec<f64>]) {
    for lane in lane_outs {
        for (b_idx, pairs) in lane {
            let dst = &mut dsts[b_idx];
            for (row, val) in pairs {
                dst[row as usize] = val;
            }
        }
    }
}

fn eval_indexed_arg_all(
    plan: &IndexedArgPlan,
    size: usize,
    schema: &SchemaRef,
) -> DataFusionResult<Vec<RecordBatch>> {
    let per_batch_vals = compute_indexed_arg_vals(plan);
    let mut emitted = Vec::new();
    for (batch, vals) in plan.batches.iter().zip(per_batch_vals) {
        let rows = batch.num_rows();
        let arr = Float64Array::new(vals.into(), None);
        for start in (0..rows).step_by(size) {
            let len = size.min(rows - start);
            let computed: ArrayRef = Arc::new(arr.slice(start, len));
            emitted.push(project_slice(
                batch,
                &plan.output_cols,
                &computed,
                start,
                len,
                schema,
            )?);
        }
    }
    Ok(emitted)
}

impl IndexedArgPlan {
    fn execute(
        self: &Arc<Self>,
        schema: SchemaRef,
        size: usize,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let size = size.clamp(1, TILE_ROWS);
        let plan = Arc::clone(self);
        let output = Arc::clone(&schema);
        let fut = async move {
            SpawnedTask::spawn_blocking(move || {
                let timer = metrics.elapsed_compute().timer();
                let res = eval_indexed_arg_all(&plan, size, &output)?;
                let rows: usize = res.iter().map(RecordBatch::num_rows).sum();
                metrics.record_output(rows);
                timer.done();
                Ok::<_, DataFusionError>(res)
            })
            .await
            .map_err(|e| DataFusionError::Execution(e.to_string()))?
        };
        let s = stream::once(fut).flat_map(|res| match res {
            Ok(batches) => stream::iter(batches.into_iter().map(Ok).collect::<Vec<_>>()),
            Err(err) => stream::iter(vec![Err(err)]),
        });
        Box::pin(RecordBatchStreamAdapter::new(schema, s))
    }
}
