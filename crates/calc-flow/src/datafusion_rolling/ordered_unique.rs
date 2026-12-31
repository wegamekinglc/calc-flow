//! Native finite rolling `COUNT(DISTINCT col)` window executor over a proven
//! global `(event_time, sequence)` order.
//!
//! Matches `DataFusion` 56 `DistinctCountAccumulator` semantics bit-for-bit
//! (`Float64` keyed by `f64::to_bits()`, distinguishing `-0.0` and `+0.0`).
//! Uses stack-allocated sorted arrays for `W <= 64` and `HashMap + ring` for
//! `W <= 4096`, with chunk-parallel tail-priming on periodic layouts and
//! entity-lane parallelism on irregular indexed layouts.

use std::{collections::BTreeMap, ops::Range, sync::Arc};

use ahash::RandomState;
use datafusion::{
    arrow::{
        array::{ArrayRef, Float64Array, Int64Array, UInt64Array},
        datatypes::{DataType, SchemaRef},
        record_batch::RecordBatch,
    },
    common::{DFSchema, DataFusionError, Result as DataFusionResult, runtime::SpawnedTask},
    functions_aggregate::count::Count as CountAggregate,
    logical_expr::{
        Expr, LogicalPlan, Projection, Window, WindowFrameBound, WindowFrameUnits,
        WindowFunctionDefinition,
    },
    physical_plan::{
        SendableRecordBatchStream, metrics::BaselineMetrics, stream::RecordBatchStreamAdapter,
    },
};
use futures::{StreamExt, stream};
use hashbrown::HashMap;
use tokio_util::sync::CancellationToken;

use super::{
    bounded_preceding_rows, logical_window_function,
    ordered_keys::{
        EntityLayout, OrderedColumns, OutputCol, ParallelExactKind, PreparedInput, TILE_ROWS,
        chunk_lanes, collect_tail_slices, effective_emit_size, entity_lanes,
        prepare_ordered_input_ext, project_slice, run_work_stealing, scan_input, split_ranges,
        tick_offsets, unalias, work_stealing_ranges,
    },
};
use crate::Batch;

const MAX_UNIQUE_WINDOW: usize = 4096;
const STACK_UNIQUE_MAX: usize = 64;
const STRIP: usize = 8;
const FULL_STATE_BUDGET: usize = 65_536;
const FALLBACK_SUBCHUNK_BATCHES: usize = 4;

#[derive(Clone, Copy)]
enum ValueBits<'a> {
    Float64(&'a [f64]),
    Int64(&'a [i64]),
    UInt64(&'a [u64]),
}

impl<'a> ValueBits<'a> {
    fn from_batch(batch: &'a RecordBatch, col_idx: usize) -> Self {
        let col = batch.column(col_idx);
        match col.data_type() {
            DataType::Float64 => Self::Float64(
                col.as_any()
                    .downcast_ref::<Float64Array>()
                    .expect("validated Float64Array")
                    .values(),
            ),
            DataType::Int64 => Self::Int64(
                col.as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("validated Int64Array")
                    .values(),
            ),
            DataType::UInt64 => Self::UInt64(
                col.as_any()
                    .downcast_ref::<UInt64Array>()
                    .expect("validated UInt64Array")
                    .values(),
            ),
            _ => unreachable!("validated unique value type"),
        }
    }

    #[inline]
    const fn len(self) -> usize {
        match self {
            Self::Float64(s) => s.len(),
            Self::Int64(s) => s.len(),
            Self::UInt64(s) => s.len(),
        }
    }

    #[inline]
    fn get(self, idx: usize) -> u64 {
        match self {
            Self::Float64(s) => s[idx].to_bits(),
            Self::Int64(s) => s[idx].cast_unsigned(),
            Self::UInt64(s) => s[idx],
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct UniqueSpec {
    columns: OrderedColumns,
    output_cols: Arc<[OutputCol]>,
    window: usize,
    cast_f64: bool,
}

#[derive(Debug)]
struct PeriodicUniquePlan {
    batches: Arc<[RecordBatch]>,
    value_col: usize,
    output_cols: Arc<[OutputCol]>,
    width: usize,
    window: usize,
    cast_f64: bool,
    lanes: usize,
    offload: bool,
}

#[derive(Debug)]
struct IndexedUniquePlan {
    batches: Arc<[RecordBatch]>,
    blocks: Arc<[Vec<u16>]>,
    entities: usize,
    value_col: usize,
    output_cols: Arc<[OutputCol]>,
    window: usize,
    cast_f64: bool,
    lanes: usize,
}

#[derive(Debug)]
enum UniqueExec {
    Periodic(Arc<PeriodicUniquePlan>),
    Indexed(Arc<IndexedUniquePlan>),
}

#[derive(Debug)]
pub(crate) struct OrderedUnique {
    exec: UniqueExec,
    lanes: usize,
}

/// Bit-exact unique-value ring matching `DataFusion` 56 `ScalarValue` equality.
#[allow(
    clippy::large_enum_variant,
    reason = "stack-allocated small window avoids heap allocation for W <= 64"
)]
enum UniqueTracker {
    Small {
        sorted: [u64; STACK_UNIQUE_MAX],
        ring: [u64; STACK_UNIQUE_MAX],
        head: usize,
        count: usize,
        distinct: i64,
    },
    Large {
        counts: HashMap<u64, u32, RandomState>,
        ring: Vec<u64>,
        head: usize,
        count: usize,
    },
}

impl UniqueTracker {
    fn new(window: usize) -> Self {
        if window <= STACK_UNIQUE_MAX {
            Self::Small {
                sorted: [0; STACK_UNIQUE_MAX],
                ring: [0; STACK_UNIQUE_MAX],
                head: 0,
                count: 0,
                distinct: 0,
            }
        } else {
            Self::Large {
                counts: HashMap::with_capacity_and_hasher(window.min(256), RandomState::new()),
                ring: vec![0; window],
                head: 0,
                count: 0,
            }
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Small {
                head,
                count,
                distinct,
                ..
            } => {
                *head = 0;
                *count = 0;
                *distinct = 0;
            }
            Self::Large {
                counts,
                head,
                count,
                ..
            } => {
                counts.clear();
                *head = 0;
                *count = 0;
            }
        }
    }

    #[inline]
    fn push(&mut self, bits: u64, window: usize) -> i64 {
        match self {
            Self::Small {
                sorted,
                ring,
                head,
                count,
                distinct,
            } => push_small(sorted, ring, head, count, distinct, bits, window),
            Self::Large {
                counts,
                ring,
                head,
                count,
            } => push_large(counts, ring, head, count, bits, window),
        }
    }
}

#[inline]
fn push_small(
    sorted: &mut [u64; STACK_UNIQUE_MAX],
    ring: &mut [u64; STACK_UNIQUE_MAX],
    head: &mut usize,
    count: &mut usize,
    distinct: &mut i64,
    bits: u64,
    window: usize,
) -> i64 {
    if *count == window {
        let leaving = ring[*head];
        ring[*head] = bits;
        *head = (*head + 1) % window;
        if leaving == bits {
            return *distinct;
        }
        remove_small(sorted, *count, distinct, leaving);
        insert_small(sorted, *count - 1, distinct, bits);
        return *distinct;
    }
    ring[*count] = bits;
    insert_small(sorted, *count, distinct, bits);
    *count += 1;
    *distinct
}

#[inline]
fn remove_small(
    sorted: &mut [u64; STACK_UNIQUE_MAX],
    len: usize,
    distinct: &mut i64,
    leaving: u64,
) {
    let pos = sorted[..len].partition_point(|&x| x < leaving);
    let dup =
        (pos > 0 && sorted[pos - 1] == leaving) || (pos + 1 < len && sorted[pos + 1] == leaving);
    sorted.copy_within(pos + 1..len, pos);
    if !dup {
        *distinct -= 1;
    }
}

#[inline]
fn insert_small(sorted: &mut [u64; STACK_UNIQUE_MAX], len: usize, distinct: &mut i64, bits: u64) {
    let pos = sorted[..len].partition_point(|&x| x < bits);
    let exists = pos < len && sorted[pos] == bits;
    sorted.copy_within(pos..len, pos + 1);
    sorted[pos] = bits;
    if !exists {
        *distinct += 1;
    }
}

#[inline]
fn push_large(
    counts: &mut HashMap<u64, u32, RandomState>,
    ring: &mut [u64],
    head: &mut usize,
    count: &mut usize,
    bits: u64,
    window: usize,
) -> i64 {
    if *count == window {
        let leaving = ring[*head];
        ring[*head] = bits;
        *head = (*head + 1) % window;
        if leaving == bits {
            return i64::try_from(counts.len()).expect("window distinct fits i64");
        }
        if let Some(entry) = counts.get_mut(&leaving) {
            if *entry <= 1 {
                counts.remove(&leaving);
            } else {
                *entry -= 1;
            }
        }
    } else {
        ring[*count] = bits;
        *count += 1;
    }
    *counts.entry(bits).or_insert(0) += 1;
    i64::try_from(counts.len()).expect("window distinct fits i64")
}

#[inline]
fn extract_bits_vec(batch: &RecordBatch, col_idx: usize) -> Vec<u64> {
    let col = batch.column(col_idx);
    match col.data_type() {
        DataType::Float64 => col
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("validated Float64Array")
            .values()
            .iter()
            .map(|v| v.to_bits())
            .collect(),
        DataType::Int64 => col
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("validated Int64Array")
            .values()
            .iter()
            .map(|&v| v.cast_unsigned())
            .collect(),
        DataType::UInt64 => col
            .as_any()
            .downcast_ref::<UInt64Array>()
            .expect("validated UInt64Array")
            .values()
            .to_vec(),
        _ => unreachable!("validated unique value type"),
    }
}

fn unique_window_rows(
    params: &datafusion::logical_expr::expr::WindowFunctionParams,
) -> Option<usize> {
    if !params.distinct || params.filter.is_some() || params.null_treatment.is_some() {
        return None;
    }
    if params.window_frame.units != WindowFrameUnits::Rows
        || !matches!(params.window_frame.end_bound, WindowFrameBound::CurrentRow)
    {
        return None;
    }
    let rows = usize::try_from(bounded_preceding_rows(&params.window_frame.start_bound)?).ok()?;
    (1..=MAX_UNIQUE_WINDOW).contains(&rows).then_some(rows)
}

fn unique_order_cols(
    params: &datafusion::logical_expr::expr::WindowFunctionParams,
    scan_schema: &DFSchema,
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
        scan_schema.index_of_column(stamp).ok()?,
        scan_schema.index_of_column(sequence).ok()?,
    ))
}

fn unique_count_params(
    window: &Window,
) -> Option<&datafusion::logical_expr::expr::WindowFunctionParams> {
    let [one] = window.window_expr.as_slice() else {
        return None;
    };
    let func = logical_window_function(one).ok()?;
    let WindowFunctionDefinition::AggregateUDF(udf) = &func.fun else {
        return None;
    };
    udf.inner().downcast_ref::<CountAggregate>()?;
    Some(&func.params)
}

fn unique_key_and_value(
    params: &datafusion::logical_expr::expr::WindowFunctionParams,
    scan_schema: &DFSchema,
) -> Option<(usize, usize)> {
    let ([Expr::Column(key)], [Expr::Column(value)]) =
        (params.partition_by.as_slice(), params.args.as_slice())
    else {
        return None;
    };
    Some((
        scan_schema.index_of_column(key).ok()?,
        scan_schema.index_of_column(value).ok()?,
    ))
}

fn parse_unique_window(window: &Window, scan_schema: &DFSchema) -> Option<(OrderedColumns, usize)> {
    let params = unique_count_params(window)?;
    let rows = unique_window_rows(params)?;
    let (key, value) = unique_key_and_value(params, scan_schema)?;
    let (time, sequence) = unique_order_cols(params, scan_schema)?;
    Some((
        OrderedColumns {
            key,
            time,
            sequence,
            value,
        },
        rows,
    ))
}

fn match_unique_expr(expr: &Expr, win_schema: &DFSchema, win_col_idx: usize) -> Option<bool> {
    match unalias(expr) {
        Expr::Column(col) => {
            (win_schema.index_of_column(col).ok()? == win_col_idx).then_some(false)
        }
        Expr::Cast(cast) if cast.field.data_type() == &DataType::Float64 => {
            let Expr::Column(col) = cast.expr.as_ref() else {
                return None;
            };
            (win_schema.index_of_column(col).ok()? == win_col_idx).then_some(true)
        }
        _ => None,
    }
}

fn resolve_unique_projection(
    projection: &Projection,
    window: &Window,
    scan_schema: &DFSchema,
) -> Option<(Arc<[OutputCol]>, bool)> {
    let win_col_idx = scan_schema.fields().len();
    let mut cols = Vec::with_capacity(projection.expr.len());
    let mut cast_f64 = None;
    for expr in &projection.expr {
        if let Some(is_cast) = match_unique_expr(expr, &window.schema, win_col_idx) {
            if cast_f64.is_some() {
                return None;
            }
            cast_f64 = Some(is_cast);
            cols.push(OutputCol::Computed);
            continue;
        }
        let Expr::Column(col) = unalias(expr) else {
            return None;
        };
        let idx = scan_schema.index_of_column(col).ok()?;
        cols.push(OutputCol::Input(idx));
    }
    Some((cols.into(), cast_f64?))
}

impl OrderedUnique {
    pub(crate) fn spec<'a>(
        logical: &LogicalPlan,
        tables: &'a BTreeMap<String, Batch>,
    ) -> Option<(UniqueSpec, &'a Batch)> {
        let LogicalPlan::Projection(projection) = logical else {
            return None;
        };
        let LogicalPlan::Window(window) = projection.input.as_ref() else {
            return None;
        };
        let LogicalPlan::TableScan(scan) = window.input.as_ref() else {
            return None;
        };
        let (columns, window_rows) = parse_unique_window(window, &scan.projected_schema)?;
        let (output_cols, cast_f64) =
            resolve_unique_projection(projection, window, &scan.projected_schema)?;
        let min_bytes = output_cols.len().saturating_mul(8).max(16);
        let input = scan_input(scan, tables, min_bytes)?;
        Some((
            UniqueSpec {
                columns,
                output_cols,
                window: window_rows,
                cast_f64,
            },
            input,
        ))
    }

    pub(crate) fn try_new(
        spec: UniqueSpec,
        input: &Batch,
        partitions: usize,
        stop: &CancellationToken,
    ) -> Option<Self> {
        let prepared = prepare_ordered_input_ext(
            input,
            spec.columns,
            &[],
            true,
            ParallelExactKind::OrderOnly,
            partitions,
            stop,
        )?;
        let (exec, lanes) = build_unique_exec(prepared, spec, partitions);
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
            UniqueExec::Periodic(plan) => plan.execute(schema, size, metrics),
            UniqueExec::Indexed(plan) => plan.execute(schema, size, metrics),
        }
    }
}

fn build_unique_exec(
    prepared: PreparedInput,
    spec: UniqueSpec,
    partitions: usize,
) -> (UniqueExec, usize) {
    match prepared.layout {
        EntityLayout::Periodic { width, .. } => {
            let lanes = chunk_lanes(prepared.batches.len(), prepared.total_rows, partitions);
            let plan = Arc::new(PeriodicUniquePlan {
                batches: prepared.batches,
                value_col: prepared.columns.value,
                output_cols: spec.output_cols,
                width,
                window: spec.window,
                cast_f64: spec.cast_f64,
                lanes,
                offload: prepared.total_rows >= TILE_ROWS,
            });
            (UniqueExec::Periodic(plan), lanes)
        }
        EntityLayout::Indexed { entities, blocks } => {
            let lanes = entity_lanes(entities, prepared.total_rows, partitions);
            let plan = Arc::new(IndexedUniquePlan {
                batches: prepared.batches,
                blocks: blocks.into(),
                entities,
                value_col: prepared.columns.value,
                output_cols: spec.output_cols,
                window: spec.window,
                cast_f64: spec.cast_f64,
                lanes,
            });
            (UniqueExec::Indexed(plan), lanes)
        }
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "CAST(COUNT(DISTINCT ...) AS DOUBLE) converts bounded i64 count to Float64"
)]
fn finish_count_array(counts: Vec<i64>, cast_f64: bool) -> ArrayRef {
    if cast_f64 {
        Arc::new(Float64Array::from_iter_values(
            counts.into_iter().map(|c| c as f64),
        ))
    } else {
        Arc::new(Int64Array::new(counts.into(), None))
    }
}

fn prime_unique_strip(
    plan: &PeriodicUniquePlan,
    tail: &[(usize, Range<usize>)],
    j0: usize,
    trackers: &mut [UniqueTracker],
) {
    let sw = trackers.len();
    for (b_idx, tick_range) in tail {
        let bits = ValueBits::from_batch(&plan.batches[*b_idx], plan.value_col);
        for local in tick_range.clone() {
            let off = local * plan.width + j0;
            for (k, tr) in trackers[..sw].iter_mut().enumerate() {
                let _ = tr.push(bits.get(off + k), plan.window);
            }
        }
    }
}

fn eval_unique_batch_strip(
    bits: ValueBits<'_>,
    out: &mut [i64],
    width: usize,
    j0: usize,
    window: usize,
    trackers: &mut [UniqueTracker],
) {
    let sw = trackers.len();
    let full_ticks = bits.len() / width;
    for local in 0..full_ticks {
        let off = local * width + j0;
        for (k, (tr, slot)) in trackers.iter_mut().zip(&mut out[off..off + sw]).enumerate() {
            *slot = tr.push(bits.get(off + k), window);
        }
    }
    let rem = bits.len() % width;
    let take = rem.saturating_sub(j0).min(sw);
    if take > 0 {
        let off = full_ticks * width + j0;
        for (k, (tr, slot)) in trackers[..take]
            .iter_mut()
            .zip(&mut out[off..off + take])
            .enumerate()
        {
            *slot = tr.push(bits.get(off + k), window);
        }
    }
}

fn emit_single_unique_batch(
    plan: &PeriodicUniquePlan,
    b_idx: usize,
    vals: Vec<i64>,
    size: usize,
    schema: &SchemaRef,
    emitted: &mut Vec<RecordBatch>,
) -> DataFusionResult<()> {
    let batch = &plan.batches[b_idx];
    let rows = batch.num_rows();
    let arr = finish_count_array(vals, plan.cast_f64);
    for start in (0..rows).step_by(size) {
        let len = size.min(rows - start);
        let computed = arr.slice(start, len);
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

fn eval_periodic_unique_batchwise(
    plan: &PeriodicUniquePlan,
    range: Range<usize>,
    base_tick: usize,
    size: usize,
    schema: &SchemaRef,
    stop: &CancellationToken,
) -> DataFusionResult<Vec<RecordBatch>> {
    let need = (plan.window - 1).min(base_tick);
    let tail = collect_tail_slices(&plan.batches, range.start, plan.width, need);
    let mut trackers: Vec<UniqueTracker> = (0..plan.width)
        .map(|_| UniqueTracker::new(plan.window))
        .collect();
    prime_unique_strip(plan, &tail, 0, &mut trackers);
    let mut emitted = Vec::with_capacity(range.len());
    for b_idx in range {
        if stop.is_cancelled() {
            return Err(DataFusionError::Execution(
                "ordered unique cancelled".into(),
            ));
        }
        let bits = ValueBits::from_batch(&plan.batches[b_idx], plan.value_col);
        let mut out = vec![0_i64; bits.len()];
        for j0 in (0..plan.width).step_by(STRIP) {
            let sw = STRIP.min(plan.width - j0);
            eval_unique_batch_strip(
                bits,
                &mut out,
                plan.width,
                j0,
                plan.window,
                &mut trackers[j0..j0 + sw],
            );
        }
        emit_single_unique_batch(plan, b_idx, out, size, schema, &mut emitted)?;
    }
    Ok(emitted)
}

fn eval_periodic_unique_subchunk(
    plan: &PeriodicUniquePlan,
    range: Range<usize>,
    base_tick: usize,
    size: usize,
    schema: &SchemaRef,
    stop: &CancellationToken,
) -> DataFusionResult<Vec<RecordBatch>> {
    let need = (plan.window - 1).min(base_tick);
    let tail = collect_tail_slices(&plan.batches, range.start, plan.width, need);
    let mut outs: Vec<Vec<i64>> = range
        .clone()
        .map(|i| vec![0_i64; plan.batches[i].num_rows()])
        .collect();
    let mut trackers: Vec<UniqueTracker> = (0..STRIP)
        .map(|_| UniqueTracker::new(plan.window))
        .collect();
    for j0 in (0..plan.width).step_by(STRIP) {
        if stop.is_cancelled() {
            return Err(DataFusionError::Execution(
                "ordered unique cancelled".into(),
            ));
        }
        let sw = STRIP.min(plan.width - j0);
        for tr in &mut trackers[..sw] {
            tr.reset();
        }
        prime_unique_strip(plan, &tail, j0, &mut trackers[..sw]);
        for (local_idx, b_idx) in range.clone().enumerate() {
            let bits = ValueBits::from_batch(&plan.batches[b_idx], plan.value_col);
            eval_unique_batch_strip(
                bits,
                &mut outs[local_idx],
                plan.width,
                j0,
                plan.window,
                &mut trackers[..sw],
            );
        }
    }
    let mut emitted = Vec::with_capacity(range.len());
    for (b_idx, vals) in range.zip(outs) {
        emit_single_unique_batch(plan, b_idx, vals, size, schema, &mut emitted)?;
    }
    Ok(emitted)
}

fn eval_periodic_unique_chunk(
    plan: &PeriodicUniquePlan,
    range: Range<usize>,
    base_tick: usize,
    size: usize,
    schema: &SchemaRef,
    stop: &CancellationToken,
) -> DataFusionResult<Vec<RecordBatch>> {
    if plan.width.saturating_mul(plan.window) <= FULL_STATE_BUDGET {
        return eval_periodic_unique_batchwise(plan, range, base_tick, size, schema, stop);
    }
    let mut emitted = Vec::with_capacity(range.len());
    let mut cur_tick = base_tick;
    let mut pos = range.start;
    while pos < range.end {
        let end = (pos + FALLBACK_SUBCHUNK_BATCHES).min(range.end);
        emitted.extend(eval_periodic_unique_subchunk(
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

impl PeriodicUniquePlan {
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
                    let res = eval_periodic_unique_chunk(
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
                eval_periodic_unique_chunk(&plan, 0..plan.batches.len(), 0, size, &output, &stop)?;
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

fn eval_indexed_unique_lane(
    bits_per_batch: &[Vec<u64>],
    blocks: &[Vec<u16>],
    entity_range: Range<usize>,
    window: usize,
) -> Vec<(usize, Vec<(u32, i64)>)> {
    let mut trackers: Vec<UniqueTracker> = (0..entity_range.len())
        .map(|_| UniqueTracker::new(window))
        .collect();
    let mut per_batch = Vec::with_capacity(blocks.len());
    for (b_idx, (bits, block)) in bits_per_batch.iter().zip(blocks.iter()).enumerate() {
        let mut pairs = Vec::new();
        for (row, &eid_u16) in block.iter().enumerate() {
            let eid = usize::from(eid_u16);
            if entity_range.contains(&eid) {
                let local = eid - entity_range.start;
                let distinct = trackers[local].push(bits[row], window);
                pairs.push((u32::try_from(row).expect("batch fits u32"), distinct));
            }
        }
        per_batch.push((b_idx, pairs));
    }
    per_batch
}

fn compute_indexed_unique_vals(
    plan: &IndexedUniquePlan,
    bits_per_batch: &[Vec<u64>],
) -> Vec<Vec<i64>> {
    let mut per_batch_vals: Vec<Vec<i64>> = plan
        .batches
        .iter()
        .map(|b| vec![0_i64; b.num_rows()])
        .collect();
    if plan.lanes <= 1 {
        let mut trackers: Vec<UniqueTracker> = (0..plan.entities)
            .map(|_| UniqueTracker::new(plan.window))
            .collect();
        for (b_idx, (bits, block)) in bits_per_batch.iter().zip(plan.blocks.iter()).enumerate() {
            let dst = &mut per_batch_vals[b_idx];
            for (row, &eid_u16) in block.iter().enumerate() {
                dst[row] = trackers[usize::from(eid_u16)].push(bits[row], plan.window);
            }
        }
        return per_batch_vals;
    }
    let ranges = split_ranges(plan.entities, plan.lanes);
    let lane_outs: Vec<_> = std::thread::scope(|scope| {
        let hs: Vec<_> = ranges
            .into_iter()
            .map(|r| {
                scope.spawn(move || {
                    eval_indexed_unique_lane(bits_per_batch, &plan.blocks, r, plan.window)
                })
            })
            .collect();
        hs.into_iter()
            .map(|h| h.join().expect("indexed unique lane"))
            .collect()
    });
    scatter_unique_lanes(lane_outs, &mut per_batch_vals);
    per_batch_vals
}

type UniqueLaneOutput = Vec<(usize, Vec<(u32, i64)>)>;

fn scatter_unique_lanes(lane_outs: Vec<UniqueLaneOutput>, dsts: &mut [Vec<i64>]) {
    for lane in lane_outs {
        for (b_idx, pairs) in lane {
            let dst = &mut dsts[b_idx];
            for (row, val) in pairs {
                dst[row as usize] = val;
            }
        }
    }
}

fn eval_indexed_unique_all(
    plan: &IndexedUniquePlan,
    size: usize,
    schema: &SchemaRef,
) -> DataFusionResult<Vec<RecordBatch>> {
    let bits_per_batch: Vec<Vec<u64>> = plan
        .batches
        .iter()
        .map(|b| extract_bits_vec(b, plan.value_col))
        .collect();
    let per_batch_vals = compute_indexed_unique_vals(plan, &bits_per_batch);
    let mut emitted = Vec::new();
    for (batch, vals) in plan.batches.iter().zip(per_batch_vals) {
        let rows = batch.num_rows();
        let arr = finish_count_array(vals, plan.cast_f64);
        for start in (0..rows).step_by(size) {
            let len = size.min(rows - start);
            let computed = arr.slice(start, len);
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

impl IndexedUniquePlan {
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
                let res = eval_indexed_unique_all(&plan, size, &output)?;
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
