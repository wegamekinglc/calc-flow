//! Finite bounded rolling `AVG`, dual-SMA difference, `SUM`, `MIN`, `MAX`,
//! `STDDEV`, and `STDDEV_POP` over a proven global `(event_time, sequence)`
//! order, including multi-window projections. Periodic layouts run chunk-
//! parallel (for exact sums and extrema) or entity-lane parallel (for general
//! floats and `STDDEV`); irregular layouts run entity-lane parallel.

use std::{collections::BTreeMap, sync::Arc};

use datafusion::{
    arrow::{
        array::{ArrayRef, BooleanBufferBuilder, Float64Array},
        buffer::NullBuffer,
        datatypes::{DataType, SchemaRef},
        record_batch::RecordBatch,
    },
    common::{Column, DFSchema, Result as DataFusionResult, ScalarValue, runtime::SpawnedTask},
    logical_expr::{
        BinaryExpr, Case, Expr, LogicalPlan, Operator, Projection, TableScan, Window,
        WindowFrameBound, WindowFrameUnits, expr::WindowFunctionParams,
    },
    physical_plan::{
        SendableRecordBatchStream, metrics::BaselineMetrics, stream::RecordBatchStreamAdapter,
    },
};
use futures::{StreamExt, stream};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use super::{
    OrderedAggregateKind, bounded_preceding_rows, inspect_ordered_aggregate,
    logical_options_supported, logical_window_function,
    ordered_keys::{
        EntityLayout, MultiOutputCol, OrderedColumns, ParallelExactKind, PreparedInput, TILE_ROWS,
        build_super_chunks, chunk_lanes, entity_lanes, prepare_ordered_input_ext,
        project_multi_slice, scan_input, unalias,
    },
    ordered_periodic::PeriodicPlan,
    ordered_periodic_ops::{
        PeriodicExecMode, PeriodicOp, PeriodicWindowOp, StddevState, advance_sum, batch_values,
    },
};
use crate::{Batch, operator::rolling::MonoDeque, runtime::streaming::morsel_pool::WindowBuffers};

const MAX_ROLLING_WINDOW: usize = 4096;

#[derive(Clone, Debug)]
pub(crate) struct RollingSpec {
    columns: OrderedColumns,
    extra_value_cols: Vec<usize>,
    output_cols: Arc<[MultiOutputCol]>,
    ops: Arc<[PeriodicWindowOp]>,
    window_count: usize,
}

#[derive(Clone, Copy, Debug)]
struct WindowCol {
    kind: OrderedAggregateKind,
    rows: usize,
    value_col: usize,
}

#[derive(Debug)]
enum RollingExec {
    Periodic(Arc<PeriodicPlan>),
    Indexed(Arc<IndexedPlan>),
}

#[derive(Debug)]
struct IndexedPlan {
    batches: Arc<[RecordBatch]>,
    blocks: Arc<[Vec<u16>]>,
    entities: usize,
    ops: Arc<[PeriodicWindowOp]>,
    output_cols: Arc<[MultiOutputCol]>,
    lanes: usize,
}

#[derive(Debug)]
pub(crate) struct OrderedRolling {
    exec: RollingExec,
    window_count: usize,
    lanes: usize,
}

fn peel_windows(logical: &LogicalPlan) -> Option<(&Projection, Vec<&Window>, &TableScan)> {
    let LogicalPlan::Projection(projection) = logical else {
        return None;
    };
    let mut windows = Vec::new();
    let mut current = projection.input.as_ref();
    while let LogicalPlan::Window(window) = current {
        windows.push(window);
        current = window.input.as_ref();
    }
    let LogicalPlan::TableScan(scan) = current else {
        return None;
    };
    windows.reverse();
    (!windows.is_empty()).then_some((projection, windows, scan))
}

fn rolling_window_rows(params: &WindowFunctionParams) -> Option<usize> {
    if params.window_frame.units != WindowFrameUnits::Rows
        || !matches!(params.window_frame.end_bound, WindowFrameBound::CurrentRow)
    {
        return None;
    }
    let rows = usize::try_from(bounded_preceding_rows(&params.window_frame.start_bound)?).ok()?;
    (1..=MAX_ROLLING_WINDOW).contains(&rows).then_some(rows)
}

fn window_order_columns(
    schema: &DFSchema,
    params: &WindowFunctionParams,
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

fn window_value_col(
    schema: &DFSchema,
    params: &WindowFunctionParams,
    kind: OrderedAggregateKind,
) -> Option<usize> {
    match params.args.as_slice() {
        [Expr::Column(value)] => schema.index_of_column(value).ok(),
        [Expr::Literal(ScalarValue::Int64(Some(1)) | ScalarValue::UInt8(Some(1)), _)]
            if kind == OrderedAggregateKind::Count =>
        {
            Some(usize::MAX)
        }
        _ => None,
    }
}

fn parse_one_window(expr: &Expr, scan_schema: &DFSchema) -> Option<(OrderedColumns, WindowCol)> {
    let function = logical_window_function(expr).ok()?;
    let kind = inspect_ordered_aggregate(function)?;
    let params = &function.params;
    if !logical_options_supported(params) {
        return None;
    }
    let rows = rolling_window_rows(params)?;
    let [Expr::Column(key)] = params.partition_by.as_slice() else {
        return None;
    };
    let (time, sequence) = window_order_columns(scan_schema, params)?;
    let value = window_value_col(scan_schema, params, kind)?;
    let cols = OrderedColumns {
        key: scan_schema.index_of_column(key).ok()?,
        time,
        sequence,
        value,
    };
    Some((
        cols,
        WindowCol {
            kind,
            rows,
            value_col: value,
        },
    ))
}

fn same_order_cols(a: OrderedColumns, b: OrderedColumns) -> bool {
    a.key == b.key && a.time == b.time && a.sequence == b.sequence
}

fn merge_value_col(primary: &mut usize, extras: &mut Vec<usize>, next_val: usize) {
    if next_val == usize::MAX {
        return;
    }
    if *primary == usize::MAX {
        *primary = next_val;
    } else if *primary != next_val && !extras.contains(&next_val) {
        extras.push(next_val);
    }
}

fn record_value_col(
    base: &mut Option<OrderedColumns>,
    extras: &mut Vec<usize>,
    next: OrderedColumns,
) -> bool {
    let Some(existing) = base.as_mut() else {
        *base = Some(next);
        return true;
    };
    if !same_order_cols(*existing, next) {
        return false;
    }
    merge_value_col(&mut existing.value, extras, next.value);
    true
}

fn collect_windows(
    windows: &[&Window],
    scan_schema: &DFSchema,
) -> Option<(OrderedColumns, Vec<usize>, BTreeMap<usize, WindowCol>)> {
    let mut base_cols = None;
    let mut extras = Vec::new();
    let mut map = BTreeMap::new();
    let mut next_index = scan_schema.fields().len();
    for window in windows {
        for expr in &window.window_expr {
            let (cols, info) = parse_one_window(expr, scan_schema)?;
            if !record_value_col(&mut base_cols, &mut extras, cols) {
                return None;
            }
            map.insert(next_index, info);
            next_index += 1;
        }
    }
    let cols = base_cols.filter(|c| c.value != usize::MAX)?;
    Some((cols, extras, map))
}

fn strip_cast(expr: &Expr) -> &Expr {
    match expr {
        Expr::Cast(cast) => &cast.expr,
        Expr::TryCast(cast) => &cast.expr,
        other => other,
    }
}

fn literal_usize(expr: &Expr) -> Option<usize> {
    let Expr::Literal(scalar, _) = strip_cast(expr) else {
        return None;
    };
    match scalar {
        ScalarValue::Int64(Some(v)) => usize::try_from(*v).ok(),
        ScalarValue::UInt64(Some(v)) => usize::try_from(*v).ok(),
        ScalarValue::Int32(Some(v)) => usize::try_from(*v).ok(),
        ScalarValue::UInt32(Some(v)) => usize::try_from(*v).ok(),
        _ => None,
    }
}

fn column_window(
    col: &Column,
    top_schema: &DFSchema,
    win_map: &BTreeMap<usize, WindowCol>,
) -> Option<WindowCol> {
    let index = top_schema.index_of_column(col).ok()?;
    win_map.get(&index).copied()
}

fn parse_count_guard(
    expr: &Expr,
    top_schema: &DFSchema,
    win_map: &BTreeMap<usize, WindowCol>,
) -> Option<usize> {
    let Expr::BinaryExpr(BinaryExpr { left, op, right }) = expr else {
        return None;
    };
    if let (Expr::Column(col), Some(target)) = (strip_cast(left), literal_usize(right)) {
        return match_count_predicate(col, *op, target, top_schema, win_map);
    }
    if let (Some(target), Expr::Column(col)) = (literal_usize(left), strip_cast(right)) {
        let flipped = match op {
            Operator::Eq => Operator::Eq,
            Operator::LtEq => Operator::GtEq,
            _ => return None,
        };
        return match_count_predicate(col, flipped, target, top_schema, win_map);
    }
    None
}

fn match_count_predicate(
    col: &Column,
    op: Operator,
    target: usize,
    top_schema: &DFSchema,
    win_map: &BTreeMap<usize, WindowCol>,
) -> Option<usize> {
    let win = column_window(col, top_schema, win_map)?;
    let valid_count = win.kind == OrderedAggregateKind::Count && target > 0;
    let matches_bound = match op {
        Operator::Eq => target == win.rows,
        Operator::GtEq => target <= win.rows,
        _ => false,
    };
    (valid_count && matches_bound).then_some(target)
}

fn single_window_op(win: WindowCol, min_periods: usize) -> Option<PeriodicWindowOp> {
    let op = match win.kind {
        OrderedAggregateKind::Average => PeriodicOp::Single {
            window: win.rows,
            min_periods,
        },
        OrderedAggregateKind::Sum => PeriodicOp::Sum {
            window: win.rows,
            min_periods,
        },
        OrderedAggregateKind::Min => PeriodicOp::Min {
            window: win.rows,
            min_periods,
        },
        OrderedAggregateKind::Max => PeriodicOp::Max {
            window: win.rows,
            min_periods,
        },
        OrderedAggregateKind::Stddev => PeriodicOp::Stddev {
            window: win.rows,
            min_periods,
            pop: false,
        },
        OrderedAggregateKind::StddevPop => PeriodicOp::Stddev {
            window: win.rows,
            min_periods,
            pop: true,
        },
        OrderedAggregateKind::Count => return None,
    };
    Some(PeriodicWindowOp {
        value_col: win.value_col,
        op,
    })
}

fn parse_diff_op(
    left: &Expr,
    right: &Expr,
    min_periods: usize,
    top_schema: &DFSchema,
    win_map: &BTreeMap<usize, WindowCol>,
) -> Option<PeriodicWindowOp> {
    let (Expr::Column(lcol), Expr::Column(rcol)) = (unalias(left), unalias(right)) else {
        return None;
    };
    let lwin = column_window(lcol, top_schema, win_map)?;
    let rwin = column_window(rcol, top_schema, win_map)?;
    let ok = lwin.kind == OrderedAggregateKind::Average
        && rwin.kind == OrderedAggregateKind::Average
        && lwin.value_col == rwin.value_col;
    ok.then_some(PeriodicWindowOp {
        value_col: lwin.value_col,
        op: PeriodicOp::Diff {
            fast: lwin.rows,
            slow: rwin.rows,
            min_periods,
        },
    })
}

fn parse_value_op(
    expr: &Expr,
    min_periods: usize,
    top_schema: &DFSchema,
    win_map: &BTreeMap<usize, WindowCol>,
) -> Option<PeriodicWindowOp> {
    match unalias(expr) {
        Expr::Column(col) => {
            single_window_op(column_window(col, top_schema, win_map)?, min_periods)
        }
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Minus,
            right,
        }) => parse_diff_op(left, right, min_periods, top_schema, win_map),
        _ => None,
    }
}

fn parse_rolling_expr(
    expr: &Expr,
    top_schema: &DFSchema,
    win_map: &BTreeMap<usize, WindowCol>,
) -> Option<PeriodicWindowOp> {
    let inner = unalias(expr);
    if let Expr::Case(Case {
        expr: None,
        when_then_expr,
        else_expr,
    }) = inner
    {
        let [(when, then)] = when_then_expr.as_slice() else {
            return None;
        };
        let else_is_null = else_expr
            .as_deref()
            .is_none_or(|e| matches!(strip_cast(e), Expr::Literal(scalar, _) if scalar.is_null()));
        if !else_is_null {
            return None;
        }
        let min_periods = parse_count_guard(when, top_schema, win_map)?;
        return parse_value_op(then, min_periods, top_schema, win_map);
    }
    parse_value_op(inner, 1, top_schema, win_map)
}

type ResolvedProjection = (Arc<[MultiOutputCol]>, Arc<[PeriodicWindowOp]>);

fn resolve_projection(
    projection: &Projection,
    base_len: usize,
    top_schema: &DFSchema,
    win_map: &BTreeMap<usize, WindowCol>,
) -> Option<ResolvedProjection> {
    let mut cols = Vec::with_capacity(projection.expr.len());
    let mut ops = Vec::new();
    for (out_idx, expr) in projection.expr.iter().enumerate() {
        if let Expr::Column(col) = unalias(expr) {
            let idx = top_schema.index_of_column(col).ok()?;
            if idx < base_len {
                cols.push(MultiOutputCol::Input(idx));
                continue;
            }
        }
        if projection.schema.field(out_idx).data_type() != &DataType::Float64 {
            return None;
        }
        let op = parse_rolling_expr(expr, top_schema, win_map)?;
        cols.push(MultiOutputCol::Computed(ops.len()));
        ops.push(op);
    }
    (!ops.is_empty()).then(|| (cols.into(), ops.into()))
}

struct IndexedOpState {
    op: PeriodicOp,
    max_w: usize,
    ring: Vec<f64>,
    counts: Vec<usize>,
    sums_a: Vec<f64>,
    sums_b: Vec<f64>,
    deques: Vec<MonoDeque>,
    stddevs: Vec<StddevState>,
}

impl IndexedOpState {
    fn new(entities: usize, op: PeriodicOp) -> Self {
        let max_w = op.max_window();
        let needs_ring = matches!(
            op,
            PeriodicOp::Single { .. }
                | PeriodicOp::Diff { .. }
                | PeriodicOp::Sum { .. }
                | PeriodicOp::Stddev { .. }
        );
        let sums_a = if op.needs_exact_sum() {
            vec![0.0; entities]
        } else {
            Vec::new()
        };
        let sums_b = if matches!(op, PeriodicOp::Diff { .. }) {
            vec![0.0; entities]
        } else {
            Vec::new()
        };
        let deques = match op {
            PeriodicOp::Min { window, .. } | PeriodicOp::Max { window, .. } => {
                (0..entities).map(|_| MonoDeque::new(window)).collect()
            }
            _ => Vec::new(),
        };
        let stddevs = if matches!(op, PeriodicOp::Stddev { .. }) {
            vec![StddevState::default(); entities]
        } else {
            Vec::new()
        };
        Self {
            op,
            max_w,
            ring: if needs_ring {
                vec![0.0; entities.saturating_mul(max_w)]
            } else {
                Vec::new()
            },
            counts: vec![0; entities],
            sums_a,
            sums_b,
            deques,
            stddevs,
        }
    }

    fn step_op(&mut self, entity: usize, seen: usize, value: f64) -> Option<f64> {
        match self.op {
            PeriodicOp::Single {
                window,
                min_periods,
            } => self.push_single(entity, seen, value, window, min_periods, true),
            PeriodicOp::Sum {
                window,
                min_periods,
            } => self.push_single(entity, seen, value, window, min_periods, false),
            PeriodicOp::Diff {
                fast,
                slow,
                min_periods,
            } => self.push_diff(entity, seen, value, fast, slow, min_periods),
            PeriodicOp::Min {
                window,
                min_periods,
            } => self.push_extrema(entity, seen, value, window, min_periods, false),
            PeriodicOp::Max {
                window,
                min_periods,
            } => self.push_extrema(entity, seen, value, window, min_periods, true),
            PeriodicOp::Stddev {
                window,
                min_periods,
                pop,
            } => self.push_stddev(entity, seen, value, window, min_periods, pop),
            PeriodicOp::Cumulative => None,
        }
    }

    fn push(&mut self, entity: usize, value: f64) -> Option<f64> {
        let seen = self.counts[entity];
        let result = self.step_op(entity, seen, value);
        if !self.ring.is_empty() {
            let base = entity * self.max_w;
            self.ring[base + seen % self.max_w] = value;
        }
        self.counts[entity] = seen + 1;
        result
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion AVG converts count to Float64"
    )]
    fn push_single(
        &mut self,
        entity: usize,
        seen: usize,
        value: f64,
        window: usize,
        min_periods: usize,
        divide: bool,
    ) -> Option<f64> {
        let leave =
            (seen >= window).then(|| self.ring[entity * self.max_w + (seen - window) % self.max_w]);
        let sum = advance_sum(self.sums_a[entity], value, leave);
        self.sums_a[entity] = sum;
        let count = (seen + 1).min(window);
        (count >= min_periods).then(|| if divide { sum / count as f64 } else { sum })
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion AVG converts count to Float64"
    )]
    fn push_diff(
        &mut self,
        entity: usize,
        seen: usize,
        value: f64,
        fast: usize,
        slow: usize,
        min_periods: usize,
    ) -> Option<f64> {
        let base = entity * self.max_w;
        let fl = (seen >= fast).then(|| self.ring[base + (seen - fast) % self.max_w]);
        let sl = (seen >= slow).then(|| self.ring[base + (seen - slow) % self.max_w]);
        let sf = advance_sum(self.sums_a[entity], value, fl);
        let ss = advance_sum(self.sums_b[entity], value, sl);
        self.sums_a[entity] = sf;
        self.sums_b[entity] = ss;
        let cf = (seen + 1).min(fast);
        let cs = (seen + 1).min(slow);
        (seen + 1 >= min_periods).then_some(sf / cf as f64 - ss / cs as f64)
    }

    fn push_extrema(
        &mut self,
        entity: usize,
        seen: usize,
        value: f64,
        window: usize,
        min_periods: usize,
        descending: bool,
    ) -> Option<f64> {
        let ext = self.deques[entity].push_extrema(seen, value, window, descending);
        (seen + 1 >= min_periods).then_some(ext)
    }

    fn push_stddev(
        &mut self,
        entity: usize,
        seen: usize,
        value: f64,
        window: usize,
        min_periods: usize,
        pop: bool,
    ) -> Option<f64> {
        let leave =
            (seen >= window).then(|| self.ring[entity * self.max_w + (seen - window) % self.max_w]);
        self.stddevs[entity].step(value, leave);
        if seen + 1 < min_periods {
            return None;
        }
        self.stddevs[entity].eval(pop)
    }
}

fn eval_indexed_op_serial(
    state: &mut IndexedOpState,
    entities: &[u16],
    values: &[f64],
    start: usize,
    len: usize,
) -> ArrayRef {
    let mut out = Vec::with_capacity(len);
    let mut valid: Option<BooleanBufferBuilder> = None;
    for offset in 0..len {
        let entity = usize::from(entities[offset]);
        if let Some(v) = state.push(entity, values[start + offset]) {
            out.push(v);
            if let Some(mask) = valid.as_mut() {
                mask.append(true);
            }
        } else {
            out.push(0.0);
            let mask = valid.get_or_insert_with(|| {
                let mut m = BooleanBufferBuilder::new(len);
                m.append_n(offset, true);
                m
            });
            mask.append(false);
        }
    }
    let nulls = valid.map(|mut mask| NullBuffer::new(mask.finish()));
    Arc::new(Float64Array::new(out.into(), nulls))
}

struct LaneBatchOut {
    rows: Vec<u32>,
    vals: Vec<Vec<Option<f64>>>,
}

fn eval_indexed_lane_chunk(
    plan: &IndexedPlan,
    batch_indices: std::ops::Range<usize>,
    lane: usize,
    states: &mut [IndexedOpState],
    stop: &CancellationToken,
) -> Option<Vec<LaneBatchOut>> {
    let lanes = plan.lanes;
    let mut out = Vec::with_capacity(batch_indices.len());
    for b_idx in batch_indices {
        if stop.is_cancelled() {
            return None;
        }
        let batch = &plan.batches[b_idx];
        let entities = &plan.blocks[b_idx];
        let col_slices: Vec<&[f64]> = plan
            .ops
            .iter()
            .map(|wop| batch_values(batch, wop.value_col))
            .collect();
        let cap = entities.len() / lanes + 16;
        let mut rows = Vec::with_capacity(cap);
        let mut vals: Vec<Vec<Option<f64>>> = (0..plan.ops.len())
            .map(|_| Vec::with_capacity(cap))
            .collect();
        for (row, &eid) in entities.iter().enumerate() {
            let e = usize::from(eid);
            if e % lanes == lane {
                let local = e / lanes;
                rows.push(u32::try_from(row).expect("batch row fits u32"));
                for (op_idx, st) in states.iter_mut().enumerate() {
                    vals[op_idx].push(st.push(local, col_slices[op_idx][row]));
                }
            }
        }
        out.push(LaneBatchOut { rows, vals });
    }
    Some(out)
}

fn stitch_indexed_op(lane_batches: &[&LaneBatchOut], op_idx: usize, rows: usize) -> ArrayRef {
    let mut values = vec![0.0_f64; rows];
    let mut valid = vec![true; rows];
    let mut any_null = false;
    for lb in lane_batches {
        for (&row, &opt) in lb.rows.iter().zip(&lb.vals[op_idx]) {
            let idx = row as usize;
            if let Some(v) = opt {
                values[idx] = v;
            } else {
                valid[idx] = false;
                any_null = true;
            }
        }
    }
    let nulls = any_null.then(|| NullBuffer::from(valid));
    Arc::new(Float64Array::new(values.into(), nulls))
}

struct IndexedEmitCtx<'a> {
    plan: &'a IndexedPlan,
    size: usize,
    schema: &'a SchemaRef,
    tx: &'a mpsc::Sender<DataFusionResult<RecordBatch>>,
    metrics: &'a BaselineMetrics,
    stop: &'a CancellationToken,
}

fn emit_indexed_parallel_batch(
    ctx: &IndexedEmitCtx<'_>,
    batch: &RecordBatch,
    lane_batches: &[&LaneBatchOut],
) -> bool {
    let rows = batch.num_rows();
    let computed: Vec<ArrayRef> = (0..ctx.plan.ops.len())
        .map(|op_idx| stitch_indexed_op(lane_batches, op_idx, rows))
        .collect();
    for start in (0..rows).step_by(ctx.size) {
        if ctx.stop.is_cancelled() {
            return false;
        }
        let len = ctx.size.min(rows - start);
        let record = match project_multi_slice(
            batch,
            &ctx.plan.output_cols,
            &computed,
            start,
            len,
            ctx.schema,
        ) {
            Ok(r) => r,
            Err(err) => {
                let _ = ctx.tx.blocking_send(Err(err));
                return false;
            }
        };
        if ctx.tx.blocking_send(Ok(record)).is_err() {
            return false;
        }
        ctx.metrics.record_output(len);
    }
    true
}

fn run_indexed_parallel_producer(
    plan: &IndexedPlan,
    schema: &SchemaRef,
    size: usize,
    metrics: &BaselineMetrics,
    tx: &mpsc::Sender<DataFusionResult<RecordBatch>>,
    stop: &CancellationToken,
) {
    let timer = metrics.elapsed_compute().timer();
    let emit_ctx = IndexedEmitCtx {
        plan,
        size,
        schema,
        tx,
        metrics,
        stop,
    };
    let lanes = plan.lanes;
    let per_lane = plan.entities.div_ceil(lanes);
    let mut lane_states: Vec<Vec<IndexedOpState>> = (0..lanes)
        .map(|_| {
            plan.ops
                .iter()
                .map(|wop| IndexedOpState::new(per_lane, wop.op))
                .collect()
        })
        .collect();
    for range in build_super_chunks(&plan.batches, 1) {
        if stop.is_cancelled() {
            break;
        }
        let results: Option<Vec<_>> = std::thread::scope(|scope| {
            let handles: Vec<_> = lane_states
                .iter_mut()
                .enumerate()
                .map(|(lane, states)| {
                    let r = range.clone();
                    scope.spawn(move || eval_indexed_lane_chunk(plan, r, lane, states, stop))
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
        for (local, b_idx) in range.enumerate() {
            let refs: Vec<&LaneBatchOut> = lane_chunks.iter().map(|c| &c[local]).collect();
            if !emit_indexed_parallel_batch(&emit_ctx, &plan.batches[b_idx], &refs) {
                timer.done();
                return;
            }
        }
    }
    timer.done();
}

impl IndexedPlan {
    fn execute(
        self: &Arc<Self>,
        schema: SchemaRef,
        size: usize,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let size = size.clamp(1, TILE_ROWS);
        if self.lanes >= 2 {
            return self.execute_parallel(schema, size, metrics);
        }
        self.execute_serial(schema, size, metrics)
    }

    fn execute_parallel(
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
            run_indexed_parallel_producer(&plan, &output, size, &metrics, &tx, &worker_stop);
        });
        let guard = Arc::new(stop.drop_guard());
        let stream = stream::unfold((rx, guard, handle), |(mut rx, guard, handle)| async move {
            rx.recv().await.map(|item| (item, (rx, guard, handle)))
        });
        Box::pin(RecordBatchStreamAdapter::new(schema, stream))
    }

    fn execute_serial(
        self: &Arc<Self>,
        schema: SchemaRef,
        size: usize,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let plan = Arc::clone(self);
        let output = Arc::clone(&schema);
        let mut states: Vec<IndexedOpState> = plan
            .ops
            .iter()
            .map(|wop| IndexedOpState::new(plan.entities, wop.op))
            .collect();
        let chunks = indexed_chunks(&plan.batches, size);
        let per_turn = (TILE_ROWS / size).max(1);
        let stream = stream::iter(chunks)
            .enumerate()
            .then(move |(idx, chunk)| async move {
                if idx != 0 && idx.is_multiple_of(per_turn) {
                    tokio::task::yield_now().await;
                }
                chunk
            })
            .map(move |(b_idx, start, len)| {
                let timer = metrics.elapsed_compute().timer();
                let batch = &plan.batches[b_idx];
                let entities = &plan.blocks[b_idx][start..start + len];
                let computed: Vec<ArrayRef> = plan
                    .ops
                    .iter()
                    .zip(states.iter_mut())
                    .map(|(wop, state)| {
                        eval_indexed_op_serial(
                            state,
                            entities,
                            batch_values(batch, wop.value_col),
                            start,
                            len,
                        )
                    })
                    .collect();
                let mut cols = Vec::with_capacity(plan.output_cols.len());
                for &col in plan.output_cols.iter() {
                    match col {
                        MultiOutputCol::Input(i) => cols.push(batch.column(i).slice(start, len)),
                        MultiOutputCol::Computed(c) => cols.push(Arc::clone(&computed[c])),
                    }
                }
                let record = RecordBatch::try_new(Arc::clone(&output), cols)?;
                metrics.record_output(record.num_rows());
                timer.done();
                Ok(record)
            });
        Box::pin(RecordBatchStreamAdapter::new(schema, stream))
    }
}

fn indexed_chunks(batches: &[RecordBatch], size: usize) -> Vec<(usize, usize, usize)> {
    let mut chunks = Vec::new();
    for (b_idx, batch) in batches.iter().enumerate() {
        let rows = batch.num_rows();
        for start in (0..rows).step_by(size) {
            chunks.push((b_idx, start, size.min(rows - start)));
        }
    }
    chunks
}

impl OrderedRolling {
    pub(crate) fn spec<'a>(
        logical: &LogicalPlan,
        tables: &'a BTreeMap<String, Batch>,
    ) -> Option<(RollingSpec, &'a Batch)> {
        let (projection, windows, scan) = peel_windows(logical)?;
        let (columns, extra_value_cols, win_map) =
            collect_windows(&windows, &scan.projected_schema)?;
        let top_schema = windows.last()?.schema.as_ref();
        let (output_cols, ops) = resolve_projection(
            projection,
            scan.projected_schema.fields().len(),
            top_schema,
            &win_map,
        )?;
        let min_bytes = output_cols.len().saturating_mul(8).max(16);
        let input = scan_input(scan, tables, min_bytes)?;
        Some((
            RollingSpec {
                columns,
                extra_value_cols,
                output_cols,
                ops,
                window_count: win_map.len(),
            },
            input,
        ))
    }

    pub(crate) fn try_new(
        spec: RollingSpec,
        input: &Batch,
        partitions: usize,
        buffers: Option<WindowBuffers>,
        stop: &CancellationToken,
    ) -> Option<Self> {
        let forbids_chunk = spec.ops.iter().any(|w| w.op.forbids_chunk_parallel());
        let needs_exact = spec.ops.iter().any(|w| w.op.needs_exact_sum());
        let max_window = spec
            .ops
            .iter()
            .map(|w| w.op.max_window())
            .max()
            .unwrap_or(0);
        let kind = if !forbids_chunk && needs_exact {
            ParallelExactKind::Bounded { max_window }
        } else {
            ParallelExactKind::OrderOnly
        };
        let prepared = prepare_ordered_input_ext(
            input,
            spec.columns,
            &spec.extra_value_cols,
            false,
            kind,
            partitions,
            stop,
        )?;
        let (exec, lanes) = build_rolling_exec(
            prepared,
            spec.output_cols,
            spec.ops,
            forbids_chunk,
            partitions,
            buffers,
        );
        Some(Self {
            exec,
            window_count: spec.window_count,
            lanes,
        })
    }

    pub(crate) fn window_count(&self) -> usize {
        self.window_count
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
            RollingExec::Periodic(plan) => plan.execute(schema, size, metrics),
            RollingExec::Indexed(plan) => plan.execute(schema, size, metrics),
        }
    }
}

fn build_rolling_exec(
    prepared: PreparedInput,
    output_cols: Arc<[MultiOutputCol]>,
    ops: Arc<[PeriodicWindowOp]>,
    forbids_chunk: bool,
    partitions: usize,
    buffers: Option<WindowBuffers>,
) -> (RollingExec, usize) {
    match prepared.layout {
        EntityLayout::Periodic {
            width,
            exact_parallel,
            ..
        } => {
            let (mode, lanes) = if !forbids_chunk && exact_parallel {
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
            let mean_buffers = buffers.filter(|_| {
                lanes == 1
                    && ops.len() == 1
                    && matches!(
                        ops[0].op,
                        PeriodicOp::Single { .. } | PeriodicOp::Diff { .. }
                    )
            });
            let plan = Arc::new(PeriodicPlan {
                mean_buffers,
                batches: prepared.batches,
                ops,
                output_cols,
                width,
                mode,
                lanes,
                offload: prepared.total_rows >= TILE_ROWS,
                batch_prefix_sums: None,
            });
            (RollingExec::Periodic(plan), lanes)
        }
        EntityLayout::Indexed { entities, blocks } => {
            let lanes = entity_lanes(entities, prepared.total_rows, partitions);
            let plan = Arc::new(IndexedPlan {
                batches: prepared.batches,
                blocks: blocks.into(),
                entities,
                ops,
                output_cols,
                lanes,
            });
            (RollingExec::Indexed(plan), lanes)
        }
    }
}
