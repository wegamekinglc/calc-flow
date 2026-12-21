//! Finite bounded rolling AVG and dual-SMA difference over a proven global
//! `(event_time, sequence)` order. Periodic entity layouts run in parallel
//! entity lanes without ring writes; irregular layouts use compact indexed state.

use std::{collections::BTreeMap, sync::Arc};

use datafusion::{
    arrow::{
        array::{ArrayRef, BooleanBufferBuilder, Float64Array},
        buffer::NullBuffer,
        datatypes::SchemaRef,
        record_batch::RecordBatch,
    },
    common::{Column, DFSchema, ScalarValue},
    logical_expr::{
        BinaryExpr, Case, Expr, LogicalPlan, Operator, Projection, TableScan, Window,
        WindowFrameBound, WindowFrameUnits, expr::WindowFunctionParams,
    },
    physical_plan::{
        SendableRecordBatchStream, metrics::BaselineMetrics, stream::RecordBatchStreamAdapter,
    },
};
use futures::{StreamExt, stream};
use tokio_util::sync::CancellationToken;

use super::{
    AggregateKind, bounded_preceding_rows, inspect_logical_aggregate, logical_options_supported,
    logical_window_function,
    ordered_keys::{
        EntityLayout, OrderedColumns, OutputCol, ParallelExactKind, PreparedInput, TILE_ROWS,
        chunk_lanes, prepare_ordered_input, project_slice, scan_input, unalias,
    },
    ordered_periodic::{PeriodicOp, PeriodicPlan},
};
use crate::Batch;

const MAX_ROLLING_WINDOW: usize = 4096;

#[derive(Clone, Debug)]
pub(crate) struct RollingSpec {
    columns: OrderedColumns,
    output_cols: Arc<[OutputCol]>,
    op: PeriodicOp,
    window_count: usize,
}

#[derive(Clone, Copy, Debug)]
struct WindowCol {
    kind: AggregateKind,
    rows: usize,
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
    value_col: usize,
    output_cols: Arc<[OutputCol]>,
    op: PeriodicOp,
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

fn window_columns(
    schema: &DFSchema,
    params: &WindowFunctionParams,
    kind: AggregateKind,
) -> Option<OrderedColumns> {
    let [Expr::Column(key)] = params.partition_by.as_slice() else {
        return None;
    };
    let (time, sequence) = window_order_columns(schema, params)?;
    let value = window_value_col(schema, params, kind)?;
    Some(OrderedColumns {
        key: schema.index_of_column(key).ok()?,
        time,
        sequence,
        value,
    })
}

fn window_value_col(
    schema: &DFSchema,
    params: &WindowFunctionParams,
    kind: AggregateKind,
) -> Option<usize> {
    match params.args.as_slice() {
        [Expr::Column(value)] => schema.index_of_column(value).ok(),
        [Expr::Literal(ScalarValue::Int64(Some(1)) | ScalarValue::UInt8(Some(1)), _)]
            if kind == AggregateKind::Count =>
        {
            Some(usize::MAX)
        }
        _ => None,
    }
}

fn parse_one_window(expr: &Expr, scan_schema: &DFSchema) -> Option<(OrderedColumns, WindowCol)> {
    let function = logical_window_function(expr).ok()?;
    let kind = inspect_logical_aggregate(function).ok()?;
    if !matches!(kind, AggregateKind::Average | AggregateKind::Count) {
        return None;
    }
    let params = &function.params;
    if !logical_options_supported(params) {
        return None;
    }
    let rows = rolling_window_rows(params)?;
    let cols = window_columns(scan_schema, params, kind)?;
    Some((cols, WindowCol { kind, rows }))
}

fn columns_match(base: &mut Option<OrderedColumns>, next: OrderedColumns) -> bool {
    let Some(existing) = base.as_mut() else {
        *base = Some(next);
        return true;
    };
    if existing.key != next.key || existing.time != next.time || existing.sequence != next.sequence
    {
        return false;
    }
    if existing.value == usize::MAX {
        existing.value = next.value;
    }
    next.value == usize::MAX || existing.value == next.value
}

fn collect_windows(
    windows: &[&Window],
    scan_schema: &DFSchema,
) -> Option<(OrderedColumns, BTreeMap<usize, WindowCol>)> {
    let mut base_cols = None;
    let mut map = BTreeMap::new();
    let mut next_index = scan_schema.fields().len();
    for window in windows {
        for expr in &window.window_expr {
            let (cols, info) = parse_one_window(expr, scan_schema)?;
            if !columns_match(&mut base_cols, cols) {
                return None;
            }
            map.insert(next_index, info);
            next_index += 1;
        }
    }
    let cols = base_cols.filter(|c| c.value != usize::MAX)?;
    Some((cols, map))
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
    let valid_count = win.kind == AggregateKind::Count && target > 0;
    let matches_bound = match op {
        Operator::Eq => target == win.rows,
        Operator::GtEq => target <= win.rows,
        _ => false,
    };
    (valid_count && matches_bound).then_some(target)
}

fn parse_value_op(
    expr: &Expr,
    min_periods: usize,
    top_schema: &DFSchema,
    win_map: &BTreeMap<usize, WindowCol>,
) -> Option<PeriodicOp> {
    match unalias(expr) {
        Expr::Column(col) => {
            let win = column_window(col, top_schema, win_map)?;
            (win.kind == AggregateKind::Average).then_some(PeriodicOp::Single {
                window: win.rows,
                min_periods,
            })
        }
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Minus,
            right,
        }) => {
            let (Expr::Column(lcol), Expr::Column(rcol)) = (unalias(left), unalias(right)) else {
                return None;
            };
            let lwin = column_window(lcol, top_schema, win_map)?;
            let rwin = column_window(rcol, top_schema, win_map)?;
            (lwin.kind == AggregateKind::Average && rwin.kind == AggregateKind::Average).then_some(
                PeriodicOp::Diff {
                    fast: lwin.rows,
                    slow: rwin.rows,
                    min_periods,
                },
            )
        }
        _ => None,
    }
}

fn parse_rolling_expr(
    expr: &Expr,
    top_schema: &DFSchema,
    win_map: &BTreeMap<usize, WindowCol>,
) -> Option<PeriodicOp> {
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

fn resolve_projection(
    projection: &Projection,
    base_len: usize,
    top_schema: &DFSchema,
    win_map: &BTreeMap<usize, WindowCol>,
) -> Option<(Arc<[OutputCol]>, PeriodicOp)> {
    let mut cols = Vec::with_capacity(projection.expr.len());
    let mut op = None;
    for expr in &projection.expr {
        if let Expr::Column(col) = unalias(expr) {
            let idx = top_schema.index_of_column(col).ok()?;
            if idx < base_len {
                cols.push(OutputCol::Input(idx));
                continue;
            }
        }
        if op.is_some() {
            return None;
        }
        op = Some(parse_rolling_expr(expr, top_schema, win_map)?);
        cols.push(OutputCol::Computed);
    }
    Some((cols.into(), op?))
}

struct IndexedState {
    op: PeriodicOp,
    max_w: usize,
    ring: Vec<f64>,
    counts: Vec<usize>,
    sums_a: Vec<f64>,
    sums_b: Vec<f64>,
}

impl IndexedState {
    fn new(entities: usize, op: PeriodicOp) -> Self {
        let max_w = match op {
            PeriodicOp::Cumulative => 0,
            PeriodicOp::Single { window, .. } => window,
            PeriodicOp::Diff { fast, slow, .. } => fast.max(slow),
        };
        let sums_b = match op {
            PeriodicOp::Diff { .. } => vec![0.0; entities],
            PeriodicOp::Cumulative | PeriodicOp::Single { .. } => Vec::new(),
        };
        Self {
            op,
            max_w,
            ring: vec![0.0; entities.saturating_mul(max_w)],
            counts: vec![0; entities],
            sums_a: vec![0.0; entities],
            sums_b,
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion AVG converts count to Float64"
    )]
    fn push(&mut self, entity: usize, value: f64) -> Option<f64> {
        let seen = self.counts[entity];
        let base = entity * self.max_w;
        let result = match self.op {
            PeriodicOp::Single {
                window,
                min_periods,
            } => {
                let mut sum = self.sums_a[entity] + value;
                if seen >= window {
                    sum -= self.ring[base + (seen - window) % self.max_w];
                }
                self.sums_a[entity] = sum;
                let count = (seen + 1).min(window);
                (count >= min_periods).then_some(sum / count as f64)
            }
            PeriodicOp::Diff {
                fast,
                slow,
                min_periods,
            } => {
                let mut sf = self.sums_a[entity] + value;
                if seen >= fast {
                    sf -= self.ring[base + (seen - fast) % self.max_w];
                }
                let mut ss = self.sums_b[entity] + value;
                if seen >= slow {
                    ss -= self.ring[base + (seen - slow) % self.max_w];
                }
                self.sums_a[entity] = sf;
                self.sums_b[entity] = ss;
                let cf = (seen + 1).min(fast);
                let cs = (seen + 1).min(slow);
                (seen + 1 >= min_periods).then_some(sf / cf as f64 - ss / cs as f64)
            }
            PeriodicOp::Cumulative => None,
        };
        self.ring[base + seen % self.max_w] = value;
        self.counts[entity] = seen + 1;
        result
    }
}

impl IndexedPlan {
    fn execute(
        self: &Arc<Self>,
        schema: SchemaRef,
        size: usize,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let plan = Arc::clone(self);
        let output = Arc::clone(&schema);
        let size = size.clamp(1, TILE_ROWS);
        let mut state = IndexedState::new(plan.entities, plan.op);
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
                let computed = eval_indexed_slice(
                    &mut state,
                    &plan.blocks[b_idx][start..start + len],
                    batch,
                    plan.value_col,
                    start,
                    len,
                );
                let record =
                    project_slice(batch, &plan.output_cols, &computed, start, len, &output)?;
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

fn eval_indexed_slice(
    state: &mut IndexedState,
    entities: &[u16],
    batch: &RecordBatch,
    value_col: usize,
    start: usize,
    len: usize,
) -> ArrayRef {
    let values = batch
        .column(value_col)
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("validated Float64Array")
        .values();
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

impl OrderedRolling {
    pub(crate) fn spec<'a>(
        logical: &LogicalPlan,
        tables: &'a BTreeMap<String, Batch>,
    ) -> Option<(RollingSpec, &'a Batch)> {
        let (projection, windows, scan) = peel_windows(logical)?;
        let (columns, win_map) = collect_windows(&windows, &scan.projected_schema)?;
        let top_schema = windows.last()?.schema.as_ref();
        let (output_cols, op) = resolve_projection(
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
                output_cols,
                op,
                window_count: win_map.len(),
            },
            input,
        ))
    }

    pub(crate) fn try_new(
        spec: RollingSpec,
        input: &Batch,
        partitions: usize,
        stop: &CancellationToken,
    ) -> Option<Self> {
        let kind = ParallelExactKind::Bounded {
            max_window: spec.op.max_window(),
        };
        let prepared = prepare_ordered_input(input, spec.columns, kind, partitions, stop)?;
        let (exec, lanes) = build_rolling_exec(prepared, spec.output_cols, spec.op, partitions);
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
    output_cols: Arc<[OutputCol]>,
    op: PeriodicOp,
    partitions: usize,
) -> (RollingExec, usize) {
    match prepared.layout {
        EntityLayout::Periodic {
            width,
            exact_parallel,
            ..
        } => {
            let lanes = if exact_parallel {
                chunk_lanes(prepared.batches.len(), prepared.total_rows, partitions)
            } else {
                1
            };
            let plan = Arc::new(PeriodicPlan {
                batches: prepared.batches,
                value_col: prepared.columns.value,
                output_cols,
                width,
                op,
                lanes,
                offload: prepared.total_rows >= TILE_ROWS,
                batch_prefix_sums: None,
            });
            (RollingExec::Periodic(plan), lanes)
        }
        EntityLayout::Indexed { entities, blocks } => {
            let plan = Arc::new(IndexedPlan {
                batches: prepared.batches,
                blocks: blocks.into(),
                entities,
                value_col: prepared.columns.value,
                output_cols,
                op,
            });
            (RollingExec::Indexed(plan), 1)
        }
    }
}
