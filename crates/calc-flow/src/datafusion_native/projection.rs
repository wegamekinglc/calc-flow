//! Native single-pass `Float64` projection for single-table batch SQL.

use std::{collections::BTreeMap, ops::Range, sync::Arc};

use datafusion::{
    arrow::{
        array::{Array, ArrayRef, AsArray, Float64Array},
        buffer::ScalarBuffer,
        datatypes::{DataType, Float64Type, Schema, SchemaRef},
        record_batch::RecordBatch,
    },
    common::{DataFusionError, Result as DataFusionResult, ScalarValue, runtime::SpawnedTask},
    logical_expr::{
        BinaryExpr, Cast, Expr, LogicalPlan, Operator, Projection, TableScan, expr::ScalarFunction,
    },
    physical_plan::{
        SendableRecordBatchStream, metrics::BaselineMetrics, stream::RecordBatchStreamAdapter,
    },
};
use futures::{StreamExt, stream};

use crate::{
    Batch,
    operator::expression::native_batch::eval::{BinArith, FloatExpr, eval_float_expr_slice},
};

/// Keeps each projected `Float64Array` at 64 KiB (below glibc `M_MMAP_THRESHOLD`)
/// so warm runs reuse already-faulted heap arenas instead of faulting fresh `mmap` pages.
const SQL_CHUNK_ROWS: usize = 8_192;
const MIN_PARALLEL_ROWS: usize = 65_536;
const MAX_LANES: usize = 8;

#[derive(Clone, Copy, Debug)]
enum AffineOp {
    MulAdd(f64, f64),
    MulSub(f64, f64),
    Mul(f64),
    Add(f64),
    Sub(f64),
}

impl AffineOp {
    fn eval_slice(self, source: &Float64Array, range: &Range<usize>) -> ArrayRef {
        let values = &source.values()[range.clone()];
        let out: Vec<f64> = match self {
            Self::MulAdd(factor, offset) => values.iter().map(|&v| v * factor + offset).collect(),
            Self::MulSub(factor, offset) => values.iter().map(|&v| v * factor - offset).collect(),
            Self::Mul(factor) => values.iter().map(|&v| v * factor).collect(),
            Self::Add(offset) => values.iter().map(|&v| v + offset).collect(),
            Self::Sub(offset) => values.iter().map(|&v| v - offset).collect(),
        };
        let nulls = source
            .nulls()
            .map(|nulls| nulls.slice(range.start, range.len()));
        Arc::new(Float64Array::new(ScalarBuffer::from(out), nulls))
    }
}

#[derive(Clone, Debug)]
enum ProjColumn {
    Input(usize),
    Affine { index: usize, op: AffineOp },
    Expr(FloatExpr),
}

#[derive(Debug)]
struct ProjWork {
    batches: Arc<[RecordBatch]>,
    columns: Arc<[ProjColumn]>,
}

#[derive(Debug)]
pub(super) struct NativeProjection {
    alias: String,
    work: Arc<ProjWork>,
    lanes: usize,
    total_rows: usize,
}

impl NativeProjection {
    pub(super) fn try_new(
        logical: &LogicalPlan,
        tables: &BTreeMap<String, Batch>,
        output_schema: &Schema,
        partitions: usize,
    ) -> Option<Self> {
        let (proj, scan) = match_table_projection(logical, tables.len())?;
        let alias = scan.table_name.table();
        let table = tables.get(alias)?;
        let payload = table.table_payload().ok()?;
        let columns = resolve_columns(
            &proj.expr,
            scan.projection.as_deref(),
            payload.schema(),
            output_schema,
        )?;
        let batches: Arc<[RecordBatch]> = Arc::from(payload.batches());
        Some(Self {
            alias: alias.to_owned(),
            work: Arc::new(ProjWork { batches, columns }),
            lanes: partitions.clamp(1, MAX_LANES),
            total_rows: table.num_rows(),
        })
    }

    pub(super) fn without_rows(&self) -> Self {
        Self {
            alias: self.alias.clone(),
            work: Arc::new(ProjWork {
                batches: Arc::from([]),
                columns: Arc::clone(&self.work.columns),
            }),
            lanes: self.lanes,
            total_rows: 0,
        }
    }

    pub(super) fn rebind(&self, tables: &BTreeMap<String, Batch>) -> Option<Self> {
        let table = tables.get(self.alias.as_str())?;
        let payload = table.table_payload().ok()?;
        Some(Self {
            alias: self.alias.clone(),
            work: Arc::new(ProjWork {
                batches: Arc::from(payload.batches()),
                columns: Arc::clone(&self.work.columns),
            }),
            lanes: self.lanes,
            total_rows: table.num_rows(),
        })
    }

    pub(super) const fn parallelism(&self) -> usize {
        self.lanes
    }

    pub(super) fn execute(
        &self,
        schema: SchemaRef,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let chunks = build_chunks(&self.work.batches);
        if self.lanes <= 1 || self.total_rows < MIN_PARALLEL_ROWS || chunks.len() <= 1 {
            return execute_serial(Arc::clone(&self.work), schema, chunks, metrics);
        }
        execute_parallel(Arc::clone(&self.work), schema, &chunks, self.lanes, metrics)
    }
}

#[derive(Clone)]
struct ProjChunk {
    batch_index: usize,
    range: Range<usize>,
}

fn build_chunks(batches: &[RecordBatch]) -> Vec<ProjChunk> {
    let mut chunks = Vec::new();
    for (batch_index, batch) in batches.iter().enumerate() {
        let rows = batch.num_rows();
        for start in (0..rows).step_by(SQL_CHUNK_ROWS) {
            chunks.push(ProjChunk {
                batch_index,
                range: start..(start + SQL_CHUNK_ROWS).min(rows),
            });
        }
    }
    chunks
}

fn execute_serial(
    work: Arc<ProjWork>,
    schema: SchemaRef,
    chunks: Vec<ProjChunk>,
    metrics: BaselineMetrics,
) -> SendableRecordBatchStream {
    let out_schema = Arc::clone(&schema);
    let stream = stream::iter(chunks).map(move |chunk| {
        let record = eval_chunk(&work, &out_schema, &chunk)?;
        metrics.record_output(record.num_rows());
        Ok(record)
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, stream))
}

fn execute_parallel(
    work: Arc<ProjWork>,
    schema: SchemaRef,
    chunks: &[ProjChunk],
    lanes: usize,
    metrics: BaselineMetrics,
) -> SendableRecordBatchStream {
    let per_lane = chunks.len().div_ceil(lanes);
    let groups: Vec<Vec<ProjChunk>> = chunks.chunks(per_lane).map(<[ProjChunk]>::to_vec).collect();
    let out_schema = Arc::clone(&schema);
    let stream = stream::iter(groups)
        .map(move |group| {
            let work = Arc::clone(&work);
            let out_schema = Arc::clone(&out_schema);
            async move {
                SpawnedTask::spawn_blocking(move || eval_group(&work, &out_schema, &group))
                    .join_unwind()
                    .await
                    .map_err(|error| {
                        DataFusionError::Execution(format!("projection worker: {error}"))
                    })?
            }
        })
        .buffered(lanes)
        .flat_map(|result| match result {
            Ok(records) => stream::iter(records.into_iter().map(Ok).collect::<Vec<_>>()),
            Err(error) => stream::iter(vec![Err(error)]),
        })
        .map(move |result| {
            if let Ok(record) = &result {
                metrics.record_output(record.num_rows());
            }
            result
        });
    Box::pin(RecordBatchStreamAdapter::new(schema, stream))
}

fn eval_group(
    work: &ProjWork,
    schema: &SchemaRef,
    group: &[ProjChunk],
) -> DataFusionResult<Vec<RecordBatch>> {
    group
        .iter()
        .map(|chunk| eval_chunk(work, schema, chunk))
        .collect()
}

fn eval_chunk(
    work: &ProjWork,
    schema: &SchemaRef,
    chunk: &ProjChunk,
) -> DataFusionResult<RecordBatch> {
    let batch = &work.batches[chunk.batch_index];
    let full = chunk.range.start == 0 && chunk.range.end == batch.num_rows();
    let arrays: Vec<ArrayRef> = work
        .columns
        .iter()
        .map(|col| eval_column(batch, col, &chunk.range, full))
        .collect();
    Ok(RecordBatch::try_new(Arc::clone(schema), arrays)?)
}

fn eval_column(
    batch: &RecordBatch,
    col: &ProjColumn,
    range: &Range<usize>,
    full: bool,
) -> ArrayRef {
    match col {
        ProjColumn::Input(index) => {
            let array = batch.column(*index);
            if full {
                Arc::clone(array)
            } else {
                array.slice(range.start, range.len())
            }
        }
        ProjColumn::Affine { index, op } => {
            op.eval_slice(batch.column(*index).as_primitive::<Float64Type>(), range)
        }
        ProjColumn::Expr(expr) => eval_float_expr_slice(expr, batch, range)
            .expect("NativeProjection only admits infallible FloatExpr"),
    }
}

fn match_table_projection(
    logical: &LogicalPlan,
    table_count: usize,
) -> Option<(&Projection, &TableScan)> {
    let LogicalPlan::Projection(proj) = logical else {
        return None;
    };
    let LogicalPlan::TableScan(scan) = proj.input.as_ref() else {
        return None;
    };
    (table_count == 1 && scan.filters.is_empty() && scan.fetch.is_none()).then_some((proj, scan))
}

fn resolve_columns(
    exprs: &[Expr],
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
    output_schema: &Schema,
) -> Option<Arc<[ProjColumn]>> {
    if exprs.len() != output_schema.fields().len() {
        return None;
    }
    let mut cols = Vec::with_capacity(exprs.len());
    let mut saw_computed = false;
    for (expr, out_field) in exprs.iter().zip(output_schema.fields()) {
        let col = resolve_column(expr, scan_projection, input_schema, out_field.data_type())?;
        if !matches!(col, ProjColumn::Input(_)) {
            saw_computed = true;
        }
        cols.push(col);
    }
    saw_computed.then(|| Arc::from(cols))
}

fn resolve_column(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
    out_type: &DataType,
) -> Option<ProjColumn> {
    let inner = unwrap_alias(expr);
    if let Expr::Column(column) = inner {
        let index = column_index(column.name(), scan_projection, input_schema)?;
        return (input_schema.field(index).data_type() == out_type)
            .then_some(ProjColumn::Input(index));
    }
    if out_type != &DataType::Float64 {
        return None;
    }
    if let Some((index, op)) = parse_affine(inner, scan_projection, input_schema)
        && input_schema.field(index).data_type() == &DataType::Float64
    {
        return Some(ProjColumn::Affine { index, op });
    }
    parse_float_expr(inner, scan_projection, input_schema).map(ProjColumn::Expr)
}

fn parse_float_binary(
    left: &Expr,
    op: Operator,
    right: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<FloatExpr> {
    let arith = map_bin_arith(op)?;
    let lhs = parse_float_expr(left, scan_projection, input_schema)?;
    let rhs = parse_float_expr(right, scan_projection, input_schema)?;
    Some(FloatExpr::Binary {
        op: arith,
        left: Box::new(lhs),
        right: Box::new(rhs),
    })
}

fn parse_float_col(
    name: &str,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<FloatExpr> {
    let idx = column_index(name, scan_projection, input_schema)?;
    (input_schema.field(idx).data_type() == &DataType::Float64).then_some(FloatExpr::Col(idx))
}

fn parse_float_expr(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<FloatExpr> {
    match unwrap_alias(expr) {
        Expr::Column(col) => parse_float_col(col.name(), scan_projection, input_schema),
        Expr::Cast(Cast { expr, field }) if field.data_type() == &DataType::Float64 => {
            parse_float_cast(expr, scan_projection, input_schema)
        }
        Expr::Negative(inner) => parse_float_expr(inner, scan_projection, input_schema)
            .map(|e| FloatExpr::Neg(Box::new(e))),
        Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
            parse_float_binary(left, *op, right, scan_projection, input_schema)
        }
        Expr::ScalarFunction(func) => parse_float_udf(func, scan_projection, input_schema),
        other => extract_f64_literal(other).map(FloatExpr::Lit),
    }
}

fn parse_float_cast(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<FloatExpr> {
    if let Expr::Column(col) = unwrap_alias(expr) {
        let idx = column_index(col.name(), scan_projection, input_schema)?;
        return match input_schema.field(idx).data_type() {
            DataType::Float64 => Some(FloatExpr::Col(idx)),
            DataType::Int64 => Some(FloatExpr::CastInt(idx)),
            _ => None,
        };
    }
    extract_f64_literal(expr).map(FloatExpr::Lit)
}

fn parse_float_udf(
    func: &ScalarFunction,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<FloatExpr> {
    let [arg] = func.args.as_slice() else {
        return None;
    };
    let name = func.name();
    if name.eq_ignore_ascii_case("abs") {
        let inner = parse_float_expr(arg, scan_projection, input_schema)?;
        return Some(FloatExpr::Abs(Box::new(inner)));
    }
    if name.eq_ignore_ascii_case("exp") {
        let inner = parse_float_expr(arg, scan_projection, input_schema)?;
        return Some(FloatExpr::Exp(Box::new(inner)));
    }
    None
}

const fn map_bin_arith(op: Operator) -> Option<BinArith> {
    match op {
        Operator::Plus => Some(BinArith::Add),
        Operator::Minus => Some(BinArith::Sub),
        Operator::Multiply => Some(BinArith::Mul),
        Operator::Divide => Some(BinArith::Div),
        _ => None,
    }
}

fn unwrap_alias(mut expr: &Expr) -> &Expr {
    while let Expr::Alias(alias) = expr {
        expr = &alias.expr;
    }
    expr
}

fn column_index(
    name: &str,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<usize> {
    let index = input_schema.index_of(name).ok()?;
    if let Some(proj) = scan_projection
        && !proj.contains(&index)
    {
        return None;
    }
    Some(index)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "integer literal is bounded to the exact 53-bit f64 mantissa range"
)]
fn extract_f64_literal(expr: &Expr) -> Option<f64> {
    match unwrap_alias(expr) {
        Expr::Cast(Cast { expr, field }) if field.data_type() == &DataType::Float64 => {
            extract_f64_literal(expr)
        }
        Expr::Literal(ScalarValue::Float64(Some(value)), _) => Some(*value),
        Expr::Literal(ScalarValue::Float32(Some(value)), _) => Some(f64::from(*value)),
        Expr::Literal(ScalarValue::Int64(Some(value)), _)
            if value.unsigned_abs() <= (1_u64 << 53) =>
        {
            Some(*value as f64)
        }
        _ => None,
    }
}

fn parse_col_mul(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<(usize, f64)> {
    let Expr::BinaryExpr(BinaryExpr { left, op, right }) = unwrap_alias(expr) else {
        return None;
    };
    if *op != Operator::Multiply {
        return None;
    }
    if let (Expr::Column(col), Some(factor)) = (unwrap_alias(left), extract_f64_literal(right)) {
        return Some((
            column_index(col.name(), scan_projection, input_schema)?,
            factor,
        ));
    }
    if let (Some(factor), Expr::Column(col)) = (extract_f64_literal(left), unwrap_alias(right)) {
        return Some((
            column_index(col.name(), scan_projection, input_schema)?,
            factor,
        ));
    }
    None
}

fn parse_affine(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<(usize, AffineOp)> {
    let Expr::BinaryExpr(BinaryExpr { left, op, right }) = unwrap_alias(expr) else {
        return None;
    };
    match *op {
        Operator::Multiply => parse_col_mul(expr, scan_projection, input_schema)
            .map(|(index, factor)| (index, AffineOp::Mul(factor))),
        Operator::Plus => parse_add(left, right, scan_projection, input_schema),
        Operator::Minus => parse_sub(left, right, scan_projection, input_schema),
        _ => None,
    }
}

fn parse_add_ordered(
    expr: &Expr,
    offset: f64,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<(usize, AffineOp)> {
    if let Some((index, factor)) = parse_col_mul(expr, scan_projection, input_schema) {
        return Some((index, AffineOp::MulAdd(factor, offset)));
    }
    let Expr::Column(col) = unwrap_alias(expr) else {
        return None;
    };
    Some((
        column_index(col.name(), scan_projection, input_schema)?,
        AffineOp::Add(offset),
    ))
}

fn parse_add(
    left: &Expr,
    right: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<(usize, AffineOp)> {
    if let Some(offset) = extract_f64_literal(right) {
        return parse_add_ordered(left, offset, scan_projection, input_schema);
    }
    let offset = extract_f64_literal(left)?;
    parse_add_ordered(right, offset, scan_projection, input_schema)
}

fn parse_sub(
    left: &Expr,
    right: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<(usize, AffineOp)> {
    let offset = extract_f64_literal(right)?;
    if let Some((index, factor)) = parse_col_mul(left, scan_projection, input_schema) {
        return Some((index, AffineOp::MulSub(factor, offset)));
    }
    if let Expr::Column(col) = unwrap_alias(left) {
        return Some((
            column_index(col.name(), scan_projection, input_schema)?,
            AffineOp::Sub(offset),
        ));
    }
    None
}
