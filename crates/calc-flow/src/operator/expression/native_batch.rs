//! Direct vectorized, chunk-parallel batch evaluator for row-local
//! `ExpressionOperator` queries without `DataFusion` session or SQL planning.

use std::{collections::BTreeSet, ops::Range, sync::Arc};

use datafusion::{
    arrow::{
        array::ArrayRef,
        datatypes::{DataType, Field, Schema, SchemaRef},
        record_batch::RecordBatch,
    },
    sql::sqlparser::ast::{
        BinaryOperator, DataType as SqlDataType, Expr, Function, FunctionArg, FunctionArgExpr,
        FunctionArguments, Ident, SelectItem, UnaryOperator, Value,
    },
};

use super::projection::row_local_select;
use crate::{
    Batch, Result,
    datafusion::{MAX_SQL_RESULT_BYTES, MAX_SQL_RESULT_ROWS, bounded_sql_batch_size},
    expression::ValidatedQuery,
};

pub(crate) mod eval;

#[cfg(test)]
mod tests;

use eval::{
    BinArith, BoolExpr, CmpOp, EvalFallback, FilterSelection, FloatExpr, IntArith, IntExpr,
    eval_filter_selection, eval_float_expr_selected, eval_float_expr_slice, eval_int_expr_selected,
    eval_int_expr_slice, filter_pass_through,
};

/// Keeps each 64-bit output vector at 64 KiB (strictly below glibc's 128 KiB
/// `M_MMAP_THRESHOLD`) so warm runs stay L2-resident without kernel page faults.
const CHUNK_ROWS: usize = 8_192;
const PROJ_MIN_PARALLEL_ROWS: usize = 131_072;
const FILTER_MIN_PARALLEL_ROWS: usize = 65_536;
const LIGHT_ROWS_PER_LANE: usize = 262_144;
const HEAVY_ROWS_PER_LANE: usize = 131_072;
const MAX_LANES: usize = 8;

#[derive(Clone, Debug)]
struct AstSelectItem {
    expr: Expr,
    alias: String,
}

/// Pre-parsed row-local SQL select + optional filter captured at operator construction.
#[derive(Clone, Debug)]
pub(super) struct NativeExprTemplate {
    items: Vec<AstSelectItem>,
    filter: Option<Expr>,
}

impl NativeExprTemplate {
    pub(super) fn from_query(query: &ValidatedQuery) -> Option<Self> {
        let select = row_local_select(query.sql_statement()?)?;
        let items: Vec<AstSelectItem> = select
            .projection
            .iter()
            .map(parse_select_item)
            .collect::<Option<Vec<_>>>()?;
        if items.is_empty() {
            return None;
        }
        let names: BTreeSet<&str> = items.iter().map(|i| i.alias.as_str()).collect();
        if names.len() != items.len() {
            return None;
        }
        Some(Self {
            items,
            filter: select.selection.clone(),
        })
    }

    /// Executes `batch` directly if every expression binds to the native IR and
    /// succeeds without domain edge cases; returns `Ok(None)` to fall back.
    pub(super) async fn try_execute_async(
        &self,
        batch: &Batch,
        expected_output: Option<&SchemaRef>,
        workers: usize,
    ) -> Result<Option<(Batch, usize)>> {
        let table = batch.table_payload()?;
        let Some(bound) = bind_template(self, table.schema(), expected_output) else {
            return Ok(None);
        };
        let records = table.batches();
        let total_rows = batch.num_rows();
        let lanes = choose_lanes(&bound, total_rows, workers);
        let produced = if lanes >= 2 {
            execute_parallel_async(Arc::new(bound), Arc::from(records), lanes).await
        } else {
            execute_serial(&bound, records)
        };
        let Ok((mut out_records, schema)) = produced else {
            return Ok(None);
        };
        if out_records.is_empty() {
            out_records.push(RecordBatch::new_empty(schema));
        }
        if !within_sql_limits(&out_records) {
            return Ok(None);
        }
        let output = Batch::table(out_records, batch.metadata().clone())?;
        Ok(Some((output.with_source_cursor(None), lanes)))
    }
}

fn is_heavy_workload(bound: &BoundNativeExpr) -> bool {
    if bound.filter.is_some() {
        return true;
    }
    let computed = bound
        .cols
        .iter()
        .filter(|col| !matches!(col, OutputCol::PassThrough(_)))
        .count();
    computed >= 2 || bound.cols.iter().any(col_has_transcendental)
}

fn col_has_transcendental(col: &OutputCol) -> bool {
    matches!(col, OutputCol::Float(expr) if float_has_transcendental(expr))
}

fn float_has_transcendental(expr: &FloatExpr) -> bool {
    match expr {
        FloatExpr::Sqrt(_) | FloatExpr::Ln(_) | FloatExpr::Exp(_) => true,
        FloatExpr::Neg(e) | FloatExpr::Abs(e) => float_has_transcendental(e),
        FloatExpr::Binary { left, right, .. } => {
            float_has_transcendental(left) || float_has_transcendental(right)
        }
        FloatExpr::Col(_) | FloatExpr::CastInt(_) | FloatExpr::Lit(_) => false,
    }
}

fn choose_lanes(bound: &BoundNativeExpr, total_rows: usize, workers: usize) -> usize {
    let cap = workers.clamp(1, MAX_LANES);
    if cap <= 1 {
        return 1;
    }
    let min_par = if bound.filter.is_some() {
        FILTER_MIN_PARALLEL_ROWS
    } else {
        PROJ_MIN_PARALLEL_ROWS
    };
    if total_rows < min_par {
        return 1;
    }
    let rows_per_lane = if is_heavy_workload(bound) {
        HEAVY_ROWS_PER_LANE
    } else {
        LIGHT_ROWS_PER_LANE
    };
    total_rows.div_ceil(rows_per_lane).clamp(1, cap)
}

fn within_sql_limits(records: &[RecordBatch]) -> bool {
    records
        .iter()
        .try_fold((0, 0), |(rows, bytes), record| {
            bounded_sql_batch_size(
                rows,
                bytes,
                record,
                MAX_SQL_RESULT_ROWS,
                MAX_SQL_RESULT_BYTES,
            )
        })
        .is_ok()
}

#[derive(Clone, Debug)]
enum OutputCol {
    PassThrough(usize),
    Float(FloatExpr),
    Int(IntExpr),
}

struct BoundNativeExpr {
    cols: Vec<OutputCol>,
    filter: Option<BoolExpr>,
    schema: SchemaRef,
}

fn parse_select_item(item: &SelectItem) -> Option<AstSelectItem> {
    match item {
        SelectItem::ExprWithAlias { expr, alias } => Some(AstSelectItem {
            expr: expr.clone(),
            alias: ident_name(alias),
        }),
        SelectItem::UnnamedExpr(expr) => {
            let name = column_ident(expr)?;
            Some(AstSelectItem {
                expr: expr.clone(),
                alias: name,
            })
        }
        _ => None,
    }
}

fn ident_name(ident: &Ident) -> String {
    if ident.quote_style.is_some() {
        ident.value.clone()
    } else {
        ident.value.to_ascii_lowercase()
    }
}

fn unwrap_nested(mut expr: &Expr) -> &Expr {
    while let Expr::Nested(inner) = expr {
        expr = inner;
    }
    expr
}

fn column_ident(expr: &Expr) -> Option<String> {
    match unwrap_nested(expr) {
        Expr::Identifier(id) => Some(ident_name(id)),
        Expr::CompoundIdentifier(parts) => {
            let [qual, col] = parts.as_slice() else {
                return None;
            };
            (ident_name(qual) == "input").then(|| ident_name(col))
        }
        _ => None,
    }
}

fn lookup_col<'a>(schema: &'a Schema, name: &str) -> Option<(usize, &'a Field)> {
    let mut matches = schema
        .fields()
        .iter()
        .enumerate()
        .filter(|(_, f)| f.name() == name);
    let (idx, field) = matches.next()?;
    matches.next().is_none().then_some((idx, field.as_ref()))
}

fn bind_output_items(
    items: &[AstSelectItem],
    input: &Schema,
) -> Option<(Vec<OutputCol>, Vec<Field>, bool)> {
    let mut cols = Vec::with_capacity(items.len());
    let mut fields = Vec::with_capacity(items.len());
    let mut saw_computed = false;
    for item in items {
        let (col, field) = bind_output_item(item, input)?;
        saw_computed |= !matches!(col, OutputCol::PassThrough(_));
        cols.push(col);
        fields.push(field);
    }
    Some((cols, fields, saw_computed))
}

fn bind_template(
    tpl: &NativeExprTemplate,
    input: &SchemaRef,
    expected_output: Option<&SchemaRef>,
) -> Option<BoundNativeExpr> {
    let filter = match &tpl.filter {
        Some(expr) => Some(bind_bool(expr, input)?),
        None => None,
    };
    let (cols, fields, saw_computed) = bind_output_items(&tpl.items, input)?;
    if !(saw_computed || filter.is_some()) {
        return None;
    }
    let schema = resolve_output_schema(fields, input, expected_output)?;
    Some(BoundNativeExpr {
        cols,
        filter,
        schema,
    })
}

fn resolve_output_schema(
    fields: Vec<Field>,
    input: &SchemaRef,
    expected_output: Option<&SchemaRef>,
) -> Option<SchemaRef> {
    if let Some(expected) = expected_output {
        if expected.fields().len() != fields.len() {
            return None;
        }
        let compatible = expected.fields().iter().zip(&fields).all(|(exp, inf)| {
            exp.name() == inf.name()
                && exp.data_type() == inf.data_type()
                && (exp.is_nullable() || !inf.is_nullable())
        });
        return compatible.then(|| Arc::clone(expected));
    }
    Some(Arc::new(Schema::new_with_metadata(
        fields,
        input.metadata().clone(),
    )))
}

fn bind_output_item(item: &AstSelectItem, input: &Schema) -> Option<(OutputCol, Field)> {
    if let Some(name) = column_ident(&item.expr) {
        let (idx, field) = lookup_col(input, &name)?;
        return Some((
            OutputCol::PassThrough(idx),
            field.clone().with_name(&item.alias),
        ));
    }
    if let Some((int_expr, nullable)) = bind_int(&item.expr, input) {
        return Some((
            OutputCol::Int(int_expr),
            Field::new(&item.alias, DataType::Int64, nullable),
        ));
    }
    let (float_expr, nullable) = bind_float(&item.expr, input)?;
    Some((
        OutputCol::Float(float_expr),
        Field::new(&item.alias, DataType::Float64, nullable),
    ))
}

fn parse_i64_literal(expr: &Expr) -> Option<i64> {
    match unwrap_nested(expr) {
        Expr::Value(v) => match &v.value {
            Value::Number(s, false) => s.parse::<i64>().ok(),
            _ => None,
        },
        Expr::UnaryOp {
            op: UnaryOperator::Minus,
            expr,
        } => parse_i64_literal(expr).and_then(i64::checked_neg),
        Expr::UnaryOp {
            op: UnaryOperator::Plus,
            expr,
        } => parse_i64_literal(expr),
        _ => None,
    }
}

fn parse_f64_literal(expr: &Expr) -> Option<f64> {
    match unwrap_nested(expr) {
        Expr::Value(v) => match &v.value {
            Value::Number(s, false) => s.parse::<f64>().ok().filter(|f| f.is_finite()),
            _ => None,
        },
        Expr::UnaryOp {
            op: UnaryOperator::Minus,
            expr,
        } => parse_f64_literal(expr).map(|v| -v),
        Expr::UnaryOp {
            op: UnaryOperator::Plus,
            expr,
        } => parse_f64_literal(expr),
        _ => None,
    }
}

fn is_double_type(ty: &SqlDataType) -> bool {
    matches!(
        ty,
        SqlDataType::Double(_) | SqlDataType::DoublePrecision | SqlDataType::Float8
    )
}

fn bind_int(expr: &Expr, input: &Schema) -> Option<(IntExpr, bool)> {
    let expr = unwrap_nested(expr);
    if let Some(name) = column_ident(expr) {
        let (idx, field) = lookup_col(input, &name)?;
        return (field.data_type() == &DataType::Int64)
            .then_some((IntExpr::Col(idx), field.is_nullable()));
    }
    if let Some(lit) = parse_i64_literal(expr) {
        return Some((IntExpr::Lit(lit), false));
    }
    bind_int_compound(expr, input)
}

fn bind_int_unary(op: UnaryOperator, expr: &Expr, input: &Schema) -> Option<(IntExpr, bool)> {
    match op {
        UnaryOperator::Minus => {
            let (inner, n) = bind_int(expr, input)?;
            Some((IntExpr::Neg(Box::new(inner)), n))
        }
        UnaryOperator::Plus => bind_int(expr, input),
        _ => None,
    }
}

fn bind_int_binary(
    left: &Expr,
    op: &BinaryOperator,
    right: &Expr,
    input: &Schema,
) -> Option<(IntExpr, bool)> {
    let arith = match op {
        BinaryOperator::Plus => IntArith::Add,
        BinaryOperator::Minus => IntArith::Sub,
        BinaryOperator::Multiply => IntArith::Mul,
        _ => return None,
    };
    let (l, ln) = bind_int(left, input)?;
    let (r, rn) = bind_int(right, input)?;
    Some((
        IntExpr::Binary {
            op: arith,
            left: Box::new(l),
            right: Box::new(r),
        },
        ln || rn,
    ))
}

fn bind_int_compound(expr: &Expr, input: &Schema) -> Option<(IntExpr, bool)> {
    match expr {
        Expr::UnaryOp { op, expr } => bind_int_unary(*op, expr, input),
        Expr::BinaryOp { left, op, right } => bind_int_binary(left, op, right, input),
        Expr::Function(func) => bind_int_func(func, input),
        _ => None,
    }
}

fn plain_func_name(func: &Function) -> Option<&str> {
    if func.over.is_some() || func.filter.is_some() || !func.within_group.is_empty() {
        return None;
    }
    let [part] = func.name.0.as_slice() else {
        return None;
    };
    Some(part.as_ident()?.value.as_str())
}

fn single_unnamed_arg(args: &FunctionArguments) -> Option<&Expr> {
    let FunctionArguments::List(list) = args else {
        return None;
    };
    if list.duplicate_treatment.is_some() || !list.clauses.is_empty() {
        return None;
    }
    let [FunctionArg::Unnamed(FunctionArgExpr::Expr(arg))] = list.args.as_slice() else {
        return None;
    };
    Some(arg)
}

fn single_func_arg(func: &Function) -> Option<(&str, &Expr)> {
    Some((plain_func_name(func)?, single_unnamed_arg(&func.args)?))
}

fn bind_int_func(func: &Function, input: &Schema) -> Option<(IntExpr, bool)> {
    let (name, arg) = single_func_arg(func)?;
    if name.eq_ignore_ascii_case("abs") {
        let (inner, n) = bind_int(arg, input)?;
        return Some((IntExpr::Abs(Box::new(inner)), n));
    }
    None
}

fn bind_float(expr: &Expr, input: &Schema) -> Option<(FloatExpr, bool)> {
    let expr = unwrap_nested(expr);
    if let Some(name) = column_ident(expr) {
        let (idx, field) = lookup_col(input, &name)?;
        return (field.data_type() == &DataType::Float64)
            .then_some((FloatExpr::Col(idx), field.is_nullable()));
    }
    if let Some(lit) = parse_f64_literal(expr) {
        return Some((FloatExpr::Lit(lit), false));
    }
    bind_float_compound(expr, input)
}

fn bind_float_unary(op: UnaryOperator, expr: &Expr, input: &Schema) -> Option<(FloatExpr, bool)> {
    match op {
        UnaryOperator::Minus => {
            let (inner, n) = bind_float(expr, input)?;
            Some((FloatExpr::Neg(Box::new(inner)), n))
        }
        UnaryOperator::Plus => bind_float(expr, input),
        _ => None,
    }
}

fn bind_float_compound(expr: &Expr, input: &Schema) -> Option<(FloatExpr, bool)> {
    match expr {
        Expr::Cast {
            expr, data_type, ..
        } if is_double_type(data_type) => bind_cast_double(expr, input),
        Expr::UnaryOp { op, expr } => bind_float_unary(*op, expr, input),
        Expr::BinaryOp { left, op, right } => bind_float_binary(left, op, right, input),
        Expr::Function(func) => bind_float_func(func, input),
        _ => None,
    }
}

fn bind_cast_double(expr: &Expr, input: &Schema) -> Option<(FloatExpr, bool)> {
    if let Some(name) = column_ident(expr) {
        let (idx, field) = lookup_col(input, &name)?;
        return match field.data_type() {
            DataType::Float64 => Some((FloatExpr::Col(idx), field.is_nullable())),
            DataType::Int64 => Some((FloatExpr::CastInt(idx), field.is_nullable())),
            _ => None,
        };
    }
    bind_float(expr, input)
}

fn map_bin_arith(op: &BinaryOperator) -> Option<BinArith> {
    match op {
        BinaryOperator::Plus => Some(BinArith::Add),
        BinaryOperator::Minus => Some(BinArith::Sub),
        BinaryOperator::Multiply => Some(BinArith::Mul),
        BinaryOperator::Divide => Some(BinArith::Div),
        _ => None,
    }
}

fn bind_float_binary(
    left: &Expr,
    op: &BinaryOperator,
    right: &Expr,
    input: &Schema,
) -> Option<(FloatExpr, bool)> {
    let arith = map_bin_arith(op)?;
    let (l, ln) = bind_float(left, input)?;
    let (r, rn) = bind_float(right, input)?;
    Some((
        FloatExpr::Binary {
            op: arith,
            left: Box::new(l),
            right: Box::new(r),
        },
        ln || rn,
    ))
}

fn bind_float_func(func: &Function, input: &Schema) -> Option<(FloatExpr, bool)> {
    let (name, arg) = single_func_arg(func)?;
    let (inner, n) = bind_float(arg, input)?;
    let wrapped = match name.to_ascii_lowercase().as_str() {
        "abs" => FloatExpr::Abs(Box::new(inner)),
        "sqrt" => FloatExpr::Sqrt(Box::new(inner)),
        "ln" => FloatExpr::Ln(Box::new(inner)),
        "exp" => FloatExpr::Exp(Box::new(inner)),
        _ => return None,
    };
    Some((wrapped, n))
}

fn map_ord_cmp(op: &BinaryOperator) -> Option<CmpOp> {
    match op {
        BinaryOperator::Lt => Some(CmpOp::Lt),
        BinaryOperator::LtEq => Some(CmpOp::LtEq),
        BinaryOperator::Gt => Some(CmpOp::Gt),
        BinaryOperator::GtEq => Some(CmpOp::GtEq),
        _ => None,
    }
}

fn map_cmp_op(op: &BinaryOperator) -> Option<CmpOp> {
    match op {
        BinaryOperator::Eq => Some(CmpOp::Eq),
        BinaryOperator::NotEq => Some(CmpOp::NotEq),
        other => map_ord_cmp(other),
    }
}

fn bind_bool_binary(
    left: &Expr,
    op: &BinaryOperator,
    right: &Expr,
    input: &Schema,
) -> Option<BoolExpr> {
    match op {
        BinaryOperator::And => Some(BoolExpr::And(
            Box::new(bind_bool(left, input)?),
            Box::new(bind_bool(right, input)?),
        )),
        BinaryOperator::Or => Some(BoolExpr::Or(
            Box::new(bind_bool(left, input)?),
            Box::new(bind_bool(right, input)?),
        )),
        other => bind_cmp(left, other, right, input),
    }
}

fn bind_bool(expr: &Expr, input: &Schema) -> Option<BoolExpr> {
    match unwrap_nested(expr) {
        Expr::UnaryOp {
            op: UnaryOperator::Not,
            expr,
        } => Some(BoolExpr::Not(Box::new(bind_bool(expr, input)?))),
        Expr::BinaryOp { left, op, right } => bind_bool_binary(left, op, right, input),
        _ => None,
    }
}

fn bind_cmp(left: &Expr, op: &BinaryOperator, right: &Expr, input: &Schema) -> Option<BoolExpr> {
    let cmp = map_cmp_op(op)?;
    if let (Some((l, _)), Some((r, _))) = (bind_int(left, input), bind_int(right, input)) {
        return Some(BoolExpr::CmpInt {
            op: cmp,
            left: l,
            right: r,
        });
    }
    let (l, _) = bind_float(left, input)?;
    let (r, _) = bind_float(right, input)?;
    Some(BoolExpr::CmpFloat {
        op: cmp,
        left: l,
        right: r,
    })
}

fn eval_unfiltered_col(
    col: &OutputCol,
    batch: &RecordBatch,
    range: &Range<usize>,
    full: bool,
) -> std::result::Result<ArrayRef, EvalFallback> {
    match col {
        OutputCol::PassThrough(idx) => {
            let src = batch.column(*idx);
            Ok(if full {
                Arc::clone(src)
            } else {
                src.slice(range.start, range.len())
            })
        }
        OutputCol::Float(expr) => eval_float_expr_slice(expr, batch, range),
        OutputCol::Int(expr) => eval_int_expr_slice(expr, batch, range),
    }
}

fn eval_unfiltered_chunk(
    bound: &BoundNativeExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> std::result::Result<RecordBatch, EvalFallback> {
    let full = range.start == 0 && range.end == batch.num_rows();
    let arrays = bound
        .cols
        .iter()
        .map(|col| eval_unfiltered_col(col, batch, range, full))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    RecordBatch::try_new(Arc::clone(&bound.schema), arrays).map_err(|_| EvalFallback)
}

fn eval_filtered_col(
    col: &OutputCol,
    batch: &RecordBatch,
    selection: &mut FilterSelection,
) -> std::result::Result<ArrayRef, EvalFallback> {
    match col {
        OutputCol::PassThrough(idx) => filter_pass_through(batch.column(*idx), selection),
        OutputCol::Float(expr) => eval_float_expr_selected(expr, batch, &selection.indices),
        OutputCol::Int(expr) => eval_int_expr_selected(expr, batch, &selection.indices),
    }
}

fn eval_filtered_chunk(
    bound: &BoundNativeExpr,
    pred: &BoolExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> std::result::Result<Option<RecordBatch>, EvalFallback> {
    let mut selection = eval_filter_selection(pred, batch, range)?;
    if selection.is_empty() {
        return Ok(None);
    }
    let mut arrays = Vec::with_capacity(bound.cols.len());
    for col in &bound.cols {
        arrays.push(eval_filtered_col(col, batch, &mut selection)?);
    }
    RecordBatch::try_new(Arc::clone(&bound.schema), arrays)
        .map(Some)
        .map_err(|_| EvalFallback)
}

fn eval_chunk(
    bound: &BoundNativeExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> std::result::Result<Option<RecordBatch>, EvalFallback> {
    match &bound.filter {
        Some(pred) => eval_filtered_chunk(bound, pred, batch, range),
        None => eval_unfiltered_chunk(bound, batch, range).map(Some),
    }
}

fn build_chunks(records: &[RecordBatch]) -> Vec<(usize, Range<usize>)> {
    let mut chunks = Vec::new();
    for (b_idx, batch) in records.iter().enumerate() {
        let rows = batch.num_rows();
        for start in (0..rows).step_by(CHUNK_ROWS) {
            chunks.push((b_idx, start..(start + CHUNK_ROWS).min(rows)));
        }
    }
    chunks
}

fn execute_serial(
    bound: &BoundNativeExpr,
    records: &[RecordBatch],
) -> std::result::Result<(Vec<RecordBatch>, SchemaRef), EvalFallback> {
    let chunks = build_chunks(records);
    let mut out = Vec::with_capacity(chunks.len());
    for (b_idx, range) in chunks {
        if let Some(rec) = eval_chunk(bound, &records[b_idx], &range)? {
            out.push(rec);
        }
    }
    Ok((out, Arc::clone(&bound.schema)))
}

async fn execute_parallel_async(
    bound: Arc<BoundNativeExpr>,
    records: Arc<[RecordBatch]>,
    lanes: usize,
) -> std::result::Result<(Vec<RecordBatch>, SchemaRef), EvalFallback> {
    let chunks = build_chunks(&records);
    if chunks.len() < 2 {
        return execute_serial(&bound, &records);
    }
    let worker_count = lanes.min(chunks.len());
    let per_worker = chunks.len().div_ceil(worker_count);
    let groups: Vec<Vec<(usize, Range<usize>)>> = chunks
        .chunks(per_worker)
        .map(<[(usize, Range<usize>)]>::to_vec)
        .collect();
    let handles: Vec<_> = groups
        .into_iter()
        .map(|group| {
            let bound = Arc::clone(&bound);
            let records = Arc::clone(&records);
            tokio::task::spawn_blocking(move || eval_chunk_group(&bound, &records, &group))
        })
        .collect();
    let mut out = Vec::with_capacity(chunks.len());
    for handle in handles {
        let part = handle.await.map_err(|_| EvalFallback)??;
        out.extend(part);
    }
    Ok((out, Arc::clone(&bound.schema)))
}

fn eval_chunk_group(
    bound: &BoundNativeExpr,
    records: &[RecordBatch],
    group: &[(usize, Range<usize>)],
) -> std::result::Result<Vec<RecordBatch>, EvalFallback> {
    let mut local = Vec::with_capacity(group.len());
    for (b_idx, range) in group {
        if let Some(rec) = eval_chunk(bound, &records[*b_idx], range)? {
            local.push(rec);
        }
    }
    Ok(local)
}
