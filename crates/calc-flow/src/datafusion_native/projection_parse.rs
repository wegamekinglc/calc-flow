//! Infallible `DataFusion` `LogicalPlan` expression binder for
//! `CalcFlowNativeProjectionExec` (projections + optional `WHERE` filters).

use datafusion::{
    arrow::datatypes::{DataType, FieldRef, Schema},
    common::{Column, ExprSchema, ScalarValue},
    logical_expr::{
        BinaryExpr, Cast, Expr, ExprSchemable, Operator,
        expr::{Case, InList, ScalarFunction},
    },
};

use crate::operator::expression::native_batch::ir::{
    BinArith, BoolExpr, CmpOp, Float32Expr, FloatExpr, InListKind, Int32Expr, IntArith, IntExpr,
    NullCheckTarget, UIntArith, UIntExpr, Utf8Expr,
};

use super::{AffineOp, ProjColumn};

pub(super) fn unwrap_alias(mut expr: &Expr) -> &Expr {
    while let Expr::Alias(alias) = expr {
        expr = &alias.expr;
    }
    expr
}

pub(super) fn column_index(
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

fn resolve_f64_column(
    inner: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<ProjColumn> {
    if let Some((index, op)) = parse_affine(inner, scan_projection, input_schema)
        && input_schema.field(index).data_type() == &DataType::Float64
    {
        return Some(ProjColumn::Affine { index, op });
    }
    parse_float_expr(inner, scan_projection, input_schema).map(ProjColumn::Float)
}

fn resolve_typed_column(
    inner: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
    out_type: &DataType,
) -> Option<ProjColumn> {
    match out_type {
        DataType::Float64 => resolve_f64_column(inner, scan_projection, input_schema),
        DataType::Float32 => {
            parse_f32_expr(inner, scan_projection, input_schema).map(ProjColumn::Float32)
        }
        DataType::Int64 => {
            parse_i64_expr(inner, scan_projection, input_schema).map(ProjColumn::Int64)
        }
        DataType::Int32 => {
            parse_i32_expr(inner, scan_projection, input_schema).map(ProjColumn::Int32)
        }
        DataType::UInt64 => {
            parse_u64_expr(inner, scan_projection, input_schema).map(ProjColumn::UInt64)
        }
        DataType::Boolean => {
            parse_bool_expr(inner, scan_projection, input_schema).map(ProjColumn::Bool)
        }
        DataType::Utf8 => {
            parse_utf8_expr(inner, scan_projection, input_schema).map(ProjColumn::Utf8)
        }
        _ => None,
    }
}

pub(super) fn resolve_column(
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
    resolve_typed_column(inner, scan_projection, input_schema, out_type)
}

fn is_null_scalar(expr: &Expr) -> bool {
    matches!(
        unwrap_alias(expr),
        Expr::Literal(
            ScalarValue::Null
                | ScalarValue::Float64(None)
                | ScalarValue::Float32(None)
                | ScalarValue::Int64(None)
                | ScalarValue::Int32(None)
                | ScalarValue::Boolean(None)
                | ScalarValue::Utf8(None)
                | ScalarValue::Utf8View(None)
                | ScalarValue::LargeUtf8(None),
            _
        )
    )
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
        Expr::Literal(ScalarValue::Int32(Some(value)), _) => Some(f64::from(*value)),
        _ => None,
    }
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "SQL Float32 cast narrows literal constants to IEEE-754 f32"
)]
fn extract_f32_literal(expr: &Expr) -> Option<f32> {
    match unwrap_alias(expr) {
        Expr::Cast(Cast { expr, field }) if field.data_type() == &DataType::Float32 => {
            extract_f32_literal(expr)
        }
        Expr::Literal(ScalarValue::Float32(Some(v)), _) => Some(*v),
        Expr::Literal(ScalarValue::Float64(Some(v)), _) => Some(*v as f32),
        _ => None,
    }
}

fn extract_i64_literal(expr: &Expr) -> Option<i64> {
    match unwrap_alias(expr) {
        Expr::Cast(Cast { expr, field }) if field.data_type() == &DataType::Int64 => {
            extract_i64_literal(expr)
        }
        Expr::Literal(ScalarValue::Int64(Some(v)), _) => Some(*v),
        Expr::Literal(ScalarValue::Int32(Some(v)), _) => Some(i64::from(*v)),
        _ => None,
    }
}

fn extract_u64_literal(expr: &Expr) -> Option<u64> {
    match unwrap_alias(expr) {
        Expr::Cast(Cast { expr, field }) if field.data_type() == &DataType::UInt64 => {
            extract_u64_literal(expr)
        }
        Expr::Literal(ScalarValue::UInt64(Some(v)), _) => Some(*v),
        Expr::Literal(ScalarValue::UInt32(Some(v)), _) => Some(u64::from(*v)),
        Expr::Literal(ScalarValue::Int64(Some(v)), _) => u64::try_from(*v).ok(),
        Expr::Literal(ScalarValue::Int32(Some(v)), _) => u64::try_from(*v).ok(),
        _ => None,
    }
}

fn extract_i32_literal(expr: &Expr) -> Option<i32> {
    match unwrap_alias(expr) {
        Expr::Cast(Cast { expr, field }) if field.data_type() == &DataType::Int32 => {
            extract_i32_literal(expr)
        }
        Expr::Literal(ScalarValue::Int32(Some(v)), _) => Some(*v),
        _ => None,
    }
}

fn extract_utf8_literal(expr: &Expr) -> Option<String> {
    match unwrap_alias(expr) {
        Expr::Literal(
            ScalarValue::Utf8(Some(s))
            | ScalarValue::Utf8View(Some(s))
            | ScalarValue::LargeUtf8(Some(s)),
            _,
        ) => Some(s.clone()),
        _ => None,
    }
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

const fn map_cmp_op(op: Operator) -> Option<CmpOp> {
    match op {
        Operator::Eq => Some(CmpOp::Eq),
        Operator::NotEq => Some(CmpOp::NotEq),
        Operator::Lt => Some(CmpOp::Lt),
        Operator::LtEq => Some(CmpOp::LtEq),
        Operator::Gt => Some(CmpOp::Gt),
        Operator::GtEq => Some(CmpOp::GtEq),
        _ => None,
    }
}

// ---------- Infallible Float64 ----------

fn parse_float_col(
    name: &str,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<FloatExpr> {
    let idx = column_index(name, scan_projection, input_schema)?;
    (input_schema.field(idx).data_type() == &DataType::Float64).then_some(FloatExpr::Col(idx))
}

// A native projection has one scan. Use the same name lookup as column_index
// to let DataFusion infer types without cloning the schema or reading rows.
#[derive(Debug)]
struct ProjectionSchema<'a>(&'a Schema);

impl ExprSchema for ProjectionSchema<'_> {
    fn field_from_column(&self, col: &Column) -> datafusion::common::Result<&FieldRef> {
        Ok(&self.0.fields()[self.0.index_of(col.name())?])
    }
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
    // Integer literals can be converted for a floating parent, but arithmetic
    // on two integer expressions must use the original integer semantics.
    // Columns and already-checked binary children prove the common hot path.
    if !matches!(lhs, FloatExpr::Col(_) | FloatExpr::Binary { .. })
        && !matches!(rhs, FloatExpr::Col(_) | FloatExpr::Binary { .. })
    {
        let schema = ProjectionSchema(input_schema);
        if left.get_type(&schema).ok()? != DataType::Float64
            && right.get_type(&schema).ok()? != DataType::Float64
        {
            return None;
        }
    }
    Some(FloatExpr::Binary {
        op: arith,
        left: Box::new(lhs),
        right: Box::new(rhs),
    })
}

fn parse_float_compound(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<FloatExpr> {
    match expr {
        Expr::Negative(inner) => parse_float_expr(inner, scan_projection, input_schema)
            .map(|e| FloatExpr::Neg(Box::new(e))),
        Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
            parse_float_binary(left, *op, right, scan_projection, input_schema)
        }
        Expr::ScalarFunction(func) => parse_float_udf(func, scan_projection, input_schema),
        Expr::Case(case) => parse_float_case(case, scan_projection, input_schema),
        other => extract_f64_literal(other).map(FloatExpr::Lit),
    }
}

fn parse_float_expr(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<FloatExpr> {
    if is_null_scalar(expr) {
        return Some(FloatExpr::Null);
    }
    match unwrap_alias(expr) {
        Expr::Column(col) => parse_float_col(col.name(), scan_projection, input_schema),
        Expr::Cast(Cast { expr, field }) if field.data_type() == &DataType::Float64 => {
            parse_float_cast(expr, scan_projection, input_schema)
        }
        other => parse_float_compound(other, scan_projection, input_schema),
    }
}

fn parse_float_cast_col(idx: usize, dt: &DataType) -> Option<FloatExpr> {
    match dt {
        DataType::Float64 => Some(FloatExpr::Col(idx)),
        DataType::Float32 => Some(FloatExpr::CastFloat32(idx)),
        DataType::Int64 => Some(FloatExpr::CastInt(idx)),
        DataType::Int32 => Some(FloatExpr::CastInt32(idx)),
        DataType::UInt64 => Some(FloatExpr::CastUInt64(idx)),
        DataType::UInt32 => Some(FloatExpr::CastUInt32(idx)),
        _ => None,
    }
}

fn parse_float_cast(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<FloatExpr> {
    if is_null_scalar(expr) {
        return Some(FloatExpr::Null);
    }
    if let Expr::Column(col) = unwrap_alias(expr) {
        let idx = column_index(col.name(), scan_projection, input_schema)?;
        return parse_float_cast_col(idx, input_schema.field(idx).data_type());
    }
    if let Some(f32_e) = parse_f32_expr(expr, scan_projection, input_schema) {
        return Some(FloatExpr::CastF32Expr(Box::new(f32_e)));
    }
    extract_f64_literal(expr).map(FloatExpr::Lit)
}

fn parse_float_unary_udf(
    name: &str,
    arg: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<FloatExpr> {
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

fn parse_float_udf(
    func: &ScalarFunction,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<FloatExpr> {
    let name = func.name();
    if name.eq_ignore_ascii_case("coalesce") && !func.args.is_empty() {
        let args = func
            .args
            .iter()
            .map(|a| parse_float_expr(a, scan_projection, input_schema))
            .collect::<Option<Vec<_>>>()?;
        return Some(FloatExpr::Coalesce(args));
    }
    let [arg] = func.args.as_slice() else {
        return None;
    };
    parse_float_unary_udf(name, arg, scan_projection, input_schema)
}

fn parse_case_cond(
    operand: Option<&Expr>,
    when: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<BoolExpr> {
    match operand {
        None => parse_bool_expr(when, scan_projection, input_schema),
        Some(op) => parse_cmp_expr(op, Operator::Eq, when, scan_projection, input_schema),
    }
}

fn parse_float_case(
    case: &Case,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<FloatExpr> {
    if case.when_then_expr.is_empty() {
        return None;
    }
    let mut branches = Vec::with_capacity(case.when_then_expr.len());
    for (w, t) in &case.when_then_expr {
        let cond = parse_case_cond(case.expr.as_deref(), w, scan_projection, input_schema)?;
        let val = parse_float_expr(t, scan_projection, input_schema)?;
        branches.push((cond, val));
    }
    let else_expr = match case.else_expr.as_deref() {
        None => None,
        Some(e) => Some(Box::new(parse_float_expr(
            e,
            scan_projection,
            input_schema,
        )?)),
    };
    Some(FloatExpr::Case {
        branches,
        else_expr,
    })
}

// ---------- Infallible Float32 ----------

fn parse_f32_compound(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<Float32Expr> {
    match expr {
        Expr::Negative(inner) => parse_f32_expr(inner, scan_projection, input_schema)
            .map(|e| Float32Expr::Neg(Box::new(e))),
        Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
            let arith = map_bin_arith(*op)?;
            let lhs = parse_f32_expr(left, scan_projection, input_schema)?;
            let rhs = parse_f32_expr(right, scan_projection, input_schema)?;
            Some(Float32Expr::Binary {
                op: arith,
                left: Box::new(lhs),
                right: Box::new(rhs),
            })
        }
        other => extract_f32_literal(other).map(Float32Expr::Lit),
    }
}

fn parse_f32_expr(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<Float32Expr> {
    if is_null_scalar(expr) {
        return Some(Float32Expr::Null);
    }
    match unwrap_alias(expr) {
        Expr::Column(col) => {
            let idx = column_index(col.name(), scan_projection, input_schema)?;
            (input_schema.field(idx).data_type() == &DataType::Float32)
                .then_some(Float32Expr::Col(idx))
        }
        Expr::Cast(Cast { expr, field }) if field.data_type() == &DataType::Float32 => {
            parse_f32_cast(expr, scan_projection, input_schema)
        }
        other => parse_f32_compound(other, scan_projection, input_schema),
    }
}

fn parse_f32_cast(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<Float32Expr> {
    if let Expr::Column(col) = unwrap_alias(expr) {
        let idx = column_index(col.name(), scan_projection, input_schema)?;
        return match input_schema.field(idx).data_type() {
            DataType::Float32 => Some(Float32Expr::Col(idx)),
            DataType::Int32 => Some(Float32Expr::CastInt32(idx)),
            DataType::Int64 => Some(Float32Expr::CastInt64(idx)),
            DataType::Float64 => Some(Float32Expr::CastFloat64(Box::new(FloatExpr::Col(idx)))),
            _ => None,
        };
    }
    if let Some(f64_e) = parse_float_expr(expr, scan_projection, input_schema) {
        return Some(Float32Expr::CastFloat64(Box::new(f64_e)));
    }
    extract_f32_literal(expr).map(Float32Expr::Lit)
}

// ---------- Infallible Int leaves, modulo, bitwise & Utf8 ----------

fn parse_infallible_i64_col(
    name: &str,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<IntExpr> {
    let idx = column_index(name, scan_projection, input_schema)?;
    match input_schema.field(idx).data_type() {
        DataType::Int64 => Some(IntExpr::Col(idx)),
        DataType::Int32 => Some(IntExpr::CastInt32(idx)),
        DataType::UInt32 => Some(IntExpr::CastUInt32(idx)),
        _ => None,
    }
}

fn parse_infallible_i64(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<IntExpr> {
    if is_null_scalar(expr) {
        return Some(IntExpr::Null);
    }
    match unwrap_alias(expr) {
        Expr::Column(col) => parse_infallible_i64_col(col.name(), scan_projection, input_schema),
        Expr::Cast(Cast { expr, field }) if field.data_type() == &DataType::Int64 => {
            parse_infallible_i64(expr, scan_projection, input_schema)
        }
        other => extract_i64_literal(other).map(IntExpr::Lit),
    }
}

fn parse_infallible_i32(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<Int32Expr> {
    if is_null_scalar(expr) {
        return Some(Int32Expr::Null);
    }
    match unwrap_alias(expr) {
        Expr::Column(col) => {
            let idx = column_index(col.name(), scan_projection, input_schema)?;
            (input_schema.field(idx).data_type() == &DataType::Int32).then_some(Int32Expr::Col(idx))
        }
        other => extract_i32_literal(other).map(Int32Expr::Lit),
    }
}

fn parse_i64_modulo(
    left: &Expr,
    right: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<IntExpr> {
    let lhs = parse_i64_expr(left, scan_projection, input_schema)?;
    let d = extract_i64_literal(right)?;
    if matches!(d, 0 | -1) {
        return None;
    }
    Some(IntExpr::Binary {
        op: IntArith::Rem,
        left: Box::new(lhs),
        right: Box::new(IntExpr::Lit(d)),
    })
}

fn parse_i64_coalesce(
    func: &ScalarFunction,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<IntExpr> {
    if !func.name().eq_ignore_ascii_case("coalesce") || func.args.is_empty() {
        return None;
    }
    let args = func
        .args
        .iter()
        .map(|a| parse_i64_expr(a, scan_projection, input_schema))
        .collect::<Option<Vec<_>>>()?;
    Some(IntExpr::Coalesce(args))
}

fn parse_i64_expr(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<IntExpr> {
    if let Some(leaf) = parse_infallible_i64(expr, scan_projection, input_schema) {
        return Some(leaf);
    }
    match unwrap_alias(expr) {
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Modulo,
            right,
        }) => parse_i64_modulo(left, right, scan_projection, input_schema),
        Expr::Case(case) => parse_i64_case(case, scan_projection, input_schema),
        Expr::ScalarFunction(func) => parse_i64_coalesce(func, scan_projection, input_schema),
        _ => None,
    }
}

fn parse_i64_case(
    case: &Case,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<IntExpr> {
    if case.when_then_expr.is_empty() {
        return None;
    }
    let mut branches = Vec::with_capacity(case.when_then_expr.len());
    for (w, t) in &case.when_then_expr {
        let cond = parse_case_cond(case.expr.as_deref(), w, scan_projection, input_schema)?;
        let val = parse_i64_expr(t, scan_projection, input_schema)?;
        branches.push((cond, val));
    }
    let else_expr = match case.else_expr.as_deref() {
        None => None,
        Some(e) => Some(Box::new(parse_i64_expr(e, scan_projection, input_schema)?)),
    };
    Some(IntExpr::Case {
        branches,
        else_expr,
    })
}

fn parse_i32_expr(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<Int32Expr> {
    if let Some(leaf) = parse_infallible_i32(expr, scan_projection, input_schema) {
        return Some(leaf);
    }
    let Expr::BinaryExpr(BinaryExpr {
        left,
        op: Operator::Modulo,
        right,
    }) = unwrap_alias(expr)
    else {
        return None;
    };
    let lhs = parse_i32_expr(left, scan_projection, input_schema)?;
    let d = extract_i32_literal(right)?;
    if matches!(d, 0 | -1) {
        return None;
    }
    Some(Int32Expr::Binary {
        op: IntArith::Rem,
        left: Box::new(lhs),
        right: Box::new(Int32Expr::Lit(d)),
    })
}

fn parse_u64_col(
    name: &str,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<UIntExpr> {
    let idx = column_index(name, scan_projection, input_schema)?;
    (input_schema.field(idx).data_type() == &DataType::UInt64).then_some(UIntExpr::Col(idx))
}

fn parse_u64_binary(
    left: &Expr,
    op: Operator,
    right: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<UIntExpr> {
    match op {
        Operator::BitwiseAnd => {
            let lhs = parse_u64_expr(left, scan_projection, input_schema)?;
            let rhs = parse_u64_expr(right, scan_projection, input_schema)?;
            Some(UIntExpr::Binary {
                op: UIntArith::BitAnd,
                left: Box::new(lhs),
                right: Box::new(rhs),
            })
        }
        Operator::Modulo => {
            let lhs = parse_u64_expr(left, scan_projection, input_schema)?;
            let d = extract_u64_literal(right)?;
            (d != 0).then(|| UIntExpr::Binary {
                op: UIntArith::Rem,
                left: Box::new(lhs),
                right: Box::new(UIntExpr::Lit(d)),
            })
        }
        _ => None,
    }
}

fn parse_u64_expr(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<UIntExpr> {
    if is_null_scalar(expr) {
        return Some(UIntExpr::Null);
    }
    match unwrap_alias(expr) {
        Expr::Column(col) => parse_u64_col(col.name(), scan_projection, input_schema),
        Expr::Cast(Cast { expr, field }) if field.data_type() == &DataType::UInt64 => {
            parse_u64_expr(expr, scan_projection, input_schema)
        }
        Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
            parse_u64_binary(left, *op, right, scan_projection, input_schema)
        }
        other => extract_u64_literal(other).map(UIntExpr::Lit),
    }
}

fn parse_utf8_coalesce(
    func: &ScalarFunction,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<Utf8Expr> {
    if !func.name().eq_ignore_ascii_case("coalesce") || func.args.is_empty() {
        return None;
    }
    let args = func
        .args
        .iter()
        .map(|a| parse_utf8_expr(a, scan_projection, input_schema))
        .collect::<Option<Vec<_>>>()?;
    Some(Utf8Expr::Coalesce(args))
}

fn parse_utf8_expr(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<Utf8Expr> {
    if is_null_scalar(expr) {
        return Some(Utf8Expr::Null);
    }
    match unwrap_alias(expr) {
        Expr::Column(col) => {
            let idx = column_index(col.name(), scan_projection, input_schema)?;
            (input_schema.field(idx).data_type() == &DataType::Utf8).then_some(Utf8Expr::Col(idx))
        }
        Expr::Case(case) => parse_utf8_case(case, scan_projection, input_schema),
        Expr::ScalarFunction(func) => parse_utf8_coalesce(func, scan_projection, input_schema),
        other => extract_utf8_literal(other).map(Utf8Expr::Lit),
    }
}

fn parse_utf8_case(
    case: &Case,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<Utf8Expr> {
    if case.when_then_expr.is_empty() {
        return None;
    }
    let mut branches = Vec::with_capacity(case.when_then_expr.len());
    for (w, t) in &case.when_then_expr {
        let cond = parse_case_cond(case.expr.as_deref(), w, scan_projection, input_schema)?;
        let val = parse_utf8_expr(t, scan_projection, input_schema)?;
        branches.push((cond, val));
    }
    let else_expr = match case.else_expr.as_deref() {
        None => None,
        Some(e) => Some(Box::new(parse_utf8_expr(e, scan_projection, input_schema)?)),
    };
    Some(Utf8Expr::Case {
        branches,
        else_expr,
    })
}

fn parse_int_temporal_cmp(
    cmp: CmpOp,
    left: Option<IntExpr>,
    right: Option<IntExpr>,
) -> Option<BoolExpr> {
    Some(BoolExpr::CmpInt {
        op: cmp,
        left: Box::new(left?),
        right: Box::new(right?),
    })
}

fn parse_i32_temporal_cmp(
    cmp: CmpOp,
    left: Option<Int32Expr>,
    right: Option<Int32Expr>,
) -> Option<BoolExpr> {
    Some(BoolExpr::CmpI32 {
        op: cmp,
        left: Box::new(left?),
        right: Box::new(right?),
    })
}

fn parse_temporal_cmp(
    cmp: CmpOp,
    left: &Expr,
    right: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<BoolExpr> {
    let schema = ProjectionSchema(input_schema);
    let lt = left.get_type(&schema).ok()?;
    if lt != right.get_type(&schema).ok()? {
        return None;
    }
    match lt {
        DataType::Timestamp(unit, _) => parse_int_temporal_cmp(
            cmp,
            parse_ts_leaf(left, unit, scan_projection, input_schema),
            parse_ts_leaf(right, unit, scan_projection, input_schema),
        ),
        DataType::Date64 => parse_int_temporal_cmp(
            cmp,
            parse_date64_leaf(left, scan_projection, input_schema),
            parse_date64_leaf(right, scan_projection, input_schema),
        ),
        DataType::Date32 => parse_i32_temporal_cmp(
            cmp,
            parse_date32_leaf(left, scan_projection, input_schema),
            parse_date32_leaf(right, scan_projection, input_schema),
        ),
        _ => None,
    }
}

fn parse_ts_scalar(
    scalar: &ScalarValue,
    unit: datafusion::arrow::datatypes::TimeUnit,
) -> Option<IntExpr> {
    use datafusion::arrow::datatypes::TimeUnit;
    let val = match (scalar, unit) {
        (ScalarValue::TimestampSecond(v, _), TimeUnit::Second)
        | (ScalarValue::TimestampMillisecond(v, _), TimeUnit::Millisecond)
        | (ScalarValue::TimestampMicrosecond(v, _), TimeUnit::Microsecond)
        | (ScalarValue::TimestampNanosecond(v, _), TimeUnit::Nanosecond) => *v,
        _ => return None,
    };
    Some(val.map_or(IntExpr::Null, IntExpr::Lit))
}

fn parse_ts_leaf(
    expr: &Expr,
    unit: datafusion::arrow::datatypes::TimeUnit,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<IntExpr> {
    match unwrap_alias(expr) {
        Expr::Column(c) => {
            let idx = column_index(c.name(), scan_projection, input_schema)?;
            matches!(input_schema.field(idx).data_type(), DataType::Timestamp(u, _) if *u == unit)
                .then_some(IntExpr::TimestampCol(idx, unit))
        }
        Expr::Literal(scalar, _) => parse_ts_scalar(scalar, unit),
        _ => None,
    }
}

fn parse_date64_leaf(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<IntExpr> {
    match unwrap_alias(expr) {
        Expr::Column(c) => {
            let idx = column_index(c.name(), scan_projection, input_schema)?;
            (input_schema.field(idx).data_type() == &DataType::Date64)
                .then_some(IntExpr::Date64Col(idx))
        }
        Expr::Literal(ScalarValue::Date64(v), _) => Some(v.map_or(IntExpr::Null, IntExpr::Lit)),
        _ => None,
    }
}

fn parse_date32_leaf(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<Int32Expr> {
    match unwrap_alias(expr) {
        Expr::Column(c) => {
            let idx = column_index(c.name(), scan_projection, input_schema)?;
            (input_schema.field(idx).data_type() == &DataType::Date32)
                .then_some(Int32Expr::Date32Col(idx))
        }
        Expr::Literal(ScalarValue::Date32(v), _) => Some(v.map_or(Int32Expr::Null, Int32Expr::Lit)),
        _ => None,
    }
}

// ---------- Infallible Bool (WHERE filters & Bool projections) ----------

pub(crate) fn parse_filters(
    predicates: &[&Expr],
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Result<Option<BoolExpr>, ()> {
    if predicates.is_empty() {
        return Ok(None);
    }
    let mut combined = parse_bool_expr(predicates[0], scan_projection, input_schema).ok_or(())?;
    for pred in &predicates[1..] {
        let next = parse_bool_expr(pred, scan_projection, input_schema).ok_or(())?;
        combined = BoolExpr::And(Box::new(combined), Box::new(next));
    }
    Ok(Some(combined))
}

fn parse_bool_compound(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<BoolExpr> {
    match expr {
        Expr::IsNull(inner) => Some(BoolExpr::IsNull {
            target: parse_null_target(inner, scan_projection, input_schema)?,
            negated: false,
        }),
        Expr::IsNotNull(inner) => Some(BoolExpr::IsNull {
            target: parse_null_target(inner, scan_projection, input_schema)?,
            negated: true,
        }),
        Expr::InList(list) => parse_in_list(list, scan_projection, input_schema),
        Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
            parse_bool_binary(left, *op, right, scan_projection, input_schema)
        }
        _ => None,
    }
}

pub(super) fn parse_bool_expr(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<BoolExpr> {
    match unwrap_alias(expr) {
        Expr::Column(col) => {
            let idx = column_index(col.name(), scan_projection, input_schema)?;
            (input_schema.field(idx).data_type() == &DataType::Boolean)
                .then_some(BoolExpr::Col(idx))
        }
        Expr::Literal(ScalarValue::Boolean(b), _) => Some(BoolExpr::Lit(*b)),
        Expr::Not(inner) => parse_bool_expr(inner, scan_projection, input_schema)
            .map(|b| BoolExpr::Not(Box::new(b))),
        other => parse_bool_compound(other, scan_projection, input_schema),
    }
}

fn parse_null_target(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<NullCheckTarget> {
    if let Expr::Column(col) = unwrap_alias(expr) {
        let idx = column_index(col.name(), scan_projection, input_schema)?;
        return crate::batch::supports_chunked_nulls(input_schema.field(idx).data_type())
            .then_some(NullCheckTarget::Col(idx));
    }
    if let Some(e) = parse_float_expr(expr, scan_projection, input_schema) {
        return Some(NullCheckTarget::Float(Box::new(e)));
    }
    if let Some(e) = parse_f32_expr(expr, scan_projection, input_schema) {
        return Some(NullCheckTarget::Float32(Box::new(e)));
    }
    parse_bool_expr(expr, scan_projection, input_schema).map(|e| NullCheckTarget::Bool(Box::new(e)))
}

fn parse_bool_binary(
    left: &Expr,
    op: Operator,
    right: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<BoolExpr> {
    match op {
        Operator::And => Some(BoolExpr::And(
            Box::new(parse_bool_expr(left, scan_projection, input_schema)?),
            Box::new(parse_bool_expr(right, scan_projection, input_schema)?),
        )),
        Operator::Or => Some(BoolExpr::Or(
            Box::new(parse_bool_expr(left, scan_projection, input_schema)?),
            Box::new(parse_bool_expr(right, scan_projection, input_schema)?),
        )),
        other => parse_cmp_expr(left, other, right, scan_projection, input_schema),
    }
}

fn parse_cmp_expr(
    left: &Expr,
    op: Operator,
    right: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<BoolExpr> {
    let cmp = map_cmp_op(op)?;
    if let Some(temporal) = parse_temporal_cmp(cmp, left, right, scan_projection, input_schema) {
        return Some(temporal);
    }
    if let (Some(l), Some(r)) = (
        parse_utf8_expr(left, scan_projection, input_schema),
        parse_utf8_expr(right, scan_projection, input_schema),
    ) {
        return Some(BoolExpr::CmpUtf8 {
            op: cmp,
            left: Box::new(l),
            right: Box::new(r),
        });
    }
    if let Some(u64_cmp) = parse_u64_cmp_expr(cmp, left, right, scan_projection, input_schema) {
        return Some(u64_cmp);
    }
    if let (Some(l), Some(r)) = (
        parse_i32_expr(left, scan_projection, input_schema),
        parse_i32_expr(right, scan_projection, input_schema),
    ) {
        return Some(BoolExpr::CmpI32 {
            op: cmp,
            left: Box::new(l),
            right: Box::new(r),
        });
    }
    if let (Some(l), Some(r)) = (
        parse_i64_expr(left, scan_projection, input_schema),
        parse_i64_expr(right, scan_projection, input_schema),
    ) {
        return Some(BoolExpr::CmpInt {
            op: cmp,
            left: Box::new(l),
            right: Box::new(r),
        });
    }
    parse_float_cmp_expr(cmp, left, right, scan_projection, input_schema)
}

fn extract_decimal20_u64(expr: &Expr) -> Option<u64> {
    match unwrap_alias(expr) {
        Expr::Literal(ScalarValue::Decimal128(Some(value), 20, 0), _) => u64::try_from(*value).ok(),
        Expr::Cast(Cast { expr, field }) if field.data_type() == &DataType::Decimal128(20, 0) => {
            extract_u64_literal(expr)
        }
        _ => None,
    }
}

fn extract_decimal20_u64_col(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<usize> {
    let Expr::Cast(Cast { expr: inner, field }) = unwrap_alias(expr) else {
        return None;
    };
    if field.data_type() != &DataType::Decimal128(20, 0) {
        return None;
    }
    let Expr::Column(col) = unwrap_alias(inner) else {
        return None;
    };
    let idx = column_index(col.name(), scan_projection, input_schema)?;
    (input_schema.field(idx).data_type() == &DataType::UInt64).then_some(idx)
}

fn parse_decimal20_u64_modulo(
    expr: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<UIntExpr> {
    let Expr::BinaryExpr(BinaryExpr {
        left,
        op: Operator::Modulo,
        right,
    }) = unwrap_alias(expr)
    else {
        return None;
    };
    let divisor = extract_decimal20_u64(right).filter(|&d| d != 0)?;
    let idx = extract_decimal20_u64_col(left, scan_projection, input_schema)?;
    let (op, operand) = if divisor.is_power_of_two() {
        (UIntArith::BitAnd, divisor - 1)
    } else {
        (UIntArith::Rem, divisor)
    };
    Some(UIntExpr::Binary {
        op,
        left: Box::new(UIntExpr::Col(idx)),
        right: Box::new(UIntExpr::Lit(operand)),
    })
}

fn parse_u64_cmp_expr(
    cmp: CmpOp,
    left: &Expr,
    right: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<BoolExpr> {
    // Handle pre-optimizer DataFusion Decimal128(20, 0) coercion of UInt64 % int_lit = int_lit.
    if let (Some(l), Some(r)) = (
        parse_decimal20_u64_modulo(left, scan_projection, input_schema),
        extract_decimal20_u64(right),
    ) {
        return Some(BoolExpr::CmpU64 {
            op: cmp,
            left: Box::new(l),
            right: Box::new(UIntExpr::Lit(r)),
        });
    }
    if let (Some(l), Some(r)) = (
        extract_decimal20_u64(left),
        parse_decimal20_u64_modulo(right, scan_projection, input_schema),
    ) {
        return Some(BoolExpr::CmpU64 {
            op: cmp,
            left: Box::new(UIntExpr::Lit(l)),
            right: Box::new(r),
        });
    }
    // In pre-coercion LogicalPlans, `sequence % 4 = 0` appears as
    // `UInt64 % Int64(4) = Int64(0)`. Parse both sides as unsigned when at
    // least one side references a UInt64 column and literals are non-negative.
    let l = parse_u64_expr(left, scan_projection, input_schema)?;
    let r = parse_u64_expr(right, scan_projection, input_schema)?;
    if matches!(l, UIntExpr::Lit(_) | UIntExpr::Null)
        && matches!(r, UIntExpr::Lit(_) | UIntExpr::Null)
    {
        return None;
    }
    Some(BoolExpr::CmpU64 {
        op: cmp,
        left: Box::new(l),
        right: Box::new(r),
    })
}

fn parse_float_cmp_expr(
    cmp: CmpOp,
    left: &Expr,
    right: &Expr,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<BoolExpr> {
    if let (Some(l), Some(r)) = (
        parse_f32_expr(left, scan_projection, input_schema),
        parse_f32_expr(right, scan_projection, input_schema),
    ) {
        return Some(BoolExpr::CmpF32 {
            op: cmp,
            left: Box::new(l),
            right: Box::new(r),
        });
    }
    let l = parse_float_expr(left, scan_projection, input_schema)?;
    let r = parse_float_expr(right, scan_projection, input_schema)?;
    Some(BoolExpr::CmpFloat {
        op: cmp,
        left: Box::new(l),
        right: Box::new(r),
    })
}

fn parse_in_utf8(target: Utf8Expr, list: &[Expr], negated: bool) -> Option<BoolExpr> {
    let mut values = Vec::with_capacity(list.len());
    let mut has_null = false;
    for item in list {
        if is_null_scalar(item) {
            has_null = true;
        } else {
            values.push(extract_utf8_literal(item)?);
        }
    }
    Some(BoolExpr::InList {
        list: InListKind::Utf8 {
            expr: Box::new(target),
            values,
            has_null,
        },
        negated,
    })
}

fn parse_in_i64(target: IntExpr, list: &[Expr], negated: bool) -> Option<BoolExpr> {
    let mut values = Vec::with_capacity(list.len());
    let mut has_null = false;
    for item in list {
        if is_null_scalar(item) {
            has_null = true;
        } else {
            values.push(extract_i64_literal(item)?);
        }
    }
    Some(BoolExpr::InList {
        list: InListKind::I64 {
            expr: Box::new(target),
            values,
            has_null,
        },
        negated,
    })
}

fn parse_in_list(
    in_list: &InList,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<BoolExpr> {
    if in_list.list.is_empty() {
        return None;
    }
    if let Some(target) = parse_utf8_expr(&in_list.expr, scan_projection, input_schema) {
        return parse_in_utf8(target, &in_list.list, in_list.negated);
    }
    let target = parse_infallible_i64(&in_list.expr, scan_projection, input_schema)?;
    parse_in_i64(target, &in_list.list, in_list.negated)
}

// ---------- Affine Float64 fast path ----------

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
