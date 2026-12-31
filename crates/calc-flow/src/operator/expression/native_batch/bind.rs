//! SQL AST to typed native batch IR binder.

use std::{collections::BTreeSet, sync::Arc};

use datafusion::{
    arrow::datatypes::{DataType, Field, Schema, SchemaRef},
    sql::sqlparser::ast::{
        BinaryOperator, CaseWhen, CeilFloorKind, DataType as SqlDataType, DateTimeField, Expr,
        Function, FunctionArg, FunctionArgExpr, FunctionArguments, Ident, SelectItem,
        UnaryOperator, Value, WildcardAdditionalOptions,
    },
};

use super::{
    AstSelectItem, NativeExprTemplate,
    eval::norminv,
    ir::{
        BinArith, BoolExpr, BoundNativeExpr, CmpOp, Float32Expr, FloatExpr, FloatMathUnary,
        InListKind, Int32Expr, IntArith, IntExpr, NullCheckTarget, OutputCol, UIntArith, UIntExpr,
        Utf8Expr,
    },
    multi_output::MultiOutput,
};

pub(super) fn parse_select_item(item: &SelectItem, alias: &str) -> Option<AstSelectItem> {
    match item {
        SelectItem::ExprWithAlias { expr, alias } => Some(AstSelectItem::Expr {
            expr: Box::new(expr.clone()),
            alias: ident_name(alias),
        }),
        SelectItem::UnnamedExpr(expr) => {
            let name = column_ident_for_alias(expr, alias)?;
            Some(AstSelectItem::Expr {
                expr: Box::new(expr.clone()),
                alias: name,
            })
        }
        SelectItem::Wildcard(opts) if is_plain_wildcard(opts) => Some(AstSelectItem::Wildcard),
        SelectItem::QualifiedWildcard(kind, opts) if is_plain_wildcard(opts) => {
            is_alias_wildcard(kind, alias).then_some(AstSelectItem::Wildcard)
        }
        _ => None,
    }
}

fn is_plain_wildcard(opts: &WildcardAdditionalOptions) -> bool {
    opts.opt_ilike.is_none()
        && opts.opt_exclude.is_none()
        && opts.opt_except.is_none()
        && opts.opt_replace.is_none()
        && opts.opt_rename.is_none()
}

fn is_alias_wildcard(
    kind: &datafusion::sql::sqlparser::ast::SelectItemQualifiedWildcardKind,
    alias: &str,
) -> bool {
    let datafusion::sql::sqlparser::ast::SelectItemQualifiedWildcardKind::ObjectName(name) = kind
    else {
        return false;
    };
    let [part] = name.0.as_slice() else {
        return false;
    };
    part.as_ident().is_some_and(|id| ident_name(id) == alias)
}

pub(super) fn ident_name(ident: &Ident) -> String {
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

fn column_ident_for_alias(expr: &Expr, alias: &str) -> Option<String> {
    match unwrap_nested(expr) {
        Expr::Identifier(id) => Some(ident_name(id)),
        Expr::CompoundIdentifier(parts) => {
            let [qual, col] = parts.as_slice() else {
                return None;
            };
            (ident_name(qual) == alias).then(|| ident_name(col))
        }
        _ => None,
    }
}

fn column_ident(expr: &Expr) -> Option<String> {
    column_ident_for_alias(expr, "input")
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

pub(super) fn bind_template(
    tpl: &NativeExprTemplate,
    input: &SchemaRef,
    expected_output: Option<&SchemaRef>,
) -> Option<BoundNativeExpr> {
    let filter = match &tpl.filter {
        Some(expr) => Some(bind_bool(expr, input)?.0),
        None => None,
    };
    let (cols, fields, saw_computed) = bind_output_items(&tpl.items, input)?;
    if !(saw_computed || filter.is_some()) {
        return None;
    }
    let schema = resolve_output_schema(fields, input, expected_output)?;
    Some(BoundNativeExpr {
        multi_output: None,
        cols,
        filter,
        schema,
    })
}

impl BoundNativeExpr {
    // A single stage and a fused chain can select different lane counts.
    // Plan shared work once, after the executor has made that choice.
    pub(super) fn for_lanes(self, lanes: usize) -> Self {
        let multi_output = if self.filter.is_none() {
            MultiOutput::bind(&self.cols, lanes).map(Box::new)
        } else {
            None
        };
        Self {
            multi_output,
            ..self
        }
    }
}

fn bind_output_items(
    items: &[AstSelectItem],
    input: &Schema,
) -> Option<(Vec<OutputCol>, Vec<Field>, bool)> {
    let mut cols = Vec::with_capacity(items.len());
    let mut fields = Vec::with_capacity(items.len());
    let mut names = BTreeSet::<String>::new();
    let mut saw_computed = false;
    for item in items {
        match item {
            AstSelectItem::Wildcard => {
                for (idx, field) in input.fields().iter().enumerate() {
                    if !names.insert(field.name().clone()) {
                        return None;
                    }
                    cols.push(OutputCol::PassThrough(idx));
                    fields.push(field.as_ref().clone());
                }
            }
            AstSelectItem::Expr { expr, alias } => {
                if !names.insert(alias.clone()) {
                    return None;
                }
                let (col, field) = bind_output_item(expr.as_ref(), alias, input)?;
                saw_computed |= !matches!(col, OutputCol::PassThrough(_));
                cols.push(col);
                fields.push(field);
            }
        }
    }
    (!cols.is_empty()).then_some((cols, fields, saw_computed))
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

fn bind_output_item(expr: &Expr, alias: &str, input: &Schema) -> Option<(OutputCol, Field)> {
    if let Some(name) = column_ident(expr) {
        let (idx, field) = lookup_col(input, &name)?;
        return Some((OutputCol::PassThrough(idx), field.clone().with_name(alias)));
    }
    if let Some((e, n)) = bind_bool_output(expr, input) {
        return Some((OutputCol::Bool(e), Field::new(alias, DataType::Boolean, n)));
    }
    if let Some((e, n)) = bind_utf8(expr, input) {
        return Some((OutputCol::Utf8(e), Field::new(alias, DataType::Utf8, n)));
    }
    bind_numeric_output_item(expr, alias, input)
}

fn bind_numeric_output_item(
    expr: &Expr,
    alias: &str,
    input: &Schema,
) -> Option<(OutputCol, Field)> {
    if let Some((e, n)) = bind_int32(expr, input) {
        return Some((OutputCol::Int32(e), Field::new(alias, DataType::Int32, n)));
    }
    if let Some((e, n)) = bind_int(expr, input) {
        return Some((OutputCol::Int(e), Field::new(alias, DataType::Int64, n)));
    }
    if let Some((e, n)) = bind_float32(expr, input) {
        return Some((
            OutputCol::Float32(e),
            Field::new(alias, DataType::Float32, n),
        ));
    }
    let (e, n) = bind_float(expr, input)?;
    Some((OutputCol::Float(e), Field::new(alias, DataType::Float64, n)))
}

fn is_null_literal(expr: &Expr) -> bool {
    matches!(unwrap_nested(expr), Expr::Value(v) if matches!(v.value, Value::Null))
}

fn is_double_type(ty: &SqlDataType) -> bool {
    matches!(
        ty,
        SqlDataType::Double(_) | SqlDataType::DoublePrecision | SqlDataType::Float8
    )
}

fn is_float32_type(ty: &SqlDataType) -> bool {
    matches!(
        ty,
        SqlDataType::Float(datafusion::sql::sqlparser::ast::ExactNumberInfo::None)
            | SqlDataType::Float4
            | SqlDataType::Real
    )
}

fn is_int64_type(ty: &SqlDataType) -> bool {
    matches!(ty, SqlDataType::BigInt(_) | SqlDataType::Int8(_))
}

fn is_uint64_type(ty: &SqlDataType) -> bool {
    matches!(
        ty,
        SqlDataType::BigIntUnsigned(_)
            | SqlDataType::UBigInt
            | SqlDataType::Int8Unsigned(_)
            | SqlDataType::UInt64
    )
}

fn is_int32_type(ty: &SqlDataType) -> bool {
    matches!(
        ty,
        SqlDataType::Int(_) | SqlDataType::Integer(_) | SqlDataType::Int4(_)
    )
}

fn is_bool_type(ty: &SqlDataType) -> bool {
    matches!(ty, SqlDataType::Boolean | SqlDataType::Bool)
}

fn is_utf8_type(ty: &SqlDataType) -> bool {
    matches!(
        ty,
        SqlDataType::Varchar(_)
            | SqlDataType::Text
            | SqlDataType::String(_)
            | SqlDataType::CharVarying(_)
    )
}

fn parse_string_literal(expr: &Expr) -> Option<String> {
    match unwrap_nested(expr) {
        Expr::Value(v) => match &v.value {
            Value::SingleQuotedString(s) => Some(s.clone()),
            _ => None,
        },
        _ => None,
    }
}

fn parse_bool_literal(expr: &Expr) -> Option<bool> {
    match unwrap_nested(expr) {
        Expr::Value(v) => match v.value {
            Value::Boolean(b) => Some(b),
            _ => None,
        },
        _ => None,
    }
}

fn parse_u64_literal(expr: &Expr) -> Option<u64> {
    match unwrap_nested(expr) {
        Expr::Value(v) => match &v.value {
            Value::Number(s, false) => s.parse::<u64>().ok(),
            _ => None,
        },
        Expr::UnaryOp {
            op: UnaryOperator::Plus,
            expr,
        } => parse_u64_literal(expr),
        Expr::Cast {
            expr,
            data_type,
            format: None,
            ..
        } if is_uint64_type(data_type) => parse_u64_literal(expr),
        _ => None,
    }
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
        Expr::Cast {
            expr,
            data_type,
            format: None,
            ..
        } if is_int64_type(data_type) => parse_i64_literal(expr),
        _ => None,
    }
}

fn parse_f64_literal(expr: &Expr) -> Option<f64> {
    match unwrap_nested(expr) {
        Expr::Value(v) => match &v.value {
            // An unsigned magnitude can also be the operand of unary minus
            // at i64::MIN. Let the SQL planner resolve the signed type.
            Value::Number(s, false)
                if s.len() >= 19 && !s.contains(['.', 'e', 'E']) && s.parse::<i64>().is_err() =>
            {
                None
            }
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

fn parse_special_f64_string(s: &str) -> Option<f64> {
    match s.trim().to_ascii_lowercase().as_str() {
        "nan" | "+nan" => Some(f64::NAN),
        "-nan" => Some(-f64::NAN),
        "inf" | "+inf" | "infinity" | "+infinity" => Some(f64::INFINITY),
        "-inf" | "-infinity" => Some(f64::NEG_INFINITY),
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

fn unnamed_func_args(args: &FunctionArguments) -> Option<Vec<&Expr>> {
    let FunctionArguments::List(list) = args else {
        return None;
    };
    if list.duplicate_treatment.is_some() || !list.clauses.is_empty() {
        return None;
    }
    list.args
        .iter()
        .map(|arg| match arg {
            FunctionArg::Unnamed(FunctionArgExpr::Expr(e)) => Some(e),
            _ => None,
        })
        .collect()
}

fn single_func_arg(func: &Function) -> Option<(&str, &Expr)> {
    let name = plain_func_name(func)?;
    let args = unnamed_func_args(&func.args)?;
    let [arg] = args.as_slice() else {
        return None;
    };
    Some((name, *arg))
}

fn two_func_args(func: &Function) -> Option<(&str, &Expr, &Expr)> {
    let name = plain_func_name(func)?;
    let args = unnamed_func_args(&func.args)?;
    let [first, second] = args.as_slice() else {
        return None;
    };
    Some((name, *first, *second))
}

fn coalesce_args(func: &Function) -> Option<Vec<&Expr>> {
    let name = plain_func_name(func)?;
    if !name.eq_ignore_ascii_case("coalesce") {
        return None;
    }
    let args = unnamed_func_args(&func.args)?;
    (!args.is_empty()).then_some(args)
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

fn map_int_arith(op: &BinaryOperator) -> Option<IntArith> {
    match op {
        BinaryOperator::Plus => Some(IntArith::Add),
        BinaryOperator::Minus => Some(IntArith::Sub),
        BinaryOperator::Multiply => Some(IntArith::Mul),
        BinaryOperator::Modulo => Some(IntArith::Rem),
        _ => None,
    }
}

fn bind_u64_cast_int(expr: &Expr, input: &Schema) -> Option<(UIntExpr, bool)> {
    let Expr::Cast {
        expr,
        data_type,
        format: None,
        ..
    } = expr
    else {
        return None;
    };
    if !is_uint64_type(data_type) {
        return None;
    }
    let (inner, nullable) = bind_int(expr, input)?;
    Some((UIntExpr::CastIntExpr(Box::new(inner)), nullable))
}

fn bind_u64_col_or_lit(expr: &Expr, input: &Schema) -> Option<(UIntExpr, bool)> {
    let expr = unwrap_nested(expr);
    if let Some(name) = column_ident(expr) {
        let (idx, field) = lookup_col(input, &name)?;
        return (field.data_type() == &DataType::UInt64)
            .then_some((UIntExpr::Col(idx), field.is_nullable()));
    }
    if let Some(v) = parse_u64_literal(expr) {
        return Some((UIntExpr::Lit(v), false));
    }
    bind_u64_cast_int(expr, input)
}

fn map_u64_cmp_arith(op: &BinaryOperator) -> Option<UIntArith> {
    match op {
        BinaryOperator::Modulo => Some(UIntArith::Rem),
        BinaryOperator::BitwiseAnd => Some(UIntArith::BitAnd),
        _ => None,
    }
}

fn is_valid_u64_cmp_operands(arith: UIntArith, lhs: &UIntExpr, rhs: &UIntExpr) -> bool {
    if matches!(arith, UIntArith::Rem) && matches!(rhs, UIntExpr::Lit(0)) {
        return false;
    }
    // Require at least one UInt64 column so two plain literals still bind as Int64.
    matches!(lhs, UIntExpr::Col(_)) || matches!(rhs, UIntExpr::Col(_))
}

fn bind_u64_cmp_expr(expr: &Expr, input: &Schema) -> Option<(UIntExpr, bool)> {
    let expr = unwrap_nested(expr);
    if let Some(res) = bind_u64_col_or_lit(expr, input) {
        return Some(res);
    }
    let Expr::BinaryOp { left, op, right } = expr else {
        return None;
    };
    let arith = map_u64_cmp_arith(op)?;
    let (lhs, ln) = bind_u64_col_or_lit(left, input)?;
    let (rhs, rn) = bind_u64_col_or_lit(right, input)?;
    if !is_valid_u64_cmp_operands(arith, &lhs, &rhs) {
        return None;
    }
    Some((
        UIntExpr::Binary {
            op: arith,
            left: Box::new(lhs),
            right: Box::new(rhs),
        },
        ln || rn,
    ))
}

fn map_cmp_op(op: &BinaryOperator) -> Option<CmpOp> {
    match op {
        BinaryOperator::Eq => Some(CmpOp::Eq),
        BinaryOperator::NotEq => Some(CmpOp::NotEq),
        BinaryOperator::Lt => Some(CmpOp::Lt),
        BinaryOperator::LtEq => Some(CmpOp::LtEq),
        BinaryOperator::Gt => Some(CmpOp::Gt),
        BinaryOperator::GtEq => Some(CmpOp::GtEq),
        _ => None,
    }
}

fn bind_case_cond(operand: Option<&Expr>, when: &Expr, input: &Schema) -> Option<BoolExpr> {
    match operand {
        None => Some(bind_bool(when, input)?.0),
        Some(op) => bind_cmp(op, &BinaryOperator::Eq, when, input).map(|(b, _)| b),
    }
}

fn bind_case_else<T>(
    else_result: Option<&Expr>,
    input: &Schema,
    bind_val: &impl Fn(&Expr, &Schema) -> Option<(T, bool)>,
    null_val: &impl Fn() -> T,
) -> Option<(Option<Box<T>>, bool, bool)> {
    match else_result {
        None => Some((None, true, false)),
        Some(e) if is_null_literal(e) => Some((Some(Box::new(null_val())), true, false)),
        Some(e) => {
            let (val, n) = bind_val(e, input)?;
            Some((Some(Box::new(val)), n, true))
        }
    }
}

fn bind_case_branch<T>(
    operand: Option<&Expr>,
    cw: &CaseWhen,
    input: &Schema,
    bind_val: &impl Fn(&Expr, &Schema) -> Option<(T, bool)>,
    null_val: &impl Fn() -> T,
) -> Option<((BoolExpr, T), bool, bool)> {
    let cond = bind_case_cond(operand, &cw.condition, input)?;
    if is_null_literal(&cw.result) {
        return Some(((cond, null_val()), true, false));
    }
    let (val, n) = bind_val(&cw.result, input)?;
    Some(((cond, val), n, true))
}

type BoundCase<T> = (Vec<(BoolExpr, T)>, Option<Box<T>>, bool);

fn bind_typed_case<T>(
    operand: Option<&Expr>,
    conditions: &[CaseWhen],
    else_result: Option<&Expr>,
    input: &Schema,
    bind_val: impl Fn(&Expr, &Schema) -> Option<(T, bool)>,
    null_val: impl Fn() -> T,
) -> Option<BoundCase<T>> {
    if conditions.is_empty() {
        return None;
    }
    let mut branches = Vec::with_capacity(conditions.len());
    let mut nullable = false;
    let mut saw_concrete = false;
    for cw in conditions {
        let (branch, n, concrete) = bind_case_branch(operand, cw, input, &bind_val, &null_val)?;
        nullable |= n;
        saw_concrete |= concrete;
        branches.push(branch);
    }
    let (else_expr, else_null, else_concrete) =
        bind_case_else(else_result, input, &bind_val, &null_val)?;
    (saw_concrete || else_concrete).then_some((branches, else_expr, nullable || else_null))
}

fn bind_typed_coalesce<T>(
    args: &[&Expr],
    input: &Schema,
    bind_val: impl Fn(&Expr, &Schema) -> Option<(T, bool)>,
    null_val: impl Fn() -> T,
) -> Option<(Vec<T>, bool)> {
    let mut bound = Vec::with_capacity(args.len());
    let mut all_nullable = true;
    let mut saw_concrete = false;
    for &arg in args {
        if is_null_literal(arg) {
            bound.push(null_val());
        } else {
            let (val, n) = bind_val(arg, input)?;
            saw_concrete = true;
            all_nullable &= n;
            bound.push(val);
        }
    }
    saw_concrete.then_some((bound, all_nullable))
}

// ---------- Float64 ----------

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

fn bind_float_ceil_floor(expr: &Expr, input: &Schema) -> Option<(FloatExpr, bool)> {
    let (op, inner_ast) = match expr {
        Expr::Ceil {
            expr,
            field: CeilFloorKind::DateTimeField(DateTimeField::NoDateTime),
        } => (FloatMathUnary::Ceil, expr.as_ref()),
        Expr::Floor {
            expr,
            field: CeilFloorKind::DateTimeField(DateTimeField::NoDateTime),
        } => (FloatMathUnary::Floor, expr.as_ref()),
        _ => return None,
    };
    let (inner, n) = bind_float(inner_ast, input)?;
    Some((
        FloatExpr::MathUnary {
            op,
            arg: Box::new(inner),
        },
        n,
    ))
}

fn bind_float_case(
    operand: Option<&Expr>,
    conditions: &[CaseWhen],
    else_result: Option<&Expr>,
    input: &Schema,
) -> Option<(FloatExpr, bool)> {
    let (branches, else_expr, n) =
        bind_typed_case(operand, conditions, else_result, input, bind_float, || {
            FloatExpr::Null
        })?;
    if let Some(norminv_expr) = norminv::try_match_norminv(&branches, else_expr.as_deref()) {
        return Some((norminv_expr, true));
    }
    Some((
        FloatExpr::Case {
            branches,
            else_expr,
        },
        n,
    ))
}

fn bind_float_compound(expr: &Expr, input: &Schema) -> Option<(FloatExpr, bool)> {
    match expr {
        Expr::Cast {
            expr, data_type, ..
        } if is_double_type(data_type) => bind_cast_double(expr, input),
        Expr::UnaryOp { op, expr } => bind_float_unary(*op, expr, input),
        Expr::BinaryOp { left, op, right } => bind_float_binary(left, op, right, input),
        Expr::Function(func) => bind_float_func(func, input),
        Expr::Ceil { .. } | Expr::Floor { .. } => bind_float_ceil_floor(expr, input),
        Expr::Case {
            operand,
            conditions,
            else_result,
            ..
        } => bind_float_case(
            operand.as_deref(),
            conditions,
            else_result.as_deref(),
            input,
        ),
        _ => None,
    }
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

fn bind_cast_double_col(idx: usize, field: &Field) -> Option<(FloatExpr, bool)> {
    let expr = match field.data_type() {
        DataType::Float64 => FloatExpr::Col(idx),
        DataType::Float32 => FloatExpr::CastFloat32(idx),
        DataType::Int64 => FloatExpr::CastInt(idx),
        DataType::Int32 => FloatExpr::CastInt32(idx),
        DataType::UInt64 => FloatExpr::CastUInt64(idx),
        DataType::UInt32 => FloatExpr::CastUInt32(idx),
        DataType::Boolean => FloatExpr::CastBoolExpr(Box::new(BoolExpr::Col(idx))),
        _ => return None,
    };
    Some((expr, field.is_nullable()))
}

fn bind_cast_double(expr: &Expr, input: &Schema) -> Option<(FloatExpr, bool)> {
    if is_null_literal(expr) {
        return Some((FloatExpr::Null, true));
    }
    if let Some(s) = parse_string_literal(expr) {
        return parse_special_f64_string(&s).map(|v| (FloatExpr::Lit(v), false));
    }
    if let Some(name) = column_ident(expr) {
        let (idx, field) = lookup_col(input, &name)?;
        return bind_cast_double_col(idx, field);
    }
    bind_cast_double_expr(expr, input)
}

fn bind_cast_double_expr(expr: &Expr, input: &Schema) -> Option<(FloatExpr, bool)> {
    if let Some((e, n)) = bind_float32(expr, input) {
        return Some((FloatExpr::CastF32Expr(Box::new(e)), n));
    }
    if let Some((e, n)) = bind_int32(expr, input) {
        return Some((FloatExpr::CastInt32Expr(Box::new(e)), n));
    }
    if let Some((e, n)) = bind_int(expr, input) {
        return Some((FloatExpr::CastIntExpr(Box::new(e)), n));
    }
    if let Some((e, n)) = bind_bool(expr, input) {
        return Some((FloatExpr::CastBoolExpr(Box::new(e)), n));
    }
    bind_float(expr, input)
}

fn bind_float_operand(expr: &Expr, input: &Schema) -> Option<(FloatExpr, bool)> {
    if let Some(res) = bind_float(expr, input) {
        return Some(res);
    }
    if let Some(name) = column_ident(expr) {
        let (idx, field) = lookup_col(input, &name)?;
        if field.data_type() == &DataType::Float32 {
            return Some((FloatExpr::CastFloat32(idx), field.is_nullable()));
        }
    }
    if let Some((e, n)) = bind_float32(expr, input) {
        return Some((FloatExpr::CastF32Expr(Box::new(e)), n));
    }
    None
}

fn bind_float_binary(
    left: &Expr,
    op: &BinaryOperator,
    right: &Expr,
    input: &Schema,
) -> Option<(FloatExpr, bool)> {
    let arith = map_bin_arith(op)?;
    let (l, ln) = bind_float_operand(left, input)?;
    let (r, rn) = bind_float_operand(right, input)?;
    // Integer subtrees must be evaluated before any enclosing float coercion.
    // The integer binder handles supported projections. Defer ambiguous mixed
    // trees (including integer division) to the typed DataFusion plan.
    if !matches!(l, FloatExpr::Col(_) | FloatExpr::Binary { .. })
        && !matches!(r, FloatExpr::Col(_) | FloatExpr::Binary { .. })
        && bind_int(left, input).is_some()
        && bind_int(right, input).is_some()
    {
        return None;
    }
    Some((
        FloatExpr::Binary {
            op: arith,
            left: Box::new(l),
            right: Box::new(r),
        },
        ln || rn,
    ))
}

fn is_nan_double_cast(expr: &Expr) -> bool {
    let Expr::Cast {
        expr, data_type, ..
    } = unwrap_nested(expr)
    else {
        return false;
    };
    is_double_type(data_type)
        && parse_string_literal(expr)
            .and_then(|s| parse_special_f64_string(&s))
            .is_some_and(f64::is_nan)
}

fn match_guarded_sqrt_arg(arg: &Expr) -> Option<&Expr> {
    let Expr::Case {
        operand: None,
        conditions,
        else_result: Some(else_expr),
        ..
    } = unwrap_nested(arg)
    else {
        return None;
    };
    let [cw] = conditions.as_slice() else {
        return None;
    };
    let Expr::BinaryOp {
        left,
        op: BinaryOperator::Lt,
        right,
    } = unwrap_nested(&cw.condition)
    else {
        return None;
    };
    let is_zero = parse_f64_literal(right).is_some_and(|v| (v.to_bits() << 1) == 0);
    (is_zero && is_nan_double_cast(&cw.result) && unwrap_nested(left) == unwrap_nested(else_expr))
        .then_some(else_expr.as_ref())
}

fn wrap_math_unary_float_func(name: &str, inner: FloatExpr) -> Option<FloatExpr> {
    const TABLE: &[(&str, FloatMathUnary)] = &[
        ("ceil", FloatMathUnary::Ceil),
        ("floor", FloatMathUnary::Floor),
        ("round", FloatMathUnary::Round),
        ("acos", FloatMathUnary::Acos),
        ("acosh", FloatMathUnary::Acosh),
        ("asin", FloatMathUnary::Asin),
        ("asinh", FloatMathUnary::Asinh),
    ];
    let &(_, op) = TABLE.iter().find(|&&(k, _)| k == name)?;
    Some(FloatExpr::MathUnary {
        op,
        arg: Box::new(inner),
    })
}

fn wrap_unary_float_func(name: &str, inner: FloatExpr) -> Option<FloatExpr> {
    let lowered = name.to_ascii_lowercase();
    match lowered.as_str() {
        "abs" => Some(FloatExpr::Abs(Box::new(inner))),
        "sqrt" => Some(FloatExpr::Sqrt(Box::new(inner))),
        "ln" => Some(FloatExpr::Ln(Box::new(inner))),
        "exp" => Some(FloatExpr::Exp(Box::new(inner))),
        other => wrap_math_unary_float_func(other, inner),
    }
}

fn try_bind_power_func(func: &Function, input: &Schema) -> Option<(FloatExpr, bool)> {
    let (name, base, exp) = two_func_args(func)?;
    if !(name.eq_ignore_ascii_case("power") || name.eq_ignore_ascii_case("pow")) {
        return None;
    }
    let (base_ir, bn) = bind_float_operand(base, input)?;
    let (exp_ir, en) = bind_float_operand(exp, input)?;
    Some((
        FloatExpr::Power {
            base: Box::new(base_ir),
            exp: Box::new(exp_ir),
        },
        bn || en,
    ))
}

fn try_bind_guarded_sqrt(name: &str, arg: &Expr, input: &Schema) -> Option<(FloatExpr, bool)> {
    if !name.eq_ignore_ascii_case("sqrt") {
        return None;
    }
    let inner_ast = match_guarded_sqrt_arg(arg)?;
    let (inner, n) = bind_float(inner_ast, input)?;
    Some((FloatExpr::GuardedSqrt(Box::new(inner)), n))
}

fn bind_float_func(func: &Function, input: &Schema) -> Option<(FloatExpr, bool)> {
    if let Some(args) = coalesce_args(func) {
        let (bound, n) = bind_typed_coalesce(&args, input, bind_float, || FloatExpr::Null)?;
        return Some((FloatExpr::Coalesce(bound), n));
    }
    if let Some(power) = try_bind_power_func(func, input) {
        return Some(power);
    }
    let (name, arg) = single_func_arg(func)?;
    if let Some(guarded) = try_bind_guarded_sqrt(name, arg, input) {
        return Some(guarded);
    }
    let (inner, n) = bind_float(arg, input)?;
    // Single-argument ROUND preserves integer input types. Keep those calls
    // in the typed plan, including when a surrounding expression is floating.
    if name.eq_ignore_ascii_case("round")
        && !matches!(inner, FloatExpr::Col(_) | FloatExpr::Binary { .. })
        && bind_int(arg, input).is_some()
    {
        return None;
    }
    Some((wrap_unary_float_func(name, inner)?, n))
}

// ---------- Float32 ----------

fn bind_float32(expr: &Expr, input: &Schema) -> Option<(Float32Expr, bool)> {
    let expr = unwrap_nested(expr);
    if let Some(name) = column_ident(expr) {
        let (idx, field) = lookup_col(input, &name)?;
        return (field.data_type() == &DataType::Float32)
            .then_some((Float32Expr::Col(idx), field.is_nullable()));
    }
    bind_float32_compound(expr, input)
}

fn bind_float32_compound(expr: &Expr, input: &Schema) -> Option<(Float32Expr, bool)> {
    match expr {
        Expr::Cast {
            expr, data_type, ..
        } if is_float32_type(data_type) => bind_cast_float32(expr, input),
        Expr::UnaryOp { op, expr } => bind_float32_unary(*op, expr, input),
        Expr::BinaryOp { left, op, right } => bind_float32_binary(left, op, right, input),
        Expr::Function(func) => bind_float32_func(func, input),
        Expr::Case {
            operand,
            conditions,
            else_result,
            ..
        } => {
            let (branches, else_expr, n) = bind_typed_case(
                operand.as_deref(),
                conditions,
                else_result.as_deref(),
                input,
                bind_float32,
                || Float32Expr::Null,
            )?;
            Some((
                Float32Expr::Case {
                    branches,
                    else_expr,
                },
                n,
            ))
        }
        _ => None,
    }
}

fn bind_cast_float32_col(idx: usize, field: &Field) -> Option<(Float32Expr, bool)> {
    let expr = match field.data_type() {
        DataType::Float32 => Float32Expr::Col(idx),
        DataType::Int32 => Float32Expr::CastInt32(idx),
        DataType::Int64 => Float32Expr::CastInt64(idx),
        DataType::Float64 => Float32Expr::CastFloat64(Box::new(FloatExpr::Col(idx))),
        _ => return None,
    };
    Some((expr, field.is_nullable()))
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "SQL CAST(DOUBLE AS FLOAT) narrows f64 to IEEE-754 f32"
)]
fn bind_cast_float32(expr: &Expr, input: &Schema) -> Option<(Float32Expr, bool)> {
    if is_null_literal(expr) {
        return Some((Float32Expr::Null, true));
    }
    if let Some(s) = parse_string_literal(expr) {
        return parse_special_f64_string(&s).map(|v| (Float32Expr::Lit(v as f32), false));
    }
    if let Some(v) = parse_f64_literal(expr) {
        return Some((Float32Expr::Lit(v as f32), false));
    }
    if let Some(name) = column_ident(expr) {
        let (idx, field) = lookup_col(input, &name)?;
        return bind_cast_float32_col(idx, field);
    }
    let (f64_expr, n) = bind_float(expr, input)?;
    Some((Float32Expr::CastFloat64(Box::new(f64_expr)), n))
}

fn bind_float32_unary(
    op: UnaryOperator,
    expr: &Expr,
    input: &Schema,
) -> Option<(Float32Expr, bool)> {
    match op {
        UnaryOperator::Minus => {
            let (inner, n) = bind_float32(expr, input)?;
            Some((Float32Expr::Neg(Box::new(inner)), n))
        }
        UnaryOperator::Plus => bind_float32(expr, input),
        _ => None,
    }
}

fn bind_float32_binary(
    left: &Expr,
    op: &BinaryOperator,
    right: &Expr,
    input: &Schema,
) -> Option<(Float32Expr, bool)> {
    let arith = map_bin_arith(op)?;
    let (l, ln) = bind_float32(left, input)?;
    let (r, rn) = bind_float32(right, input)?;
    Some((
        Float32Expr::Binary {
            op: arith,
            left: Box::new(l),
            right: Box::new(r),
        },
        ln || rn,
    ))
}

fn bind_float32_func(func: &Function, input: &Schema) -> Option<(Float32Expr, bool)> {
    if let Some(args) = coalesce_args(func) {
        let (bound, n) = bind_typed_coalesce(&args, input, bind_float32, || Float32Expr::Null)?;
        return Some((Float32Expr::Coalesce(bound), n));
    }
    let (name, arg) = single_func_arg(func)?;
    if name.eq_ignore_ascii_case("abs") {
        let (inner, n) = bind_float32(arg, input)?;
        return Some((Float32Expr::Abs(Box::new(inner)), n));
    }
    None
}

// ---------- Int64 ----------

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

fn bind_int_compound(expr: &Expr, input: &Schema) -> Option<(IntExpr, bool)> {
    match expr {
        Expr::Cast {
            expr, data_type, ..
        } if is_int64_type(data_type) => bind_cast_int64(expr, input),
        Expr::UnaryOp { op, expr } => bind_int_unary(*op, expr, input),
        Expr::BinaryOp { left, op, right } => bind_int_binary(left, op, right, input),
        Expr::Function(func) => bind_int_func(func, input),
        Expr::Case {
            operand,
            conditions,
            else_result,
            ..
        } => {
            let (branches, else_expr, n) = bind_typed_case(
                operand.as_deref(),
                conditions,
                else_result.as_deref(),
                input,
                bind_int,
                || IntExpr::Null,
            )?;
            Some((
                IntExpr::Case {
                    branches,
                    else_expr,
                },
                n,
            ))
        }
        _ => None,
    }
}

fn bind_cast_int64_col(idx: usize, field: &Field) -> Option<(IntExpr, bool)> {
    let expr = match field.data_type() {
        DataType::Int64 => IntExpr::Col(idx),
        DataType::Int32 => IntExpr::CastInt32(idx),
        DataType::UInt32 => IntExpr::CastUInt32(idx),
        DataType::Boolean => IntExpr::CastBoolExpr(Box::new(BoolExpr::Col(idx))),
        _ => return None,
    };
    Some((expr, field.is_nullable()))
}

fn bind_cast_int64(expr: &Expr, input: &Schema) -> Option<(IntExpr, bool)> {
    if is_null_literal(expr) {
        return Some((IntExpr::Null, true));
    }
    if let Some(name) = column_ident(expr) {
        let (idx, field) = lookup_col(input, &name)?;
        return bind_cast_int64_col(idx, field);
    }
    if let Some((e, n)) = bind_int32(expr, input) {
        return Some((IntExpr::CastInt32Expr(Box::new(e)), n));
    }
    if let Some((e, n)) = bind_bool(expr, input) {
        return Some((IntExpr::CastBoolExpr(Box::new(e)), n));
    }
    bind_int(expr, input)
}

fn bind_int_operand(expr: &Expr, input: &Schema) -> Option<(IntExpr, bool)> {
    if let Some(res) = bind_int(expr, input) {
        return Some(res);
    }
    if let Some(name) = column_ident(expr) {
        let (idx, field) = lookup_col(input, &name)?;
        if field.data_type() == &DataType::Int32 {
            return Some((IntExpr::CastInt32(idx), field.is_nullable()));
        }
    }
    if let Some((e, n)) = bind_int32(expr, input) {
        return Some((IntExpr::CastInt32Expr(Box::new(e)), n));
    }
    None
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
    let arith = map_int_arith(op)?;
    let (l, ln) = bind_int_operand(left, input)?;
    let (r, rn) = bind_int_operand(right, input)?;
    Some((
        IntExpr::Binary {
            op: arith,
            left: Box::new(l),
            right: Box::new(r),
        },
        ln || rn,
    ))
}

fn bind_int_func(func: &Function, input: &Schema) -> Option<(IntExpr, bool)> {
    if let Some(args) = coalesce_args(func) {
        let (bound, n) = bind_typed_coalesce(&args, input, bind_int, || IntExpr::Null)?;
        return Some((IntExpr::Coalesce(bound), n));
    }
    let (name, arg) = single_func_arg(func)?;
    if name.eq_ignore_ascii_case("abs") {
        let (inner, n) = bind_int(arg, input)?;
        return Some((IntExpr::Abs(Box::new(inner)), n));
    }
    None
}

// ---------- Int32 ----------

fn bind_int32(expr: &Expr, input: &Schema) -> Option<(Int32Expr, bool)> {
    let expr = unwrap_nested(expr);
    if let Some(name) = column_ident(expr) {
        let (idx, field) = lookup_col(input, &name)?;
        return (field.data_type() == &DataType::Int32)
            .then_some((Int32Expr::Col(idx), field.is_nullable()));
    }
    bind_int32_compound(expr, input)
}

fn bind_int32_compound(expr: &Expr, input: &Schema) -> Option<(Int32Expr, bool)> {
    match expr {
        Expr::Cast {
            expr, data_type, ..
        } if is_int32_type(data_type) => bind_cast_int32(expr, input),
        Expr::UnaryOp { op, expr } => bind_int32_unary(*op, expr, input),
        Expr::BinaryOp { left, op, right } => bind_int32_binary(left, op, right, input),
        Expr::Function(func) => bind_int32_func(func, input),
        Expr::Case {
            operand,
            conditions,
            else_result,
            ..
        } => {
            let (branches, else_expr, n) = bind_typed_case(
                operand.as_deref(),
                conditions,
                else_result.as_deref(),
                input,
                bind_int32,
                || Int32Expr::Null,
            )?;
            Some((
                Int32Expr::Case {
                    branches,
                    else_expr,
                },
                n,
            ))
        }
        _ => None,
    }
}

fn bind_cast_int32(expr: &Expr, input: &Schema) -> Option<(Int32Expr, bool)> {
    if is_null_literal(expr) {
        return Some((Int32Expr::Null, true));
    }
    if let Some(v) = parse_i64_literal(expr).and_then(|v| i32::try_from(v).ok()) {
        return Some((Int32Expr::Lit(v), false));
    }
    bind_int32(expr, input)
}

fn bind_int32_unary(op: UnaryOperator, expr: &Expr, input: &Schema) -> Option<(Int32Expr, bool)> {
    match op {
        UnaryOperator::Minus => {
            let (inner, n) = bind_int32(expr, input)?;
            Some((Int32Expr::Neg(Box::new(inner)), n))
        }
        UnaryOperator::Plus => bind_int32(expr, input),
        _ => None,
    }
}

fn bind_int32_binary(
    left: &Expr,
    op: &BinaryOperator,
    right: &Expr,
    input: &Schema,
) -> Option<(Int32Expr, bool)> {
    let arith = map_int_arith(op)?;
    let (l, ln) = bind_int32(left, input)?;
    let (r, rn) = bind_int32(right, input)?;
    Some((
        Int32Expr::Binary {
            op: arith,
            left: Box::new(l),
            right: Box::new(r),
        },
        ln || rn,
    ))
}

fn bind_int32_func(func: &Function, input: &Schema) -> Option<(Int32Expr, bool)> {
    if let Some(args) = coalesce_args(func) {
        let (bound, n) = bind_typed_coalesce(&args, input, bind_int32, || Int32Expr::Null)?;
        return Some((Int32Expr::Coalesce(bound), n));
    }
    let (name, arg) = single_func_arg(func)?;
    if name.eq_ignore_ascii_case("abs") {
        let (inner, n) = bind_int32(arg, input)?;
        return Some((Int32Expr::Abs(Box::new(inner)), n));
    }
    None
}

// ---------- Utf8 ----------

fn bind_utf8(expr: &Expr, input: &Schema) -> Option<(Utf8Expr, bool)> {
    let expr = unwrap_nested(expr);
    if let Some(name) = column_ident(expr) {
        let (idx, field) = lookup_col(input, &name)?;
        return (field.data_type() == &DataType::Utf8)
            .then_some((Utf8Expr::Col(idx), field.is_nullable()));
    }
    if let Some(s) = parse_string_literal(expr) {
        return Some((Utf8Expr::Lit(s), false));
    }
    bind_utf8_compound(expr, input)
}

fn bind_utf8_cast(expr: &Expr, input: &Schema) -> Option<(Utf8Expr, bool)> {
    if is_null_literal(expr) {
        Some((Utf8Expr::Null, true))
    } else {
        bind_utf8(expr, input)
    }
}

fn bind_utf8_compound(expr: &Expr, input: &Schema) -> Option<(Utf8Expr, bool)> {
    match expr {
        Expr::Cast {
            expr, data_type, ..
        } if is_utf8_type(data_type) => bind_utf8_cast(expr, input),
        Expr::Function(func) => {
            let args = coalesce_args(func)?;
            let (bound, n) = bind_typed_coalesce(&args, input, bind_utf8, || Utf8Expr::Null)?;
            Some((Utf8Expr::Coalesce(bound), n))
        }
        Expr::Case {
            operand,
            conditions,
            else_result,
            ..
        } => {
            let (branches, else_expr, n) = bind_typed_case(
                operand.as_deref(),
                conditions,
                else_result.as_deref(),
                input,
                bind_utf8,
                || Utf8Expr::Null,
            )?;
            Some((
                Utf8Expr::Case {
                    branches,
                    else_expr,
                },
                n,
            ))
        }
        _ => None,
    }
}

// ---------- Bool ----------

fn bind_bool_output(expr: &Expr, input: &Schema) -> Option<(BoolExpr, bool)> {
    bind_bool(expr, input)
}

fn bind_bool(expr: &Expr, input: &Schema) -> Option<(BoolExpr, bool)> {
    let expr = unwrap_nested(expr);
    if let Some(name) = column_ident(expr) {
        let (idx, field) = lookup_col(input, &name)?;
        return (field.data_type() == &DataType::Boolean)
            .then_some((BoolExpr::Col(idx), field.is_nullable()));
    }
    if let Some(b) = parse_bool_literal(expr) {
        return Some((BoolExpr::Lit(Some(b)), false));
    }
    bind_bool_compound(expr, input)
}

fn bind_bool_null_or_in(expr: &Expr, input: &Schema) -> Option<(BoolExpr, bool)> {
    match expr {
        Expr::IsNull(inner) => Some((
            BoolExpr::IsNull {
                target: bind_null_target(inner, input)?,
                negated: false,
            },
            false,
        )),
        Expr::IsNotNull(inner) => Some((
            BoolExpr::IsNull {
                target: bind_null_target(inner, input)?,
                negated: true,
            },
            false,
        )),
        Expr::InList {
            expr,
            list,
            negated,
        } => bind_in_list(expr, list, *negated, input),
        other => bind_bool_case_or_coalesce(other, input),
    }
}

fn bind_bool_compound(expr: &Expr, input: &Schema) -> Option<(BoolExpr, bool)> {
    match expr {
        Expr::Cast {
            expr, data_type, ..
        } if is_bool_type(data_type) => {
            if is_null_literal(expr) {
                Some((BoolExpr::Lit(None), true))
            } else {
                bind_bool(expr, input)
            }
        }
        Expr::UnaryOp {
            op: UnaryOperator::Not,
            expr,
        } => {
            let (inner, n) = bind_bool(expr, input)?;
            Some((BoolExpr::Not(Box::new(inner)), n))
        }
        Expr::BinaryOp { left, op, right } => bind_bool_binary(left, op, right, input),
        other => bind_bool_null_or_in(other, input),
    }
}

fn bind_bool_func(func: &Function, input: &Schema) -> Option<(BoolExpr, bool)> {
    if let Some(args) = coalesce_args(func) {
        let (bound, n) = bind_typed_coalesce(&args, input, bind_bool, || BoolExpr::Lit(None))?;
        return Some((BoolExpr::Coalesce(bound), n));
    }
    let (name, arg) = single_func_arg(func)?;
    if !name.eq_ignore_ascii_case("isnan") {
        return None;
    }
    let (inner, n) = bind_float_operand(arg, input)?;
    Some((BoolExpr::IsNan(Box::new(inner)), n))
}

fn simplify_bool_nan_guard(
    branches: &[(BoolExpr, BoolExpr)],
    else_expr: Option<&BoolExpr>,
) -> Option<BoolExpr> {
    let [(BoolExpr::IsNan(arg), BoolExpr::Lit(None))] = branches else {
        return None;
    };
    let FloatExpr::CastBoolExpr(cast_inner) = arg.as_ref() else {
        return None;
    };
    let (BoolExpr::Col(a), Some(BoolExpr::Col(b))) = (cast_inner.as_ref(), else_expr) else {
        return None;
    };
    (a == b).then_some(BoolExpr::Col(*a))
}

fn bind_bool_case_or_coalesce(expr: &Expr, input: &Schema) -> Option<(BoolExpr, bool)> {
    match expr {
        Expr::Function(func) => bind_bool_func(func, input),
        Expr::Case {
            operand,
            conditions,
            else_result,
            ..
        } => {
            let (branches, else_expr, n) = bind_typed_case(
                operand.as_deref(),
                conditions,
                else_result.as_deref(),
                input,
                bind_bool,
                || BoolExpr::Lit(None),
            )?;
            if let Some(simplified) = simplify_bool_nan_guard(&branches, else_expr.as_deref()) {
                return Some((simplified, n));
            }
            Some((
                BoolExpr::Case {
                    branches,
                    else_expr,
                },
                n,
            ))
        }
        _ => None,
    }
}

fn bind_null_target(expr: &Expr, input: &Schema) -> Option<NullCheckTarget> {
    if let Some(name) = column_ident(expr) {
        let (idx, field) = lookup_col(input, &name)?;
        return crate::batch::supports_chunked_nulls(field.data_type())
            .then_some(NullCheckTarget::Col(idx));
    }
    if let Some((e, _)) = bind_bool(expr, input) {
        return Some(NullCheckTarget::Bool(Box::new(e)));
    }
    if let Some((e, _)) = bind_utf8(expr, input) {
        return Some(NullCheckTarget::Utf8(Box::new(e)));
    }
    bind_numeric_null_target(expr, input)
}

fn bind_numeric_null_target(expr: &Expr, input: &Schema) -> Option<NullCheckTarget> {
    if let Some((e, _)) = bind_int32(expr, input) {
        return Some(NullCheckTarget::Int32(Box::new(e)));
    }
    if let Some((e, _)) = bind_int(expr, input) {
        return Some(NullCheckTarget::Int(Box::new(e)));
    }
    if let Some((e, _)) = bind_float32(expr, input) {
        return Some(NullCheckTarget::Float32(Box::new(e)));
    }
    let (e, _) = bind_float(expr, input)?;
    Some(NullCheckTarget::Float(Box::new(e)))
}

fn bind_bool_logic(
    is_and: bool,
    left: &Expr,
    right: &Expr,
    input: &Schema,
) -> Option<(BoolExpr, bool)> {
    let (l, ln) = bind_bool(left, input)?;
    let (r, rn) = bind_bool(right, input)?;
    let expr = if is_and {
        BoolExpr::And(Box::new(l), Box::new(r))
    } else {
        BoolExpr::Or(Box::new(l), Box::new(r))
    };
    Some((expr, ln || rn))
}

fn bind_bool_binary(
    left: &Expr,
    op: &BinaryOperator,
    right: &Expr,
    input: &Schema,
) -> Option<(BoolExpr, bool)> {
    match op {
        BinaryOperator::And => bind_bool_logic(true, left, right, input),
        BinaryOperator::Or => bind_bool_logic(false, left, right, input),
        other => bind_cmp(left, other, right, input),
    }
}

fn bind_cmp(
    left: &Expr,
    op: &BinaryOperator,
    right: &Expr,
    input: &Schema,
) -> Option<(BoolExpr, bool)> {
    let cmp = map_cmp_op(op)?;
    if let (Some((l, ln)), Some((r, rn))) = (bind_utf8(left, input), bind_utf8(right, input)) {
        return Some((
            BoolExpr::CmpUtf8 {
                op: cmp,
                left: Box::new(l),
                right: Box::new(r),
            },
            ln || rn,
        ));
    }
    if let (Some((l, ln)), Some((r, rn))) = (bind_bool(left, input), bind_bool(right, input)) {
        return Some((
            BoolExpr::CmpBool {
                op: cmp,
                left: Box::new(l),
                right: Box::new(r),
            },
            ln || rn,
        ));
    }
    bind_numeric_cmp(cmp, left, right, input)
}

fn bind_float_cmp(
    cmp: CmpOp,
    left: &Expr,
    right: &Expr,
    input: &Schema,
) -> Option<(BoolExpr, bool)> {
    if let (Some((l, ln)), Some((r, rn))) = (bind_float32(left, input), bind_float32(right, input))
    {
        return Some((
            BoolExpr::CmpF32 {
                op: cmp,
                left: Box::new(l),
                right: Box::new(r),
            },
            ln || rn,
        ));
    }
    let (l, ln) = bind_float_operand(left, input)?;
    let (r, rn) = bind_float_operand(right, input)?;
    Some((
        BoolExpr::CmpFloat {
            op: cmp,
            left: Box::new(l),
            right: Box::new(r),
        },
        ln || rn,
    ))
}

fn bind_u64_cmp(cmp: CmpOp, left: &Expr, right: &Expr, input: &Schema) -> Option<(BoolExpr, bool)> {
    let (l, ln) = bind_u64_cmp_expr(left, input)?;
    let (r, rn) = bind_u64_cmp_expr(right, input)?;
    // Require at least one non-literal UInt64 operand so `1 = 1` stays Int64.
    if matches!(l, UIntExpr::Lit(_)) && matches!(r, UIntExpr::Lit(_)) {
        return None;
    }
    Some((
        BoolExpr::CmpU64 {
            op: cmp,
            left: Box::new(l),
            right: Box::new(r),
        },
        ln || rn,
    ))
}

fn bind_numeric_cmp(
    cmp: CmpOp,
    left: &Expr,
    right: &Expr,
    input: &Schema,
) -> Option<(BoolExpr, bool)> {
    if let Some(res) = bind_u64_cmp(cmp, left, right, input) {
        return Some(res);
    }
    if let (Some((l, ln)), Some((r, rn))) = (bind_int32(left, input), bind_int32(right, input)) {
        return Some((
            BoolExpr::CmpI32 {
                op: cmp,
                left: Box::new(l),
                right: Box::new(r),
            },
            ln || rn,
        ));
    }
    if let (Some((l, ln)), Some((r, rn))) = (
        bind_int_operand(left, input),
        bind_int_operand(right, input),
    ) {
        return Some((
            BoolExpr::CmpInt {
                op: cmp,
                left: Box::new(l),
                right: Box::new(r),
            },
            ln || rn,
        ));
    }
    bind_float_cmp(cmp, left, right, input)
}

fn bind_in_list(
    expr: &Expr,
    list: &[Expr],
    negated: bool,
    input: &Schema,
) -> Option<(BoolExpr, bool)> {
    if list.is_empty() {
        return None;
    }
    if let Some((target, n)) = bind_utf8(expr, input) {
        return bind_in_utf8(target, n, list, negated);
    }
    if let Some((target, n)) = bind_int32(expr, input) {
        return bind_in_i32(target, n, list, negated);
    }
    if let Some((target, n)) = bind_int(expr, input) {
        return bind_in_i64(target, n, list, negated);
    }
    bind_in_float(expr, list, negated, input)
}

fn bind_in_utf8(
    target: Utf8Expr,
    nullable: bool,
    list: &[Expr],
    negated: bool,
) -> Option<(BoolExpr, bool)> {
    let mut values = Vec::with_capacity(list.len());
    let mut has_null = false;
    for item in list {
        if is_null_literal(item) {
            has_null = true;
        } else {
            values.push(parse_string_literal(item)?);
        }
    }
    Some((
        BoolExpr::InList {
            list: InListKind::Utf8 {
                expr: Box::new(target),
                values,
                has_null,
            },
            negated,
        },
        nullable || has_null,
    ))
}

fn bind_in_i32(
    target: Int32Expr,
    nullable: bool,
    list: &[Expr],
    negated: bool,
) -> Option<(BoolExpr, bool)> {
    let mut values = Vec::with_capacity(list.len());
    let mut has_null = false;
    for item in list {
        if is_null_literal(item) {
            has_null = true;
        } else {
            let v = parse_i32_cast_or_lit(item)?;
            values.push(v);
        }
    }
    Some((
        BoolExpr::InList {
            list: InListKind::I32 {
                expr: Box::new(target),
                values,
                has_null,
            },
            negated,
        },
        nullable || has_null,
    ))
}

fn parse_i32_cast_or_lit(expr: &Expr) -> Option<i32> {
    if let Expr::Cast {
        expr, data_type, ..
    } = unwrap_nested(expr)
        && is_int32_type(data_type)
    {
        return parse_i64_literal(expr).and_then(|v| i32::try_from(v).ok());
    }
    parse_i64_literal(expr).and_then(|v| i32::try_from(v).ok())
}

fn bind_in_i64(
    target: IntExpr,
    nullable: bool,
    list: &[Expr],
    negated: bool,
) -> Option<(BoolExpr, bool)> {
    let mut values = Vec::with_capacity(list.len());
    let mut has_null = false;
    for item in list {
        if is_null_literal(item) {
            has_null = true;
        } else {
            values.push(parse_i64_literal(item)?);
        }
    }
    Some((
        BoolExpr::InList {
            list: InListKind::I64 {
                expr: Box::new(target),
                values,
                has_null,
            },
            negated,
        },
        nullable || has_null,
    ))
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "SQL Float32 IN list casts literal constants to IEEE-754 f32"
)]
fn bind_in_f32(
    target: Float32Expr,
    nullable: bool,
    list: &[Expr],
    negated: bool,
) -> Option<(BoolExpr, bool)> {
    let mut bits = Vec::with_capacity(list.len());
    let mut has_null = false;
    for item in list {
        if is_null_literal(item) {
            has_null = true;
        } else {
            let raw = (parse_f64_cast_or_lit(item)? as f32).to_bits();
            bits.push(if (raw << 1) == 0 { 0 } else { raw });
        }
    }
    Some((
        BoolExpr::InList {
            list: InListKind::F32 {
                expr: Box::new(target),
                bits,
                has_null,
            },
            negated,
        },
        nullable || has_null,
    ))
}

fn bind_in_f64(
    target: FloatExpr,
    nullable: bool,
    list: &[Expr],
    negated: bool,
) -> Option<(BoolExpr, bool)> {
    let mut bits = Vec::with_capacity(list.len());
    let mut has_null = false;
    for item in list {
        if is_null_literal(item) {
            has_null = true;
        } else {
            let raw = parse_f64_cast_or_lit(item)?.to_bits();
            bits.push(if (raw << 1) == 0 { 0 } else { raw });
        }
    }
    Some((
        BoolExpr::InList {
            list: InListKind::F64 {
                expr: Box::new(target),
                bits,
                has_null,
            },
            negated,
        },
        nullable || has_null,
    ))
}

fn bind_in_float(
    expr: &Expr,
    list: &[Expr],
    negated: bool,
    input: &Schema,
) -> Option<(BoolExpr, bool)> {
    if let Some((target, n)) = bind_float32(expr, input) {
        return bind_in_f32(target, n, list, negated);
    }
    let (target, n) = bind_float(expr, input)?;
    bind_in_f64(target, n, list, negated)
}

fn parse_f64_cast_or_lit(expr: &Expr) -> Option<f64> {
    if let Expr::Cast {
        expr, data_type, ..
    } = unwrap_nested(expr)
        && (is_double_type(data_type) || is_float32_type(data_type))
    {
        if let Some(s) = parse_string_literal(expr) {
            return parse_special_f64_string(&s);
        }
        return parse_f64_literal(expr);
    }
    parse_f64_literal(expr)
}
