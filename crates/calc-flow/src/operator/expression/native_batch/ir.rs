//! Typed intermediate representation for native vectorized batch expressions.

use datafusion::arrow::datatypes::{SchemaRef, TimeUnit};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BinArith {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum IntArith {
    Add,
    Sub,
    Mul,
    Rem,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum UIntArith {
    Rem,
    BitAnd,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CmpOp {
    Eq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum FloatMathUnary {
    Ceil,
    Floor,
    Round,
    Acos,
    Acosh,
    Asin,
    Asinh,
}

#[derive(Clone, Debug)]
pub(crate) enum FloatExpr {
    Col(usize),
    CastInt(usize),
    CastInt32(usize),
    CastUInt64(usize),
    CastUInt32(usize),
    CastFloat32(usize),
    CastIntExpr(Box<IntExpr>),
    CastInt32Expr(Box<Int32Expr>),
    CastF32Expr(Box<Float32Expr>),
    CastBoolExpr(Box<BoolExpr>),
    Lit(f64),
    Null,
    Neg(Box<Self>),
    Abs(Box<Self>),
    Sqrt(Box<Self>),
    GuardedSqrt(Box<Self>),
    Ln(Box<Self>),
    Exp(Box<Self>),
    NormInv(Box<Self>),
    MathUnary {
        op: FloatMathUnary,
        arg: Box<Self>,
    },
    Power {
        base: Box<Self>,
        exp: Box<Self>,
    },
    Binary {
        op: BinArith,
        left: Box<Self>,
        right: Box<Self>,
    },
    Case {
        branches: Vec<(BoolExpr, Self)>,
        else_expr: Option<Box<Self>>,
    },
    Coalesce(Vec<Self>),
}

#[derive(Clone, Debug)]
pub(crate) enum Float32Expr {
    Col(usize),
    CastFloat64(Box<FloatExpr>),
    CastInt32(usize),
    CastInt64(usize),
    Lit(f32),
    Null,
    Neg(Box<Self>),
    Abs(Box<Self>),
    Binary {
        op: BinArith,
        left: Box<Self>,
        right: Box<Self>,
    },
    Case {
        branches: Vec<(BoolExpr, Self)>,
        else_expr: Option<Box<Self>>,
    },
    Coalesce(Vec<Self>),
}

#[derive(Clone, Debug)]
pub(crate) enum IntExpr {
    Col(usize),
    TimestampCol(usize, TimeUnit),
    Date64Col(usize),
    CastInt32(usize),
    CastUInt32(usize),
    CastInt32Expr(Box<Int32Expr>),
    CastBoolExpr(Box<BoolExpr>),
    Lit(i64),
    Null,
    Neg(Box<Self>),
    Abs(Box<Self>),
    Binary {
        op: IntArith,
        left: Box<Self>,
        right: Box<Self>,
    },
    Case {
        branches: Vec<(BoolExpr, Self)>,
        else_expr: Option<Box<Self>>,
    },
    Coalesce(Vec<Self>),
}

#[derive(Clone, Debug)]
pub(crate) enum Int32Expr {
    Col(usize),
    Date32Col(usize),
    Lit(i32),
    Null,
    Neg(Box<Self>),
    Abs(Box<Self>),
    Binary {
        op: IntArith,
        left: Box<Self>,
        right: Box<Self>,
    },
    Case {
        branches: Vec<(BoolExpr, Self)>,
        else_expr: Option<Box<Self>>,
    },
    Coalesce(Vec<Self>),
}

#[derive(Clone, Debug)]
pub(crate) enum UIntExpr {
    Col(usize),
    CastIntExpr(Box<IntExpr>),
    Lit(u64),
    Null,
    Binary {
        op: UIntArith,
        left: Box<Self>,
        right: Box<Self>,
    },
}

#[derive(Clone, Debug)]
pub(crate) enum Utf8Expr {
    Col(usize),
    Lit(String),
    Null,
    Case {
        branches: Vec<(BoolExpr, Self)>,
        else_expr: Option<Box<Self>>,
    },
    Coalesce(Vec<Self>),
}

#[derive(Clone, Debug)]
pub(crate) enum NullCheckTarget {
    Col(usize),
    Float(Box<FloatExpr>),
    Float32(Box<Float32Expr>),
    Int(Box<IntExpr>),
    Int32(Box<Int32Expr>),
    Bool(Box<BoolExpr>),
    Utf8(Box<Utf8Expr>),
}

#[derive(Clone, Debug)]
pub(crate) enum InListKind {
    F64 {
        expr: Box<FloatExpr>,
        bits: Vec<u64>,
        has_null: bool,
    },
    F32 {
        expr: Box<Float32Expr>,
        bits: Vec<u32>,
        has_null: bool,
    },
    I64 {
        expr: Box<IntExpr>,
        values: Vec<i64>,
        has_null: bool,
    },
    I32 {
        expr: Box<Int32Expr>,
        values: Vec<i32>,
        has_null: bool,
    },
    Utf8 {
        expr: Box<Utf8Expr>,
        values: Vec<String>,
        has_null: bool,
    },
}

#[derive(Clone, Debug)]
pub(crate) enum BoolExpr {
    Col(usize),
    Lit(Option<bool>),
    CmpFloat {
        op: CmpOp,
        left: Box<FloatExpr>,
        right: Box<FloatExpr>,
    },
    CmpF32 {
        op: CmpOp,
        left: Box<Float32Expr>,
        right: Box<Float32Expr>,
    },
    CmpInt {
        op: CmpOp,
        left: Box<IntExpr>,
        right: Box<IntExpr>,
    },
    CmpI32 {
        op: CmpOp,
        left: Box<Int32Expr>,
        right: Box<Int32Expr>,
    },
    CmpU64 {
        op: CmpOp,
        left: Box<UIntExpr>,
        right: Box<UIntExpr>,
    },
    CmpBool {
        op: CmpOp,
        left: Box<Self>,
        right: Box<Self>,
    },
    CmpUtf8 {
        op: CmpOp,
        left: Box<Utf8Expr>,
        right: Box<Utf8Expr>,
    },
    IsNull {
        target: NullCheckTarget,
        negated: bool,
    },
    IsNan(Box<FloatExpr>),
    InList {
        list: InListKind,
        negated: bool,
    },
    And(Box<Self>, Box<Self>),
    Or(Box<Self>, Box<Self>),
    Not(Box<Self>),
    Case {
        branches: Vec<(Self, Self)>,
        else_expr: Option<Box<Self>>,
    },
    Coalesce(Vec<Self>),
}

#[derive(Clone, Debug)]
pub(crate) enum OutputCol {
    PassThrough(usize),
    Float(FloatExpr),
    Float32(Float32Expr),
    Int(IntExpr),
    Int32(Int32Expr),
    Bool(BoolExpr),
    Utf8(Utf8Expr),
}

pub(crate) struct BoundNativeExpr {
    pub(super) multi_output: Option<Box<super::multi_output::MultiOutput>>,
    pub(crate) cols: Vec<OutputCol>,
    pub(crate) filter: Option<BoolExpr>,
    pub(crate) schema: SchemaRef,
}

fn math_unary_is_heavy(op: FloatMathUnary) -> bool {
    matches!(
        op,
        FloatMathUnary::Acos | FloatMathUnary::Acosh | FloatMathUnary::Asin | FloatMathUnary::Asinh
    )
}

fn case_has_heavy_float_op(
    branches: &[(BoolExpr, FloatExpr)],
    else_expr: Option<&FloatExpr>,
) -> bool {
    branches.iter().any(|(_, v)| float_has_heavy_op(v)) || else_expr.is_some_and(float_has_heavy_op)
}

fn float_is_direct_heavy(expr: &FloatExpr) -> bool {
    matches!(
        expr,
        FloatExpr::Sqrt(_)
            | FloatExpr::GuardedSqrt(_)
            | FloatExpr::Ln(_)
            | FloatExpr::Exp(_)
            | FloatExpr::NormInv(_)
            | FloatExpr::Power { .. }
    )
}

fn float_composite_has_heavy_op(expr: &FloatExpr) -> bool {
    match expr {
        FloatExpr::Binary { left, right, .. } => {
            float_has_heavy_op(left) || float_has_heavy_op(right)
        }
        FloatExpr::Case {
            branches,
            else_expr,
        } => case_has_heavy_float_op(branches, else_expr.as_deref()),
        FloatExpr::Coalesce(args) => args.iter().any(float_has_heavy_op),
        _ => false,
    }
}

pub(crate) fn float_has_heavy_op(expr: &FloatExpr) -> bool {
    if float_is_direct_heavy(expr) {
        return true;
    }
    match expr {
        FloatExpr::MathUnary { op, arg } => math_unary_is_heavy(*op) || float_has_heavy_op(arg),
        FloatExpr::Neg(e) | FloatExpr::Abs(e) => float_has_heavy_op(e),
        other => float_composite_has_heavy_op(other),
    }
}
