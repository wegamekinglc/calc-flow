//! Vectorized, single-pass chunk evaluator for row-local `Float64`, `Int64`,
//! and boolean filter expressions.

use std::{ops::Range, sync::Arc};

use datafusion::arrow::{
    array::{Array, ArrayRef, BooleanBufferBuilder, Float64Array, Int64Array},
    buffer::{NullBuffer, ScalarBuffer},
    record_batch::RecordBatch,
};

mod filter;
mod fused;

pub(crate) use filter::{FilterSelection, eval_filter_selection, filter_pass_through};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BinArith {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Debug)]
pub(crate) enum FloatExpr {
    Col(usize),
    CastInt(usize),
    Lit(f64),
    Neg(Box<Self>),
    Abs(Box<Self>),
    Sqrt(Box<Self>),
    Ln(Box<Self>),
    Exp(Box<Self>),
    Binary {
        op: BinArith,
        left: Box<Self>,
        right: Box<Self>,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum IntArith {
    Add,
    Sub,
    Mul,
}

#[derive(Clone, Debug)]
pub(crate) enum IntExpr {
    Col(usize),
    Lit(i64),
    Neg(Box<Self>),
    Abs(Box<Self>),
    Binary {
        op: IntArith,
        left: Box<Self>,
        right: Box<Self>,
    },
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

#[derive(Clone, Debug)]
pub(crate) enum BoolExpr {
    CmpFloat {
        op: CmpOp,
        left: FloatExpr,
        right: FloatExpr,
    },
    CmpInt {
        op: CmpOp,
        left: IntExpr,
        right: IntExpr,
    },
    And(Box<Self>, Box<Self>),
    Or(Box<Self>, Box<Self>),
    Not(Box<Self>),
}

/// Sentinel indicating a domain edge case (`sqrt(< 0)`, `ln(<= 0)`, or `Int64`
/// overflow) that must fall back to `DataFusion` for exact diagnostics.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EvalFallback;

#[inline]
pub(super) fn f64_col(batch: &RecordBatch, index: usize) -> &Float64Array {
    batch
        .column(index)
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("validated Float64 column")
}

#[inline]
pub(super) fn i64_col(batch: &RecordBatch, index: usize) -> &Int64Array {
    batch
        .column(index)
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("validated Int64 column")
}

pub(super) fn union_nulls(
    left: Option<&NullBuffer>,
    right: Option<&NullBuffer>,
) -> Option<NullBuffer> {
    NullBuffer::union(left, right)
}

fn slice_col_nulls(batch: &RecordBatch, col: usize, range: &Range<usize>) -> Option<NullBuffer> {
    batch
        .column(col)
        .nulls()
        .map(|n| n.slice(range.start, range.len()))
}

pub(super) fn collect_float_nulls(
    expr: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<NullBuffer> {
    match expr {
        FloatExpr::Col(idx) | FloatExpr::CastInt(idx) => slice_col_nulls(batch, *idx, range),
        FloatExpr::Lit(_) => None,
        FloatExpr::Neg(inner)
        | FloatExpr::Abs(inner)
        | FloatExpr::Sqrt(inner)
        | FloatExpr::Ln(inner)
        | FloatExpr::Exp(inner) => collect_float_nulls(inner, batch, range),
        FloatExpr::Binary { left, right, .. } => union_nulls(
            collect_float_nulls(left, batch, range).as_ref(),
            collect_float_nulls(right, batch, range).as_ref(),
        ),
    }
}

pub(super) fn collect_int_nulls(
    expr: &IntExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<NullBuffer> {
    match expr {
        IntExpr::Col(idx) => slice_col_nulls(batch, *idx, range),
        IntExpr::Lit(_) => None,
        IntExpr::Neg(inner) | IntExpr::Abs(inner) => collect_int_nulls(inner, batch, range),
        IntExpr::Binary { left, right, .. } => union_nulls(
            collect_int_nulls(left, batch, range).as_ref(),
            collect_int_nulls(right, batch, range).as_ref(),
        ),
    }
}

#[inline]
fn apply_bin_f64_slice(op: BinArith, dst: &mut [f64], rhs: &[f64]) {
    match op {
        BinArith::Add => dst.iter_mut().zip(rhs).for_each(|(d, &r)| *d += r),
        BinArith::Sub => dst.iter_mut().zip(rhs).for_each(|(d, &r)| *d -= r),
        BinArith::Mul => dst.iter_mut().zip(rhs).for_each(|(d, &r)| *d *= r),
        BinArith::Div => dst.iter_mut().zip(rhs).for_each(|(d, &r)| *d /= r),
    }
}

#[inline]
fn apply_bin_f64_scalar(op: BinArith, dst: &mut [f64], lit: f64) {
    match op {
        BinArith::Add => dst.iter_mut().for_each(|d| *d += lit),
        BinArith::Sub => dst.iter_mut().for_each(|d| *d -= lit),
        BinArith::Mul => dst.iter_mut().for_each(|d| *d *= lit),
        BinArith::Div => dst.iter_mut().for_each(|d| *d /= lit),
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "SQL CAST(Int64 AS DOUBLE) uses IEEE-754 i64-to-f64 conversion"
)]
#[inline]
fn apply_bin_f64_cast_int(op: BinArith, dst: &mut [f64], rhs: &[i64]) {
    match op {
        BinArith::Add => dst.iter_mut().zip(rhs).for_each(|(d, &r)| *d += r as f64),
        BinArith::Sub => dst.iter_mut().zip(rhs).for_each(|(d, &r)| *d -= r as f64),
        BinArith::Mul => dst.iter_mut().zip(rhs).for_each(|(d, &r)| *d *= r as f64),
        BinArith::Div => dst.iter_mut().zip(rhs).for_each(|(d, &r)| *d /= r as f64),
    }
}

fn map_f64_vec(
    inner: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
    nulls: Option<&NullBuffer>,
    op: impl Fn(f64) -> f64,
) -> Result<Vec<f64>, EvalFallback> {
    let mut dst = eval_f64_vec(inner, batch, range, nulls)?;
    for d in &mut dst {
        *d = op(*d);
    }
    Ok(dst)
}

fn eval_unary_f64_vec(
    expr: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
    nulls: Option<&NullBuffer>,
) -> Result<Vec<f64>, EvalFallback> {
    match expr {
        FloatExpr::Neg(inner) => map_f64_vec(inner, batch, range, nulls, |v| -v),
        FloatExpr::Abs(inner) => map_f64_vec(inner, batch, range, nulls, f64::abs),
        FloatExpr::Exp(inner) => map_f64_vec(inner, batch, range, nulls, f64::exp),
        FloatExpr::Sqrt(inner) => eval_sqrt_vec(inner, batch, range, nulls),
        FloatExpr::Ln(inner) => eval_ln_vec(inner, batch, range, nulls),
        _ => Err(EvalFallback),
    }
}

fn eval_sqrt_vec(
    inner: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
    nulls: Option<&NullBuffer>,
) -> Result<Vec<f64>, EvalFallback> {
    let mut dst = eval_f64_vec(inner, batch, range, nulls)?;
    if let Some(mask) = nulls {
        for (i, d) in dst.iter_mut().enumerate() {
            if mask.is_valid(i) {
                if *d < 0.0 {
                    return Err(EvalFallback);
                }
                *d = d.sqrt();
            }
        }
        return Ok(dst);
    }
    let mut bad = false;
    for d in &mut dst {
        bad |= *d < 0.0;
        *d = d.sqrt();
    }
    if bad { Err(EvalFallback) } else { Ok(dst) }
}

fn eval_ln_vec(
    inner: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
    nulls: Option<&NullBuffer>,
) -> Result<Vec<f64>, EvalFallback> {
    let mut dst = eval_f64_vec(inner, batch, range, nulls)?;
    if let Some(mask) = nulls {
        for (i, d) in dst.iter_mut().enumerate() {
            if mask.is_valid(i) {
                if *d <= 0.0 {
                    return Err(EvalFallback);
                }
                *d = d.ln();
            }
        }
        return Ok(dst);
    }
    let mut bad = false;
    for d in &mut dst {
        bad |= *d <= 0.0;
        *d = d.ln();
    }
    if bad { Err(EvalFallback) } else { Ok(dst) }
}

fn apply_rhs_f64_vec(
    op: BinArith,
    right: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
    nulls: Option<&NullBuffer>,
    dst: &mut [f64],
) -> Result<(), EvalFallback> {
    match right {
        FloatExpr::Col(idx) => {
            apply_bin_f64_slice(op, dst, &f64_col(batch, *idx).values()[range.clone()]);
        }
        FloatExpr::CastInt(idx) => {
            apply_bin_f64_cast_int(op, dst, &i64_col(batch, *idx).values()[range.clone()]);
        }
        FloatExpr::Lit(lit) => apply_bin_f64_scalar(op, dst, *lit),
        other => {
            let tmp = eval_f64_vec(other, batch, range, nulls)?;
            apply_bin_f64_slice(op, dst, &tmp);
        }
    }
    Ok(())
}

fn eval_binary_f64_vec(
    op: BinArith,
    left: &FloatExpr,
    right: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
    nulls: Option<&NullBuffer>,
) -> Result<Vec<f64>, EvalFallback> {
    let mut dst = eval_f64_vec(left, batch, range, nulls)?;
    if let Some(res) = fused::try_apply_rhs_unary_f64(op, right, batch, range, nulls, &mut dst) {
        res?;
        return Ok(dst);
    }
    apply_rhs_f64_vec(op, right, batch, range, nulls, &mut dst)?;
    Ok(dst)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "SQL CAST(Int64 AS DOUBLE) uses IEEE-754 i64-to-f64 conversion"
)]
pub(super) fn eval_f64_vec(
    expr: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
    nulls: Option<&NullBuffer>,
) -> Result<Vec<f64>, EvalFallback> {
    if let Some(vec) = fused::try_fused_float_vec(expr, batch, range) {
        return Ok(vec);
    }
    match expr {
        FloatExpr::Col(idx) => Ok(f64_col(batch, *idx).values()[range.clone()].to_vec()),
        FloatExpr::CastInt(idx) => Ok(i64_col(batch, *idx).values()[range.clone()]
            .iter()
            .map(|&s| s as f64)
            .collect()),
        FloatExpr::Lit(val) => Ok(vec![*val; range.len()]),
        FloatExpr::Binary { op, left, right } => {
            eval_binary_f64_vec(*op, left, right, batch, range, nulls)
        }
        other => eval_unary_f64_vec(other, batch, range, nulls),
    }
}

/// Evaluates `expr` over `batch[range]` into a `Float64Array` using fused
/// zero-memset single-pass loops and exact null-bitmap propagation.
pub(crate) fn eval_float_expr_slice(
    expr: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<ArrayRef, EvalFallback> {
    let nulls = collect_float_nulls(expr, batch, range);
    let dst = eval_f64_vec(expr, batch, range, nulls.as_ref())?;
    Ok(Arc::new(Float64Array::new(ScalarBuffer::from(dst), nulls)))
}

#[inline]
fn apply_int_op(op: IntArith, a: i64, b: i64) -> Option<i64> {
    match op {
        IntArith::Add => a.checked_add(b),
        IntArith::Sub => a.checked_sub(b),
        IntArith::Mul => a.checked_mul(b),
    }
}

fn apply_bin_i64_slice(
    op: IntArith,
    dst: &mut [i64],
    rhs: &[i64],
    nulls: Option<&NullBuffer>,
) -> Result<(), EvalFallback> {
    if let Some(mask) = nulls {
        for (i, (d, &r)) in dst.iter_mut().zip(rhs).enumerate() {
            if mask.is_valid(i) {
                *d = apply_int_op(op, *d, r).ok_or(EvalFallback)?;
            }
        }
        return Ok(());
    }
    for (d, &r) in dst.iter_mut().zip(rhs) {
        *d = apply_int_op(op, *d, r).ok_or(EvalFallback)?;
    }
    Ok(())
}

fn apply_bin_i64_scalar(
    op: IntArith,
    dst: &mut [i64],
    lit: i64,
    nulls: Option<&NullBuffer>,
) -> Result<(), EvalFallback> {
    if let Some(mask) = nulls {
        for (i, d) in dst.iter_mut().enumerate() {
            if mask.is_valid(i) {
                *d = apply_int_op(op, *d, lit).ok_or(EvalFallback)?;
            }
        }
        return Ok(());
    }
    for d in dst.iter_mut() {
        *d = apply_int_op(op, *d, lit).ok_or(EvalFallback)?;
    }
    Ok(())
}

fn eval_unary_i64_vec(
    is_abs: bool,
    inner: &IntExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
    nulls: Option<&NullBuffer>,
) -> Result<Vec<i64>, EvalFallback> {
    let mut dst = eval_i64_vec(inner, batch, range, nulls)?;
    for (i, d) in dst.iter_mut().enumerate() {
        if nulls.is_none_or(|m| m.is_valid(i)) {
            let next = if is_abs {
                d.checked_abs()
            } else {
                d.checked_neg()
            };
            *d = next.ok_or(EvalFallback)?;
        }
    }
    Ok(dst)
}

fn apply_rhs_i64_vec(
    op: IntArith,
    right: &IntExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
    nulls: Option<&NullBuffer>,
    dst: &mut [i64],
) -> Result<(), EvalFallback> {
    match right {
        IntExpr::Col(idx) => apply_bin_i64_slice(
            op,
            dst,
            &i64_col(batch, *idx).values()[range.clone()],
            nulls,
        ),
        IntExpr::Lit(lit) => apply_bin_i64_scalar(op, dst, *lit, nulls),
        other => {
            let tmp = eval_i64_vec(other, batch, range, nulls)?;
            apply_bin_i64_slice(op, dst, &tmp, nulls)
        }
    }
}

fn eval_binary_i64_vec(
    op: IntArith,
    left: &IntExpr,
    right: &IntExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
    nulls: Option<&NullBuffer>,
) -> Result<Vec<i64>, EvalFallback> {
    let mut dst = eval_i64_vec(left, batch, range, nulls)?;
    apply_rhs_i64_vec(op, right, batch, range, nulls, &mut dst)?;
    Ok(dst)
}

pub(super) fn eval_i64_vec(
    expr: &IntExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
    nulls: Option<&NullBuffer>,
) -> Result<Vec<i64>, EvalFallback> {
    match expr {
        IntExpr::Col(idx) => Ok(i64_col(batch, *idx).values()[range.clone()].to_vec()),
        IntExpr::Lit(val) => Ok(vec![*val; range.len()]),
        IntExpr::Neg(inner) => eval_unary_i64_vec(false, inner, batch, range, nulls),
        IntExpr::Abs(inner) => eval_unary_i64_vec(true, inner, batch, range, nulls),
        IntExpr::Binary { op, left, right } => {
            eval_binary_i64_vec(*op, left, right, batch, range, nulls)
        }
    }
}

/// Evaluates `expr` over `batch[range]` into an `Int64Array` with checked
/// overflow fallback and exact null-bitmap propagation.
pub(crate) fn eval_int_expr_slice(
    expr: &IntExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<ArrayRef, EvalFallback> {
    let nulls = collect_int_nulls(expr, batch, range);
    if nulls.is_none()
        && let Some(res) = fused::try_fused_int_array(expr, batch, range)
    {
        return res;
    }
    let dst = eval_i64_vec(expr, batch, range, nulls.as_ref())?;
    Ok(Arc::new(Int64Array::new(ScalarBuffer::from(dst), nulls)))
}

fn gather_col_nulls(batch: &RecordBatch, col: usize, sel: &[usize]) -> Option<NullBuffer> {
    let nulls = batch.column(col).nulls()?;
    let mut builder = BooleanBufferBuilder::new(sel.len());
    let mut any_null = false;
    for &idx in sel {
        let valid = nulls.is_valid(idx);
        any_null |= !valid;
        builder.append(valid);
    }
    any_null.then(|| NullBuffer::new(builder.finish()))
}

fn collect_float_nulls_sel(
    expr: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Option<NullBuffer> {
    match expr {
        FloatExpr::Col(idx) | FloatExpr::CastInt(idx) => gather_col_nulls(batch, *idx, sel),
        FloatExpr::Lit(_) => None,
        FloatExpr::Neg(inner)
        | FloatExpr::Abs(inner)
        | FloatExpr::Sqrt(inner)
        | FloatExpr::Ln(inner)
        | FloatExpr::Exp(inner) => collect_float_nulls_sel(inner, batch, sel),
        FloatExpr::Binary { left, right, .. } => union_nulls(
            collect_float_nulls_sel(left, batch, sel).as_ref(),
            collect_float_nulls_sel(right, batch, sel).as_ref(),
        ),
    }
}

/// Evaluates `FloatExpr` ONLY on the rows selected by `sel`.
pub(crate) fn eval_float_expr_selected(
    expr: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<ArrayRef, EvalFallback> {
    let nulls = collect_float_nulls_sel(expr, batch, sel);
    if let Some(arr) = fused::try_fused_float_selected(expr, batch, sel, nulls.clone()) {
        return Ok(arr);
    }
    let dst = eval_f64_sel_vec(expr, batch, sel, nulls.as_ref())?;
    Ok(Arc::new(Float64Array::new(ScalarBuffer::from(dst), nulls)))
}

#[allow(
    clippy::cast_precision_loss,
    reason = "SQL CAST(Int64 AS DOUBLE) uses IEEE-754 i64-to-f64 conversion"
)]
fn eval_f64_sel_vec(
    expr: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
    nulls: Option<&NullBuffer>,
) -> Result<Vec<f64>, EvalFallback> {
    match expr {
        FloatExpr::Col(idx) => {
            let src = f64_col(batch, *idx).values();
            Ok(sel.iter().map(|&i| src[i]).collect())
        }
        FloatExpr::CastInt(idx) => {
            let src = i64_col(batch, *idx).values();
            Ok(sel.iter().map(|&i| src[i] as f64).collect())
        }
        FloatExpr::Lit(val) => Ok(vec![*val; sel.len()]),
        FloatExpr::Binary { op, left, right } => {
            let mut dst = eval_f64_sel_vec(left, batch, sel, nulls)?;
            eval_f64_sel_rhs(*op, right, batch, sel, nulls, &mut dst)?;
            Ok(dst)
        }
        other => eval_unary_f64_sel_vec(other, batch, sel, nulls),
    }
}

fn apply_bin_f64_sel_col(op: BinArith, dst: &mut [f64], src: &[f64], sel: &[usize]) {
    match op {
        BinArith::Add => dst.iter_mut().zip(sel).for_each(|(d, &i)| *d += src[i]),
        BinArith::Sub => dst.iter_mut().zip(sel).for_each(|(d, &i)| *d -= src[i]),
        BinArith::Mul => dst.iter_mut().zip(sel).for_each(|(d, &i)| *d *= src[i]),
        BinArith::Div => dst.iter_mut().zip(sel).for_each(|(d, &i)| *d /= src[i]),
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "SQL CAST(Int64 AS DOUBLE) uses IEEE-754 i64-to-f64 conversion"
)]
fn apply_bin_f64_sel_cast_int(op: BinArith, dst: &mut [f64], src: &[i64], sel: &[usize]) {
    match op {
        BinArith::Add => dst
            .iter_mut()
            .zip(sel)
            .for_each(|(d, &i)| *d += src[i] as f64),
        BinArith::Sub => dst
            .iter_mut()
            .zip(sel)
            .for_each(|(d, &i)| *d -= src[i] as f64),
        BinArith::Mul => dst
            .iter_mut()
            .zip(sel)
            .for_each(|(d, &i)| *d *= src[i] as f64),
        BinArith::Div => dst
            .iter_mut()
            .zip(sel)
            .for_each(|(d, &i)| *d /= src[i] as f64),
    }
}

fn eval_f64_sel_rhs(
    op: BinArith,
    right: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
    nulls: Option<&NullBuffer>,
    dst: &mut [f64],
) -> Result<(), EvalFallback> {
    match right {
        FloatExpr::Col(idx) => {
            apply_bin_f64_sel_col(op, dst, f64_col(batch, *idx).values(), sel);
            Ok(())
        }
        FloatExpr::CastInt(idx) => {
            apply_bin_f64_sel_cast_int(op, dst, i64_col(batch, *idx).values(), sel);
            Ok(())
        }
        FloatExpr::Lit(val) => {
            apply_bin_f64_scalar(op, dst, *val);
            Ok(())
        }
        other => {
            let tmp = eval_f64_sel_vec(other, batch, sel, nulls)?;
            apply_bin_f64_slice(op, dst, &tmp);
            Ok(())
        }
    }
}

fn map_f64_sel_vec(
    inner: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
    nulls: Option<&NullBuffer>,
    op: impl Fn(f64) -> f64,
) -> Result<Vec<f64>, EvalFallback> {
    let mut dst = eval_f64_sel_vec(inner, batch, sel, nulls)?;
    for d in &mut dst {
        *d = op(*d);
    }
    Ok(dst)
}

fn eval_unary_f64_sel_vec(
    expr: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
    nulls: Option<&NullBuffer>,
) -> Result<Vec<f64>, EvalFallback> {
    match expr {
        FloatExpr::Neg(inner) => map_f64_sel_vec(inner, batch, sel, nulls, |v| -v),
        FloatExpr::Abs(inner) => map_f64_sel_vec(inner, batch, sel, nulls, f64::abs),
        FloatExpr::Exp(inner) => map_f64_sel_vec(inner, batch, sel, nulls, f64::exp),
        FloatExpr::Sqrt(inner) => eval_sqrt_sel_vec(inner, batch, sel, nulls),
        FloatExpr::Ln(inner) => eval_ln_sel_vec(inner, batch, sel, nulls),
        _ => Err(EvalFallback),
    }
}

fn eval_sqrt_sel_vec(
    inner: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
    nulls: Option<&NullBuffer>,
) -> Result<Vec<f64>, EvalFallback> {
    let mut dst = eval_f64_sel_vec(inner, batch, sel, nulls)?;
    if dst
        .iter()
        .enumerate()
        .any(|(i, &v)| nulls.is_none_or(|m| m.is_valid(i)) && v < 0.0)
    {
        return Err(EvalFallback);
    }
    for d in &mut dst {
        *d = d.sqrt();
    }
    Ok(dst)
}

fn eval_ln_sel_vec(
    inner: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
    nulls: Option<&NullBuffer>,
) -> Result<Vec<f64>, EvalFallback> {
    let mut dst = eval_f64_sel_vec(inner, batch, sel, nulls)?;
    if dst
        .iter()
        .enumerate()
        .any(|(i, &v)| nulls.is_none_or(|m| m.is_valid(i)) && v <= 0.0)
    {
        return Err(EvalFallback);
    }
    for d in &mut dst {
        *d = d.ln();
    }
    Ok(dst)
}

fn collect_int_nulls_sel(expr: &IntExpr, batch: &RecordBatch, sel: &[usize]) -> Option<NullBuffer> {
    match expr {
        IntExpr::Col(idx) => gather_col_nulls(batch, *idx, sel),
        IntExpr::Lit(_) => None,
        IntExpr::Neg(inner) | IntExpr::Abs(inner) => collect_int_nulls_sel(inner, batch, sel),
        IntExpr::Binary { left, right, .. } => union_nulls(
            collect_int_nulls_sel(left, batch, sel).as_ref(),
            collect_int_nulls_sel(right, batch, sel).as_ref(),
        ),
    }
}

/// Evaluates `IntExpr` ONLY on the rows selected by `sel`.
pub(crate) fn eval_int_expr_selected(
    expr: &IntExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<ArrayRef, EvalFallback> {
    let nulls = collect_int_nulls_sel(expr, batch, sel);
    let dst = eval_i64_sel_vec(expr, batch, sel, nulls.as_ref())?;
    Ok(Arc::new(Int64Array::new(ScalarBuffer::from(dst), nulls)))
}

fn eval_binary_i64_sel(
    op: IntArith,
    left: &IntExpr,
    right: &IntExpr,
    batch: &RecordBatch,
    sel: &[usize],
    nulls: Option<&NullBuffer>,
) -> Result<Vec<i64>, EvalFallback> {
    let mut dst = eval_i64_sel_vec(left, batch, sel, nulls)?;
    let tmp = eval_i64_sel_vec(right, batch, sel, nulls)?;
    apply_bin_i64_slice(op, &mut dst, &tmp, nulls)?;
    Ok(dst)
}

fn eval_i64_sel_vec(
    expr: &IntExpr,
    batch: &RecordBatch,
    sel: &[usize],
    nulls: Option<&NullBuffer>,
) -> Result<Vec<i64>, EvalFallback> {
    match expr {
        IntExpr::Col(idx) => {
            let src = i64_col(batch, *idx).values();
            Ok(sel.iter().map(|&i| src[i]).collect())
        }
        IntExpr::Lit(val) => Ok(vec![*val; sel.len()]),
        IntExpr::Neg(inner) => eval_unary_i64_sel(false, inner, batch, sel, nulls),
        IntExpr::Abs(inner) => eval_unary_i64_sel(true, inner, batch, sel, nulls),
        IntExpr::Binary { op, left, right } => {
            eval_binary_i64_sel(*op, left, right, batch, sel, nulls)
        }
    }
}

fn eval_unary_i64_sel(
    is_abs: bool,
    inner: &IntExpr,
    batch: &RecordBatch,
    sel: &[usize],
    nulls: Option<&NullBuffer>,
) -> Result<Vec<i64>, EvalFallback> {
    let mut dst = eval_i64_sel_vec(inner, batch, sel, nulls)?;
    for (i, d) in dst.iter_mut().enumerate() {
        if nulls.is_none_or(|m| m.is_valid(i)) {
            let next = if is_abs {
                d.checked_abs()
            } else {
                d.checked_neg()
            };
            *d = next.ok_or(EvalFallback)?;
        }
    }
    Ok(dst)
}
