//! Vectorized, single-pass chunk evaluator for row-local `Float64`, `Float32`,
//! `Int64`, `Int32`, `Boolean`, and `Utf8` expressions and filters.

use std::{ops::Range, sync::Arc};

use datafusion::arrow::{
    array::{
        Array, ArrayRef, BooleanBufferBuilder, Date64Array, Float64Array, Int64Array,
        TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
        TimestampSecondArray, UInt32Array, UInt64Array,
    },
    buffer::{NullBuffer, ScalarBuffer},
    datatypes::TimeUnit,
    record_batch::RecordBatch,
};

mod case_coalesce;
pub(super) mod filter;
mod fused;
pub(super) mod norminv;
mod typed;

pub(crate) use super::ir::{
    BinArith, BoolExpr, CmpOp, Float32Expr, FloatExpr, FloatMathUnary, InListKind, Int32Expr,
    IntArith, IntExpr, NullCheckTarget, UIntArith, UIntExpr, Utf8Expr,
};
pub(crate) use filter::{
    FastMaskedFilter, FilterSelection, eval_filter_selection, filter_pass_through,
    try_eval_fast_masked_filter, try_eval_fast_masked_filter_group,
};
use filter::{eval_bool_trits, eval_bool_trits_sel};
pub(crate) use typed::{
    eval_bool_expr_selected, eval_bool_expr_slice, eval_f32_expr_selected, eval_f32_expr_slice,
    eval_i32_expr_selected, eval_i32_expr_slice, eval_uint_expr_selected, eval_uint_expr_slice,
    eval_utf8_expr_selected, eval_utf8_expr_slice,
};

use case_coalesce::{
    eval_f64_case_sel, eval_f64_case_slice, eval_f64_coalesce_sel, eval_f64_coalesce_slice,
    eval_i64_case_sel, eval_i64_case_slice, eval_i64_coalesce_sel, eval_i64_coalesce_slice,
};
use typed::{
    all_null_buffer, eval_f32_array_sel, eval_f32_array_slice, eval_i32_array_sel,
    eval_i32_array_slice, f32_col, i32_col,
};

/// Sentinel indicating a domain edge case (`sqrt(< 0)`, `ln(<= 0)`, or integer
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

#[inline]
pub(super) fn u64_col(batch: &RecordBatch, index: usize) -> &UInt64Array {
    batch
        .column(index)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .expect("validated UInt64 column")
}

#[inline]
pub(super) fn timestamp_values(batch: &RecordBatch, index: usize, unit: TimeUnit) -> &[i64] {
    let col = batch.column(index).as_any();
    match unit {
        TimeUnit::Second => col
            .downcast_ref::<TimestampSecondArray>()
            .expect("validated TimestampSecond column")
            .values(),
        TimeUnit::Millisecond => col
            .downcast_ref::<TimestampMillisecondArray>()
            .expect("validated TimestampMillisecond column")
            .values(),
        TimeUnit::Microsecond => col
            .downcast_ref::<TimestampMicrosecondArray>()
            .expect("validated TimestampMicrosecond column")
            .values(),
        TimeUnit::Nanosecond => col
            .downcast_ref::<TimestampNanosecondArray>()
            .expect("validated TimestampNanosecond column")
            .values(),
    }
}

#[inline]
pub(super) fn date64_values(batch: &RecordBatch, index: usize) -> &[i64] {
    batch
        .column(index)
        .as_any()
        .downcast_ref::<Date64Array>()
        .expect("validated Date64 column")
        .values()
}

#[inline]
fn u32_col(batch: &RecordBatch, index: usize) -> &UInt32Array {
    batch
        .column(index)
        .as_any()
        .downcast_ref::<UInt32Array>()
        .expect("validated UInt32 column")
}

pub(super) fn union_nulls(
    left: Option<&NullBuffer>,
    right: Option<&NullBuffer>,
) -> Option<NullBuffer> {
    NullBuffer::union(left, right)
}

pub(super) fn slice_col_nulls(
    batch: &RecordBatch,
    col: usize,
    range: &Range<usize>,
) -> Option<NullBuffer> {
    batch
        .column(col)
        .nulls()
        .map(|n| n.slice(range.start, range.len()))
}

pub(super) fn gather_col_nulls(
    batch: &RecordBatch,
    col: usize,
    sel: &[usize],
) -> Option<NullBuffer> {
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

pub(super) fn collect_float_nulls(
    expr: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<NullBuffer> {
    match expr {
        FloatExpr::Col(idx)
        | FloatExpr::CastInt(idx)
        | FloatExpr::CastInt32(idx)
        | FloatExpr::CastUInt64(idx)
        | FloatExpr::CastUInt32(idx)
        | FloatExpr::CastFloat32(idx) => slice_col_nulls(batch, *idx, range),
        FloatExpr::Null => all_null_buffer(range.len()),
        FloatExpr::Neg(inner)
        | FloatExpr::Abs(inner)
        | FloatExpr::Sqrt(inner)
        | FloatExpr::GuardedSqrt(inner)
        | FloatExpr::Ln(inner)
        | FloatExpr::Exp(inner)
        | FloatExpr::MathUnary { arg: inner, .. } => collect_float_nulls(inner, batch, range),
        FloatExpr::Binary { left, right, .. }
        | FloatExpr::Power {
            base: left,
            exp: right,
        } => union_nulls(
            collect_float_nulls(left, batch, range).as_ref(),
            collect_float_nulls(right, batch, range).as_ref(),
        ),
        _ => None,
    }
}

pub(super) fn collect_float_nulls_sel(
    expr: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Option<NullBuffer> {
    match expr {
        FloatExpr::Col(idx)
        | FloatExpr::CastInt(idx)
        | FloatExpr::CastInt32(idx)
        | FloatExpr::CastUInt64(idx)
        | FloatExpr::CastUInt32(idx)
        | FloatExpr::CastFloat32(idx) => gather_col_nulls(batch, *idx, sel),
        FloatExpr::Null => all_null_buffer(sel.len()),
        FloatExpr::Neg(inner)
        | FloatExpr::Abs(inner)
        | FloatExpr::Sqrt(inner)
        | FloatExpr::GuardedSqrt(inner)
        | FloatExpr::Ln(inner)
        | FloatExpr::Exp(inner)
        | FloatExpr::MathUnary { arg: inner, .. } => collect_float_nulls_sel(inner, batch, sel),
        FloatExpr::Binary { left, right, .. }
        | FloatExpr::Power {
            base: left,
            exp: right,
        } => union_nulls(
            collect_float_nulls_sel(left, batch, sel).as_ref(),
            collect_float_nulls_sel(right, batch, sel).as_ref(),
        ),
        _ => None,
    }
}

fn float_needs_dynamic_nulls(expr: &FloatExpr) -> bool {
    match expr {
        FloatExpr::Case { .. }
        | FloatExpr::Coalesce(_)
        | FloatExpr::NormInv(_)
        | FloatExpr::CastIntExpr(_)
        | FloatExpr::CastInt32Expr(_)
        | FloatExpr::CastF32Expr(_)
        | FloatExpr::CastBoolExpr(_) => true,
        FloatExpr::Neg(e)
        | FloatExpr::Abs(e)
        | FloatExpr::Sqrt(e)
        | FloatExpr::GuardedSqrt(e)
        | FloatExpr::Ln(e)
        | FloatExpr::Exp(e)
        | FloatExpr::MathUnary { arg: e, .. } => float_needs_dynamic_nulls(e),
        FloatExpr::Binary { left, right, .. }
        | FloatExpr::Power {
            base: left,
            exp: right,
        } => float_needs_dynamic_nulls(left) || float_needs_dynamic_nulls(right),
        _ => false,
    }
}

fn int_needs_dynamic_nulls(expr: &IntExpr) -> bool {
    match expr {
        IntExpr::Case { .. }
        | IntExpr::Coalesce(_)
        | IntExpr::CastInt32Expr(_)
        | IntExpr::CastBoolExpr(_) => true,
        IntExpr::Neg(e) | IntExpr::Abs(e) => int_needs_dynamic_nulls(e),
        IntExpr::Binary { left, right, .. } => {
            int_needs_dynamic_nulls(left) || int_needs_dynamic_nulls(right)
        }
        _ => false,
    }
}

pub(super) fn collect_int_nulls(
    expr: &IntExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<NullBuffer> {
    match expr {
        IntExpr::Col(idx)
        | IntExpr::TimestampCol(idx, _)
        | IntExpr::Date64Col(idx)
        | IntExpr::CastInt32(idx)
        | IntExpr::CastUInt32(idx) => slice_col_nulls(batch, *idx, range),
        IntExpr::Null => all_null_buffer(range.len()),
        IntExpr::Neg(inner) | IntExpr::Abs(inner) => collect_int_nulls(inner, batch, range),
        IntExpr::Binary { left, right, .. } => union_nulls(
            collect_int_nulls(left, batch, range).as_ref(),
            collect_int_nulls(right, batch, range).as_ref(),
        ),
        _ => None,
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

fn apply_guarded_sqrt(vals: &mut [f64]) {
    for d in vals {
        *d = if filter::cmp_f64_total(CmpOp::Lt, *d, 0.0) {
            f64::NAN
        } else {
            d.sqrt()
        };
    }
}

fn apply_sqrt_checked(vals: &mut [f64], nulls: Option<&NullBuffer>) -> Result<(), EvalFallback> {
    if let Some(mask) = nulls {
        for (i, d) in vals.iter_mut().enumerate() {
            if mask.is_valid(i) {
                if *d < 0.0 {
                    return Err(EvalFallback);
                }
                *d = d.sqrt();
            }
        }
        return Ok(());
    }
    let mut bad = false;
    for d in vals {
        bad |= *d < 0.0;
        *d = d.sqrt();
    }
    if bad { Err(EvalFallback) } else { Ok(()) }
}

fn apply_ln_checked(vals: &mut [f64], nulls: Option<&NullBuffer>) -> Result<(), EvalFallback> {
    if let Some(mask) = nulls {
        for (i, d) in vals.iter_mut().enumerate() {
            if mask.is_valid(i) {
                if *d <= 0.0 {
                    return Err(EvalFallback);
                }
                *d = d.ln();
            }
        }
        return Ok(());
    }
    let mut bad = false;
    for d in vals {
        bad |= *d <= 0.0;
        *d = d.ln();
    }
    if bad { Err(EvalFallback) } else { Ok(()) }
}

#[derive(Clone, Copy)]
enum F64UnaryOp {
    Neg,
    Abs,
    Exp,
    GuardedSqrt,
    Sqrt,
    Ln,
    Math(FloatMathUnary),
}

fn split_f64_unary(expr: &FloatExpr) -> Option<(F64UnaryOp, &FloatExpr)> {
    match expr {
        FloatExpr::Neg(inner) => Some((F64UnaryOp::Neg, inner)),
        FloatExpr::Abs(inner) => Some((F64UnaryOp::Abs, inner)),
        FloatExpr::Exp(inner) => Some((F64UnaryOp::Exp, inner)),
        FloatExpr::GuardedSqrt(inner) => Some((F64UnaryOp::GuardedSqrt, inner)),
        FloatExpr::Sqrt(inner) => Some((F64UnaryOp::Sqrt, inner)),
        FloatExpr::Ln(inner) => Some((F64UnaryOp::Ln, inner)),
        FloatExpr::MathUnary { op, arg } => Some((F64UnaryOp::Math(*op), arg)),
        _ => None,
    }
}

pub(super) fn apply_float_math_unary(op: FloatMathUnary, vals: &mut [f64]) {
    match op {
        FloatMathUnary::Ceil => vals.iter_mut().for_each(|d| *d = d.ceil()),
        FloatMathUnary::Floor => vals.iter_mut().for_each(|d| *d = d.floor()),
        FloatMathUnary::Round => vals.iter_mut().for_each(|d| *d = d.round()),
        FloatMathUnary::Acos => vals.iter_mut().for_each(|d| *d = d.acos()),
        FloatMathUnary::Acosh => vals.iter_mut().for_each(|d| *d = d.acosh()),
        FloatMathUnary::Asin => vals.iter_mut().for_each(|d| *d = d.asin()),
        FloatMathUnary::Asinh => vals.iter_mut().for_each(|d| *d = d.asinh()),
    }
}

fn apply_f64_unary(
    op: F64UnaryOp,
    vals: &mut [f64],
    nulls: Option<&NullBuffer>,
) -> Result<(), EvalFallback> {
    match op {
        F64UnaryOp::Neg => vals.iter_mut().for_each(|d| *d = -*d),
        F64UnaryOp::Abs => vals.iter_mut().for_each(|d| *d = d.abs()),
        F64UnaryOp::Exp => vals.iter_mut().for_each(|d| *d = d.exp()),
        F64UnaryOp::GuardedSqrt => apply_guarded_sqrt(vals),
        F64UnaryOp::Sqrt => apply_sqrt_checked(vals, nulls)?,
        F64UnaryOp::Ln => apply_ln_checked(vals, nulls)?,
        F64UnaryOp::Math(math) => apply_float_math_unary(math, vals),
    }
    Ok(())
}

fn apply_power_f64_slice(dst: &mut [f64], rhs: &[f64]) {
    dst.iter_mut().zip(rhs).for_each(|(d, &r)| *d = d.powf(r));
}

fn map_float_math_unary(op: FloatMathUnary, src: &[f64]) -> Vec<f64> {
    match op {
        FloatMathUnary::Ceil => src.iter().map(|&v| v.ceil()).collect(),
        FloatMathUnary::Floor => src.iter().map(|&v| v.floor()).collect(),
        FloatMathUnary::Round => src.iter().map(|&v| v.round()).collect(),
        FloatMathUnary::Acos => src.iter().map(|&v| v.acos()).collect(),
        FloatMathUnary::Acosh => src.iter().map(|&v| v.acosh()).collect(),
        FloatMathUnary::Asin => src.iter().map(|&v| v.asin()).collect(),
        FloatMathUnary::Asinh => src.iter().map(|&v| v.asinh()).collect(),
    }
}

fn eval_unary_col_f64_vec(
    op: F64UnaryOp,
    src: &[f64],
    nulls: Option<&NullBuffer>,
) -> Result<Vec<f64>, EvalFallback> {
    match op {
        F64UnaryOp::Neg => Ok(src.iter().map(|&v| -v).collect()),
        F64UnaryOp::Abs => Ok(src.iter().map(|&v| v.abs()).collect()),
        F64UnaryOp::Exp => Ok(src.iter().map(|&v| v.exp()).collect()),
        F64UnaryOp::GuardedSqrt => Ok(src
            .iter()
            .map(|&v| {
                if filter::cmp_f64_total(CmpOp::Lt, v, 0.0) {
                    f64::NAN
                } else {
                    v.sqrt()
                }
            })
            .collect()),
        F64UnaryOp::Math(math) => Ok(map_float_math_unary(math, src)),
        F64UnaryOp::Sqrt | F64UnaryOp::Ln => {
            let mut dst = src.to_vec();
            apply_f64_unary(op, &mut dst, nulls)?;
            Ok(dst)
        }
    }
}

fn eval_power_f64_vec(
    base: &FloatExpr,
    exp: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
    nulls: Option<&NullBuffer>,
) -> Result<Vec<f64>, EvalFallback> {
    if let FloatExpr::Col(b_idx) = base {
        let src = &f64_col(batch, *b_idx).values()[range.clone()];
        match exp {
            FloatExpr::Lit(lit) => return Ok(src.iter().map(|&v| v.powf(*lit)).collect()),
            FloatExpr::Col(e_idx) => {
                let rhs = &f64_col(batch, *e_idx).values()[range.clone()];
                return Ok(src.iter().zip(rhs).map(|(&x, &y)| x.powf(y)).collect());
            }
            _ => {}
        }
    }
    let mut dst = eval_f64_vec(base, batch, range, nulls)?;
    match exp {
        FloatExpr::Lit(lit) => dst.iter_mut().for_each(|d| *d = d.powf(*lit)),
        FloatExpr::Col(idx) => {
            apply_power_f64_slice(&mut dst, &f64_col(batch, *idx).values()[range.clone()]);
        }
        other => {
            let rhs = eval_f64_vec(other, batch, range, nulls)?;
            apply_power_f64_slice(&mut dst, &rhs);
        }
    }
    Ok(dst)
}

fn eval_power_f64_sel_vec(
    base: &FloatExpr,
    exp: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
    nulls: Option<&NullBuffer>,
) -> Result<Vec<f64>, EvalFallback> {
    let mut dst = eval_f64_sel_vec(base, batch, sel, nulls)?;
    match exp {
        FloatExpr::Lit(lit) => dst.iter_mut().for_each(|d| *d = d.powf(*lit)),
        FloatExpr::Col(idx) => {
            let src = f64_col(batch, *idx).values();
            dst.iter_mut()
                .zip(sel)
                .for_each(|(d, &i)| *d = d.powf(src[i]));
        }
        other => {
            let rhs = eval_f64_sel_vec(other, batch, sel, nulls)?;
            apply_power_f64_slice(&mut dst, &rhs);
        }
    }
    Ok(dst)
}

fn eval_unary_f64_vec(
    expr: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
    nulls: Option<&NullBuffer>,
) -> Result<Vec<f64>, EvalFallback> {
    let (op, inner) = split_f64_unary(expr).ok_or(EvalFallback)?;
    if let FloatExpr::Col(idx) = inner {
        let src = &f64_col(batch, *idx).values()[range.clone()];
        return eval_unary_col_f64_vec(op, src, nulls);
    }
    let mut dst = eval_f64_vec(inner, batch, range, nulls)?;
    apply_f64_unary(op, &mut dst, nulls)?;
    Ok(dst)
}

fn apply_bin_f64_cast_i32(op: BinArith, dst: &mut [f64], rhs: &[i32]) {
    match op {
        BinArith::Add => dst
            .iter_mut()
            .zip(rhs)
            .for_each(|(d, &r)| *d += f64::from(r)),
        BinArith::Sub => dst
            .iter_mut()
            .zip(rhs)
            .for_each(|(d, &r)| *d -= f64::from(r)),
        BinArith::Mul => dst
            .iter_mut()
            .zip(rhs)
            .for_each(|(d, &r)| *d *= f64::from(r)),
        BinArith::Div => dst
            .iter_mut()
            .zip(rhs)
            .for_each(|(d, &r)| *d /= f64::from(r)),
    }
}

fn apply_bin_f64_cast_f32(op: BinArith, dst: &mut [f64], rhs: &[f32]) {
    match op {
        BinArith::Add => dst
            .iter_mut()
            .zip(rhs)
            .for_each(|(d, &r)| *d += f64::from(r)),
        BinArith::Sub => dst
            .iter_mut()
            .zip(rhs)
            .for_each(|(d, &r)| *d -= f64::from(r)),
        BinArith::Mul => dst
            .iter_mut()
            .zip(rhs)
            .for_each(|(d, &r)| *d *= f64::from(r)),
        BinArith::Div => dst
            .iter_mut()
            .zip(rhs)
            .for_each(|(d, &r)| *d /= f64::from(r)),
    }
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
        FloatExpr::CastInt32(idx) => {
            apply_bin_f64_cast_i32(op, dst, &i32_col(batch, *idx).values()[range.clone()]);
        }
        FloatExpr::CastFloat32(idx) => {
            apply_bin_f64_cast_f32(op, dst, &f32_col(batch, *idx).values()[range.clone()]);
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
    reason = "SQL numeric-to-DOUBLE casts follow IEEE-754 conversion semantics"
)]
fn eval_f64_cast_leaf(
    expr: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<Vec<f64>> {
    match expr {
        FloatExpr::CastInt(idx) => Some(
            i64_col(batch, *idx).values()[range.clone()]
                .iter()
                .map(|&s| s as f64)
                .collect(),
        ),
        FloatExpr::CastInt32(idx) => Some(
            i32_col(batch, *idx).values()[range.clone()]
                .iter()
                .map(|&s| f64::from(s))
                .collect(),
        ),
        FloatExpr::CastUInt64(idx) => Some(
            u64_col(batch, *idx).values()[range.clone()]
                .iter()
                .map(|&s| s as f64)
                .collect(),
        ),
        FloatExpr::CastUInt32(idx) => Some(
            u32_col(batch, *idx).values()[range.clone()]
                .iter()
                .map(|&s| f64::from(s))
                .collect(),
        ),
        FloatExpr::CastFloat32(idx) => Some(
            f32_col(batch, *idx).values()[range.clone()]
                .iter()
                .map(|&s| f64::from(s))
                .collect(),
        ),
        _ => None,
    }
}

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
        FloatExpr::Lit(val) => Ok(vec![*val; range.len()]),
        FloatExpr::Null => Ok(vec![0.0_f64; range.len()]),
        FloatExpr::Binary { op, left, right } => {
            eval_binary_f64_vec(*op, left, right, batch, range, nulls)
        }
        FloatExpr::Power { base, exp } => eval_power_f64_vec(base, exp, batch, range, nulls),
        FloatExpr::CastInt(_)
        | FloatExpr::CastInt32(_)
        | FloatExpr::CastUInt64(_)
        | FloatExpr::CastUInt32(_)
        | FloatExpr::CastFloat32(_) => eval_f64_cast_leaf(expr, batch, range).ok_or(EvalFallback),
        other => eval_unary_f64_vec(other, batch, range, nulls),
    }
}

fn trits_to_f64(trits: &[u8]) -> (Vec<f64>, Option<NullBuffer>) {
    let has_null = trits.contains(&2);
    let vals = trits
        .iter()
        .map(|&t| if t == 1 { 1.0 } else { 0.0 })
        .collect();
    let nulls = has_null.then(|| trits.iter().map(|&t| t != 2).collect::<NullBuffer>());
    (vals, nulls)
}

fn trits_to_i64(trits: &[u8]) -> (Vec<i64>, Option<NullBuffer>) {
    let has_null = trits.contains(&2);
    let vals = trits.iter().map(|&t| i64::from(t == 1)).collect();
    let nulls = has_null.then(|| trits.iter().map(|&t| t != 2).collect::<NullBuffer>());
    (vals, nulls)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "SQL CAST(Int64 AS DOUBLE) uses IEEE-754 i64-to-f64 conversion"
)]
fn eval_f64_dynamic_cast_slice(
    expr: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<f64>, Option<NullBuffer>), EvalFallback> {
    match expr {
        FloatExpr::CastIntExpr(inner) => {
            let (vals, nulls) = eval_i64_array_slice(inner, batch, range)?;
            Ok((vals.into_iter().map(|v| v as f64).collect(), nulls))
        }
        FloatExpr::CastInt32Expr(inner) => {
            let (vals, nulls) = eval_i32_array_slice(inner, batch, range)?;
            Ok((vals.into_iter().map(f64::from).collect(), nulls))
        }
        FloatExpr::CastF32Expr(inner) => {
            let (vals, nulls) = eval_f32_array_slice(inner, batch, range)?;
            Ok((vals.into_iter().map(f64::from).collect(), nulls))
        }
        other => eval_f64_dynamic_unary_slice(other, batch, range),
    }
}

fn eval_f64_dynamic_binary_slice(
    expr: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<f64>, Option<NullBuffer>), EvalFallback> {
    match expr {
        FloatExpr::Binary { op, left, right } => {
            let (mut lv, ln) = eval_f64_array_slice(left, batch, range)?;
            let (rv, rn) = eval_f64_array_slice(right, batch, range)?;
            apply_bin_f64_slice(*op, &mut lv, &rv);
            Ok((lv, union_nulls(ln.as_ref(), rn.as_ref())))
        }
        FloatExpr::Power { base, exp } => {
            let (mut lv, ln) = eval_f64_array_slice(base, batch, range)?;
            let (rv, rn) = eval_f64_array_slice(exp, batch, range)?;
            apply_power_f64_slice(&mut lv, &rv);
            Ok((lv, union_nulls(ln.as_ref(), rn.as_ref())))
        }
        other => eval_f64_dynamic_cast_slice(other, batch, range),
    }
}

fn eval_f64_dynamic_slice(
    expr: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<f64>, Option<NullBuffer>), EvalFallback> {
    match expr {
        FloatExpr::NormInv(arg) => norminv::eval_norminv_slice(arg, batch, range),
        FloatExpr::CastBoolExpr(inner) => Ok(trits_to_f64(&eval_bool_trits(inner, batch, range)?)),
        FloatExpr::Case {
            branches,
            else_expr,
        } => eval_f64_case_slice(branches, else_expr.as_deref(), batch, range),
        FloatExpr::Coalesce(args) => eval_f64_coalesce_slice(args, batch, range),
        other => eval_f64_dynamic_binary_slice(other, batch, range),
    }
}

fn eval_f64_dynamic_unary_slice(
    expr: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<f64>, Option<NullBuffer>), EvalFallback> {
    let (op, inner) = split_f64_unary(expr).ok_or(EvalFallback)?;
    let (mut vals, nulls) = eval_f64_array_slice(inner, batch, range)?;
    apply_f64_unary(op, &mut vals, nulls.as_ref())?;
    Ok((vals, nulls))
}

pub(super) fn eval_f64_array_slice(
    expr: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<f64>, Option<NullBuffer>), EvalFallback> {
    if float_needs_dynamic_nulls(expr) {
        return eval_f64_dynamic_slice(expr, batch, range);
    }
    let nulls = collect_float_nulls(expr, batch, range);
    let dst = eval_f64_vec(expr, batch, range, nulls.as_ref())?;
    Ok((dst, nulls))
}

/// Evaluates `expr` over `batch[range]` into a `Float64Array` using fused
/// zero-memset single-pass loops and exact null-bitmap propagation.
pub(crate) fn eval_float_expr_slice(
    expr: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<ArrayRef, EvalFallback> {
    let (dst, nulls) = eval_f64_array_slice(expr, batch, range)?;
    Ok(Arc::new(Float64Array::new(ScalarBuffer::from(dst), nulls)))
}

// ---------- Int64 ----------

#[inline]
fn apply_int_op(op: IntArith, a: i64, b: i64) -> Option<i64> {
    match op {
        IntArith::Add => a.checked_add(b),
        IntArith::Sub => a.checked_sub(b),
        IntArith::Mul => a.checked_mul(b),
        IntArith::Rem => a.checked_rem(b),
    }
}

#[inline]
fn apply_int_overflowing(op: IntArith, a: i64, b: i64) -> (i64, bool) {
    match op {
        IntArith::Add => a.overflowing_add(b),
        IntArith::Sub => a.overflowing_sub(b),
        IntArith::Mul => a.overflowing_mul(b),
        IntArith::Rem => {
            if b == 0 {
                (0, true)
            } else {
                a.overflowing_rem(b)
            }
        }
    }
}

#[inline]
fn signed_rem_pow2(x: i64, d: i64) -> i64 {
    let m = d - 1;
    let r = x & m;
    if x < 0 && r != 0 { r - d } else { r }
}

fn apply_bin_i64_nonnull(op: IntArith, dst: &mut [i64], rhs: &[i64]) -> Result<(), EvalFallback> {
    let mut overflow = false;
    for (d, &r) in dst.iter_mut().zip(rhs) {
        let (val, ov) = apply_int_overflowing(op, *d, r);
        *d = val;
        overflow |= ov;
    }
    if overflow { Err(EvalFallback) } else { Ok(()) }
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
    apply_bin_i64_nonnull(op, dst, rhs)
}

#[inline]
fn try_apply_i64_rem_scalar(dst: &mut [i64], lit: i64) -> bool {
    if lit > 0 && lit.unsigned_abs().is_power_of_two() {
        for d in dst.iter_mut() {
            *d = signed_rem_pow2(*d, lit);
        }
        return true;
    }
    if lit != 0 && lit != -1 {
        for d in dst.iter_mut() {
            *d %= lit;
        }
        return true;
    }
    false
}

#[inline]
fn apply_bin_i64_scalar_checked(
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
    let mut overflow = false;
    for d in dst.iter_mut() {
        let (val, ov) = apply_int_overflowing(op, *d, lit);
        *d = val;
        overflow |= ov;
    }
    if overflow { Err(EvalFallback) } else { Ok(()) }
}

fn apply_bin_i64_scalar(
    op: IntArith,
    dst: &mut [i64],
    lit: i64,
    nulls: Option<&NullBuffer>,
) -> Result<(), EvalFallback> {
    if matches!(op, IntArith::Rem) && try_apply_i64_rem_scalar(dst, lit) {
        return Ok(());
    }
    apply_bin_i64_scalar_checked(op, dst, lit, nulls)
}

fn apply_unary_i64_nonnull(is_abs: bool, dst: &mut [i64]) -> Result<(), EvalFallback> {
    let mut overflow = false;
    if is_abs {
        for d in dst.iter_mut() {
            let (val, ov) = d.overflowing_abs();
            *d = val;
            overflow |= ov;
        }
    } else {
        for d in dst.iter_mut() {
            let (val, ov) = d.overflowing_neg();
            *d = val;
            overflow |= ov;
        }
    }
    if overflow { Err(EvalFallback) } else { Ok(()) }
}

fn apply_unary_i64(
    is_abs: bool,
    dst: &mut [i64],
    nulls: Option<&NullBuffer>,
) -> Result<(), EvalFallback> {
    let Some(mask) = nulls else {
        return apply_unary_i64_nonnull(is_abs, dst);
    };
    for (i, d) in dst.iter_mut().enumerate() {
        if mask.is_valid(i) {
            let next = if is_abs {
                d.checked_abs()
            } else {
                d.checked_neg()
            };
            *d = next.ok_or(EvalFallback)?;
        }
    }
    Ok(())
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

fn eval_i64_leaf_vec(
    expr: &IntExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<Vec<i64>> {
    match expr {
        IntExpr::Col(idx) => Some(i64_col(batch, *idx).values()[range.clone()].to_vec()),
        IntExpr::TimestampCol(idx, unit) => {
            Some(timestamp_values(batch, *idx, *unit)[range.clone()].to_vec())
        }
        IntExpr::Date64Col(idx) => Some(date64_values(batch, *idx)[range.clone()].to_vec()),
        IntExpr::CastInt32(idx) => Some(
            i32_col(batch, *idx).values()[range.clone()]
                .iter()
                .map(|&v| i64::from(v))
                .collect(),
        ),
        IntExpr::CastUInt32(idx) => Some(
            u32_col(batch, *idx).values()[range.clone()]
                .iter()
                .map(|&v| i64::from(v))
                .collect(),
        ),
        IntExpr::Lit(val) => Some(vec![*val; range.len()]),
        IntExpr::Null => Some(vec![0_i64; range.len()]),
        _ => None,
    }
}

pub(super) fn eval_i64_vec(
    expr: &IntExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
    nulls: Option<&NullBuffer>,
) -> Result<Vec<i64>, EvalFallback> {
    if let Some(leaf) = eval_i64_leaf_vec(expr, batch, range) {
        return Ok(leaf);
    }
    match expr {
        IntExpr::Neg(inner) | IntExpr::Abs(inner) => {
            let mut dst = eval_i64_vec(inner, batch, range, nulls)?;
            apply_unary_i64(matches!(expr, IntExpr::Abs(_)), &mut dst, nulls)?;
            Ok(dst)
        }
        IntExpr::Binary { op, left, right } => {
            let mut dst = eval_i64_vec(left, batch, range, nulls)?;
            apply_rhs_i64_vec(*op, right, batch, range, nulls, &mut dst)?;
            Ok(dst)
        }
        _ => Err(EvalFallback),
    }
}

fn eval_i64_dynamic_arith_slice(
    expr: &IntExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<i64>, Option<NullBuffer>), EvalFallback> {
    match expr {
        IntExpr::Neg(inner) | IntExpr::Abs(inner) => {
            let (mut v, n) = eval_i64_array_slice(inner, batch, range)?;
            apply_unary_i64(matches!(expr, IntExpr::Abs(_)), &mut v, n.as_ref())?;
            Ok((v, n))
        }
        IntExpr::Binary { op, left, right } => {
            let (mut lv, ln) = eval_i64_array_slice(left, batch, range)?;
            let (rv, rn) = eval_i64_array_slice(right, batch, range)?;
            let nulls = union_nulls(ln.as_ref(), rn.as_ref());
            apply_bin_i64_slice(*op, &mut lv, &rv, nulls.as_ref())?;
            Ok((lv, nulls))
        }
        _ => Err(EvalFallback),
    }
}

fn eval_cast_bool_to_i64_slice(
    inner: &BoolExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<i64>, Option<NullBuffer>), EvalFallback> {
    if let BoolExpr::Col(idx) = inner {
        let col = batch
            .column(*idx)
            .as_any()
            .downcast_ref::<datafusion::arrow::array::BooleanArray>()
            .expect("validated Boolean column");
        let vals: Vec<i64> = col
            .values()
            .slice(range.start, range.len())
            .iter()
            .map(i64::from)
            .collect();
        return Ok((vals, slice_col_nulls(batch, *idx, range)));
    }
    Ok(trits_to_i64(&eval_bool_trits(inner, batch, range)?))
}

fn eval_i64_dynamic_slice(
    expr: &IntExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<i64>, Option<NullBuffer>), EvalFallback> {
    match expr {
        IntExpr::Case {
            branches,
            else_expr,
        } => eval_i64_case_slice(branches, else_expr.as_deref(), batch, range),
        IntExpr::Coalesce(args) => eval_i64_coalesce_slice(args, batch, range),
        IntExpr::CastInt32Expr(inner) => {
            let (v, n) = eval_i32_array_slice(inner, batch, range)?;
            Ok((v.into_iter().map(i64::from).collect(), n))
        }
        IntExpr::CastBoolExpr(inner) => eval_cast_bool_to_i64_slice(inner, batch, range),
        other => eval_i64_dynamic_arith_slice(other, batch, range),
    }
}

pub(super) fn eval_i64_array_slice(
    expr: &IntExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<i64>, Option<NullBuffer>), EvalFallback> {
    if int_needs_dynamic_nulls(expr) {
        return eval_i64_dynamic_slice(expr, batch, range);
    }
    let nulls = collect_int_nulls(expr, batch, range);
    let dst = eval_i64_vec(expr, batch, range, nulls.as_ref())?;
    Ok((dst, nulls))
}

/// Evaluates `expr` over `batch[range]` into an `Int64Array` with checked
/// overflow fallback and exact null-bitmap propagation.
pub(crate) fn eval_int_expr_slice(
    expr: &IntExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<ArrayRef, EvalFallback> {
    if !int_needs_dynamic_nulls(expr) {
        let nulls = collect_int_nulls(expr, batch, range);
        if nulls.is_none()
            && let Some(res) = fused::try_fused_int_array(expr, batch, range)
        {
            return res;
        }
        let dst = eval_i64_vec(expr, batch, range, nulls.as_ref())?;
        return Ok(Arc::new(Int64Array::new(ScalarBuffer::from(dst), nulls)));
    }
    let (dst, nulls) = eval_i64_dynamic_slice(expr, batch, range)?;
    Ok(Arc::new(Int64Array::new(ScalarBuffer::from(dst), nulls)))
}

// ---------- Selected Float64 ----------

#[allow(
    clippy::cast_precision_loss,
    reason = "SQL numeric-to-DOUBLE casts follow IEEE-754 conversion semantics"
)]
fn eval_f64_sel_cast_leaf(
    expr: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Option<Vec<f64>> {
    match expr {
        FloatExpr::CastInt(idx) => {
            let src = i64_col(batch, *idx).values();
            Some(sel.iter().map(|&i| src[i] as f64).collect())
        }
        FloatExpr::CastInt32(idx) => {
            let src = i32_col(batch, *idx).values();
            Some(sel.iter().map(|&i| f64::from(src[i])).collect())
        }
        FloatExpr::CastUInt64(idx) => {
            let src = u64_col(batch, *idx).values();
            Some(sel.iter().map(|&i| src[i] as f64).collect())
        }
        FloatExpr::CastUInt32(idx) => {
            let src = u32_col(batch, *idx).values();
            Some(sel.iter().map(|&i| f64::from(src[i])).collect())
        }
        FloatExpr::CastFloat32(idx) => {
            let src = f32_col(batch, *idx).values();
            Some(sel.iter().map(|&i| f64::from(src[i])).collect())
        }
        _ => None,
    }
}

pub(super) fn eval_f64_sel_vec(
    expr: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
    nulls: Option<&NullBuffer>,
) -> Result<Vec<f64>, EvalFallback> {
    if let Some(vec) = eval_f64_sel_cast_leaf(expr, batch, sel) {
        return Ok(vec);
    }
    match expr {
        FloatExpr::Col(idx) => {
            let src = f64_col(batch, *idx).values();
            Ok(sel.iter().map(|&i| src[i]).collect())
        }
        FloatExpr::Lit(val) => Ok(vec![*val; sel.len()]),
        FloatExpr::Null => Ok(vec![0.0_f64; sel.len()]),
        FloatExpr::Binary { op, left, right } => {
            let mut dst = eval_f64_sel_vec(left, batch, sel, nulls)?;
            eval_f64_sel_rhs(*op, right, batch, sel, nulls, &mut dst)?;
            Ok(dst)
        }
        FloatExpr::Power { base, exp } => eval_power_f64_sel_vec(base, exp, batch, sel, nulls),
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
        FloatExpr::CastInt32(idx) => {
            apply_bin_f64_sel_cast_i32(op, dst, i32_col(batch, *idx).values(), sel);
            Ok(())
        }
        FloatExpr::CastFloat32(idx) => {
            apply_bin_f64_sel_cast_f32(op, dst, f32_col(batch, *idx).values(), sel);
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

fn apply_bin_f64_sel_cast_i32(op: BinArith, dst: &mut [f64], src: &[i32], sel: &[usize]) {
    match op {
        BinArith::Add => dst
            .iter_mut()
            .zip(sel)
            .for_each(|(d, &i)| *d += f64::from(src[i])),
        BinArith::Sub => dst
            .iter_mut()
            .zip(sel)
            .for_each(|(d, &i)| *d -= f64::from(src[i])),
        BinArith::Mul => dst
            .iter_mut()
            .zip(sel)
            .for_each(|(d, &i)| *d *= f64::from(src[i])),
        BinArith::Div => dst
            .iter_mut()
            .zip(sel)
            .for_each(|(d, &i)| *d /= f64::from(src[i])),
    }
}

fn apply_bin_f64_sel_cast_f32(op: BinArith, dst: &mut [f64], src: &[f32], sel: &[usize]) {
    match op {
        BinArith::Add => dst
            .iter_mut()
            .zip(sel)
            .for_each(|(d, &i)| *d += f64::from(src[i])),
        BinArith::Sub => dst
            .iter_mut()
            .zip(sel)
            .for_each(|(d, &i)| *d -= f64::from(src[i])),
        BinArith::Mul => dst
            .iter_mut()
            .zip(sel)
            .for_each(|(d, &i)| *d *= f64::from(src[i])),
        BinArith::Div => dst
            .iter_mut()
            .zip(sel)
            .for_each(|(d, &i)| *d /= f64::from(src[i])),
    }
}

fn eval_unary_f64_sel_vec(
    expr: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
    nulls: Option<&NullBuffer>,
) -> Result<Vec<f64>, EvalFallback> {
    let (op, inner) = split_f64_unary(expr).ok_or(EvalFallback)?;
    let mut dst = eval_f64_sel_vec(inner, batch, sel, nulls)?;
    apply_f64_unary(op, &mut dst, nulls)?;
    Ok(dst)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "SQL CAST(Int64 AS DOUBLE) uses IEEE-754 i64-to-f64 conversion"
)]
fn eval_f64_dynamic_cast_sel(
    expr: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<f64>, Option<NullBuffer>), EvalFallback> {
    match expr {
        FloatExpr::CastIntExpr(inner) => {
            let (vals, nulls) = eval_i64_array_sel(inner, batch, sel)?;
            Ok((vals.into_iter().map(|v| v as f64).collect(), nulls))
        }
        FloatExpr::CastInt32Expr(inner) => {
            let (vals, nulls) = eval_i32_array_sel(inner, batch, sel)?;
            Ok((vals.into_iter().map(f64::from).collect(), nulls))
        }
        FloatExpr::CastF32Expr(inner) => {
            let (vals, nulls) = eval_f32_array_sel(inner, batch, sel)?;
            Ok((vals.into_iter().map(f64::from).collect(), nulls))
        }
        other => eval_f64_dynamic_unary_sel(other, batch, sel),
    }
}

fn eval_f64_dynamic_binary_sel(
    expr: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<f64>, Option<NullBuffer>), EvalFallback> {
    match expr {
        FloatExpr::Binary { op, left, right } => {
            let (mut lv, ln) = eval_f64_array_sel(left, batch, sel)?;
            let (rv, rn) = eval_f64_array_sel(right, batch, sel)?;
            apply_bin_f64_slice(*op, &mut lv, &rv);
            Ok((lv, union_nulls(ln.as_ref(), rn.as_ref())))
        }
        FloatExpr::Power { base, exp } => {
            let (mut lv, ln) = eval_f64_array_sel(base, batch, sel)?;
            let (rv, rn) = eval_f64_array_sel(exp, batch, sel)?;
            apply_power_f64_slice(&mut lv, &rv);
            Ok((lv, union_nulls(ln.as_ref(), rn.as_ref())))
        }
        other => eval_f64_dynamic_cast_sel(other, batch, sel),
    }
}

fn eval_f64_dynamic_sel(
    expr: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<f64>, Option<NullBuffer>), EvalFallback> {
    match expr {
        FloatExpr::NormInv(arg) => norminv::eval_norminv_sel(arg, batch, sel),
        FloatExpr::CastBoolExpr(inner) => {
            Ok(trits_to_f64(&eval_bool_trits_sel(inner, batch, sel)?))
        }
        FloatExpr::Case {
            branches,
            else_expr,
        } => eval_f64_case_sel(branches, else_expr.as_deref(), batch, sel),
        FloatExpr::Coalesce(args) => eval_f64_coalesce_sel(args, batch, sel),
        other => eval_f64_dynamic_binary_sel(other, batch, sel),
    }
}

fn eval_f64_dynamic_unary_sel(
    expr: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<f64>, Option<NullBuffer>), EvalFallback> {
    let (op, inner) = split_f64_unary(expr).ok_or(EvalFallback)?;
    let (mut vals, nulls) = eval_f64_array_sel(inner, batch, sel)?;
    apply_f64_unary(op, &mut vals, nulls.as_ref())?;
    Ok((vals, nulls))
}

pub(super) fn eval_f64_array_sel(
    expr: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<f64>, Option<NullBuffer>), EvalFallback> {
    if float_needs_dynamic_nulls(expr) {
        return eval_f64_dynamic_sel(expr, batch, sel);
    }
    let nulls = collect_float_nulls_sel(expr, batch, sel);
    let dst = eval_f64_sel_vec(expr, batch, sel, nulls.as_ref())?;
    Ok((dst, nulls))
}

/// Evaluates `FloatExpr` ONLY on the rows selected by `sel`.
pub(crate) fn eval_float_expr_selected(
    expr: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<ArrayRef, EvalFallback> {
    if !float_needs_dynamic_nulls(expr) {
        let nulls = collect_float_nulls_sel(expr, batch, sel);
        if let Some(arr) = fused::try_fused_float_selected(expr, batch, sel, nulls.clone()) {
            return Ok(arr);
        }
        let dst = eval_f64_sel_vec(expr, batch, sel, nulls.as_ref())?;
        return Ok(Arc::new(Float64Array::new(ScalarBuffer::from(dst), nulls)));
    }
    let (dst, nulls) = eval_f64_dynamic_sel(expr, batch, sel)?;
    Ok(Arc::new(Float64Array::new(ScalarBuffer::from(dst), nulls)))
}

// ---------- Selected Int64 ----------

fn collect_int_nulls_sel(expr: &IntExpr, batch: &RecordBatch, sel: &[usize]) -> Option<NullBuffer> {
    match expr {
        IntExpr::Col(idx)
        | IntExpr::TimestampCol(idx, _)
        | IntExpr::Date64Col(idx)
        | IntExpr::CastInt32(idx)
        | IntExpr::CastUInt32(idx) => gather_col_nulls(batch, *idx, sel),
        IntExpr::Null => all_null_buffer(sel.len()),
        IntExpr::Neg(inner) | IntExpr::Abs(inner) => collect_int_nulls_sel(inner, batch, sel),
        IntExpr::Binary { left, right, .. } => union_nulls(
            collect_int_nulls_sel(left, batch, sel).as_ref(),
            collect_int_nulls_sel(right, batch, sel).as_ref(),
        ),
        _ => None,
    }
}

fn eval_i64_leaf_sel_vec(expr: &IntExpr, batch: &RecordBatch, sel: &[usize]) -> Option<Vec<i64>> {
    match expr {
        IntExpr::Col(idx) => {
            let src = i64_col(batch, *idx).values();
            Some(sel.iter().map(|&i| src[i]).collect())
        }
        IntExpr::TimestampCol(idx, unit) => {
            let src = timestamp_values(batch, *idx, *unit);
            Some(sel.iter().map(|&i| src[i]).collect())
        }
        IntExpr::Date64Col(idx) => {
            let src = date64_values(batch, *idx);
            Some(sel.iter().map(|&i| src[i]).collect())
        }
        IntExpr::CastInt32(idx) => {
            let src = i32_col(batch, *idx).values();
            Some(sel.iter().map(|&i| i64::from(src[i])).collect())
        }
        IntExpr::CastUInt32(idx) => {
            let src = u32_col(batch, *idx).values();
            Some(sel.iter().map(|&i| i64::from(src[i])).collect())
        }
        IntExpr::Lit(val) => Some(vec![*val; sel.len()]),
        IntExpr::Null => Some(vec![0_i64; sel.len()]),
        _ => None,
    }
}

fn eval_i64_bin_sel_vec(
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
    if let Some(leaf) = eval_i64_leaf_sel_vec(expr, batch, sel) {
        return Ok(leaf);
    }
    match expr {
        IntExpr::Neg(inner) | IntExpr::Abs(inner) => {
            let mut dst = eval_i64_sel_vec(inner, batch, sel, nulls)?;
            apply_unary_i64(matches!(expr, IntExpr::Abs(_)), &mut dst, nulls)?;
            Ok(dst)
        }
        IntExpr::Binary { op, left, right } => {
            eval_i64_bin_sel_vec(*op, left, right, batch, sel, nulls)
        }
        _ => Err(EvalFallback),
    }
}

fn eval_i64_dynamic_arith_sel(
    expr: &IntExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<i64>, Option<NullBuffer>), EvalFallback> {
    match expr {
        IntExpr::Neg(inner) | IntExpr::Abs(inner) => {
            let (mut v, n) = eval_i64_array_sel(inner, batch, sel)?;
            apply_unary_i64(matches!(expr, IntExpr::Abs(_)), &mut v, n.as_ref())?;
            Ok((v, n))
        }
        IntExpr::Binary { op, left, right } => {
            let (mut lv, ln) = eval_i64_array_sel(left, batch, sel)?;
            let (rv, rn) = eval_i64_array_sel(right, batch, sel)?;
            let nulls = union_nulls(ln.as_ref(), rn.as_ref());
            apply_bin_i64_slice(*op, &mut lv, &rv, nulls.as_ref())?;
            Ok((lv, nulls))
        }
        _ => Err(EvalFallback),
    }
}

fn eval_i64_dynamic_sel(
    expr: &IntExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<i64>, Option<NullBuffer>), EvalFallback> {
    match expr {
        IntExpr::Case {
            branches,
            else_expr,
        } => eval_i64_case_sel(branches, else_expr.as_deref(), batch, sel),
        IntExpr::Coalesce(args) => eval_i64_coalesce_sel(args, batch, sel),
        IntExpr::CastInt32Expr(inner) => {
            let (v, n) = eval_i32_array_sel(inner, batch, sel)?;
            Ok((v.into_iter().map(i64::from).collect(), n))
        }
        IntExpr::CastBoolExpr(inner) => Ok(trits_to_i64(&eval_bool_trits_sel(inner, batch, sel)?)),
        other => eval_i64_dynamic_arith_sel(other, batch, sel),
    }
}

pub(super) fn eval_i64_array_sel(
    expr: &IntExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<i64>, Option<NullBuffer>), EvalFallback> {
    if int_needs_dynamic_nulls(expr) {
        return eval_i64_dynamic_sel(expr, batch, sel);
    }
    let nulls = collect_int_nulls_sel(expr, batch, sel);
    let dst = eval_i64_sel_vec(expr, batch, sel, nulls.as_ref())?;
    Ok((dst, nulls))
}

/// Evaluates `IntExpr` ONLY on the rows selected by `sel`.
pub(crate) fn eval_int_expr_selected(
    expr: &IntExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<ArrayRef, EvalFallback> {
    let (dst, nulls) = eval_i64_array_sel(expr, batch, sel)?;
    Ok(Arc::new(Int64Array::new(ScalarBuffer::from(dst), nulls)))
}
