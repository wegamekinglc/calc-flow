//! Vectorized chunk evaluators for `Float32`, `Int32`, `Boolean`, and `Utf8`
//! row-local expressions.

use std::{ops::Range, sync::Arc};

use datafusion::arrow::{
    array::{
        Array, ArrayRef, BooleanArray, BooleanBufferBuilder, Date32Array, Float32Array, Int32Array,
        StringArray, StringBuilder, UInt64Array,
    },
    buffer::{NullBuffer, ScalarBuffer},
    record_batch::RecordBatch,
};

use super::{
    BinArith, BoolExpr, EvalFallback, Float32Expr, Int32Expr, IntArith, UIntArith, UIntExpr,
    Utf8Expr,
    case_coalesce::{
        eval_bool_case_sel, eval_bool_case_slice, eval_bool_coalesce_sel, eval_bool_coalesce_slice,
        eval_f32_case_sel, eval_f32_case_slice, eval_f32_coalesce_sel, eval_f32_coalesce_slice,
        eval_i32_case_sel, eval_i32_case_slice, eval_i32_coalesce_sel, eval_i32_coalesce_slice,
        eval_utf8_case_sel, eval_utf8_case_slice, eval_utf8_coalesce_sel, eval_utf8_coalesce_slice,
    },
    collect_float_nulls, collect_float_nulls_sel, eval_f64_sel_vec, eval_f64_vec,
    eval_i64_array_sel, eval_i64_array_slice,
    filter::{eval_bool_trits, eval_bool_trits_sel},
    gather_col_nulls, i64_col, slice_col_nulls, u64_col, union_nulls,
};

#[inline]
pub(super) fn f32_col(batch: &RecordBatch, index: usize) -> &Float32Array {
    batch
        .column(index)
        .as_any()
        .downcast_ref::<Float32Array>()
        .expect("validated Float32 column")
}

#[inline]
pub(super) fn i32_col(batch: &RecordBatch, index: usize) -> &Int32Array {
    batch
        .column(index)
        .as_any()
        .downcast_ref::<Int32Array>()
        .expect("validated Int32 column")
}

#[inline]
pub(super) fn bool_col(batch: &RecordBatch, index: usize) -> &BooleanArray {
    batch
        .column(index)
        .as_any()
        .downcast_ref::<BooleanArray>()
        .expect("validated Boolean column")
}

#[inline]
pub(super) fn utf8_col(batch: &RecordBatch, index: usize) -> &StringArray {
    batch
        .column(index)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("validated Utf8 column")
}

pub(super) fn all_null_buffer(len: usize) -> Option<NullBuffer> {
    (len > 0).then(|| NullBuffer::new_null(len))
}

// ---------- Float32 ----------

pub(super) fn eval_f32_array_slice(
    expr: &Float32Expr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<f32>, Option<NullBuffer>), EvalFallback> {
    match expr {
        Float32Expr::Case {
            branches,
            else_expr,
        } => eval_f32_case_slice(branches, else_expr.as_deref(), batch, range),
        Float32Expr::Coalesce(args) => eval_f32_coalesce_slice(args, batch, range),
        _ => eval_f32_simple_slice(expr, batch, range),
    }
}

pub(crate) fn eval_f32_expr_slice(
    expr: &Float32Expr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<ArrayRef, EvalFallback> {
    let (vals, nulls) = eval_f32_array_slice(expr, batch, range)?;
    Ok(Arc::new(Float32Array::new(ScalarBuffer::from(vals), nulls)))
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "SQL Float32 casts follow IEEE-754 conversion semantics"
)]
fn eval_f32_simple_slice(
    expr: &Float32Expr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<f32>, Option<NullBuffer>), EvalFallback> {
    match expr {
        Float32Expr::Col(idx) => Ok((
            f32_col(batch, *idx).values()[range.clone()].to_vec(),
            slice_col_nulls(batch, *idx, range),
        )),
        Float32Expr::CastInt32(idx) => Ok((
            i32_col(batch, *idx).values()[range.clone()]
                .iter()
                .map(|&v| v as f32)
                .collect(),
            slice_col_nulls(batch, *idx, range),
        )),
        Float32Expr::CastInt64(idx) => Ok((
            i64_col(batch, *idx).values()[range.clone()]
                .iter()
                .map(|&v| v as f32)
                .collect(),
            slice_col_nulls(batch, *idx, range),
        )),
        Float32Expr::CastFloat64(inner) => {
            let nulls = collect_float_nulls(inner, batch, range);
            let vals = eval_f64_vec(inner, batch, range, nulls.as_ref())?
                .into_iter()
                .map(|v| v as f32)
                .collect();
            Ok((vals, nulls))
        }
        Float32Expr::Lit(v) => Ok((vec![*v; range.len()], None)),
        Float32Expr::Null => Ok((vec![0.0_f32; range.len()], all_null_buffer(range.len()))),
        other => eval_f32_compound_slice(other, batch, range),
    }
}

fn apply_bin_f32_scalar(op: BinArith, dst: &mut [f32], lit: f32) {
    match op {
        BinArith::Add => dst.iter_mut().for_each(|d| *d += lit),
        BinArith::Sub => dst.iter_mut().for_each(|d| *d -= lit),
        BinArith::Mul => dst.iter_mut().for_each(|d| *d *= lit),
        BinArith::Div => dst.iter_mut().for_each(|d| *d /= lit),
    }
}

fn eval_f32_binary_slice(
    op: BinArith,
    left: &Float32Expr,
    right: &Float32Expr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<f32>, Option<NullBuffer>), EvalFallback> {
    let (mut lv, ln) = eval_f32_array_slice(left, batch, range)?;
    if let Float32Expr::Lit(lit) = right {
        apply_bin_f32_scalar(op, &mut lv, *lit);
        return Ok((lv, ln));
    }
    let (rv, rn) = eval_f32_array_slice(right, batch, range)?;
    apply_bin_f32(op, &mut lv, &rv);
    Ok((lv, union_nulls(ln.as_ref(), rn.as_ref())))
}

fn eval_f32_compound_slice(
    expr: &Float32Expr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<f32>, Option<NullBuffer>), EvalFallback> {
    match expr {
        Float32Expr::Neg(inner) | Float32Expr::Abs(inner) => {
            let (mut vals, nulls) = eval_f32_array_slice(inner, batch, range)?;
            apply_unary_f32(matches!(expr, Float32Expr::Abs(_)), &mut vals);
            Ok((vals, nulls))
        }
        Float32Expr::Binary { op, left, right } => {
            eval_f32_binary_slice(*op, left, right, batch, range)
        }
        _ => Err(EvalFallback),
    }
}

fn apply_unary_f32(is_abs: bool, vals: &mut [f32]) {
    if is_abs {
        for v in vals {
            *v = v.abs();
        }
    } else {
        for v in vals {
            *v = -*v;
        }
    }
}

fn apply_bin_f32(op: BinArith, dst: &mut [f32], rhs: &[f32]) {
    match op {
        BinArith::Add => dst.iter_mut().zip(rhs).for_each(|(d, &r)| *d += r),
        BinArith::Sub => dst.iter_mut().zip(rhs).for_each(|(d, &r)| *d -= r),
        BinArith::Mul => dst.iter_mut().zip(rhs).for_each(|(d, &r)| *d *= r),
        BinArith::Div => dst.iter_mut().zip(rhs).for_each(|(d, &r)| *d /= r),
    }
}

pub(super) fn eval_f32_array_sel(
    expr: &Float32Expr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<f32>, Option<NullBuffer>), EvalFallback> {
    match expr {
        Float32Expr::Case {
            branches,
            else_expr,
        } => eval_f32_case_sel(branches, else_expr.as_deref(), batch, sel),
        Float32Expr::Coalesce(args) => eval_f32_coalesce_sel(args, batch, sel),
        _ => eval_f32_simple_sel(expr, batch, sel),
    }
}

pub(crate) fn eval_f32_expr_selected(
    expr: &Float32Expr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<ArrayRef, EvalFallback> {
    let (vals, nulls) = eval_f32_array_sel(expr, batch, sel)?;
    Ok(Arc::new(Float32Array::new(ScalarBuffer::from(vals), nulls)))
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "SQL Float32 casts follow IEEE-754 conversion semantics"
)]
fn eval_f32_simple_sel(
    expr: &Float32Expr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<f32>, Option<NullBuffer>), EvalFallback> {
    match expr {
        Float32Expr::Col(idx) => {
            let src = f32_col(batch, *idx).values();
            Ok((
                sel.iter().map(|&i| src[i]).collect(),
                gather_col_nulls(batch, *idx, sel),
            ))
        }
        Float32Expr::CastInt32(idx) => {
            let src = i32_col(batch, *idx).values();
            Ok((
                sel.iter().map(|&i| src[i] as f32).collect(),
                gather_col_nulls(batch, *idx, sel),
            ))
        }
        Float32Expr::CastInt64(idx) => {
            let src = i64_col(batch, *idx).values();
            Ok((
                sel.iter().map(|&i| src[i] as f32).collect(),
                gather_col_nulls(batch, *idx, sel),
            ))
        }
        Float32Expr::CastFloat64(inner) => {
            let nulls = collect_float_nulls_sel(inner, batch, sel);
            let vals = eval_f64_sel_vec(inner, batch, sel, nulls.as_ref())?
                .into_iter()
                .map(|v| v as f32)
                .collect();
            Ok((vals, nulls))
        }
        Float32Expr::Lit(v) => Ok((vec![*v; sel.len()], None)),
        Float32Expr::Null => Ok((vec![0.0_f32; sel.len()], all_null_buffer(sel.len()))),
        other => eval_f32_compound_sel(other, batch, sel),
    }
}

fn apply_f32_op(op: BinArith, a: f32, b: f32) -> f32 {
    match op {
        BinArith::Add => a + b,
        BinArith::Sub => a - b,
        BinArith::Mul => a * b,
        BinArith::Div => a / b,
    }
}

fn try_fused_f32_affine_sel(
    op2: BinArith,
    left: &Float32Expr,
    right: &Float32Expr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Option<(Vec<f32>, Option<NullBuffer>)> {
    let Float32Expr::Lit(c2) = *right else {
        return None;
    };
    let Float32Expr::Binary {
        op: op1,
        left: l1,
        right: r1,
    } = left
    else {
        return None;
    };
    let (Float32Expr::Col(idx), Float32Expr::Lit(c1)) = (l1.as_ref(), r1.as_ref()) else {
        return None;
    };
    let src = f32_col(batch, *idx).values();
    let vals: Vec<f32> = sel
        .iter()
        .map(|&i| apply_f32_op(op2, apply_f32_op(*op1, src[i], *c1), c2))
        .collect();
    Some((vals, gather_col_nulls(batch, *idx, sel)))
}

fn eval_f32_binary_sel(
    op: BinArith,
    left: &Float32Expr,
    right: &Float32Expr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<f32>, Option<NullBuffer>), EvalFallback> {
    if let Some(hit) = try_fused_f32_affine_sel(op, left, right, batch, sel) {
        return Ok(hit);
    }
    let (mut lv, ln) = eval_f32_array_sel(left, batch, sel)?;
    if let Float32Expr::Lit(lit) = right {
        apply_bin_f32_scalar(op, &mut lv, *lit);
        return Ok((lv, ln));
    }
    let (rv, rn) = eval_f32_array_sel(right, batch, sel)?;
    apply_bin_f32(op, &mut lv, &rv);
    Ok((lv, union_nulls(ln.as_ref(), rn.as_ref())))
}

fn eval_f32_compound_sel(
    expr: &Float32Expr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<f32>, Option<NullBuffer>), EvalFallback> {
    match expr {
        Float32Expr::Neg(inner) | Float32Expr::Abs(inner) => {
            let (mut vals, nulls) = eval_f32_array_sel(inner, batch, sel)?;
            apply_unary_f32(matches!(expr, Float32Expr::Abs(_)), &mut vals);
            Ok((vals, nulls))
        }
        Float32Expr::Binary { op, left, right } => {
            eval_f32_binary_sel(*op, left, right, batch, sel)
        }
        _ => Err(EvalFallback),
    }
}

// ---------- Int32 ----------

#[inline]
pub(super) fn date32_col(batch: &RecordBatch, index: usize) -> &Date32Array {
    batch
        .column(index)
        .as_any()
        .downcast_ref::<Date32Array>()
        .expect("validated Date32 column")
}

#[inline]
fn apply_i32_op(op: IntArith, a: i32, b: i32) -> Option<i32> {
    match op {
        IntArith::Add => a.checked_add(b),
        IntArith::Sub => a.checked_sub(b),
        IntArith::Mul => a.checked_mul(b),
        IntArith::Rem => a.checked_rem(b),
    }
}

#[inline]
fn apply_i32_overflowing(op: IntArith, a: i32, b: i32) -> (i32, bool) {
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

fn apply_bin_i32_nonnull(op: IntArith, dst: &mut [i32], rhs: &[i32]) -> Result<(), EvalFallback> {
    let mut overflow = false;
    for (d, &r) in dst.iter_mut().zip(rhs) {
        let (val, ov) = apply_i32_overflowing(op, *d, r);
        *d = val;
        overflow |= ov;
    }
    if overflow { Err(EvalFallback) } else { Ok(()) }
}

fn apply_bin_i32(
    op: IntArith,
    dst: &mut [i32],
    rhs: &[i32],
    nulls: Option<&NullBuffer>,
) -> Result<(), EvalFallback> {
    let Some(mask) = nulls else {
        return apply_bin_i32_nonnull(op, dst, rhs);
    };
    for (i, (d, &r)) in dst.iter_mut().zip(rhs).enumerate() {
        if mask.is_valid(i) {
            *d = apply_i32_op(op, *d, r).ok_or(EvalFallback)?;
        }
    }
    Ok(())
}

fn apply_unary_i32_nonnull(is_abs: bool, dst: &mut [i32]) -> Result<(), EvalFallback> {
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

fn apply_unary_i32(
    is_abs: bool,
    dst: &mut [i32],
    nulls: Option<&NullBuffer>,
) -> Result<(), EvalFallback> {
    let Some(mask) = nulls else {
        return apply_unary_i32_nonnull(is_abs, dst);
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

pub(super) fn eval_i32_array_slice(
    expr: &Int32Expr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<i32>, Option<NullBuffer>), EvalFallback> {
    match expr {
        Int32Expr::Col(idx) => Ok((
            i32_col(batch, *idx).values()[range.clone()].to_vec(),
            slice_col_nulls(batch, *idx, range),
        )),
        Int32Expr::Date32Col(idx) => Ok((
            date32_col(batch, *idx).values()[range.clone()].to_vec(),
            slice_col_nulls(batch, *idx, range),
        )),
        Int32Expr::Lit(v) => Ok((vec![*v; range.len()], None)),
        Int32Expr::Null => Ok((vec![0_i32; range.len()], all_null_buffer(range.len()))),
        Int32Expr::Case {
            branches,
            else_expr,
        } => eval_i32_case_slice(branches, else_expr.as_deref(), batch, range),
        Int32Expr::Coalesce(args) => eval_i32_coalesce_slice(args, batch, range),
        other => eval_i32_arith_slice(other, batch, range),
    }
}

fn eval_i32_arith_slice(
    expr: &Int32Expr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<i32>, Option<NullBuffer>), EvalFallback> {
    match expr {
        Int32Expr::Neg(inner) | Int32Expr::Abs(inner) => {
            let (mut vals, nulls) = eval_i32_array_slice(inner, batch, range)?;
            apply_unary_i32(matches!(expr, Int32Expr::Abs(_)), &mut vals, nulls.as_ref())?;
            Ok((vals, nulls))
        }
        Int32Expr::Binary { op, left, right } => {
            let (mut lv, ln) = eval_i32_array_slice(left, batch, range)?;
            let (rv, rn) = eval_i32_array_slice(right, batch, range)?;
            let nulls = union_nulls(ln.as_ref(), rn.as_ref());
            apply_bin_i32(*op, &mut lv, &rv, nulls.as_ref())?;
            Ok((lv, nulls))
        }
        _ => Err(EvalFallback),
    }
}

pub(crate) fn eval_i32_expr_slice(
    expr: &Int32Expr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<ArrayRef, EvalFallback> {
    let (vals, nulls) = eval_i32_array_slice(expr, batch, range)?;
    Ok(Arc::new(Int32Array::new(ScalarBuffer::from(vals), nulls)))
}

pub(super) fn eval_i32_array_sel(
    expr: &Int32Expr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<i32>, Option<NullBuffer>), EvalFallback> {
    match expr {
        Int32Expr::Col(idx) => {
            let src = i32_col(batch, *idx).values();
            Ok((
                sel.iter().map(|&i| src[i]).collect(),
                gather_col_nulls(batch, *idx, sel),
            ))
        }
        Int32Expr::Date32Col(idx) => {
            let src = date32_col(batch, *idx).values();
            Ok((
                sel.iter().map(|&i| src[i]).collect(),
                gather_col_nulls(batch, *idx, sel),
            ))
        }
        Int32Expr::Lit(v) => Ok((vec![*v; sel.len()], None)),
        Int32Expr::Null => Ok((vec![0_i32; sel.len()], all_null_buffer(sel.len()))),
        Int32Expr::Case {
            branches,
            else_expr,
        } => eval_i32_case_sel(branches, else_expr.as_deref(), batch, sel),
        Int32Expr::Coalesce(args) => eval_i32_coalesce_sel(args, batch, sel),
        other => eval_i32_arith_sel(other, batch, sel),
    }
}

fn eval_i32_arith_sel(
    expr: &Int32Expr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<i32>, Option<NullBuffer>), EvalFallback> {
    match expr {
        Int32Expr::Neg(inner) | Int32Expr::Abs(inner) => {
            let (mut vals, nulls) = eval_i32_array_sel(inner, batch, sel)?;
            apply_unary_i32(matches!(expr, Int32Expr::Abs(_)), &mut vals, nulls.as_ref())?;
            Ok((vals, nulls))
        }
        Int32Expr::Binary { op, left, right } => {
            let (mut lv, ln) = eval_i32_array_sel(left, batch, sel)?;
            let (rv, rn) = eval_i32_array_sel(right, batch, sel)?;
            let nulls = union_nulls(ln.as_ref(), rn.as_ref());
            apply_bin_i32(*op, &mut lv, &rv, nulls.as_ref())?;
            Ok((lv, nulls))
        }
        _ => Err(EvalFallback),
    }
}

pub(crate) fn eval_i32_expr_selected(
    expr: &Int32Expr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<ArrayRef, EvalFallback> {
    let (vals, nulls) = eval_i32_array_sel(expr, batch, sel)?;
    Ok(Arc::new(Int32Array::new(ScalarBuffer::from(vals), nulls)))
}

// ---------- Boolean ----------

pub(super) fn trits_to_bool_array(trits: &[u8]) -> ArrayRef {
    let mut vals = BooleanBufferBuilder::new(trits.len());
    let mut any_null = false;
    for &t in trits {
        vals.append(t == 1);
        any_null |= t == 2;
    }
    let nulls = any_null.then(|| {
        let mut nb = BooleanBufferBuilder::new(trits.len());
        for &t in trits {
            nb.append(t != 2);
        }
        NullBuffer::new(nb.finish())
    });
    Arc::new(BooleanArray::new(vals.finish(), nulls))
}

pub(crate) fn eval_bool_expr_slice(
    expr: &BoolExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<ArrayRef, EvalFallback> {
    let trits = match expr {
        BoolExpr::Case {
            branches,
            else_expr,
        } => eval_bool_case_slice(branches, else_expr.as_deref(), batch, range)?,
        BoolExpr::Coalesce(args) => eval_bool_coalesce_slice(args, batch, range)?,
        _ => eval_bool_trits(expr, batch, range)?,
    };
    Ok(trits_to_bool_array(&trits))
}

pub(crate) fn eval_bool_expr_selected(
    expr: &BoolExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<ArrayRef, EvalFallback> {
    let trits = match expr {
        BoolExpr::Case {
            branches,
            else_expr,
        } => eval_bool_case_sel(branches, else_expr.as_deref(), batch, sel)?,
        BoolExpr::Coalesce(args) => eval_bool_coalesce_sel(args, batch, sel)?,
        _ => eval_bool_trits_sel(expr, batch, sel)?,
    };
    Ok(trits_to_bool_array(&trits))
}

// ---------- UInt64 ----------

#[inline]
fn apply_u64_op(op: UIntArith, a: u64, b: u64) -> Option<u64> {
    match op {
        UIntArith::Rem => a.checked_rem(b),
        UIntArith::BitAnd => Some(a & b),
    }
}

#[inline]
fn apply_u64_overflowing(op: UIntArith, a: u64, b: u64) -> (u64, bool) {
    match op {
        UIntArith::Rem => {
            if b == 0 {
                (0, true)
            } else {
                (a % b, false)
            }
        }
        UIntArith::BitAnd => (a & b, false),
    }
}

#[inline]
fn apply_u64_rem_pos(dst: &mut [u64], lit: u64) {
    if lit.is_power_of_two() {
        let mask = lit - 1;
        for d in dst {
            *d &= mask;
        }
    } else {
        for d in dst {
            *d %= lit;
        }
    }
}

#[inline]
fn apply_bin_u64_scalar_checked(
    op: UIntArith,
    dst: &mut [u64],
    lit: u64,
    nulls: Option<&NullBuffer>,
) -> Result<(), EvalFallback> {
    if let Some(mask) = nulls {
        for (i, d) in dst.iter_mut().enumerate() {
            if mask.is_valid(i) {
                *d = apply_u64_op(op, *d, lit).ok_or(EvalFallback)?;
            }
        }
        return Ok(());
    }
    let mut overflow = false;
    for d in dst.iter_mut() {
        let (val, ov) = apply_u64_overflowing(op, *d, lit);
        *d = val;
        overflow |= ov;
    }
    if overflow { Err(EvalFallback) } else { Ok(()) }
}

fn apply_bin_u64_scalar(
    op: UIntArith,
    dst: &mut [u64],
    lit: u64,
    nulls: Option<&NullBuffer>,
) -> Result<(), EvalFallback> {
    if matches!(op, UIntArith::BitAnd) {
        for d in dst {
            *d &= lit;
        }
        return Ok(());
    }
    if matches!(op, UIntArith::Rem) && lit > 0 {
        apply_u64_rem_pos(dst, lit);
        return Ok(());
    }
    apply_bin_u64_scalar_checked(op, dst, lit, nulls)
}

fn apply_bin_u64_slice(
    op: UIntArith,
    dst: &mut [u64],
    rhs: &[u64],
    nulls: Option<&NullBuffer>,
) -> Result<(), EvalFallback> {
    if matches!(op, UIntArith::BitAnd) {
        dst.iter_mut().zip(rhs).for_each(|(d, &r)| *d &= r);
        return Ok(());
    }
    if let Some(mask) = nulls {
        for (i, (d, &r)) in dst.iter_mut().zip(rhs).enumerate() {
            if mask.is_valid(i) {
                *d = apply_u64_op(op, *d, r).ok_or(EvalFallback)?;
            }
        }
        return Ok(());
    }
    let mut overflow = false;
    for (d, &r) in dst.iter_mut().zip(rhs) {
        let (val, ov) = apply_u64_overflowing(op, *d, r);
        *d = val;
        overflow |= ov;
    }
    if overflow { Err(EvalFallback) } else { Ok(()) }
}

fn eval_u64_binary_slice(
    op: UIntArith,
    left: &UIntExpr,
    right: &UIntExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<u64>, Option<NullBuffer>), EvalFallback> {
    let (mut lv, ln) = eval_u64_array_slice(left, batch, range)?;
    if let UIntExpr::Lit(lit) = right {
        apply_bin_u64_scalar(op, &mut lv, *lit, ln.as_ref())?;
        return Ok((lv, ln));
    }
    let (rv, rn) = eval_u64_array_slice(right, batch, range)?;
    let nulls = union_nulls(ln.as_ref(), rn.as_ref());
    apply_bin_u64_slice(op, &mut lv, &rv, nulls.as_ref())?;
    Ok((lv, nulls))
}

fn cast_i64_to_u64_checked(
    vals: Vec<i64>,
    nulls: Option<NullBuffer>,
) -> Result<(Vec<u64>, Option<NullBuffer>), EvalFallback> {
    let mut out = Vec::with_capacity(vals.len());
    for (idx, val) in vals.into_iter().enumerate() {
        let valid = nulls.as_ref().is_none_or(|n| n.is_valid(idx));
        if !valid {
            out.push(0);
        } else if let Ok(u) = u64::try_from(val) {
            out.push(u);
        } else {
            return Err(EvalFallback);
        }
    }
    Ok((out, nulls))
}

pub(super) fn eval_u64_array_slice(
    expr: &UIntExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<u64>, Option<NullBuffer>), EvalFallback> {
    match expr {
        UIntExpr::Col(idx) => Ok((
            u64_col(batch, *idx).values()[range.clone()].to_vec(),
            slice_col_nulls(batch, *idx, range),
        )),
        UIntExpr::CastIntExpr(inner) => {
            let (vals, nulls) = eval_i64_array_slice(inner, batch, range)?;
            cast_i64_to_u64_checked(vals, nulls)
        }
        UIntExpr::Lit(v) => Ok((vec![*v; range.len()], None)),
        UIntExpr::Null => Ok((vec![0_u64; range.len()], all_null_buffer(range.len()))),
        UIntExpr::Binary { op, left, right } => {
            eval_u64_binary_slice(*op, left, right, batch, range)
        }
    }
}

fn eval_u64_binary_sel(
    op: UIntArith,
    left: &UIntExpr,
    right: &UIntExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<u64>, Option<NullBuffer>), EvalFallback> {
    let (mut lv, ln) = eval_u64_array_sel(left, batch, sel)?;
    if let UIntExpr::Lit(lit) = right {
        apply_bin_u64_scalar(op, &mut lv, *lit, ln.as_ref())?;
        return Ok((lv, ln));
    }
    let (rv, rn) = eval_u64_array_sel(right, batch, sel)?;
    let nulls = union_nulls(ln.as_ref(), rn.as_ref());
    apply_bin_u64_slice(op, &mut lv, &rv, nulls.as_ref())?;
    Ok((lv, nulls))
}

pub(super) fn eval_u64_array_sel(
    expr: &UIntExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<u64>, Option<NullBuffer>), EvalFallback> {
    match expr {
        UIntExpr::Col(idx) => {
            let src = u64_col(batch, *idx).values();
            Ok((
                sel.iter().map(|&i| src[i]).collect(),
                gather_col_nulls(batch, *idx, sel),
            ))
        }
        UIntExpr::CastIntExpr(inner) => {
            let (vals, nulls) = eval_i64_array_sel(inner, batch, sel)?;
            cast_i64_to_u64_checked(vals, nulls)
        }
        UIntExpr::Lit(v) => Ok((vec![*v; sel.len()], None)),
        UIntExpr::Null => Ok((vec![0_u64; sel.len()], all_null_buffer(sel.len()))),
        UIntExpr::Binary { op, left, right } => eval_u64_binary_sel(*op, left, right, batch, sel),
    }
}

pub(crate) fn eval_uint_expr_slice(
    expr: &UIntExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<ArrayRef, EvalFallback> {
    let (vals, nulls) = eval_u64_array_slice(expr, batch, range)?;
    Ok(Arc::new(UInt64Array::new(ScalarBuffer::from(vals), nulls)))
}

pub(crate) fn eval_uint_expr_selected(
    expr: &UIntExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<ArrayRef, EvalFallback> {
    let (vals, nulls) = eval_u64_array_sel(expr, batch, sel)?;
    Ok(Arc::new(UInt64Array::new(ScalarBuffer::from(vals), nulls)))
}

// ---------- Utf8 (zero-alloc borrowed &str) ----------

pub(super) fn eval_utf8_vec_slice<'a>(
    expr: &'a Utf8Expr,
    batch: &'a RecordBatch,
    range: &Range<usize>,
) -> Result<Vec<Option<&'a str>>, EvalFallback> {
    match expr {
        Utf8Expr::Col(idx) => {
            let arr = utf8_col(batch, *idx);
            if arr.null_count() == 0 {
                Ok(range.clone().map(|i| Some(arr.value(i))).collect())
            } else {
                Ok(range
                    .clone()
                    .map(|i| arr.is_valid(i).then(|| arr.value(i)))
                    .collect())
            }
        }
        Utf8Expr::Lit(s) => Ok(vec![Some(s.as_str()); range.len()]),
        Utf8Expr::Null => Ok(vec![None; range.len()]),
        Utf8Expr::Case {
            branches,
            else_expr,
        } => eval_utf8_case_slice(branches, else_expr.as_deref(), batch, range),
        Utf8Expr::Coalesce(args) => eval_utf8_coalesce_slice(args, batch, range),
    }
}

pub(super) fn eval_utf8_vec_sel<'a>(
    expr: &'a Utf8Expr,
    batch: &'a RecordBatch,
    sel: &[usize],
) -> Result<Vec<Option<&'a str>>, EvalFallback> {
    match expr {
        Utf8Expr::Col(idx) => {
            let arr = utf8_col(batch, *idx);
            if arr.null_count() == 0 {
                Ok(sel.iter().map(|&i| Some(arr.value(i))).collect())
            } else {
                Ok(sel
                    .iter()
                    .map(|&i| arr.is_valid(i).then(|| arr.value(i)))
                    .collect())
            }
        }
        Utf8Expr::Lit(s) => Ok(vec![Some(s.as_str()); sel.len()]),
        Utf8Expr::Null => Ok(vec![None; sel.len()]),
        Utf8Expr::Case {
            branches,
            else_expr,
        } => eval_utf8_case_sel(branches, else_expr.as_deref(), batch, sel),
        Utf8Expr::Coalesce(args) => eval_utf8_coalesce_sel(args, batch, sel),
    }
}

fn build_utf8_array(values: &[Option<&str>]) -> ArrayRef {
    let bytes: usize = values.iter().filter_map(|v| v.map(str::len)).sum();
    let mut builder = StringBuilder::with_capacity(values.len(), bytes);
    for &v in values {
        match v {
            Some(s) => builder.append_value(s),
            None => builder.append_null(),
        }
    }
    Arc::new(builder.finish())
}

pub(crate) fn eval_utf8_expr_slice(
    expr: &Utf8Expr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<ArrayRef, EvalFallback> {
    if let Utf8Expr::Col(idx) = expr {
        let src = batch.column(*idx);
        return Ok(if range.start == 0 && range.end == batch.num_rows() {
            Arc::clone(src)
        } else {
            src.slice(range.start, range.len())
        });
    }
    Ok(build_utf8_array(&eval_utf8_vec_slice(expr, batch, range)?))
}

pub(crate) fn eval_utf8_expr_selected(
    expr: &Utf8Expr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<ArrayRef, EvalFallback> {
    Ok(build_utf8_array(&eval_utf8_vec_sel(expr, batch, sel)?))
}
