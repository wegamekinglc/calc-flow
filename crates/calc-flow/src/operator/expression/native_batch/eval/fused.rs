//! Single-pass zero-memset fused vectorized kernels for common `FloatExpr`
//! and `IntExpr` shapes on slice ranges and filtered selection indices.

use std::{ops::Range, sync::Arc};

use datafusion::arrow::{
    array::{ArrayRef, Float64Array, Int64Array},
    buffer::{NullBuffer, ScalarBuffer},
    record_batch::RecordBatch,
};

use super::{BinArith, EvalFallback, FloatExpr, IntArith, IntExpr, f64_col, i64_col};

const OP_ADD: u8 = 0;
const OP_SUB: u8 = 1;
const OP_MUL: u8 = 2;
const OP_DIV: u8 = 3;

#[inline]
fn apply_f64<const OP: u8>(a: f64, b: f64) -> f64 {
    match OP {
        OP_ADD => a + b,
        OP_SUB => a - b,
        OP_MUL => a * b,
        _ => a / b,
    }
}

#[inline]
fn apply_i64_ov<const OP: u8>(a: i64, b: i64) -> (i64, bool) {
    match OP {
        OP_ADD => a.overflowing_add(b),
        OP_SUB => a.overflowing_sub(b),
        _ => a.overflowing_mul(b),
    }
}

fn f64_bin2<const OP: u8>(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| apply_f64::<OP>(x, y))
        .collect()
}

fn dispatch_f64_bin2(op: BinArith, a: &[f64], b: &[f64]) -> Vec<f64> {
    match op {
        BinArith::Add => f64_bin2::<OP_ADD>(a, b),
        BinArith::Sub => f64_bin2::<OP_SUB>(a, b),
        BinArith::Mul => f64_bin2::<OP_MUL>(a, b),
        BinArith::Div => f64_bin2::<OP_DIV>(a, b),
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "SQL CAST(Int64 AS DOUBLE) uses IEEE-754 i64-to-f64 conversion"
)]
fn f64_col_int<const OP: u8>(a: &[f64], b: &[i64]) -> Vec<f64> {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| apply_f64::<OP>(x, y as f64))
        .collect()
}

fn dispatch_f64_col_int(op: BinArith, a: &[f64], b: &[i64]) -> Vec<f64> {
    match op {
        BinArith::Add => f64_col_int::<OP_ADD>(a, b),
        BinArith::Sub => f64_col_int::<OP_SUB>(a, b),
        BinArith::Mul => f64_col_int::<OP_MUL>(a, b),
        BinArith::Div => f64_col_int::<OP_DIV>(a, b),
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "SQL CAST(Int64 AS DOUBLE) uses IEEE-754 i64-to-f64 conversion"
)]
fn f64_int_lit<const OP: u8>(a: &[i64], lit: f64) -> Vec<f64> {
    a.iter().map(|&x| apply_f64::<OP>(x as f64, lit)).collect()
}

fn dispatch_f64_int_lit(op: BinArith, a: &[i64], lit: f64) -> Vec<f64> {
    match op {
        BinArith::Add => f64_int_lit::<OP_ADD>(a, lit),
        BinArith::Sub => f64_int_lit::<OP_SUB>(a, lit),
        BinArith::Mul => f64_int_lit::<OP_MUL>(a, lit),
        BinArith::Div => f64_int_lit::<OP_DIV>(a, lit),
    }
}

fn f64_col_lit<const OP: u8>(a: &[f64], lit: f64) -> Vec<f64> {
    a.iter().map(|&x| apply_f64::<OP>(x, lit)).collect()
}

fn dispatch_f64_col_lit(op: BinArith, a: &[f64], lit: f64) -> Vec<f64> {
    match op {
        BinArith::Add => f64_col_lit::<OP_ADD>(a, lit),
        BinArith::Sub => f64_col_lit::<OP_SUB>(a, lit),
        BinArith::Mul => f64_col_lit::<OP_MUL>(a, lit),
        BinArith::Div => f64_col_lit::<OP_DIV>(a, lit),
    }
}

fn f64_bin3_loop<const OP1: u8, const OP2: u8>(a: &[f64], b: &[f64], c: &[f64]) -> Vec<f64> {
    a.iter()
        .zip(b)
        .zip(c)
        .map(|((&x, &y), &z)| apply_f64::<OP2>(apply_f64::<OP1>(x, y), z))
        .collect()
}

fn f64_bin3_stage2<const OP1: u8>(op2: BinArith, a: &[f64], b: &[f64], c: &[f64]) -> Vec<f64> {
    match op2 {
        BinArith::Add => f64_bin3_loop::<OP1, OP_ADD>(a, b, c),
        BinArith::Sub => f64_bin3_loop::<OP1, OP_SUB>(a, b, c),
        BinArith::Mul => f64_bin3_loop::<OP1, OP_MUL>(a, b, c),
        BinArith::Div => f64_bin3_loop::<OP1, OP_DIV>(a, b, c),
    }
}

fn dispatch_f64_bin3(op1: BinArith, op2: BinArith, a: &[f64], b: &[f64], c: &[f64]) -> Vec<f64> {
    match op1 {
        BinArith::Add => f64_bin3_stage2::<OP_ADD>(op2, a, b, c),
        BinArith::Sub => f64_bin3_stage2::<OP_SUB>(op2, a, b, c),
        BinArith::Mul => f64_bin3_stage2::<OP_MUL>(op2, a, b, c),
        BinArith::Div => f64_bin3_stage2::<OP_DIV>(op2, a, b, c),
    }
}

fn f64_affine_loop<const OP1: u8, const OP2: u8>(a: &[f64], c1: f64, c2: f64) -> Vec<f64> {
    a.iter()
        .map(|&x| apply_f64::<OP2>(apply_f64::<OP1>(x, c1), c2))
        .collect()
}

fn f64_affine_stage2<const OP1: u8>(op2: BinArith, a: &[f64], c1: f64, c2: f64) -> Vec<f64> {
    match op2 {
        BinArith::Add => f64_affine_loop::<OP1, OP_ADD>(a, c1, c2),
        BinArith::Sub => f64_affine_loop::<OP1, OP_SUB>(a, c1, c2),
        BinArith::Mul => f64_affine_loop::<OP1, OP_MUL>(a, c1, c2),
        BinArith::Div => f64_affine_loop::<OP1, OP_DIV>(a, c1, c2),
    }
}

fn dispatch_f64_affine(op1: BinArith, op2: BinArith, a: &[f64], c1: f64, c2: f64) -> Vec<f64> {
    match op1 {
        BinArith::Add => f64_affine_stage2::<OP_ADD>(op2, a, c1, c2),
        BinArith::Sub => f64_affine_stage2::<OP_SUB>(op2, a, c1, c2),
        BinArith::Mul => f64_affine_stage2::<OP_MUL>(op2, a, c1, c2),
        BinArith::Div => f64_affine_stage2::<OP_DIV>(op2, a, c1, c2),
    }
}

/// Attempts a single-pass zero-memset fused evaluation of common `FloatExpr`
/// shapes on `batch[range]`.
pub(super) fn try_fused_float_vec(
    expr: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<Vec<f64>> {
    let FloatExpr::Binary { op, left, right } = expr else {
        return None;
    };
    try_fused_float_binary(*op, left, right, batch, range)
}

fn try_fused_float_binary(
    op: BinArith,
    left: &FloatExpr,
    right: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<Vec<f64>> {
    match (left, right) {
        (FloatExpr::Col(a), FloatExpr::Col(b)) => Some(dispatch_f64_bin2(
            op,
            &f64_col(batch, *a).values()[range.clone()],
            &f64_col(batch, *b).values()[range.clone()],
        )),
        (FloatExpr::Col(a), FloatExpr::CastInt(b)) => Some(dispatch_f64_col_int(
            op,
            &f64_col(batch, *a).values()[range.clone()],
            &i64_col(batch, *b).values()[range.clone()],
        )),
        (FloatExpr::Col(a), FloatExpr::Lit(c)) => Some(dispatch_f64_col_lit(
            op,
            &f64_col(batch, *a).values()[range.clone()],
            *c,
        )),
        (FloatExpr::CastInt(a), FloatExpr::Lit(c)) => Some(dispatch_f64_int_lit(
            op,
            &i64_col(batch, *a).values()[range.clone()],
            *c,
        )),
        (
            FloatExpr::Binary {
                op: op1,
                left: l1,
                right: r1,
            },
            rhs,
        ) => try_fused_float_chain(*op1, l1, r1, op, rhs, batch, range),
        (
            FloatExpr::Col(a),
            FloatExpr::Binary {
                op: op2,
                left: l2,
                right: r2,
            },
        ) => try_fused_float_rhs_chain(op, *a, *op2, l2, r2, batch, range),
        _ => None,
    }
}

fn f64_col_lit_col_loop<const OP1: u8, const OP2: u8>(a: &[f64], c1: f64, b: &[f64]) -> Vec<f64> {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| apply_f64::<OP2>(apply_f64::<OP1>(x, c1), y))
        .collect()
}

fn dispatch_f64_col_lit_col(
    op1: BinArith,
    op2: BinArith,
    a: &[f64],
    c1: f64,
    b: &[f64],
) -> Vec<f64> {
    match (op1, op2) {
        (BinArith::Mul, BinArith::Add) => f64_col_lit_col_loop::<OP_MUL, OP_ADD>(a, c1, b),
        (BinArith::Mul, BinArith::Sub) => f64_col_lit_col_loop::<OP_MUL, OP_SUB>(a, c1, b),
        (BinArith::Add, BinArith::Mul) => f64_col_lit_col_loop::<OP_ADD, OP_MUL>(a, c1, b),
        (BinArith::Sub, BinArith::Mul) => f64_col_lit_col_loop::<OP_SUB, OP_MUL>(a, c1, b),
        _ => a
            .iter()
            .zip(b)
            .map(|(&x, &y)| apply_op_val(op2, apply_op_val(op1, x, c1), y))
            .collect(),
    }
}

fn try_fused_float_rhs_chain(
    op1: BinArith,
    a: usize,
    op2: BinArith,
    l2: &FloatExpr,
    r2: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<Vec<f64>> {
    let (FloatExpr::Col(b), FloatExpr::Lit(c)) = (l2, r2) else {
        return None;
    };
    let sa = &f64_col(batch, a).values()[range.clone()];
    let sb = &f64_col(batch, *b).values()[range.clone()];
    Some(
        sa.iter()
            .zip(sb)
            .map(|(&x, &y)| apply_op_val(op1, x, apply_op_val(op2, y, *c)))
            .collect(),
    )
}

fn try_fused_float_chain(
    op1: BinArith,
    l1: &FloatExpr,
    r1: &FloatExpr,
    op2: BinArith,
    rhs: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<Vec<f64>> {
    match (l1, r1, rhs) {
        (FloatExpr::Col(a), FloatExpr::Col(b), FloatExpr::Col(c)) => Some(dispatch_f64_bin3(
            op1,
            op2,
            &f64_col(batch, *a).values()[range.clone()],
            &f64_col(batch, *b).values()[range.clone()],
            &f64_col(batch, *c).values()[range.clone()],
        )),
        (FloatExpr::Col(a), FloatExpr::Lit(c1), FloatExpr::Lit(c2)) => Some(dispatch_f64_affine(
            op1,
            op2,
            &f64_col(batch, *a).values()[range.clone()],
            *c1,
            *c2,
        )),
        (FloatExpr::Col(a), FloatExpr::Lit(c1), FloatExpr::Col(b)) => {
            Some(dispatch_f64_col_lit_col(
                op1,
                op2,
                &f64_col(batch, *a).values()[range.clone()],
                *c1,
                &f64_col(batch, *b).values()[range.clone()],
            ))
        }
        _ => None,
    }
}

/// Fused single-pass `ABS((a - b) / c) + SQRT(d)` and general `lhs op SQRT(col)`
/// evaluation without temporary vectors or branches in the inner loop.
pub(super) fn try_apply_rhs_unary_f64(
    op: BinArith,
    right: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
    nulls: Option<&NullBuffer>,
    dst: &mut [f64],
) -> Option<Result<(), EvalFallback>> {
    match right {
        FloatExpr::Sqrt(inner) => {
            let FloatExpr::Col(idx) = inner.as_ref() else {
                return None;
            };
            let src = &f64_col(batch, *idx).values()[range.clone()];
            Some(apply_bin_sqrt_col(op, dst, src, nulls))
        }
        FloatExpr::Abs(inner) => {
            let FloatExpr::Col(idx) = inner.as_ref() else {
                return None;
            };
            let src = &f64_col(batch, *idx).values()[range.clone()];
            apply_bin_abs_col(op, dst, src);
            Some(Ok(()))
        }
        _ => None,
    }
}

fn apply_bin_sqrt_col_nullable(
    op: BinArith,
    dst: &mut [f64],
    src: &[f64],
    mask: &NullBuffer,
) -> Result<(), EvalFallback> {
    for (i, (d, &v)) in dst.iter_mut().zip(src).enumerate() {
        if mask.is_valid(i) {
            if v < 0.0 {
                return Err(EvalFallback);
            }
            *d = apply_op_val(op, *d, v.sqrt());
        }
    }
    Ok(())
}

fn apply_bin_sqrt_col(
    op: BinArith,
    dst: &mut [f64],
    src: &[f64],
    nulls: Option<&NullBuffer>,
) -> Result<(), EvalFallback> {
    if let Some(mask) = nulls {
        return apply_bin_sqrt_col_nullable(op, dst, src, mask);
    }
    let bad = match op {
        BinArith::Add => sqrt_rhs_loop::<OP_ADD>(dst, src),
        BinArith::Sub => sqrt_rhs_loop::<OP_SUB>(dst, src),
        BinArith::Mul => sqrt_rhs_loop::<OP_MUL>(dst, src),
        BinArith::Div => sqrt_rhs_loop::<OP_DIV>(dst, src),
    };
    if bad { Err(EvalFallback) } else { Ok(()) }
}

fn sqrt_rhs_loop<const OP: u8>(dst: &mut [f64], src: &[f64]) -> bool {
    let mut bad = false;
    for (d, &v) in dst.iter_mut().zip(src) {
        bad |= v < 0.0;
        *d = apply_f64::<OP>(*d, v.sqrt());
    }
    bad
}

fn apply_bin_abs_col(op: BinArith, dst: &mut [f64], src: &[f64]) {
    match op {
        BinArith::Add => dst.iter_mut().zip(src).for_each(|(d, &v)| *d += v.abs()),
        BinArith::Sub => dst.iter_mut().zip(src).for_each(|(d, &v)| *d -= v.abs()),
        BinArith::Mul => dst.iter_mut().zip(src).for_each(|(d, &v)| *d *= v.abs()),
        BinArith::Div => dst.iter_mut().zip(src).for_each(|(d, &v)| *d /= v.abs()),
    }
}

#[inline]
fn apply_op_val(op: BinArith, a: f64, b: f64) -> f64 {
    match op {
        BinArith::Add => a + b,
        BinArith::Sub => a - b,
        BinArith::Mul => a * b,
        BinArith::Div => a / b,
    }
}

fn i64_bin2_loop<const OP: u8>(a: &[i64], b: &[i64]) -> Result<Vec<i64>, EvalFallback> {
    let mut ov = false;
    let out: Vec<i64> = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| {
            let (v, o) = apply_i64_ov::<OP>(x, y);
            ov |= o;
            v
        })
        .collect();
    if ov { Err(EvalFallback) } else { Ok(out) }
}

fn i64_bin3_loop<const OP1: u8, const OP2: u8>(
    a: &[i64],
    b: &[i64],
    c: &[i64],
) -> Result<Vec<i64>, EvalFallback> {
    let mut ov = false;
    let out: Vec<i64> = a
        .iter()
        .zip(b)
        .zip(c)
        .map(|((&x, &y), &z)| {
            let (v1, o1) = apply_i64_ov::<OP1>(x, y);
            let (v2, o2) = apply_i64_ov::<OP2>(v1, z);
            ov |= o1 | o2;
            v2
        })
        .collect();
    if ov { Err(EvalFallback) } else { Ok(out) }
}

fn dispatch_i64_bin3_stage2<const OP1: u8>(
    op2: IntArith,
    a: &[i64],
    b: &[i64],
    c: &[i64],
) -> Result<Vec<i64>, EvalFallback> {
    match op2 {
        IntArith::Add => i64_bin3_loop::<OP1, OP_ADD>(a, b, c),
        IntArith::Sub => i64_bin3_loop::<OP1, OP_SUB>(a, b, c),
        IntArith::Mul => i64_bin3_loop::<OP1, OP_MUL>(a, b, c),
        IntArith::Rem => Err(EvalFallback),
    }
}

fn dispatch_i64_bin3(
    op1: IntArith,
    op2: IntArith,
    a: &[i64],
    b: &[i64],
    c: &[i64],
) -> Result<Vec<i64>, EvalFallback> {
    match op1 {
        IntArith::Add => dispatch_i64_bin3_stage2::<OP_ADD>(op2, a, b, c),
        IntArith::Sub => dispatch_i64_bin3_stage2::<OP_SUB>(op2, a, b, c),
        IntArith::Mul => dispatch_i64_bin3_stage2::<OP_MUL>(op2, a, b, c),
        IntArith::Rem => Err(EvalFallback),
    }
}

#[inline]
fn eval_i64_bin2_slice(
    op: IntArith,
    sa: &[i64],
    sb: &[i64],
) -> Option<Result<Vec<i64>, EvalFallback>> {
    match op {
        IntArith::Add => Some(i64_bin2_loop::<OP_ADD>(sa, sb)),
        IntArith::Sub => Some(i64_bin2_loop::<OP_SUB>(sa, sb)),
        IntArith::Mul => Some(i64_bin2_loop::<OP_MUL>(sa, sb)),
        IntArith::Rem => None,
    }
}

/// Attempts a single-pass zero-memset branchless evaluation for non-null `IntExpr`.
pub(super) fn try_fused_int_array(
    expr: &IntExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<Result<ArrayRef, EvalFallback>> {
    let IntExpr::Binary { op, left, right } = expr else {
        return None;
    };
    if matches!(op, IntArith::Rem) {
        return None;
    }
    let out = match (left.as_ref(), right.as_ref()) {
        (IntExpr::Col(a), IntExpr::Col(b)) => eval_i64_bin2_slice(
            *op,
            &i64_col(batch, *a).values()[range.clone()],
            &i64_col(batch, *b).values()[range.clone()],
        )?,
        (
            IntExpr::Binary {
                op: op1,
                left: l1,
                right: r1,
            },
            IntExpr::Col(c),
        ) if !matches!(op1, IntArith::Rem) => {
            let (IntExpr::Col(a), IntExpr::Col(b)) = (l1.as_ref(), r1.as_ref()) else {
                return None;
            };
            dispatch_i64_bin3(
                *op1,
                *op,
                &i64_col(batch, *a).values()[range.clone()],
                &i64_col(batch, *b).values()[range.clone()],
                &i64_col(batch, *c).values()[range.clone()],
            )
        }
        _ => return None,
    };
    Some(out.map(|v| Arc::new(Int64Array::new(ScalarBuffer::from(v), None)) as ArrayRef))
}

fn sel_f64_bin2<const OP: u8>(a: &[f64], b: &[f64], sel: &[usize]) -> Vec<f64> {
    sel.iter().map(|&i| apply_f64::<OP>(a[i], b[i])).collect()
}

#[allow(
    clippy::cast_precision_loss,
    reason = "SQL CAST(Int64 AS DOUBLE) uses IEEE-754 i64-to-f64 conversion"
)]
fn sel_f64_col_int<const OP: u8>(a: &[f64], b: &[i64], sel: &[usize]) -> Vec<f64> {
    sel.iter()
        .map(|&i| apply_f64::<OP>(a[i], b[i] as f64))
        .collect()
}

fn sel_f64_bin3<const OP1: u8, const OP2: u8>(
    a: &[f64],
    b: &[f64],
    c: &[f64],
    sel: &[usize],
) -> Vec<f64> {
    sel.iter()
        .map(|&i| apply_f64::<OP2>(apply_f64::<OP1>(a[i], b[i]), c[i]))
        .collect()
}

fn dispatch_sel_f64_bin3_stage2<const OP1: u8>(
    op2: BinArith,
    a: &[f64],
    b: &[f64],
    c: &[f64],
    sel: &[usize],
) -> Vec<f64> {
    match op2 {
        BinArith::Add => sel_f64_bin3::<OP1, OP_ADD>(a, b, c, sel),
        BinArith::Sub => sel_f64_bin3::<OP1, OP_SUB>(a, b, c, sel),
        BinArith::Mul => sel_f64_bin3::<OP1, OP_MUL>(a, b, c, sel),
        BinArith::Div => sel_f64_bin3::<OP1, OP_DIV>(a, b, c, sel),
    }
}

fn dispatch_sel_f64_bin3(
    op1: BinArith,
    op2: BinArith,
    a: &[f64],
    b: &[f64],
    c: &[f64],
    sel: &[usize],
) -> Vec<f64> {
    match op1 {
        BinArith::Add => dispatch_sel_f64_bin3_stage2::<OP_ADD>(op2, a, b, c, sel),
        BinArith::Sub => dispatch_sel_f64_bin3_stage2::<OP_SUB>(op2, a, b, c, sel),
        BinArith::Mul => dispatch_sel_f64_bin3_stage2::<OP_MUL>(op2, a, b, c, sel),
        BinArith::Div => dispatch_sel_f64_bin3_stage2::<OP_DIV>(op2, a, b, c, sel),
    }
}

fn dispatch_sel_f64_bin2(op: BinArith, a: &[f64], b: &[f64], sel: &[usize]) -> Vec<f64> {
    match op {
        BinArith::Add => sel_f64_bin2::<OP_ADD>(a, b, sel),
        BinArith::Sub => sel_f64_bin2::<OP_SUB>(a, b, sel),
        BinArith::Mul => sel_f64_bin2::<OP_MUL>(a, b, sel),
        BinArith::Div => sel_f64_bin2::<OP_DIV>(a, b, sel),
    }
}

fn dispatch_sel_f64_col_int(op: BinArith, a: &[f64], b: &[i64], sel: &[usize]) -> Vec<f64> {
    match op {
        BinArith::Add => sel_f64_col_int::<OP_ADD>(a, b, sel),
        BinArith::Sub => sel_f64_col_int::<OP_SUB>(a, b, sel),
        BinArith::Mul => sel_f64_col_int::<OP_MUL>(a, b, sel),
        BinArith::Div => sel_f64_col_int::<OP_DIV>(a, b, sel),
    }
}

/// Attempts a single-pass fused gather+compute for common `FloatExpr` shapes
/// on filtered row indices `sel` (zero `memset(0)`, zero temporary buffers).
pub(super) fn try_fused_float_selected(
    expr: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
    nulls: Option<NullBuffer>,
) -> Option<ArrayRef> {
    let FloatExpr::Binary { op, left, right } = expr else {
        return None;
    };
    let out = match (left.as_ref(), right.as_ref()) {
        (FloatExpr::Col(a), FloatExpr::Col(b)) => dispatch_sel_f64_bin2(
            *op,
            f64_col(batch, *a).values(),
            f64_col(batch, *b).values(),
            sel,
        ),
        (FloatExpr::Col(a), FloatExpr::CastInt(b)) => dispatch_sel_f64_col_int(
            *op,
            f64_col(batch, *a).values(),
            i64_col(batch, *b).values(),
            sel,
        ),
        (
            FloatExpr::Binary {
                op: op1,
                left: l1,
                right: r1,
            },
            FloatExpr::Lit(c2),
        ) => {
            let (FloatExpr::Col(a), FloatExpr::Lit(c1)) = (l1.as_ref(), r1.as_ref()) else {
                return None;
            };
            let sa = f64_col(batch, *a).values();
            sel.iter()
                .map(|&i| apply_op_val(*op, apply_op_val(*op1, sa[i], *c1), *c2))
                .collect()
        }
        (
            FloatExpr::Binary {
                op: op1,
                left: l1,
                right: r1,
            },
            FloatExpr::Col(c),
        ) => {
            let (FloatExpr::Col(a), FloatExpr::Col(b)) = (l1.as_ref(), r1.as_ref()) else {
                return None;
            };
            dispatch_sel_f64_bin3(
                *op1,
                *op,
                f64_col(batch, *a).values(),
                f64_col(batch, *b).values(),
                f64_col(batch, *c).values(),
                sel,
            )
        }
        _ => return None,
    };
    Some(Arc::new(Float64Array::new(ScalarBuffer::from(out), nulls)))
}
