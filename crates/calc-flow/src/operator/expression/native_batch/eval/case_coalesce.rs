//! Short-circuiting `CASE WHEN` and `COALESCE` evaluators for all native
//! scalar types, plus single-pass fused `Float64` `clip` and 2-way `where`.

use std::ops::Range;

use datafusion::arrow::{
    array::{Array, BooleanBufferBuilder},
    buffer::NullBuffer,
    record_batch::RecordBatch,
};

use super::{
    BoolExpr, CmpOp, EvalFallback, Float32Expr, FloatExpr, Int32Expr, IntExpr, Utf8Expr,
    eval_f64_array_sel, eval_f64_array_slice, eval_i64_array_sel, eval_i64_array_slice, f64_col,
    filter::{eval_bool_trits, eval_bool_trits_sel},
    typed::{
        eval_f32_array_sel, eval_f32_array_slice, eval_i32_array_sel, eval_i32_array_slice,
        eval_utf8_vec_sel, eval_utf8_vec_slice,
    },
};

fn build_null_buffer(valid: &[bool]) -> Option<NullBuffer> {
    if valid.iter().all(|&v| v) {
        return None;
    }
    let mut b = BooleanBufferBuilder::new(valid.len());
    for &v in valid {
        b.append(v);
    }
    Some(NullBuffer::new(b.finish()))
}

type F64EvalResult = Result<(Vec<f64>, Option<NullBuffer>), EvalFallback>;

struct OutBuf<'a, T> {
    out: &'a mut [T],
    valid: &'a mut [bool],
}

fn run_primitive_branch<T: Copy, E>(
    cond: &BoolExpr,
    val_expr: &E,
    batch: &RecordBatch,
    rem_pos: &[usize],
    rem_rows: &[usize],
    eval_val: &impl Fn(&E, &RecordBatch, &[usize]) -> Result<(Vec<T>, Option<NullBuffer>), EvalFallback>,
    buf: &mut OutBuf<'_, T>,
) -> Result<(Vec<usize>, Vec<usize>), EvalFallback> {
    let trits = eval_bool_trits_sel(cond, batch, rem_rows)?;
    let (hit_pos, hit_rows, next_pos, next_rows) = partition_trits(rem_pos, rem_rows, &trits);
    if !hit_pos.is_empty() {
        let (vals, nulls) = eval_val(val_expr, batch, &hit_rows)?;
        scatter_primitive(&hit_pos, &vals, nulls.as_ref(), buf.out, buf.valid);
    }
    Ok((next_pos, next_rows))
}

fn eval_primitive_case_sel<T: Copy + Default, E>(
    branches: &[(BoolExpr, E)],
    else_expr: Option<&E>,
    batch: &RecordBatch,
    sel: &[usize],
    eval_val: impl Fn(&E, &RecordBatch, &[usize]) -> Result<(Vec<T>, Option<NullBuffer>), EvalFallback>,
) -> Result<(Vec<T>, Option<NullBuffer>), EvalFallback> {
    let n = sel.len();
    let mut out = vec![T::default(); n];
    let mut valid = vec![false; n];
    let mut rem_pos: Vec<usize> = (0..n).collect();
    let mut rem_rows: Vec<usize> = sel.to_vec();
    for (cond, val_expr) in branches {
        if rem_pos.is_empty() {
            break;
        }
        let mut buf = OutBuf {
            out: &mut out,
            valid: &mut valid,
        };
        (rem_pos, rem_rows) = run_primitive_branch(
            cond, val_expr, batch, &rem_pos, &rem_rows, &eval_val, &mut buf,
        )?;
    }
    if !rem_pos.is_empty()
        && let Some(e) = else_expr
    {
        let (vals, nulls) = eval_val(e, batch, &rem_rows)?;
        scatter_primitive(&rem_pos, &vals, nulls.as_ref(), &mut out, &mut valid);
    }
    Ok((out, build_null_buffer(&valid)))
}

fn partition_trits(
    rem_pos: &[usize],
    rem_rows: &[usize],
    trits: &[u8],
) -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut hit_pos = Vec::new();
    let mut hit_rows = Vec::new();
    let mut next_pos = Vec::new();
    let mut next_rows = Vec::new();
    for ((&pos, &row), &t) in rem_pos.iter().zip(rem_rows).zip(trits) {
        if t == 1 {
            hit_pos.push(pos);
            hit_rows.push(row);
        } else {
            next_pos.push(pos);
            next_rows.push(row);
        }
    }
    (hit_pos, hit_rows, next_pos, next_rows)
}

fn scatter_primitive<T: Copy>(
    positions: &[usize],
    vals: &[T],
    nulls: Option<&NullBuffer>,
    out: &mut [T],
    valid: &mut [bool],
) {
    for (k, &pos) in positions.iter().enumerate() {
        if nulls.is_none_or(|m| m.is_valid(k)) {
            out[pos] = vals[k];
            valid[pos] = true;
        }
    }
}

fn eval_primitive_coalesce_slice<T: Copy + Default, E>(
    args: &[E],
    batch: &RecordBatch,
    range: &Range<usize>,
    eval_slice: impl Fn(
        &E,
        &RecordBatch,
        &Range<usize>,
    ) -> Result<(Vec<T>, Option<NullBuffer>), EvalFallback>,
    eval_sel: impl Fn(&E, &RecordBatch, &[usize]) -> Result<(Vec<T>, Option<NullBuffer>), EvalFallback>,
) -> Result<(Vec<T>, Option<NullBuffer>), EvalFallback> {
    let (mut out, first_nulls) = eval_slice(&args[0], batch, range)?;
    let Some(mask) = first_nulls else {
        return Ok((out, None));
    };
    let mut valid: Vec<bool> = (0..range.len()).map(|i| mask.is_valid(i)).collect();
    let (mut rem_pos, mut rem_rows) = collect_invalid_range(&valid, range.start);
    for arg in &args[1..] {
        if rem_pos.is_empty() {
            break;
        }
        let (vals, nulls) = eval_sel(arg, batch, &rem_rows)?;
        let (next_pos, next_rows) = fill_coalesce(
            &rem_pos,
            &rem_rows,
            &vals,
            nulls.as_ref(),
            &mut out,
            &mut valid,
        );
        rem_pos = next_pos;
        rem_rows = next_rows;
    }
    Ok((out, build_null_buffer(&valid)))
}

fn eval_primitive_coalesce_sel<T: Copy + Default, E>(
    args: &[E],
    batch: &RecordBatch,
    sel: &[usize],
    eval_sel: impl Fn(&E, &RecordBatch, &[usize]) -> Result<(Vec<T>, Option<NullBuffer>), EvalFallback>,
) -> Result<(Vec<T>, Option<NullBuffer>), EvalFallback> {
    let (mut out, first_nulls) = eval_sel(&args[0], batch, sel)?;
    let Some(mask) = first_nulls else {
        return Ok((out, None));
    };
    let mut valid: Vec<bool> = (0..sel.len()).map(|i| mask.is_valid(i)).collect();
    let mut rem_pos = Vec::new();
    let mut rem_rows = Vec::new();
    for (i, &is_ok) in valid.iter().enumerate() {
        if !is_ok {
            rem_pos.push(i);
            rem_rows.push(sel[i]);
        }
    }
    for arg in &args[1..] {
        if rem_pos.is_empty() {
            break;
        }
        let (vals, nulls) = eval_sel(arg, batch, &rem_rows)?;
        let (next_pos, next_rows) = fill_coalesce(
            &rem_pos,
            &rem_rows,
            &vals,
            nulls.as_ref(),
            &mut out,
            &mut valid,
        );
        rem_pos = next_pos;
        rem_rows = next_rows;
    }
    Ok((out, build_null_buffer(&valid)))
}

fn collect_invalid_range(valid: &[bool], start: usize) -> (Vec<usize>, Vec<usize>) {
    let mut pos = Vec::new();
    let mut rows = Vec::new();
    for (i, &is_ok) in valid.iter().enumerate() {
        if !is_ok {
            pos.push(i);
            rows.push(start + i);
        }
    }
    (pos, rows)
}

fn fill_coalesce<T: Copy>(
    rem_pos: &[usize],
    rem_rows: &[usize],
    vals: &[T],
    nulls: Option<&NullBuffer>,
    out: &mut [T],
    valid: &mut [bool],
) -> (Vec<usize>, Vec<usize>) {
    let mut next_pos = Vec::new();
    let mut next_rows = Vec::new();
    for (k, (&pos, &row)) in rem_pos.iter().zip(rem_rows).enumerate() {
        if nulls.is_none_or(|m| m.is_valid(k)) {
            out[pos] = vals[k];
            valid[pos] = true;
        } else {
            next_pos.push(pos);
            next_rows.push(row);
        }
    }
    (next_pos, next_rows)
}

// ---------- Float64 fused clip + general CASE / COALESCE ----------

fn is_col_lit_bound(cond: &BoolExpr, expected_op: CmpOp, idx: usize, bound: f64) -> bool {
    let BoolExpr::CmpFloat { op, left, right } = cond else {
        return false;
    };
    *op == expected_op
        && matches!(left.as_ref(), FloatExpr::Col(i) if *i == idx)
        && matches!(right.as_ref(), FloatExpr::Lit(v) if v.to_bits() == bound.to_bits())
}

fn try_fused_f64_clip(
    branches: &[(BoolExpr, FloatExpr)],
    else_expr: Option<&FloatExpr>,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<(Vec<f64>, Option<NullBuffer>)> {
    let [(c1, FloatExpr::Lit(lo)), (c2, FloatExpr::Lit(hi))] = branches else {
        return None;
    };
    let Some(FloatExpr::Col(idx)) = else_expr else {
        return None;
    };
    if !(is_col_lit_bound(c1, CmpOp::Lt, *idx, *lo) && is_col_lit_bound(c2, CmpOp::Gt, *idx, *hi)) {
        return None;
    }
    let col = f64_col(batch, *idx);
    let src = &col.values()[range.clone()];
    let nulls = col.nulls().map(|n| n.slice(range.start, range.len()));
    let (lo_v, hi_v) = (*lo, *hi);
    let out: Vec<f64> = src.iter().map(|&v| clip_f64_total(v, lo_v, hi_v)).collect();
    Some((out, nulls))
}

#[inline]
fn clip_f64_total(v: f64, lo: f64, hi: f64) -> f64 {
    if super::filter::cmp_f64_total(CmpOp::Lt, v, lo) {
        lo
    } else if super::filter::cmp_f64_total(CmpOp::Gt, v, hi) {
        hi
    } else {
        v
    }
}

struct WhereColLit<'a> {
    op: CmpOp,
    cs: &'a [f64],
    lit: f64,
    op_t: super::BinArith,
    ts: &'a [f64],
    bt: f64,
    op_e: super::BinArith,
    es: &'a [f64],
    be: f64,
}

fn match_non_null_col_lit_bin(
    expr: &FloatExpr,
    batch: &RecordBatch,
) -> Option<(super::BinArith, usize, f64)> {
    let FloatExpr::Binary { op, left, right } = expr else {
        return None;
    };
    let (FloatExpr::Col(idx), FloatExpr::Lit(lit)) = (left.as_ref(), right.as_ref()) else {
        return None;
    };
    (batch.column(*idx).null_count() == 0).then_some((*op, *idx, *lit))
}

fn match_non_null_col_lit_cmp(cond: &BoolExpr, batch: &RecordBatch) -> Option<(CmpOp, usize, f64)> {
    let BoolExpr::CmpFloat { op, left, right } = cond else {
        return None;
    };
    let (FloatExpr::Col(idx), FloatExpr::Lit(lit)) = (left.as_ref(), right.as_ref()) else {
        return None;
    };
    (batch.column(*idx).null_count() == 0).then_some((*op, *idx, *lit))
}

fn try_fused_f64_where_lit_col(
    branches: &[(BoolExpr, FloatExpr)],
    else_expr: Option<&FloatExpr>,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<F64EvalResult> {
    let [(cond, then_expr)] = branches else {
        return None;
    };
    let (op, c_idx, lit) = match_non_null_col_lit_cmp(cond, batch)?;
    let (op_t, at, bt) = match_non_null_col_lit_bin(then_expr, batch)?;
    let (op_e, ae, be) = match_non_null_col_lit_bin(else_expr?, batch)?;
    let spec = WhereColLit {
        op,
        cs: &f64_col(batch, c_idx).values()[range.clone()],
        lit,
        op_t,
        ts: &f64_col(batch, at).values()[range.clone()],
        bt,
        op_e,
        es: &f64_col(batch, ae).values()[range.clone()],
        be,
    };
    Some(Ok((eval_where_col_lit_loop(&spec), None)))
}

fn eval_where_col_lit_loop(s: &WhereColLit<'_>) -> Vec<f64> {
    s.cs.iter()
        .zip(s.ts)
        .zip(s.es)
        .map(|((&c, &t), &e)| {
            if super::filter::cmp_f64_total(s.op, c, s.lit) {
                apply_f64_bin(s.op_t, t, s.bt)
            } else {
                apply_f64_bin(s.op_e, e, s.be)
            }
        })
        .collect()
}

fn try_fused_f64_where_lit_col_sel(
    branches: &[(BoolExpr, FloatExpr)],
    else_expr: Option<&FloatExpr>,
    batch: &RecordBatch,
    sel: &[usize],
) -> Option<(Vec<f64>, Option<NullBuffer>)> {
    let [(cond, then_expr)] = branches else {
        return None;
    };
    let (op, c_idx, lit) = match_non_null_col_lit_cmp(cond, batch)?;
    let (op_t, at, bt) = match_non_null_col_lit_bin(then_expr, batch)?;
    let (op_e, ae, be) = match_non_null_col_lit_bin(else_expr?, batch)?;
    let cs = f64_col(batch, c_idx).values();
    let ts = f64_col(batch, at).values();
    let es = f64_col(batch, ae).values();
    let out: Vec<f64> = sel
        .iter()
        .map(|&i| {
            if super::filter::cmp_f64_total(op, cs[i], lit) {
                apply_f64_bin(op_t, ts[i], bt)
            } else {
                apply_f64_bin(op_e, es[i], be)
            }
        })
        .collect();
    Some((out, None))
}

#[inline]
fn apply_f64_bin(op: super::BinArith, a: f64, b: f64) -> f64 {
    match op {
        super::BinArith::Add => a + b,
        super::BinArith::Sub => a - b,
        super::BinArith::Mul => a * b,
        super::BinArith::Div => a / b,
    }
}

fn is_infallible_f64(expr: &FloatExpr) -> bool {
    match expr {
        FloatExpr::Neg(e) | FloatExpr::Abs(e) | FloatExpr::GuardedSqrt(e) | FloatExpr::Exp(e) => {
            is_infallible_f64(e)
        }
        FloatExpr::Binary { left, right, .. } => {
            is_infallible_f64(left) && is_infallible_f64(right)
        }
        FloatExpr::Case {
            branches,
            else_expr,
        } => {
            branches.iter().all(|(_, v)| is_infallible_f64(v))
                && else_expr.as_deref().is_none_or(is_infallible_f64)
        }
        FloatExpr::Coalesce(args) => args.iter().all(is_infallible_f64),
        FloatExpr::Sqrt(_)
        | FloatExpr::Ln(_)
        | FloatExpr::CastIntExpr(_)
        | FloatExpr::CastInt32Expr(_)
        | FloatExpr::CastBoolExpr(_) => false,
        _ => true,
    }
}

fn try_fused_f64_infallible_if_else(
    branches: &[(BoolExpr, FloatExpr)],
    else_expr: Option<&FloatExpr>,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<F64EvalResult> {
    let [(cond, then_expr)] = branches else {
        return None;
    };
    let else_expr = else_expr?;
    if !(is_infallible_f64(then_expr) && is_infallible_f64(else_expr)) {
        return None;
    }
    Some(eval_f64_infallible_if_else(
        cond, then_expr, else_expr, batch, range,
    ))
}

fn merge_branch_nulls(
    trits: &[u8],
    tn: Option<&NullBuffer>,
    en: Option<&NullBuffer>,
) -> Option<NullBuffer> {
    if tn.is_none() && en.is_none() {
        return None;
    }
    let mut b = BooleanBufferBuilder::new(trits.len());
    let mut any_null = false;
    for (i, &t) in trits.iter().enumerate() {
        let valid = if t == 1 {
            tn.is_none_or(|m| m.is_valid(i))
        } else {
            en.is_none_or(|m| m.is_valid(i))
        };
        any_null |= !valid;
        b.append(valid);
    }
    any_null.then(|| NullBuffer::new(b.finish()))
}

fn blend_col_lit_cmp(op: CmpOp, cs: &[f64], lit: f64, then_v: &[f64], else_v: &mut [f64]) {
    for ((e, &t), &c) in else_v.iter_mut().zip(then_v).zip(cs) {
        if super::filter::cmp_f64_total(op, c, lit) {
            *e = t;
        }
    }
}

fn blend_trits_f64(trits: &[u8], then_v: &[f64], else_v: &mut [f64]) {
    for ((e, &t), &trit) in else_v.iter_mut().zip(then_v).zip(trits) {
        if trit == 1 {
            *e = t;
        }
    }
}

fn eval_f64_infallible_if_else(
    cond: &BoolExpr,
    then_expr: &FloatExpr,
    else_expr: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<f64>, Option<NullBuffer>), EvalFallback> {
    let (then_v, then_n) = eval_f64_array_slice(then_expr, batch, range)?;
    let (mut else_v, else_n) = eval_f64_array_slice(else_expr, batch, range)?;
    if then_n.is_none()
        && else_n.is_none()
        && let Some((op, c_idx, lit)) = match_non_null_col_lit_cmp(cond, batch)
    {
        let cs = &f64_col(batch, c_idx).values()[range.clone()];
        blend_col_lit_cmp(op, cs, lit, &then_v, &mut else_v);
        return Ok((else_v, None));
    }
    let trits = eval_bool_trits(cond, batch, range)?;
    blend_trits_f64(&trits, &then_v, &mut else_v);
    let nulls = merge_branch_nulls(&trits, then_n.as_ref(), else_n.as_ref());
    Ok((else_v, nulls))
}

fn match_nan_to_null_col(expr: &FloatExpr) -> Option<usize> {
    let FloatExpr::Case {
        branches,
        else_expr: Some(else_e),
    } = expr
    else {
        return None;
    };
    let [(BoolExpr::IsNan(arg), FloatExpr::Null)] = branches.as_slice() else {
        return None;
    };
    let (FloatExpr::Col(a), FloatExpr::Col(b)) = (arg.as_ref(), else_e.as_ref()) else {
        return None;
    };
    (a == b).then_some(*a)
}

fn try_fused_f64_nan_to_null(
    branches: &[(BoolExpr, FloatExpr)],
    else_expr: Option<&FloatExpr>,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<(Vec<f64>, Option<NullBuffer>)> {
    let [(BoolExpr::IsNan(arg), replacement)] = branches else {
        return None;
    };
    // Common subexpression elimination can materialize CAST(NULL AS DOUBLE)
    // once and share its column across several guards.
    match replacement {
        FloatExpr::Null => {}
        FloatExpr::Col(i) if batch.column(*i).null_count() == batch.num_rows() => {}
        _ => return None,
    }
    let (FloatExpr::Col(idx), Some(FloatExpr::Col(else_idx))) = (arg.as_ref(), else_expr) else {
        return None;
    };
    if idx != else_idx {
        return None;
    }
    let col = f64_col(batch, *idx);
    let src = &col.values()[range.clone()];
    let src_nulls = col.nulls().map(|n| n.slice(range.start, range.len()));
    let has_nan = src.iter().any(|v| v.is_nan());
    if !has_nan {
        return Some((src.to_vec(), src_nulls));
    }
    let mut builder = BooleanBufferBuilder::new(src.len());
    for (i, &v) in src.iter().enumerate() {
        builder.append(src_nulls.as_ref().is_none_or(|m| m.is_valid(i)) && !v.is_nan());
    }
    Some((src.to_vec(), Some(NullBuffer::new(builder.finish()))))
}

fn match_sign_valid_cond(cond: &BoolExpr) -> Option<usize> {
    let BoolExpr::And(lhs, rhs) = cond else {
        return None;
    };
    let BoolExpr::CmpFloat {
        op: CmpOp::Eq,
        left,
        right,
    } = lhs.as_ref()
    else {
        return None;
    };
    let BoolExpr::Not(not_inner) = rhs.as_ref() else {
        return None;
    };
    let BoolExpr::IsNan(nan_arg) = not_inner.as_ref() else {
        return None;
    };
    let (FloatExpr::Col(a), FloatExpr::Col(b), FloatExpr::Col(c)) =
        (left.as_ref(), right.as_ref(), nan_arg.as_ref())
    else {
        return None;
    };
    (a == b && b == c).then_some(*a)
}

fn match_single_lit_case(expr: &FloatExpr) -> Option<(&BoolExpr, f64, &FloatExpr)> {
    let FloatExpr::Case {
        branches,
        else_expr: Some(else_expr),
    } = expr
    else {
        return None;
    };
    let [(cond, FloatExpr::Lit(val))] = branches.as_slice() else {
        return None;
    };
    Some((cond, *val, else_expr.as_ref()))
}

fn is_zero_f64_lit(expr: &FloatExpr) -> bool {
    matches!(expr, FloatExpr::Lit(z) if z.to_bits() == 0.0_f64.to_bits())
}

fn sign_lits_match(pos: f64, neg: f64, inner_else: &FloatExpr) -> bool {
    pos.to_bits() == 1.0_f64.to_bits()
        && neg.to_bits() == (-1.0_f64).to_bits()
        && is_zero_f64_lit(inner_else)
}

fn match_sign_body(expr: &FloatExpr, idx: usize) -> bool {
    let Some((gt_cond, pos, outer_else)) = match_single_lit_case(expr) else {
        return false;
    };
    let Some((lt_cond, neg, inner_else)) = match_single_lit_case(outer_else) else {
        return false;
    };
    sign_lits_match(pos, neg, inner_else)
        && is_col_lit_bound(gt_cond, CmpOp::Gt, idx, 0.0)
        && is_col_lit_bound(lt_cond, CmpOp::Lt, idx, 0.0)
}

#[inline]
fn f64_sign_value(v: f64) -> f64 {
    if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        0.0
    }
}

fn build_sign_validity(src: &[f64], src_nulls: Option<&NullBuffer>) -> NullBuffer {
    let mut builder = BooleanBufferBuilder::new(src.len());
    for (i, &v) in src.iter().enumerate() {
        builder.append(src_nulls.is_none_or(|m| m.is_valid(i)) && !v.is_nan());
    }
    NullBuffer::new(builder.finish())
}

fn try_fused_f64_sign(
    branches: &[(BoolExpr, FloatExpr)],
    else_expr: Option<&FloatExpr>,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<(Vec<f64>, Option<NullBuffer>)> {
    let [(cond, then_expr)] = branches else {
        return None;
    };
    let idx = match_sign_valid_cond(cond)?;
    if !matches!(else_expr, Some(FloatExpr::Null)) || !match_sign_body(then_expr, idx) {
        return None;
    }
    let col = f64_col(batch, idx);
    let src = &col.values()[range.clone()];
    let src_nulls = col.nulls().map(|n| n.slice(range.start, range.len()));
    let mut out = Vec::with_capacity(src.len());
    let mut any_nan = false;
    for &v in src {
        any_nan |= v.is_nan();
        out.push(f64_sign_value(v));
    }
    let nulls = if any_nan {
        Some(build_sign_validity(src, src_nulls.as_ref()))
    } else {
        src_nulls
    };
    Some((out, nulls))
}

fn direct_col(expr: &FloatExpr) -> Option<usize> {
    match expr {
        FloatExpr::Col(i) => Some(*i),
        _ => None,
    }
}

fn match_coalesce_pair(
    expr: Option<&FloatExpr>,
    column: fn(&FloatExpr) -> Option<usize>,
) -> Option<(usize, usize)> {
    let Some(FloatExpr::Coalesce(args)) = expr else {
        return None;
    };
    let [first, second] = args.as_slice() else {
        return None;
    };
    Some((column(first)?, column(second)?))
}

fn match_extremum_pair(
    branches: &[(BoolExpr, FloatExpr)],
    else_expr: Option<&FloatExpr>,
    column: fn(&FloatExpr) -> Option<usize>,
) -> Option<(CmpOp, usize, usize)> {
    let [(BoolExpr::CmpFloat { op, left, right }, then_expr)] = branches else {
        return None;
    };
    if !matches!(op, CmpOp::GtEq | CmpOp::LtEq) {
        return None;
    }
    let (a, b) = (column(left)?, column(right)?);
    (column(then_expr) == Some(a) && match_coalesce_pair(else_expr, column) == Some((b, a)))
        .then_some((*op, a, b))
}

#[inline]
fn extremum_scalar(op: CmpOp, a: f64, b: f64, any_null: &mut bool) -> f64 {
    match (!a.is_nan(), !b.is_nan()) {
        (true, true) => {
            if super::filter::cmp_f64_total(op, a, b) {
                a
            } else {
                b
            }
        }
        (true, false) => a,
        (false, true) => b,
        (false, false) => {
            *any_null = true;
            0.0
        }
    }
}

fn build_extremum_validity(xs: &[f64], ys: &[f64]) -> NullBuffer {
    let mut builder = BooleanBufferBuilder::new(xs.len());
    for (&a, &b) in xs.iter().zip(ys) {
        builder.append(!(a.is_nan() && b.is_nan()));
    }
    NullBuffer::new(builder.finish())
}

fn eval_extremum_nonnull(op: CmpOp, xs: &[f64], ys: &[f64]) -> (Vec<f64>, Option<NullBuffer>) {
    let mut out = Vec::with_capacity(xs.len());
    let mut any_null = false;
    for (&a, &b) in xs.iter().zip(ys) {
        out.push(extremum_scalar(op, a, b, &mut any_null));
    }
    let nulls = any_null.then(|| build_extremum_validity(xs, ys));
    (out, nulls)
}

fn try_fused_f64_extremum(
    branches: &[(BoolExpr, FloatExpr)],
    else_expr: Option<&FloatExpr>,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<(Vec<f64>, Option<NullBuffer>)> {
    let direct = match_extremum_pair(branches, else_expr, direct_col);
    let (op, a_idx, b_idx) =
        direct.or_else(|| match_extremum_pair(branches, else_expr, match_nan_to_null_col))?;
    let col_a = f64_col(batch, a_idx);
    let col_b = f64_col(batch, b_idx);
    if col_a.null_count() != 0 || col_b.null_count() != 0 {
        return None;
    }
    let xs = &col_a.values()[range.clone()];
    let ys = &col_b.values()[range.clone()];
    if direct.is_some() {
        // Direct columns may come from an earlier NaN guard, but SQL can
        // also supply raw NaNs. Only an explicit guard turns them into nulls.
        let values = xs
            .iter()
            .zip(ys)
            .map(|(&a, &b)| {
                if super::filter::cmp_f64_total(op, a, b) {
                    a
                } else {
                    b
                }
            })
            .collect();
        return Some((values, None));
    }
    Some(eval_extremum_nonnull(op, xs, ys))
}

fn match_cast_int_col(expr: &FloatExpr) -> Option<usize> {
    match expr {
        FloatExpr::CastInt(idx) => Some(*idx),
        FloatExpr::CastIntExpr(inner) => match inner.as_ref() {
            IntExpr::Col(idx) => Some(*idx),
            _ => None,
        },
        _ => None,
    }
}

fn match_int_valid_fallback(expr: Option<&FloatExpr>, c_idx: usize) -> Option<f64> {
    let Some(FloatExpr::Case {
        branches,
        else_expr: Some(else_inner),
    }) = expr
    else {
        return None;
    };
    if !matches!(else_inner.as_ref(), FloatExpr::Null) {
        return None;
    }
    let [
        (
            BoolExpr::CmpInt {
                op: CmpOp::Eq,
                left,
                right,
            },
            FloatExpr::Lit(fallback),
        ),
    ] = branches.as_slice()
    else {
        return None;
    };
    let (IntExpr::Col(a), IntExpr::Col(b)) = (left.as_ref(), right.as_ref()) else {
        return None;
    };
    (*a == c_idx && *b == c_idx).then_some(*fallback)
}

fn match_pos_int_div(
    branches: &[(BoolExpr, FloatExpr)],
    else_expr: Option<&FloatExpr>,
) -> Option<(usize, usize, f64)> {
    let [(cond, then_expr)] = branches else {
        return None;
    };
    let BoolExpr::CmpInt {
        op: CmpOp::Gt,
        left,
        right,
    } = cond
    else {
        return None;
    };
    let (IntExpr::Col(c_idx), IntExpr::Lit(0)) = (left.as_ref(), right.as_ref()) else {
        return None;
    };
    let FloatExpr::Binary {
        op: super::BinArith::Div,
        left: num,
        right: den,
    } = then_expr
    else {
        return None;
    };
    let FloatExpr::Col(s_idx) = num.as_ref() else {
        return None;
    };
    if match_cast_int_col(den) != Some(*c_idx) {
        return None;
    }
    let fallback = match_int_valid_fallback(else_expr, *c_idx)?;
    Some((*c_idx, *s_idx, fallback))
}

#[allow(
    clippy::cast_precision_loss,
    reason = "SQL CAST(BIGINT AS DOUBLE) follows IEEE-754 float64 conversion"
)]
fn eval_pos_int_div_nullable(
    cs: &[i64],
    ss: &[f64],
    c_nulls: Option<&NullBuffer>,
    s_nulls: Option<&NullBuffer>,
    fallback: f64,
) -> (Vec<f64>, Option<NullBuffer>) {
    let mut out = Vec::with_capacity(cs.len());
    let mut valid = BooleanBufferBuilder::new(cs.len());
    let mut any_null = false;
    for (i, (&c, &s)) in cs.iter().zip(ss).enumerate() {
        let c_ok = c_nulls.is_none_or(|m| m.is_valid(i));
        let (val, ok) = if !c_ok {
            (0.0, false)
        } else if c > 0 {
            if s_nulls.is_none_or(|m| m.is_valid(i)) {
                (s / (c as f64), true)
            } else {
                (0.0, false)
            }
        } else {
            (fallback, true)
        };
        any_null |= !ok;
        valid.append(ok);
        out.push(val);
    }
    (out, any_null.then(|| NullBuffer::new(valid.finish())))
}

#[allow(
    clippy::cast_precision_loss,
    reason = "SQL CAST(BIGINT AS DOUBLE) follows IEEE-754 float64 conversion"
)]
fn try_fused_f64_pos_int_div(
    branches: &[(BoolExpr, FloatExpr)],
    else_expr: Option<&FloatExpr>,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<(Vec<f64>, Option<NullBuffer>)> {
    let (c_idx, s_idx, fallback) = match_pos_int_div(branches, else_expr)?;
    let c_col = super::i64_col(batch, c_idx);
    let s_col = f64_col(batch, s_idx);
    let cs = &c_col.values()[range.clone()];
    let ss = &s_col.values()[range.clone()];
    let c_nulls = c_col.nulls().map(|n| n.slice(range.start, range.len()));
    let s_nulls = s_col.nulls().map(|n| n.slice(range.start, range.len()));
    if c_nulls.is_none() && s_nulls.is_none() {
        let out: Vec<f64> = cs
            .iter()
            .zip(ss)
            .map(|(&c, &s)| if c > 0 { s / (c as f64) } else { fallback })
            .collect();
        return Some((out, None));
    }
    Some(eval_pos_int_div_nullable(
        cs,
        ss,
        c_nulls.as_ref(),
        s_nulls.as_ref(),
        fallback,
    ))
}

fn match_valid_col_lit_if(
    branches: &[(BoolExpr, FloatExpr)],
    else_expr: Option<&FloatExpr>,
) -> Option<(usize, CmpOp, f64, f64)> {
    let [(cond, then_expr)] = branches else {
        return None;
    };
    let idx = match_sign_valid_cond(cond)?;
    if !matches!(else_expr, Some(FloatExpr::Null)) {
        return None;
    }
    let FloatExpr::Case {
        branches: inner,
        else_expr: Some(inner_else),
    } = then_expr
    else {
        return None;
    };
    let [(BoolExpr::CmpFloat { op, left, right }, FloatExpr::Col(t_idx))] = inner.as_slice() else {
        return None;
    };
    let (FloatExpr::Col(l_idx), FloatExpr::Lit(lit), FloatExpr::Lit(else_lit)) =
        (left.as_ref(), right.as_ref(), inner_else.as_ref())
    else {
        return None;
    };
    (*l_idx == idx && *t_idx == idx).then_some((idx, *op, *lit, *else_lit))
}

fn try_fused_f64_valid_col_lit_if(
    branches: &[(BoolExpr, FloatExpr)],
    else_expr: Option<&FloatExpr>,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<(Vec<f64>, Option<NullBuffer>)> {
    let (idx, op, lit, else_lit) = match_valid_col_lit_if(branches, else_expr)?;
    let col = f64_col(batch, idx);
    let src = &col.values()[range.clone()];
    let src_nulls = col.nulls().map(|n| n.slice(range.start, range.len()));
    let mut out = Vec::with_capacity(src.len());
    let mut any_nan = false;
    for &v in src {
        any_nan |= v.is_nan();
        out.push(if super::filter::cmp_f64_total(op, v, lit) {
            v
        } else {
            else_lit
        });
    }
    let nulls = if any_nan {
        Some(build_sign_validity(src, src_nulls.as_ref()))
    } else {
        src_nulls
    };
    Some((out, nulls))
}

fn try_fused_f64_special_case(
    branches: &[(BoolExpr, FloatExpr)],
    else_expr: Option<&FloatExpr>,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<(Vec<f64>, Option<NullBuffer>)> {
    try_fused_f64_clip(branches, else_expr, batch, range)
        .or_else(|| try_fused_f64_nan_to_null(branches, else_expr, batch, range))
        .or_else(|| try_fused_f64_sign(branches, else_expr, batch, range))
        .or_else(|| try_fused_f64_valid_col_lit_if(branches, else_expr, batch, range))
        .or_else(|| try_fused_f64_pos_int_div(branches, else_expr, batch, range))
        .or_else(|| try_fused_f64_extremum(branches, else_expr, batch, range))
}

pub(super) fn eval_f64_case_slice(
    branches: &[(BoolExpr, FloatExpr)],
    else_expr: Option<&FloatExpr>,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<f64>, Option<NullBuffer>), EvalFallback> {
    if let Some(hit) = try_fused_f64_special_case(branches, else_expr, batch, range) {
        return Ok(hit);
    }
    if let Some(res) = try_fused_f64_where_lit_col(branches, else_expr, batch, range) {
        return res;
    }
    if let Some(res) = try_fused_f64_infallible_if_else(branches, else_expr, batch, range) {
        return res;
    }
    let sel: Vec<usize> = range.clone().collect();
    eval_primitive_case_sel(branches, else_expr, batch, &sel, eval_f64_array_sel)
}

pub(super) fn eval_f64_case_sel(
    branches: &[(BoolExpr, FloatExpr)],
    else_expr: Option<&FloatExpr>,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<f64>, Option<NullBuffer>), EvalFallback> {
    if let Some(hit) = try_fused_f64_where_lit_col_sel(branches, else_expr, batch, sel) {
        return Ok(hit);
    }
    eval_primitive_case_sel(branches, else_expr, batch, sel, eval_f64_array_sel)
}

pub(super) fn eval_f64_coalesce_slice(
    args: &[FloatExpr],
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<f64>, Option<NullBuffer>), EvalFallback> {
    eval_primitive_coalesce_slice(args, batch, range, eval_f64_array_slice, eval_f64_array_sel)
}

pub(super) fn eval_f64_coalesce_sel(
    args: &[FloatExpr],
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<f64>, Option<NullBuffer>), EvalFallback> {
    eval_primitive_coalesce_sel(args, batch, sel, eval_f64_array_sel)
}

// ---------- Int64 ----------

fn match_valid_f64_cmp(
    branches: &[(BoolExpr, IntExpr)],
    else_expr: Option<&IntExpr>,
) -> Option<(usize, CmpOp, f64)> {
    let [(cond, IntExpr::CastBoolExpr(inner))] = branches else {
        return None;
    };
    let idx = match_sign_valid_cond(cond)?;
    if !matches!(else_expr, Some(IntExpr::Null)) {
        return None;
    }
    let BoolExpr::CmpFloat { op, left, right } = inner.as_ref() else {
        return None;
    };
    let (FloatExpr::Col(l_idx), FloatExpr::Lit(lit)) = (left.as_ref(), right.as_ref()) else {
        return None;
    };
    (*l_idx == idx).then_some((idx, *op, *lit))
}

fn try_fused_i64_valid_f64_cmp(
    branches: &[(BoolExpr, IntExpr)],
    else_expr: Option<&IntExpr>,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<(Vec<i64>, Option<NullBuffer>)> {
    let (idx, op, lit) = match_valid_f64_cmp(branches, else_expr)?;
    let col = f64_col(batch, idx);
    let src = &col.values()[range.clone()];
    let src_nulls = col.nulls().map(|n| n.slice(range.start, range.len()));
    let mut out = Vec::with_capacity(src.len());
    let mut any_nan = false;
    for &v in src {
        any_nan |= v.is_nan();
        out.push(i64::from(super::filter::cmp_f64_total(op, v, lit)));
    }
    let nulls = if any_nan {
        Some(build_sign_validity(src, src_nulls.as_ref()))
    } else {
        src_nulls
    };
    Some((out, nulls))
}

pub(super) fn eval_i64_case_slice(
    branches: &[(BoolExpr, IntExpr)],
    else_expr: Option<&IntExpr>,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<i64>, Option<NullBuffer>), EvalFallback> {
    if let Some(hit) = try_fused_i64_valid_f64_cmp(branches, else_expr, batch, range) {
        return Ok(hit);
    }
    let sel: Vec<usize> = range.clone().collect();
    eval_primitive_case_sel(branches, else_expr, batch, &sel, eval_i64_array_sel)
}

pub(super) fn eval_i64_case_sel(
    branches: &[(BoolExpr, IntExpr)],
    else_expr: Option<&IntExpr>,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<i64>, Option<NullBuffer>), EvalFallback> {
    eval_primitive_case_sel(branches, else_expr, batch, sel, eval_i64_array_sel)
}

pub(super) fn eval_i64_coalesce_slice(
    args: &[IntExpr],
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<i64>, Option<NullBuffer>), EvalFallback> {
    eval_primitive_coalesce_slice(args, batch, range, eval_i64_array_slice, eval_i64_array_sel)
}

pub(super) fn eval_i64_coalesce_sel(
    args: &[IntExpr],
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<i64>, Option<NullBuffer>), EvalFallback> {
    eval_primitive_coalesce_sel(args, batch, sel, eval_i64_array_sel)
}

// ---------- Float32 ----------

pub(super) fn eval_f32_case_slice(
    branches: &[(BoolExpr, Float32Expr)],
    else_expr: Option<&Float32Expr>,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<f32>, Option<NullBuffer>), EvalFallback> {
    let sel: Vec<usize> = range.clone().collect();
    eval_primitive_case_sel(branches, else_expr, batch, &sel, eval_f32_array_sel)
}

pub(super) fn eval_f32_case_sel(
    branches: &[(BoolExpr, Float32Expr)],
    else_expr: Option<&Float32Expr>,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<f32>, Option<NullBuffer>), EvalFallback> {
    eval_primitive_case_sel(branches, else_expr, batch, sel, eval_f32_array_sel)
}

pub(super) fn eval_f32_coalesce_slice(
    args: &[Float32Expr],
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<f32>, Option<NullBuffer>), EvalFallback> {
    eval_primitive_coalesce_slice(args, batch, range, eval_f32_array_slice, eval_f32_array_sel)
}

pub(super) fn eval_f32_coalesce_sel(
    args: &[Float32Expr],
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<f32>, Option<NullBuffer>), EvalFallback> {
    eval_primitive_coalesce_sel(args, batch, sel, eval_f32_array_sel)
}

// ---------- Int32 ----------

pub(super) fn eval_i32_case_slice(
    branches: &[(BoolExpr, Int32Expr)],
    else_expr: Option<&Int32Expr>,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<i32>, Option<NullBuffer>), EvalFallback> {
    let sel: Vec<usize> = range.clone().collect();
    eval_primitive_case_sel(branches, else_expr, batch, &sel, eval_i32_array_sel)
}

pub(super) fn eval_i32_case_sel(
    branches: &[(BoolExpr, Int32Expr)],
    else_expr: Option<&Int32Expr>,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<i32>, Option<NullBuffer>), EvalFallback> {
    eval_primitive_case_sel(branches, else_expr, batch, sel, eval_i32_array_sel)
}

pub(super) fn eval_i32_coalesce_slice(
    args: &[Int32Expr],
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<i32>, Option<NullBuffer>), EvalFallback> {
    eval_primitive_coalesce_slice(args, batch, range, eval_i32_array_slice, eval_i32_array_sel)
}

pub(super) fn eval_i32_coalesce_sel(
    args: &[Int32Expr],
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<i32>, Option<NullBuffer>), EvalFallback> {
    eval_primitive_coalesce_sel(args, batch, sel, eval_i32_array_sel)
}

// ---------- Boolean ----------

pub(super) fn eval_bool_case_slice(
    branches: &[(BoolExpr, BoolExpr)],
    else_expr: Option<&BoolExpr>,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<Vec<u8>, EvalFallback> {
    let sel: Vec<usize> = range.clone().collect();
    eval_bool_case_sel(branches, else_expr, batch, &sel)
}

fn eval_vec_case_sel<'a, V: Clone, E>(
    branches: &'a [(BoolExpr, E)],
    else_expr: Option<&'a E>,
    batch: &'a RecordBatch,
    sel: &[usize],
    default_val: V,
    eval_val: impl Fn(&'a E, &'a RecordBatch, &[usize]) -> Result<Vec<V>, EvalFallback>,
) -> Result<Vec<V>, EvalFallback> {
    let mut out = vec![default_val; sel.len()];
    let mut rem_pos: Vec<usize> = (0..sel.len()).collect();
    let mut rem_rows: Vec<usize> = sel.to_vec();
    for (cond, val_expr) in branches {
        if rem_pos.is_empty() {
            break;
        }
        (rem_pos, rem_rows) = run_vec_branch(
            cond, val_expr, batch, &rem_pos, &rem_rows, &eval_val, &mut out,
        )?;
    }
    if !rem_pos.is_empty()
        && let Some(e) = else_expr
    {
        for (&pos, v) in rem_pos.iter().zip(eval_val(e, batch, &rem_rows)?) {
            out[pos] = v;
        }
    }
    Ok(out)
}

fn run_vec_branch<'a, V, E>(
    cond: &BoolExpr,
    val_expr: &'a E,
    batch: &'a RecordBatch,
    rem_pos: &[usize],
    rem_rows: &[usize],
    eval_val: &impl Fn(&'a E, &'a RecordBatch, &[usize]) -> Result<Vec<V>, EvalFallback>,
    out: &mut [V],
) -> Result<(Vec<usize>, Vec<usize>), EvalFallback> {
    let trits = eval_bool_trits_sel(cond, batch, rem_rows)?;
    let (hit_pos, hit_rows, next_pos, next_rows) = partition_trits(rem_pos, rem_rows, &trits);
    if !hit_pos.is_empty() {
        for (&pos, v) in hit_pos.iter().zip(eval_val(val_expr, batch, &hit_rows)?) {
            out[pos] = v;
        }
    }
    Ok((next_pos, next_rows))
}

pub(super) fn eval_bool_case_sel(
    branches: &[(BoolExpr, BoolExpr)],
    else_expr: Option<&BoolExpr>,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<Vec<u8>, EvalFallback> {
    eval_vec_case_sel(branches, else_expr, batch, sel, 2_u8, eval_bool_trits_sel)
}

pub(super) fn eval_bool_coalesce_slice(
    args: &[BoolExpr],
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<Vec<u8>, EvalFallback> {
    let mut out = eval_bool_trits(&args[0], batch, range)?;
    let mut rem_pos = Vec::new();
    let mut rem_rows = Vec::new();
    for (i, &t) in out.iter().enumerate() {
        if t == 2 {
            rem_pos.push(i);
            rem_rows.push(range.start + i);
        }
    }
    finish_bool_coalesce(&args[1..], batch, &mut out, rem_pos, rem_rows)?;
    Ok(out)
}

pub(super) fn eval_bool_coalesce_sel(
    args: &[BoolExpr],
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<Vec<u8>, EvalFallback> {
    let mut out = eval_bool_trits_sel(&args[0], batch, sel)?;
    let mut rem_pos = Vec::new();
    let mut rem_rows = Vec::new();
    for (i, &t) in out.iter().enumerate() {
        if t == 2 {
            rem_pos.push(i);
            rem_rows.push(sel[i]);
        }
    }
    finish_bool_coalesce(&args[1..], batch, &mut out, rem_pos, rem_rows)?;
    Ok(out)
}

fn finish_bool_coalesce(
    rest: &[BoolExpr],
    batch: &RecordBatch,
    out: &mut [u8],
    mut rem_pos: Vec<usize>,
    mut rem_rows: Vec<usize>,
) -> Result<(), EvalFallback> {
    for arg in rest {
        if rem_pos.is_empty() {
            break;
        }
        let vals = eval_bool_trits_sel(arg, batch, &rem_rows)?;
        let mut next_pos = Vec::new();
        let mut next_rows = Vec::new();
        for ((&pos, &row), v) in rem_pos.iter().zip(&rem_rows).zip(vals) {
            if v == 2 {
                next_pos.push(pos);
                next_rows.push(row);
            } else {
                out[pos] = v;
            }
        }
        rem_pos = next_pos;
        rem_rows = next_rows;
    }
    Ok(())
}

// ---------- Utf8 (zero-alloc borrowed &str) ----------

pub(super) fn eval_utf8_case_slice<'a>(
    branches: &'a [(BoolExpr, Utf8Expr)],
    else_expr: Option<&'a Utf8Expr>,
    batch: &'a RecordBatch,
    range: &Range<usize>,
) -> Result<Vec<Option<&'a str>>, EvalFallback> {
    let sel: Vec<usize> = range.clone().collect();
    eval_utf8_case_sel(branches, else_expr, batch, &sel)
}

pub(super) fn eval_utf8_case_sel<'a>(
    branches: &'a [(BoolExpr, Utf8Expr)],
    else_expr: Option<&'a Utf8Expr>,
    batch: &'a RecordBatch,
    sel: &[usize],
) -> Result<Vec<Option<&'a str>>, EvalFallback> {
    eval_vec_case_sel(branches, else_expr, batch, sel, None, eval_utf8_vec_sel)
}

pub(super) fn eval_utf8_coalesce_slice<'a>(
    args: &'a [Utf8Expr],
    batch: &'a RecordBatch,
    range: &Range<usize>,
) -> Result<Vec<Option<&'a str>>, EvalFallback> {
    let mut out = eval_utf8_vec_slice(&args[0], batch, range)?;
    let mut rem_pos = Vec::new();
    let mut rem_rows = Vec::new();
    for (i, v) in out.iter().enumerate() {
        if v.is_none() {
            rem_pos.push(i);
            rem_rows.push(range.start + i);
        }
    }
    finish_utf8_coalesce(&args[1..], batch, &mut out, rem_pos, rem_rows)?;
    Ok(out)
}

pub(super) fn eval_utf8_coalesce_sel<'a>(
    args: &'a [Utf8Expr],
    batch: &'a RecordBatch,
    sel: &[usize],
) -> Result<Vec<Option<&'a str>>, EvalFallback> {
    let mut out = eval_utf8_vec_sel(&args[0], batch, sel)?;
    let mut rem_pos = Vec::new();
    let mut rem_rows = Vec::new();
    for (i, v) in out.iter().enumerate() {
        if v.is_none() {
            rem_pos.push(i);
            rem_rows.push(sel[i]);
        }
    }
    finish_utf8_coalesce(&args[1..], batch, &mut out, rem_pos, rem_rows)?;
    Ok(out)
}

fn finish_utf8_coalesce<'a>(
    rest: &'a [Utf8Expr],
    batch: &'a RecordBatch,
    out: &mut [Option<&'a str>],
    mut rem_pos: Vec<usize>,
    mut rem_rows: Vec<usize>,
) -> Result<(), EvalFallback> {
    for arg in rest {
        if rem_pos.is_empty() {
            break;
        }
        let vals = eval_utf8_vec_sel(arg, batch, &rem_rows)?;
        let mut next_pos = Vec::new();
        let mut next_rows = Vec::new();
        for ((&pos, &row), v) in rem_pos.iter().zip(&rem_rows).zip(vals) {
            if v.is_some() {
                out[pos] = v;
            } else {
                next_pos.push(pos);
                next_rows.push(row);
            }
        }
        rem_pos = next_pos;
        rem_rows = next_rows;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::array::{ArrayRef, Float64Array};

    use super::{BoolExpr, CmpOp, FloatExpr, RecordBatch, try_fused_f64_special_case};

    #[test]
    fn shared_nan_guard_uses_the_all_null_column_only_for_null_results() {
        let batch = RecordBatch::try_from_iter([
            (
                "x",
                Arc::new(Float64Array::from(vec![1.0, f64::NAN, -0.0])) as ArrayRef,
            ),
            ("missing", Arc::new(Float64Array::new_null(3))),
        ])
        .unwrap();
        let cond = BoolExpr::IsNan(Box::new(FloatExpr::Col(0)));
        let apply = |index| {
            try_fused_f64_special_case(
                &[(cond.clone(), FloatExpr::Col(index))],
                Some(&FloatExpr::Col(0)),
                &batch,
                &(1..3),
            )
        };
        let (values, nulls) = apply(1).expect("fused NaN guard");
        let valid = nulls.unwrap();
        assert!(valid.is_null(0) && valid.is_valid(1));
        assert_eq!(values[1].to_bits(), (-0.0_f64).to_bits());
        assert!(apply(0).is_none());
    }

    #[test]
    fn shared_extremum_columns_preserve_total_order_and_left_ties() {
        let batch = RecordBatch::try_from_iter([
            (
                "x",
                Arc::new(Float64Array::from(vec![9.0, -0.0, f64::NAN, 3.0])) as ArrayRef,
            ),
            ("y", Arc::new(Float64Array::from(vec![8.0, 0.0, 1.0, 5.0]))),
        ])
        .unwrap();
        for (op, expected) in [
            (CmpOp::GtEq, [-0.0, f64::NAN, 5.0]),
            (CmpOp::LtEq, [-0.0, 1.0, 3.0]),
        ] {
            let cond = BoolExpr::CmpFloat {
                op,
                left: Box::new(FloatExpr::Col(0)),
                right: Box::new(FloatExpr::Col(1)),
            };
            let branches = [(cond, FloatExpr::Col(0))];
            let apply = |first| {
                let other = FloatExpr::Coalesce(vec![FloatExpr::Col(first), FloatExpr::Col(0)]);
                try_fused_f64_special_case(&branches, Some(&other), &batch, &(1..4))
            };
            let (values, nulls) = apply(1).expect("fused extrema over shared columns");
            assert!(nulls.is_none());
            assert!(
                values
                    .into_iter()
                    .map(f64::to_bits)
                    .eq(expected.map(f64::to_bits))
            );
            assert!(apply(0).is_none());
        }
    }
}
