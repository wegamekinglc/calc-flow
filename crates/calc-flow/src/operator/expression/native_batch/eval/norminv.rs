//! Exact Acklam standard normal quantile (`row.norminv`) matcher and fused
//! single-pass evaluator preserving bit-for-bit IEEE-754 parity with SQL AST.

use std::ops::Range;

use datafusion::arrow::{
    array::BooleanBufferBuilder, buffer::NullBuffer, record_batch::RecordBatch,
};

use super::{
    BinArith, BoolExpr, CmpOp, EvalFallback, FloatExpr, eval_f64_array_sel, eval_f64_array_slice,
};

const P_LOW: f64 = 0.02425;
const P_HIGH: f64 = 0.97575;

const TAIL_NUM: [f64; 6] = [
    -0.007_784_894_002_430_293,
    -0.322_396_458_041_136_5,
    -2.400_758_277_161_838,
    -2.549_732_539_343_734,
    4.374_664_141_464_968,
    2.938_163_982_698_783,
];

const TAIL_DEN: [f64; 4] = [
    0.007_784_695_709_041_462,
    0.322_467_129_070_039_8,
    2.445_134_137_142_996,
    3.754_408_661_907_416,
];

const MID_NUM: [f64; 6] = [
    -39.696_830_286_653_76,
    220.946_098_424_520_5,
    -275.928_510_446_968_7,
    138.357_751_867_269,
    -30.664_798_066_147_16,
    2.506_628_277_459_239,
];

const MID_DEN: [f64; 5] = [
    -54.476_098_798_224_06,
    161.585_836_858_040_9,
    -155.698_979_859_886_6,
    66.801_311_887_719_72,
    -13.280_681_552_885_72,
];

#[inline]
fn horner6(x: f64, c: [f64; 6]) -> f64 {
    ((((c[0] * x + c[1]) * x + c[2]) * x + c[3]) * x + c[4]) * x + c[5]
}

#[inline]
fn horner5(x: f64, c: [f64; 5]) -> f64 {
    (((c[0] * x + c[1]) * x + c[2]) * x + c[3]) * x + c[4]
}

#[inline]
fn horner4(x: f64, c: [f64; 4]) -> f64 {
    ((c[0] * x + c[1]) * x + c[2]) * x + c[3]
}

#[inline]
fn acklam_scalar(p: f64) -> Option<f64> {
    // Match exact DataFusion totalOrder: NaN compares > 1.0, so (p > 0.0) && (p < 1.0)
    // is false for NaN, <= 0.0, and >= 1.0.
    if !(p > 0.0 && p < 1.0) {
        return None;
    }
    let val = if p < P_LOW {
        let t = (-2.0 * p.ln()).sqrt();
        horner6(t, TAIL_NUM) / (horner4(t, TAIL_DEN) * t + 1.0)
    } else if p > P_HIGH {
        let t = (-2.0 * (1.0 - p).ln()).sqrt();
        -(horner6(t, TAIL_NUM) / (horner4(t, TAIL_DEN) * t + 1.0))
    } else {
        let q = p - 0.5;
        let r = q * q;
        horner6(r, MID_NUM) * q / (horner5(r, MID_DEN) * r + 1.0)
    };
    Some(val)
}

#[inline]
fn eval_norminv_masked(probs: &[f64], mask: &NullBuffer) -> (Vec<f64>, Option<NullBuffer>) {
    let n = probs.len();
    let mut out = vec![0.0_f64; n];
    let mut any_null = false;
    let mut valid = BooleanBufferBuilder::new(n);
    for i in 0..n {
        if mask.is_valid(i)
            && let Some(v) = acklam_scalar(probs[i])
        {
            out[i] = v;
            valid.append(true);
        } else {
            any_null = true;
            valid.append(false);
        }
    }
    (out, any_null.then(|| NullBuffer::new(valid.finish())))
}

#[inline]
fn eval_norminv_values(
    probs: &[f64],
    in_nulls: Option<&NullBuffer>,
) -> (Vec<f64>, Option<NullBuffer>) {
    if let Some(mask) = in_nulls {
        return eval_norminv_masked(probs, mask);
    }
    let n = probs.len();
    let mut out = vec![0.0_f64; n];
    let mut any_null = false;
    for (dst, &p) in out.iter_mut().zip(probs) {
        if let Some(v) = acklam_scalar(p) {
            *dst = v;
        } else {
            any_null = true;
        }
    }
    let nulls = any_null.then(|| {
        let mut valid = BooleanBufferBuilder::new(n);
        for &p in probs {
            valid.append(p > 0.0 && p < 1.0);
        }
        NullBuffer::new(valid.finish())
    });
    (out, nulls)
}

pub(super) fn eval_norminv_slice(
    arg: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<(Vec<f64>, Option<NullBuffer>), EvalFallback> {
    let (probs, nulls) = eval_f64_array_slice(arg, batch, range)?;
    Ok(eval_norminv_values(&probs, nulls.as_ref()))
}

pub(super) fn eval_norminv_sel(
    arg: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<(Vec<f64>, Option<NullBuffer>), EvalFallback> {
    let (probs, nulls) = eval_f64_array_sel(arg, batch, sel)?;
    Ok(eval_norminv_values(&probs, nulls.as_ref()))
}

// ---------- Exact Structural Matcher for row.norminv() ----------

fn f64_lit_eq(expr: &FloatExpr, expected: f64) -> bool {
    match expr {
        FloatExpr::Lit(v) => v.to_bits() == expected.to_bits(),
        FloatExpr::Neg(inner) => {
            matches!(inner.as_ref(), FloatExpr::Lit(v) if (-*v).to_bits() == expected.to_bits())
        }
        _ => false,
    }
}

fn float_leaf_eq(a: &FloatExpr, b: &FloatExpr) -> bool {
    match (a, b) {
        (FloatExpr::Col(x), FloatExpr::Col(y))
        | (FloatExpr::CastInt(x), FloatExpr::CastInt(y))
        | (FloatExpr::CastInt32(x), FloatExpr::CastInt32(y))
        | (FloatExpr::CastUInt64(x), FloatExpr::CastUInt64(y))
        | (FloatExpr::CastUInt32(x), FloatExpr::CastUInt32(y))
        | (FloatExpr::CastFloat32(x), FloatExpr::CastFloat32(y)) => x == y,
        (FloatExpr::Lit(x), FloatExpr::Lit(y)) => x.to_bits() == y.to_bits(),
        (FloatExpr::Neg(x), FloatExpr::Neg(y))
        | (FloatExpr::Abs(x), FloatExpr::Abs(y))
        | (FloatExpr::Sqrt(x), FloatExpr::Sqrt(y))
        | (FloatExpr::GuardedSqrt(x), FloatExpr::GuardedSqrt(y))
        | (FloatExpr::Ln(x), FloatExpr::Ln(y))
        | (FloatExpr::Exp(x), FloatExpr::Exp(y)) => float_leaf_eq(x, y),
        (
            FloatExpr::Binary {
                op: oa,
                left: la,
                right: ra,
            },
            FloatExpr::Binary {
                op: ob,
                left: lb,
                right: rb,
            },
        ) => oa == ob && float_leaf_eq(la, lb) && float_leaf_eq(ra, rb),
        _ => false,
    }
}

fn match_horner(expr: &FloatExpr, var: &FloatExpr, coeffs: &[f64]) -> bool {
    let Some((&last, rest)) = coeffs.split_last() else {
        return false;
    };
    if rest.is_empty() {
        return f64_lit_eq(expr, last);
    }
    let FloatExpr::Binary {
        op: BinArith::Add,
        left,
        right,
    } = expr
    else {
        return false;
    };
    if !f64_lit_eq(right, last) {
        return false;
    }
    let FloatExpr::Binary {
        op: BinArith::Mul,
        left: inner,
        right: x,
    } = left.as_ref()
    else {
        return false;
    };
    float_leaf_eq(x, var) && match_horner(inner, var, rest)
}

fn match_tail_var(expr: &FloatExpr, inner_arg: &FloatExpr) -> bool {
    let (FloatExpr::Sqrt(inner) | FloatExpr::GuardedSqrt(inner)) = expr else {
        return false;
    };
    let FloatExpr::Binary {
        op: BinArith::Mul,
        left,
        right,
    } = inner.as_ref()
    else {
        return false;
    };
    match (left.as_ref(), right.as_ref()) {
        (c, FloatExpr::Ln(ln_arg)) | (FloatExpr::Ln(ln_arg), c) => {
            f64_lit_eq(c, -2.0) && float_leaf_eq(ln_arg, inner_arg)
        }
        _ => false,
    }
}

fn match_tail_ratio_parts(num: &FloatExpr, den: &FloatExpr, inner_arg: &FloatExpr) -> bool {
    let FloatExpr::Binary {
        op: BinArith::Add,
        left: den_mul,
        right: den_one,
    } = den
    else {
        return false;
    };
    if !f64_lit_eq(den_one, 1.0) {
        return false;
    }
    let FloatExpr::Binary {
        op: BinArith::Mul,
        left: den_poly,
        right: tail_var,
    } = den_mul.as_ref()
    else {
        return false;
    };
    match_tail_var(tail_var, inner_arg)
        && match_horner(num, tail_var, &TAIL_NUM)
        && match_horner(den_poly, tail_var, &TAIL_DEN)
}

fn match_tail_ratio(expr: &FloatExpr, inner_arg: &FloatExpr) -> bool {
    let FloatExpr::Binary {
        op: BinArith::Div,
        left: num,
        right: den,
    } = expr
    else {
        return false;
    };
    match_tail_ratio_parts(num, den, inner_arg)
}

fn match_neg_tail_ratio(expr: &FloatExpr, inner_arg: &FloatExpr) -> bool {
    match expr {
        FloatExpr::Neg(inner) => match_tail_ratio(inner, inner_arg),
        FloatExpr::Binary {
            op: BinArith::Div,
            left: num,
            right: den,
        } => {
            matches!(num.as_ref(), FloatExpr::Neg(pos_num) if match_tail_ratio_parts(pos_num, den, inner_arg))
        }
        _ => false,
    }
}

fn match_mul_pair(expr: &FloatExpr) -> Option<(&FloatExpr, &FloatExpr)> {
    let FloatExpr::Binary {
        op: BinArith::Mul,
        left,
        right,
    } = expr
    else {
        return None;
    };
    Some((left, right))
}

fn match_middle_den(den_add: &FloatExpr, r_expected: &FloatExpr) -> bool {
    let FloatExpr::Binary {
        op: BinArith::Add,
        left: den_mul,
        right: den_one,
    } = den_add
    else {
        return false;
    };
    let Some((den_poly, r_node)) = match_mul_pair(den_mul) else {
        return false;
    };
    f64_lit_eq(den_one, 1.0)
        && float_leaf_eq(r_node, r_expected)
        && match_horner(den_poly, r_expected, &MID_DEN)
}

fn match_middle_ratio(expr: &FloatExpr, prob: &FloatExpr) -> bool {
    let q_expected = FloatExpr::Binary {
        op: BinArith::Sub,
        left: Box::new(prob.clone()),
        right: Box::new(FloatExpr::Lit(0.5)),
    };
    let r_expected = FloatExpr::Binary {
        op: BinArith::Mul,
        left: Box::new(q_expected.clone()),
        right: Box::new(q_expected.clone()),
    };
    let FloatExpr::Binary {
        op: BinArith::Div,
        left: num_mul,
        right: den_add,
    } = expr
    else {
        return false;
    };
    let Some((num_poly, q_node)) = match_mul_pair(num_mul) else {
        return false;
    };
    float_leaf_eq(q_node, &q_expected)
        && match_horner(num_poly, &r_expected, &MID_NUM)
        && match_middle_den(den_add, &r_expected)
}

fn match_cmp_lit(cond: &BoolExpr, op: CmpOp, prob: &FloatExpr, lit: f64) -> bool {
    matches!(
        cond,
        BoolExpr::CmpFloat { op: c_op, left, right }
            if *c_op == op && float_leaf_eq(left, prob) && f64_lit_eq(right, lit)
    )
}

fn extract_open_unit_prob(cond: &BoolExpr) -> Option<&FloatExpr> {
    let BoolExpr::And(lhs, rhs) = cond else {
        return None;
    };
    let BoolExpr::CmpFloat {
        op: CmpOp::Gt,
        left: p1,
        right: zero,
    } = lhs.as_ref()
    else {
        return None;
    };
    if !f64_lit_eq(zero, 0.0) || !match_cmp_lit(rhs, CmpOp::Lt, p1, 1.0) {
        return None;
    }
    Some(p1)
}

fn extract_single_case(expr: &FloatExpr) -> Option<(&BoolExpr, &FloatExpr, &FloatExpr)> {
    let FloatExpr::Case {
        branches,
        else_expr: Some(else_expr),
    } = expr
    else {
        return None;
    };
    let [(cond, then_expr)] = branches.as_slice() else {
        return None;
    };
    Some((cond, then_expr, else_expr))
}

fn match_upper_and_middle(expr: &FloatExpr, prob: &FloatExpr) -> bool {
    let Some((hi_cond, hi_then, mid_expr)) = extract_single_case(expr) else {
        return false;
    };
    let one_minus_p = FloatExpr::Binary {
        op: BinArith::Sub,
        left: Box::new(FloatExpr::Lit(1.0)),
        right: Box::new(prob.clone()),
    };
    match_cmp_lit(hi_cond, CmpOp::Gt, prob, P_HIGH)
        && match_neg_tail_ratio(hi_then, &one_minus_p)
        && match_middle_ratio(mid_expr, prob)
}

/// Recognizes the exact Acklam rational quantile `CASE WHEN` tree lowered by
/// `calc_flow.symbolic.row.norminv(x)` and collapses it to `FloatExpr::NormInv`.
pub(in crate::operator::expression::native_batch) fn try_match_norminv(
    branches: &[(BoolExpr, FloatExpr)],
    else_expr: Option<&FloatExpr>,
) -> Option<FloatExpr> {
    let [(outer_cond, outer_then)] = branches else {
        return None;
    };
    if !matches!(else_expr, None | Some(FloatExpr::Null)) {
        return None;
    }
    let prob = extract_open_unit_prob(outer_cond)?;
    let (low_cond, low_then, low_else) = extract_single_case(outer_then)?;
    if !match_cmp_lit(low_cond, CmpOp::Lt, prob, P_LOW)
        || !match_tail_ratio(low_then, prob)
        || !match_upper_and_middle(low_else, prob)
    {
        return None;
    }
    Some(FloatExpr::NormInv(Box::new(prob.clone())))
}
