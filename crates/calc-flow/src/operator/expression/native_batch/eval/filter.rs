//! Zero-copy predicate evaluation, selection-index materialization, and
//! direct pass-through column gather for filtered row-local expressions.

use std::{ops::Range, sync::Arc};

use ahash::AHashSet;
use datafusion::arrow::{
    array::{
        Array, ArrayRef, BooleanArray, BooleanBufferBuilder, Float32Array, Float64Array,
        Int32Array, Int64Array, StringArray, StringBuilder, UInt64Array,
    },
    buffer::{NullBuffer, ScalarBuffer},
    compute::filter as arrow_filter,
    record_batch::RecordBatch,
};

use crate::batch::{chunk_nulls, has_indirect_validity};

use super::{
    BoolExpr, CmpOp, EvalFallback, Float32Expr, FloatExpr, InListKind, Int32Expr, IntExpr,
    NullCheckTarget, Utf8Expr,
    case_coalesce::{
        eval_bool_case_sel, eval_bool_case_slice, eval_bool_coalesce_sel, eval_bool_coalesce_slice,
    },
    eval_f64_array_sel, eval_f64_array_slice, eval_i64_array_sel, eval_i64_array_slice, f64_col,
    i64_col,
    typed::{
        bool_col, eval_f32_array_sel, eval_f32_array_slice, eval_i32_array_sel,
        eval_i32_array_slice, eval_utf8_vec_sel, eval_utf8_vec_slice, f32_col, i32_col, utf8_col,
    },
    union_nulls,
};

/// Selected row indices within one `RecordBatch` chunk, with lazy `BooleanArray`
/// construction only when a pass-through column falls back to Arrow `filter`.
pub(crate) struct FilterSelection {
    pub(crate) indices: Vec<usize>,
    range: Range<usize>,
    mask: Option<BooleanArray>,
}

impl FilterSelection {
    pub(crate) fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    fn boolean_mask(&mut self) -> &BooleanArray {
        let range = &self.range;
        let indices = &self.indices;
        self.mask.get_or_insert_with(|| {
            let mut flags = vec![false; range.len()];
            for &idx in indices {
                flags[idx - range.start] = true;
            }
            let mut builder = BooleanBufferBuilder::new(range.len());
            for keep in flags {
                builder.append(keep);
            }
            BooleanArray::new(builder.finish(), None)
        })
    }
}

/// Normalizes `-0.0` to `+0.0` bit-pattern, matching `DataFusion` `normalize_float`.
#[inline]
pub(super) const fn normalize_f64_bits(value: f64) -> u64 {
    let raw = value.to_bits();
    if (raw << 1) == 0 { 0 } else { raw }
}

/// Normalizes `-0.0_f32` to `+0.0_f32` bit-pattern, matching `DataFusion` `normalize_float`.
#[inline]
pub(super) const fn normalize_f32_bits(value: f32) -> u32 {
    let raw = value.to_bits();
    if (raw << 1) == 0 { 0 } else { raw }
}

#[inline]
const fn normalized_key_f64(value: f64) -> i64 {
    let bits = normalize_f64_bits(value).cast_signed();
    bits ^ ((bits >> 63).cast_unsigned() >> 1).cast_signed()
}

#[inline]
const fn normalized_key_f32(value: f32) -> i32 {
    let bits = normalize_f32_bits(value).cast_signed();
    bits ^ ((bits >> 31).cast_unsigned() >> 1).cast_signed()
}

/// Exact `DataFusion` float comparison: normalizes `-0.0` to `+0.0`, then applies IEEE-754 `totalOrder`.
#[inline]
pub(in crate::operator::expression::native_batch) fn cmp_f64_total(
    op: CmpOp,
    a: f64,
    b: f64,
) -> bool {
    cmp_ord(op, normalized_key_f64(a), normalized_key_f64(b))
}

#[inline]
fn cmp_f32_total(op: CmpOp, a: f32, b: f32) -> bool {
    cmp_ord(op, normalized_key_f32(a), normalized_key_f32(b))
}

#[inline]
fn cmp_ord<T: Ord + Copy>(op: CmpOp, a: T, b: T) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::NotEq => a != b,
        CmpOp::Lt => a < b,
        CmpOp::LtEq => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::GtEq => a >= b,
    }
}

#[inline]
const fn trit_and(a: u8, b: u8) -> u8 {
    if a == 0 || b == 0 {
        0
    } else if a == 1 && b == 1 {
        1
    } else {
        2
    }
}

#[inline]
const fn trit_or(a: u8, b: u8) -> u8 {
    if a == 1 || b == 1 {
        1
    } else if a == 0 && b == 0 {
        0
    } else {
        2
    }
}

/// Evaluates `pred` over `batch[range]` into a `FilterSelection` using
/// zero-copy column borrows and a fused non-null fast path for N-way conjunctions.
pub(crate) fn eval_filter_selection(
    pred: &BoolExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<FilterSelection, EvalFallback> {
    if let Some(indices) = try_direct_selection(pred, batch, range) {
        return Ok(FilterSelection {
            indices,
            range: range.clone(),
            mask: None,
        });
    }
    let trits = eval_bool_trits(pred, batch, range)?;
    let mut indices = Vec::with_capacity(trits.len());
    for (i, &t) in trits.iter().enumerate() {
        if t == 1 {
            indices.push(range.start + i);
        }
    }
    Ok(FilterSelection {
        indices,
        range: range.clone(),
        mask: None,
    })
}

enum LeafPred<'a> {
    F64Lit(CmpOp, &'a [f64], f64),
    F32Lit(CmpOp, &'a [f32], f32),
    I64Lit(CmpOp, &'a [i64], i64),
    I32Lit(CmpOp, &'a [i32], i32),
    IsNotNull(Option<&'a NullBuffer>, Range<usize>),
    Utf8In(&'a StringArray, Range<usize>, &'a [String], bool),
}

fn fill_leaf_flags(leaf: &LeafPred<'_>, out: &mut [u8]) {
    match leaf {
        LeafPred::F64Lit(op, vals, lit) => out
            .iter_mut()
            .zip(*vals)
            .for_each(|(o, &v)| *o = u8::from(cmp_f64_total(*op, v, *lit))),
        LeafPred::F32Lit(op, vals, lit) => out
            .iter_mut()
            .zip(*vals)
            .for_each(|(o, &v)| *o = u8::from(cmp_f32_total(*op, v, *lit))),
        LeafPred::I64Lit(op, vals, lit) => out
            .iter_mut()
            .zip(*vals)
            .for_each(|(o, &v)| *o = u8::from(cmp_ord(*op, v, *lit))),
        LeafPred::I32Lit(op, vals, lit) => out
            .iter_mut()
            .zip(*vals)
            .for_each(|(o, &v)| *o = u8::from(cmp_ord(*op, v, *lit))),
        LeafPred::IsNotNull(nulls, range) => fill_is_not_null(*nulls, range, out),
        LeafPred::Utf8In(arr, range, values, negated) => {
            fill_utf8_in(arr, range, values, *negated, out);
        }
    }
}

fn and_leaf_flags(leaf: &LeafPred<'_>, out: &mut [u8]) {
    match leaf {
        LeafPred::F64Lit(op, vals, lit) => out
            .iter_mut()
            .zip(*vals)
            .for_each(|(o, &v)| *o &= u8::from(cmp_f64_total(*op, v, *lit))),
        LeafPred::F32Lit(op, vals, lit) => out
            .iter_mut()
            .zip(*vals)
            .for_each(|(o, &v)| *o &= u8::from(cmp_f32_total(*op, v, *lit))),
        LeafPred::I64Lit(op, vals, lit) => out
            .iter_mut()
            .zip(*vals)
            .for_each(|(o, &v)| *o &= u8::from(cmp_ord(*op, v, *lit))),
        LeafPred::I32Lit(op, vals, lit) => out
            .iter_mut()
            .zip(*vals)
            .for_each(|(o, &v)| *o &= u8::from(cmp_ord(*op, v, *lit))),
        LeafPred::IsNotNull(nulls, range) => and_is_not_null(*nulls, range, out),
        LeafPred::Utf8In(arr, range, values, negated) => {
            and_utf8_in(arr, range, values, *negated, out);
        }
    }
}

fn fill_is_not_null(nulls: Option<&NullBuffer>, range: &Range<usize>, out: &mut [u8]) {
    match nulls {
        None => out.fill(1),
        Some(mask) => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = u8::from(mask.is_valid(range.start + i));
            }
        }
    }
}

fn and_is_not_null(nulls: Option<&NullBuffer>, range: &Range<usize>, out: &mut [u8]) {
    if let Some(mask) = nulls {
        for (i, o) in out.iter_mut().enumerate() {
            *o &= u8::from(mask.is_valid(range.start + i));
        }
    }
}

const UTF8_IN_HASH_MIN_ITEMS: usize = 6;

fn build_utf8_set(values: &[String]) -> AHashSet<&str> {
    let mut set = AHashSet::with_capacity(values.len());
    for value in values {
        set.insert(value.as_str());
    }
    set
}

fn fill_utf8_in(
    arr: &StringArray,
    range: &Range<usize>,
    values: &[String],
    negated: bool,
    out: &mut [u8],
) {
    if values.len() >= UTF8_IN_HASH_MIN_ITEMS {
        let set = build_utf8_set(values);
        for (i, o) in out.iter_mut().enumerate() {
            let hit = set.contains(arr.value(range.start + i));
            *o = u8::from(hit ^ negated);
        }
        return;
    }
    for (i, o) in out.iter_mut().enumerate() {
        let s = arr.value(range.start + i);
        let hit = values.iter().any(|v| v.as_str() == s);
        *o = u8::from(hit ^ negated);
    }
}

fn and_utf8_in(
    arr: &StringArray,
    range: &Range<usize>,
    values: &[String],
    negated: bool,
    out: &mut [u8],
) {
    if values.len() >= UTF8_IN_HASH_MIN_ITEMS {
        let set = build_utf8_set(values);
        for (i, o) in out.iter_mut().enumerate() {
            if *o != 0 {
                let hit = set.contains(arr.value(range.start + i));
                *o = u8::from(hit ^ negated);
            }
        }
        return;
    }
    for (i, o) in out.iter_mut().enumerate() {
        if *o != 0 {
            let s = arr.value(range.start + i);
            let hit = values.iter().any(|v| v.as_str() == s);
            *o = u8::from(hit ^ negated);
        }
    }
}

fn collect_flags_indices(flags: &[u8], start: usize) -> Vec<usize> {
    let mut sel = Vec::with_capacity(flags.len());
    for (i, &keep) in flags.iter().enumerate() {
        if keep != 0 {
            sel.push(start + i);
        }
    }
    sel
}

fn match_non_null_int_cmp<'a>(
    expr: &'a BoolExpr,
    batch: &'a RecordBatch,
    range: &Range<usize>,
) -> Option<LeafPred<'a>> {
    match expr {
        BoolExpr::CmpInt { op, left, right } => {
            let (IntExpr::Col(idx), IntExpr::Lit(lit)) = (left.as_ref(), right.as_ref()) else {
                return None;
            };
            (batch.column(*idx).null_count() == 0)
                .then(|| LeafPred::I64Lit(*op, &i64_col(batch, *idx).values()[range.clone()], *lit))
        }
        BoolExpr::CmpI32 { op, left, right } => {
            let (Int32Expr::Col(idx), Int32Expr::Lit(lit)) = (left.as_ref(), right.as_ref()) else {
                return None;
            };
            (batch.column(*idx).null_count() == 0)
                .then(|| LeafPred::I32Lit(*op, &i32_col(batch, *idx).values()[range.clone()], *lit))
        }
        _ => None,
    }
}

fn match_non_null_cmp<'a>(
    expr: &'a BoolExpr,
    batch: &'a RecordBatch,
    range: &Range<usize>,
) -> Option<LeafPred<'a>> {
    match expr {
        BoolExpr::CmpFloat { op, left, right } => {
            let (FloatExpr::Col(idx), FloatExpr::Lit(lit)) = (left.as_ref(), right.as_ref()) else {
                return None;
            };
            (batch.column(*idx).null_count() == 0)
                .then(|| LeafPred::F64Lit(*op, &f64_col(batch, *idx).values()[range.clone()], *lit))
        }
        BoolExpr::CmpF32 { op, left, right } => {
            let (Float32Expr::Col(idx), Float32Expr::Lit(lit)) = (left.as_ref(), right.as_ref())
            else {
                return None;
            };
            (batch.column(*idx).null_count() == 0)
                .then(|| LeafPred::F32Lit(*op, &f32_col(batch, *idx).values()[range.clone()], *lit))
        }
        other => match_non_null_int_cmp(other, batch, range),
    }
}

fn match_non_null_leaf<'a>(
    expr: &'a BoolExpr,
    batch: &'a RecordBatch,
    range: &Range<usize>,
) -> Option<LeafPred<'a>> {
    if let Some(cmp) = match_non_null_cmp(expr, batch, range) {
        return Some(cmp);
    }
    match expr {
        BoolExpr::IsNull {
            target: NullCheckTarget::Col(idx),
            negated: true,
        } if !has_indirect_validity(batch.column(*idx).as_ref()) => Some(LeafPred::IsNotNull(
            batch.column(*idx).nulls(),
            range.clone(),
        )),
        BoolExpr::InList {
            list:
                InListKind::Utf8 {
                    expr: target,
                    values,
                    has_null: false,
                },
            negated,
        } => {
            let Utf8Expr::Col(idx) = target.as_ref() else {
                return None;
            };
            (batch.column(*idx).null_count() == 0)
                .then(|| LeafPred::Utf8In(utf8_col(batch, *idx), range.clone(), values, *negated))
        }
        _ => None,
    }
}

fn collect_conjunction<'a>(expr: &'a BoolExpr, out: &mut Vec<&'a BoolExpr>) {
    if let BoolExpr::And(lhs, rhs) = expr {
        collect_conjunction(lhs, out);
        collect_conjunction(rhs, out);
    } else {
        out.push(expr);
    }
}

fn try_direct_selection(
    pred: &BoolExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<Vec<usize>> {
    let mut terms = Vec::new();
    collect_conjunction(pred, &mut terms);
    let mut leaves = Vec::with_capacity(terms.len());
    for term in terms {
        leaves.push(match_non_null_leaf(term, batch, range)?);
    }
    // Evaluate cheap numeric / null-bitmap leaves before string IN comparisons.
    leaves.sort_by_key(|leaf| usize::from(matches!(leaf, LeafPred::Utf8In(..))));
    let mut flags = vec![0_u8; range.len()];
    fill_leaf_flags(&leaves[0], &mut flags);
    for leaf in &leaves[1..] {
        and_leaf_flags(leaf, &mut flags);
    }
    Some(collect_flags_indices(&flags, range.start))
}

fn combine_trits(mut a: Vec<u8>, b: &[u8], f: fn(u8, u8) -> u8) -> Vec<u8> {
    for (av, &bv) in a.iter_mut().zip(b) {
        *av = f(*av, bv);
    }
    a
}

fn negate_trits(mut v: Vec<u8>) -> Vec<u8> {
    for x in &mut v {
        if *x != 2 {
            *x ^= 1;
        }
    }
    v
}

// ---------- Range-based 3-valued Bool evaluation ----------

fn eval_isnan_trits(vals: &[f64], nulls: Option<&NullBuffer>) -> Vec<u8> {
    if let Some(mask) = nulls {
        return vals
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if mask.is_valid(i) {
                    u8::from(v.is_nan())
                } else {
                    2
                }
            })
            .collect();
    }
    vals.iter().map(|&v| u8::from(v.is_nan())).collect()
}

fn eval_bool_trits_extra(
    expr: &BoolExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<Vec<u8>, EvalFallback> {
    match expr {
        BoolExpr::IsNull { target, negated } => eval_is_null_slice(target, *negated, batch, range),
        BoolExpr::IsNan(inner) => {
            let (vals, nulls) = eval_f64_array_slice(inner, batch, range)?;
            Ok(eval_isnan_trits(&vals, nulls.as_ref()))
        }
        BoolExpr::InList { list, negated } => eval_in_list_slice(list, *negated, batch, range),
        BoolExpr::Case {
            branches,
            else_expr,
        } => eval_bool_case_slice(branches, else_expr.as_deref(), batch, range),
        BoolExpr::Coalesce(args) => eval_bool_coalesce_slice(args, batch, range),
        other => eval_bool_cmp_slice(other, batch, range),
    }
}

fn eval_bool_trits_bin(
    l: &BoolExpr,
    r: &BoolExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
    combine: fn(u8, u8) -> u8,
) -> Result<Vec<u8>, EvalFallback> {
    let lv = eval_bool_trits(l, batch, range)?;
    let rv = eval_bool_trits(r, batch, range)?;
    Ok(combine_trits(lv, &rv, combine))
}

fn eval_bool_trits_logic(
    expr: &BoolExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<Vec<u8>, EvalFallback> {
    match expr {
        BoolExpr::And(l, r) => eval_bool_trits_bin(l, r, batch, range, trit_and),
        BoolExpr::Or(l, r) => eval_bool_trits_bin(l, r, batch, range, trit_or),
        BoolExpr::Not(inner) => Ok(negate_trits(eval_bool_trits(inner, batch, range)?)),
        other => eval_bool_trits_extra(other, batch, range),
    }
}

pub(super) fn eval_bool_trits(
    expr: &BoolExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<Vec<u8>, EvalFallback> {
    match expr {
        BoolExpr::Col(idx) => Ok(eval_bool_col_slice(bool_col(batch, *idx), range)),
        BoolExpr::Lit(val) => Ok(vec![val.map_or(2, u8::from); range.len()]),
        other => eval_bool_trits_logic(other, batch, range),
    }
}

fn eval_bool_col_slice(arr: &BooleanArray, range: &Range<usize>) -> Vec<u8> {
    range
        .clone()
        .map(|i| {
            if arr.is_valid(i) {
                u8::from(arr.value(i))
            } else {
                2
            }
        })
        .collect()
}

fn eval_bool_cmp_num_slice(
    expr: &BoolExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<Vec<u8>, EvalFallback> {
    match expr {
        BoolExpr::CmpFloat { op, left, right } => {
            let (lv, ln) = eval_f64_array_slice(left, batch, range)?;
            let (rv, rn) = eval_f64_array_slice(right, batch, range)?;
            let nulls = union_nulls(ln.as_ref(), rn.as_ref());
            Ok(cmp_slices(&lv, &rv, nulls.as_ref(), |a, b| {
                cmp_f64_total(*op, a, b)
            }))
        }
        BoolExpr::CmpF32 { op, left, right } => {
            let (lv, ln) = eval_f32_array_slice(left, batch, range)?;
            let (rv, rn) = eval_f32_array_slice(right, batch, range)?;
            let nulls = union_nulls(ln.as_ref(), rn.as_ref());
            Ok(cmp_slices(&lv, &rv, nulls.as_ref(), |a, b| {
                cmp_f32_total(*op, a, b)
            }))
        }
        _ => eval_bool_cmp_int_slice(expr, batch, range),
    }
}

fn eval_bool_cmp_int_slice(
    expr: &BoolExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<Vec<u8>, EvalFallback> {
    match expr {
        BoolExpr::CmpInt { op, left, right } => {
            let (lv, ln) = eval_i64_array_slice(left, batch, range)?;
            let (rv, rn) = eval_i64_array_slice(right, batch, range)?;
            let nulls = union_nulls(ln.as_ref(), rn.as_ref());
            Ok(cmp_slices(&lv, &rv, nulls.as_ref(), |a, b| {
                cmp_ord(*op, a, b)
            }))
        }
        BoolExpr::CmpI32 { op, left, right } => {
            let (lv, ln) = eval_i32_array_slice(left, batch, range)?;
            let (rv, rn) = eval_i32_array_slice(right, batch, range)?;
            let nulls = union_nulls(ln.as_ref(), rn.as_ref());
            Ok(cmp_slices(&lv, &rv, nulls.as_ref(), |a, b| {
                cmp_ord(*op, a, b)
            }))
        }
        _ => Err(EvalFallback),
    }
}

fn eval_bool_cmp_slice(
    expr: &BoolExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<Vec<u8>, EvalFallback> {
    match expr {
        BoolExpr::CmpBool { op, left, right } => {
            let lt = eval_bool_trits(left, batch, range)?;
            let rt = eval_bool_trits(right, batch, range)?;
            Ok(cmp_trit_slices(*op, &lt, &rt))
        }
        BoolExpr::CmpUtf8 { op, left, right } => {
            let lv = eval_utf8_vec_slice(left, batch, range)?;
            let rv = eval_utf8_vec_slice(right, batch, range)?;
            Ok(cmp_opt_slices(*op, &lv, &rv))
        }
        other => eval_bool_cmp_num_slice(other, batch, range),
    }
}

fn cmp_slices<T: Copy>(
    lv: &[T],
    rv: &[T],
    nulls: Option<&NullBuffer>,
    cmp: impl Fn(T, T) -> bool,
) -> Vec<u8> {
    if let Some(mask) = nulls {
        return lv
            .iter()
            .zip(rv)
            .enumerate()
            .map(|(i, (&a, &b))| {
                if mask.is_valid(i) {
                    u8::from(cmp(a, b))
                } else {
                    2
                }
            })
            .collect();
    }
    lv.iter()
        .zip(rv)
        .map(|(&a, &b)| u8::from(cmp(a, b)))
        .collect()
}

fn cmp_trit_slices(op: CmpOp, lt: &[u8], rt: &[u8]) -> Vec<u8> {
    lt.iter()
        .zip(rt)
        .map(|(&a, &b)| {
            if a == 2 || b == 2 {
                2
            } else {
                u8::from(cmp_ord(op, a == 1, b == 1))
            }
        })
        .collect()
}

fn cmp_opt_slices(op: CmpOp, lv: &[Option<String>], rv: &[Option<String>]) -> Vec<u8> {
    lv.iter()
        .zip(rv)
        .map(|(a, b)| match (a, b) {
            (Some(sa), Some(sb)) => u8::from(cmp_ord(op, sa.as_str(), sb.as_str())),
            _ => 2,
        })
        .collect()
}

fn nulls_to_is_null_trits(nulls: Option<&NullBuffer>, len: usize, negated: bool) -> Vec<u8> {
    match nulls {
        None => vec![u8::from(negated); len],
        Some(mask) => (0..len)
            .map(|i| u8::from(mask.is_null(i) ^ negated))
            .collect(),
    }
}

fn eval_is_null_int_slice(
    target: &NullCheckTarget,
    negated: bool,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<Vec<u8>, EvalFallback> {
    let len = range.len();
    let nulls = match target {
        NullCheckTarget::Int(e) => eval_i64_array_slice(e, batch, range)?.1,
        NullCheckTarget::Int32(e) => eval_i32_array_slice(e, batch, range)?.1,
        _ => return Err(EvalFallback),
    };
    Ok(nulls_to_is_null_trits(nulls.as_ref(), len, negated))
}

fn eval_is_null_num_slice(
    target: &NullCheckTarget,
    negated: bool,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<Vec<u8>, EvalFallback> {
    let len = range.len();
    let nulls = match target {
        NullCheckTarget::Float(e) => eval_f64_array_slice(e, batch, range)?.1,
        NullCheckTarget::Float32(e) => eval_f32_array_slice(e, batch, range)?.1,
        other => return eval_is_null_int_slice(other, negated, batch, range),
    };
    Ok(nulls_to_is_null_trits(nulls.as_ref(), len, negated))
}

fn eval_is_null_slice(
    target: &NullCheckTarget,
    negated: bool,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<Vec<u8>, EvalFallback> {
    let len = range.len();
    match target {
        NullCheckTarget::Col(idx) => {
            let nulls = chunk_nulls(batch.column(*idx).as_ref(), range.start, len);
            Ok(nulls_to_is_null_trits(nulls.as_ref(), len, negated))
        }
        NullCheckTarget::Bool(e) => {
            let trits = eval_bool_trits(e, batch, range)?;
            Ok(trits
                .into_iter()
                .map(|t| u8::from((t == 2) ^ negated))
                .collect())
        }
        NullCheckTarget::Utf8(e) => {
            let vals = eval_utf8_vec_slice(e, batch, range)?;
            Ok(vals
                .into_iter()
                .map(|v| u8::from(v.is_none() ^ negated))
                .collect())
        }
        other => eval_is_null_num_slice(other, negated, batch, range),
    }
}

#[inline]
const fn in_list_trit(found: bool, has_null: bool, negated: bool) -> u8 {
    if found {
        if negated { 0 } else { 1 }
    } else if has_null {
        2
    } else if negated {
        1
    } else {
        0
    }
}

fn eval_in_primitive<T: Copy>(
    vals: &[T],
    nulls: Option<&NullBuffer>,
    has_null: bool,
    negated: bool,
    contains: impl Fn(T) -> bool,
) -> Vec<u8> {
    vals.iter()
        .enumerate()
        .map(|(i, &v)| {
            if nulls.is_some_and(|m| m.is_null(i)) {
                2
            } else {
                in_list_trit(contains(v), has_null, negated)
            }
        })
        .collect()
}

fn eval_in_list_int_slice(
    list: &InListKind,
    negated: bool,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<Vec<u8>, EvalFallback> {
    match list {
        InListKind::I64 {
            expr,
            values,
            has_null,
        } => {
            let (vals, nulls) = eval_i64_array_slice(expr, batch, range)?;
            Ok(eval_in_primitive(
                &vals,
                nulls.as_ref(),
                *has_null,
                negated,
                |v| values.contains(&v),
            ))
        }
        InListKind::I32 {
            expr,
            values,
            has_null,
        } => {
            let (vals, nulls) = eval_i32_array_slice(expr, batch, range)?;
            Ok(eval_in_primitive(
                &vals,
                nulls.as_ref(),
                *has_null,
                negated,
                |v| values.contains(&v),
            ))
        }
        InListKind::Utf8 {
            expr,
            values,
            has_null,
        } => {
            let vals = eval_utf8_vec_slice(expr, batch, range)?;
            Ok(eval_in_utf8(&vals, values, *has_null, negated))
        }
        _ => Err(EvalFallback),
    }
}

fn eval_in_list_slice(
    list: &InListKind,
    negated: bool,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<Vec<u8>, EvalFallback> {
    match list {
        InListKind::F64 {
            expr,
            bits,
            has_null,
        } => {
            let (vals, nulls) = eval_f64_array_slice(expr, batch, range)?;
            Ok(eval_in_primitive(
                &vals,
                nulls.as_ref(),
                *has_null,
                negated,
                |v| bits.contains(&normalize_f64_bits(v)),
            ))
        }
        InListKind::F32 {
            expr,
            bits,
            has_null,
        } => {
            let (vals, nulls) = eval_f32_array_slice(expr, batch, range)?;
            Ok(eval_in_primitive(
                &vals,
                nulls.as_ref(),
                *has_null,
                negated,
                |v| bits.contains(&normalize_f32_bits(v)),
            ))
        }
        other => eval_in_list_int_slice(other, negated, batch, range),
    }
}

fn eval_in_utf8(
    vals: &[Option<String>],
    list: &[String],
    has_null: bool,
    negated: bool,
) -> Vec<u8> {
    if list.len() >= UTF8_IN_HASH_MIN_ITEMS {
        let set = build_utf8_set(list);
        return vals
            .iter()
            .map(|v| match v {
                None => 2,
                Some(s) => in_list_trit(set.contains(s.as_str()), has_null, negated),
            })
            .collect();
    }
    vals.iter()
        .map(|v| match v {
            None => 2,
            Some(s) => in_list_trit(list.iter().any(|x| x == s), has_null, negated),
        })
        .collect()
}

// ---------- Selected-rows 3-valued Bool evaluation ----------

fn eval_bool_trits_sel_extra(
    expr: &BoolExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<Vec<u8>, EvalFallback> {
    match expr {
        BoolExpr::IsNull { target, negated } => eval_is_null_sel(target, *negated, batch, sel),
        BoolExpr::IsNan(inner) => {
            let (vals, nulls) = eval_f64_array_sel(inner, batch, sel)?;
            Ok(eval_isnan_trits(&vals, nulls.as_ref()))
        }
        BoolExpr::InList { list, negated } => eval_in_list_sel(list, *negated, batch, sel),
        BoolExpr::Case {
            branches,
            else_expr,
        } => eval_bool_case_sel(branches, else_expr.as_deref(), batch, sel),
        BoolExpr::Coalesce(args) => eval_bool_coalesce_sel(args, batch, sel),
        other => eval_bool_cmp_sel(other, batch, sel),
    }
}

fn eval_bool_trits_sel_bin(
    l: &BoolExpr,
    r: &BoolExpr,
    batch: &RecordBatch,
    sel: &[usize],
    combine: fn(u8, u8) -> u8,
) -> Result<Vec<u8>, EvalFallback> {
    let lv = eval_bool_trits_sel(l, batch, sel)?;
    let rv = eval_bool_trits_sel(r, batch, sel)?;
    Ok(combine_trits(lv, &rv, combine))
}

fn eval_bool_trits_sel_logic(
    expr: &BoolExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<Vec<u8>, EvalFallback> {
    match expr {
        BoolExpr::And(l, r) => eval_bool_trits_sel_bin(l, r, batch, sel, trit_and),
        BoolExpr::Or(l, r) => eval_bool_trits_sel_bin(l, r, batch, sel, trit_or),
        BoolExpr::Not(inner) => Ok(negate_trits(eval_bool_trits_sel(inner, batch, sel)?)),
        other => eval_bool_trits_sel_extra(other, batch, sel),
    }
}

pub(super) fn eval_bool_trits_sel(
    expr: &BoolExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<Vec<u8>, EvalFallback> {
    match expr {
        BoolExpr::Col(idx) => {
            let arr = bool_col(batch, *idx);
            Ok(sel
                .iter()
                .map(|&i| {
                    if arr.is_valid(i) {
                        u8::from(arr.value(i))
                    } else {
                        2
                    }
                })
                .collect())
        }
        BoolExpr::Lit(val) => Ok(vec![val.map_or(2, u8::from); sel.len()]),
        other => eval_bool_trits_sel_logic(other, batch, sel),
    }
}

fn eval_cmp_f64_sel(
    op: CmpOp,
    left: &FloatExpr,
    right: &FloatExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<Vec<u8>, EvalFallback> {
    if let (FloatExpr::Col(idx), FloatExpr::Lit(lit)) = (left, right) {
        let col = f64_col(batch, *idx);
        let vals = col.values();
        return Ok(if let Some(nulls) = col.nulls() {
            sel.iter()
                .map(|&i| {
                    if nulls.is_valid(i) {
                        u8::from(cmp_f64_total(op, vals[i], *lit))
                    } else {
                        2
                    }
                })
                .collect()
        } else {
            sel.iter()
                .map(|&i| u8::from(cmp_f64_total(op, vals[i], *lit)))
                .collect()
        });
    }
    let (lv, ln) = eval_f64_array_sel(left, batch, sel)?;
    let (rv, rn) = eval_f64_array_sel(right, batch, sel)?;
    Ok(cmp_slices(
        &lv,
        &rv,
        union_nulls(ln.as_ref(), rn.as_ref()).as_ref(),
        |a, b| cmp_f64_total(op, a, b),
    ))
}

fn eval_bool_cmp_int_sel(
    expr: &BoolExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<Vec<u8>, EvalFallback> {
    match expr {
        BoolExpr::CmpInt { op, left, right } => {
            let (lv, ln) = eval_i64_array_sel(left, batch, sel)?;
            let (rv, rn) = eval_i64_array_sel(right, batch, sel)?;
            let nulls = union_nulls(ln.as_ref(), rn.as_ref());
            Ok(cmp_slices(&lv, &rv, nulls.as_ref(), |a, b| {
                cmp_ord(*op, a, b)
            }))
        }
        BoolExpr::CmpI32 { op, left, right } => {
            let (lv, ln) = eval_i32_array_sel(left, batch, sel)?;
            let (rv, rn) = eval_i32_array_sel(right, batch, sel)?;
            let nulls = union_nulls(ln.as_ref(), rn.as_ref());
            Ok(cmp_slices(&lv, &rv, nulls.as_ref(), |a, b| {
                cmp_ord(*op, a, b)
            }))
        }
        _ => Err(EvalFallback),
    }
}

fn eval_bool_cmp_float_sel(
    expr: &BoolExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<Vec<u8>, EvalFallback> {
    match expr {
        BoolExpr::CmpFloat { op, left, right } => eval_cmp_f64_sel(*op, left, right, batch, sel),
        BoolExpr::CmpF32 { op, left, right } => {
            let (lv, ln) = eval_f32_array_sel(left, batch, sel)?;
            let (rv, rn) = eval_f32_array_sel(right, batch, sel)?;
            let nulls = union_nulls(ln.as_ref(), rn.as_ref());
            Ok(cmp_slices(&lv, &rv, nulls.as_ref(), |a, b| {
                cmp_f32_total(*op, a, b)
            }))
        }
        other => eval_bool_cmp_int_sel(other, batch, sel),
    }
}

fn eval_bool_cmp_sel(
    expr: &BoolExpr,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<Vec<u8>, EvalFallback> {
    match expr {
        BoolExpr::CmpBool { op, left, right } => {
            let lt = eval_bool_trits_sel(left, batch, sel)?;
            let rt = eval_bool_trits_sel(right, batch, sel)?;
            Ok(cmp_trit_slices(*op, &lt, &rt))
        }
        BoolExpr::CmpUtf8 { op, left, right } => {
            let lv = eval_utf8_vec_sel(left, batch, sel)?;
            let rv = eval_utf8_vec_sel(right, batch, sel)?;
            Ok(cmp_opt_slices(*op, &lv, &rv))
        }
        other => eval_bool_cmp_float_sel(other, batch, sel),
    }
}

fn eval_is_null_int_sel(
    target: &NullCheckTarget,
    negated: bool,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<Vec<u8>, EvalFallback> {
    let nulls = match target {
        NullCheckTarget::Int(e) => eval_i64_array_sel(e, batch, sel)?.1,
        NullCheckTarget::Int32(e) => eval_i32_array_sel(e, batch, sel)?.1,
        _ => return Err(EvalFallback),
    };
    Ok(nulls_to_is_null_trits(nulls.as_ref(), sel.len(), negated))
}

fn eval_is_null_num_sel(
    target: &NullCheckTarget,
    negated: bool,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<Vec<u8>, EvalFallback> {
    let nulls = match target {
        NullCheckTarget::Float(e) => eval_f64_array_sel(e, batch, sel)?.1,
        NullCheckTarget::Float32(e) => eval_f32_array_sel(e, batch, sel)?.1,
        other => return eval_is_null_int_sel(other, negated, batch, sel),
    };
    Ok(nulls_to_is_null_trits(nulls.as_ref(), sel.len(), negated))
}

fn eval_is_null_sel(
    target: &NullCheckTarget,
    negated: bool,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<Vec<u8>, EvalFallback> {
    match target {
        NullCheckTarget::Col(idx) => {
            let col = batch.column(*idx);
            if has_indirect_validity(col.as_ref()) {
                // Selection indices are in input order within a single chunk.
                let Some((&start, &end)) = sel.first().zip(sel.last()) else {
                    return Ok(Vec::new());
                };
                let nulls = chunk_nulls(col.as_ref(), start, end - start + 1);
                return Ok(sel
                    .iter()
                    .map(|&i| {
                        u8::from(nulls.as_ref().is_some_and(|m| m.is_null(i - start)) ^ negated)
                    })
                    .collect());
            }
            Ok(sel
                .iter()
                .map(|&i| u8::from(col.is_null(i) ^ negated))
                .collect())
        }
        NullCheckTarget::Bool(e) => {
            let trits = eval_bool_trits_sel(e, batch, sel)?;
            Ok(trits
                .into_iter()
                .map(|t| u8::from((t == 2) ^ negated))
                .collect())
        }
        NullCheckTarget::Utf8(e) => {
            let vals = eval_utf8_vec_sel(e, batch, sel)?;
            Ok(vals
                .into_iter()
                .map(|v| u8::from(v.is_none() ^ negated))
                .collect())
        }
        other => eval_is_null_num_sel(other, negated, batch, sel),
    }
}

fn eval_in_list_int_sel(
    list: &InListKind,
    negated: bool,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<Vec<u8>, EvalFallback> {
    match list {
        InListKind::I64 {
            expr,
            values,
            has_null,
        } => {
            let (vals, nulls) = eval_i64_array_sel(expr, batch, sel)?;
            Ok(eval_in_primitive(
                &vals,
                nulls.as_ref(),
                *has_null,
                negated,
                |v| values.contains(&v),
            ))
        }
        InListKind::I32 {
            expr,
            values,
            has_null,
        } => {
            let (vals, nulls) = eval_i32_array_sel(expr, batch, sel)?;
            Ok(eval_in_primitive(
                &vals,
                nulls.as_ref(),
                *has_null,
                negated,
                |v| values.contains(&v),
            ))
        }
        InListKind::Utf8 {
            expr,
            values,
            has_null,
        } => {
            let vals = eval_utf8_vec_sel(expr, batch, sel)?;
            Ok(eval_in_utf8(&vals, values, *has_null, negated))
        }
        _ => Err(EvalFallback),
    }
}

fn eval_in_list_sel(
    list: &InListKind,
    negated: bool,
    batch: &RecordBatch,
    sel: &[usize],
) -> Result<Vec<u8>, EvalFallback> {
    match list {
        InListKind::F64 {
            expr,
            bits,
            has_null,
        } => {
            let (vals, nulls) = eval_f64_array_sel(expr, batch, sel)?;
            Ok(eval_in_primitive(
                &vals,
                nulls.as_ref(),
                *has_null,
                negated,
                |v| bits.contains(&normalize_f64_bits(v)),
            ))
        }
        InListKind::F32 {
            expr,
            bits,
            has_null,
        } => {
            let (vals, nulls) = eval_f32_array_sel(expr, batch, sel)?;
            Ok(eval_in_primitive(
                &vals,
                nulls.as_ref(),
                *has_null,
                negated,
                |v| bits.contains(&normalize_f32_bits(v)),
            ))
        }
        other => eval_in_list_int_sel(other, negated, batch, sel),
    }
}

// ---------- Fast pass-through gather ----------

fn gather_non_null_utf8(arr: &StringArray, sel: &[usize]) -> ArrayRef {
    let offsets = arr.value_offsets();
    let total_bytes: usize = sel
        .iter()
        .map(|&i| usize::try_from(offsets[i + 1] - offsets[i]).unwrap_or(0))
        .sum();
    let mut builder = StringBuilder::with_capacity(sel.len(), total_bytes);
    for &i in sel {
        builder.append_value(arr.value(i));
    }
    Arc::new(builder.finish())
}

fn try_gather_non_null_extra(col: &ArrayRef, sel: &[usize]) -> Option<ArrayRef> {
    if let Some(arr) = col.as_any().downcast_ref::<Float32Array>() {
        let vals = arr.values();
        let out: Vec<f32> = sel.iter().map(|&i| vals[i]).collect();
        return Some(Arc::new(Float32Array::from(out)));
    }
    if let Some(arr) = col.as_any().downcast_ref::<Int32Array>() {
        let vals = arr.values();
        let out: Vec<i32> = sel.iter().map(|&i| vals[i]).collect();
        return Some(Arc::new(Int32Array::from(out)));
    }
    if let Some(arr) = col.as_any().downcast_ref::<BooleanArray>() {
        let mut b = BooleanBufferBuilder::new(sel.len());
        for &i in sel {
            b.append(arr.value(i));
        }
        return Some(Arc::new(BooleanArray::new(b.finish(), None)));
    }
    None
}

fn try_gather_non_null(col: &ArrayRef, sel: &[usize]) -> Option<ArrayRef> {
    if col.null_count() != 0 {
        return None;
    }
    if let Some(arr) = col.as_any().downcast_ref::<UInt64Array>() {
        let vals = arr.values();
        let out: Vec<u64> = sel.iter().map(|&i| vals[i]).collect();
        return Some(Arc::new(UInt64Array::from(out)));
    }
    if let Some(arr) = col.as_any().downcast_ref::<Int64Array>() {
        let vals = arr.values();
        let out: Vec<i64> = sel.iter().map(|&i| vals[i]).collect();
        return Some(Arc::new(Int64Array::from(out)));
    }
    if let Some(arr) = col.as_any().downcast_ref::<Float64Array>() {
        let vals = arr.values();
        let out: Vec<f64> = sel.iter().map(|&i| vals[i]).collect();
        return Some(Arc::new(Float64Array::from(out)));
    }
    if let Some(arr) = col.as_any().downcast_ref::<StringArray>() {
        return Some(gather_non_null_utf8(arr, sel));
    }
    try_gather_non_null_extra(col, sel)
}

fn gather_nulls_for_array(nulls: &NullBuffer, sel: &[usize]) -> Option<NullBuffer> {
    let mut b = BooleanBufferBuilder::new(sel.len());
    let mut any_null = false;
    for &i in sel {
        let valid = nulls.is_valid(i);
        any_null |= !valid;
        b.append(valid);
    }
    any_null.then(|| NullBuffer::new(b.finish()))
}

fn try_gather_nullable_primitive(col: &ArrayRef, sel: &[usize]) -> Option<ArrayRef> {
    let nulls = col.nulls()?;
    if let Some(arr) = col.as_any().downcast_ref::<Float64Array>() {
        let vals = arr.values();
        let out: Vec<f64> = sel.iter().map(|&i| vals[i]).collect();
        return Some(Arc::new(Float64Array::new(
            ScalarBuffer::from(out),
            gather_nulls_for_array(nulls, sel),
        )));
    }
    if let Some(arr) = col.as_any().downcast_ref::<Int64Array>() {
        let vals = arr.values();
        let out: Vec<i64> = sel.iter().map(|&i| vals[i]).collect();
        return Some(Arc::new(Int64Array::new(
            ScalarBuffer::from(out),
            gather_nulls_for_array(nulls, sel),
        )));
    }
    if let Some(arr) = col.as_any().downcast_ref::<Float32Array>() {
        let vals = arr.values();
        let out: Vec<f32> = sel.iter().map(|&i| vals[i]).collect();
        return Some(Arc::new(Float32Array::new(
            ScalarBuffer::from(out),
            gather_nulls_for_array(nulls, sel),
        )));
    }
    if let Some(arr) = col.as_any().downcast_ref::<Int32Array>() {
        let vals = arr.values();
        let out: Vec<i32> = sel.iter().map(|&i| vals[i]).collect();
        return Some(Arc::new(Int32Array::new(
            ScalarBuffer::from(out),
            gather_nulls_for_array(nulls, sel),
        )));
    }
    None
}

/// Gathers a pass-through column directly from `selection.indices` for common
/// column types (both non-null and nullable primitives), falling back to Arrow
/// `filter` with a lazy mask.
pub(crate) fn filter_pass_through(
    col: &ArrayRef,
    selection: &mut FilterSelection,
) -> Result<ArrayRef, EvalFallback> {
    if let Some(arr) = try_gather_non_null(col, &selection.indices) {
        return Ok(arr);
    }
    if let Some(arr) = try_gather_nullable_primitive(col, &selection.indices) {
        return Ok(arr);
    }
    let sliced = col.slice(selection.range.start, selection.range.len());
    arrow_filter(sliced.as_ref(), selection.boolean_mask()).map_err(|_| EvalFallback)
}
