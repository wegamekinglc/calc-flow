//! Zero-copy predicate evaluation, selection-index materialization, and
//! direct pass-through column gather for filtered row-local expressions.

use std::{ops::Range, sync::Arc};

use datafusion::arrow::{
    array::{
        Array, ArrayRef, BooleanArray, BooleanBufferBuilder, Float64Array, Int64Array, StringArray,
        StringBuilder, UInt64Array,
    },
    buffer::NullBuffer,
    compute::filter as arrow_filter,
    record_batch::RecordBatch,
};

use super::{
    BoolExpr, CmpOp, EvalFallback, FloatExpr, IntExpr, collect_float_nulls, collect_int_nulls,
    eval_f64_vec, eval_i64_vec, f64_col, i64_col, union_nulls,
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

#[allow(
    clippy::float_cmp,
    reason = "SQL equality/inequality comparison uses exact IEEE-754 semantics"
)]
#[inline]
fn cmp_f64(op: CmpOp, a: f64, b: f64) -> bool {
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
const fn cmp_i64(op: CmpOp, a: i64, b: i64) -> bool {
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
/// zero-copy column borrows and a fused non-null fast path for conjunctions.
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
    I64Lit(CmpOp, &'a [i64], i64),
}

#[allow(
    clippy::float_cmp,
    reason = "SQL equality/inequality comparison uses exact IEEE-754 semantics"
)]
fn fill_f64_flags(op: CmpOp, vals: &[f64], lit: f64, out: &mut [u8]) {
    match op {
        CmpOp::Eq => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o = u8::from(v == lit)),
        CmpOp::NotEq => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o = u8::from(v != lit)),
        CmpOp::Lt => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o = u8::from(v < lit)),
        CmpOp::LtEq => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o = u8::from(v <= lit)),
        CmpOp::Gt => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o = u8::from(v > lit)),
        CmpOp::GtEq => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o = u8::from(v >= lit)),
    }
}

#[allow(
    clippy::float_cmp,
    reason = "SQL equality/inequality comparison uses exact IEEE-754 semantics"
)]
fn and_f64_flags(op: CmpOp, vals: &[f64], lit: f64, out: &mut [u8]) {
    match op {
        CmpOp::Eq => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o &= u8::from(v == lit)),
        CmpOp::NotEq => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o &= u8::from(v != lit)),
        CmpOp::Lt => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o &= u8::from(v < lit)),
        CmpOp::LtEq => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o &= u8::from(v <= lit)),
        CmpOp::Gt => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o &= u8::from(v > lit)),
        CmpOp::GtEq => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o &= u8::from(v >= lit)),
    }
}

fn fill_i64_flags(op: CmpOp, vals: &[i64], lit: i64, out: &mut [u8]) {
    match op {
        CmpOp::Eq => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o = u8::from(v == lit)),
        CmpOp::NotEq => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o = u8::from(v != lit)),
        CmpOp::Lt => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o = u8::from(v < lit)),
        CmpOp::LtEq => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o = u8::from(v <= lit)),
        CmpOp::Gt => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o = u8::from(v > lit)),
        CmpOp::GtEq => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o = u8::from(v >= lit)),
    }
}

fn and_i64_flags(op: CmpOp, vals: &[i64], lit: i64, out: &mut [u8]) {
    match op {
        CmpOp::Eq => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o &= u8::from(v == lit)),
        CmpOp::NotEq => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o &= u8::from(v != lit)),
        CmpOp::Lt => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o &= u8::from(v < lit)),
        CmpOp::LtEq => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o &= u8::from(v <= lit)),
        CmpOp::Gt => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o &= u8::from(v > lit)),
        CmpOp::GtEq => out
            .iter_mut()
            .zip(vals)
            .for_each(|(o, &v)| *o &= u8::from(v >= lit)),
    }
}

fn fill_leaf_flags(leaf: &LeafPred<'_>, out: &mut [u8]) {
    match *leaf {
        LeafPred::F64Lit(op, vals, lit) => fill_f64_flags(op, vals, lit, out),
        LeafPred::I64Lit(op, vals, lit) => fill_i64_flags(op, vals, lit, out),
    }
}

fn and_leaf_flags(leaf: &LeafPred<'_>, out: &mut [u8]) {
    match *leaf {
        LeafPred::F64Lit(op, vals, lit) => and_f64_flags(op, vals, lit, out),
        LeafPred::I64Lit(op, vals, lit) => and_i64_flags(op, vals, lit, out),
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

fn match_non_null_leaf<'a>(
    expr: &BoolExpr,
    batch: &'a RecordBatch,
    range: &Range<usize>,
) -> Option<LeafPred<'a>> {
    match expr {
        BoolExpr::CmpFloat {
            op,
            left: FloatExpr::Col(idx),
            right: FloatExpr::Lit(lit),
        } if batch.column(*idx).null_count() == 0 => Some(LeafPred::F64Lit(
            *op,
            &f64_col(batch, *idx).values()[range.clone()],
            *lit,
        )),
        BoolExpr::CmpInt {
            op,
            left: IntExpr::Col(idx),
            right: IntExpr::Lit(lit),
        } if batch.column(*idx).null_count() == 0 => Some(LeafPred::I64Lit(
            *op,
            &i64_col(batch, *idx).values()[range.clone()],
            *lit,
        )),
        _ => None,
    }
}

fn try_direct_selection(
    pred: &BoolExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<Vec<usize>> {
    if let Some(leaf) = match_non_null_leaf(pred, batch, range) {
        let mut flags = vec![0_u8; range.len()];
        fill_leaf_flags(&leaf, &mut flags);
        return Some(collect_flags_indices(&flags, range.start));
    }
    let BoolExpr::And(lhs, rhs) = pred else {
        return None;
    };
    let a = match_non_null_leaf(lhs, batch, range)?;
    let b = match_non_null_leaf(rhs, batch, range)?;
    let mut flags = vec![0_u8; range.len()];
    fill_leaf_flags(&a, &mut flags);
    and_leaf_flags(&b, &mut flags);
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

fn eval_bool_pair(
    left: &BoolExpr,
    right: &BoolExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
    op: fn(u8, u8) -> u8,
) -> Result<Vec<u8>, EvalFallback> {
    let a = eval_bool_trits(left, batch, range)?;
    let b = eval_bool_trits(right, batch, range)?;
    Ok(combine_trits(a, &b, op))
}

fn eval_bool_trits(
    expr: &BoolExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<Vec<u8>, EvalFallback> {
    match expr {
        BoolExpr::CmpFloat { op, left, right } => eval_cmp_float(*op, left, right, batch, range),
        BoolExpr::CmpInt { op, left, right } => eval_cmp_int(*op, left, right, batch, range),
        BoolExpr::And(l, r) => eval_bool_pair(l, r, batch, range, trit_and),
        BoolExpr::Or(l, r) => eval_bool_pair(l, r, batch, range, trit_or),
        BoolExpr::Not(inner) => Ok(negate_trits(eval_bool_trits(inner, batch, range)?)),
    }
}

enum BorrowedF64<'a> {
    Slice(&'a [f64]),
    Owned(Vec<f64>),
}

impl BorrowedF64<'_> {
    fn as_slice(&self) -> &[f64] {
        match self {
            Self::Slice(s) => s,
            Self::Owned(v) => v,
        }
    }
}

fn borrow_or_eval_f64<'a>(
    expr: &FloatExpr,
    batch: &'a RecordBatch,
    range: &Range<usize>,
    nulls: Option<&NullBuffer>,
) -> Result<BorrowedF64<'a>, EvalFallback> {
    if let FloatExpr::Col(idx) = expr {
        return Ok(BorrowedF64::Slice(
            &f64_col(batch, *idx).values()[range.clone()],
        ));
    }
    eval_f64_vec(expr, batch, range, nulls).map(BorrowedF64::Owned)
}

enum BorrowedI64<'a> {
    Slice(&'a [i64]),
    Owned(Vec<i64>),
}

impl BorrowedI64<'_> {
    fn as_slice(&self) -> &[i64] {
        match self {
            Self::Slice(s) => s,
            Self::Owned(v) => v,
        }
    }
}

fn borrow_or_eval_i64<'a>(
    expr: &IntExpr,
    batch: &'a RecordBatch,
    range: &Range<usize>,
    nulls: Option<&NullBuffer>,
) -> Result<BorrowedI64<'a>, EvalFallback> {
    if let IntExpr::Col(idx) = expr {
        return Ok(BorrowedI64::Slice(
            &i64_col(batch, *idx).values()[range.clone()],
        ));
    }
    eval_i64_vec(expr, batch, range, nulls).map(BorrowedI64::Owned)
}

fn eval_cmp_float(
    op: CmpOp,
    left: &FloatExpr,
    right: &FloatExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<Vec<u8>, EvalFallback> {
    let nulls = union_nulls(
        collect_float_nulls(left, batch, range).as_ref(),
        collect_float_nulls(right, batch, range).as_ref(),
    );
    let lv = borrow_or_eval_f64(left, batch, range, nulls.as_ref())?;
    let mut out = vec![0_u8; range.len()];
    if let FloatExpr::Lit(lit) = *right {
        fill_cmp_f64_scalar(op, lv.as_slice(), lit, nulls.as_ref(), &mut out);
        return Ok(out);
    }
    let rv = borrow_or_eval_f64(right, batch, range, nulls.as_ref())?;
    fill_cmp_f64_slice(op, lv.as_slice(), rv.as_slice(), nulls.as_ref(), &mut out);
    Ok(out)
}

fn fill_cmp_f64_scalar(
    op: CmpOp,
    lv: &[f64],
    lit: f64,
    nulls: Option<&NullBuffer>,
    out: &mut [u8],
) {
    if let Some(mask) = nulls {
        for (i, (&a, slot)) in lv.iter().zip(out.iter_mut()).enumerate() {
            *slot = if mask.is_valid(i) {
                u8::from(cmp_f64(op, a, lit))
            } else {
                2
            };
        }
        return;
    }
    for (&a, slot) in lv.iter().zip(out.iter_mut()) {
        *slot = u8::from(cmp_f64(op, a, lit));
    }
}

fn fill_cmp_f64_slice(
    op: CmpOp,
    lv: &[f64],
    rv: &[f64],
    nulls: Option<&NullBuffer>,
    out: &mut [u8],
) {
    if let Some(mask) = nulls {
        for (i, ((&a, &b), slot)) in lv.iter().zip(rv).zip(out.iter_mut()).enumerate() {
            *slot = if mask.is_valid(i) {
                u8::from(cmp_f64(op, a, b))
            } else {
                2
            };
        }
        return;
    }
    for ((&a, &b), slot) in lv.iter().zip(rv).zip(out.iter_mut()) {
        *slot = u8::from(cmp_f64(op, a, b));
    }
}

fn eval_cmp_int(
    op: CmpOp,
    left: &IntExpr,
    right: &IntExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Result<Vec<u8>, EvalFallback> {
    let nulls = union_nulls(
        collect_int_nulls(left, batch, range).as_ref(),
        collect_int_nulls(right, batch, range).as_ref(),
    );
    let lv = borrow_or_eval_i64(left, batch, range, nulls.as_ref())?;
    let mut out = vec![0_u8; range.len()];
    if let IntExpr::Lit(lit) = *right {
        fill_cmp_i64_scalar(op, lv.as_slice(), lit, nulls.as_ref(), &mut out);
        return Ok(out);
    }
    let rv = borrow_or_eval_i64(right, batch, range, nulls.as_ref())?;
    fill_cmp_i64_slice(op, lv.as_slice(), rv.as_slice(), nulls.as_ref(), &mut out);
    Ok(out)
}

fn fill_cmp_i64_scalar(
    op: CmpOp,
    lv: &[i64],
    lit: i64,
    nulls: Option<&NullBuffer>,
    out: &mut [u8],
) {
    if let Some(mask) = nulls {
        for (i, (&a, slot)) in lv.iter().zip(out.iter_mut()).enumerate() {
            *slot = if mask.is_valid(i) {
                u8::from(cmp_i64(op, a, lit))
            } else {
                2
            };
        }
        return;
    }
    for (&a, slot) in lv.iter().zip(out.iter_mut()) {
        *slot = u8::from(cmp_i64(op, a, lit));
    }
}

fn fill_cmp_i64_slice(
    op: CmpOp,
    lv: &[i64],
    rv: &[i64],
    nulls: Option<&NullBuffer>,
    out: &mut [u8],
) {
    if let Some(mask) = nulls {
        for (i, ((&a, &b), slot)) in lv.iter().zip(rv).zip(out.iter_mut()).enumerate() {
            *slot = if mask.is_valid(i) {
                u8::from(cmp_i64(op, a, b))
            } else {
                2
            };
        }
        return;
    }
    for ((&a, &b), slot) in lv.iter().zip(rv).zip(out.iter_mut()) {
        *slot = u8::from(cmp_i64(op, a, b));
    }
}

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
    None
}

/// Gathers a pass-through column directly from `selection.indices` for common
/// non-null column types, falling back to Arrow `filter` with a lazy mask.
pub(crate) fn filter_pass_through(
    col: &ArrayRef,
    selection: &mut FilterSelection,
) -> Result<ArrayRef, EvalFallback> {
    if let Some(arr) = try_gather_non_null(col, &selection.indices) {
        return Ok(arr);
    }
    let sliced = col.slice(selection.range.start, selection.range.len());
    arrow_filter(sliced.as_ref(), selection.boolean_mask()).map_err(|_| EvalFallback)
}
