//! Parallel read-only hash-lookup executor for small-dimension `INNER`/`LEFT`
//! joins on a single non-null unique `Utf8`/`Int64`/`UInt64` right key
//! (`<= 65_536` rows). Falls back cleanly to `DataFusion` on duplicate right
//! keys, nullable right keys, or unsupported projections.

use std::{collections::BTreeMap, sync::Arc};

use ahash::RandomState;
use datafusion::{
    arrow::{
        array::{
            Array, ArrayRef, BooleanBufferBuilder, Float64Array, Int64Array, PrimitiveArray,
            StringArray, UInt32Array, UInt64Array,
        },
        buffer::{Buffer, NullBuffer, OffsetBuffer},
        compute::{concat_batches, take},
        datatypes::{
            ArrowNativeType, ArrowPrimitiveType, DataType, Float64Type, Int64Type, Schema,
            SchemaRef, UInt64Type,
        },
        record_batch::RecordBatch,
    },
    common::{
        DataFusionError, JoinType, NullEquality, Result as DataFusionResult, ScalarValue,
        runtime::SpawnedTask,
    },
    logical_expr::{BinaryExpr, Expr, Join, LogicalPlan, Operator},
    physical_plan::{
        SendableRecordBatchStream, metrics::BaselineMetrics, stream::RecordBatchStreamAdapter,
    },
};
use futures::{StreamExt, stream};
use hashbrown::HashMap;
use tokio_util::sync::CancellationToken;

use crate::Batch;

#[path = "dimension_fast.rs"]
mod fast;

use fast::{
    InnerProbe, Utf8DimMap, expand_periodic_rows, probe_prim_inner_fast, probe_utf8_inner_fast,
    probe_utf8_left_fast, try_eval_fused_contiguous, try_eval_fused_periodic,
};

const MAX_DIM_ROWS: usize = 65_536;
/// Keeps every 64-bit output array at 128,000 B (strictly below glibc's 128 KiB
/// `M_MMAP_THRESHOLD`) and divides 64,000-row batches evenly into 4 chunks so
/// warm runs stay heap-resident without kernel zero-page faults.
const CHUNK_ROWS: usize = 16_000;
const MIN_PARALLEL_ROWS: usize = 32_768;
const MAX_LANES: usize = 8;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DimKeyKind {
    Utf8,
    Int64,
    UInt64,
}

#[derive(Clone, Copy, Debug)]
enum DimArithOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Debug)]
enum DimFloatExpr {
    LeftCol(usize),
    RightCol(usize),
    Lit(f64),
    Neg(Box<DimFloatExpr>),
    Binary {
        left: Box<DimFloatExpr>,
        op: DimArithOp,
        right: Box<DimFloatExpr>,
    },
}

#[derive(Clone, Debug)]
enum DimOutput {
    LeftCol(usize),
    RightCol(usize),
    FloatExpr(DimFloatExpr),
}

#[derive(Debug)]
enum DimKeyMap {
    Utf8(Utf8DimMap),
    Int64(HashMap<i64, u32, RandomState>),
    UInt64(HashMap<u64, u32, RandomState>),
}

#[derive(Debug)]
struct DimJoinWork {
    left_batches: Arc<[RecordBatch]>,
    right_batch: RecordBatch,
    left_key: usize,
    key_map: DimKeyMap,
    is_left_join: bool,
    outputs: Arc<[DimOutput]>,
}

#[derive(Debug)]
pub(crate) struct DimensionJoin {
    work: Arc<DimJoinWork>,
    lanes: usize,
}

#[derive(Debug)]
pub(crate) struct DimensionJoinSpec {
    left_key: usize,
    right_key: usize,
    key_kind: DimKeyKind,
    is_left_join: bool,
    outputs: Arc<[DimOutput]>,
}

#[derive(Clone, Copy)]
enum SideCol {
    Left(usize),
    Right(usize),
}

struct SideSource<'a> {
    table: &'a Batch,
    schema: &'a Schema,
    col_map: Vec<usize>,
    filters: Vec<&'a Expr>,
}

fn unwrap_alias(mut expr: &Expr) -> &Expr {
    while let Expr::Alias(alias) = expr {
        expr = &alias.expr;
    }
    expr
}

fn peel_wrappers<'a>(mut plan: &'a LogicalPlan, filters: &mut Vec<&'a Expr>) -> &'a LogicalPlan {
    loop {
        match plan {
            LogicalPlan::SubqueryAlias(sub) => plan = sub.input.as_ref(),
            LogicalPlan::Filter(filter) => {
                filters.push(&filter.predicate);
                plan = filter.input.as_ref();
            }
            _ => return plan,
        }
    }
}

fn scan_col_map(
    proj_exprs: Option<&[Expr]>,
    scan_proj: Option<&[usize]>,
    schema: &Schema,
) -> Option<Vec<usize>> {
    let Some(exprs) = proj_exprs else {
        return Some(match scan_proj {
            Some(indices) => indices.to_vec(),
            None => (0..schema.fields().len()).collect(),
        });
    };
    exprs
        .iter()
        .map(|e| resolve_proj_col(e, scan_proj, schema))
        .collect()
}

fn resolve_proj_col(expr: &Expr, scan_proj: Option<&[usize]>, schema: &Schema) -> Option<usize> {
    let Expr::Column(c) = unwrap_alias(expr) else {
        return None;
    };
    let idx = schema.index_of(c.name()).ok()?;
    scan_proj.is_none_or(|p| p.contains(&idx)).then_some(idx)
}

fn extract_side_scan<'a>(
    plan: &'a LogicalPlan,
    filters: &mut Vec<&'a Expr>,
) -> Option<(Option<&'a [Expr]>, &'a datafusion::logical_expr::TableScan)> {
    match peel_wrappers(plan, filters) {
        LogicalPlan::TableScan(scan) => Some((None, scan)),
        LogicalPlan::Projection(proj) => {
            let LogicalPlan::TableScan(scan) = peel_wrappers(proj.input.as_ref(), filters) else {
                return None;
            };
            Some((Some(proj.expr.as_slice()), scan))
        }
        _ => None,
    }
}

fn resolve_side<'a>(
    plan: &'a LogicalPlan,
    tables: &'a BTreeMap<String, Batch>,
) -> Option<SideSource<'a>> {
    let mut filters = Vec::new();
    let (proj_exprs, scan) = extract_side_scan(plan, &mut filters)?;
    if scan.fetch.is_some() || scan.skip.is_some() {
        return None;
    }
    filters.extend(scan.filters.iter());
    let table = tables.get(scan.table_name.table())?;
    let schema = table.table_payload().ok()?.schema().as_ref();
    let col_map = scan_col_map(proj_exprs, scan.projection.as_deref(), schema)?;
    Some(SideSource {
        table,
        schema,
        col_map,
        filters,
    })
}

fn filters_are_key_not_null(side: &SideSource<'_>, key_col: usize, allow: bool) -> bool {
    if side.filters.is_empty() {
        return true;
    }
    if !allow {
        return false;
    }
    let key_name = side.schema.field(key_col).name();
    side.filters.iter().all(|expr| {
        matches!(
            unwrap_alias(expr),
            Expr::IsNotNull(inner)
                if matches!(unwrap_alias(inner), Expr::Column(c) if c.name() == key_name)
        )
    })
}

fn match_join_plan(logical: &LogicalPlan) -> Option<(Option<&[Expr]>, &Join)> {
    match logical {
        LogicalPlan::Projection(proj) => {
            let LogicalPlan::Join(join) = proj.input.as_ref() else {
                return None;
            };
            Some((Some(&proj.expr), join))
        }
        LogicalPlan::Join(join) => Some((None, join)),
        _ => None,
    }
}

fn key_kind_of(dt: &DataType) -> Option<DimKeyKind> {
    match dt {
        DataType::Utf8 => Some(DimKeyKind::Utf8),
        DataType::Int64 => Some(DimKeyKind::Int64),
        DataType::UInt64 => Some(DimKeyKind::UInt64),
        _ => None,
    }
}

fn resolve_join_column(
    col: &datafusion::common::Column,
    join: &Join,
    left_len: usize,
    left_map: &[usize],
    right_map: &[usize],
) -> Option<SideCol> {
    let idx = join.schema.index_of_column(col).ok()?;
    if idx < left_len {
        Some(SideCol::Left(left_map[idx]))
    } else {
        Some(SideCol::Right(right_map[idx - left_len]))
    }
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "exact round-trip check guards lossless Int64-to-Float64 literal conversion"
)]
fn parse_float_lit(scalar: &ScalarValue) -> Option<f64> {
    match scalar {
        ScalarValue::Float64(Some(v)) => Some(*v),
        ScalarValue::Float32(Some(v)) => Some(f64::from(*v)),
        ScalarValue::Int64(Some(v)) => {
            let f = *v as f64;
            (f as i64 == *v).then_some(f)
        }
        ScalarValue::Int32(Some(v)) => Some(f64::from(*v)),
        _ => None,
    }
}

fn parse_dim_arith_op(op: Operator) -> Option<DimArithOp> {
    match op {
        Operator::Plus => Some(DimArithOp::Add),
        Operator::Minus => Some(DimArithOp::Sub),
        Operator::Multiply => Some(DimArithOp::Mul),
        Operator::Divide => Some(DimArithOp::Div),
        _ => None,
    }
}

fn parse_dim_float_col(
    c: &datafusion::common::Column,
    join: &Join,
    left: &SideSource<'_>,
    right: &SideSource<'_>,
) -> Option<DimFloatExpr> {
    match resolve_join_column(c, join, left.col_map.len(), &left.col_map, &right.col_map)? {
        SideCol::Left(i) if left.schema.field(i).data_type() == &DataType::Float64 => {
            Some(DimFloatExpr::LeftCol(i))
        }
        SideCol::Right(i) if right.schema.field(i).data_type() == &DataType::Float64 => {
            Some(DimFloatExpr::RightCol(i))
        }
        _ => None,
    }
}

fn parse_dim_binary(
    bin: &BinaryExpr,
    join: &Join,
    left: &SideSource<'_>,
    right: &SideSource<'_>,
) -> Option<DimFloatExpr> {
    Some(DimFloatExpr::Binary {
        left: Box::new(parse_dim_float_expr(&bin.left, join, left, right)?),
        op: parse_dim_arith_op(bin.op)?,
        right: Box::new(parse_dim_float_expr(&bin.right, join, left, right)?),
    })
}

fn parse_dim_float_expr(
    expr: &Expr,
    join: &Join,
    left: &SideSource<'_>,
    right: &SideSource<'_>,
) -> Option<DimFloatExpr> {
    match unwrap_alias(expr) {
        Expr::Column(c) => parse_dim_float_col(c, join, left, right),
        Expr::Literal(scalar, _) => parse_float_lit(scalar).map(DimFloatExpr::Lit),
        Expr::Negative(inner) => {
            parse_dim_float_expr(inner, join, left, right).map(|e| DimFloatExpr::Neg(Box::new(e)))
        }
        Expr::BinaryExpr(bin) => parse_dim_binary(bin, join, left, right),
        _ => None,
    }
}

fn resolve_plain_col(
    c: &datafusion::common::Column,
    out_dt: &DataType,
    join: &Join,
    left: &SideSource<'_>,
    right: &SideSource<'_>,
) -> Option<DimOutput> {
    match resolve_join_column(c, join, left.col_map.len(), &left.col_map, &right.col_map)? {
        SideCol::Left(i) if left.schema.field(i).data_type() == out_dt => {
            Some(DimOutput::LeftCol(i))
        }
        SideCol::Right(i) if right.schema.field(i).data_type() == out_dt => {
            Some(DimOutput::RightCol(i))
        }
        _ => None,
    }
}

fn resolve_one_output(
    expr: &Expr,
    out_dt: &DataType,
    join: &Join,
    left: &SideSource<'_>,
    right: &SideSource<'_>,
) -> Option<DimOutput> {
    if let Expr::Column(c) = unwrap_alias(expr) {
        return resolve_plain_col(c, out_dt, join, left, right);
    }
    if out_dt != &DataType::Float64 {
        return None;
    }
    parse_dim_float_expr(expr, join, left, right).map(DimOutput::FloatExpr)
}

fn resolve_outputs(
    proj_exprs: Option<&[Expr]>,
    join: &Join,
    left: &SideSource<'_>,
    right: &SideSource<'_>,
    out_schema: &Schema,
) -> Option<Arc<[DimOutput]>> {
    match proj_exprs {
        None => {
            let mut out = Vec::with_capacity(left.col_map.len() + right.col_map.len());
            for &i in &left.col_map {
                out.push(DimOutput::LeftCol(i));
            }
            for &i in &right.col_map {
                out.push(DimOutput::RightCol(i));
            }
            if out.len() != out_schema.fields().len() {
                return None;
            }
            Some(out.into())
        }
        Some(exprs) => {
            if exprs.len() != out_schema.fields().len() {
                return None;
            }
            let out = exprs
                .iter()
                .zip(out_schema.fields())
                .map(|(e, f)| resolve_one_output(e, f.data_type(), join, left, right))
                .collect::<Option<Vec<_>>>()?;
            Some(out.into())
        }
    }
}

fn build_utf8_map(col: &dyn Array, stop: &CancellationToken) -> Option<DimKeyMap> {
    let arr = col.as_any().downcast_ref::<StringArray>()?;
    Utf8DimMap::build(arr, stop).map(DimKeyMap::Utf8)
}

fn build_prim_map<K: Copy + Eq + std::hash::Hash>(
    vals: &[K],
) -> Option<HashMap<K, u32, RandomState>> {
    let mut map = HashMap::with_capacity_and_hasher(vals.len(), RandomState::new());
    for (row, &k) in vals.iter().enumerate() {
        let idx = u32::try_from(row).ok()?;
        if map.insert(k, idx).is_some() {
            return None;
        }
    }
    Some(map)
}

fn build_key_map(
    right_batch: &RecordBatch,
    right_key: usize,
    kind: DimKeyKind,
    stop: &CancellationToken,
) -> Option<DimKeyMap> {
    let col = right_batch.column(right_key);
    if col.null_count() != 0 {
        return None;
    }
    match kind {
        DimKeyKind::Utf8 => build_utf8_map(col.as_ref(), stop),
        DimKeyKind::Int64 => {
            let arr = col.as_any().downcast_ref::<Int64Array>()?;
            build_prim_map(arr.values()).map(DimKeyMap::Int64)
        }
        DimKeyKind::UInt64 => {
            let arr = col.as_any().downcast_ref::<UInt64Array>()?;
            build_prim_map(arr.values()).map(DimKeyMap::UInt64)
        }
    }
}

fn probe_prim_left<K: Copy + Eq + std::hash::Hash>(
    vals: &[K],
    valid: Option<&NullBuffer>,
    start: usize,
    len: usize,
    map: &HashMap<K, u32, RandomState>,
) -> Vec<Option<u32>> {
    (start..start + len)
        .map(|row| {
            let ok = valid.is_none_or(|n| n.is_valid(row));
            ok.then(|| map.get(&vals[row]).copied()).flatten()
        })
        .collect()
}

fn probe_left_slice(
    left_batch: &RecordBatch,
    left_key: usize,
    start: usize,
    len: usize,
    key_map: &DimKeyMap,
) -> Vec<Option<u32>> {
    let col = left_batch.column(left_key);
    match key_map {
        DimKeyMap::Utf8(map) => probe_utf8_left_fast(
            col.as_any().downcast_ref::<StringArray>().expect("Utf8"),
            start,
            len,
            map,
        ),
        DimKeyMap::Int64(map) => {
            let arr = col.as_any().downcast_ref::<Int64Array>().expect("Int64");
            probe_prim_left(arr.values(), arr.nulls(), start, len, map)
        }
        DimKeyMap::UInt64(map) => {
            let arr = col.as_any().downcast_ref::<UInt64Array>().expect("UInt64");
            probe_prim_left(arr.values(), arr.nulls(), start, len, map)
        }
    }
}

fn probe_inner_slice(
    left_batch: &RecordBatch,
    left_key: usize,
    start: usize,
    len: usize,
    key_map: &DimKeyMap,
) -> InnerProbe {
    let col = left_batch.column(left_key);
    match key_map {
        DimKeyMap::Utf8(map) => probe_utf8_inner_fast(
            col.as_any().downcast_ref::<StringArray>().expect("Utf8"),
            start,
            len,
            map,
        ),
        DimKeyMap::Int64(map) => {
            let arr = col.as_any().downcast_ref::<Int64Array>().expect("Int64");
            probe_prim_inner_fast(arr.values(), arr.nulls(), start, len, map)
        }
        DimKeyMap::UInt64(map) => {
            let arr = col.as_any().downcast_ref::<UInt64Array>().expect("UInt64");
            probe_prim_inner_fast(arr.values(), arr.nulls(), start, len, map)
        }
    }
}

#[inline]
fn apply_dim_arith(op: DimArithOp, l: f64, r: f64) -> f64 {
    match op {
        DimArithOp::Add => l + r,
        DimArithOp::Sub => l - r,
        DimArithOp::Mul => l * r,
        DimArithOp::Div => l / r,
    }
}

enum FloatBuf<'a> {
    Borrowed(&'a [f64]),
    Owned(Vec<f64>),
    Scalar(f64),
}

struct FloatEval<'a> {
    buf: FloatBuf<'a>,
    nulls: Option<NullBuffer>,
}

fn gather_nulls_dense(valid: Option<&NullBuffer>, rows: &[u32]) -> Option<NullBuffer> {
    let mask = valid?;
    let mut builder = BooleanBufferBuilder::new(rows.len());
    for &r in rows {
        builder.append(mask.is_valid(r as usize));
    }
    Some(NullBuffer::new(builder.finish()))
}

fn gather_f64_dense(arr: &Float64Array, rows: &[u32]) -> FloatEval<'static> {
    let vals = arr.values();
    let out: Vec<f64> = rows.iter().map(|&r| vals[r as usize]).collect();
    let nulls = (arr.null_count() != 0)
        .then(|| gather_nulls_dense(arr.nulls(), rows))
        .flatten();
    FloatEval {
        buf: FloatBuf::Owned(out),
        nulls,
    }
}

fn gather_f64_opt(arr: &Float64Array, matches: &[Option<u32>]) -> FloatEval<'static> {
    let vals = arr.values();
    let has_nulls = arr.null_count() != 0;
    let mut out = Vec::with_capacity(matches.len());
    let mut mask = BooleanBufferBuilder::new(matches.len());
    let mut any_null = false;
    for &hit in matches {
        match hit {
            Some(r) if !has_nulls || arr.is_valid(r as usize) => {
                out.push(vals[r as usize]);
                mask.append(true);
            }
            _ => {
                out.push(0.0);
                mask.append(false);
                any_null = true;
            }
        }
    }
    FloatEval {
        buf: FloatBuf::Owned(out),
        nulls: any_null.then(|| NullBuffer::new(mask.finish())),
    }
}

fn apply_slice_scalar(dst: &mut [f64], op: DimArithOp, rhs: f64) {
    for v in dst {
        *v = apply_dim_arith(op, *v, rhs);
    }
}

fn apply_scalar_slice(lhs: f64, op: DimArithOp, dst: &mut [f64]) {
    for v in dst {
        *v = apply_dim_arith(op, lhs, *v);
    }
}

fn apply_slice_slice_lhs(dst: &mut [f64], op: DimArithOp, rhs: &[f64]) {
    for (a, &b) in dst.iter_mut().zip(rhs) {
        *a = apply_dim_arith(op, *a, b);
    }
}

fn apply_slice_slice_rhs(lhs: &[f64], op: DimArithOp, dst: &mut [f64]) {
    for (b, &a) in dst.iter_mut().zip(lhs) {
        *b = apply_dim_arith(op, a, *b);
    }
}

fn combine_owned_with_other(
    mut lv: Vec<f64>,
    op: DimArithOp,
    right: FloatBuf<'_>,
) -> FloatBuf<'static> {
    match right {
        FloatBuf::Scalar(r) => apply_slice_scalar(&mut lv, op, r),
        FloatBuf::Borrowed(rs) => apply_slice_slice_lhs(&mut lv, op, rs),
        FloatBuf::Owned(rs) => apply_slice_slice_lhs(&mut lv, op, &rs),
    }
    FloatBuf::Owned(lv)
}

fn combine_borrowed_with_other(
    ls: &[f64],
    op: DimArithOp,
    right: FloatBuf<'_>,
) -> FloatBuf<'static> {
    match right {
        FloatBuf::Owned(mut rv) => {
            apply_slice_slice_rhs(ls, op, &mut rv);
            FloatBuf::Owned(rv)
        }
        FloatBuf::Scalar(r) => {
            let mut out = ls.to_vec();
            apply_slice_scalar(&mut out, op, r);
            FloatBuf::Owned(out)
        }
        FloatBuf::Borrowed(rs) => {
            let out: Vec<f64> = ls
                .iter()
                .zip(rs)
                .map(|(&a, &b)| apply_dim_arith(op, a, b))
                .collect();
            FloatBuf::Owned(out)
        }
    }
}

fn combine_scalar_with_other(l: f64, op: DimArithOp, right: FloatBuf<'_>) -> FloatBuf<'static> {
    match right {
        FloatBuf::Scalar(r) => FloatBuf::Scalar(apply_dim_arith(op, l, r)),
        FloatBuf::Owned(mut rv) => {
            apply_scalar_slice(l, op, &mut rv);
            FloatBuf::Owned(rv)
        }
        FloatBuf::Borrowed(rs) => {
            let mut out = rs.to_vec();
            apply_scalar_slice(l, op, &mut out);
            FloatBuf::Owned(out)
        }
    }
}

fn combine_float_evals<'a>(
    left: FloatEval<'a>,
    op: DimArithOp,
    right: FloatEval<'a>,
) -> FloatEval<'static> {
    let nulls = NullBuffer::union(left.nulls.as_ref(), right.nulls.as_ref());
    let buf = match left.buf {
        FloatBuf::Owned(lv) => combine_owned_with_other(lv, op, right.buf),
        FloatBuf::Borrowed(ls) => combine_borrowed_with_other(ls, op, right.buf),
        FloatBuf::Scalar(l) => combine_scalar_with_other(l, op, right.buf),
    };
    FloatEval { buf, nulls }
}

fn negate_float_eval(eval: FloatEval<'_>) -> FloatEval<'static> {
    let buf = match eval.buf {
        FloatBuf::Scalar(v) => FloatBuf::Scalar(-v),
        FloatBuf::Owned(mut v) => {
            for x in &mut v {
                *x = -*x;
            }
            FloatBuf::Owned(v)
        }
        FloatBuf::Borrowed(s) => FloatBuf::Owned(s.iter().map(|&x| -x).collect()),
    };
    FloatEval {
        buf,
        nulls: eval.nulls,
    }
}

fn finish_float_eval(eval: FloatEval<'_>, len: usize) -> ArrayRef {
    let vals = match eval.buf {
        FloatBuf::Owned(v) => v,
        FloatBuf::Borrowed(s) => s.to_vec(),
        FloatBuf::Scalar(v) => vec![v; len],
    };
    Arc::new(Float64Array::new(vals.into(), eval.nulls))
}

#[derive(Clone, Copy)]
enum JoinRows<'a> {
    InnerContiguous {
        left_start: usize,
        right_rows: &'a [u32],
    },
    InnerFiltered {
        left_rows: &'a [u32],
        right_rows: &'a [u32],
    },
    Left {
        left_start: usize,
        matches: &'a [Option<u32>],
    },
}

fn eval_left_col<'a>(left_batch: &'a RecordBatch, col: usize, rows: JoinRows<'_>) -> FloatEval<'a> {
    let arr = left_batch
        .column(col)
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("Float64");
    match rows {
        JoinRows::InnerContiguous {
            left_start,
            right_rows,
        } => FloatEval {
            buf: FloatBuf::Borrowed(&arr.values()[left_start..left_start + right_rows.len()]),
            nulls: arr.nulls().map(|n| n.slice(left_start, right_rows.len())),
        },
        JoinRows::Left {
            left_start,
            matches,
        } => FloatEval {
            buf: FloatBuf::Borrowed(&arr.values()[left_start..left_start + matches.len()]),
            nulls: arr.nulls().map(|n| n.slice(left_start, matches.len())),
        },
        JoinRows::InnerFiltered { left_rows, .. } => gather_f64_dense(arr, left_rows),
    }
}

fn eval_right_col(right_batch: &RecordBatch, col: usize, rows: JoinRows<'_>) -> FloatEval<'static> {
    let arr = right_batch
        .column(col)
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("Float64");
    match rows {
        JoinRows::InnerContiguous { right_rows, .. }
        | JoinRows::InnerFiltered { right_rows, .. } => gather_f64_dense(arr, right_rows),
        JoinRows::Left { matches, .. } => gather_f64_opt(arr, matches),
    }
}

fn eval_float_expr<'a>(
    expr: &DimFloatExpr,
    left_batch: &'a RecordBatch,
    right_batch: &RecordBatch,
    rows: JoinRows<'_>,
) -> FloatEval<'a> {
    match expr {
        DimFloatExpr::LeftCol(col) => eval_left_col(left_batch, *col, rows),
        DimFloatExpr::RightCol(col) => eval_right_col(right_batch, *col, rows),
        DimFloatExpr::Lit(v) => FloatEval {
            buf: FloatBuf::Scalar(*v),
            nulls: None,
        },
        DimFloatExpr::Neg(inner) => {
            negate_float_eval(eval_float_expr(inner, left_batch, right_batch, rows))
        }
        DimFloatExpr::Binary { left, op, right } => {
            let l = eval_float_expr(left, left_batch, right_batch, rows);
            let r = eval_float_expr(right, left_batch, right_batch, rows);
            combine_float_evals(l, *op, r)
        }
    }
}

fn gather_utf8_non_null(arr: &StringArray, rows: &[u32]) -> Option<ArrayRef> {
    let src_offsets = arr.value_offsets();
    let src_data = arr.value_data();
    let total_bytes: usize = rows
        .iter()
        .map(|&r| {
            let i = r as usize;
            src_offsets[i + 1].as_usize() - src_offsets[i].as_usize()
        })
        .sum();
    i32::try_from(total_bytes).ok()?;
    let mut offsets = Vec::with_capacity(rows.len() + 1);
    let mut bytes = Vec::with_capacity(total_bytes);
    offsets.push(0_i32);
    for &r in rows {
        let i = r as usize;
        bytes
            .extend_from_slice(&src_data[src_offsets[i].as_usize()..src_offsets[i + 1].as_usize()]);
        offsets.push(i32::try_from(bytes.len()).expect("validated i32 byte length"));
    }
    Some(Arc::new(StringArray::new(
        OffsetBuffer::new(offsets.into()),
        Buffer::from_vec(bytes),
        None,
    )))
}

#[inline]
fn gather_prim_non_null<T: ArrowPrimitiveType>(col: &ArrayRef, rows: &[u32]) -> Option<ArrayRef> {
    let vals = col.as_any().downcast_ref::<PrimitiveArray<T>>()?.values();
    Some(Arc::new(PrimitiveArray::<T>::from_iter_values(
        rows.iter().map(|&r| vals[r as usize]),
    )))
}

fn gather_right_non_null(col: &ArrayRef, right_rows: &[u32]) -> Option<ArrayRef> {
    match col.data_type() {
        DataType::Utf8 => col
            .as_any()
            .downcast_ref::<StringArray>()
            .and_then(|arr| gather_utf8_non_null(arr, right_rows)),
        DataType::Float64 => gather_prim_non_null::<Float64Type>(col, right_rows),
        DataType::Int64 => gather_prim_non_null::<Int64Type>(col, right_rows),
        DataType::UInt64 => gather_prim_non_null::<UInt64Type>(col, right_rows),
        _ => None,
    }
}

fn gather_right_inner(col: &ArrayRef, right_rows: &[u32]) -> DataFusionResult<ArrayRef> {
    if col.null_count() == 0
        && let Some(built) = gather_right_non_null(col, right_rows)
    {
        return Ok(built);
    }
    let idx = UInt32Array::from_iter_values(right_rows.iter().copied());
    Ok(take(col.as_ref(), &idx, None)?)
}

#[derive(Clone, Copy)]
struct DimChunk {
    batch_idx: usize,
    start: usize,
    len: usize,
}

fn slice_left_col(left_batch: &RecordBatch, col: usize, chunk: DimChunk) -> ArrayRef {
    let array = left_batch.column(col);
    if chunk.start == 0 && chunk.len == left_batch.num_rows() {
        Arc::clone(array)
    } else {
        array.slice(chunk.start, chunk.len)
    }
}

fn eval_chunk_left(
    work: &DimJoinWork,
    chunk: DimChunk,
    schema: &SchemaRef,
) -> DataFusionResult<RecordBatch> {
    let left_batch = &work.left_batches[chunk.batch_idx];
    let matches = probe_left_slice(
        left_batch,
        work.left_key,
        chunk.start,
        chunk.len,
        &work.key_map,
    );
    let mut right_idx: Option<UInt32Array> = None;
    let join_rows = JoinRows::Left {
        left_start: chunk.start,
        matches: &matches,
    };
    let mut cols = Vec::with_capacity(work.outputs.len());
    for out in work.outputs.iter() {
        match out {
            DimOutput::LeftCol(i) => cols.push(slice_left_col(left_batch, *i, chunk)),
            DimOutput::RightCol(i) => {
                let idx = right_idx.get_or_insert_with(|| UInt32Array::from(matches.clone()));
                cols.push(take(work.right_batch.column(*i).as_ref(), idx, None)?);
            }
            DimOutput::FloatExpr(expr) => {
                let eval = eval_float_expr(expr, left_batch, &work.right_batch, join_rows);
                cols.push(finish_float_eval(eval, chunk.len));
            }
        }
    }
    Ok(RecordBatch::try_new(Arc::clone(schema), cols)?)
}

fn eval_periodic_inner_col(
    out: &DimOutput,
    work: &DimJoinWork,
    left_batch: &RecordBatch,
    chunk: DimChunk,
    cycle: &[u32],
    expanded: &mut Option<Vec<u32>>,
) -> DataFusionResult<ArrayRef> {
    match out {
        DimOutput::LeftCol(i) => Ok(slice_left_col(left_batch, *i, chunk)),
        DimOutput::FloatExpr(expr) => {
            if let Some(fused) = try_eval_fused_periodic(
                expr,
                left_batch,
                &work.right_batch,
                chunk.start,
                chunk.len,
                cycle,
            ) {
                return Ok(fused);
            }
            let right_rows = expanded.get_or_insert_with(|| expand_periodic_rows(cycle, chunk.len));
            let join_rows = JoinRows::InnerContiguous {
                left_start: chunk.start,
                right_rows,
            };
            let eval = eval_float_expr(expr, left_batch, &work.right_batch, join_rows);
            Ok(finish_float_eval(eval, chunk.len))
        }
        DimOutput::RightCol(i) => {
            let right_rows = expanded.get_or_insert_with(|| expand_periodic_rows(cycle, chunk.len));
            gather_right_inner(work.right_batch.column(*i), right_rows)
        }
    }
}

struct InnerColCtx<'a> {
    work: &'a DimJoinWork,
    left_batch: &'a RecordBatch,
    chunk: DimChunk,
    left_rows: &'a [u32],
    right_rows: &'a [u32],
    join_rows: JoinRows<'a>,
}

fn eval_inner_col(
    out: &DimOutput,
    ctx: &InnerColCtx<'_>,
    left_idx: &mut Option<UInt32Array>,
) -> DataFusionResult<ArrayRef> {
    let all_matched = matches!(ctx.join_rows, JoinRows::InnerContiguous { .. });
    match out {
        DimOutput::LeftCol(i) if all_matched => Ok(slice_left_col(ctx.left_batch, *i, ctx.chunk)),
        DimOutput::LeftCol(i) => {
            let idx = left_idx.get_or_insert_with(|| {
                UInt32Array::from_iter_values(ctx.left_rows.iter().copied())
            });
            Ok(take(ctx.left_batch.column(*i).as_ref(), idx, None)?)
        }
        DimOutput::RightCol(i) => {
            gather_right_inner(ctx.work.right_batch.column(*i), ctx.right_rows)
        }
        DimOutput::FloatExpr(expr) => {
            if let JoinRows::InnerContiguous {
                left_start,
                right_rows,
            } = ctx.join_rows
                && let Some(fused) = try_eval_fused_contiguous(
                    expr,
                    ctx.left_batch,
                    &ctx.work.right_batch,
                    left_start,
                    right_rows,
                )
            {
                return Ok(fused);
            }
            let eval = eval_float_expr(expr, ctx.left_batch, &ctx.work.right_batch, ctx.join_rows);
            Ok(finish_float_eval(eval, ctx.right_rows.len()))
        }
    }
}

fn eval_chunk_inner_rows(
    work: &DimJoinWork,
    left_batch: &RecordBatch,
    chunk: DimChunk,
    left_rows: &[u32],
    right_rows: &[u32],
    join_rows: JoinRows<'_>,
    schema: &SchemaRef,
) -> DataFusionResult<Option<RecordBatch>> {
    let ctx = InnerColCtx {
        work,
        left_batch,
        chunk,
        left_rows,
        right_rows,
        join_rows,
    };
    let mut left_idx = None;
    let cols = work
        .outputs
        .iter()
        .map(|out| eval_inner_col(out, &ctx, &mut left_idx))
        .collect::<DataFusionResult<Vec<_>>>()?;
    Ok(Some(RecordBatch::try_new(Arc::clone(schema), cols)?))
}

fn eval_chunk_inner(
    work: &DimJoinWork,
    chunk: DimChunk,
    schema: &SchemaRef,
) -> DataFusionResult<Option<RecordBatch>> {
    let left_batch = &work.left_batches[chunk.batch_idx];
    match probe_inner_slice(
        left_batch,
        work.left_key,
        chunk.start,
        chunk.len,
        &work.key_map,
    ) {
        InnerProbe::Empty => Ok(None),
        InnerProbe::PeriodicAllMatched(cycle) => {
            let mut expanded = None;
            let cols = work
                .outputs
                .iter()
                .map(|out| {
                    eval_periodic_inner_col(out, work, left_batch, chunk, &cycle, &mut expanded)
                })
                .collect::<DataFusionResult<Vec<_>>>()?;
            Ok(Some(RecordBatch::try_new(Arc::clone(schema), cols)?))
        }
        InnerProbe::AllMatched(right_rows) => {
            let join_rows = JoinRows::InnerContiguous {
                left_start: chunk.start,
                right_rows: &right_rows,
            };
            eval_chunk_inner_rows(work, left_batch, chunk, &[], &right_rows, join_rows, schema)
        }
        InnerProbe::Filtered {
            left_rows,
            right_rows,
        } => {
            let join_rows = JoinRows::InnerFiltered {
                left_rows: &left_rows,
                right_rows: &right_rows,
            };
            eval_chunk_inner_rows(
                work,
                left_batch,
                chunk,
                &left_rows,
                &right_rows,
                join_rows,
                schema,
            )
        }
    }
}

fn eval_chunk(
    work: &DimJoinWork,
    chunk: DimChunk,
    schema: &SchemaRef,
) -> DataFusionResult<Option<RecordBatch>> {
    if work.is_left_join {
        eval_chunk_left(work, chunk, schema).map(Some)
    } else {
        eval_chunk_inner(work, chunk, schema)
    }
}

fn build_chunks(batches: &[RecordBatch]) -> Vec<DimChunk> {
    let mut chunks = Vec::new();
    for (batch_idx, batch) in batches.iter().enumerate() {
        let rows = batch.num_rows();
        for start in (0..rows).step_by(CHUNK_ROWS) {
            chunks.push(DimChunk {
                batch_idx,
                start,
                len: CHUNK_ROWS.min(rows - start),
            });
        }
    }
    chunks
}

fn orient_equi_cols(
    join: &Join,
    a: &datafusion::common::Column,
    b: &datafusion::common::Column,
) -> Option<(usize, usize)> {
    let ls = join.left.schema();
    let rs = join.right.schema();
    if let (Ok(li), Ok(ri)) = (ls.index_of_column(a), rs.index_of_column(b)) {
        return Some((li, ri));
    }
    if let (Ok(li), Ok(ri)) = (ls.index_of_column(b), rs.index_of_column(a)) {
        return Some((li, ri));
    }
    None
}

fn extract_equi_indices(join: &Join) -> Option<(usize, usize)> {
    if let Some(filter) = &join.filter {
        if !join.on.is_empty() {
            return None;
        }
        let Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Eq,
            right,
        }) = unwrap_alias(filter)
        else {
            return None;
        };
        let (Expr::Column(a), Expr::Column(b)) = (unwrap_alias(left), unwrap_alias(right)) else {
            return None;
        };
        return orient_equi_cols(join, a, b);
    }
    let [(Expr::Column(lc), Expr::Column(rc))] = join.on.as_slice() else {
        return None;
    };
    orient_equi_cols(join, lc, rc)
}

fn resolve_join_keys(
    join: &Join,
    left: &SideSource<'_>,
    right: &SideSource<'_>,
) -> Option<(usize, usize, DimKeyKind)> {
    let (l_idx, r_idx) = extract_equi_indices(join)?;
    let left_key = left.col_map[l_idx];
    let right_key = right.col_map[r_idx];
    let l_dt = left.schema.field(left_key).data_type();
    let r_dt = right.schema.field(right_key).data_type();
    if l_dt != r_dt {
        return None;
    }
    let key_kind = key_kind_of(r_dt)?;
    Some((left_key, right_key, key_kind))
}

fn supported_join_type(join: &Join) -> Option<bool> {
    if join.null_equality != NullEquality::NullEqualsNothing {
        return None;
    }
    match join.join_type {
        JoinType::Inner => Some(false),
        JoinType::Left => Some(true),
        _ => None,
    }
}

fn concat_right_batch(right_input: &Batch) -> Option<RecordBatch> {
    let payload = right_input.table_payload().ok()?;
    let batch = if payload.batches().is_empty() {
        RecordBatch::new_empty(Arc::clone(payload.schema()))
    } else {
        concat_batches(payload.schema(), payload.batches()).ok()?
    };
    (batch.num_rows() <= MAX_DIM_ROWS).then_some(batch)
}

fn dim_lanes(left_batches: &[RecordBatch], partitions: usize) -> usize {
    let total_left: usize = left_batches.iter().map(RecordBatch::num_rows).sum();
    let num_chunks = build_chunks(left_batches).len();
    if total_left >= MIN_PARALLEL_ROWS && num_chunks >= 2 && partitions >= 2 {
        partitions.clamp(1, MAX_LANES).min(num_chunks)
    } else {
        1
    }
}

fn resolve_validated_join_keys(
    join: &Join,
    left: &SideSource<'_>,
    right: &SideSource<'_>,
    is_left_join: bool,
) -> Option<(usize, usize, DimKeyKind)> {
    let (left_key, right_key, key_kind) = resolve_join_keys(join, left, right)?;
    let ok = filters_are_key_not_null(left, left_key, !is_left_join)
        && filters_are_key_not_null(right, right_key, true);
    ok.then_some((left_key, right_key, key_kind))
}

impl DimensionJoin {
    pub(crate) fn spec<'a>(
        logical: &'a LogicalPlan,
        tables: &'a BTreeMap<String, Batch>,
        out_schema: &Schema,
    ) -> Option<(DimensionJoinSpec, &'a Batch, &'a Batch)> {
        let (proj_exprs, join) = match_join_plan(logical)?;
        let is_left_join = supported_join_type(join)?;
        let left = resolve_side(join.left.as_ref(), tables)?;
        let right = resolve_side(join.right.as_ref(), tables)?;
        if right.table.num_rows() > MAX_DIM_ROWS {
            return None;
        }
        let (left_key, right_key, key_kind) =
            resolve_validated_join_keys(join, &left, &right, is_left_join)?;
        let outputs = resolve_outputs(proj_exprs, join, &left, &right, out_schema)?;
        Some((
            DimensionJoinSpec {
                left_key,
                right_key,
                key_kind,
                is_left_join,
                outputs,
            },
            left.table,
            right.table,
        ))
    }

    pub(crate) fn try_new(
        spec: DimensionJoinSpec,
        left_input: &Batch,
        right_input: &Batch,
        partitions: usize,
        stop: &CancellationToken,
    ) -> Option<Self> {
        let left_payload = left_input.table_payload().ok()?;
        let right_batch = concat_right_batch(right_input)?;
        let key_map = build_key_map(&right_batch, spec.right_key, spec.key_kind, stop)?;
        let left_batches: Arc<[RecordBatch]> = left_payload.batches().to_vec().into();
        let lanes = dim_lanes(&left_batches, partitions);
        Some(Self {
            work: Arc::new(DimJoinWork {
                left_batches,
                right_batch,
                left_key: spec.left_key,
                key_map,
                is_left_join: spec.is_left_join,
                outputs: spec.outputs,
            }),
            lanes,
        })
    }

    pub(crate) fn parallelism(&self) -> usize {
        self.lanes
    }

    pub(crate) fn execute(
        &self,
        schema: SchemaRef,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let chunks = build_chunks(&self.work.left_batches);
        if self.lanes >= 2 && chunks.len() >= 2 {
            return self.execute_parallel(schema, &chunks, metrics);
        }
        let timer = metrics.elapsed_compute().timer();
        let mut records = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            match eval_chunk(&self.work, chunk, &schema) {
                Ok(Some(batch)) => {
                    metrics.record_output(batch.num_rows());
                    records.push(Ok(batch));
                }
                Ok(None) => {}
                Err(err) => {
                    records.push(Err(err));
                    break;
                }
            }
        }
        timer.done();
        Box::pin(RecordBatchStreamAdapter::new(schema, stream::iter(records)))
    }

    fn execute_parallel(
        &self,
        schema: SchemaRef,
        chunks: &[DimChunk],
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let per_group = chunks.len().div_ceil(self.lanes).max(1);
        let groups: Vec<Vec<DimChunk>> =
            chunks.chunks(per_group).map(<[DimChunk]>::to_vec).collect();
        let work = Arc::clone(&self.work);
        let out_schema = Arc::clone(&schema);
        let metrics = Arc::new(metrics);
        let lanes = self.lanes;
        let stream = stream::iter(groups)
            .map(move |group| {
                let work = Arc::clone(&work);
                let out_schema = Arc::clone(&out_schema);
                let metrics = Arc::clone(&metrics);
                async move {
                    SpawnedTask::spawn_blocking(move || {
                        let timer = metrics.elapsed_compute().timer();
                        let mut out = Vec::with_capacity(group.len());
                        for chunk in group {
                            if let Some(batch) = eval_chunk(&work, chunk, &out_schema)? {
                                metrics.record_output(batch.num_rows());
                                out.push(batch);
                            }
                        }
                        timer.done();
                        Ok::<Vec<RecordBatch>, DataFusionError>(out)
                    })
                    .await
                    .map_err(|e| DataFusionError::Execution(e.to_string()))?
                }
            })
            .buffered(lanes)
            .flat_map(|res| match res {
                Ok(batches) => stream::iter(batches.into_iter().map(Ok).collect::<Vec<_>>()),
                Err(err) => stream::iter(vec![Err(err)]),
            });
        Box::pin(RecordBatchStreamAdapter::new(schema, stream))
    }
}
