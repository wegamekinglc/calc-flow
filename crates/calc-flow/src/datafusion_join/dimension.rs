//! Parallel read-only hash-lookup executor for small-dimension `INNER`/`LEFT`
//! joins on a single non-null unique `Utf8`/`Int64`/`UInt64` right key
//! (`<= 65_536` rows). Falls back cleanly to `DataFusion` on duplicate right
//! keys, nullable right keys, or unsupported projections.

use std::{collections::BTreeMap, sync::Arc};

use ahash::RandomState;
use datafusion::{
    arrow::{
        array::{
            Array, ArrayRef, BooleanBufferBuilder, Float64Array, Int64Array, StringArray,
            UInt32Array, UInt64Array,
        },
        buffer::NullBuffer,
        compute::{concat_batches, take},
        datatypes::{DataType, Schema, SchemaRef},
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

const MAX_DIM_ROWS: usize = 65_536;
const CHUNK_ROWS: usize = 8_192;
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
    Utf8(HashMap<String, u32, RandomState>),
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
    let mut map = HashMap::with_capacity_and_hasher(arr.len(), RandomState::new());
    for row in 0..arr.len() {
        if row.is_multiple_of(4096) && stop.is_cancelled() {
            return None;
        }
        let idx = u32::try_from(row).ok()?;
        if map.insert(arr.value(row).to_owned(), idx).is_some() {
            return None;
        }
    }
    Some(DimKeyMap::Utf8(map))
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

fn probe_utf8(
    arr: &StringArray,
    start: usize,
    len: usize,
    map: &HashMap<String, u32, RandomState>,
) -> Vec<Option<u32>> {
    let has_nulls = arr.null_count() != 0;
    (start..start + len)
        .map(|row| {
            (!has_nulls || arr.is_valid(row))
                .then(|| map.get(arr.value(row)).copied())
                .flatten()
        })
        .collect()
}

fn probe_prim<K: Copy + Eq + std::hash::Hash>(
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
        DimKeyMap::Utf8(map) => probe_utf8(
            col.as_any().downcast_ref::<StringArray>().expect("Utf8"),
            start,
            len,
            map,
        ),
        DimKeyMap::Int64(map) => {
            let arr = col.as_any().downcast_ref::<Int64Array>().expect("Int64");
            probe_prim(arr.values(), arr.nulls(), start, len, map)
        }
        DimKeyMap::UInt64(map) => {
            let arr = col.as_any().downcast_ref::<UInt64Array>().expect("UInt64");
            probe_prim(arr.values(), arr.nulls(), start, len, map)
        }
    }
}

fn apply_dim_arith(op: DimArithOp, l: f64, r: f64) -> f64 {
    match op {
        DimArithOp::Add => l + r,
        DimArithOp::Sub => l - r,
        DimArithOp::Mul => l * r,
        DimArithOp::Div => l / r,
    }
}

fn read_f64_cell(batch: &RecordBatch, col: usize, row: usize) -> Option<f64> {
    let arr = batch
        .column(col)
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("Float64");
    arr.is_valid(row).then(|| arr.value(row))
}

fn eval_binary_at(
    left: &DimFloatExpr,
    op: DimArithOp,
    right: &DimFloatExpr,
    left_batch: &RecordBatch,
    right_batch: &RecordBatch,
    left_row: usize,
    right_row: Option<u32>,
) -> Option<f64> {
    let l = eval_float_at(left, left_batch, right_batch, left_row, right_row)?;
    let r = eval_float_at(right, left_batch, right_batch, left_row, right_row)?;
    Some(apply_dim_arith(op, l, r))
}

fn eval_float_at(
    expr: &DimFloatExpr,
    left_batch: &RecordBatch,
    right_batch: &RecordBatch,
    left_row: usize,
    right_row: Option<u32>,
) -> Option<f64> {
    match expr {
        DimFloatExpr::LeftCol(col) => read_f64_cell(left_batch, *col, left_row),
        DimFloatExpr::RightCol(col) => {
            right_row.and_then(|r| read_f64_cell(right_batch, *col, r as usize))
        }
        DimFloatExpr::Lit(v) => Some(*v),
        DimFloatExpr::Neg(inner) => {
            eval_float_at(inner, left_batch, right_batch, left_row, right_row).map(|v| -v)
        }
        DimFloatExpr::Binary { left, op, right } => eval_binary_at(
            left,
            *op,
            right,
            left_batch,
            right_batch,
            left_row,
            right_row,
        ),
    }
}

fn eval_expr_left_join(
    expr: &DimFloatExpr,
    left_batch: &RecordBatch,
    right_batch: &RecordBatch,
    start: usize,
    matches: &[Option<u32>],
) -> ArrayRef {
    let len = matches.len();
    let mut vals = Vec::with_capacity(len);
    let mut valid: Option<BooleanBufferBuilder> = None;
    for (offset, &hit) in matches.iter().enumerate() {
        if let Some(v) = eval_float_at(expr, left_batch, right_batch, start + offset, hit) {
            vals.push(v);
            if let Some(mask) = valid.as_mut() {
                mask.append(true);
            }
        } else {
            vals.push(0.0);
            let mask = valid.get_or_insert_with(|| {
                let mut m = BooleanBufferBuilder::new(len);
                m.append_n(offset, true);
                m
            });
            mask.append(false);
        }
    }
    let nulls = valid.map(|mut m| NullBuffer::new(m.finish()));
    Arc::new(Float64Array::new(vals.into(), nulls))
}

fn eval_expr_inner_join(
    expr: &DimFloatExpr,
    left_batch: &RecordBatch,
    right_batch: &RecordBatch,
    left_rows: &[u32],
    right_rows: &[u32],
) -> ArrayRef {
    let len = left_rows.len();
    let mut vals = Vec::with_capacity(len);
    let mut valid: Option<BooleanBufferBuilder> = None;
    for offset in 0..len {
        let lr = left_rows[offset] as usize;
        let rr = Some(right_rows[offset]);
        if let Some(v) = eval_float_at(expr, left_batch, right_batch, lr, rr) {
            vals.push(v);
            if let Some(mask) = valid.as_mut() {
                mask.append(true);
            }
        } else {
            vals.push(0.0);
            let mask = valid.get_or_insert_with(|| {
                let mut m = BooleanBufferBuilder::new(len);
                m.append_n(offset, true);
                m
            });
            mask.append(false);
        }
    }
    let nulls = valid.map(|mut m| NullBuffer::new(m.finish()));
    Arc::new(Float64Array::new(vals.into(), nulls))
}

#[derive(Clone, Copy)]
struct DimChunk {
    batch_idx: usize,
    start: usize,
    len: usize,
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
    let right_idx = UInt32Array::from(matches.clone());
    let mut cols = Vec::with_capacity(work.outputs.len());
    for out in work.outputs.iter() {
        match out {
            DimOutput::LeftCol(i) => cols.push(left_batch.column(*i).slice(chunk.start, chunk.len)),
            DimOutput::RightCol(i) => {
                cols.push(take(
                    work.right_batch.column(*i).as_ref(),
                    &right_idx,
                    None,
                )?);
            }
            DimOutput::FloatExpr(expr) => {
                cols.push(eval_expr_left_join(
                    expr,
                    left_batch,
                    &work.right_batch,
                    chunk.start,
                    &matches,
                ));
            }
        }
    }
    Ok(RecordBatch::try_new(Arc::clone(schema), cols)?)
}

fn collect_inner_matches(matches: Vec<Option<u32>>, start: usize) -> (Vec<u32>, Vec<u32>) {
    let mut left_rows = Vec::with_capacity(matches.len());
    let mut right_rows = Vec::with_capacity(matches.len());
    for (offset, hit) in matches.into_iter().enumerate() {
        if let Some(rr) = hit {
            left_rows.push(u32::try_from(start + offset).expect("row fits u32"));
            right_rows.push(rr);
        }
    }
    (left_rows, right_rows)
}

fn eval_inner_output(
    out: &DimOutput,
    left_batch: &RecordBatch,
    right_batch: &RecordBatch,
    left_idx: &UInt32Array,
    right_idx: &UInt32Array,
    left_rows: &[u32],
    right_rows: &[u32],
) -> DataFusionResult<ArrayRef> {
    match out {
        DimOutput::LeftCol(i) => Ok(take(left_batch.column(*i).as_ref(), left_idx, None)?),
        DimOutput::RightCol(i) => Ok(take(right_batch.column(*i).as_ref(), right_idx, None)?),
        DimOutput::FloatExpr(expr) => Ok(eval_expr_inner_join(
            expr,
            left_batch,
            right_batch,
            left_rows,
            right_rows,
        )),
    }
}

fn eval_chunk_inner(
    work: &DimJoinWork,
    chunk: DimChunk,
    schema: &SchemaRef,
) -> DataFusionResult<Option<RecordBatch>> {
    let left_batch = &work.left_batches[chunk.batch_idx];
    let matches = probe_left_slice(
        left_batch,
        work.left_key,
        chunk.start,
        chunk.len,
        &work.key_map,
    );
    let (left_rows, right_rows) = collect_inner_matches(matches, chunk.start);
    if left_rows.is_empty() {
        return Ok(None);
    }
    let left_idx = UInt32Array::from(left_rows.clone());
    let right_idx = UInt32Array::from(right_rows.clone());
    let cols = work
        .outputs
        .iter()
        .map(|out| {
            eval_inner_output(
                out,
                left_batch,
                &work.right_batch,
                &left_idx,
                &right_idx,
                &left_rows,
                &right_rows,
            )
        })
        .collect::<DataFusionResult<Vec<_>>>()?;
    Ok(Some(RecordBatch::try_new(Arc::clone(schema), cols)?))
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
        let work = Arc::clone(&self.work);
        let out_schema = Arc::clone(&schema);
        let stream = stream::iter(chunks).filter_map(move |chunk| {
            let work = Arc::clone(&work);
            let out_schema = Arc::clone(&out_schema);
            let metrics = metrics.clone();
            async move {
                let timer = metrics.elapsed_compute().timer();
                let res = eval_chunk(&work, chunk, &out_schema);
                timer.done();
                match res {
                    Ok(Some(batch)) => {
                        metrics.record_output(batch.num_rows());
                        Some(Ok(batch))
                    }
                    Ok(None) => None,
                    Err(err) => Some(Err(err)),
                }
            }
        });
        Box::pin(RecordBatchStreamAdapter::new(schema, stream))
    }

    fn execute_parallel(
        &self,
        schema: SchemaRef,
        chunks: &[DimChunk],
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let per_group = chunks.len().div_ceil(self.lanes * 2).max(1);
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
