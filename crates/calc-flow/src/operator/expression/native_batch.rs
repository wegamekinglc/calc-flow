//! Direct vectorized, chunk-parallel batch evaluator for row-local
//! `ExpressionOperator` queries without `DataFusion` session or SQL planning.

use std::{ops::Range, sync::Arc};

use datafusion::{
    arrow::{array::ArrayRef, datatypes::SchemaRef, record_batch::RecordBatch},
    sql::sqlparser::ast::Expr,
};

use super::projection::{row_local_select, row_local_select_for_alias};
use crate::{
    Batch, Result,
    datafusion::{MAX_SQL_RESULT_BYTES, MAX_SQL_RESULT_ROWS, bounded_sql_batch_size},
    expression::ValidatedQuery,
};

mod bind;
pub(crate) mod chain;
pub(crate) mod eval;
pub(crate) mod ir;
pub(crate) mod multi_output;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_stage32;

use bind::{bind_template, parse_select_item};
use eval::{
    EvalFallback, FastMaskedFilter, FilterSelection, eval_bool_expr_selected, eval_bool_expr_slice,
    eval_f32_expr_selected, eval_f32_expr_slice, eval_filter_selection, eval_float_expr_selected,
    eval_float_expr_slice, eval_i32_expr_selected, eval_i32_expr_slice, eval_int_expr_selected,
    eval_int_expr_slice, eval_utf8_expr_selected, eval_utf8_expr_slice, filter_pass_through,
    try_eval_fast_masked_filter, try_eval_fast_masked_filter_group,
};
use ir::{BoolExpr, BoundNativeExpr, OutputCol, float_has_heavy_op};

/// Keeps each 64-bit output vector at 64 KiB (strictly below glibc's 128 KiB
/// `M_MMAP_THRESHOLD`) so warm runs stay L2-resident without kernel page faults.
const CHUNK_ROWS: usize = 8_192;
/// Coalesces four 8,192-row fast-masked filter chunks (32,768 input rows, ~64 KiB
/// per column at 25% selectivity) so output batches stay heap-resident while
/// cutting Arrow chunk fragmentation 4x.
const FAST_FILTER_GROUP_CHUNKS: usize = 4;
/// Streaming 1-lane sync projection chunk size (512 KiB per f64 column): keeps
/// multi-batch 10M streams off large-mmap page faults while cutting 1M Arrow
/// `RecordBatch` export fragmentation by 8x (16 vs 123 batches).
const STREAM_SYNC_CHUNK_ROWS: usize = 65_536;
const PROJ_MIN_PARALLEL_ROWS: usize = 131_072;
const FILTER_MIN_PARALLEL_ROWS: usize = 65_536;
const LIGHT_ROWS_PER_LANE: usize = 262_144;
const HEAVY_ROWS_PER_LANE: usize = 65_536;
const MAX_LANES: usize = 8;

#[derive(Clone, Debug)]
enum AstSelectItem {
    Wildcard,
    Expr { expr: Box<Expr>, alias: String },
}

/// Pre-parsed row-local SQL select + optional filter captured at operator construction.
#[derive(Clone, Debug)]
pub(crate) struct NativeExprTemplate {
    items: Vec<AstSelectItem>,
    filter: Option<Expr>,
}

impl NativeExprTemplate {
    pub(crate) fn from_query(query: &ValidatedQuery) -> Option<Self> {
        let select = row_local_select(query.sql_statement()?)?;
        Self::from_select(select, "input")
    }

    pub(crate) fn from_query_for_alias(query: &ValidatedQuery, alias: &str) -> Option<Self> {
        let select = row_local_select_for_alias(query.sql_statement()?, alias)?;
        Self::from_select(select, alias)
    }

    fn from_select(select: &datafusion::sql::sqlparser::ast::Select, alias: &str) -> Option<Self> {
        let items: Vec<AstSelectItem> = select
            .projection
            .iter()
            .map(|item| parse_select_item(item, alias))
            .collect::<Option<Vec<_>>>()?;
        if items.is_empty() {
            return None;
        }
        Some(Self {
            items,
            filter: select.selection.clone(),
        })
    }

    /// Pre-binds this template once for synchronous 1-lane streaming execution.
    pub(crate) fn try_bind_sync(
        &self,
        input: &SchemaRef,
        expected_output: Option<&SchemaRef>,
    ) -> Option<BoundNativeExpr> {
        bind_template(self, input, expected_output).map(|b| b.for_lanes(1))
    }

    /// Executes `batch` directly if every expression binds to the native IR and
    /// succeeds without domain edge cases; returns `Ok(None)` to fall back.
    pub(super) async fn try_execute_async(
        &self,
        batch: &Batch,
        expected_output: Option<&SchemaRef>,
        workers: usize,
    ) -> Result<Option<(Batch, usize)>> {
        let table = batch.table_payload()?;
        let Some(bound) = bind_template(self, table.schema(), expected_output) else {
            return Ok(None);
        };
        let records = table.batches();
        let total_rows = batch.num_rows();
        let lanes = choose_lanes(&bound, total_rows, workers);
        let bound = bound.for_lanes(lanes);
        let produced = if lanes >= 2 {
            execute_parallel_async(Arc::new(bound), Arc::from(records), lanes).await
        } else {
            execute_serial(&bound, records)
        };
        let Ok((mut out_records, schema)) = produced else {
            return Ok(None);
        };
        if out_records.is_empty() {
            out_records.push(RecordBatch::new_empty(schema));
        }
        if !within_sql_limits(&out_records) {
            return Ok(None);
        }
        let output = Batch::table(out_records, batch.metadata().clone())?;
        Ok(Some((output.with_source_cursor(None), lanes)))
    }
}

impl BoundNativeExpr {
    /// Synchronously executes a pre-bound native expression on one streaming
    /// batch, returning `Ok(None)` on domain fallback or SQL size limit overflow.
    pub(crate) fn try_execute_sync(&self, batch: &Batch) -> Result<Option<Batch>> {
        let table = batch.table_payload()?;
        let chunk_rows = if self.filter.is_some() {
            CHUNK_ROWS
        } else {
            STREAM_SYNC_CHUNK_ROWS
        };
        let Ok((mut out_records, schema)) = execute_serial_with(self, table.batches(), chunk_rows)
        else {
            return Ok(None);
        };
        if out_records.is_empty() {
            out_records.push(RecordBatch::new_empty(schema));
        }
        if !within_sql_limits(&out_records) {
            return Ok(None);
        }
        let output = Batch::table(out_records, batch.metadata().clone())?;
        Ok(Some(output))
    }

    /// Executes a pre-bound native expression across parallel lanes when the
    /// batch and worker count justify it; returns `Ok(None)` to stay serial.
    pub(crate) async fn try_execute_parallel_async(
        self: &Arc<Self>,
        batch: &Batch,
        workers: usize,
    ) -> Result<Option<Batch>> {
        let lanes = choose_lanes(self, batch.num_rows(), workers);
        if lanes < 2 {
            return Ok(None);
        }
        let table = batch.table_payload()?;
        let Ok((mut out_records, schema)) =
            execute_parallel_async(Arc::clone(self), Arc::from(table.batches()), lanes).await
        else {
            return Ok(None);
        };
        if out_records.is_empty() {
            out_records.push(RecordBatch::new_empty(schema));
        }
        if !within_sql_limits(&out_records) {
            return Ok(None);
        }
        let output = Batch::table(out_records, batch.metadata().clone())?;
        Ok(Some(output))
    }
}

fn is_heavy_workload(bound: &BoundNativeExpr) -> bool {
    if bound.filter.is_some() {
        return true;
    }
    let computed = bound
        .cols
        .iter()
        .filter(|col| !matches!(col, OutputCol::PassThrough(_)))
        .count();
    computed >= 2
        || bound
            .cols
            .iter()
            .any(|col| matches!(col, OutputCol::Float(expr) if float_has_heavy_op(expr)))
}

fn choose_lanes(bound: &BoundNativeExpr, total_rows: usize, workers: usize) -> usize {
    let cap = workers.clamp(1, MAX_LANES);
    if cap <= 1 {
        return 1;
    }
    let min_par = if bound.filter.is_some() {
        FILTER_MIN_PARALLEL_ROWS
    } else {
        PROJ_MIN_PARALLEL_ROWS
    };
    if total_rows < min_par {
        return 1;
    }
    let rows_per_lane = if is_heavy_workload(bound) {
        HEAVY_ROWS_PER_LANE
    } else {
        LIGHT_ROWS_PER_LANE
    };
    total_rows.div_ceil(rows_per_lane).clamp(1, cap)
}

fn within_sql_limits(records: &[RecordBatch]) -> bool {
    records
        .iter()
        .try_fold((0, 0), |(rows, bytes), record| {
            bounded_sql_batch_size(
                rows,
                bytes,
                record,
                MAX_SQL_RESULT_ROWS,
                MAX_SQL_RESULT_BYTES,
            )
        })
        .is_ok()
}

fn eval_unfiltered_col(
    col: &OutputCol,
    batch: &RecordBatch,
    range: &Range<usize>,
    full: bool,
) -> std::result::Result<ArrayRef, EvalFallback> {
    match col {
        OutputCol::PassThrough(idx) => {
            let src = batch.column(*idx);
            Ok(if full {
                Arc::clone(src)
            } else {
                src.slice(range.start, range.len())
            })
        }
        OutputCol::Float(expr) => eval_float_expr_slice(expr, batch, range),
        OutputCol::Float32(expr) => eval_f32_expr_slice(expr, batch, range),
        OutputCol::Int(expr) => eval_int_expr_slice(expr, batch, range),
        OutputCol::Int32(expr) => eval_i32_expr_slice(expr, batch, range),
        OutputCol::Bool(expr) => eval_bool_expr_slice(expr, batch, range),
        OutputCol::Utf8(expr) => eval_utf8_expr_slice(expr, batch, range),
    }
}

fn eval_unfiltered_chunk(
    bound: &BoundNativeExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> std::result::Result<RecordBatch, EvalFallback> {
    let full = range.start == 0 && range.end == batch.num_rows();
    let mut grouped = bound
        .multi_output
        .as_ref()
        .and_then(|plan| plan.evaluate(batch, range))
        .unwrap_or_default()
        .into_iter()
        .peekable();
    let arrays = bound
        .cols
        .iter()
        .enumerate()
        .map(|(position, col)| {
            if let Some((_, array)) = grouped.next_if(|(index, _)| *index == position) {
                Ok(array)
            } else {
                eval_unfiltered_col(col, batch, range, full)
            }
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    RecordBatch::try_new(Arc::clone(&bound.schema), arrays).map_err(|_| EvalFallback)
}

fn eval_filtered_col(
    col: &OutputCol,
    batch: &RecordBatch,
    selection: &mut FilterSelection,
) -> std::result::Result<ArrayRef, EvalFallback> {
    match col {
        OutputCol::PassThrough(idx) => filter_pass_through(batch.column(*idx), selection),
        OutputCol::Float(expr) => eval_float_expr_selected(expr, batch, &selection.indices),
        OutputCol::Float32(expr) => eval_f32_expr_selected(expr, batch, &selection.indices),
        OutputCol::Int(expr) => eval_int_expr_selected(expr, batch, &selection.indices),
        OutputCol::Int32(expr) => eval_i32_expr_selected(expr, batch, &selection.indices),
        OutputCol::Bool(expr) => eval_bool_expr_selected(expr, batch, &selection.indices),
        OutputCol::Utf8(expr) => eval_utf8_expr_selected(expr, batch, &selection.indices),
    }
}

fn collect_pass_through_cols(cols: &[OutputCol]) -> Option<Vec<usize>> {
    if cols.len() > 4 {
        return None;
    }
    cols.iter()
        .map(|c| match c {
            OutputCol::PassThrough(idx) => Some(*idx),
            _ => None,
        })
        .collect()
}

fn eval_filtered_chunk(
    bound: &BoundNativeExpr,
    pred: &BoolExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> std::result::Result<Option<RecordBatch>, EvalFallback> {
    if let Some(pass_cols) = collect_pass_through_cols(&bound.cols) {
        match try_eval_fast_masked_filter(pred, &pass_cols, batch, range) {
            FastMaskedFilter::Empty => return Ok(None),
            FastMaskedFilter::Matched(arrays) => {
                return RecordBatch::try_new(Arc::clone(&bound.schema), arrays)
                    .map(Some)
                    .map_err(|_| EvalFallback);
            }
            FastMaskedFilter::Unsupported => {}
        }
    }
    let mut selection = eval_filter_selection(pred, batch, range)?;
    if selection.is_empty() {
        return Ok(None);
    }
    let mut arrays = Vec::with_capacity(bound.cols.len());
    for col in &bound.cols {
        arrays.push(eval_filtered_col(col, batch, &mut selection)?);
    }
    RecordBatch::try_new(Arc::clone(&bound.schema), arrays)
        .map(Some)
        .map_err(|_| EvalFallback)
}

pub(super) fn eval_chunk(
    bound: &BoundNativeExpr,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> std::result::Result<Option<RecordBatch>, EvalFallback> {
    match &bound.filter {
        Some(pred) => eval_filtered_chunk(bound, pred, batch, range),
        None => eval_unfiltered_chunk(bound, batch, range).map(Some),
    }
}

pub(super) fn build_chunks_with(
    records: &[RecordBatch],
    chunk_rows: usize,
) -> Vec<(usize, Range<usize>)> {
    let mut chunks = Vec::new();
    for (b_idx, batch) in records.iter().enumerate() {
        let rows = batch.num_rows();
        for start in (0..rows).step_by(chunk_rows) {
            chunks.push((b_idx, start..(start + chunk_rows).min(rows)));
        }
    }
    chunks
}

pub(super) fn build_chunks(records: &[RecordBatch]) -> Vec<(usize, Range<usize>)> {
    build_chunks_with(records, CHUNK_ROWS)
}

fn contiguous_batch_range(slices: &[(usize, Range<usize>)]) -> Option<(usize, Range<usize>)> {
    let (batch_idx, first) = slices.first()?;
    let mut end = first.end;
    for (bi, range) in &slices[1..] {
        if *bi != *batch_idx || range.start != end {
            return None;
        }
        end = range.end;
    }
    Some((*batch_idx, first.start..end))
}

fn try_eval_fast_sub_group(
    bound: &BoundNativeExpr,
    pred: &BoolExpr,
    pass_cols: &[usize],
    records: &[RecordBatch],
    sub: &[(usize, Range<usize>)],
) -> Option<std::result::Result<Option<RecordBatch>, EvalFallback>> {
    let result = match contiguous_batch_range(sub) {
        Some((bi, range)) => try_eval_fast_masked_filter(pred, pass_cols, &records[bi], &range),
        None => try_eval_fast_masked_filter_group(pred, pass_cols, records, sub),
    };
    match result {
        FastMaskedFilter::Unsupported => None,
        FastMaskedFilter::Empty => Some(Ok(None)),
        FastMaskedFilter::Matched(arrays) => Some(
            RecordBatch::try_new(Arc::clone(&bound.schema), arrays)
                .map(Some)
                .map_err(|_| EvalFallback),
        ),
    }
}

fn try_eval_fast_groups(
    bound: &BoundNativeExpr,
    records: &[RecordBatch],
    group: &[(usize, Range<usize>)],
) -> Option<std::result::Result<Vec<RecordBatch>, EvalFallback>> {
    let pred = bound.filter.as_ref()?;
    let pass_cols = collect_pass_through_cols(&bound.cols)?;
    let mut out = Vec::with_capacity(group.len().div_ceil(FAST_FILTER_GROUP_CHUNKS));
    for sub in group.chunks(FAST_FILTER_GROUP_CHUNKS) {
        match try_eval_fast_sub_group(bound, pred, &pass_cols, records, sub)? {
            Ok(Some(rec)) => out.push(rec),
            Ok(None) => {}
            Err(err) => return Some(Err(err)),
        }
    }
    Some(Ok(out))
}

fn execute_serial_with(
    bound: &BoundNativeExpr,
    records: &[RecordBatch],
    chunk_rows: usize,
) -> std::result::Result<(Vec<RecordBatch>, SchemaRef), EvalFallback> {
    let chunks = build_chunks_with(records, chunk_rows);
    if let Some(fast) = try_eval_fast_groups(bound, records, &chunks) {
        return fast.map(|out| (out, Arc::clone(&bound.schema)));
    }
    let mut out = Vec::with_capacity(chunks.len());
    for (b_idx, range) in chunks {
        if let Some(rec) = eval_chunk(bound, &records[b_idx], &range)? {
            out.push(rec);
        }
    }
    Ok((out, Arc::clone(&bound.schema)))
}

fn execute_serial(
    bound: &BoundNativeExpr,
    records: &[RecordBatch],
) -> std::result::Result<(Vec<RecordBatch>, SchemaRef), EvalFallback> {
    execute_serial_with(bound, records, CHUNK_ROWS)
}

async fn execute_parallel_async(
    bound: Arc<BoundNativeExpr>,
    records: Arc<[RecordBatch]>,
    lanes: usize,
) -> std::result::Result<(Vec<RecordBatch>, SchemaRef), EvalFallback> {
    let chunks = build_chunks(&records);
    if chunks.len() < 2 {
        return execute_serial(&bound, &records);
    }
    let worker_count = lanes.min(chunks.len());
    let per_worker = chunks.len().div_ceil(worker_count);
    let groups: Vec<Vec<(usize, Range<usize>)>> = chunks
        .chunks(per_worker)
        .map(<[(usize, Range<usize>)]>::to_vec)
        .collect();
    let handles: Vec<_> = groups
        .into_iter()
        .map(|group| {
            let bound = Arc::clone(&bound);
            let records = Arc::clone(&records);
            tokio::task::spawn_blocking(move || eval_chunk_group(&bound, &records, &group))
        })
        .collect();
    let mut out = Vec::with_capacity(chunks.len());
    for handle in handles {
        let part = handle.await.map_err(|_| EvalFallback)??;
        out.extend(part);
    }
    Ok((out, Arc::clone(&bound.schema)))
}

fn eval_chunk_group(
    bound: &BoundNativeExpr,
    records: &[RecordBatch],
    group: &[(usize, Range<usize>)],
) -> std::result::Result<Vec<RecordBatch>, EvalFallback> {
    if let Some(fast) = try_eval_fast_groups(bound, records, group) {
        return fast;
    }
    let mut local = Vec::with_capacity(group.len());
    for (b_idx, range) in group {
        if let Some(rec) = eval_chunk(bound, &records[*b_idx], range)? {
            local.push(rec);
        }
    }
    Ok(local)
}
