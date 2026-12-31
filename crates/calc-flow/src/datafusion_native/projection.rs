//! Native single-pass vectorized projection and infallible `WHERE` filter
//! execution for single-table batch SQL.

use std::{collections::BTreeMap, ops::Range, sync::Arc};

use datafusion::{
    arrow::{
        array::{Array, ArrayRef, AsArray, BooleanBufferBuilder, Float64Array},
        buffer::{NullBuffer, ScalarBuffer},
        datatypes::{Float64Type, Schema, SchemaRef},
        record_batch::RecordBatch,
    },
    common::{DataFusionError, Result as DataFusionResult, runtime::SpawnedTask},
    logical_expr::{Expr, LogicalPlan, TableScan},
    physical_plan::{
        SendableRecordBatchStream, metrics::BaselineMetrics, stream::RecordBatchStreamAdapter,
    },
};
use futures::{StreamExt, stream};

use crate::{
    Batch,
    operator::expression::native_batch::{
        eval::{
            FastMaskedFilter, FilterSelection, eval_bool_expr_selected, eval_bool_expr_slice,
            eval_f32_expr_selected, eval_f32_expr_slice, eval_filter_selection,
            eval_float_expr_selected, eval_float_expr_slice, eval_i32_expr_selected,
            eval_i32_expr_slice, eval_int_expr_selected, eval_int_expr_slice,
            eval_uint_expr_selected, eval_uint_expr_slice, eval_utf8_expr_selected,
            eval_utf8_expr_slice, filter_pass_through, try_eval_fast_masked_filter,
            try_eval_fast_masked_filter_group,
        },
        ir::{
            BoolExpr, Float32Expr, FloatExpr, Int32Expr, IntExpr, UIntExpr, Utf8Expr,
            float_has_heavy_op,
        },
        multi_output::MultiOutput,
    },
};

#[path = "projection_parse.rs"]
pub(super) mod parse;

use parse::{column_index, parse_filters, resolve_column};

/// Keeps each filtered or multi-output `Float64Array` at 64 KiB (below glibc
/// `M_MMAP_THRESHOLD`) so warm runs stay L2-resident without kernel page faults.
const SQL_CHUNK_ROWS: usize = 8_192;
/// Unfiltered projections use 16,000-row chunks (128,000 B per `Float64Array`,
/// strictly below glibc's 128 KiB `M_MMAP_THRESHOLD` and an exact divisor of
/// 64,000-row input batches) to halve Arrow C-Data export fragmentation without
/// triggering kernel `mmap`/`munmap` zero-page faults.
const PROJ_CHUNK_ROWS: usize = 16_000;
/// Bounds each coalesced fast-masked filter output below glibc's 128 KiB
/// `M_MMAP_THRESHOLD` (4 chunks = 32,768 input rows, ~64 KiB/col at 25% pass rate)
/// so 10M serial scans stay heap-resident without kernel zero-page faults.
const FAST_FILTER_GROUP_CHUNKS: usize = 4;
const MIN_PARALLEL_ROWS: usize = 65_536;
const LIGHT_PROJ_MIN_PARALLEL_ROWS: usize = 1_500_000;
const LIGHT_PROJ_ROWS_PER_LANE: usize = 500_000;
const MAX_LANES: usize = 8;

#[derive(Clone, Copy, Debug)]
enum AffineOp {
    MulAdd(f64, f64),
    MulSub(f64, f64),
    Mul(f64),
    Add(f64),
    Sub(f64),
}

impl AffineOp {
    fn eval_slice(self, source: &Float64Array, range: &Range<usize>) -> ArrayRef {
        let values = &source.values()[range.clone()];
        let out: Vec<f64> = match self {
            Self::MulAdd(factor, offset) => values.iter().map(|&v| v * factor + offset).collect(),
            Self::MulSub(factor, offset) => values.iter().map(|&v| v * factor - offset).collect(),
            Self::Mul(factor) => values.iter().map(|&v| v * factor).collect(),
            Self::Add(offset) => values.iter().map(|&v| v + offset).collect(),
            Self::Sub(offset) => values.iter().map(|&v| v - offset).collect(),
        };
        let nulls = source
            .nulls()
            .map(|nulls| nulls.slice(range.start, range.len()));
        Arc::new(Float64Array::new(ScalarBuffer::from(out), nulls))
    }

    fn eval_selected(self, source: &Float64Array, sel: &[usize]) -> ArrayRef {
        let values = source.values();
        let out: Vec<f64> = match self {
            Self::MulAdd(factor, offset) => {
                sel.iter().map(|&i| values[i] * factor + offset).collect()
            }
            Self::MulSub(factor, offset) => {
                sel.iter().map(|&i| values[i] * factor - offset).collect()
            }
            Self::Mul(factor) => sel.iter().map(|&i| values[i] * factor).collect(),
            Self::Add(offset) => sel.iter().map(|&i| values[i] + offset).collect(),
            Self::Sub(offset) => sel.iter().map(|&i| values[i] - offset).collect(),
        };
        let nulls = source.nulls().and_then(|mask| {
            let mut b = BooleanBufferBuilder::new(sel.len());
            let mut any_null = false;
            for &i in sel {
                let valid = mask.is_valid(i);
                any_null |= !valid;
                b.append(valid);
            }
            any_null.then(|| NullBuffer::new(b.finish()))
        });
        Arc::new(Float64Array::new(ScalarBuffer::from(out), nulls))
    }
}

#[derive(Clone, Debug)]
enum ProjColumn {
    Input(usize),
    Affine { index: usize, op: AffineOp },
    Float(FloatExpr),
    Float32(Float32Expr),
    Int64(IntExpr),
    Int32(Int32Expr),
    UInt64(UIntExpr),
    Bool(BoolExpr),
    Utf8(Utf8Expr),
}

struct ProjWork {
    batches: Arc<[RecordBatch]>,
    columns: Arc<[ProjColumn]>,
    filter: Option<Arc<BoolExpr>>,
    multi_output: Option<Arc<MultiOutput>>,
}

impl std::fmt::Debug for ProjWork {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProjWork")
            .field("batches", &self.batches.len())
            .field("columns", &self.columns)
            .field("filter", &self.filter)
            .field("multi_output", &self.multi_output.is_some())
            .finish()
    }
}

#[derive(Debug)]
pub(super) struct NativeProjection {
    alias: String,
    work: Arc<ProjWork>,
    lanes: usize,
    total_rows: usize,
}

impl NativeProjection {
    pub(super) fn try_new(
        logical: &LogicalPlan,
        tables: &BTreeMap<String, Batch>,
        output_schema: &Schema,
        partitions: usize,
    ) -> Option<Self> {
        let matched = match_table_query(logical, tables.len())?;
        let alias = matched.scan.table_name.table();
        let table = tables.get(alias)?;
        let payload = table.table_payload().ok()?;
        let filter = parse_filters(
            &matched.filters,
            matched.scan.projection.as_deref(),
            payload.schema(),
        )
        .ok()?
        .map(Arc::new);
        let columns = resolve_query_columns(
            matched.proj_exprs,
            matched.scan.projection.as_deref(),
            payload.schema(),
            output_schema,
            filter.is_some(),
        )?;
        let batches: Arc<[RecordBatch]> = Arc::from(payload.batches());
        let lanes = partitions.clamp(1, MAX_LANES);
        let multi_output = filter
            .is_none()
            .then(|| bind_proj_multi_output(&columns, lanes))
            .flatten()
            .map(Arc::new);
        Some(Self {
            alias: alias.to_owned(),
            work: Arc::new(ProjWork {
                batches,
                columns,
                filter,
                multi_output,
            }),
            lanes,
            total_rows: table.num_rows(),
        })
    }

    pub(super) fn without_rows(&self) -> Self {
        Self {
            alias: self.alias.clone(),
            work: Arc::new(ProjWork {
                batches: Arc::from([]),
                columns: Arc::clone(&self.work.columns),
                filter: self.work.filter.clone(),
                multi_output: self.work.multi_output.clone(),
            }),
            lanes: self.lanes,
            total_rows: 0,
        }
    }

    pub(super) fn rebind(&self, tables: &BTreeMap<String, Batch>) -> Option<Self> {
        let table = tables.get(self.alias.as_str())?;
        let payload = table.table_payload().ok()?;
        Some(Self {
            alias: self.alias.clone(),
            work: Arc::new(ProjWork {
                batches: Arc::from(payload.batches()),
                columns: Arc::clone(&self.work.columns),
                filter: self.work.filter.clone(),
                multi_output: self.work.multi_output.clone(),
            }),
            lanes: self.lanes,
            total_rows: table.num_rows(),
        })
    }

    pub(super) const fn parallelism(&self) -> usize {
        self.lanes
    }

    pub(super) fn execute(
        &self,
        schema: SchemaRef,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let chunks = build_chunks_with(&self.work.batches, chunk_rows_for_work(&self.work));
        let lanes = exec_lanes(&self.work, self.total_rows, self.lanes, chunks.len());
        if lanes <= 1 {
            return execute_serial(Arc::clone(&self.work), schema, chunks, metrics);
        }
        execute_parallel(Arc::clone(&self.work), schema, &chunks, lanes, metrics)
    }
}

fn chunk_rows_for_work(work: &ProjWork) -> usize {
    if work.filter.is_none() && work.multi_output.is_none() {
        PROJ_CHUNK_ROWS
    } else {
        SQL_CHUNK_ROWS
    }
}

fn is_heavy_projection(work: &ProjWork) -> bool {
    if work.filter.is_some() || work.multi_output.is_some() {
        return true;
    }
    let computed = work
        .columns
        .iter()
        .filter(|c| !matches!(c, ProjColumn::Input(_)))
        .count();
    computed >= 2
        || work
            .columns
            .iter()
            .any(|c| matches!(c, ProjColumn::Float(expr) if float_has_heavy_op(expr)))
}

fn exec_lanes(work: &ProjWork, total_rows: usize, max_lanes: usize, chunk_count: usize) -> usize {
    if max_lanes <= 1 || chunk_count <= 1 {
        return 1;
    }
    if is_heavy_projection(work) {
        if total_rows < MIN_PARALLEL_ROWS {
            return 1;
        }
        return max_lanes.min(chunk_count);
    }
    if total_rows < LIGHT_PROJ_MIN_PARALLEL_ROWS {
        return 1;
    }
    total_rows
        .div_ceil(LIGHT_PROJ_ROWS_PER_LANE)
        .clamp(1, max_lanes)
        .min(chunk_count)
}

struct MatchedQuery<'a> {
    proj_exprs: Option<&'a [Expr]>,
    filters: Vec<&'a Expr>,
    scan: &'a TableScan,
}

fn match_table_query(logical: &LogicalPlan, table_count: usize) -> Option<MatchedQuery<'_>> {
    if table_count != 1 {
        return None;
    }
    let (proj_exprs, below) = match logical {
        LogicalPlan::Projection(proj) => (Some(proj.expr.as_slice()), proj.input.as_ref()),
        other => (None, other),
    };
    let mut filters = Vec::new();
    let mut cur = below;
    while let LogicalPlan::Filter(filter) = cur {
        filters.push(&filter.predicate);
        cur = filter.input.as_ref();
    }
    let LogicalPlan::TableScan(scan) = cur else {
        return None;
    };
    if scan.fetch.is_some() {
        return None;
    }
    filters.extend(scan.filters.iter());
    if proj_exprs.is_none() && filters.is_empty() {
        return None;
    }
    Some(MatchedQuery {
        proj_exprs,
        filters,
        scan,
    })
}

fn resolve_identity_columns(
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
    output_schema: &Schema,
) -> Option<Arc<[ProjColumn]>> {
    let mut cols = Vec::with_capacity(output_schema.fields().len());
    for field in output_schema.fields() {
        let idx = column_index(field.name(), scan_projection, input_schema)?;
        if input_schema.field(idx).data_type() != field.data_type() {
            return None;
        }
        cols.push(ProjColumn::Input(idx));
    }
    Some(Arc::from(cols))
}

fn resolve_query_columns(
    proj_exprs: Option<&[Expr]>,
    scan_projection: Option<&[usize]>,
    input_schema: &Schema,
    output_schema: &Schema,
    has_filter: bool,
) -> Option<Arc<[ProjColumn]>> {
    let Some(exprs) = proj_exprs else {
        return resolve_identity_columns(scan_projection, input_schema, output_schema);
    };
    if exprs.len() != output_schema.fields().len() {
        return None;
    }
    let mut cols = Vec::with_capacity(exprs.len());
    let mut saw_computed = false;
    for (expr, out_field) in exprs.iter().zip(output_schema.fields()) {
        let col = resolve_column(expr, scan_projection, input_schema, out_field.data_type())?;
        saw_computed |= !matches!(col, ProjColumn::Input(_));
        cols.push(col);
    }
    (saw_computed || has_filter).then(|| Arc::from(cols))
}

#[derive(Clone)]
struct ProjChunk {
    batch_index: usize,
    range: Range<usize>,
}

fn build_chunks_with(batches: &[RecordBatch], chunk_rows: usize) -> Vec<ProjChunk> {
    let mut chunks = Vec::new();
    for (batch_index, batch) in batches.iter().enumerate() {
        let rows = batch.num_rows();
        for start in (0..rows).step_by(chunk_rows) {
            chunks.push(ProjChunk {
                batch_index,
                range: start..(start + chunk_rows).min(rows),
            });
        }
    }
    chunks
}

#[cfg(test)]
fn build_chunks(batches: &[RecordBatch]) -> Vec<ProjChunk> {
    build_chunks_with(batches, SQL_CHUNK_ROWS)
}

fn eval_serial_records(
    work: &ProjWork,
    schema: &SchemaRef,
    chunks: &[ProjChunk],
    metrics: &BaselineMetrics,
) -> Vec<DataFusionResult<RecordBatch>> {
    let mut records = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        match eval_chunk(work, schema, chunk) {
            Ok(Some(rec)) => {
                metrics.record_output(rec.num_rows());
                records.push(Ok(rec));
            }
            Ok(None) => {}
            Err(err) => {
                records.push(Err(err));
                break;
            }
        }
    }
    records
}

fn execute_serial(
    work: Arc<ProjWork>,
    schema: SchemaRef,
    chunks: Vec<ProjChunk>,
    metrics: BaselineMetrics,
) -> SendableRecordBatchStream {
    if let Some(fast) = try_eval_fast_groups(&work, &schema, &chunks) {
        let records = match fast {
            Ok(recs) => recs
                .into_iter()
                .map(|rec| {
                    metrics.record_output(rec.num_rows());
                    Ok(rec)
                })
                .collect(),
            Err(err) => vec![Err(err)],
        };
        return Box::pin(RecordBatchStreamAdapter::new(schema, stream::iter(records)));
    }
    if work.filter.is_none() {
        let records = eval_serial_records(&work, &schema, &chunks, &metrics);
        return Box::pin(RecordBatchStreamAdapter::new(schema, stream::iter(records)));
    }
    let out_schema = Arc::clone(&schema);
    let stream = stream::iter(chunks).filter_map(move |chunk| {
        let work = Arc::clone(&work);
        let out_schema = Arc::clone(&out_schema);
        let metrics = metrics.clone();
        async move {
            match eval_chunk(&work, &out_schema, &chunk) {
                Ok(Some(record)) => {
                    metrics.record_output(record.num_rows());
                    Some(Ok(record))
                }
                Ok(None) => None,
                Err(error) => Some(Err(error)),
            }
        }
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, stream))
}

fn execute_parallel(
    work: Arc<ProjWork>,
    schema: SchemaRef,
    chunks: &[ProjChunk],
    lanes: usize,
    metrics: BaselineMetrics,
) -> SendableRecordBatchStream {
    let per_lane = chunks.len().div_ceil(lanes);
    let groups: Vec<Vec<ProjChunk>> = chunks.chunks(per_lane).map(<[ProjChunk]>::to_vec).collect();
    let out_schema = Arc::clone(&schema);
    let stream = stream::iter(groups)
        .map(move |group| {
            let work = Arc::clone(&work);
            let out_schema = Arc::clone(&out_schema);
            async move {
                SpawnedTask::spawn_blocking(move || eval_group(&work, &out_schema, &group))
                    .join_unwind()
                    .await
                    .map_err(|error| {
                        DataFusionError::Execution(format!("projection worker: {error}"))
                    })?
            }
        })
        .buffered(lanes)
        .flat_map(|result| match result {
            Ok(records) => stream::iter(records.into_iter().map(Ok).collect::<Vec<_>>()),
            Err(error) => stream::iter(vec![Err(error)]),
        })
        .map(move |result| {
            if let Ok(record) = &result {
                metrics.record_output(record.num_rows());
            }
            result
        });
    Box::pin(RecordBatchStreamAdapter::new(schema, stream))
}

fn try_eval_fast_group(
    work: &ProjWork,
    schema: &SchemaRef,
    group: &[ProjChunk],
) -> Option<DataFusionResult<Option<RecordBatch>>> {
    let pred = work.filter.as_ref()?;
    if work.columns.len() > 4
        || !work
            .columns
            .iter()
            .all(|c| matches!(c, ProjColumn::Input(_)))
    {
        return None;
    }
    let pass_cols: Vec<usize> = work
        .columns
        .iter()
        .map(|c| match c {
            ProjColumn::Input(idx) => *idx,
            _ => unreachable!(),
        })
        .collect();
    let slices: Vec<(usize, Range<usize>)> = group
        .iter()
        .map(|c| (c.batch_index, c.range.clone()))
        .collect();
    match try_eval_fast_masked_filter_group(pred, &pass_cols, &work.batches, &slices) {
        FastMaskedFilter::Unsupported => None,
        FastMaskedFilter::Empty => Some(Ok(None)),
        FastMaskedFilter::Matched(arrays) => Some(
            RecordBatch::try_new(Arc::clone(schema), arrays)
                .map(Some)
                .map_err(DataFusionError::from),
        ),
    }
}

fn try_eval_fast_groups(
    work: &ProjWork,
    schema: &SchemaRef,
    group: &[ProjChunk],
) -> Option<DataFusionResult<Vec<RecordBatch>>> {
    if group.len() <= FAST_FILTER_GROUP_CHUNKS {
        return try_eval_fast_group(work, schema, group)
            .map(|res| res.map(|opt| opt.into_iter().collect()));
    }
    let mut records = Vec::with_capacity(group.len().div_ceil(FAST_FILTER_GROUP_CHUNKS));
    for sub in group.chunks(FAST_FILTER_GROUP_CHUNKS) {
        let res = try_eval_fast_group(work, schema, sub)?;
        match res {
            Ok(Some(rec)) => records.push(rec),
            Ok(None) => {}
            Err(err) => return Some(Err(err)),
        }
    }
    Some(Ok(records))
}

fn eval_group(
    work: &ProjWork,
    schema: &SchemaRef,
    group: &[ProjChunk],
) -> DataFusionResult<Vec<RecordBatch>> {
    if let Some(fast) = try_eval_fast_groups(work, schema, group) {
        return fast;
    }
    let mut records = Vec::with_capacity(group.len());
    for chunk in group {
        if let Some(rec) = eval_chunk(work, schema, chunk)? {
            records.push(rec);
        }
    }
    Ok(records)
}

fn bind_proj_multi_output(columns: &[ProjColumn], lanes: usize) -> Option<MultiOutput> {
    let exprs: Vec<(usize, &FloatExpr)> = columns
        .iter()
        .enumerate()
        .filter_map(|(pos, col)| match col {
            ProjColumn::Float(expr) => Some((pos, expr)),
            _ => None,
        })
        .collect();
    MultiOutput::bind_float_exprs(&exprs, lanes)
}

fn collect_passthrough_columns(columns: &[ProjColumn]) -> Option<Vec<usize>> {
    if columns.len() > 4 {
        return None;
    }
    columns
        .iter()
        .map(|c| match c {
            ProjColumn::Input(idx) => Some(*idx),
            _ => None,
        })
        .collect()
}

enum FastMaskedRecord {
    Unsupported,
    Empty,
    Matched(RecordBatch),
}

fn try_eval_fast_masked_record(
    work: &ProjWork,
    pred: &BoolExpr,
    schema: &SchemaRef,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> DataFusionResult<FastMaskedRecord> {
    let Some(pass_cols) = collect_passthrough_columns(&work.columns) else {
        return Ok(FastMaskedRecord::Unsupported);
    };
    match try_eval_fast_masked_filter(pred, &pass_cols, batch, range) {
        FastMaskedFilter::Empty => Ok(FastMaskedRecord::Empty),
        FastMaskedFilter::Matched(arrays) => Ok(FastMaskedRecord::Matched(RecordBatch::try_new(
            Arc::clone(schema),
            arrays,
        )?)),
        FastMaskedFilter::Unsupported => Ok(FastMaskedRecord::Unsupported),
    }
}

fn eval_selected_columns(
    work: &ProjWork,
    schema: &SchemaRef,
    batch: &RecordBatch,
    mut selection: FilterSelection,
) -> DataFusionResult<Option<RecordBatch>> {
    if selection.is_empty() {
        return Ok(None);
    }
    let mut arrays = Vec::with_capacity(work.columns.len());
    for col in work.columns.iter() {
        arrays.push(eval_column_selected(batch, col, &mut selection)?);
    }
    Ok(Some(RecordBatch::try_new(Arc::clone(schema), arrays)?))
}

fn eval_filtered_chunk(
    work: &ProjWork,
    pred: &BoolExpr,
    schema: &SchemaRef,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> DataFusionResult<Option<RecordBatch>> {
    match try_eval_fast_masked_record(work, pred, schema, batch, range)? {
        FastMaskedRecord::Empty => return Ok(None),
        FastMaskedRecord::Matched(record) => return Ok(Some(record)),
        FastMaskedRecord::Unsupported => {}
    }
    let selection = eval_filter_selection(pred, batch, range)
        .map_err(|_| DataFusionError::Internal("infallible native filter failed".into()))?;
    eval_selected_columns(work, schema, batch, selection)
}

fn eval_chunk(
    work: &ProjWork,
    schema: &SchemaRef,
    chunk: &ProjChunk,
) -> DataFusionResult<Option<RecordBatch>> {
    let batch = &work.batches[chunk.batch_index];
    if let Some(pred) = &work.filter {
        return eval_filtered_chunk(work, pred, schema, batch, &chunk.range);
    }
    let full = chunk.range.start == 0 && chunk.range.end == batch.num_rows();
    let mut grouped = work
        .multi_output
        .as_ref()
        .and_then(|plan| plan.evaluate(batch, &chunk.range))
        .unwrap_or_default()
        .into_iter()
        .peekable();
    let mut arrays = Vec::with_capacity(work.columns.len());
    for (position, col) in work.columns.iter().enumerate() {
        if let Some((_, arr)) = grouped.next_if(|(idx, _)| *idx == position) {
            arrays.push(arr);
        } else {
            arrays.push(eval_column(batch, col, &chunk.range, full)?);
        }
    }
    Ok(Some(RecordBatch::try_new(Arc::clone(schema), arrays)?))
}

#[inline]
fn overflow_df_error<E>(_: E) -> DataFusionError {
    DataFusionError::ArrowError(
        Box::new(datafusion::arrow::error::ArrowError::ComputeError(
            "Overflow happened".into(),
        )),
        None,
    )
}

#[inline]
fn eval_typed_expr_column(
    batch: &RecordBatch,
    col: &ProjColumn,
    range: &Range<usize>,
) -> DataFusionResult<ArrayRef> {
    match col {
        ProjColumn::Float(expr) => eval_float_expr_slice(expr, batch, range),
        ProjColumn::Float32(expr) => eval_f32_expr_slice(expr, batch, range),
        ProjColumn::Int64(expr) => eval_int_expr_slice(expr, batch, range),
        ProjColumn::Int32(expr) => eval_i32_expr_slice(expr, batch, range),
        ProjColumn::UInt64(expr) => eval_uint_expr_slice(expr, batch, range),
        ProjColumn::Bool(expr) => eval_bool_expr_slice(expr, batch, range),
        ProjColumn::Utf8(expr) => eval_utf8_expr_slice(expr, batch, range),
        ProjColumn::Input(_) | ProjColumn::Affine { .. } => unreachable!(),
    }
    .map_err(overflow_df_error)
}

#[inline]
fn eval_column(
    batch: &RecordBatch,
    col: &ProjColumn,
    range: &Range<usize>,
    full: bool,
) -> DataFusionResult<ArrayRef> {
    match col {
        ProjColumn::Input(index) => {
            let array = batch.column(*index);
            Ok(if full {
                Arc::clone(array)
            } else {
                array.slice(range.start, range.len())
            })
        }
        ProjColumn::Affine { index, op } => {
            Ok(op.eval_slice(batch.column(*index).as_primitive::<Float64Type>(), range))
        }
        other => eval_typed_expr_column(batch, other, range),
    }
}

#[inline]
fn eval_typed_expr_selected(
    batch: &RecordBatch,
    col: &ProjColumn,
    indices: &[usize],
) -> DataFusionResult<ArrayRef> {
    match col {
        ProjColumn::Float(expr) => eval_float_expr_selected(expr, batch, indices),
        ProjColumn::Float32(expr) => eval_f32_expr_selected(expr, batch, indices),
        ProjColumn::Int64(expr) => eval_int_expr_selected(expr, batch, indices),
        ProjColumn::Int32(expr) => eval_i32_expr_selected(expr, batch, indices),
        ProjColumn::UInt64(expr) => eval_uint_expr_selected(expr, batch, indices),
        ProjColumn::Bool(expr) => eval_bool_expr_selected(expr, batch, indices),
        ProjColumn::Utf8(expr) => eval_utf8_expr_selected(expr, batch, indices),
        ProjColumn::Input(_) | ProjColumn::Affine { .. } => unreachable!(),
    }
    .map_err(overflow_df_error)
}

#[inline]
fn eval_column_selected(
    batch: &RecordBatch,
    col: &ProjColumn,
    selection: &mut FilterSelection,
) -> DataFusionResult<ArrayRef> {
    match col {
        ProjColumn::Input(index) => {
            filter_pass_through(batch.column(*index), selection).map_err(overflow_df_error)
        }
        ProjColumn::Affine { index, op } => Ok(op.eval_selected(
            batch.column(*index).as_primitive::<Float64Type>(),
            &selection.indices,
        )),
        other => eval_typed_expr_selected(batch, other, &selection.indices),
    }
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::{
        array::{Float64Array, UInt64Array},
        datatypes::{DataType, Field},
    };

    use super::*;
    use crate::operator::expression::native_batch::ir::{CmpOp, UIntArith, UIntExpr};

    fn make_filter_work(rows: usize, pred: BoolExpr, with_null: bool) -> (ProjWork, SchemaRef) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("seq", DataType::UInt64, with_null),
            Field::new("price", DataType::Float64, false),
        ]));
        let seq: ArrayRef = if with_null {
            Arc::new(
                (0..rows as u64)
                    .map(|v| (v != 0).then_some(v))
                    .collect::<UInt64Array>(),
            )
        } else {
            Arc::new(UInt64Array::from_iter_values(0..rows as u64))
        };
        let price: ArrayRef = Arc::new(Float64Array::from_iter_values(
            (0..rows).map(|i| 100.0 + f64::from(u32::try_from(i).unwrap())),
        ));
        let rec = RecordBatch::try_new(Arc::clone(&schema), vec![seq, price]).unwrap();
        let work = ProjWork {
            batches: Arc::from([rec]),
            columns: Arc::from([ProjColumn::Input(0), ProjColumn::Input(1)]),
            filter: Some(Arc::new(pred)),
            multi_output: None,
        };
        (work, schema)
    }

    #[test]
    fn p9_fix_fast_masked_filter_subgroups_large_serial_scans() {
        let mod_eq = |expected: u64| BoolExpr::CmpU64 {
            op: CmpOp::Eq,
            left: Box::new(UIntExpr::Binary {
                op: UIntArith::Rem,
                left: Box::new(UIntExpr::Col(0)),
                right: Box::new(UIntExpr::Lit(4)),
            }),
            right: Box::new(UIntExpr::Lit(expected)),
        };

        let (work, schema) = make_filter_work(40_960, mod_eq(0), false);
        let chunks = build_chunks(&work.batches);
        assert_eq!(chunks.len(), 5);
        let recs = try_eval_fast_groups(&work, &schema, &chunks)
            .unwrap()
            .unwrap();
        assert_eq!(recs.len(), 2);
        let total: usize = recs.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total, 10_240);

        let (small, small_schema) = make_filter_work(8_192, mod_eq(0), false);
        let small_chunks = build_chunks(&small.batches);
        let small_recs = try_eval_fast_groups(&small, &small_schema, &small_chunks)
            .unwrap()
            .unwrap();
        assert_eq!(small_recs.len(), 1);
        assert_eq!(small_recs[0].num_rows(), 2_048);

        let (empty_work, empty_schema) = make_filter_work(40_960, mod_eq(5), false);
        let empty_chunks = build_chunks(&empty_work.batches);
        let empty_recs = try_eval_fast_groups(&empty_work, &empty_schema, &empty_chunks)
            .unwrap()
            .unwrap();
        assert!(empty_recs.is_empty());

        let (null_work, null_schema) = make_filter_work(40_960, mod_eq(0), true);
        let null_chunks = build_chunks(&null_work.batches);
        assert!(try_eval_fast_groups(&null_work, &null_schema, &null_chunks).is_none());
    }

    #[tokio::test]
    async fn p10_s39_unfiltered_projection_uses_sub_mmap_16k_chunks() {
        let rows = 64_000_usize;
        let schema = Arc::new(Schema::new(vec![
            Field::new("sequence", DataType::UInt64, false),
            Field::new("price", DataType::Float64, false),
        ]));
        let rec = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(UInt64Array::from_iter_values(0..rows as u64)),
                Arc::new(Float64Array::from_iter_values((0..rows).map(|i| {
                    100.0 + f64::from(u32::try_from(i % 257).unwrap()) * 0.125
                }))),
            ],
        )
        .unwrap();
        let out_schema = Arc::new(Schema::new(vec![
            Field::new("sequence", DataType::UInt64, false),
            Field::new("value", DataType::Float64, false),
        ]));
        let proj = NativeProjection {
            alias: "input".to_owned(),
            work: Arc::new(ProjWork {
                batches: Arc::from([rec]),
                columns: Arc::from([
                    ProjColumn::Input(0),
                    ProjColumn::Affine {
                        index: 1,
                        op: AffineOp::MulAdd(2.0, 1.0),
                    },
                ]),
                filter: None,
                multi_output: None,
            }),
            lanes: 4,
            total_rows: rows,
        };
        let metrics_set = datafusion::physical_plan::metrics::ExecutionPlanMetricsSet::new();
        let metrics = BaselineMetrics::new(&metrics_set, 0);
        let batches: Vec<RecordBatch> = proj
            .execute(Arc::clone(&out_schema), metrics)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<DataFusionResult<Vec<_>>>()
            .unwrap();
        assert_eq!(batches.len(), 4);
        let total: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total, rows);
        assert_eq!(exec_lanes(&proj.work, 100_000, 4, 7), 1);
        assert_eq!(exec_lanes(&proj.work, 1_000_000, 4, 63), 1);
        assert_eq!(exec_lanes(&proj.work, 10_000_000, 4, 626), 4);
        assert_eq!(chunk_rows_for_work(&proj.work), PROJ_CHUNK_ROWS);
    }
}
