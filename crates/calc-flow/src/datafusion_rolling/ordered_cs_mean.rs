//! Finite cross-sectional AVG over contiguous non-decreasing timestamps.
//! Equal timestamps form runs whose means are evaluated in left-to-right order.

use std::{collections::BTreeMap, ops::Range, sync::Arc};

use datafusion::{
    arrow::{
        array::{Array, Float64Array, TimestampMicrosecondArray},
        datatypes::SchemaRef,
        record_batch::RecordBatch,
    },
    common::{DFSchema, DataFusionError, Result as DataFusionResult, runtime::SpawnedTask},
    logical_expr::{
        Expr, LogicalPlan, Projection, Window, WindowFrame, WindowFrameBound, WindowFrameUnits,
        expr::WindowFunctionParams,
    },
    physical_plan::{
        SendableRecordBatchStream, metrics::BaselineMetrics, stream::RecordBatchStreamAdapter,
    },
};
use futures::{StreamExt, stream};
use tokio_util::sync::CancellationToken;

use super::{
    AggregateKind, inspect_logical_aggregate, logical_options_supported, logical_window_function,
    ordered_keys::{
        CHUNK_ROWS, OutputCol, TILE_ROWS, chunk_lanes, effective_emit_size, project_slice,
        run_work_stealing, scan_input, slice_batches, split_ranges, unalias, work_stealing_ranges,
    },
};
use crate::Batch;

#[derive(Clone, Debug)]
pub(crate) struct CsMeanSpec {
    time: usize,
    value: usize,
    output_cols: Arc<[OutputCol]>,
}

#[derive(Clone, Copy, Debug)]
struct BatchSpan {
    first_time: i64,
    last_time: i64,
    first_len: usize,
    last_len: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct BoundaryOverride {
    first: Option<f64>,
    last: Option<f64>,
}

#[derive(Debug)]
struct CsMeanWork {
    batches: Arc<[RecordBatch]>,
    overrides: Arc<[BoundaryOverride]>,
    time: usize,
    value: usize,
    output_cols: Arc<[OutputCol]>,
}

#[derive(Debug)]
pub(crate) struct OrderedCsMean {
    work: Arc<CsMeanWork>,
    lanes: usize,
    offload: bool,
}

fn full_partition_frame(frame: &WindowFrame) -> bool {
    matches!(
        frame.units,
        WindowFrameUnits::Rows | WindowFrameUnits::Range
    ) && matches!(&frame.start_bound, WindowFrameBound::Preceding(v) if v.is_null())
        && matches!(&frame.end_bound, WindowFrameBound::Following(v) if v.is_null())
}

fn cross_section_average(window: &Window) -> Option<&WindowFunctionParams> {
    let [one] = window.window_expr.as_slice() else {
        return None;
    };
    let function = logical_window_function(one).ok()?;
    if inspect_logical_aggregate(function).ok()? != AggregateKind::Average {
        return None;
    }
    let params = &function.params;
    (logical_options_supported(params)
        && params.order_by.is_empty()
        && full_partition_frame(&params.window_frame))
    .then_some(params)
}

fn resolve_projection(projection: &Projection, window: &Window) -> Option<Arc<[OutputCol]>> {
    let window_col = window.input.schema().fields().len();
    let mut cols = Vec::with_capacity(projection.expr.len());
    let mut saw_window = false;
    for expr in &projection.expr {
        let Expr::Column(column) = unalias(expr) else {
            return None;
        };
        let pos = window.schema.index_of_column(column).ok()?;
        if pos == window_col {
            saw_window = true;
            cols.push(OutputCol::Computed);
        } else {
            cols.push(OutputCol::Input(pos));
        }
    }
    saw_window.then(|| cols.into())
}

fn resolve_columns(schema: &DFSchema, params: &WindowFunctionParams) -> Option<(usize, usize)> {
    let ([Expr::Column(time)], [Expr::Column(value)]) =
        (params.partition_by.as_slice(), params.args.as_slice())
    else {
        return None;
    };
    Some((
        schema.index_of_column(time).ok()?,
        schema.index_of_column(value).ok()?,
    ))
}

fn scan_batch_span(
    batch: &RecordBatch,
    time_col: usize,
    value_col: usize,
    stop: &CancellationToken,
) -> Option<BatchSpan> {
    let times = batch
        .column(time_col)
        .as_any()
        .downcast_ref::<TimestampMicrosecondArray>()?;
    let values = batch
        .column(value_col)
        .as_any()
        .downcast_ref::<Float64Array>()?;
    if times.null_count() + values.null_count() != 0 {
        return None;
    }
    validate_nondecreasing_and_finite(times.values(), values.values(), stop)
}

#[allow(
    clippy::needless_bitwise_bool,
    reason = "branchless chunk checks enable SIMD vectorization across timestamps and values"
)]
fn chunk_nondecreasing_and_finite(times: &[i64], values: &[f64]) -> bool {
    let (v_chunks, v_tail) = values.as_chunks::<8>();
    for c in v_chunks {
        let ok = c[0].is_finite()
            & c[1].is_finite()
            & c[2].is_finite()
            & c[3].is_finite()
            & c[4].is_finite()
            & c[5].is_finite()
            & c[6].is_finite()
            & c[7].is_finite();
        if !ok {
            return false;
        }
    }
    if !v_tail.iter().all(|v| v.is_finite()) {
        return false;
    }
    times.is_sorted()
}

fn validate_nondecreasing_and_finite(
    times: &[i64],
    values: &[f64],
    stop: &CancellationToken,
) -> Option<BatchSpan> {
    let len = times.len();
    for start in (0..len).step_by(4096) {
        let end = (start + 4096).min(len);
        let boundary_ok = start == 0 || times[start] >= times[start - 1];
        if stop.is_cancelled()
            || !boundary_ok
            || !chunk_nondecreasing_and_finite(&times[start..end], &values[start..end])
        {
            return None;
        }
    }
    let first_time = times[0];
    let last_time = times[len - 1];
    let first_len = times.iter().take_while(|&&t| t == first_time).count();
    let last_len = times.iter().rev().take_while(|&&t| t == last_time).count();
    Some(BatchSpan {
        first_time,
        last_time,
        first_len,
        last_len,
    })
}

fn scan_slice(
    batches: &[RecordBatch],
    time_col: usize,
    value_col: usize,
    stop: &CancellationToken,
) -> Option<Vec<BatchSpan>> {
    batches
        .iter()
        .map(|batch| scan_batch_span(batch, time_col, value_col, stop))
        .collect()
}

fn scan_all_spans(
    batches: &[RecordBatch],
    time_col: usize,
    value_col: usize,
    lanes: usize,
    stop: &CancellationToken,
) -> Option<Vec<BatchSpan>> {
    if lanes <= 1 {
        return scan_slice(batches, time_col, value_col, stop);
    }
    let ranges = split_ranges(batches.len(), lanes);
    let parts = std::thread::scope(|scope| {
        let handles = ranges
            .into_iter()
            .map(|range| {
                let slice = &batches[range];
                scope.spawn(move || scan_slice(slice, time_col, value_col, stop))
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| handle.join().ok().flatten())
            .collect::<Option<Vec<_>>>()
    })?;
    Some(parts.into_iter().flatten().collect())
}

fn batch_values(batch: &RecordBatch, value_col: usize) -> &[f64] {
    batch
        .column(value_col)
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("validated Float64Array")
        .values()
}

fn batch_times(batch: &RecordBatch, time_col: usize) -> &[i64] {
    batch
        .column(time_col)
        .as_any()
        .downcast_ref::<TimestampMicrosecondArray>()
        .expect("validated TimestampMicrosecondArray")
        .values()
}

fn sum_slice_into(values: &[f64], sum: &mut f64, count: &mut usize) {
    for &value in values {
        *sum += value;
    }
    *count += values.len();
}

#[allow(
    clippy::cast_precision_loss,
    reason = "DataFusion AVG converts its row count to Float64"
)]
fn merge_split_run(
    batches: &[RecordBatch],
    spans: &[BatchSpan],
    start_b: usize,
    value_col: usize,
    overrides: &mut [BoundaryOverride],
) -> usize {
    let stamp = spans[start_b].last_time;
    let first_vals = batch_values(&batches[start_b], value_col);
    let tail_start = first_vals.len() - spans[start_b].last_len;
    let mut sum = 0.0_f64;
    let mut count = 0_usize;
    sum_slice_into(&first_vals[tail_start..], &mut sum, &mut count);
    let mut end_b = start_b;
    while end_b + 1 < batches.len() && spans[end_b + 1].first_time == stamp {
        end_b += 1;
        let next_vals = batch_values(&batches[end_b], value_col);
        sum_slice_into(&next_vals[..spans[end_b].first_len], &mut sum, &mut count);
        if spans[end_b].first_len < next_vals.len() {
            break;
        }
    }
    let mean = sum / count as f64;
    apply_run_override(batches, spans, start_b..=end_b, mean, overrides);
    if spans[end_b].first_len == batches[end_b].num_rows() {
        end_b + 1
    } else {
        end_b
    }
}

fn apply_run_override(
    batches: &[RecordBatch],
    spans: &[BatchSpan],
    range: std::ops::RangeInclusive<usize>,
    mean: f64,
    overrides: &mut [BoundaryOverride],
) {
    let start_b = *range.start();
    overrides[start_b].last = Some(mean);
    if spans[start_b].first_len == batches[start_b].num_rows() {
        overrides[start_b].first = Some(mean);
    }
    for idx in (start_b + 1)..=*range.end() {
        overrides[idx].first = Some(mean);
        if spans[idx].first_len == batches[idx].num_rows() {
            overrides[idx].last = Some(mean);
        }
    }
}

fn resolve_overrides(
    batches: &[RecordBatch],
    spans: &[BatchSpan],
    value_col: usize,
) -> Option<Vec<BoundaryOverride>> {
    if !spans
        .windows(2)
        .all(|pair| pair[0].last_time <= pair[1].first_time)
    {
        return None;
    }
    let mut overrides = vec![BoundaryOverride::default(); batches.len()];
    let mut idx = 0;
    while idx + 1 < batches.len() {
        if spans[idx].last_time == spans[idx + 1].first_time {
            idx = merge_split_run(batches, spans, idx, value_col, &mut overrides);
        } else {
            idx += 1;
        }
    }
    Some(overrides)
}

fn run_end(times: &[i64], start: usize, prev_len: usize) -> usize {
    let len = times.len();
    let stamp = times[start];
    if prev_len > 0 && start + prev_len <= len {
        let probe = start + prev_len;
        if times[probe - 1] == stamp && (probe == len || times[probe] != stamp) {
            return probe;
        }
    }
    let mut end = start + 1;
    while end < len && times[end] == stamp {
        end += 1;
    }
    end
}

#[allow(
    clippy::cast_precision_loss,
    reason = "DataFusion AVG converts its row count to Float64"
)]
fn compute_batch_means(
    times: &[i64],
    values: &[f64],
    override_info: BoundaryOverride,
) -> Float64Array {
    let len = times.len();
    let mut out = Vec::with_capacity(len);
    let mut start = 0;
    let mut prev_len = 0;
    while start < len {
        let end = run_end(times, start, prev_len);
        let run_len = end - start;
        let mean = run_mean(values, start..end, len, override_info);
        out.resize(end, mean);
        prev_len = run_len;
        start = end;
    }
    Float64Array::new(out.into(), None)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "DataFusion AVG converts its row count to Float64"
)]
fn run_mean(values: &[f64], range: Range<usize>, len: usize, info: BoundaryOverride) -> f64 {
    if range.start == 0
        && let Some(mean) = info.first
    {
        return mean;
    }
    if range.end == len
        && let Some(mean) = info.last
    {
        return mean;
    }
    let mut sum = 0.0_f64;
    for &value in &values[range.clone()] {
        sum += value;
    }
    sum / range.len() as f64
}

impl CsMeanWork {
    fn run_chunk(
        &self,
        range: Range<usize>,
        size: usize,
        schema: &SchemaRef,
        metrics: &BaselineMetrics,
        stop: Option<&CancellationToken>,
    ) -> DataFusionResult<Vec<RecordBatch>> {
        let timer = metrics.elapsed_compute().timer();
        let mut out = Vec::new();
        for idx in range {
            if stop.is_some_and(CancellationToken::is_cancelled) {
                return Err(DataFusionError::Execution(
                    "ordered cross-section mean cancelled".into(),
                ));
            }
            self.eval_batch(idx, size, schema, &mut out)?;
        }
        let rows: usize = out.iter().map(RecordBatch::num_rows).sum();
        metrics.record_output(rows);
        timer.done();
        Ok(out)
    }

    fn eval_batch(
        &self,
        idx: usize,
        size: usize,
        schema: &SchemaRef,
        out: &mut Vec<RecordBatch>,
    ) -> DataFusionResult<()> {
        let batch = &self.batches[idx];
        let times = batch_times(batch, self.time);
        let values = batch_values(batch, self.value);
        let means = compute_batch_means(times, values, self.overrides[idx]);
        let rows = batch.num_rows();
        for start in (0..rows).step_by(size) {
            let len = size.min(rows - start);
            let computed: datafusion::arrow::array::ArrayRef = Arc::new(means.slice(start, len));
            out.push(project_slice(
                batch,
                &self.output_cols,
                &computed,
                start,
                len,
                schema,
            )?);
        }
        Ok(())
    }
}

fn peel_cs_plan(
    logical: &LogicalPlan,
) -> Option<(&Projection, &Window, &datafusion::logical_expr::TableScan)> {
    let LogicalPlan::Projection(projection) = logical else {
        return None;
    };
    let LogicalPlan::Window(window) = projection.input.as_ref() else {
        return None;
    };
    let LogicalPlan::TableScan(scan) = window.input.as_ref() else {
        return None;
    };
    Some((projection, window, scan))
}

impl OrderedCsMean {
    pub(crate) fn spec<'a>(
        logical: &LogicalPlan,
        tables: &'a BTreeMap<String, Batch>,
    ) -> Option<(CsMeanSpec, &'a Batch)> {
        let (projection, window, scan) = peel_cs_plan(logical)?;
        let output_cols = resolve_projection(projection, window)?;
        let min_bytes = output_cols.len().saturating_mul(8).max(16);
        let input = scan_input(scan, tables, min_bytes)?;
        let params = cross_section_average(window)?;
        let (time, value) = resolve_columns(&scan.projected_schema, params)?;
        Some((
            CsMeanSpec {
                time,
                value,
                output_cols,
            },
            input,
        ))
    }

    pub(crate) fn try_new(
        spec: CsMeanSpec,
        input: &Batch,
        partitions: usize,
        stop: &CancellationToken,
    ) -> Option<Self> {
        let batches = slice_batches(input, CHUNK_ROWS)?;
        let total_rows = batches.iter().map(RecordBatch::num_rows).sum();
        let lanes = chunk_lanes(batches.len(), total_rows, partitions);
        let spans = scan_all_spans(&batches, spec.time, spec.value, lanes, stop)?;
        let overrides = resolve_overrides(&batches, &spans, spec.value)?;
        Some(Self {
            work: Arc::new(CsMeanWork {
                batches: batches.into(),
                overrides: overrides.into(),
                time: spec.time,
                value: spec.value,
                output_cols: spec.output_cols,
            }),
            lanes,
            offload: total_rows >= TILE_ROWS,
        })
    }

    pub(crate) fn parallelism(&self) -> usize {
        self.lanes
    }

    pub(crate) fn execute(
        &self,
        schema: SchemaRef,
        size: usize,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let size = effective_emit_size(size);
        if !self.offload || self.lanes <= 1 {
            return self.execute_single(schema, size, metrics);
        }
        let chunks = work_stealing_ranges(self.work.batches.len(), self.lanes, 0, 1);
        let work = Arc::clone(&self.work);
        let output = Arc::clone(&schema);
        let lanes = self.lanes;
        let stop = CancellationToken::new();
        let worker_stop = stop.clone();
        let fut = async move {
            let _guard = stop.drop_guard();
            SpawnedTask::spawn_blocking(move || {
                run_work_stealing(&chunks, lanes, &worker_stop, |range| {
                    work.run_chunk(range.clone(), size, &output, &metrics, Some(&worker_stop))
                })
            })
            .await
            .map_err(|error| DataFusionError::Execution(error.to_string()))?
        };
        let stream = stream::once(fut).flat_map(|result| match result {
            Ok(batches) => stream::iter(batches.into_iter().map(Ok).collect::<Vec<_>>()),
            Err(error) => stream::iter(vec![Err(error)]),
        });
        Box::pin(RecordBatchStreamAdapter::new(schema, stream))
    }

    fn execute_single(
        &self,
        schema: SchemaRef,
        size: usize,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let work = Arc::clone(&self.work);
        let output = Arc::clone(&schema);
        let fut =
            async move { work.run_chunk(0..work.batches.len(), size, &output, &metrics, None) };
        let stream = stream::once(fut).flat_map(|result| match result {
            Ok(batches) => stream::iter(batches.into_iter().map(Ok).collect::<Vec<_>>()),
            Err(error) => stream::iter(vec![Err(error)]),
        });
        Box::pin(RecordBatchStreamAdapter::new(schema, stream))
    }
}
