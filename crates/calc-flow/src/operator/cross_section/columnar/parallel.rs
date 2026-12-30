//! SIMD-friendly multi-group West means, `morsel_pool` parallel cross-section
//! evaluation, and zero-copy periodic tie reordering.

use std::{cmp::Ordering, ops::Range, sync::Arc};

use datafusion::arrow::{
    array::{
        Array, ArrayRef, Float64Array, NullBufferBuilder, StringArray, TimestampMicrosecondArray,
        UInt32Array, UInt64Array,
    },
    buffer::{Buffer, NullBuffer, OffsetBuffer, ScalarBuffer},
    compute::take,
    datatypes::SchemaRef,
    record_batch::RecordBatch,
};
use futures::future::try_join_all;

use super::{CompiledCrossSectionSpec, EventTime, Keys, groups};
use crate::{
    CalcFlowError, Result, StreamOperatorContext,
    operator::cross_section::{StatisticAccumulator, operator_error},
    runtime::streaming::morsel_pool::{
        ManagedMorsel, ManagedMorselRunner, MorselCost, MorselLease,
    },
};

const MIN_PARALLEL_ROWS: usize = 65_536;
const MIN_BATCH_PARALLEL_ROWS: usize = 32_768;
const MIN_MEAN_BATCH_PARALLEL_ROWS: usize = 131_072;
const MIN_PERIODIC_VERIFY_ROWS: usize = 131_072;
const MAX_LANES: usize = 8;
pub(super) const GROUP_BATCH: usize = 8;

fn cs_parallel_lanes(rows: usize, min_rows: usize, context: &StreamOperatorContext<'_>) -> usize {
    if rows < min_rows {
        return 1;
    }
    let Some(owner) = context.job().morsel_owner() else {
        return 1;
    };
    let workers =
        tokio::runtime::Handle::try_current().map_or(1, |handle| handle.metrics().num_workers());
    let lanes = owner.parallelism(workers).min(workers).min(MAX_LANES);
    let chunk_rows = rows.div_ceil(lanes.max(1));
    let charge_bytes = chunk_rows.saturating_mul(16).saturating_add(4_096);
    if lanes >= 2 && owner.admits(chunk_rows, charge_bytes) {
        lanes
    } else {
        1
    }
}

fn map_worker_error(node_id: &str, error: CalcFlowError) -> CalcFlowError {
    match error {
        CalcFlowError::Cancelled { .. } => error,
        other => operator_error(node_id, &format!("cross-section worker: {other}")),
    }
}

/// Branchless multi-group West running mean. In IEEE-754 arithmetic any
/// non-finite operand (`NaN`, `+Inf`, `-Inf`) or intermediate overflow absorbs
/// into a non-finite final mean, so one post-loop finiteness check suffices to
/// prove exact bit-for-bit parity with `StatisticAccumulator::add::<false>`.
#[allow(
    clippy::cast_precision_loss,
    reason = "matches StatisticAccumulator::add exact Float64 count conversion"
)]
pub(super) fn west_mean_batch<const N: usize>(slices: [&[f64]; N], len: usize) -> Option<[f64; N]> {
    let slices = slices.map(|slice| &slice[..len]);
    let mut means = [0.0_f64; N];
    for k in 0..len {
        let count = (k + 1) as f64;
        for (mean, slice) in means.iter_mut().zip(slices) {
            let delta = slice[k] - *mean;
            *mean += delta / count;
        }
    }
    means.iter().all(|mean| mean.is_finite()).then_some(means)
}

pub(super) fn scalar_group_mean_nullable(
    values: &[f64],
    validity: &NullBuffer,
    range: &Range<usize>,
    min_samples: u64,
) -> Option<f64> {
    let mut acc = StatisticAccumulator::default();
    for (offset, &value) in values[range.clone()].iter().enumerate() {
        if validity.is_valid(range.start + offset) && !value.is_nan() {
            acc.add::<false>(value);
        }
    }
    (acc.count >= min_samples).then(|| acc.classified_mean())
}

fn scalar_group_mean(
    values: &[f64],
    nulls: Option<&NullBuffer>,
    range: &Range<usize>,
    min_samples: u64,
) -> Option<f64> {
    if let Some(validity) = nulls {
        return scalar_group_mean_nullable(values, validity, range, min_samples);
    }
    let mut acc = StatisticAccumulator::default();
    for &value in &values[range.clone()] {
        if !value.is_nan() {
            acc.add::<false>(value);
        }
    }
    (acc.count >= min_samples).then(|| acc.classified_mean())
}

pub(super) struct MeanSink {
    out: Vec<f64>,
    nulls: Option<NullBufferBuilder>,
}

impl MeanSink {
    pub(super) fn with_capacity(rows: usize) -> Self {
        Self {
            out: Vec::with_capacity(rows),
            nulls: None,
        }
    }

    pub(super) fn push_value(&mut self, value: f64, len: usize) {
        if let Some(builder) = &mut self.nulls {
            builder.append_n_non_nulls(len);
        }
        self.out.resize(self.out.len() + len, value);
    }

    pub(super) fn push_nulls(&mut self, len: usize) {
        let filled = self.out.len();
        let builder = self.nulls.get_or_insert_with(|| {
            let mut b = NullBufferBuilder::new(self.out.capacity());
            b.append_n_non_nulls(filled);
            b
        });
        builder.append_n_nulls(len);
        self.out.resize(filled + len, 0.0);
    }

    pub(super) fn push_option(&mut self, value: Option<f64>, len: usize) {
        match value {
            Some(mean) => self.push_value(mean, len),
            None => self.push_nulls(len),
        }
    }

    pub(super) fn push_slice_mapped(&mut self, slice: &[f64], map: impl Fn(f64) -> f64) {
        if let Some(builder) = &mut self.nulls {
            builder.append_n_non_nulls(slice.len());
        }
        self.out.extend(slice.iter().map(|&v| map(v)));
    }

    pub(super) fn push_zip_mapped(
        &mut self,
        xs: &[f64],
        ys: &[f64],
        map: impl Fn(f64, f64) -> f64,
    ) {
        if let Some(builder) = &mut self.nulls {
            builder.append_n_non_nulls(xs.len());
        }
        self.out.extend(xs.iter().zip(ys).map(|(&x, &y)| map(x, y)));
    }

    pub(super) fn alloc_dense_slice(&mut self, len: usize) -> &mut [f64] {
        if let Some(builder) = &mut self.nulls {
            builder.append_n_non_nulls(len);
        }
        let start = self.out.len();
        self.out.resize(start + len, 0.0);
        &mut self.out[start..start + len]
    }

    pub(super) fn finish(mut self) -> (Vec<f64>, Option<NullBuffer>) {
        let nulls = self.nulls.as_mut().and_then(NullBufferBuilder::finish);
        (self.out, nulls)
    }
}

fn emit_equal_batch<const N: usize>(
    values: &[f64],
    ranges: &[Range<usize>],
    len: usize,
    min_samples: u64,
    sink: &mut MeanSink,
) {
    let slices: [&[f64]; N] = std::array::from_fn(|i| &values[ranges[i].clone()]);
    if let Some(means) = west_mean_batch::<N>(slices, len) {
        if (len as u64) >= min_samples {
            for mean in means {
                sink.push_value(mean, len);
            }
        } else {
            sink.push_nulls(len * N);
        }
        return;
    }
    for range in &ranges[..N] {
        sink.push_option(scalar_group_mean(values, None, range, min_samples), len);
    }
}

fn flush_non_null_batch(
    values: &[f64],
    ranges: &[Range<usize>],
    min_samples: u64,
    sink: &mut MeanSink,
) {
    let mut pos = 0;
    while pos < ranges.len() {
        let len = ranges[pos].len();
        if len >= 2
            && pos + GROUP_BATCH <= ranges.len()
            && ranges[pos..pos + GROUP_BATCH]
                .iter()
                .all(|r| r.len() == len)
        {
            emit_equal_batch::<GROUP_BATCH>(values, &ranges[pos..], len, min_samples, sink);
            pos += GROUP_BATCH;
            continue;
        }
        let range = &ranges[pos];
        sink.push_option(
            scalar_group_mean(values, None, range, min_samples),
            range.len(),
        );
        pos += 1;
    }
}

fn fill_nullable_group_means(
    values: &[f64],
    nulls: &NullBuffer,
    times: &[i64],
    range: &Range<usize>,
    min_samples: u64,
    check: &impl Fn() -> Result<()>,
) -> Result<(Vec<f64>, Option<NullBuffer>)> {
    let mut sink = MeanSink::with_capacity(range.len());
    for (idx, rel) in groups(&times[range.clone()]).enumerate() {
        if idx.is_multiple_of(256) {
            check()?;
        }
        let abs = (range.start + rel.start)..(range.start + rel.end);
        let mean = scalar_group_mean_nullable(values, nulls, &abs, min_samples);
        sink.push_option(mean, rel.len());
    }
    Ok(sink.finish())
}

fn fill_non_null_group_means(
    values: &[f64],
    times: &[i64],
    range: Range<usize>,
    min_samples: u64,
    check: &impl Fn() -> Result<()>,
) -> Result<(Vec<f64>, Option<NullBuffer>)> {
    let mut sink = MeanSink::with_capacity(range.len());
    let mut pending: [Range<usize>; GROUP_BATCH] = std::array::from_fn(|_| 0..0);
    let mut count = 0_usize;
    let mut flushed = 0_usize;
    for rel in groups(&times[range.clone()]) {
        pending[count] = (range.start + rel.start)..(range.start + rel.end);
        count += 1;
        if count == GROUP_BATCH {
            if flushed.is_multiple_of(64) {
                check()?;
            }
            flush_non_null_batch(values, &pending, min_samples, &mut sink);
            count = 0;
            flushed += 1;
        }
    }
    if count > 0 {
        flush_non_null_batch(values, &pending[..count], min_samples, &mut sink);
    }
    Ok(sink.finish())
}

pub(super) fn fill_group_means_slice(
    values: &[f64],
    nulls: Option<&NullBuffer>,
    times: &[i64],
    range: Range<usize>,
    min_samples: u64,
    check: &impl Fn() -> Result<()>,
) -> Result<(Vec<f64>, Option<NullBuffer>)> {
    if let Some(validity) = nulls
        && validity.null_count() > 0
    {
        return fill_nullable_group_means(values, validity, times, &range, min_samples, check);
    }
    fill_non_null_group_means(values, times, range, min_samples, check)
}

fn plan_time_group_cuts(times: &[i64], lanes: usize) -> Option<Vec<usize>> {
    let total = times.len();
    let mut cuts = Vec::with_capacity(lanes + 1);
    cuts.push(0);
    for lane in 1..lanes {
        let mut cut = lane * total / lanes;
        let prev = *cuts.last().expect("cuts starts with 0");
        while cut < total && cut > 0 && times[cut] == times[cut - 1] {
            cut += 1;
        }
        if cut > prev && cut < total {
            cuts.push(cut);
        }
    }
    cuts.push(total);
    (cuts.len() >= 3).then_some(cuts)
}

struct ColumnarSliceWork {
    input: RecordBatch,
    compiled: Arc<CompiledCrossSectionSpec>,
    output_schema: SchemaRef,
    range: Range<usize>,
    operator_id: Arc<str>,
}

impl ColumnarSliceWork {
    fn run(self, lease: &MorselLease) -> Result<RecordBatch> {
        let eval_input = super::prepare_f64_eval_record(&self.input, &self.compiled);
        let times = super::times(&self.input, &self.compiled).values();
        let derived = super::fast_ops::eval_slice_columns(
            &eval_input,
            times,
            self.range.clone(),
            &self.compiled,
            &|| lease.check(),
        )?;
        let derived =
            super::finalize_derived_outputs(&self.input, &self.range, &self.compiled, derived);
        assemble_slice_record(
            &self.input,
            &self.range,
            derived,
            &self.output_schema,
            &self.operator_id,
        )
    }
}

struct PartitionedSliceWork {
    input: RecordBatch,
    partition: usize,
    compiled: Arc<CompiledCrossSectionSpec>,
    output_schema: SchemaRef,
    operator_id: Arc<str>,
}

impl PartitionedSliceWork {
    fn run(self, lease: &MorselLease) -> Result<RecordBatch> {
        lease.check()?;
        super::eval_partitioned_slice(
            self.input,
            self.partition,
            &self.compiled,
            &self.output_schema,
            &self.operator_id,
        )
    }
}

fn assemble_slice_record(
    input: &RecordBatch,
    range: &Range<usize>,
    derived: Vec<ArrayRef>,
    output_schema: &SchemaRef,
    node_id: &str,
) -> Result<RecordBatch> {
    let start = range.start;
    let len = range.len();
    let columns: Vec<ArrayRef> = input
        .columns()
        .iter()
        .map(|col| col.slice(start, len))
        .chain(derived)
        .collect();
    RecordBatch::try_new(Arc::clone(output_schema), columns)
        .map_err(|error| operator_error(node_id, &error.to_string()))
}

fn plan_parallel_columnar_cuts(
    input: &RecordBatch,
    compiled: &CompiledCrossSectionSpec,
    context: &StreamOperatorContext<'_>,
) -> Option<Vec<usize>> {
    let times = super::times(input, compiled).values();
    let lanes = cs_parallel_lanes(times.len(), MIN_PARALLEL_ROWS, context);
    (lanes >= 2)
        .then(|| plan_time_group_cuts(times, lanes))
        .flatten()
}

fn batch_workers() -> usize {
    tokio::runtime::Handle::try_current()
        .ok()
        .map_or(1, |handle| handle.metrics().num_workers())
        .clamp(1, MAX_LANES)
}

fn batch_min_parallel_rows(compiled: &CompiledCrossSectionSpec) -> usize {
    if let [output] = compiled.outputs.as_slice()
        && matches!(output.evaluation, super::CompiledEvaluation::Mean { .. })
    {
        MIN_MEAN_BATCH_PARALLEL_ROWS
    } else {
        MIN_BATCH_PARALLEL_ROWS
    }
}

fn run_batch_slice(
    input: &RecordBatch,
    times: &[i64],
    range: Range<usize>,
    compiled: &CompiledCrossSectionSpec,
    output_schema: &SchemaRef,
    node_id: &str,
    col_workers: usize,
) -> Result<RecordBatch> {
    let eval_input = super::prepare_f64_eval_record(input, compiled);
    let derived = super::fast_ops::eval_slice_columns_with_workers(
        &eval_input,
        times,
        range.clone(),
        compiled,
        col_workers,
        &|| Ok(()),
    )?;
    let derived = super::finalize_derived_outputs(input, &range, compiled, derived);
    assemble_slice_record(input, &range, derived, output_schema, node_id)
}

fn run_slice_lanes(
    input: &RecordBatch,
    group_ids: &[i64],
    cuts: &[usize],
    compiled: &CompiledCrossSectionSpec,
    output_schema: &SchemaRef,
    node_id: &str,
    col_workers: usize,
) -> Result<Vec<RecordBatch>> {
    let mut ranges = cuts.windows(2).map(|w| w[0]..w[1]);
    let first = ranges.next().expect("cuts has at least one range");
    std::thread::scope(|scope| {
        let handles = ranges
            .map(|range| {
                scope.spawn(move || {
                    run_batch_slice(
                        input,
                        group_ids,
                        range,
                        compiled,
                        output_schema,
                        node_id,
                        col_workers,
                    )
                })
            })
            .collect::<Vec<_>>();
        let mut out = Vec::with_capacity(handles.len() + 1);
        out.push(run_batch_slice(
            input,
            group_ids,
            first,
            compiled,
            output_schema,
            node_id,
            col_workers,
        )?);
        for handle in handles {
            out.push(handle.join().unwrap_or_else(|_| {
                Err(operator_error(node_id, "cross-section batch lane panicked"))
            })?);
        }
        Ok(out)
    })
}

fn build_single_slice_record(
    input: &RecordBatch,
    times: &[i64],
    compiled: &CompiledCrossSectionSpec,
    output_schema: &SchemaRef,
    node_id: &str,
    col_groups: usize,
    workers: usize,
) -> Result<Vec<RecordBatch>> {
    if col_groups > 1 {
        return Ok(vec![run_batch_slice(
            input,
            times,
            0..times.len(),
            compiled,
            output_schema,
            node_id,
            workers,
        )?]);
    }
    Ok(vec![super::build_record(
        input,
        compiled,
        output_schema,
        node_id,
    )?])
}

/// Evaluates all columnar cross-section outputs across timestamp-aligned batch
/// slices in parallel without concatenating output buffers.
pub(in super::super) fn build_records_batch(
    input: &RecordBatch,
    compiled: &CompiledCrossSectionSpec,
    output_schema: &SchemaRef,
    node_id: &str,
) -> Result<Vec<RecordBatch>> {
    let times = super::times(input, compiled).values();
    let workers = batch_workers();
    let min_rows = batch_min_parallel_rows(compiled);
    let col_groups = super::fast_ops::group_outputs(compiled).len();
    if workers < 2 || times.len() < min_rows {
        return Ok(vec![super::build_record(
            input,
            compiled,
            output_schema,
            node_id,
        )?]);
    }
    let Some(cuts) = plan_time_group_cuts(times, workers) else {
        return build_single_slice_record(
            input,
            times,
            compiled,
            output_schema,
            node_id,
            col_groups,
            workers,
        );
    };
    let time_lanes = cuts.len() - 1;
    let col_workers = if time_lanes < workers && col_groups > 1 {
        (workers / time_lanes).max(1)
    } else {
        1
    };
    run_slice_lanes(
        input,
        times,
        &cuts,
        compiled,
        output_schema,
        node_id,
        col_workers,
    )
}

fn run_partitioned_time_lanes(
    input: &RecordBatch,
    cuts: &[usize],
    partition: usize,
    compiled: &CompiledCrossSectionSpec,
    output_schema: &SchemaRef,
    node_id: &str,
) -> Result<Vec<RecordBatch>> {
    let mut ranges = cuts.windows(2).map(|w| w[0]..w[1]);
    let first = ranges.next().expect("cuts has at least one range");
    std::thread::scope(|scope| {
        let handles = ranges
            .map(|range| {
                let slice = input.slice(range.start, range.len());
                scope.spawn(move || {
                    super::eval_partitioned_slice(
                        slice,
                        partition,
                        compiled,
                        output_schema,
                        node_id,
                    )
                })
            })
            .collect::<Vec<_>>();
        let mut out = Vec::with_capacity(handles.len() + 1);
        out.push(super::eval_partitioned_slice(
            input.slice(first.start, first.len()),
            partition,
            compiled,
            output_schema,
            node_id,
        )?);
        for handle in handles {
            out.push(handle.join().unwrap_or_else(|_| {
                Err(operator_error(node_id, "cross-section batch lane panicked"))
            })?);
        }
        Ok(out)
    })
}

fn run_partitioned_single_stamp(
    input: RecordBatch,
    partition: usize,
    workers: usize,
    compiled: &CompiledCrossSectionSpec,
    output_schema: &SchemaRef,
    node_id: &str,
) -> Result<Vec<RecordBatch>> {
    let ordered = super::reorder_for_partition(input, partition, compiled, node_id)?;
    let keys = super::partition_keys(&ordered, partition);
    let stamps = super::times(&ordered, compiled).values();
    let group_ids = super::partition_group_ids(stamps, keys);
    let Some(cuts) = plan_time_group_cuts(&group_ids, workers) else {
        let eval_input = super::prepare_f64_eval_record(&ordered, compiled);
        let range = 0..ordered.num_rows();
        let derived = super::fast_ops::eval_slice_columns(
            &eval_input,
            &group_ids,
            range.clone(),
            compiled,
            &|| Ok(()),
        )?;
        let derived = super::finalize_derived_outputs(&ordered, &range, compiled, derived);
        let columns = ordered.columns().iter().cloned().chain(derived).collect();
        return RecordBatch::try_new(Arc::clone(output_schema), columns)
            .map(|record| vec![record])
            .map_err(|error| operator_error(node_id, &error.to_string()));
    };
    run_slice_lanes(
        &ordered,
        &group_ids,
        &cuts,
        compiled,
        output_schema,
        node_id,
        1,
    )
}

/// Evaluates partitioned columnar cross-section outputs across parallel batch
/// slices, running partition reordering and `fast_ops` concurrently per slice.
pub(super) fn build_partitioned_records_batch(
    input: RecordBatch,
    partition: usize,
    compiled: &CompiledCrossSectionSpec,
    output_schema: &SchemaRef,
    node_id: &str,
) -> Result<Vec<RecordBatch>> {
    let workers = batch_workers();
    if workers < 2 || input.num_rows() < MIN_BATCH_PARALLEL_ROWS {
        return super::eval_partitioned_slice(input, partition, compiled, output_schema, node_id)
            .map(|record| vec![record]);
    }
    let times = super::times(&input, compiled).values();
    if let Some(cuts) = plan_time_group_cuts(times, workers) {
        return run_partitioned_time_lanes(
            &input,
            &cuts,
            partition,
            compiled,
            output_schema,
            node_id,
        );
    }
    run_partitioned_single_stamp(input, partition, workers, compiled, output_schema, node_id)
}

fn pair_strictly_ordered(
    times: &[i64],
    entities: &StringArray,
    sequences: &[u64],
    left: usize,
    right: usize,
) -> bool {
    match times[left].cmp(&times[right]) {
        Ordering::Less => true,
        Ordering::Equal => {
            let left_ent = entities.is_valid(left).then(|| entities.value(left));
            let right_ent = entities.is_valid(right).then(|| entities.value(right));
            left_ent
                .cmp(&right_ent)
                .then_with(|| sequences[left].cmp(&sequences[right]))
                .is_lt()
        }
        Ordering::Greater => false,
    }
}

fn verify_canonical_slice(
    times: &[i64],
    entities: &StringArray,
    sequences: &[u64],
    start: usize,
    end: usize,
) -> bool {
    let limit = end.min(times.len().saturating_sub(1));
    (start..limit).all(|left| pair_strictly_ordered(times, entities, sequences, left, left + 1))
}

fn verify_canonical_non_periodic_parallel(
    times: &[i64],
    entities: &StringArray,
    sequences: &[u64],
    workers: usize,
) -> bool {
    let rows = times.len();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .filter_map(|lane| {
                let start = lane * rows / workers;
                let end = (lane + 1) * rows / workers;
                (start < end).then(|| {
                    scope.spawn(move || {
                        verify_canonical_slice(times, entities, sequences, start, end)
                    })
                })
            })
            .collect();
        handles.into_iter().all(|h| h.join().unwrap_or(false))
    })
}

fn verify_canonical_periodic_parallel(
    times: &[i64],
    entities: &StringArray,
    period: usize,
    displacement: i32,
    workers: usize,
) -> bool {
    let rows = times.len();
    let total_cycles = rows.div_ceil(period);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .filter_map(|lane| {
                let start = (lane * total_cycles / workers) * period;
                let end = (((lane + 1) * total_cycles / workers) * period).min(rows);
                (start < end).then(|| {
                    scope.spawn(move || {
                        verify_periodic_slice(times, entities, period, displacement, start..end)
                    })
                })
            })
            .collect();
        handles.into_iter().all(|h| h.join().unwrap_or(false))
    })
}

/// Parallel canonical check for a single large batch-mode record (periodic or
/// non-periodic).
pub(super) fn try_canonical_batch_parallel(
    records: &[RecordBatch],
    compiled: &CompiledCrossSectionSpec,
) -> Option<RecordBatch> {
    let [record] = records else {
        return None;
    };
    let workers = batch_workers();
    let rows = record.num_rows();
    if workers < 2 || rows < MIN_PERIODIC_VERIFY_ROWS {
        return None;
    }
    let keys = Keys::read(record, compiled);
    let times = keys.times.values();
    if keys.times.null_count() != 0 || keys.sequences.null_count() != 0 {
        return None;
    }
    let ok = if let Some((period, displacement)) = candidate_ordered_period(times, keys.entities) {
        verify_canonical_periodic_parallel(times, keys.entities, period, displacement, workers)
    } else {
        verify_canonical_non_periodic_parallel(
            times,
            keys.entities,
            keys.sequences.values(),
            workers,
        )
    };
    ok.then(|| record.clone())
}

/// Builds output record batches for `emit_columnar`, keeping parallel lane
/// slices directly without re-allocating or copying a concatenated output array.
pub(in super::super) async fn build_records_async(
    input: &RecordBatch,
    compiled: &CompiledCrossSectionSpec,
    output_schema: &SchemaRef,
    context: &StreamOperatorContext<'_>,
) -> Result<Vec<RecordBatch>> {
    let Some(cuts) = plan_parallel_columnar_cuts(input, compiled, context) else {
        return Ok(vec![super::build_record(
            input,
            compiled,
            output_schema,
            context.operator_id(),
        )?]);
    };
    let runner = ManagedMorselRunner::new(context.job(), Some(cuts.len() - 1))?;
    let operator_id = context.operator_id();
    let shared_id: Arc<str> = operator_id.into();
    let shared_compiled = Arc::new(compiled.clone());
    let task_id = context.task_id();
    let mut futures = Vec::with_capacity(cuts.len() - 1);
    for pair in cuts.windows(2) {
        let range = pair[0]..pair[1];
        let rows = range.len();
        let work = ColumnarSliceWork {
            input: input.clone(),
            compiled: Arc::clone(&shared_compiled),
            output_schema: Arc::clone(output_schema),
            range,
            operator_id: Arc::clone(&shared_id),
        };
        let cost = MorselCost {
            rows,
            scratch_bytes: 8_192,
            output_bytes: rows
                .saturating_mul(size_of::<f64>())
                .saturating_mul(compiled.outputs.len().max(1)),
        };
        let morsel = ManagedMorsel::new(work, cost, ColumnarSliceWork::run);
        futures.push(runner.execute(operator_id, task_id, morsel, |error| {
            map_worker_error(operator_id, error)
        }));
    }
    try_join_all(futures).await
}

/// Builds partitioned columnar output record batches on `morsel_pool` across
/// timestamp-aligned lanes for streaming `CrossSectionOperator`.
pub(in super::super) async fn build_partitioned_records_async(
    input: &RecordBatch,
    partition: usize,
    compiled: &CompiledCrossSectionSpec,
    output_schema: &SchemaRef,
    context: &StreamOperatorContext<'_>,
) -> Result<Vec<RecordBatch>> {
    let Some(cuts) = plan_parallel_columnar_cuts(input, compiled, context) else {
        return Ok(vec![super::eval_partitioned_slice(
            input.clone(),
            partition,
            compiled,
            output_schema,
            context.operator_id(),
        )?]);
    };
    let runner = ManagedMorselRunner::new(context.job(), Some(cuts.len() - 1))?;
    let operator_id = context.operator_id();
    let shared_id: Arc<str> = operator_id.into();
    let shared_compiled = Arc::new(compiled.clone());
    let task_id = context.task_id();
    let mut futures = Vec::with_capacity(cuts.len() - 1);
    for pair in cuts.windows(2) {
        let range = pair[0]..pair[1];
        let rows = range.len();
        let work = PartitionedSliceWork {
            input: input.slice(range.start, rows),
            partition,
            compiled: Arc::clone(&shared_compiled),
            output_schema: Arc::clone(output_schema),
            operator_id: Arc::clone(&shared_id),
        };
        let cost = MorselCost {
            rows,
            scratch_bytes: rows.saturating_mul(16).saturating_add(8_192),
            output_bytes: rows
                .saturating_mul(size_of::<f64>())
                .saturating_mul(compiled.outputs.len().max(1)),
        };
        let morsel = ManagedMorsel::new(work, cost, PartitionedSliceWork::run);
        futures.push(runner.execute(operator_id, task_id, morsel, |error| {
            map_worker_error(operator_id, error)
        }));
    }
    try_join_all(futures).await
}

fn repeat_bytes_doubled(cycle_bytes: &[u8], cycles: usize) -> Option<Vec<u8>> {
    let target_bytes = cycles.checked_mul(cycle_bytes.len())?;
    let mut values = Vec::with_capacity(target_bytes);
    if target_bytes == 0 {
        return Some(values);
    }
    values.extend_from_slice(cycle_bytes);
    while values.len().saturating_mul(2) <= target_bytes {
        values.extend_from_within(..);
    }
    if values.len() < target_bytes {
        let rem = target_bytes - values.len();
        values.extend_from_within(..rem);
    }
    Some(values)
}

fn build_repeated_offsets(cycle_lengths: &[i32], cycles: usize, rows: usize) -> Option<Vec<i32>> {
    let mut offsets = Vec::with_capacity(rows + 1);
    offsets.push(0_i32);
    let mut cursor = 0_i32;
    for _ in 0..cycles {
        for &len in cycle_lengths {
            cursor = cursor.checked_add(len)?;
            offsets.push(cursor);
        }
    }
    Some(offsets)
}

fn build_sorted_periodic_strings(
    entities: &StringArray,
    order: &[usize],
    rows: usize,
) -> Option<ArrayRef> {
    let cycles = rows / order.len();
    let mut cycle_bytes = Vec::new();
    let mut cycle_lengths = Vec::with_capacity(order.len());
    for &src in order {
        let s = entities.value(src);
        cycle_bytes.extend_from_slice(s.as_bytes());
        cycle_lengths.push(i32::try_from(s.len()).ok()?);
    }
    let values = repeat_bytes_doubled(&cycle_bytes, cycles)?;
    let offsets = build_repeated_offsets(&cycle_lengths, cycles, rows)?;
    let array = StringArray::try_new(
        OffsetBuffer::new(ScalarBuffer::from(offsets)),
        Buffer::from_vec(values),
        None,
    )
    .ok()?;
    Some(Arc::new(array))
}

fn gather_u64_periodic(src: &[u64], order: &[usize]) -> ArrayRef {
    let period = order.len();
    let mut dst = Vec::with_capacity(src.len());
    for chunk in src.chunks_exact(period) {
        for &idx in order {
            dst.push(chunk[idx]);
        }
    }
    Arc::new(UInt64Array::from(dst))
}

fn gather_f64_periodic(src: &[f64], order: &[usize]) -> ArrayRef {
    let period = order.len();
    let mut dst = Vec::with_capacity(src.len());
    for chunk in src.chunks_exact(period) {
        for &idx in order {
            dst.push(chunk[idx]);
        }
    }
    Arc::new(Float64Array::from(dst))
}

fn build_periodic_u32_indices(rows: usize, order: &[usize]) -> Option<UInt32Array> {
    let period = order.len();
    let _ = u32::try_from(rows).ok()?;
    let mut indices = Vec::with_capacity(rows);
    for start in (0..rows).step_by(period) {
        for &idx in order {
            indices.push(u32::try_from(start + idx).ok()?);
        }
    }
    Some(UInt32Array::from(indices))
}

fn gather_typed_periodic(col: &ArrayRef, order: &[usize]) -> Option<ArrayRef> {
    if col.null_count() != 0 {
        return None;
    }
    if let Some(arr) = col.as_any().downcast_ref::<UInt64Array>() {
        return Some(gather_u64_periodic(arr.values(), order));
    }
    col.as_any()
        .downcast_ref::<Float64Array>()
        .map(|arr| gather_f64_periodic(arr.values(), order))
}

fn reorder_column_periodic(
    col: &ArrayRef,
    col_idx: usize,
    order: &[usize],
    compiled: &CompiledCrossSectionSpec,
    entities: &StringArray,
    fallback_indices: &mut Option<UInt32Array>,
) -> Option<ArrayRef> {
    if col_idx == compiled.event_time_index {
        return Some(Arc::clone(col));
    }
    if col_idx == compiled.entity_columns[0].index {
        return build_sorted_periodic_strings(entities, order, col.len());
    }
    if let Some(gathered) = gather_typed_periodic(col, order) {
        return Some(gathered);
    }
    let indices = match fallback_indices {
        Some(existing) => existing,
        None => fallback_indices.insert(build_periodic_u32_indices(col.len(), order)?),
    };
    take(col.as_ref(), indices, None).ok()
}

/// Reorders a within-timestamp periodic batch without copying `event_time`
/// and without allocating a full-length index array for common numeric columns.
pub(super) fn reorder_periodic_record(
    record: &RecordBatch,
    keys: &Keys<'_>,
    order: &[usize],
    compiled: &CompiledCrossSectionSpec,
) -> Option<RecordBatch> {
    let mut fallback_indices = None;
    let mut columns = Vec::with_capacity(record.num_columns());
    for (col_idx, col) in record.columns().iter().enumerate() {
        columns.push(reorder_column_periodic(
            col,
            col_idx,
            order,
            compiled,
            keys.entities,
            &mut fallback_indices,
        )?);
    }
    RecordBatch::try_new(record.schema(), columns).ok()
}

struct ReorderColWork {
    col: ArrayRef,
    order: Arc<[usize]>,
    is_entity: bool,
}

impl ReorderColWork {
    fn run(self, lease: &MorselLease) -> Result<Option<ArrayRef>> {
        lease.check()?;
        if self.is_entity {
            let entities = self
                .col
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("validated Utf8 entity column");
            return Ok(build_sorted_periodic_strings(
                entities,
                &self.order,
                self.col.len(),
            ));
        }
        Ok(gather_typed_periodic(&self.col, &self.order))
    }
}

fn can_parallel_reorder_column(
    col: &ArrayRef,
    col_idx: usize,
    compiled: &CompiledCrossSectionSpec,
) -> bool {
    col_idx == compiled.event_time_index
        || col_idx == compiled.entity_columns[0].index
        || (col.null_count() == 0
            && (col.as_any().is::<UInt64Array>() || col.as_any().is::<Float64Array>()))
}

fn admit_parallel_reorder<'a>(
    records: &'a [RecordBatch],
    compiled: &CompiledCrossSectionSpec,
    watermark: Option<EventTime>,
    context: &StreamOperatorContext<'_>,
) -> Option<(&'a RecordBatch, Vec<usize>, usize)> {
    let [record] = records else {
        return None;
    };
    let lanes = cs_parallel_lanes(record.num_rows(), MIN_PARALLEL_ROWS, context);
    if lanes < 2 {
        return None;
    }
    let keys = Keys::read(record, compiled);
    let times = keys.times.values();
    let ordered = watermark.is_none_or(|wm| times.first().is_none_or(|&t| t > wm.as_micros()))
        && keys.is_time_ordered_after(times[0]);
    let order = ordered
        .then(|| super::repeated_permutation_order(&keys))
        .flatten()?;
    let supported = record
        .columns()
        .iter()
        .enumerate()
        .all(|(i, col)| can_parallel_reorder_column(col, i, compiled));
    supported.then_some((record, order, lanes))
}

/// Parallel column-wise periodic reordering for large disordered batches.
pub(super) async fn try_reorder_periodic_parallel(
    records: &[RecordBatch],
    compiled: &CompiledCrossSectionSpec,
    watermark: Option<EventTime>,
    context: &StreamOperatorContext<'_>,
) -> Result<Option<RecordBatch>> {
    let Some((record, order, lanes)) =
        admit_parallel_reorder(records, compiled, watermark, context)
    else {
        return Ok(None);
    };
    run_parallel_reorder_columns(record, compiled, Arc::from(order), lanes, context).await
}

fn assemble_reordered_columns(
    record: &RecordBatch,
    time_col: usize,
    results: Vec<Option<ArrayRef>>,
) -> Option<RecordBatch> {
    let mut columns = Vec::with_capacity(record.num_columns());
    let mut res_iter = results.into_iter();
    for col_idx in 0..record.num_columns() {
        let array = if col_idx == time_col {
            Arc::clone(record.column(time_col))
        } else {
            res_iter.next().flatten()?
        };
        columns.push(array);
    }
    RecordBatch::try_new(record.schema(), columns).ok()
}

async fn run_parallel_reorder_columns(
    record: &RecordBatch,
    compiled: &CompiledCrossSectionSpec,
    order: Arc<[usize]>,
    lanes: usize,
    context: &StreamOperatorContext<'_>,
) -> Result<Option<RecordBatch>> {
    let runner = ManagedMorselRunner::new(context.job(), Some(lanes))?;
    let operator_id = context.operator_id();
    let task_id = context.task_id();
    let mut futures = Vec::new();
    for (col_idx, col) in record.columns().iter().enumerate() {
        if col_idx == compiled.event_time_index {
            continue;
        }
        let work = ReorderColWork {
            col: Arc::clone(col),
            order: Arc::clone(&order),
            is_entity: col_idx == compiled.entity_columns[0].index,
        };
        let cost = MorselCost {
            rows: col.len(),
            scratch_bytes: 4_096,
            output_bytes: col.len().saturating_mul(8),
        };
        let morsel = ManagedMorsel::new(work, cost, ReorderColWork::run);
        futures.push(runner.execute(operator_id, task_id, morsel, |error| {
            map_worker_error(operator_id, error)
        }));
    }
    let results = try_join_all(futures).await?;
    Ok(assemble_reordered_columns(
        record,
        compiled.event_time_index,
        results,
    ))
}

fn offset_lag_block_matches(offsets: &[i32], period: usize, displacement: i32) -> bool {
    const BLOCK: usize = 32;
    let (earlier, left) = offsets[..offsets.len() - period].as_chunks::<BLOCK>();
    let (later, right) = offsets[period..].as_chunks::<BLOCK>();
    for (a, b) in earlier.iter().zip(later) {
        let mut diff = 0;
        for i in 0..BLOCK {
            diff |= (b[i] - a[i]) ^ displacement;
        }
        if diff != 0 {
            return false;
        }
    }
    left.iter().zip(right).all(|(&a, &b)| b - a == displacement)
}

fn verify_periodic_slice(
    times: &[i64],
    entities: &StringArray,
    period: usize,
    displacement: i32,
    range: Range<usize>,
) -> bool {
    let Some(lag) = usize::try_from(displacement).ok().filter(|&l| l != 0) else {
        return false;
    };
    let mut previous = range.start.checked_sub(1).map(|idx| times[idx]);
    for tick in times[range.clone()].chunks(period) {
        if previous.is_some_and(|last| last >= tick[0]) || !tick.is_sorted() {
            return false;
        }
        previous = tick.last().copied();
    }
    slice_utf8_repeats(entities, period, displacement, lag, range)
}

fn slice_utf8_repeats(
    entities: &StringArray,
    period: usize,
    displacement: i32,
    lag: usize,
    range: Range<usize>,
) -> bool {
    let offsets = entities.value_offsets();
    let base = offsets[0];
    let start_off = offsets[range.start];
    let expected_shift = i64::try_from(range.start / period)
        .ok()
        .and_then(|c| c.checked_mul(i64::from(displacement)));
    if expected_shift != Some(i64::from(start_off) - i64::from(base)) {
        return false;
    }
    let slice_offsets = &offsets[range.start..=range.end];
    let first_cycle_len = period.min(range.len());
    let first_ok = (0..=first_cycle_len).all(|i| slice_offsets[i] - start_off == offsets[i] - base);
    if !first_ok {
        return false;
    }
    if range.len() > period && !offset_lag_block_matches(slice_offsets, period, displacement) {
        return false;
    }
    slice_bytes_repeat(entities, offsets, lag, range)
}

fn slice_bytes_repeat(
    entities: &StringArray,
    offsets: &[i32],
    lag: usize,
    range: Range<usize>,
) -> bool {
    let (Ok(b0), Ok(s0), Ok(s1)) = (
        usize::try_from(offsets[0]),
        usize::try_from(offsets[range.start]),
        usize::try_from(offsets[range.end]),
    ) else {
        return false;
    };
    let bytes = entities.value_data();
    let (Some(template), Some(slice)) = (bytes.get(b0..b0.saturating_add(lag)), bytes.get(s0..s1))
    else {
        return false;
    };
    if slice.len() <= lag {
        return template.starts_with(slice);
    }
    let prefix = slice.len() - lag;
    slice[..lag] == *template && slice[lag..] == slice[..prefix]
}

fn find_ordered_period(times: &[i64], entities: &StringArray) -> Option<usize> {
    let period = times.partition_point(|&t| t == times[0]);
    if period < 2 || period >= times.len() || entities.value(period) != entities.value(0) {
        return None;
    }
    let last = entities.len() - 1;
    let ordered = entities.value(last) == entities.value(last % period)
        && (2..period).all(|row| entities.value(row - 1) < entities.value(row));
    ordered.then_some(period)
}

fn candidate_ordered_period(times: &[i64], entities: &StringArray) -> Option<(usize, i32)> {
    let eligible = times.len() >= MIN_PERIODIC_VERIFY_ROWS
        && times[0] == times[1]
        && entities.null_count() == 0
        && entities.value(0) < entities.value(1);
    let period = eligible
        .then(|| find_ordered_period(times, entities))
        .flatten()?;
    let offsets = entities.value_offsets();
    let displacement = offsets[period] - offsets[0];
    (displacement > 0).then_some((period, displacement))
}

struct VerifySliceWork {
    record: RecordBatch,
    time_col: usize,
    entity_col: usize,
    period: usize,
    displacement: i32,
    range: Range<usize>,
}

impl VerifySliceWork {
    fn run(self, lease: &MorselLease) -> Result<bool> {
        lease.check()?;
        let times = self
            .record
            .column(self.time_col)
            .as_any()
            .downcast_ref::<TimestampMicrosecondArray>()
            .expect("validated TimestampMicrosecond column")
            .values();
        let entities = self
            .record
            .column(self.entity_col)
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("validated Utf8 entity column");
        Ok(verify_periodic_slice(
            times,
            entities,
            self.period,
            self.displacement,
            self.range,
        ))
    }
}

fn admit_canonical_parallel<'a>(
    records: &'a [RecordBatch],
    compiled: &CompiledCrossSectionSpec,
    watermark: Option<EventTime>,
    context: &StreamOperatorContext<'_>,
) -> Option<(&'a RecordBatch, usize, i32, usize)> {
    let [record] = records else {
        return None;
    };
    let keys = Keys::read(record, compiled);
    let times = keys.times.values();
    if keys.times.null_count() != 0
        || keys.sequences.null_count() != 0
        || watermark.is_some_and(|value| times.first().is_some_and(|&t| t <= value.as_micros()))
    {
        return None;
    }
    let (period, displacement) = candidate_ordered_period(times, keys.entities)?;
    let lanes = cs_parallel_lanes(times.len(), MIN_PERIODIC_VERIFY_ROWS, context);
    (lanes >= 2).then_some((record, period, displacement, lanes))
}

/// Parallel canonical periodic check for a single large record batch.
pub(super) async fn try_canonical_parallel(
    records: &[RecordBatch],
    compiled: &CompiledCrossSectionSpec,
    watermark: Option<EventTime>,
    context: &StreamOperatorContext<'_>,
) -> Result<Option<RecordBatch>> {
    let Some((record, period, displacement, lanes)) =
        admit_canonical_parallel(records, compiled, watermark, context)
    else {
        return Ok(None);
    };
    let rows = record.num_rows();
    let total_cycles = rows.div_ceil(period);
    let runner = ManagedMorselRunner::new(context.job(), Some(lanes))?;
    let operator_id = context.operator_id();
    let task_id = context.task_id();
    let mut futures = Vec::with_capacity(lanes);
    for lane in 0..lanes {
        let start = (lane * total_cycles / lanes) * period;
        let end = (((lane + 1) * total_cycles / lanes) * period).min(rows);
        if start >= end {
            continue;
        }
        let work = VerifySliceWork {
            record: record.clone(),
            time_col: compiled.event_time_index,
            entity_col: compiled.entity_columns[0].index,
            period,
            displacement,
            range: start..end,
        };
        let cost = MorselCost {
            rows: end - start,
            scratch_bytes: 4_096,
            output_bytes: 0,
        };
        let morsel = ManagedMorsel::new(work, cost, VerifySliceWork::run);
        futures.push(runner.execute(operator_id, task_id, morsel, |error| {
            map_worker_error(operator_id, error)
        }));
    }
    let results = try_join_all(futures).await?;
    Ok(results.into_iter().all(|ok| ok).then(|| record.clone()))
}
