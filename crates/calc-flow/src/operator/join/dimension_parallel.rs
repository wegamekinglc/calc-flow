//! Parallel dense-dimension fast path for transient inner `StreamJoinOperator`
//! batches with fused `HotProjection` (`[sequence, left_price * right_factor]`).

use std::{
    collections::{BTreeMap, VecDeque},
    ops::Range,
    sync::Arc,
};

use datafusion::arrow::{
    array::{Array, ArrayRef, Float64Array, StringArray, UInt64Array},
    datatypes::SchemaRef,
    record_batch::{RecordBatch, RecordBatchOptions},
};
use futures::future::try_join_all;
use hashbrown::HashMap;

use super::{
    BatchEventTimes, HotProjection, JoinSide, SidePlan, StreamJoinOperator, StreamJoinType,
    admission_masks::{self, CleanRecordFacts, JoinIngressItem},
    checked_metric, counter_overflow, operator_error,
    runs::{DenseDimensionRun, RunId, RunState, fixed_output_row_bytes},
};
use crate::{
    Batch, BatchMetadata, CalcFlowError, EdgeBudget, Result, StreamCollector,
    StreamOperatorContext,
    operator::periodic_utf8,
    runtime::streaming::morsel_pool::{
        ManagedMorsel, ManagedMorselRunner, MorselCost, MorselLease,
    },
};

const MIN_PARALLEL_ROWS: usize = 65_536;
const MAX_LANES: usize = 8;

/// Cached read-only lookup built once per live right dimension `RunId`.
pub(super) struct DimensionLookup {
    run_id: RunId,
    by_key: HashMap<Box<[u8]>, f64, ahash::RandomState>,
    min_covered: i64,
    max_covered: i64,
}

impl DimensionLookup {
    fn matches(&self, run: &DenseDimensionRun<'_>) -> bool {
        self.run_id == run.id
            && self.min_covered == run.min_covered
            && self.max_covered == run.max_covered
    }

    fn build(run: &DenseDimensionRun<'_>, key_col: usize, factor_col: usize) -> Option<Arc<Self>> {
        let keys = run
            .payload
            .column(key_col)
            .as_any()
            .downcast_ref::<StringArray>()?;
        let factors = run
            .payload
            .column(factor_col)
            .as_any()
            .downcast_ref::<Float64Array>()?;
        if keys.null_count() != 0 || factors.null_count() != 0 {
            return None;
        }
        let factor_vals = factors.values();
        if factor_vals.iter().any(|value| value.is_nan()) {
            return None;
        }
        let mut by_key = HashMap::with_capacity_and_hasher(keys.len(), ahash::RandomState::new());
        for row in 0..keys.len() {
            by_key.insert(keys.value(row).as_bytes().into(), factor_vals[row]);
        }
        Some(Arc::new(Self {
            run_id: run.id,
            by_key,
            min_covered: run.min_covered,
            max_covered: run.max_covered,
        }))
    }
}

pub(super) enum DimensionAttempt {
    Handled,
    Fallback(VecDeque<JoinIngressItem>),
}

#[derive(Clone, Copy)]
struct LeftCols {
    key: usize,
    seq: usize,
    price: usize,
}

#[derive(Clone)]
struct SliceJob {
    record: RecordBatch,
    range: Range<usize>,
    cols: LeftCols,
    lookup: Arc<DimensionLookup>,
    output_schema: SchemaRef,
    operator_name: Arc<str>,
}

fn eval_periodic_values(
    keys: &StringArray,
    prices: &[f64],
    period: usize,
    lookup: &DimensionLookup,
) -> Option<Vec<f64>> {
    let mut cycle = Vec::with_capacity(period);
    for idx in 0..period {
        let &factor = lookup.by_key.get(keys.value(idx).as_bytes())?;
        cycle.push(factor);
    }
    let len = prices.len();
    let mut out = Vec::with_capacity(len);
    let full = len / period;
    for tick in 0..full {
        let src = &prices[tick * period..(tick + 1) * period];
        out.extend(src.iter().zip(&cycle).map(|(&p, &f)| p * f));
    }
    let rem = len % period;
    if rem > 0 {
        let src = &prices[full * period..];
        out.extend(src.iter().zip(&cycle[..rem]).map(|(&p, &f)| p * f));
    }
    Some(out)
}

fn eval_hash_values(
    keys: &StringArray,
    prices: &[f64],
    lookup: &DimensionLookup,
) -> Option<Vec<f64>> {
    let mut out = Vec::with_capacity(prices.len());
    for (row, &price) in prices.iter().enumerate() {
        let &factor = lookup.by_key.get(keys.value(row).as_bytes())?;
        out.push(price * factor);
    }
    Some(out)
}

fn output_sequence_column(record: &RecordBatch, col: usize, range: &Range<usize>) -> ArrayRef {
    let column = record.column(col);
    let data = column.to_data();
    let exact_owner = column.offset() == 0
        && data
            .buffers()
            .first()
            .is_some_and(|buf| buf.len() == column.len().saturating_mul(size_of::<u64>()));
    if exact_owner {
        return column.slice(range.start, range.len());
    }
    let values = column
        .as_any()
        .downcast_ref::<UInt64Array>()
        .expect("validated UInt64 sequence column");
    Arc::new(UInt64Array::from(values.values()[range.clone()].to_vec()))
}

fn eval_slice_record(job: &SliceJob) -> Result<Option<RecordBatch>> {
    let len = job.range.len();
    let key_array = job.record.column(job.cols.key).slice(job.range.start, len);
    let keys = key_array
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("validated Utf8 key column");
    let price_col = job
        .record
        .column(job.cols.price)
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("validated Float64 price column");
    let prices = &price_col.values()[job.range.clone()];
    let values = if let Some(period) = periodic_utf8::repeated_utf8_period(keys) {
        eval_periodic_values(keys, prices, period, &job.lookup)
    } else {
        eval_hash_values(keys, prices, &job.lookup)
    };
    let Some(values) = values else {
        return Ok(None);
    };
    let seq = output_sequence_column(&job.record, job.cols.seq, &job.range);
    let columns: Vec<ArrayRef> = vec![seq, Arc::new(Float64Array::from(values))];
    RecordBatch::try_new_with_options(
        Arc::clone(&job.output_schema),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(len)),
    )
    .map(Some)
    .map_err(|error| {
        operator_error(
            &job.operator_name,
            &format!("dimension join output: {error}"),
        )
    })
}

fn resolve_lookup(
    state: &RunState,
    cache: &mut Option<Arc<DimensionLookup>>,
    right_key_col: usize,
    right_factor_col: usize,
) -> Option<Arc<DimensionLookup>> {
    let run = state.dense_dimension_right_run()?;
    if let Some(existing) = cache.as_ref()
        && existing.matches(&run)
    {
        return Some(Arc::clone(existing));
    }
    let built = DimensionLookup::build(&run, right_key_col, right_factor_col)?;
    *cache = Some(Arc::clone(&built));
    Some(built)
}

fn eligible_projection(operator: &StreamJoinOperator) -> Option<(HotProjection, LeftCols, usize)> {
    #[cfg(test)]
    if operator.payload_projection.is_some() {
        return None;
    }
    if operator.spec.join_type != StreamJoinType::Inner {
        return None;
    }
    let proj = operator.hot_projection?;
    if proj.right_sequence.is_some() {
        return None;
    }
    let compiled = operator.retained_compiled();
    let (&[left_key], &[right_key]) = (
        compiled.left_key_indices.as_slice(),
        compiled.right_key_indices.as_slice(),
    ) else {
        return None;
    };
    let left_cols = LeftCols {
        key: left_key,
        seq: proj.sequence,
        price: proj.left_price,
    };
    Some((proj, left_cols, right_key))
}

fn check_left_record_columns(record: &RecordBatch, cols: LeftCols) -> bool {
    let Some(keys) = record
        .column(cols.key)
        .as_any()
        .downcast_ref::<StringArray>()
    else {
        return false;
    };
    let Some(seq) = record
        .column(cols.seq)
        .as_any()
        .downcast_ref::<UInt64Array>()
    else {
        return false;
    };
    let Some(price) = record
        .column(cols.price)
        .as_any()
        .downcast_ref::<Float64Array>()
    else {
        return false;
    };
    keys.null_count() == 0 && seq.null_count() == 0 && price.null_count() == 0
}

fn clean_facts_admitted(
    facts: CleanRecordFacts,
    watermark: i128,
    threshold: i128,
    lookup: &DimensionLookup,
) -> bool {
    if facts.rows == 0 {
        return true;
    }
    i128::from(facts.min_time) >= watermark
        && i128::from(facts.max_time) < threshold
        && facts.min_time >= lookup.min_covered
        && facts.max_time <= lookup.max_covered
}

async fn collect_stream_fact(
    prep: &crate::operator::ingress::Preparation,
    context: &StreamOperatorContext<'_>,
    drained: &mut VecDeque<JoinIngressItem>,
) -> Result<Option<CleanRecordFacts>> {
    let item = prep.join_stream().await?;
    context.check_cancelled()?;
    match item {
        JoinIngressItem::CleanMicros(clean) => {
            drained.push_back(JoinIngressItem::CleanMicros(clean));
            Ok(Some(clean))
        }
        JoinIngressItem::Masks(chunk) => {
            drained.push_back(JoinIngressItem::Masks(chunk));
            Ok(None)
        }
    }
}

async fn collect_record_facts(
    operator: &StreamJoinOperator,
    records: &[RecordBatch],
    plan: &SidePlan,
    ingress: &str,
    context: &StreamOperatorContext<'_>,
) -> Result<(Option<Vec<CleanRecordFacts>>, VecDeque<JoinIngressItem>)> {
    let mut drained = VecDeque::new();
    let mut facts = Vec::with_capacity(records.len());
    let join_stream = context
        .ingress_preparation()
        .filter(|prep| prep.is_join_stream());
    for record in records {
        let maybe_clean = if let Some(prep) = join_stream {
            collect_stream_fact(prep, context, &mut drained).await?
        } else {
            let times = BatchEventTimes::new(
                record.column(plan.event_time_index).as_ref(),
                &operator.name,
                ingress,
            )?;
            admission_masks::clean_record_facts(record, &plan.key_indices, &times)
        };
        let Some(clean) = maybe_clean else {
            return Ok((None, drained));
        };
        facts.push(clean);
    }
    Ok((Some(facts), drained))
}

fn lane_count(total_rows: usize, context: &StreamOperatorContext<'_>) -> usize {
    if total_rows < MIN_PARALLEL_ROWS {
        return 1;
    }
    let Some(owner) = context.job().morsel_owner() else {
        return 1;
    };
    let workers =
        tokio::runtime::Handle::try_current().map_or(1, |handle| handle.metrics().num_workers());
    let lanes = owner.parallelism(workers).min(workers).min(MAX_LANES);
    let charge_bytes = total_rows.saturating_mul(16).saturating_add(4096);
    if lanes >= 2 && owner.admits(total_rows, charge_bytes) {
        lanes
    } else {
        1
    }
}

fn plan_slice_jobs(
    records: &[RecordBatch],
    cols: LeftCols,
    lookup: &Arc<DimensionLookup>,
    output_schema: &SchemaRef,
    operator_name: &Arc<str>,
    max_chunk_rows: usize,
    lanes: usize,
) -> Vec<SliceJob> {
    let mut jobs = Vec::new();
    for record in records {
        let rows = record.num_rows();
        if rows == 0 {
            continue;
        }
        let target = if lanes > 1 {
            rows.div_ceil(lanes).min(max_chunk_rows).max(1)
        } else {
            max_chunk_rows.max(1)
        };
        for start in (0..rows).step_by(target) {
            let end = (start + target).min(rows);
            jobs.push(SliceJob {
                record: record.clone(),
                range: start..end,
                cols,
                lookup: Arc::clone(lookup),
                output_schema: Arc::clone(output_schema),
                operator_name: Arc::clone(operator_name),
            });
        }
    }
    jobs
}

fn execute_slice_jobs_serial(
    jobs: &[SliceJob],
    context: &StreamOperatorContext<'_>,
) -> Result<Option<Vec<RecordBatch>>> {
    let mut records = Vec::with_capacity(jobs.len());
    for job in jobs {
        context.check_cancelled()?;
        let Some(record) = eval_slice_record(job)? else {
            return Ok(None);
        };
        records.push(record);
    }
    Ok(Some(records))
}

fn map_worker_error(operator_name: &str, error: CalcFlowError) -> CalcFlowError {
    match error {
        CalcFlowError::Cancelled { .. } => error,
        other => operator_error(operator_name, &format!("dimension join worker: {other}")),
    }
}

async fn execute_slice_jobs(
    jobs: Vec<SliceJob>,
    lanes: usize,
    operator_name: &str,
    context: &StreamOperatorContext<'_>,
) -> Result<Option<Vec<RecordBatch>>> {
    if lanes <= 1 || jobs.len() <= 1 {
        return execute_slice_jobs_serial(&jobs, context);
    }
    let runner = ManagedMorselRunner::new(context.job(), Some(lanes))?;
    let task_id = context.task_id();
    let futures = jobs.into_iter().map(|job| {
        let rows = job.range.len();
        let cost = MorselCost {
            rows,
            scratch_bytes: 4096,
            output_bytes: rows.saturating_mul(16),
        };
        let work = ManagedMorsel::new(job, cost, |job, lease: &MorselLease| {
            lease.check()?;
            eval_slice_record(&job)
        });
        runner.execute(operator_name, task_id, work, |error| {
            map_worker_error(operator_name, error)
        })
    });
    let results = try_join_all(futures).await?;
    Ok(results.into_iter().collect())
}

fn pack_individual_envelopes(
    records: Vec<RecordBatch>,
    template: &BatchMetadata,
    first_sequence: u64,
) -> Result<Vec<Batch>> {
    records
        .into_iter()
        .enumerate()
        .map(|(idx, record)| {
            let seq = first_sequence
                .checked_add(u64::try_from(idx).unwrap_or(u64::MAX))
                .ok_or_else(|| counter_overflow(template.source(), "output sequence"))?;
            Batch::table(vec![record], template.with_sequence(seq))
        })
        .collect()
}

fn envelope_would_overflow(
    cur_rows: usize,
    cur_bytes: usize,
    rows: usize,
    bytes: usize,
    budget: EdgeBudget,
) -> bool {
    rows > budget.max_rows - cur_rows || bytes > budget.max_bytes - cur_bytes
}

#[derive(Default)]
struct EnvelopeAcc {
    records: Vec<RecordBatch>,
    rows: usize,
    bytes: usize,
}

impl EnvelopeAcc {
    fn push(
        &mut self,
        record: RecordBatch,
        template: &BatchMetadata,
        first_sequence: u64,
        budget: EdgeBudget,
        envelopes: &mut Vec<Batch>,
    ) -> Result<()> {
        let rows = record.num_rows();
        let bytes = Batch::table(vec![record.clone()], template.clone())?.estimated_bytes()?;
        if !self.records.is_empty()
            && envelope_would_overflow(self.rows, self.bytes, rows, bytes, budget)
        {
            flush_envelope(&mut self.records, template, first_sequence, envelopes)?;
            self.rows = 0;
            self.bytes = 0;
        }
        self.records.push(record);
        self.rows += rows;
        self.bytes += bytes;
        Ok(())
    }

    fn finish(
        &mut self,
        template: &BatchMetadata,
        first_sequence: u64,
        envelopes: &mut Vec<Batch>,
    ) -> Result<()> {
        if self.records.is_empty() {
            return Ok(());
        }
        flush_envelope(&mut self.records, template, first_sequence, envelopes)
    }
}

fn pack_envelopes(
    records: Vec<RecordBatch>,
    operator_name: &str,
    first_sequence: u64,
    budget: EdgeBudget,
    pack_terminal: bool,
) -> Result<Vec<Batch>> {
    let template = BatchMetadata::new(operator_name, first_sequence, BTreeMap::new())?;
    if !pack_terminal {
        return pack_individual_envelopes(records, &template, first_sequence);
    }
    let mut envelopes = Vec::new();
    let mut acc = EnvelopeAcc::default();
    for record in records {
        acc.push(record, &template, first_sequence, budget, &mut envelopes)?;
    }
    acc.finish(&template, first_sequence, &mut envelopes)?;
    Ok(envelopes)
}

fn flush_envelope(
    records: &mut Vec<RecordBatch>,
    template: &BatchMetadata,
    first_sequence: u64,
    envelopes: &mut Vec<Batch>,
) -> Result<()> {
    let seq = first_sequence
        .checked_add(u64::try_from(envelopes.len()).unwrap_or(u64::MAX))
        .ok_or_else(|| counter_overflow(template.source(), "output sequence"))?;
    let owned = std::mem::take(records);
    envelopes.push(Batch::table(owned, template.with_sequence(seq))?);
    Ok(())
}

fn max_chunk_rows(schema: &SchemaRef, budget: EdgeBudget) -> Option<usize> {
    let row_bytes = fixed_output_row_bytes(schema, true)?;
    let per_chunk = budget
        .max_bytes
        .checked_div(row_bytes)
        .unwrap_or(budget.max_rows)
        .min(budget.max_rows);
    (per_chunk > 0).then_some(per_chunk)
}

struct ReadyRequest {
    cols: LeftCols,
    lookup: Arc<DimensionLookup>,
    output_schema: SchemaRef,
    chunk_limit: usize,
}

fn fits_transient_limits(
    state: &RunState,
    operator: &StreamJoinOperator,
    total_rows: usize,
) -> bool {
    let Ok(rows_u64) = u64::try_from(total_rows) else {
        return false;
    };
    rows_u64 <= operator.spec.limits.max_matches_per_input_batch()
        && state
            .next_row_id(JoinSide::Left)
            .checked_add(rows_u64)
            .is_some()
}

fn prepare_request(
    state: &RunState,
    cache: &mut Option<Arc<DimensionLookup>>,
    operator: &StreamJoinOperator,
    batch: &Batch,
    budget: EdgeBudget,
) -> Option<ReadyRequest> {
    let (proj, cols, right_key) = eligible_projection(operator)?;
    let left_width = operator.retained_schema(0).fields().len();
    let lookup = resolve_lookup(state, cache, right_key, proj.right_price - left_width)?;
    let output_schema = operator.output_ports[0].schema()?.clone();
    let chunk_limit = max_chunk_rows(&output_schema, budget)?;
    let records = batch.table_payload().ok()?.batches();
    let valid = fits_transient_limits(state, operator, batch.num_rows())
        && records
            .iter()
            .all(|record| check_left_record_columns(record, cols));
    valid.then_some(ReadyRequest {
        cols,
        lookup,
        output_schema,
        chunk_limit,
    })
}

fn commit_transient_counters(
    state: &mut RunState,
    operator: &mut StreamJoinOperator,
    total_rows: usize,
    emitted_count: usize,
    emitted_rows: u64,
    context: &StreamOperatorContext<'_>,
) -> Result<()> {
    state.advance_transient_left(total_rows, emitted_count)?;
    operator.state.next_left_row_id = state.next_row_id(JoinSide::Left);
    operator.state.next_output_sequence = state.next_output_sequence();
    operator.state.metrics.emitted_match_rows = emitted_rows;
    operator.ingress_progress = context.ingress_progress().clone();
    Ok(())
}

async fn emit_and_commit(
    state: &mut RunState,
    operator: &mut StreamJoinOperator,
    out_records: Vec<RecordBatch>,
    total_rows: usize,
    context: &StreamOperatorContext<'_>,
    output: &mut dyn StreamCollector,
) -> Result<()> {
    let envelopes = pack_envelopes(
        out_records,
        &operator.name,
        state.next_output_sequence(),
        context.output_budget(),
        operator.terminal_hot_output_packing(),
    )?;
    let rows_u64 =
        u64::try_from(total_rows).map_err(|_| counter_overflow(&operator.name, "matched rows"))?;
    let emitted = checked_metric(
        operator.state.metrics.emitted_match_rows,
        rows_u64,
        &operator.name,
        "emitted_match_rows",
    )?;
    let emitted_count = envelopes.len();
    for envelope in envelopes {
        context.check_cancelled()?;
        output.emit("output", envelope).await?;
    }
    commit_transient_counters(state, operator, total_rows, emitted_count, emitted, context)
}

async fn validate_transient_facts(
    operator: &StreamJoinOperator,
    records: &[RecordBatch],
    plan: &SidePlan,
    ingress: &str,
    lookup: &DimensionLookup,
    context: &StreamOperatorContext<'_>,
) -> Result<(bool, VecDeque<JoinIngressItem>)> {
    let mask_ctx = admission_masks::AdmissionMaskContext {
        record: &records[0],
        plan,
        side_progress: context.ingress_progress().get(ingress),
        opposite: context.ingress_progress().get(plan.opposite_ingress()),
        bounds: operator.spec.bounds,
    };
    let watermark = admission_masks::watermark_for(&mask_ctx);
    let threshold = admission_masks::retain_threshold_for(&mask_ctx);
    if threshold == i128::MIN {
        return Ok((false, VecDeque::new()));
    }
    let (maybe_facts, drained) =
        collect_record_facts(operator, records, plan, ingress, context).await?;
    let admitted = maybe_facts.is_some_and(|facts| {
        facts
            .iter()
            .all(|item| clean_facts_admitted(*item, watermark, threshold, lookup))
    });
    Ok((admitted, drained))
}

async fn run_dimension_jobs(
    records: &[RecordBatch],
    total_rows: usize,
    req: &ReadyRequest,
    operator_name: &str,
    context: &StreamOperatorContext<'_>,
) -> Result<Option<Vec<RecordBatch>>> {
    let lanes = lane_count(total_rows, context);
    let op_name: Arc<str> = operator_name.into();
    let jobs = plan_slice_jobs(
        records,
        req.cols,
        &req.lookup,
        &req.output_schema,
        &op_name,
        req.chunk_limit,
        lanes,
    );
    execute_slice_jobs(jobs, lanes, operator_name, context).await
}

async fn execute_prepared(
    state: &mut RunState,
    operator: &mut StreamJoinOperator,
    input: (&str, &Batch, &SidePlan),
    req: &ReadyRequest,
    context: &StreamOperatorContext<'_>,
    output: &mut dyn StreamCollector,
) -> Result<DimensionAttempt> {
    let (ingress, batch, plan) = input;
    let records = batch.table_payload()?.batches();
    let (admitted, drained) =
        validate_transient_facts(operator, records, plan, ingress, &req.lookup, context).await?;
    if !admitted {
        return Ok(DimensionAttempt::Fallback(drained));
    }
    let Some(out_records) =
        run_dimension_jobs(records, batch.num_rows(), req, &operator.name, context).await?
    else {
        return Ok(DimensionAttempt::Fallback(drained));
    };
    emit_and_commit(
        state,
        operator,
        out_records,
        batch.num_rows(),
        context,
        output,
    )
    .await?;
    Ok(DimensionAttempt::Handled)
}

/// Attempts the zero-copy parallel dense-dimension fast path for a transient
/// `"left"` inner join batch. Any non-matching condition returns
/// `DimensionAttempt::Fallback(drained)` with all consumed ingress items preserved.
pub(super) async fn try_execute(
    state: &mut RunState,
    cache: &mut Option<Arc<DimensionLookup>>,
    operator: &mut StreamJoinOperator,
    input: (&str, &Batch, &SidePlan),
    context: &StreamOperatorContext<'_>,
    output: &mut dyn StreamCollector,
) -> Result<DimensionAttempt> {
    let (ingress, batch, _) = input;
    if ingress != "left" || batch.num_rows() < MIN_PARALLEL_ROWS {
        return Ok(DimensionAttempt::Fallback(VecDeque::new()));
    }
    let Some(req) = prepare_request(state, cache, operator, batch, context.output_budget()) else {
        return Ok(DimensionAttempt::Fallback(VecDeque::new()));
    };
    execute_prepared(state, operator, input, &req, context, output).await
}
