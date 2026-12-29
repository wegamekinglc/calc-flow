//! Managed `morsel_pool` parallelism for streaming `StreamJoinOperator`
//! probe, run-build, bucket merge, and output materialization.
//!
//! Uses immutable `Arc<Side>` and `Arc<MaterializeView>` views so `'static + Send`
//! morsels run with zero bucket cloning while preserving exact match/state limits,
//! atomic commit semantics, and zero-overhead serial execution when no pool or
//! fewer than 2 workers are available.

use std::{collections::BTreeMap, mem::size_of, ops::Range, sync::Arc};

use datafusion::arrow::datatypes::SchemaRef;
use futures::future::try_join_all;

use super::{
    Batch, BatchMetadata, Bucket, BucketLookup, GroupId, HotProjection, Incoming, InputMatches,
    JoinSide, JoinTimeBounds, LocatorEntry, Prepared, Probe, ProbeCursors, Run, RunId,
    RunOutputContext, RunPayloads, RunState, Side, StreamJoinType, finite_parallel,
    merge_one_bucket, next_output_sequence, opposite, pack_output_envelopes, run_error,
};
use crate::{
    CalcFlowError, EdgeBudget, Result, StreamCollector, StreamOperatorContext,
    runtime::streaming::morsel_pool::{
        ManagedMorsel, ManagedMorselRunner, MorselCost, MorselLease,
    },
};

const MAX_STREAM_LANES: usize = 8;

/// Immutable `'static + Send + Sync` view over one opposite Join side and
/// output layout used by `morsel_pool` materialization workers.
pub(super) struct MaterializeView {
    pub(super) name: Arc<str>,
    pub(super) opposite_side: Arc<Side>,
    pub(super) schema: SchemaRef,
    pub(super) projection: Option<Arc<[usize]>>,
    pub(super) product: Option<HotProjection>,
    pub(super) join_type: StreamJoinType,
    pub(super) left_width: usize,
    pub(super) budget: EdgeBudget,
}

impl MaterializeView {
    pub(super) fn new(
        state: &RunState,
        incoming_is_left: bool,
        output: &RunOutputContext<'_>,
    ) -> Arc<Self> {
        let opposite_side = if incoming_is_left {
            JoinSide::Right
        } else {
            JoinSide::Left
        };
        Arc::new(Self {
            name: Arc::from(state.name.as_str()),
            opposite_side: Arc::clone(&state.sides[opposite_side.index()]),
            schema: Arc::clone(output.schema),
            projection: output.projection.map(Arc::from),
            product: output.product,
            join_type: output.join_type,
            left_width: output.left_width,
            budget: output.budget,
        })
    }

    pub(super) fn output_context(&self) -> RunOutputContext<'_> {
        let mut ctx = RunOutputContext::new(
            &self.schema,
            self.projection.as_deref(),
            self.left_width,
            self.budget,
        );
        ctx.product = self.product;
        ctx.join_type = self.join_type;
        ctx
    }
}

fn stream_workers(context: &StreamOperatorContext<'_>) -> usize {
    let job = context.job();
    if job.morsel_owner().is_none() {
        return 1;
    }
    // The shared pool is sized for the host, even on a single-worker runtime.
    let workers =
        tokio::runtime::Handle::try_current().map_or(1, |handle| handle.metrics().num_workers());
    workers.min(job.morsel_worker_count()).min(MAX_STREAM_LANES)
}

pub(in crate::operator::join) fn has_stream_pool(context: &StreamOperatorContext<'_>) -> bool {
    stream_workers(context) >= 2
}

pub(super) fn stream_lanes(
    context: &StreamOperatorContext<'_>,
    items: usize,
    total_rows: usize,
) -> usize {
    if items < 2 || total_rows < finite_parallel::MIN_PARALLEL_ROWS {
        return 1;
    }
    stream_workers(context).min(items)
}

fn map_morsel_error(error: CalcFlowError) -> CalcFlowError {
    match error {
        CalcFlowError::Cancelled { .. } => error,
        other => run_error(format!("Join morsel worker: {other}")),
    }
}

fn probe_inner_checked(
    opposite_side: &Side,
    incoming: &Incoming,
    bounds: JoinTimeBounds,
    incoming_is_left: bool,
    lease: &MorselLease,
) -> Result<Probe> {
    lease.check()?;
    if opposite_side.buckets.is_empty() {
        return Ok(Probe::default());
    }
    if let Some(probe) = Probe::dense_matches(opposite_side, incoming, bounds, incoming_is_left) {
        return Ok(probe);
    }
    probe_inner_scan(opposite_side, incoming, bounds, incoming_is_left, lease)
}

fn probe_inner_scan(
    opposite_side: &Side,
    incoming: &Incoming,
    bounds: JoinTimeBounds,
    incoming_is_left: bool,
    lease: &MorselLease,
) -> Result<Probe> {
    let mut probe = Probe::default();
    let buckets = BucketLookup::new(&opposite_side.buckets, incoming.len());
    let mut cursors = ProbeCursors::default();
    for row in 0..incoming.len() {
        if row.is_multiple_of(256) {
            lease.check()?;
        }
        let group = incoming.groups[row];
        if let Some(bucket) = buckets.get(group) {
            let range = super::super::native_lookup::time_range(
                bounds,
                incoming_is_left,
                incoming.times[row],
            );
            finite_parallel::probe_bucket_row(
                &mut probe,
                &mut cursors,
                row,
                incoming.len(),
                bucket,
                group,
                range,
            )?;
        }
    }
    Ok(probe)
}

struct ProbeBuildWork {
    opposite: Arc<Side>,
    bounds: JoinTimeBounds,
    incoming_is_left: bool,
    items: Vec<(u64, Incoming)>,
}

fn run_probe_build_morsel(
    work: ProbeBuildWork,
    lease: &MorselLease,
) -> Result<Vec<(Prepared, Option<Arc<Run>>)>> {
    let mut out = Vec::with_capacity(work.items.len());
    for (run_id, incoming) in work.items {
        let probe = probe_inner_checked(
            &work.opposite,
            &incoming,
            work.bounds,
            work.incoming_is_left,
            lease,
        )?;
        lease.check()?;
        let run = Run::new(RunId(run_id), &incoming)?;
        out.push((
            Prepared {
                incoming_is_left: work.incoming_is_left,
                incoming,
                probe,
            },
            run,
        ));
    }
    Ok(out)
}

pub(super) async fn prepare_inner_stream_parallel(
    state: &mut RunState,
    incoming_side: JoinSide,
    incoming: Vec<Incoming>,
    matches: &mut InputMatches,
    lanes: usize,
    context: &StreamOperatorContext<'_>,
) -> Result<finite_parallel::PreparedMorsels> {
    let first_run = state.next_run;
    let (next_run, next_row_id) = finite_parallel::validate_incoming_frontiers(
        &incoming,
        state.next_row_id(incoming_side),
        first_run,
    )?;
    let chunks = finite_parallel::split_into_lanes(
        finite_parallel::assign_run_ids(incoming, first_run),
        lanes,
    );
    let opposite_side = Arc::clone(&state.sides[opposite(incoming_side).index()]);
    let bounds = state.bounds;
    let incoming_is_left = incoming_side == JoinSide::Left;
    let runner = ManagedMorselRunner::new(context.job(), Some(chunks.len()))?;
    let op_id = context.operator_id();
    let task_id = context.task_id();
    let mut futures = Vec::with_capacity(chunks.len());
    for items in chunks {
        let rows: usize = items.iter().map(|(_, m)| m.len()).sum();
        let work = ProbeBuildWork {
            opposite: Arc::clone(&opposite_side),
            bounds,
            incoming_is_left,
            items,
        };
        let cost = MorselCost {
            rows: rows.max(1),
            scratch_bytes: rows * size_of::<LocatorEntry>(),
            output_bytes: 0,
        };
        let morsel = ManagedMorsel::new(work, cost, run_probe_build_morsel);
        futures.push(runner.execute(op_id, task_id, morsel, map_morsel_error));
    }
    let results = try_join_all(futures).await?;
    finite_parallel::collect_prepared_inner(state, results, matches, next_run, next_row_id)
}

struct BucketMergeWork {
    side: Arc<Side>,
    entries: Vec<(GroupId, Vec<LocatorEntry>)>,
}

fn run_bucket_merge_morsel(
    work: BucketMergeWork,
    lease: &MorselLease,
) -> Result<Vec<(GroupId, Bucket)>> {
    let mut out = Vec::with_capacity(work.entries.len());
    for (idx, (group, entries)) in work.entries.into_iter().enumerate() {
        if idx.is_multiple_of(64) {
            lease.check()?;
        }
        out.push(merge_one_bucket(&work.side, group, entries));
    }
    Ok(out)
}

pub(super) async fn merge_buckets_stream_parallel(
    side: &Arc<Side>,
    grouped: Vec<(GroupId, Vec<LocatorEntry>)>,
    lanes: usize,
    context: &StreamOperatorContext<'_>,
) -> Result<Vec<(GroupId, Bucket)>> {
    if grouped.len() < 8 {
        return Ok(grouped
            .into_iter()
            .map(|(group, entries)| merge_one_bucket(side, group, entries))
            .collect());
    }
    let chunks = finite_parallel::split_into_lanes(grouped, lanes.min(8));
    let runner = ManagedMorselRunner::new(context.job(), Some(chunks.len()))?;
    let op_id = context.operator_id();
    let task_id = context.task_id();
    let mut futures = Vec::with_capacity(chunks.len());
    for entries in chunks {
        let rows: usize = entries.iter().map(|(_, e)| e.len()).sum();
        let work = BucketMergeWork {
            side: Arc::clone(side),
            entries,
        };
        let cost = MorselCost {
            rows: rows.max(1),
            scratch_bytes: rows * size_of::<LocatorEntry>(),
            output_bytes: rows * size_of::<LocatorEntry>(),
        };
        let morsel = ManagedMorsel::new(work, cost, run_bucket_merge_morsel);
        futures.push(runner.execute(op_id, task_id, morsel, map_morsel_error));
    }
    let parts = try_join_all(futures).await?;
    let mut merged = Vec::new();
    for part in parts {
        merged.extend(part);
    }
    Ok(merged)
}

struct MaterializeWork {
    view: Arc<MaterializeView>,
    pieces: Vec<Prepared>,
}

fn run_materialize_morsel(work: MaterializeWork, lease: &MorselLease) -> Result<Vec<Vec<Batch>>> {
    let output = work.view.output_context();
    let mut metadata = None;
    let mut out = Vec::with_capacity(work.pieces.len());
    for piece in work.pieces {
        lease.check()?;
        let batches = piece.materialize_with_side(
            &work.view.opposite_side,
            &work.view.name,
            &output,
            None,
            &mut metadata,
            &mut || lease.check(),
        )?;
        out.push(batches);
    }
    Ok(out)
}

pub(super) async fn materialize_outputs_stream_parallel(
    state: &RunState,
    prepared: Vec<Prepared>,
    output: &RunOutputContext<'_>,
    pack: bool,
    lanes: usize,
    context: &StreamOperatorContext<'_>,
) -> Result<(Vec<Vec<Batch>>, u64)> {
    let incoming_is_left = prepared[0].incoming_is_left;
    let view = MaterializeView::new(state, incoming_is_left, output);
    let chunks = finite_parallel::split_into_lanes(prepared, lanes);
    let runner = ManagedMorselRunner::new(context.job(), Some(chunks.len()))?;
    let op_id = context.operator_id();
    let task_id = context.task_id();
    let mut futures = Vec::with_capacity(chunks.len());
    for pieces in chunks {
        let rows: usize = pieces.iter().map(|p| p.probe.len()).sum();
        let work = MaterializeWork {
            view: Arc::clone(&view),
            pieces,
        };
        let cost = MorselCost {
            rows: rows.max(1),
            scratch_bytes: rows * size_of::<u32>(),
            output_bytes: 0,
        };
        let morsel = ManagedMorsel::new(work, cost, run_materialize_morsel);
        futures.push(runner.execute(op_id, task_id, morsel, map_morsel_error));
    }
    let parts = try_join_all(futures).await?;
    let grouped = parts.into_iter().flatten().collect();
    finalize_materialized_outputs(state, grouped, output, pack, context)
}

fn finalize_materialized_outputs(
    state: &RunState,
    grouped: Vec<Vec<Batch>>,
    output: &RunOutputContext<'_>,
    pack: bool,
    context: &StreamOperatorContext<'_>,
) -> Result<(Vec<Vec<Batch>>, u64)> {
    if !pack {
        return finite_parallel::stamp_sequences(grouped, state.next_output, &state.name);
    }
    let template = BatchMetadata::new(&state.name, state.next_output, BTreeMap::new())?;
    let envelopes = pack_output_envelopes(
        grouped.into_iter().flatten(),
        &template,
        state.next_output,
        output.budget,
        &mut || context.check_cancelled(),
    )?;
    let next_output = next_output_sequence(state.next_output, envelopes.len())?;
    Ok((vec![envelopes], next_output))
}

struct DeferredGatherWork {
    view: Arc<MaterializeView>,
    pieces: Arc<[Prepared]>,
    piece_idx: usize,
    range: Range<usize>,
    metadata: BatchMetadata,
    sequence: u64,
}

fn run_deferred_gather_morsel(work: DeferredGatherWork, lease: &MorselLease) -> Result<Batch> {
    lease.check()?;
    let piece = &work.pieces[work.piece_idx];
    let layout = work.view.output_context();
    let mut payloads = RunPayloads {
        side: &work.view.opposite_side,
        by_id: BTreeMap::new(),
        last: None,
    };
    let record =
        piece.deferred_record(work.metadata.source(), &layout, &mut payloads, work.range)?;
    lease.check()?;
    let batch = Batch::table(vec![record], work.metadata.with_sequence(work.sequence))?;
    if batch.estimated_bytes()? > layout.budget.max_bytes {
        return Err(run_error("planned Join chunk exceeded its byte bound"));
    }
    Ok(batch)
}

pub(super) struct PlannedEmitTarget<'a> {
    pub(super) pieces: &'a Arc<[Prepared]>,
    pub(super) metadata: &'a BatchMetadata,
    pub(super) layout: &'a RunOutputContext<'a>,
}

struct PlannedWaveTarget<'a> {
    view: &'a Arc<MaterializeView>,
    pieces: &'a Arc<[Prepared]>,
    metadata: &'a BatchMetadata,
}

pub(super) async fn emit_planned_stream_parallel(
    state: &RunState,
    target: PlannedEmitTarget<'_>,
    waves: impl Iterator<Item = super::delivery::GatherWave>,
    lanes: usize,
    context: &StreamOperatorContext<'_>,
    output: &mut dyn StreamCollector,
) -> Result<()> {
    let incoming_is_left = target.pieces[0].incoming_is_left;
    let view = MaterializeView::new(state, incoming_is_left, target.layout);
    let runner = ManagedMorselRunner::new(context.job(), Some(lanes))?;
    let wave_target = PlannedWaveTarget {
        view: &view,
        pieces: target.pieces,
        metadata: target.metadata,
    };
    for wave in waves {
        emit_planned_wave(&runner, &wave_target, &wave, context, output).await?;
    }
    Ok(())
}

async fn emit_planned_wave(
    runner: &ManagedMorselRunner<'_>,
    target: &PlannedWaveTarget<'_>,
    wave: &[(usize, Range<usize>, u64)],
    context: &StreamOperatorContext<'_>,
    output: &mut dyn StreamCollector,
) -> Result<()> {
    context.check_cancelled()?;
    let op_id = context.operator_id();
    let task_id = context.task_id();
    let mut futures = Vec::with_capacity(wave.len());
    for &(piece_idx, ref range, sequence) in wave {
        let work = DeferredGatherWork {
            view: Arc::clone(target.view),
            pieces: Arc::clone(target.pieces),
            piece_idx,
            range: range.clone(),
            metadata: target.metadata.clone(),
            sequence,
        };
        let cost = MorselCost {
            rows: range.len().max(1),
            scratch_bytes: range.len() * size_of::<u32>(),
            output_bytes: 0,
        };
        let morsel = ManagedMorsel::new(work, cost, run_deferred_gather_morsel);
        futures.push(runner.execute(op_id, task_id, morsel, map_morsel_error));
    }
    let batches = try_join_all(futures).await?;
    for batch in batches {
        context.check_cancelled()?;
        output.emit("output", batch).await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::{sync::Arc, time::Duration};

    use datafusion::arrow::{
        array::{Float64Array, StringArray, TimestampMicrosecondArray},
        compute::concat_batches,
        datatypes::{DataType, Field, Schema, TimeUnit},
        record_batch::RecordBatch,
    };

    use crate::{
        Batch, BatchMetadata, CancellationToken, EdgeCollector, JoinStateLimits, JoinTimeBounds,
        JsonMap, OperatorMetadata, StreamJobContext, StreamJoinOperator, StreamJoinSpec,
        StreamOperator, StreamOperatorContext,
        runtime::streaming::{TaskId, morsel_pool::JobMorselOwner},
    };

    fn make_batch(
        rows: usize,
        syms: usize,
        base: i64,
        step: i64,
        scale: f64,
    ) -> (Arc<Schema>, Batch) {
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("sym", DataType::Utf8, false),
            Field::new("val", DataType::Float64, false),
        ]));
        let times: Vec<i64> = (0..rows)
            .map(|r| base + i64::try_from(r / syms).unwrap() * step)
            .collect();
        let keys: Vec<String> = (0..rows).map(|r| format!("K{:03}", r % syms)).collect();
        let vals: Vec<f64> = (0..rows)
            .map(|r| f64::from(u32::try_from(r % 97).unwrap()) * scale)
            .collect();
        let rec = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(times).with_timezone("UTC")),
                Arc::new(StringArray::from(keys)),
                Arc::new(Float64Array::from(vals)),
            ],
        )
        .unwrap();
        (
            schema,
            Batch::table(vec![rec], BatchMetadata::default()).unwrap(),
        )
    }

    fn drain_records(op: &StreamJoinOperator, out: &mut EdgeCollector) -> (Vec<u64>, RecordBatch) {
        let schema = op.output_ports()[0].schema().unwrap().clone();
        let mut seqs = Vec::new();
        let mut recs = Vec::new();
        for msg in out.drain("output") {
            let b = msg.as_data().unwrap();
            seqs.push(b.metadata().sequence());
            recs.extend(b.table_payload().unwrap().batches().iter().cloned());
        }
        (seqs, concat_batches(&schema, &recs).unwrap())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn streaming_join_morsel_pool_matches_serial_and_rolls_back_atomically() {
        let (ls, left) = make_batch(40_000, 64, 1_000_000, 1_000, 0.5);
        let (rs, right) = make_batch(40_000, 64, 1_000_000, 1_000, 1.25);
        let spec = StreamJoinSpec::inner(
            ["sym"],
            ["sym"],
            "ts",
            "ts",
            JoinTimeBounds::new(Duration::from_millis(2), Duration::from_millis(2)).unwrap(),
            JoinStateLimits::new(200_000, 128 * 1024 * 1024, 500_000).unwrap(),
        )
        .unwrap();

        let mut par =
            StreamJoinOperator::new("j", Arc::clone(&ls), Arc::clone(&rs), spec.clone()).unwrap();
        let mut ser = StreamJoinOperator::new("j", ls, rs, spec).unwrap();
        par.enable_native_checkpoint().unwrap();
        ser.enable_native_checkpoint().unwrap();

        let owner = JobMorselOwner::new(41, 2, Arc::default());
        owner.set_worker_limit_for_test(2);
        let par_job =
            StreamJobContext::new(41, "j", JsonMap::new(), None, CancellationToken::new())
                .with_morsel_owner(owner.clone());
        let par_ctx =
            StreamOperatorContext::new(&par_job, "j", None).with_task_id(Some(TaskId::new(1)));
        let ser_job =
            StreamJobContext::new(42, "j", JsonMap::new(), None, CancellationToken::new());
        let ser_ctx = StreamOperatorContext::new(&ser_job, "j", None);

        let mut par_out = EdgeCollector::new(par.output_ports().to_vec());
        let mut ser_out = EdgeCollector::new(ser.output_ports().to_vec());

        // Left build (triggers parallel bucket merge) + right probe (triggers parallel probe & materialization).
        par.process_data("left", left.clone(), &par_ctx, &mut par_out)
            .await
            .unwrap();
        ser.process_data("left", left, &ser_ctx, &mut ser_out)
            .await
            .unwrap();
        par.process_data("right", right.clone(), &par_ctx, &mut par_out)
            .await
            .unwrap();
        ser.process_data("right", right.clone(), &ser_ctx, &mut ser_out)
            .await
            .unwrap();

        assert!(owner.started_workers() >= 2);
        let (par_seqs, par_rec) = drain_records(&par, &mut par_out);
        let (ser_seqs, ser_rec) = drain_records(&ser, &mut ser_out);
        assert_eq!(par_rec, ser_rec);
        assert_eq!(par_seqs, ser_seqs);
        assert!(par_seqs.windows(2).all(|w| w[0] + 1 == w[1]));

        // Cancellation / rejection rollback leaves state committed counters unchanged.
        let mut tight_spec = StreamJoinSpec::inner(
            ["sym"],
            ["sym"],
            "ts",
            "ts",
            JoinTimeBounds::new(Duration::from_millis(2), Duration::from_millis(2)).unwrap(),
            JoinStateLimits::new(200_000, 128 * 1024 * 1024, 10).unwrap(),
        )
        .unwrap();
        let _ = &mut tight_spec;
        let mut tight = StreamJoinOperator::new(
            "jt",
            par.input_ports()[0].schema().unwrap().clone(),
            par.input_ports()[1].schema().unwrap().clone(),
            tight_spec,
        )
        .unwrap();
        tight.enable_native_checkpoint().unwrap();
        let mut tight_out = EdgeCollector::new(tight.output_ports().to_vec());
        tight
            .process_data("left", right.clone(), &par_ctx, &mut tight_out)
            .await
            .unwrap();
        assert!(
            tight
                .process_data("right", right, &par_ctx, &mut tight_out)
                .await
                .is_err()
        );
        assert!(tight_out.drain("output").is_empty());
        owner.close_and_drain().await.unwrap();
    }
}
