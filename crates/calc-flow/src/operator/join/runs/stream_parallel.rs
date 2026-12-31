//! Managed `morsel_pool` parallelism for streaming `StreamJoinOperator`
//! probe, run-build, bucket merge, and output materialization.
//!
//! Uses immutable `Arc<Side>` and `Arc<MaterializeView>` views so `'static + Send`
//! morsels run with zero bucket cloning while preserving exact match/state limits,
//! atomic commit semantics, and zero-overhead serial execution when no pool or
//! fewer than 2 workers are available.

use std::{collections::BTreeMap, mem::size_of, ops::Range, sync::Arc};

use datafusion::arrow::{
    array::{BooleanArray, BooleanBufferBuilder},
    datatypes::SchemaRef,
};
use futures::future::{try_join, try_join_all};

use super::{
    Batch, BatchMetadata, Bucket, BucketLookup, GroupId, HotProjection, Incoming, InputMatches,
    JoinSide, JoinTimeBounds, LocatorEntry, Prepared, Probe, ProbeCursors, Run, RunId,
    RunOutputContext, RunPayloads, RunState, Side, StreamJoinType, ensure_sorted_expiration,
    finite_parallel, merge_one_bucket, next_output_sequence, opposite, pack_output_envelopes,
    run_error, witnesses,
};
use crate::{
    CalcFlowError, EdgeBudget, Result, StreamCollector, StreamOperatorContext,
    runtime::streaming::morsel_pool::{
        JobMorselOwner, ManagedMorsel, ManagedMorselRunner, MorselCost, MorselLease,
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

fn job_workers(context: &StreamOperatorContext<'_>) -> usize {
    let job = context.job();
    if job.morsel_owner().is_none() {
        return 1;
    }
    job.morsel_worker_count().min(MAX_STREAM_LANES)
}

fn stream_workers(context: &StreamOperatorContext<'_>) -> usize {
    let workers =
        tokio::runtime::Handle::try_current().map_or(1, |handle| handle.metrics().num_workers());
    workers.min(job_workers(context))
}

pub(super) fn has_stream_pool(context: &StreamOperatorContext<'_>) -> bool {
    stream_workers(context) >= 2
}

fn is_band_product(product: Option<HotProjection>) -> bool {
    product.is_some_and(|p| p.right_sequence.is_some())
}

pub(in crate::operator::join) fn can_prepare_async(
    context: &StreamOperatorContext<'_>,
    product: Option<HotProjection>,
) -> bool {
    has_stream_pool(context) || (is_band_product(product) && job_workers(context) >= 2)
}

pub(super) fn stream_lanes(
    context: &StreamOperatorContext<'_>,
    items: usize,
    total_rows: usize,
) -> usize {
    lanes(stream_workers(context), items, total_rows)
}

fn lanes(workers: usize, items: usize, total_rows: usize) -> usize {
    if items < 2 || total_rows < finite_parallel::MIN_PARALLEL_ROWS {
        return 1;
    }
    workers.min(items)
}

// Fewer workers can combine several individually admissible pieces into an
// oversized task. Check the same contiguous groups and charges as submission
// before moving any input, so the caller can still use its ordered serial path.
fn admitted_lanes<T>(
    context: &StreamOperatorContext<'_>,
    workers: usize,
    items: &[T],
    total_rows: usize,
    rows: impl Fn(&T) -> usize,
    cost: fn(usize) -> MorselCost,
) -> usize {
    let lanes = lanes(workers, items.len(), total_rows);
    if lanes < 2 {
        return 1;
    }
    let Some(owner) = context.job().morsel_owner() else {
        return 1;
    };
    let admits = |rows| {
        let cost = cost(rows);
        owner.admits(
            cost.rows,
            cost.scratch_bytes.saturating_add(cost.output_bytes),
        )
    };
    if admits(total_rows)
        || items
            .chunks(finite_parallel::items_per_lane(items.len(), lanes))
            .all(|chunk| admits(chunk.iter().map(&rows).sum()))
    {
        lanes
    } else {
        1
    }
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

pub(super) fn probe_lanes(context: &StreamOperatorContext<'_>, incoming: &[Incoming]) -> usize {
    let total = incoming.iter().map(Incoming::len).sum();
    admitted_lanes(
        context,
        stream_workers(context),
        incoming,
        total,
        Incoming::len,
        probe_cost,
    )
}

fn probe_cost(rows: usize) -> MorselCost {
    MorselCost {
        rows: rows.max(1),
        scratch_bytes: rows.saturating_mul(size_of::<LocatorEntry>()),
        output_bytes: 0,
    }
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
        let morsel = ManagedMorsel::new(work, probe_cost(rows), run_probe_build_morsel);
        futures.push(runner.execute(op_id, task_id, morsel, map_morsel_error));
    }
    let results = try_join_all(futures).await?;
    finite_parallel::collect_prepared_inner(state, results, matches, next_run, next_row_id)
}

fn probe_left_semi_checked(
    opposite_side: &Side,
    incoming: &Incoming,
    bounds: JoinTimeBounds,
    lease: &MorselLease,
) -> Result<Probe> {
    lease.check()?;
    if opposite_side.buckets.is_empty() {
        return Ok(Probe::default());
    }
    probe_left_semi_scan(opposite_side, incoming, bounds, lease)
}

fn probe_left_semi_scan(
    opposite_side: &Side,
    incoming: &Incoming,
    bounds: JoinTimeBounds,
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
            let range = super::super::native_lookup::time_range(bounds, true, incoming.times[row]);
            let found = cursors.window(group, incoming.len(), bucket, range);
            if found.matches() != 0 {
                let window = found.range();
                probe.push(row, window.start..window.start + 1)?;
            }
        }
    }
    Ok(probe)
}

fn run_left_semi_morsel(
    work: ProbeBuildWork,
    lease: &MorselLease,
) -> Result<Vec<(Prepared, Option<Arc<Run>>)>> {
    let mut out = Vec::with_capacity(work.items.len());
    for (run_id, mut incoming) in work.items {
        let probe = probe_left_semi_checked(&work.opposite, &incoming, work.bounds, lease)?;
        witnesses::retain_unwitnessed(&mut incoming, &probe);
        lease.check()?;
        let run = Run::new(RunId(run_id), &incoming)?;
        out.push((
            Prepared {
                incoming_is_left: true,
                incoming,
                probe,
            },
            run,
        ));
    }
    Ok(out)
}

pub(super) async fn prepare_left_semi_stream_parallel(
    state: &mut RunState,
    incoming: Vec<Incoming>,
    matches: &mut InputMatches,
    lanes: usize,
    context: &StreamOperatorContext<'_>,
) -> Result<finite_parallel::PreparedMorsels> {
    let first_run = state.next_run;
    let (next_run, next_row_id) = finite_parallel::validate_incoming_frontiers(
        &incoming,
        state.next_row_id(JoinSide::Left),
        first_run,
    )?;
    let chunks = finite_parallel::split_into_lanes(
        finite_parallel::assign_run_ids(incoming, first_run),
        lanes,
    );
    let opposite_side = Arc::clone(&state.sides[JoinSide::Right.index()]);
    let bounds = state.bounds;
    let runner = ManagedMorselRunner::new(context.job(), Some(chunks.len()))?;
    let op_id = context.operator_id();
    let task_id = context.task_id();
    let mut futures = Vec::with_capacity(chunks.len());
    for items in chunks {
        let rows: usize = items.iter().map(|(_, m)| m.len()).sum();
        let work = ProbeBuildWork {
            opposite: Arc::clone(&opposite_side),
            bounds,
            incoming_is_left: true,
            items,
        };
        let morsel = ManagedMorsel::new(work, probe_cost(rows), run_left_semi_morsel);
        futures.push(runner.execute(op_id, task_id, morsel, map_morsel_error));
    }
    let results = try_join_all(futures).await?;
    finite_parallel::collect_prepared_inner(state, results, matches, next_run, next_row_id)
}

struct LeftAntiWork {
    opposite: Arc<Side>,
    bounds: JoinTimeBounds,
    max_matches: u64,
    items: Vec<(u64, Incoming)>,
}

type LeftAntiChunkResult = (Vec<(Prepared, Option<Arc<Run>>)>, Vec<u64>);

fn probe_left_anti_checked(
    opposite_side: &Side,
    incoming: &Incoming,
    bounds: JoinTimeBounds,
    max_matches: u64,
    absent_ids: &mut Vec<u64>,
    lease: &MorselLease,
) -> Result<BooleanArray> {
    let mut retained = BooleanBufferBuilder::new(incoming.len());
    let mut cursors = ProbeCursors::default();
    let buckets = BucketLookup::new(&opposite_side.buckets, incoming.len());
    for row in 0..incoming.len() {
        if row.is_multiple_of(256) {
            lease.check()?;
        }
        let group = incoming.groups[row];
        let absent = buckets.get(group).is_none_or(|bucket| {
            let range = super::super::native_lookup::time_range(bounds, true, incoming.times[row]);
            cursors
                .window(group, incoming.len(), bucket, range)
                .matches()
                == 0
        });
        let pending = incoming.retained(row);
        if !absent {
            retained.append(false);
            continue;
        }
        retained.append(pending);
        if !pending {
            absent_ids.push(incoming.row_ids[row]);
            if absent_ids.len() as u64 > max_matches {
                break;
            }
        }
    }
    Ok(BooleanArray::new(retained.finish(), None))
}

fn run_left_anti_morsel(work: LeftAntiWork, lease: &MorselLease) -> Result<LeftAntiChunkResult> {
    let mut out = Vec::with_capacity(work.items.len());
    let mut absent_ids = Vec::new();
    for (run_id, mut incoming) in work.items {
        incoming.retain = probe_left_anti_checked(
            &work.opposite,
            &incoming,
            work.bounds,
            work.max_matches,
            &mut absent_ids,
            lease,
        )?;
        lease.check()?;
        let run = Run::new(RunId(run_id), &incoming)?;
        out.push((
            Prepared {
                incoming_is_left: true,
                incoming,
                probe: Probe::default(),
            },
            run,
        ));
    }
    Ok((out, absent_ids))
}

pub(super) async fn prepare_left_anti_stream_parallel(
    state: &mut RunState,
    incoming: Vec<Incoming>,
    matches: &mut InputMatches,
    lanes: usize,
    context: &StreamOperatorContext<'_>,
) -> Result<finite_parallel::PreparedMorsels> {
    let first_run = state.next_run;
    let (next_run, next_row_id) = finite_parallel::validate_incoming_frontiers(
        &incoming,
        state.next_row_id(JoinSide::Left),
        first_run,
    )?;
    let chunks = finite_parallel::split_into_lanes(
        finite_parallel::assign_run_ids(incoming, first_run),
        lanes,
    );
    let opposite_side = Arc::clone(&state.sides[JoinSide::Right.index()]);
    let bounds = state.bounds;
    let max_matches = state.limits.max_matches_per_input_batch();
    let runner = ManagedMorselRunner::new(context.job(), Some(chunks.len()))?;
    let op_id = context.operator_id();
    let task_id = context.task_id();
    let mut futures = Vec::with_capacity(chunks.len());
    for items in chunks {
        let rows: usize = items.iter().map(|(_, m)| m.len()).sum();
        let work = LeftAntiWork {
            opposite: Arc::clone(&opposite_side),
            bounds,
            max_matches,
            items,
        };
        let morsel = ManagedMorsel::new(work, probe_cost(rows), run_left_anti_morsel);
        futures.push(runner.execute(op_id, task_id, morsel, map_morsel_error));
    }
    let chunk_results = try_join_all(futures).await?;
    let mut prepared_chunks = Vec::with_capacity(chunk_results.len());
    for (items, chunk_absent) in chunk_results {
        matches.count = matches
            .count
            .checked_add(chunk_absent.len())
            .ok_or_else(|| run_error("unmatched count overflowed"))?;
        state.check_match_limit(matches.count)?;
        matches.absent_ids.extend(chunk_absent);
        prepared_chunks.push(items);
    }
    finite_parallel::collect_prepared_inner(state, prepared_chunks, matches, next_run, next_row_id)
}

struct BucketMergeWork {
    side: Arc<Side>,
    entries: Vec<(GroupId, Vec<LocatorEntry>)>,
}

pub(super) fn merge_lanes(
    context: &StreamOperatorContext<'_>,
    grouped: &[(GroupId, Vec<LocatorEntry>)],
    added_rows: usize,
) -> usize {
    if grouped.len() < 8 {
        return 1;
    }
    admitted_lanes(
        context,
        stream_workers(context),
        grouped,
        added_rows,
        |(_, entries)| entries.len(),
        merge_cost,
    )
}

fn merge_cost(rows: usize) -> MorselCost {
    let bytes = rows.saturating_mul(size_of::<LocatorEntry>());
    MorselCost {
        rows: rows.max(1),
        scratch_bytes: bytes,
        output_bytes: bytes,
    }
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
    let chunks = finite_parallel::split_into_lanes(grouped, lanes);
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
        let morsel = ManagedMorsel::new(work, merge_cost(rows), run_bucket_merge_morsel);
        futures.push(runner.execute(op_id, task_id, morsel, map_morsel_error));
    }
    let parts = try_join_all(futures).await?;
    let mut merged = Vec::new();
    for part in parts {
        merged.extend(part);
    }
    Ok(merged)
}

fn expiration_cost(rows: usize) -> MorselCost {
    MorselCost {
        rows: rows.max(1),
        scratch_bytes: 0,
        output_bytes: rows.saturating_mul(size_of::<LocatorEntry>()),
    }
}

fn partition_dense_groups(
    counts: &[usize],
    lanes: usize,
    total_rows: usize,
) -> Vec<(Range<usize>, usize)> {
    let target = total_rows.div_ceil(lanes).max(1);
    let mut ranges = Vec::with_capacity(lanes);
    let mut start = 0;
    let mut acc = 0;
    for (idx, &count) in counts.iter().enumerate() {
        acc += count;
        let remaining_lanes = lanes.saturating_sub(ranges.len() + 1);
        if remaining_lanes > 0 && acc >= target {
            ranges.push((start..idx + 1, acc));
            start = idx + 1;
            acc = 0;
        }
    }
    if start < counts.len() && acc > 0 {
        ranges.push((start..counts.len(), acc));
    }
    ranges
}

fn admit_scatter_merge(
    owner: &JobMorselOwner,
    ranges: &[(Range<usize>, usize)],
    added_rows: usize,
) -> bool {
    let exp = expiration_cost(added_rows);
    if !owner.admits(exp.rows, exp.scratch_bytes.saturating_add(exp.output_bytes)) {
        return false;
    }
    ranges.iter().all(|&(_, rows)| {
        let cost = merge_cost(rows);
        owner.admits(
            cost.rows,
            cost.scratch_bytes.saturating_add(cost.output_bytes),
        )
    })
}

struct BucketScatterWork {
    side: Arc<Side>,
    runs: Arc<[Arc<Run>]>,
    group_start: usize,
    counts: Vec<usize>,
}

fn scatter_group_range(
    runs: &[Arc<Run>],
    group_start: usize,
    counts: Vec<usize>,
    lease: &MorselLease,
) -> Result<Vec<Vec<LocatorEntry>>> {
    let group_end = group_start + counts.len();
    let mut local: Vec<Vec<LocatorEntry>> = counts.into_iter().map(Vec::with_capacity).collect();
    for (run_idx, run) in runs.iter().enumerate() {
        if run_idx.is_multiple_of(8) {
            lease.check()?;
        }
        for &row in &run.order {
            let index = run.groups[row].index();
            if index >= group_start && index < group_end {
                local[index - group_start].push(run.entry_at(row));
            }
        }
    }
    Ok(local)
}

fn run_bucket_scatter_morsel(
    work: BucketScatterWork,
    lease: &MorselLease,
) -> Result<Vec<(GroupId, Bucket)>> {
    let local = scatter_group_range(&work.runs, work.group_start, work.counts, lease)?;
    let mut out = Vec::with_capacity(local.len());
    for (idx, entries) in local.into_iter().enumerate() {
        if idx.is_multiple_of(64) {
            lease.check()?;
        }
        if !entries.is_empty() {
            out.push(merge_one_bucket(&work.side, entries[0].group, entries));
        }
    }
    Ok(out)
}

struct ExpirationBuildWork {
    runs: Arc<[Arc<Run>]>,
    expiration_cap: usize,
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "ManagedMorsel executes callbacks with owned work values"
)]
fn run_expiration_build_morsel(
    work: ExpirationBuildWork,
    lease: &MorselLease,
) -> Result<Vec<LocatorEntry>> {
    let mut expiration = Vec::with_capacity(work.expiration_cap);
    for (run_idx, run) in work.runs.iter().enumerate() {
        if run_idx.is_multiple_of(8) {
            lease.check()?;
        }
        expiration.extend(run.entries());
    }
    ensure_sorted_expiration(&mut expiration);
    Ok(expiration)
}

fn plan_scatter_ranges(
    counts: &[usize],
    added_rows: usize,
    context: &StreamOperatorContext<'_>,
) -> Option<Vec<(Range<usize>, usize)>> {
    let workers = stream_workers(context);
    let active_groups = counts.iter().filter(|&&c| c > 0).count();
    if workers < 2 || active_groups < 8 {
        return None;
    }
    let owner = context.job().morsel_owner()?;
    let bucket_lanes = (workers - 1).max(1).min(active_groups);
    let ranges = partition_dense_groups(counts, bucket_lanes, added_rows);
    (!ranges.is_empty() && admit_scatter_merge(owner, &ranges, added_rows)).then_some(ranges)
}

pub(super) async fn try_scatter_merge_side_update(
    side: &Arc<Side>,
    runs: &[Arc<Run>],
    counts: &[usize],
    added_rows: usize,
    expiration_cap: usize,
    context: &StreamOperatorContext<'_>,
) -> Result<Option<(Vec<(GroupId, Bucket)>, Vec<LocatorEntry>)>> {
    let Some(ranges) = plan_scatter_ranges(counts, added_rows, context) else {
        return Ok(None);
    };
    let shared_runs: Arc<[Arc<Run>]> = Arc::from(runs);
    let runner = ManagedMorselRunner::new(context.job(), Some(ranges.len() + 1))?;
    let op_id = context.operator_id();
    let task_id = context.task_id();
    let bucket_futures: Vec<_> = ranges
        .into_iter()
        .map(|(range, lane_rows)| {
            let work = BucketScatterWork {
                side: Arc::clone(side),
                runs: Arc::clone(&shared_runs),
                group_start: range.start,
                counts: counts[range].to_vec(),
            };
            let morsel = ManagedMorsel::new(work, merge_cost(lane_rows), run_bucket_scatter_morsel);
            runner.execute(op_id, task_id, morsel, map_morsel_error)
        })
        .collect();
    let exp_morsel = ManagedMorsel::new(
        ExpirationBuildWork {
            runs: shared_runs,
            expiration_cap,
        },
        expiration_cost(added_rows),
        run_expiration_build_morsel,
    );
    let exp_future = runner.execute(op_id, task_id, exp_morsel, map_morsel_error);
    let (parts, expiration) = try_join(try_join_all(bucket_futures), exp_future).await?;
    let merged = parts.into_iter().flatten().collect();
    Ok(Some((merged, expiration)))
}

struct MaterializeWork {
    view: Arc<MaterializeView>,
    pieces: Vec<Prepared>,
}

pub(super) fn materialize_lanes(
    context: &StreamOperatorContext<'_>,
    prepared: &[Prepared],
    output: &RunOutputContext<'_>,
) -> usize {
    let matches = |p: &Prepared| p.probe.len();
    let total_matched: usize = prepared.iter().map(matches).sum();
    // Band products eagerly write both sequences and their product. Share
    // those writes across the job pool only for a bounded working set. Larger
    // fanouts keep the runtime width to avoid competing for memory bandwidth.
    let workers = if is_band_product(output.product)
        && super::fixed_output_row_bytes(output.schema, false)
            .and_then(|width| total_matched.checked_mul(width))
            .is_some_and(|bytes| bytes <= output.budget.max_bytes)
    {
        job_workers(context)
    } else {
        stream_workers(context)
    };
    admitted_lanes(
        context,
        workers,
        prepared,
        total_matched,
        matches,
        materialize_cost,
    )
}

fn materialize_cost(rows: usize) -> MorselCost {
    MorselCost {
        rows: rows.max(1),
        scratch_bytes: rows.saturating_mul(size_of::<u32>()),
        output_bytes: 0,
    }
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
        let cost = materialize_cost(pieces.iter().map(|p| p.probe.len()).sum());
        let work = MaterializeWork {
            view: Arc::clone(&view),
            pieces,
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
        let cost = materialize_cost(range.len());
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

    fn drain_records(out: &mut EdgeCollector) -> (Vec<u64>, Vec<Vec<RecordBatch>>) {
        out.drain("output")
            .into_iter()
            .map(|msg| {
                let batch = msg.as_data().unwrap();
                (
                    batch.metadata().sequence(),
                    batch.table_payload().unwrap().batches().to_vec(),
                )
            })
            .unzip()
    }

    #[test]
    fn test_fanout_stays_within_morsel_limits_across_worker_counts() {
        use crate::operator::{join::run_tests::fanout_input, keyed::MORSEL_ROWS};

        let owner = JobMorselOwner::new(41, 4, Arc::default());
        owner.set_worker_limit_for_test(4);
        let job = StreamJobContext::new(41, "j", JsonMap::new(), None, CancellationToken::new())
            .with_morsel_owner(owner.clone());
        let context = StreamOperatorContext::new(&job, "j", None);
        let schema = Arc::new(Schema::empty());
        let output = super::RunOutputContext::new(&schema, None, 0, context.output_budget());
        for (left_rows, expected_lanes) in [(8_192, [1, 2, 3]), (8_193, [1, 1, 3])] {
            // Model the 8,193 right rows with compact probes, without gathering the output.
            let pieces = [MORSEL_ROWS, MORSEL_ROWS, 1].map(|rows| {
                let mut probe = super::Probe::default();
                for row in 0..rows {
                    probe.push(row, 0..left_rows).unwrap();
                }
                super::Prepared {
                    incoming_is_left: false,
                    incoming: fanout_input(rows, 0, false),
                    probe,
                }
            });
            for (workers, expected) in [1, 2, 4].into_iter().zip(expected_lanes) {
                let runtime = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(workers)
                    .build()
                    .unwrap();
                let _guard = runtime.enter();
                assert_eq!(
                    super::materialize_lanes(&context, &pieces, &output),
                    expected,
                    "{workers} workers, {left_rows} left rows"
                );
            }
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_join_byte_limit_fallback_preserves_order_and_sequences() {
        // The first two right pieces match 32,768 rows. Exercise both sides
        // of the scratch limit, then constrain probe and bucket merge instead.
        let gather_bytes = 32_768 * size_of::<u32>();
        let probe_bytes = 20_480 * size_of::<super::LocatorEntry>();
        for (left_rows, right_rows, keys, step, bytes, workers) in [
            (4, 8_193, 1, 0, gather_bytes, 2),
            (4, 8_193, 1, 0, gather_bytes - 1, 0),
            (32_769, 32_769, 64, 1, probe_bytes - 1, 2),
        ] {
            let (ls, left) = make_batch(left_rows, keys, 0, step, 0.5);
            let (rs, right) = make_batch(right_rows, keys, 0, step, 1.25);
            let spec = StreamJoinSpec::inner(
                ["sym"],
                ["sym"],
                "ts",
                "ts",
                JoinTimeBounds::from_micros(0, 0).unwrap(),
                JoinStateLimits::new(40_000, 128 << 20, 40_000).unwrap(),
            )
            .unwrap();
            let mut owner = JobMorselOwner::new(41, 4, Arc::default());
            owner.set_worker_limit_for_test(4);
            owner.cap_bytes_before_start(bytes);
            let serial =
                StreamJobContext::new(42, "j", JsonMap::new(), None, CancellationToken::new());
            let managed =
                StreamJobContext::new(41, "j", JsonMap::new(), None, CancellationToken::new())
                    .with_morsel_owner(owner.clone());
            let mut results = Vec::new();
            for job in [&serial, &managed] {
                let mut op =
                    StreamJoinOperator::new("j", ls.clone(), rs.clone(), spec.clone()).unwrap();
                op.enable_native_checkpoint().unwrap();
                let ctx = StreamOperatorContext::new(job, "j", None);
                let mut out = EdgeCollector::new(op.output_ports().to_vec());
                op.process_data("left", left.clone(), &ctx, &mut out)
                    .await
                    .unwrap();
                op.process_data("right", right.clone(), &ctx, &mut out)
                    .await
                    .unwrap();
                results.push(drain_records(&mut out));
            }
            assert_eq!(
                results[0]
                    .1
                    .iter()
                    .flatten()
                    .map(RecordBatch::num_rows)
                    .sum::<usize>(),
                right_rows * if keys == 1 { left_rows } else { 1 }
            );
            assert_eq!(results[0], results[1]);
            assert_eq!(owner.started_workers(), workers);
            owner.close_and_drain().await.unwrap();
        }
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
        let (par_seqs, par_rec) = drain_records(&mut par_out);
        let (ser_seqs, ser_rec) = drain_records(&mut ser_out);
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

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn streaming_join_left_semi_and_left_anti_parallel_match_serial() {
        let (ls, left) = make_batch(36_000, 64, 1_000_000, 1_000, 0.5);
        // Right side only covers half the keys (every even key) so both matched & unmatched paths run.
        let (rs, right) = make_batch(18_000, 32, 1_000_000, 2_000, 1.25);
        for join_type in [
            crate::StreamJoinType::LeftSemi,
            crate::StreamJoinType::LeftAnti,
        ] {
            let spec = StreamJoinSpec::new(
                join_type,
                ["sym"],
                ["sym"],
                "ts",
                "ts",
                JoinTimeBounds::new(Duration::from_millis(2), Duration::from_millis(2)).unwrap(),
                JoinStateLimits::new(200_000, 128 * 1024 * 1024, 500_000).unwrap(),
            )
            .unwrap();
            let owner = JobMorselOwner::new(51, 2, Arc::default());
            owner.set_worker_limit_for_test(2);
            let par_job =
                StreamJobContext::new(51, "j", JsonMap::new(), None, CancellationToken::new())
                    .with_morsel_owner(owner.clone());
            let par_ctx =
                StreamOperatorContext::new(&par_job, "j", None).with_task_id(Some(TaskId::new(1)));
            let ser_job =
                StreamJobContext::new(52, "j", JsonMap::new(), None, CancellationToken::new());
            let ser_ctx = StreamOperatorContext::new(&ser_job, "j", None);

            let mut par =
                StreamJoinOperator::new("j", Arc::clone(&ls), Arc::clone(&rs), spec.clone())
                    .unwrap();
            let mut ser =
                StreamJoinOperator::new("j", Arc::clone(&ls), Arc::clone(&rs), spec).unwrap();
            par.enable_native_checkpoint().unwrap();
            ser.enable_native_checkpoint().unwrap();

            let mut par_out = EdgeCollector::new(par.output_ports().to_vec());
            let mut ser_out = EdgeCollector::new(ser.output_ports().to_vec());
            // Populate right first then stream left to exercise parallel left-semi/left-anti probing.
            par.process_data("right", right.clone(), &par_ctx, &mut par_out)
                .await
                .unwrap();
            ser.process_data("right", right.clone(), &ser_ctx, &mut ser_out)
                .await
                .unwrap();
            par.process_data("left", left.clone(), &par_ctx, &mut par_out)
                .await
                .unwrap();
            ser.process_data("left", left.clone(), &ser_ctx, &mut ser_out)
                .await
                .unwrap();
            par.on_end(&par_ctx, &mut par_out).await.unwrap();
            ser.on_end(&ser_ctx, &mut ser_out).await.unwrap();

            assert_eq!(drain_records(&mut par_out), drain_records(&mut ser_out));
            owner.close_and_drain().await.unwrap();
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn p11_s40_side_update_parallel_scatter_matches_serial_with_existing_and_ooo_state() {
        let (ls, left_a) = make_batch(36_000, 64, 1_000_000, 1_000, 0.5);
        // Second batch overlaps timestamps out-of-order to cover both empty & non-empty merges.
        let (_, left_b) = make_batch(36_000, 64, 500_000, 1_000, 0.75);
        let (rs, right) = make_batch(36_000, 64, 1_000_000, 1_000, 1.25);
        let spec = StreamJoinSpec::inner(
            ["sym"],
            ["sym"],
            "ts",
            "ts",
            JoinTimeBounds::new(Duration::from_millis(2), Duration::from_millis(2)).unwrap(),
            JoinStateLimits::new(200_000, 128 << 20, 500_000).unwrap(),
        )
        .unwrap();

        let owner = JobMorselOwner::new(61, 4, Arc::default());
        owner.set_worker_limit_for_test(4);
        let par_job =
            StreamJobContext::new(61, "j", JsonMap::new(), None, CancellationToken::new())
                .with_morsel_owner(owner.clone());
        let par_ctx =
            StreamOperatorContext::new(&par_job, "j", None).with_task_id(Some(TaskId::new(1)));
        let ser_job =
            StreamJobContext::new(62, "j", JsonMap::new(), None, CancellationToken::new());
        let ser_ctx = StreamOperatorContext::new(&ser_job, "j", None);

        let mut par =
            StreamJoinOperator::new("j", Arc::clone(&ls), Arc::clone(&rs), spec.clone()).unwrap();
        let mut ser = StreamJoinOperator::new("j", ls, rs, spec).unwrap();
        par.enable_native_checkpoint().unwrap();
        ser.enable_native_checkpoint().unwrap();

        let mut par_out = EdgeCollector::new(par.output_ports().to_vec());
        let mut ser_out = EdgeCollector::new(ser.output_ports().to_vec());
        for (port, batch) in [("left", left_a), ("left", left_b), ("right", right)] {
            par.process_data(port, batch.clone(), &par_ctx, &mut par_out)
                .await
                .unwrap();
            ser.process_data(port, batch, &ser_ctx, &mut ser_out)
                .await
                .unwrap();
        }
        assert!(owner.started_workers() >= 4);
        assert_eq!(drain_records(&mut par_out), drain_records(&mut ser_out));
        owner.close_and_drain().await.unwrap();
    }
}
