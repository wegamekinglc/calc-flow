//! Multi-lane `morsel_pool` execution for non-aligned ASOF selection and gather.

use super::{
    ColumnarState, RowLocator, Selection,
    positions::{LocatorSlice, ProbePositions, StridedRun},
    run::RunGroups,
    state::{MIN_PROBES_PER_GROUP, ProbeCursors},
};
use crate::operator::asof::{arrow_error, kernel::KernelContext, reason};
use crate::operator::keyed::MORSEL_ROWS;
use crate::runtime::streaming::{
    TaskId,
    morsel_pool::{ManagedMorsel, ManagedMorselRunner, MorselCost, MorselLease},
};
use crate::{CalcFlowError, Result, StreamJobContext, StreamingFailureReason};
use datafusion::arrow::{
    array::{Array, ArrayRef, UInt32Array},
    buffer::{BooleanBuffer, Buffer, ScalarBuffer},
    compute::{concat, interleave, take},
};
use futures::future::try_join_all;
use std::sync::Arc;

const MIN_PARALLEL_ROWS: usize = 32_768;
const MAX_PARALLEL_LANES: usize = 8;

pub(super) struct LeftProbeRun {
    pub(super) times: ScalarBuffer<i64>,
    pub(super) groups: RunGroups,
}

pub(super) struct ProbeSnapshot {
    pub(super) left_runs: Vec<(u64, LeftProbeRun)>,
    pub(super) right_runs: Vec<(u64, ScalarBuffer<i64>)>,
    pub(super) right_by_key: Vec<ProbePositions>,
    pub(super) tolerance_micros: u64,
    pub(super) check_tail: bool,
    pub(super) reuse_cursors: bool,
}

#[inline]
fn lookup_run<T>(runs: &[(u64, T)], id: u64) -> &T {
    if let Some((last_id, last)) = runs.last()
        && *last_id == id
    {
        return last;
    }
    if runs.len() <= 8 {
        for (run_id, value) in runs {
            if *run_id == id {
                return value;
            }
        }
        unreachable!("selected ASOF run must exist in snapshot");
    }
    let idx = runs
        .binary_search_by_key(&id, |&(run_id, _)| run_id)
        .expect("selected ASOF run must exist in snapshot");
    &runs[idx].1
}

impl ProbeSnapshot {
    #[inline]
    fn left_run(&self, id: u64) -> &LeftProbeRun {
        lookup_run(&self.left_runs, id)
    }

    #[inline]
    fn right_time(&self, locator: RowLocator) -> i64 {
        lookup_run(&self.right_runs, locator.run)[locator.row as usize]
    }

    fn candidate(&self, group: usize, time: i64, cursors: &mut ProbeCursors) -> Option<RowLocator> {
        let rows = self.right_by_key.get(group)?.view();
        let (locator, timestamp) =
            cursors.predecessor(group, rows, time, self.check_tail, |loc| {
                self.right_time(loc)
            })?;
        (i128::from(timestamp) >= i128::from(time) - i128::from(self.tolerance_micros))
            .then_some(locator)
    }
}

enum PendingChunk {
    Strided(StridedRun),
    Owned(Vec<RowLocator>),
}

impl PendingChunk {
    fn len(&self) -> usize {
        match self {
            Self::Strided(run) => run.len(),
            Self::Owned(rows) => rows.len(),
        }
    }

    fn view(&self) -> LocatorSlice<'_> {
        match self {
            Self::Strided(run) => LocatorSlice::Strided(*run),
            Self::Owned(rows) => LocatorSlice::Slice(rows),
        }
    }

    fn into_vec(self) -> Vec<RowLocator> {
        match self {
            Self::Strided(run) => run.to_vec(),
            Self::Owned(rows) => rows,
        }
    }
}

struct ProbeTask {
    snapshot: Arc<ProbeSnapshot>,
    pending: PendingChunk,
}

struct ProbeResult {
    left: Vec<RowLocator>,
    right: Vec<RowLocator>,
    validity_words: Vec<u64>,
}

pub(super) fn parallel_lanes(
    context: &dyn KernelContext,
    rows: usize,
) -> Option<(&StreamJobContext, Option<TaskId>, usize)> {
    if rows < MIN_PARALLEL_ROWS {
        return None;
    }
    let (job, task_id) = context.morsel_context()?;
    job.morsel_owner()?;
    let runtime_workers =
        tokio::runtime::Handle::try_current().map_or(1, |handle| handle.metrics().num_workers());
    if runtime_workers < 2 {
        return None;
    }
    let lanes = job
        .morsel_worker_count()
        .min(runtime_workers)
        .clamp(1, MAX_PARALLEL_LANES);
    (lanes >= 2).then_some((job, task_id, lanes))
}

fn lane_ranges(rows: usize, lanes: usize) -> Vec<std::ops::Range<usize>> {
    let chunk = rows.div_ceil(lanes).next_multiple_of(64).max(64);
    let mut ranges = Vec::with_capacity(lanes);
    let mut start = 0usize;
    while start < rows {
        let end = (start + chunk).min(rows);
        ranges.push(start..end);
        start = end;
    }
    ranges
}

fn admission_error(name: &str, error: CalcFlowError) -> CalcFlowError {
    match error {
        CalcFlowError::InvalidArgument { ref field, .. }
            if matches!(
                field.as_str(),
                "morsel.rows" | "morsel.bytes" | "morsel.count"
            ) =>
        {
            reason(
                name,
                StreamingFailureReason::AsofWorkspaceLimitExceeded,
                "ASOF parallel work admission exceeds pool limits",
            )
        }
        error => error,
    }
}

fn probe_word(
    snapshot: &ProbeSnapshot,
    view: LocatorSlice<'_>,
    range: std::ops::Range<usize>,
    cursors: &mut ProbeCursors,
    right: &mut Vec<RowLocator>,
) -> u64 {
    let mut word = 0u64;
    for (bit, index) in range.enumerate() {
        let locator = view.index(index);
        let run = snapshot.left_run(locator.run);
        let group = run.groups.get(locator.row as usize).index();
        let time = run.times[locator.row as usize];
        if let Some(matched) = snapshot.candidate(group, time, cursors) {
            word |= 1u64 << bit;
            right.push(matched);
        } else {
            right.push(RowLocator::default());
        }
    }
    word
}

fn probe_morsel(
    snapshot: &ProbeSnapshot,
    view: LocatorSlice<'_>,
    range: std::ops::Range<usize>,
    cursors: &mut ProbeCursors,
    right: &mut Vec<RowLocator>,
    validity_words: &mut Vec<u64>,
) {
    let mut cursor = range.start;
    while cursor < range.end {
        let next = (cursor + 64).min(range.end);
        let word = probe_word(snapshot, view, cursor..next, cursors, right);
        validity_words.push(word);
        cursor = next;
    }
}

fn run_probe_task(task: ProbeTask, lease: &MorselLease) -> Result<ProbeResult> {
    let count = task.pending.len();
    let mut right = Vec::with_capacity(count);
    let mut validity_words = Vec::with_capacity(count.div_ceil(64));
    let groups = if task.snapshot.reuse_cursors
        && task.snapshot.right_by_key.len() <= count / MIN_PROBES_PER_GROUP
    {
        task.snapshot.right_by_key.len()
    } else {
        0
    };
    let mut cursors = ProbeCursors::new(groups);
    let view = task.pending.view();
    for start in (0..count).step_by(MORSEL_ROWS) {
        lease.check()?;
        let end = (start + MORSEL_ROWS).min(count);
        probe_morsel(
            &task.snapshot,
            view,
            start..end,
            &mut cursors,
            &mut right,
            &mut validity_words,
        );
    }
    lease.check()?;
    Ok(ProbeResult {
        left: task.pending.into_vec(),
        right,
        validity_words,
    })
}

fn stitch_probe_results(results: Vec<ProbeResult>, count: usize) -> Selection {
    let mut left = Vec::with_capacity(count);
    let mut right = Vec::with_capacity(count);
    let mut words = Vec::with_capacity(count.div_ceil(64));
    for result in results {
        left.extend(result.left);
        right.extend(result.right);
        words.extend_from_slice(&result.validity_words);
    }
    let right_validity = BooleanBuffer::new(Buffer::from_vec(words), 0, count);
    Selection {
        left,
        right,
        right_validity,
    }
}

fn pending_chunks(
    pending: LocatorSlice<'_>,
    ranges: &[std::ops::Range<usize>],
) -> Vec<PendingChunk> {
    ranges
        .iter()
        .map(|range| match pending.slice(range.clone()) {
            LocatorSlice::Strided(run) => PendingChunk::Strided(run),
            LocatorSlice::Slice(rows) => PendingChunk::Owned(rows.to_vec()),
        })
        .collect()
}

pub(in crate::operator::asof) async fn select_prefix_parallel(
    state: &ColumnarState,
    count: usize,
    context: &dyn KernelContext,
) -> Result<Selection> {
    if state.has_aligned_right_prefix(count) {
        return Ok(state.select_prefix(count));
    }
    let Some((job, task_id, lanes)) = parallel_lanes(context, count) else {
        return Ok(state.select_prefix(count));
    };
    let ranges = lane_ranges(count, lanes);
    if ranges.len() < 2 {
        return Ok(state.select_prefix(count));
    }
    let snapshot = Arc::new(state.probe_snapshot());
    let chunks = pending_chunks(state.pending_prefix(count), &ranges);
    let runner = ManagedMorselRunner::new(job, None)?;
    let name = state.name.as_str();
    let futures = chunks.into_iter().map(|pending| {
        let chunk_rows = pending.len();
        let cost = MorselCost {
            rows: chunk_rows,
            scratch_bytes: chunk_rows * size_of::<RowLocator>(),
            output_bytes: chunk_rows * (2 * size_of::<RowLocator>() + 1),
        };
        let work = ProbeTask {
            snapshot: Arc::clone(&snapshot),
            pending,
        };
        runner.execute(
            name,
            task_id,
            ManagedMorsel::new(work, cost, run_probe_task),
            |error| admission_error(name, error),
        )
    });
    let results = try_join_all(futures).await?;
    #[cfg(test)]
    super::state::record_selection();
    Ok(stitch_probe_results(results, count))
}

struct TakeTask {
    column: ArrayRef,
    indices: UInt32Array,
}

fn run_take_task(task: TakeTask, lease: &MorselLease) -> Result<ArrayRef> {
    let TakeTask { column, indices } = task;
    lease.check()?;
    let result = take(column.as_ref(), &indices, None).map_err(|error| arrow_error(&error))?;
    lease.check()?;
    Ok(result)
}

pub(super) enum ColumnMaterializeWork {
    Take {
        column: ArrayRef,
        indices: UInt32Array,
    },
    Interleave {
        arrays: Vec<ArrayRef>,
        positions: Arc<Vec<(usize, usize)>>,
    },
}

fn run_interleave_work(arrays: &[ArrayRef], positions: &[(usize, usize)]) -> Result<ArrayRef> {
    if let Some(taken) = try_single_source_take(arrays, positions) {
        return taken;
    }
    let refs = arrays.iter().map(AsRef::as_ref).collect::<Vec<_>>();
    interleave(&refs, positions).map_err(|error| arrow_error(&error))
}

fn run_column_materialize(work: ColumnMaterializeWork, lease: &MorselLease) -> Result<ArrayRef> {
    lease.check()?;
    let result = match work {
        ColumnMaterializeWork::Take { column, indices } => {
            take(column.as_ref(), &indices, None).map_err(|error| arrow_error(&error))?
        }
        ColumnMaterializeWork::Interleave { arrays, positions } => {
            run_interleave_work(&arrays, &positions)?
        }
    };
    lease.check()?;
    Ok(result)
}

pub(super) async fn materialize_columns_parallel(
    name: &str,
    tasks: Vec<(usize, ColumnMaterializeWork, usize)>,
    rows: usize,
    context: &dyn KernelContext,
) -> Result<Option<Vec<(usize, ArrayRef)>>> {
    if tasks.len() < 2 {
        return Ok(None);
    }
    let Some((job, task_id, lanes)) = parallel_lanes(context, rows) else {
        return Ok(None);
    };
    let runner = ManagedMorselRunner::new(job, Some(lanes))?;
    let futures = tasks.into_iter().map(|(ordinal, work, row_bytes)| {
        let cost = MorselCost {
            rows,
            scratch_bytes: 4_096,
            output_bytes: rows.saturating_mul(row_bytes),
        };
        let runner_fut = runner.execute(
            name,
            task_id,
            ManagedMorsel::new(work, cost, run_column_materialize),
            |error| admission_error(name, error),
        );
        async move { runner_fut.await.map(|array| (ordinal, array)) }
    });
    try_join_all(futures).await.map(Some)
}

pub(super) async fn take_column_parallel(
    name: &str,
    column: &ArrayRef,
    indices: &UInt32Array,
    context: &dyn KernelContext,
) -> Result<ArrayRef> {
    let rows = indices.len();
    let Some((job, task_id, lanes)) = parallel_lanes(context, rows) else {
        return take(column.as_ref(), indices, None).map_err(|error| arrow_error(&error));
    };
    let ranges = lane_ranges(rows, lanes);
    if ranges.len() < 2 {
        return take(column.as_ref(), indices, None).map_err(|error| arrow_error(&error));
    }
    let runner = ManagedMorselRunner::new(job, None)?;
    let row_bytes = column.data_type().primitive_width().unwrap_or(16);
    let futures = ranges.into_iter().map(|range| {
        let len = range.len();
        let cost = MorselCost {
            rows: len,
            scratch_bytes: len * size_of::<u32>(),
            output_bytes: len * row_bytes,
        };
        let work = TakeTask {
            column: Arc::clone(column),
            indices: indices.slice(range.start, len),
        };
        runner.execute(
            name,
            task_id,
            ManagedMorsel::new(work, cost, run_take_task),
            |error| admission_error(name, error),
        )
    });
    let parts = try_join_all(futures).await?;
    let refs = parts.iter().map(AsRef::as_ref).collect::<Vec<_>>();
    concat(&refs).map_err(|error| arrow_error(&error))
}

struct InterleaveTask {
    arrays: Arc<Vec<ArrayRef>>,
    positions: Vec<(usize, usize)>,
}

fn try_single_source_take(
    arrays: &[ArrayRef],
    positions: &[(usize, usize)],
) -> Option<Result<ArrayRef>> {
    let &(first_array, _) = positions.first()?;
    if !positions.iter().all(|&(array, _)| array == first_array) {
        return None;
    }
    let indices = positions
        .iter()
        .map(|&(_, row)| u32::try_from(row).ok())
        .collect::<Option<Vec<_>>>()?;
    let indices = UInt32Array::from(indices);
    Some(take(arrays[first_array].as_ref(), &indices, None).map_err(|error| arrow_error(&error)))
}

fn run_interleave_task(task: InterleaveTask, lease: &MorselLease) -> Result<ArrayRef> {
    let InterleaveTask { arrays, positions } = task;
    lease.check()?;
    let result = if let Some(taken) = try_single_source_take(&arrays, &positions) {
        taken?
    } else {
        let refs = arrays.iter().map(AsRef::as_ref).collect::<Vec<_>>();
        interleave(&refs, &positions).map_err(|error| arrow_error(&error))?
    };
    lease.check()?;
    Ok(result)
}

pub(super) async fn interleave_column_parallel(
    name: &str,
    arrays: Vec<ArrayRef>,
    positions: &[(usize, usize)],
    context: &dyn KernelContext,
) -> Result<ArrayRef> {
    let rows = positions.len();
    let Some((job, task_id, lanes)) = parallel_lanes(context, rows) else {
        let refs = arrays.iter().map(AsRef::as_ref).collect::<Vec<_>>();
        return interleave(&refs, positions).map_err(|error| arrow_error(&error));
    };
    let ranges = lane_ranges(rows, lanes);
    if ranges.len() < 2 {
        let refs = arrays.iter().map(AsRef::as_ref).collect::<Vec<_>>();
        return interleave(&refs, positions).map_err(|error| arrow_error(&error));
    }
    let runner = ManagedMorselRunner::new(job, None)?;
    let row_bytes = arrays
        .last()
        .and_then(|array| array.data_type().primitive_width())
        .unwrap_or(16);
    let shared = Arc::new(arrays);
    let futures = ranges.into_iter().map(|range| {
        let len = range.len();
        let cost = MorselCost {
            rows: len,
            scratch_bytes: len * size_of::<(usize, usize)>(),
            output_bytes: len * row_bytes,
        };
        let work = InterleaveTask {
            arrays: Arc::clone(&shared),
            positions: positions[range].to_vec(),
        };
        runner.execute(
            name,
            task_id,
            ManagedMorsel::new(work, cost, run_interleave_task),
            |error| admission_error(name, error),
        )
    });
    let parts = try_join_all(futures).await?;
    let refs = parts.iter().map(AsRef::as_ref).collect::<Vec<_>>();
    concat(&refs).map_err(|error| arrow_error(&error))
}
