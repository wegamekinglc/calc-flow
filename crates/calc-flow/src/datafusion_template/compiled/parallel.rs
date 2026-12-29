//! Bounded, ordered selection for a single large record in an async job.

use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::Arc,
};

use datafusion::{
    arrow::record_batch::RecordBatch,
    common::{
        DataFusionError,
        cast::{as_boolean_array, as_uint64_array},
    },
    physical_expr::expressions::Column,
};
use futures::future::try_join_all;

use super::{
    CompiledExpression, Output, Predicate, Projection, Step, finish, push_filtered, selection,
};
use crate::{
    Batch, CalcFlowError, Result, StreamJobContext,
    datafusion::datafusion_error,
    runtime::streaming::{
        TaskId,
        failure::panic_message,
        morsel_pool::{
            FilterBuffers, JobMorselOwner, ManagedMorsel, ManagedMorselRunner, MorselCost,
            MorselLease,
        },
    },
};

const MIN_BLOCK_ROWS: usize = 65_536;
const MAX_BLOCK_ROWS: usize = 262_144;
const MAX_LANES: usize = 4;
const MIN_ROWS: usize = MAX_LANES * MIN_BLOCK_ROWS;
const PAIR_BYTES: usize = 2 * size_of::<u64>();

// Balance all groups so a record just over the limit doesn't leave one
// worker handling a tiny final block. Only the tail can end mid-word.
fn balanced_block_rows(rows: usize, lanes: usize) -> usize {
    let per_lane = rows.div_ceil(lanes);
    let groups = per_lane.div_ceil(MAX_BLOCK_ROWS);
    per_lane
        .div_ceil(groups)
        .next_multiple_of(u64::BITS as usize)
        .max(MIN_BLOCK_ROWS)
}

fn cost(rows: usize) -> MorselCost {
    MorselCost {
        rows,
        // Charge the visible input, comparison bitmap and allocation headers.
        scratch_bytes: rows * PAIR_BYTES + rows.div_ceil(8) + 4096,
        output_bytes: rows * PAIR_BYTES,
    }
}

fn block_layout(
    owner: &JobMorselOwner,
    rows: usize,
    lanes: usize,
) -> (usize, Option<FilterBuffers>) {
    let target = cost(balanced_block_rows(rows, lanes));
    let group_rows = lanes * target.rows;
    let group_bytes = lanes * (target.scratch_bytes + target.output_bytes);
    // Smaller budgets retain per-block backpressure and no idle buffers.
    if !owner.admits(group_rows, group_bytes) {
        return (MIN_BLOCK_ROWS, None);
    }
    // Recycle only when one group covers the record and the job can fund
    // the entire group in addition to the maximum idle allocation.
    let buffers =
        if rows <= group_rows && owner.admits(group_rows, group_bytes + FilterBuffers::MAX_BYTES) {
            owner.filter_buffers()
        } else {
            None
        };
    (target.rows, buffers)
}

struct SimpleFilter<'a> {
    columns: Option<&'a [usize]>,
    predicate: &'a Predicate,
    tail: &'a [Step],
}

impl SimpleFilter<'_> {
    fn project(&self, record: &RecordBatch, node_id: &str) -> Result<Option<RecordBatch>> {
        let projected = match self.columns {
            Some(indices) => record
                .project(indices)
                .map_err(|e| datafusion_error(Some(node_id), DataFusionError::from(e)))?,
            None => record.clone(),
        };
        if !selection::supports_pair(&projected)
            || matches_prefix(self.predicate, &projected, node_id)?
        {
            return Ok(None);
        }

        Ok(Some(projected))
    }
}

struct FilterWorkers<'a> {
    owner: &'a JobMorselOwner,
    task: TaskId,
    lanes: usize,
}

impl<'a> FilterWorkers<'a> {
    fn admit(rows: usize, job: &'a StreamJobContext, task: Option<TaskId>) -> Option<Self> {
        if rows < MIN_ROWS {
            return None;
        }
        let task = task?;
        let owner = job.morsel_owner()?;
        let workers =
            tokio::runtime::Handle::try_current().map_or(1, |h| h.metrics().num_workers());
        let lanes = owner.parallelism(workers).min(workers).min(MAX_LANES);
        let charge = cost(MIN_BLOCK_ROWS);
        if lanes == 0 || !owner.admits(charge.rows, charge.scratch_bytes + charge.output_bytes) {
            return None;
        }
        Some(Self { owner, task, lanes })
    }
}

impl CompiledExpression {
    pub(crate) fn is_simple_filter(&self) -> bool {
        self.simple_filter().is_some()
    }

    fn simple_filter(&self) -> Option<SimpleFilter<'_>> {
        let (columns, steps) = match self.steps.split_first() {
            Some((Step::Columns(indices), steps)) => (Some(indices.as_slice()), steps),
            _ => (None, self.steps.as_slice()),
        };
        let [Step::Filter(filter), tail @ ..] = steps else {
            return None;
        };
        (filter.projection.is_none()
            && selection::supports_pair_types(&filter.schema)
            && filter.predicate.can_split()
            && only_columns(tail))
        .then_some(SimpleFilter {
            columns,
            predicate: &filter.predicate,
            tail,
        })
    }

    pub(crate) async fn try_parallel_filter(
        &self,
        input: &Batch,
        node_id: &str,
        job: &StreamJobContext,
        task: Option<TaskId>,
    ) -> Result<Option<Batch>> {
        let Some(workers) = FilterWorkers::admit(input.num_rows(), job, task) else {
            return Ok(None);
        };
        job.check_cancelled()?;
        let [record] = input.table_payload()?.batches() else {
            return Ok(None);
        };
        let Some(filter) = self.simple_filter() else {
            return Ok(None);
        };
        if workers.lanes == 1 && !matches!(filter.predicate, Predicate::MaskedEq { .. }) {
            return Ok(None);
        }
        let Some(projected) = filter.project(record, node_id)? else {
            return Ok(None);
        };
        if workers.lanes == 1 {
            return self.try_serial_filter(input, node_id, job, &filter, &projected);
        }
        self.run_parallel_filter(input, node_id, job, workers, filter, projected)
            .await
            .map(Some)
    }

    fn try_serial_filter(
        &self,
        input: &Batch,
        node_id: &str,
        job: &StreamJobContext,
        filter: &SimpleFilter<'_>,
        projected: &RecordBatch,
    ) -> Result<Option<Batch>> {
        let Some(block_rows) = serial_block_rows(filter.predicate, projected) else {
            return Ok(None);
        };
        let mut state = self.state();
        let mut output = Output::default();
        let (active, active_tail) = state.steps[usize::from(filter.columns.is_some())..]
            .split_first_mut()
            .expect("the filter has a matching coalescer");
        for start in (0..projected.num_rows()).step_by(block_rows) {
            job.check_cancelled()?;
            let part = projected.slice(start, block_rows.min(projected.num_rows() - start));
            let record = select_block(filter.predicate, &part, None)
                .map_err(|error| datafusion_error(Some(node_id), error))?;
            push_filtered(
                active,
                filter.tail,
                active_tail,
                record,
                &mut output,
                (node_id, job),
            )?;
        }
        finish(self, &mut state, input, output, node_id, job).map(Some)
    }

    async fn run_parallel_filter(
        &self,
        input: &Batch,
        node_id: &str,
        job: &StreamJobContext,
        workers: FilterWorkers<'_>,
        filter: SimpleFilter<'_>,
        projected: RecordBatch,
    ) -> Result<Batch> {
        let FilterWorkers { owner, task, lanes } = workers;
        let SimpleFilter {
            columns,
            predicate,
            tail,
        } = filter;
        let mut state = self.state();
        let mut output = Output::default();
        let (active, active_tail) = state.steps[usize::from(columns.is_some())..]
            .split_first_mut()
            .expect("the filter has a matching coalescer");
        let name: Arc<str> = node_id.into();
        // Each group owns at most four blocks, including results waiting for
        // earlier positions. Return any worker failure immediately, even if
        // the first block has not completed yet. Dropped tickets remain job-owned.
        let (block_rows, buffers) = block_layout(owner, projected.num_rows(), lanes);
        let group_rows = lanes * block_rows;
        let runner = ManagedMorselRunner::new(job, Some(lanes))?;
        prepare_output(predicate, &projected, block_rows, buffers.as_ref());
        for offset in (0..projected.num_rows()).step_by(group_rows) {
            job.check_cancelled()?;
            let end = offset.saturating_add(group_rows).min(projected.num_rows());
            let group = (offset..end).step_by(block_rows).map(|start| {
                let rows = block_rows.min(end - start);
                let part = Part {
                    task,
                    batch: projected.slice(start, rows),
                    buffers: buffers.clone(),
                    predicate: predicate.clone(),
                    name: Arc::clone(&name),
                    #[cfg(test)]
                    index: start / block_rows,
                    #[cfg(test)]
                    hooks: owner.hooks(),
                };
                #[cfg(test)]
                owner.record_launch();
                runner.execute(
                    node_id,
                    Some(task),
                    ManagedMorsel::new(part, cost(rows), Part::run),
                    std::convert::identity,
                )
            });
            for record in try_join_all(group).await? {
                job.check_cancelled()?;
                push_filtered(
                    active,
                    tail,
                    active_tail,
                    record,
                    &mut output,
                    (node_id, job),
                )?;
            }
        }
        finish(self, &mut state, input, output, node_id, job)
    }
}

// Aim for 64 KiB per output column so large, regularly filtered records
// can reuse heap pages without allocating job-wide scratch or starting workers.
fn serial_block_rows(predicate: &Predicate, record: &RecordBatch) -> Option<usize> {
    let Predicate::MaskedEq {
        index,
        mask,
        expected,
    } = predicate
    else {
        return None;
    };
    let values = as_uint64_array(record.column(*index)).ok()?.values();
    let (_, stride) = selection::sample_stride(values, *mask, *expected)?;
    Some((8192 * stride).min(MAX_BLOCK_ROWS))
}

// A full first bitmap word can mean the entire record passes. Let the
// serial kernel check every row and share the input buffers in that case.
fn matches_prefix(predicate: &Predicate, record: &RecordBatch, name: &str) -> Result<bool> {
    const WORD: usize = u64::BITS as usize;
    // Admission has already ruled out nulls and short records.
    if let Predicate::MaskedEq {
        index,
        mask,
        expected,
    } = predicate
    {
        let column = as_uint64_array(record.column(*index))
            .map_err(|error| datafusion_error(Some(name), error))?;
        return Ok(column.values()[..WORD]
            .iter()
            .all(|v| v & mask == *expected));
    }
    predicate
        .evaluate(&record.slice(0, WORD))
        .and_then(|mask| Ok(as_boolean_array(&mask)?.true_count() == WORD))
        .map_err(|error| datafusion_error(Some(name), error))
}

fn prepare_output(
    predicate: &Predicate,
    record: &RecordBatch,
    block_rows: usize,
    buffers: Option<&FilterBuffers>,
) {
    if let Some(buffers) = buffers
        && let Predicate::MaskedEq {
            index,
            mask,
            expected,
        } = predicate
        && let Ok(column) = as_uint64_array(record.column(*index))
    {
        selection::prepare_strided_buffers(buffers, column.values(), *mask, *expected, block_rows);
    }
}

fn only_columns(tail: &[Step]) -> bool {
    match tail {
        [] => true,
        [Step::Project(Projection::General(projector))] => {
            projector.output_schema().fields().len() == 2
                && projector
                    .projection()
                    .iter()
                    .all(|item| item.expr.downcast_ref::<Column>().is_some())
        }
        _ => false,
    }
}

struct Part {
    task: TaskId,
    batch: RecordBatch,
    buffers: Option<FilterBuffers>,
    predicate: Predicate,
    name: Arc<str>,
    #[cfg(test)]
    index: usize,
    #[cfg(test)]
    hooks: crate::runtime::streaming::morsel_pool::MorselTestHooks,
}

impl Part {
    fn run(self, lease: &MorselLease) -> Result<RecordBatch> {
        // A pool-level panic would cancel sibling leases before the driver
        // can report the failing operator. Keep this error on its own ticket.
        let task_id = self.task.as_u64();
        catch_unwind(AssertUnwindSafe(|| self.filter(lease))).unwrap_or_else(|payload| {
            Err(CalcFlowError::TaskPanicked {
                task_id,
                message: panic_message(payload.as_ref()),
            })
        })
    }

    fn filter(self, lease: &MorselLease) -> Result<RecordBatch> {
        #[cfg(test)]
        if let Some(before) = &self.hooks.before_run {
            before(self.index);
        }
        lease.check()?;
        let result = select_block(&self.predicate, &self.batch, self.buffers.as_ref())
            .map_err(|error| datafusion_error(Some(&self.name), error))?;
        lease.check()?;
        #[cfg(test)]
        if let Some(after) = &self.hooks.after_run {
            after(self.index);
        }
        Ok(result)
    }
}

// Even a completely selected block must not pin a large parent record.
fn select_block(
    predicate: &Predicate,
    batch: &RecordBatch,
    buffers: Option<&FilterBuffers>,
) -> datafusion::common::Result<RecordBatch> {
    let mode = selection::PairOutput::Block(buffers);
    if let Some(output) = predicate.try_masked_pair(batch, mode)? {
        return Ok(output);
    }
    let mask = predicate.evaluate(batch)?;
    Ok(selection::filter_pair(
        batch,
        as_boolean_array(&mask)?,
        mode,
    )?)
}

#[test]
fn blocks_balance_full_groups_and_align_to_selection_words() {
    assert_eq!(balanced_block_rows(262_144, 4), 65_536);
    assert_eq!(balanced_block_rows(1_000_000, 4), 250_048);
    assert_eq!(balanced_block_rows(1_048_576, 4), 262_144);
    assert_eq!(balanced_block_rows(1_048_577, 4), 131_136);
    assert_eq!(balanced_block_rows(524_289, 2), 131_136);
    assert_eq!(balanced_block_rows(usize::MAX, 3), 262_144);
}

#[test]
fn recycling_requires_one_group_and_room_for_idle_storage() {
    let mut owner = JobMorselOwner::new(7, MAX_LANES, Arc::default());
    let group = cost(MIN_BLOCK_ROWS);
    let limit = MAX_LANES * (group.scratch_bytes + group.output_bytes) + FilterBuffers::MAX_BYTES;
    assert!(
        block_layout(&owner, MAX_BLOCK_ROWS * MAX_LANES + 1, MAX_LANES)
            .1
            .is_none()
    );
    owner.cap_bytes_before_start(limit);
    assert!(block_layout(&owner, MIN_ROWS, MAX_LANES).1.is_some());
    owner.cap_bytes_before_start(limit - 1);
    assert!(block_layout(&owner, MIN_ROWS, MAX_LANES).1.is_none());
}

#[test]
fn masked_prefix_checks_only_the_first_word_without_allocating() {
    use datafusion::arrow::array::{ArrayRef, UInt64Array};

    let predicate = Predicate::MaskedEq {
        index: 0,
        mask: 3,
        expected: 2,
    };
    for mismatch in [0, 63, 64] {
        let values =
            UInt64Array::from_iter_values((0..66).map(|i| if i == mismatch + 1 { 3 } else { 2 }));
        let column: ArrayRef = Arc::new(values);
        let record = RecordBatch::try_from_iter([("id", column)])
            .unwrap()
            .slice(1, 65);
        let allocations = allocation_counter::measure(|| {
            assert_eq!(
                matches_prefix(&predicate, &record, "id").unwrap(),
                mismatch == 64
            );
        });
        assert_eq!(allocations.count_total, 0);
    }
}
