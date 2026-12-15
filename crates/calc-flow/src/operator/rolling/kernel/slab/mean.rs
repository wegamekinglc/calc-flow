//! Parallel mean for complete, proven repeated UTF-8 cycles.

use datafusion::arrow::{
    array::{Array, BooleanBufferBuilder},
    buffer::NullBuffer,
    datatypes::{DataType, Schema},
};

use super::{
    Arc, Float64Array, OutputStorage, PendingSlab, RecordBatch, Result, RollingKernelPlan,
    RollingKernelState, RollingStage, RollingWork, Statistic, StreamKernelUpdate, TypedFrame,
    TypedGroupInput, TypedGroupPlan, TypedOutputKind, TypedOutputPlan,
};
use crate::{
    CalcFlowError,
    operator::{
        StreamOperatorContext,
        rolling::{
            kernel::entity_parallel::{
                LaneProgress, NumericLaneStop, NumericPhase, NumericSite, TaggedNumericError,
                take_numeric_results,
            },
            ordered_stream::{OrderedMorsel, run_ordered_morsels},
        },
    },
    runtime::streaming::{
        TaskId,
        morsel_pool::{JobMorselOwner, MorselLease, NumericReservation},
    },
    state::{EntityId, MeanLane, StateTable},
};

const ROWS_PER_WORKER: usize = 131_072;
const MIN_KEYS_PER_SPLIT: usize = 8;

struct Schedule<'a> {
    owner: &'a JobMorselOwner,
    task_id: TaskId,
    lanes: usize,
    minimum: u64,
    reservation: Arc<NumericReservation>,
}

impl PendingSlab<'_> {
    // Only a verified distinct cycle elides per-row IDs.
    fn has_complete_cycles(&self) -> bool {
        let width = self.routing.entity_ids.len();
        self.rows >= 2 * ROWS_PER_WORKER
            && (2..self.rows).contains(&width)
            && self.rows.is_multiple_of(width)
    }

    fn worker_count(&self, context: &StreamOperatorContext<'_>, window: usize) -> Option<usize> {
        if !context.job().checkpointing() || !self.has_complete_cycles() {
            return None;
        }
        let width = self.routing.entity_ids.len();
        // Keep copied slots and undo small relative to the repeated transitions.
        if window > self.rows / width / 64 {
            return None;
        }
        let workers = tokio::runtime::Handle::try_current()
            .ok()?
            .metrics()
            .num_workers();
        let capacity = workers
            .min(context.job().morsel_worker_count())
            .min(self.rows / ROWS_PER_WORKER);
        [4, 2]
            .into_iter()
            .find(|&n| n <= capacity && width.is_multiple_of(n))
    }

    fn schedule<'a>(
        &self,
        plan: &RollingKernelPlan,
        context: &'a StreamOperatorContext<'_>,
    ) -> Option<Schedule<'a>> {
        let (window, minimum) = plan.cycle_mean()?;
        let task_id = context.task_id()?;
        let owner = context.job().morsel_owner()?;
        let workers = self.worker_count(context, window)?;
        let width = self.routing.entity_ids.len();
        let scratch = |lanes| MeanLane::scratch_bytes(self.rows, width, window, lanes);
        // Offer a second task to workers that finish early. A wider pool could
        // run extra tasks concurrently and exceed the original worker limit.
        let split = 2 * workers;
        let (lanes, bytes) = if self.rows >= 4 * ROWS_PER_WORKER
            && width >= split * MIN_KEYS_PER_SPLIT
            && width.is_multiple_of(split)
            && owner.parallelism(usize::MAX) == workers
            && let Some(bytes) = scratch(split)
            && owner.admits(self.rows, bytes)
        {
            (split, bytes)
        } else {
            (workers, scratch(workers)?)
        };
        let reservation = owner.reserve_numeric(self.rows, bytes)?;
        Some(Schedule {
            owner,
            task_id,
            lanes,
            minimum,
            reservation,
        })
    }
}

impl Schedule<'_> {
    async fn execute(
        self,
        table: &mut StateTable,
        resolved: &[EntityId],
        values: &Float64Array,
        nan_as_value: bool,
        context: &StreamOperatorContext<'_>,
    ) -> Result<Float64Array> {
        let observer = context.rolling_metrics();
        let numeric_stage = observer.map(|recorder| recorder.stage(RollingStage::NumericUpdate));
        let (first, requests) =
            table.split_mean_cycle(resolved, values, nan_as_value, self.minimum, self.lanes)?;
        if let Some(recorder) = observer {
            recorder.add(RollingWork::NumericRows, first.len());
        }
        // Reserve the final buffer alongside the lane buffers, before a
        // suspension can move the operator to a different allocator arena.
        let output = Vec::with_capacity(values.len());
        let mut exits = run_ordered_morsels(
            self.owner,
            requests,
            self.reservation,
            observer,
            self.task_id,
            format!("operator:{}", context.operator_id()),
        )
        .await?;
        drop(numeric_stage);
        let _stage = observer.map(|recorder| recorder.stage(RollingStage::ArrowOutput));
        let mut results =
            take_numeric_results(exits.as_mut_slice(), &context.job().job_id().to_string())?;
        let results = results.as_mut_slice();
        let output = interleave(&first, results, output);
        for (lane, _) in results {
            lane.install(table);
        }
        Ok(output)
    }
}

impl RollingKernelPlan {
    fn cycle_mean(&self) -> Option<(usize, u64)> {
        let [
            TypedGroupPlan::Numeric {
                frame: TypedFrame::Rows(window),
                ..
            },
        ] = self.groups.as_slice()
        else {
            return None;
        };
        let [
            TypedOutputPlan {
                group: 0,
                kind: TypedOutputKind::Statistic(Statistic::Mean),
                storage: OutputStorage::Float64,
                min_periods,
                ..
            },
        ] = self.outputs.as_slice()
        else {
            return None;
        };
        Some((*window, (*min_periods).max(1)))
    }

    pub(in crate::operator::rolling) fn supports_mean_lanes(&self, schema: &Schema) -> bool {
        matches!(self.partition_columns.as_slice(), [key] if schema.field(*key).data_type() == &DataType::Utf8)
            && self.cycle_mean().is_some()
            && self.supports_slab()
    }

    pub(in crate::operator::rolling) async fn prepare_managed_slab(
        &self,
        state: &mut RollingKernelState,
        input: &RecordBatch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<StreamKernelUpdate> {
        let node = context.operator_id();
        let observer = context.rolling_metrics();
        let mut pending = self.begin_slab(state, input, node, observer)?;
        let Some(schedule) = pending.schedule(self, context) else {
            return pending.serial(self, node, observer);
        };
        let [TypedGroupInput::Single(values)] = pending.batch.inputs.as_slice() else {
            return pending.serial(self, node, observer);
        };
        let table = pending.state.slab.as_mut().expect("slab initialized");
        let (resolved, _) = Self::prepare_slab_entities(table, &pending.routing, node, false)?;
        let output = schedule
            .execute(table, &resolved, values, self.nan_as_value, context)
            .await?;
        Ok(pending.finish(self, vec![Arc::new(output)]))
    }
}

impl OrderedMorsel for MeanLane {
    type Output = (Self, Float64Array);

    fn row_count(&self) -> usize {
        self.row_count()
    }

    fn run(
        mut self,
        lease: &MorselLease,
        progress: &mut LaneProgress,
    ) -> std::result::Result<Self::Output, NumericLaneStop> {
        let result = self.evaluate(|row| {
            if progress.work.numeric_rows.is_multiple_of(1024) {
                lease.check()?;
            }
            progress.active_site = Some(NumericSite {
                row: u32::try_from(row).expect("admitted morsel rows fit u32"),
                phase: NumericPhase::Transition,
                ordinal: 0,
            });
            progress.work.numeric_rows += 1;
            Ok(())
        });
        let output = match result {
            Ok(output) => output,
            Err(CalcFlowError::Cancelled { .. }) => return Err(NumericLaneStop::Cancelled),
            Err(error) => {
                return Err(NumericLaneStop::Ordinary(TaggedNumericError {
                    site: progress.active_site.expect("validated numeric transition"),
                    error,
                }));
            }
        };
        progress.active_site = None;
        Ok((self, output))
    }
}

// Each lane owns the same contiguous range of keys in every tick.
fn interleave(
    first: &Float64Array,
    results: &[(MeanLane, Float64Array)],
    mut values: Vec<f64>,
) -> Float64Array {
    let stride = first.len() / results.len();
    values.extend_from_slice(first.values());
    for start in (0..results[0].1.len()).step_by(stride) {
        for (_, lane) in results {
            values.extend_from_slice(&lane.values()[start..start + stride]);
        }
    }
    let nulls = interleave_validity(first, results, stride, values.len());
    Float64Array::new(values.into(), nulls)
}

// Copy complete ticks through the last null in any lane. A cold start can
// have a short warmup followed by millions of valid means.
fn interleave_validity(
    first: &Float64Array,
    results: &[(MeanLane, Float64Array)],
    stride: usize,
    rows: usize,
) -> Option<NullBuffer> {
    let end = results
        .iter()
        .map(|(lane, _)| lane.last_null_end())
        .max()
        .unwrap_or(0);
    if end == 0 && first.null_count() == 0 {
        return None;
    }
    let mut valid = BooleanBufferBuilder::new(rows);
    let mut append = |array: &Float64Array, start, count| {
        if let Some(mask) = array.nulls() {
            let offset = mask.offset() + start;
            valid.append_packed_range(offset..offset + count, mask.validity());
        } else {
            valid.append_n(count, true);
        }
    };
    append(first, 0, first.len());
    for start in (0..end).step_by(stride) {
        for (_, lane) in results {
            append(lane, start, stride);
        }
    }
    valid.append_n(rows - valid.len(), true);
    Some(NullBuffer::new(valid.finish()))
}
