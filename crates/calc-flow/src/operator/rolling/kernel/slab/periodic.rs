//! Owned work for complete cycles of distinct entities in managed rolling jobs.

use datafusion::arrow::{
    array::{Array, ArrayRef, BooleanBufferBuilder},
    buffer::NullBuffer,
    datatypes::{DataType, Schema},
};

use super::{
    Arc, EntityId, Float64Array, NumericAccumulator, OutputStorage, PendingSlab, RecordBatch,
    Result, RollingKernelPlan, RollingKernelState, RollingStage, RollingWork, SlabBuilder,
    StateTable, StreamKernelUpdate, TypedGroupInput, TypedGroupPlan, TypedOutputKind,
    TypedOutputPlan, indicator, internal_error,
};
use crate::{
    CalcFlowError,
    array::indicators::{MacdKernel, MacdOptions, MacdParameters},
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
    state::NumericLane,
};

#[derive(Clone, Copy)]
enum Cycle {
    Numeric { window: usize },
    Macd(MacdOptions),
}

struct Schedule<'a> {
    owner: &'a JobMorselOwner,
    task_id: TaskId,
    lanes: usize,
    cycle: Cycle,
    reservation: Arc<NumericReservation>,
}

impl PendingSlab<'_> {
    fn lane_count(&self, cycle: Cycle, context: &StreamOperatorContext<'_>) -> Option<usize> {
        let width = self.routing.keys.len();
        if width < 2 || !self.rows.is_multiple_of(width) {
            return None;
        }
        let workers = tokio::runtime::Handle::try_current()
            .ok()?
            .metrics()
            .num_workers()
            .min(context.job().morsel_worker_count());
        let ids = self.routing.entity_ids.as_slice();
        let Cycle::Numeric { window } = cycle else {
            return super::super::entity_parallel::recurrence_lanes(ids, width, workers);
        };
        // Only a proven, distinct cycle elides per-row IDs.
        if ids.len() != width || window > self.rows / width / 64 {
            return None;
        }
        let capacity = workers.min(self.rows / 131_072);
        [4, 2]
            .into_iter()
            .find(|&n| n <= capacity && width.is_multiple_of(n))
    }

    fn schedule<'a>(
        &self,
        plan: &RollingKernelPlan,
        context: &'a StreamOperatorContext<'_>,
    ) -> Option<Schedule<'a>> {
        if !context.job().checkpointing() {
            return None;
        }
        let cycle = plan.periodic_cycle()?;
        let task_id = context.task_id()?;
        let owner = context.job().morsel_owner()?;
        let lanes = self.lane_count(cycle, context)?;
        let width = self.routing.keys.len();
        let (first, state_bytes) = match cycle {
            Cycle::Numeric { window } => (
                width,
                NumericLane::scratch_bytes(width, window, plan.groups.len())?,
            ),
            Cycle::Macd(_) => (0, width.checked_mul(size_of::<MacdKernel>())?),
        };
        let column = output_bytes(self.rows, first, lanes)?.checked_add(
            (lanes + 1) * size_of::<Column>() + size_of::<Vec<f64>>() + size_of::<ArrayRef>(),
        )?;
        let bytes = column
            .checked_mul(plan.outputs.len())?
            .checked_add(state_bytes)?
            .checked_add(lanes * (size_of::<Lane>() + size_of::<Work>()))?;
        let reservation = owner.reserve_numeric(self.rows, bytes)?;
        Some(Schedule {
            owner,
            task_id,
            lanes,
            cycle,
            reservation,
        })
    }
}

impl RollingKernelPlan {
    fn periodic_cycle(&self) -> Option<Cycle> {
        if !self.supports_slab()
            || self
                .outputs
                .iter()
                .any(|o| o.storage != OutputStorage::Float64)
        {
            return None;
        }
        match self.groups.as_slice() {
            [TypedGroupPlan::Macd { options, .. }] => Some(Cycle::Macd(*options)),
            groups if indicator::numeric_only(groups) => Some(Cycle::Numeric {
                window: self.paged_max_window(),
            }),
            _ => None,
        }
    }

    pub(in crate::operator::rolling) fn supports_periodic_lanes(&self, schema: &Schema) -> bool {
        matches!(self.partition_columns.as_slice(), [key] if schema.field(*key).data_type() == &DataType::Utf8)
            && (self.periodic_cycle().is_some() || self.is_ewma_difference())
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
        if super::direct_entity_column(self, input).is_none() {
            return pending.serial(self, node, observer);
        }
        let Some(schedule) = pending.schedule(self, context) else {
            return pending.serial(self, node, observer);
        };
        let Some(TypedGroupInput::Single(values)) = pending.batch.inputs.first() else {
            return pending.serial(self, node, observer);
        };
        let table = pending.state.slab.as_mut().expect("slab initialized");
        let (resolved, _) = Self::prepare_slab_entities(table, &pending.routing, node, false)?;
        let outputs = schedule
            .execute(table, &resolved, values, self, context)
            .await?;
        Ok(pending.finish(self, outputs))
    }
}

impl Schedule<'_> {
    fn split(
        &self,
        table: &mut StateTable,
        resolved: &[EntityId],
        values: &Float64Array,
        plan: &RollingKernelPlan,
    ) -> Result<(Vec<Column>, Vec<Lane>)> {
        let width = resolved.len();
        let stride = width / self.lanes;
        let mut first = Vec::new();
        let mut requests = Vec::with_capacity(self.lanes);
        let mut enqueue = |work: Work| {
            requests.push(Lane {
                columns: columns(plan, work.row_count()),
                work,
            });
        };
        match self.cycle {
            Cycle::Numeric { .. } => {
                first = columns(plan, width);
                let pages = table.split_numeric_cycle(
                    resolved,
                    values,
                    plan.nan_as_value,
                    self.lanes,
                    |stats| append_numeric(&mut first, stats),
                )?;
                for page in pages {
                    enqueue(Work::Numeric(page));
                }
            }
            Cycle::Macd(options) => {
                let parameters = MacdParameters::new(options);
                for (lane, chunk) in resolved.chunks_exact(stride).enumerate() {
                    let states = load_macd_states(table, chunk)?;
                    enqueue(Work::Macd(MacdLane {
                        states,
                        parameters,
                        values: values.clone(),
                        width,
                        start: lane * stride,
                    }));
                }
            }
        }
        Ok((first, requests))
    }

    async fn execute(
        self,
        table: &mut StateTable,
        resolved: &[EntityId],
        values: &Float64Array,
        plan: &RollingKernelPlan,
        context: &StreamOperatorContext<'_>,
    ) -> Result<Vec<ArrayRef>> {
        let observer = context.rolling_metrics();
        let numeric_stage = observer.map(|r| r.stage(RollingStage::NumericUpdate));
        let (first, requests) = self.split(table, resolved, values, plan)?;
        if let Some(recorder) = observer
            && !first.is_empty()
        {
            recorder.add(RollingWork::NumericRows, resolved.len());
        }
        let buffers = plan
            .outputs
            .iter()
            .map(|_| Vec::with_capacity(values.len()))
            .collect::<Vec<_>>();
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
        let _stage = observer.map(|r| r.stage(RollingStage::ArrowOutput));
        let mut results =
            take_numeric_results(exits.as_mut_slice(), &context.job().job_id().to_string())?;
        let results = results.as_mut_slice();
        let stride = resolved.len() / self.lanes;
        let outputs = buffers
            .into_iter()
            .enumerate()
            .map(|(index, values)| interleave(first.get(index), results, index, stride, values))
            .collect();
        for lane in results {
            lane.work.install(table, resolved)?;
        }
        Ok(outputs)
    }
}

struct Lane {
    work: Work,
    columns: Vec<Column>,
}

enum Work {
    Numeric(NumericLane),
    Macd(MacdLane),
}

impl Work {
    fn row_count(&self) -> usize {
        match self {
            Self::Numeric(work) => work.row_count(),
            Self::Macd(work) => work.values.len() / work.width * work.states.len(),
        }
    }

    fn install(&mut self, table: &mut StateTable, resolved: &[EntityId]) -> Result<()> {
        match self {
            Self::Numeric(work) => work.install(table),
            Self::Macd(work) => {
                for (offset, &kernel) in work.states.iter().enumerate() {
                    indicator::write_macd(table, resolved[work.start + offset], 1, kernel)?;
                }
            }
        }
        Ok(())
    }
}

// A fallible collect can round capacity above the reserved number of entities.
// Column zero counts transitions. The sole MACD group starts at column one.
fn load_macd_states(table: &StateTable, entities: &[EntityId]) -> Result<Vec<MacdKernel>> {
    let mut states = Vec::with_capacity(entities.len());
    for &entity in entities {
        states.push(indicator::read_macd(table, entity, 1)?);
    }
    Ok(states)
}

struct MacdLane {
    states: Vec<MacdKernel>,
    parameters: MacdParameters,
    values: Float64Array,
    width: usize,
    start: usize,
}

impl MacdLane {
    fn evaluate(
        &mut self,
        mut visit: impl FnMut(usize) -> Result<()>,
        columns: &mut [Column],
    ) -> Result<()> {
        for tick in (0..self.values.len()).step_by(self.width) {
            for (offset, state) in self.states.iter_mut().enumerate() {
                let row = tick + self.start + offset;
                visit(row)?;
                let price = self.values.is_valid(row).then(|| self.values.value(row));
                let components = state.push(price, &self.parameters)?;
                for column in &mut *columns {
                    let TypedOutputKind::Macd(index) = column.plan.kind else {
                        return Err(internal_error("MACD lane output mismatch"));
                    };
                    column.append(components[index]);
                }
            }
        }
        Ok(())
    }
}

impl OrderedMorsel for Lane {
    type Output = Self;

    fn row_count(&self) -> usize {
        self.work.row_count()
    }

    fn run(
        mut self,
        lease: &MorselLease,
        progress: &mut LaneProgress,
    ) -> std::result::Result<Self, NumericLaneStop> {
        let visit = |row: usize| {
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
        };
        let result = match &mut self.work {
            Work::Numeric(work) => evaluate_numeric(work, visit, &mut self.columns),
            Work::Macd(work) => work.evaluate(visit, &mut self.columns),
        };
        match result {
            Ok(()) => progress.active_site = None,
            Err(CalcFlowError::Cancelled { .. }) => return Err(NumericLaneStop::Cancelled),
            Err(error) => {
                return Err(NumericLaneStop::Ordinary(TaggedNumericError {
                    site: progress.active_site.expect("validated lane transition"),
                    error,
                }));
            }
        }
        Ok(self)
    }
}

fn evaluate_numeric(
    work: &mut NumericLane,
    visit: impl FnMut(usize) -> Result<()>,
    columns: &mut [Column],
) -> Result<()> {
    // Preserve the single mean inner loop without per-row output dispatch.
    if let [column] = columns
        && let TypedOutputKind::Statistic(super::Statistic::Mean) = column.plan.kind
        && column.plan.group == 0
    {
        let minimum = column.plan.min_periods.max(1);
        return work.evaluate(visit, |stats| {
            column.append((stats[0].valid_count >= minimum).then(|| stats[0].mean()));
            Ok(())
        });
    }
    work.evaluate(visit, |stats| append_numeric(columns, stats))
}

struct Column {
    plan: TypedOutputPlan,
    values: Vec<f64>,
    valid: BooleanBufferBuilder,
    last_null_end: usize,
}

impl Column {
    fn new(plan: TypedOutputPlan, rows: usize) -> Self {
        let mut valid = BooleanBufferBuilder::new(rows);
        valid.append_n(rows, true);
        Self {
            plan,
            values: Vec::with_capacity(rows),
            valid,
            last_null_end: 0,
        }
    }

    fn append(&mut self, value: Option<f64>) {
        if let Some(value) = value {
            self.values.push(value);
        } else {
            self.valid.set_bit(self.values.len(), false);
            self.values.push(0.0);
            self.last_null_end = self.values.len();
        }
    }
}

fn columns(plan: &RollingKernelPlan, rows: usize) -> Vec<Column> {
    plan.outputs
        .iter()
        .map(|&output| Column::new(output, rows))
        .collect()
}

fn append_numeric(columns: &mut [Column], stats: &[NumericAccumulator]) -> Result<()> {
    for column in columns {
        let accumulator = &stats[column.plan.group];
        let value = if accumulator.valid_count < column.plan.min_periods {
            None
        } else {
            SlabBuilder::float_value(accumulator, &column.plan)?
        };
        column.append(value);
    }
    Ok(())
}

// The operator reserves both the private and final values before dispatch.
// Include the separately rounded validity maps, even for dense input.
fn output_bytes(rows: usize, first: usize, lanes: usize) -> Option<usize> {
    let mask = |n: usize| n.div_ceil(8).checked_next_multiple_of(64);
    let per_lane = rows.checked_sub(first)?.checked_div(lanes)?;
    rows.checked_mul(2 * size_of::<f64>())?
        .checked_add(mask(first)?)?
        .checked_add(lanes.checked_mul(mask(per_lane)?)?)?
        .checked_add(mask(rows)?)
}

fn interleave(
    first: Option<&Column>,
    results: &[Lane],
    index: usize,
    stride: usize,
    mut values: Vec<f64>,
) -> ArrayRef {
    let lanes = results.iter().map(|lane| &lane.columns[index]);
    let end = lanes.clone().map(|c| c.last_null_end).max().unwrap_or(0);
    let mut validity = (end > 0 || first.is_some_and(|c| c.last_null_end > 0))
        .then(|| BooleanBufferBuilder::new(values.capacity()));
    if let Some(first) = first {
        values.extend_from_slice(&first.values);
        if let Some(mask) = &mut validity {
            mask.append_packed_range(0..first.values.len(), first.valid.as_slice());
        }
    }
    // A contiguous range of keys belongs to the same lane on every tick.
    for start in (0..results[0].columns[index].values.len()).step_by(stride) {
        for column in lanes.clone() {
            values.extend_from_slice(&column.values[start..start + stride]);
            if start < end
                && let Some(mask) = &mut validity
            {
                mask.append_packed_range(start..start + stride, column.valid.as_slice());
            }
        }
    }
    let nulls = validity.map(|mut mask| {
        mask.append_n(values.len() - mask.len(), true);
        NullBuffer::new(mask.finish())
    });
    Arc::new(Float64Array::new(values.into(), nulls))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_macd_load_stays_within_the_reserved_states() {
        let mut table = StateTable::new();
        for _ in 0..8 {
            table.add_keyed_column("macd", crate::state::ValueKind::UInt64);
        }
        table.begin().unwrap();
        let entities = (0..1500_u32)
            .map(|key| {
                table
                    .resolve_or_append(crate::state::EntityKey::new(key.to_be_bytes().to_vec()))
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let states = load_macd_states(&table, &entities).unwrap();
        assert_eq!(states.capacity(), entities.len());
        table.rollback().unwrap();
    }

    #[test]
    fn mean_worker_uses_reserved_output_storage() {
        let mut table = StateTable::with_checkpointing(true);
        table.add_numeric_rows_column("mean", 20);
        table.begin().unwrap();
        let order = [b"a", b"b", b"c", b"d"].map(|key| {
            table
                .resolve_or_append(crate::state::EntityKey::new(key.to_vec()))
                .unwrap()
        });
        let values = Float64Array::from(vec![2.0; 262_144]);
        let mut lanes = table
            .split_numeric_cycle(&order, &values, false, 2, |_| Ok(()))
            .unwrap();
        let mut output = [Column::new(
            TypedOutputPlan {
                group: 0,
                kind: TypedOutputKind::Statistic(super::super::Statistic::Mean),
                storage: OutputStorage::Float64,
                min_periods: 20,
                ddof: 0,
            },
            lanes[0].row_count(),
        )];
        let allocation = allocation_counter::measure(|| {
            evaluate_numeric(&mut lanes[0], |_| Ok(()), &mut output).unwrap();
        });
        assert_eq!(output[0].values.len(), lanes[0].row_count());
        assert_eq!(output[0].last_null_end, 36);
        assert_eq!(output[0].values[36].to_bits(), 2.0_f64.to_bits());
        // Allow small Arrow metadata, but neither the 1 MiB value buffer nor
        // the 16 KiB validity bitmap should be allocated by the worker.
        eprintln!("mean worker {allocation:?}");
        assert!(allocation.bytes_total < 4096, "{allocation:?}");
        table.rollback().unwrap();
    }

    #[test]
    fn mean_output_reservation_covers_first_lane_and_final_buffers() {
        let rows = 1_024;
        let width = 20;
        let lanes = 2;
        let mask = |len: usize| len.div_ceil(8).checked_next_multiple_of(64).unwrap();
        let lane_rows = (rows - width) / lanes;
        let expected = (width + (rows - width) + rows) * size_of::<f64>()
            + mask(width)
            + lanes * mask(lane_rows)
            + mask(rows);
        assert_eq!(output_bytes(rows, width, lanes), Some(expected));
    }
}
