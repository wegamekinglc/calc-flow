use datafusion::logical_expr::physical_planning_context::PhysicalPlanningContext;
use std::{borrow::Cow, mem::size_of, sync::Arc};

use ahash::RandomState;
use datafusion::{
    arrow::{
        array::{ArrayRef, BooleanArray, Int64Array, StringArray, StringBuilder, UInt64Array},
        datatypes::{DataType, Field, Schema, SchemaRef},
        record_batch::RecordBatch,
        row::{RowConverter, SortField},
    },
    common::{DFSchema, ScalarValue, TableReference},
    execution::memory_pool::MemoryReservation,
    logical_expr::{
        Accumulator, EmitTo, Expr, ExprSchemable, GroupsAccumulator, LogicalPlan, TableScan,
        execution_props::ExecutionProps,
    },
    physical_expr::{
        PhysicalExpr,
        aggregate::{AggregateFunctionExpr, LoweredAggregate, LoweredAggregateBuilder},
        create_physical_expr,
        expressions::{Column, Literal},
    },
    physical_plan::aggregates::{
        group_values::{GroupValues, new_group_values},
        order::GroupClustering,
    },
};
use hashbrown::HashMap;

use crate::operator::keyed::MORSEL_ROWS;
use crate::{
    Batch, CalcFlowError, DataFusionRuntime, Result, SqlAggregateOutputMode, StreamOperatorContext,
    expression::ValidatedQuery,
};

const CHUNK_ROWS: usize = 8192;
const SUM_PARALLEL_CHUNK_ROWS: usize = 262_144;
const RETRACT: &str = "retract";
const UPSERT: &str = "upsert";

#[path = "ordered_last.rs"]
pub(in crate::operator::sql) mod ordered_last;

#[path = "compact_state.rs"]
pub(super) mod compact_state;

#[path = "grouped_float.rs"]
pub(in crate::operator::sql) mod grouped_float;

#[path = "grouped_sum.rs"]
mod grouped_sum;

#[path = "keyed_sum.rs"]
mod keyed_sum;

#[path = "keyed_state.rs"]
mod keyed_state;

#[path = "predicate.rs"]
mod predicate;

#[path = "dirty.rs"]
mod dirty;

#[path = "variable_extrema.rs"]
mod variable_extrema;

#[path = "global_record.rs"]
pub(in crate::operator::sql) mod global_record;

#[path = "native_expression.rs"]
pub(in crate::operator::sql) mod native_expression;

#[path = "group_key.rs"]
mod group_key;

#[path = "normalize_groups.rs"]
mod normalize_groups;

#[path = "input_checks.rs"]
mod input_checks;

use group_key::GroupKey;
use native_expression::output_work;

#[cfg(test)]
#[path = "grouped_inline_tests.rs"]
mod grouped_inline_tests;

#[cfg(test)]
#[path = "keyed_sum_tests.rs"]
mod keyed_sum_tests;

#[cfg(test)]
#[path = "keyed_state_tests.rs"]
mod keyed_state_tests;

#[cfg(test)]
#[path = "snapshot_key_cache_tests.rs"]
mod snapshot_key_cache_tests;

#[path = "group_aggregates.rs"]
mod group_aggregates;
use group_aggregates::{GroupAggregates, StateView};

#[path = "output_order.rs"]
mod output_order;

#[path = "snapshot_keys.rs"]
mod snapshot_keys;

struct PlanParts<'a> {
    schema: SchemaRef,
    aggregate: &'a datafusion::logical_expr::Aggregate,
    analyzed: &'a LogicalPlan,
    post_order: Option<output_order::OutputOrder>,
    aggregates: Vec<Arc<AggregateFunctionExpr>>,
    projection: Vec<Arc<dyn PhysicalExpr>>,
    aggregate_filters: Vec<Option<Arc<dyn PhysicalExpr>>>,
    predicate: Option<predicate::InputPredicate>,
    post_filter: Option<Arc<dyn PhysicalExpr>>,
    keys: Vec<GroupKey>,
    input_columns: InputColumns,
    aggregate_bytes: usize,
    global_records: Option<global_record::Proof>,
    sequential: Option<grouped_float::Proof>,
    converter: Option<RowConverter>,
    finalizer_bytes: usize,
    plan_bytes: usize,
    reservation: MemoryReservation,
    scratch: MemoryReservation,
    projection_nodes: usize,
    input_nodes: usize,
    input_checks: Vec<Arc<dyn PhysicalExpr>>,
    variable_columns: Vec<usize>,
    keyed_sum: Option<keyed_sum::KeyedSum>,
    keyed_state: Option<keyed_state::KeyedState>,
}

pub(super) struct IncrementalSql {
    keyed_sum: Option<keyed_sum::KeyedSum>,
    keyed_state: Option<keyed_state::KeyedState>,
    output_mode: SqlAggregateOutputMode,
    projects_group_keys: bool,
    changelog_aggregate_slots: Option<Vec<usize>>,
    schema: SchemaRef,
    ordered_last: bool,
    pub(in crate::operator::sql) compact_budget: Option<crate::StateBudget>,
    scratch: MemoryReservation,
    /// Key columns shared by repeated full snapshots.
    snapshot_keys: snapshot_keys::SnapshotKeys,
    aggregate_schema: SchemaRef,
    output_schema: SchemaRef,
    aggregates: Vec<Arc<AggregateFunctionExpr>>,
    aggregate_filters: Vec<Option<Arc<dyn PhysicalExpr>>>,
    predicate: Option<predicate::InputPredicate>,
    aggregate_bytes: usize,
    finalizer_bytes: usize,
    plan_bytes: usize,
    projection: Vec<Arc<dyn PhysicalExpr>>,
    post_filter: Option<Arc<dyn PhysicalExpr>>,
    post_order: Option<output_order::OutputOrder>,
    projection_nodes: usize,
    input_nodes: usize,
    input_checks: Vec<Arc<dyn PhysicalExpr>>,
    input_columns: InputColumns,
    keys: Vec<GroupKey>,
    variable_columns: Vec<usize>,
    variable_extrema: Vec<usize>,
    converter: Option<RowConverter>,
    index: HashMap<Arc<[u8]>, usize, RandomState>,
    groups: Vec<Group>,
    dirty: dirty::DirtyGroups,
    sequential: Option<grouped_float::Proof>,
    global_records: Option<global_record::Proof>,
    container_fee: Option<MemoryReservation>,
    reservation: MemoryReservation,
    #[cfg(test)]
    pub(super) keyed_output_batches: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    pub(super) changelog_output_reservations: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    pub(super) keyed_output_rows: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    pub(super) finalized_groups: Arc<std::sync::atomic::AtomicUsize>,
    #[cfg(test)]
    pub(super) partial_groups: Arc<std::sync::atomic::AtomicUsize>,
    #[cfg(test)]
    pub(super) historical_key_lookups: Arc<std::sync::atomic::AtomicUsize>,
    #[cfg(test)]
    pub(super) encoded_rows: Arc<std::sync::atomic::AtomicUsize>,
}

struct Group {
    key: Arc<[u8]>,
    values: Arc<[ScalarValue]>,
    aggregates: GroupAggregates,
    reservation: MemoryReservation,
}

struct InputColumns {
    all: Vec<usize>,
    by_aggregate: Vec<Vec<usize>>,
}

struct ChunkInput {
    keys: Vec<ArrayRef>,
    arguments: Vec<Vec<ArrayRef>>,
    filters: Vec<Option<BooleanArray>>,
}

type ChunkArguments = (Vec<Vec<ArrayRef>>, Vec<Option<BooleanArray>>);

struct Candidate {
    accumulators: Vec<Option<Box<dyn Accumulator>>>,
    group: Group,
    variable: Option<Box<variable_extrema::Bounds>>,
}

struct InputCandidates {
    touched: KeyIndex,
    groups: CandidateMap,
    new_count: usize,
    native: Option<NativeKeys>,
    partial: Option<PartialGroups>,
    proof: Option<grouped_float::Proof>,
}

struct NativeKeys {
    groups: Box<dyn GroupValues>,
    indices: Vec<usize>,
    width: usize,
    reservation: MemoryReservation,
}

impl NativeKeys {
    fn new(
        field: &Field,
        rows: usize,
        width: usize,
        reservation: MemoryReservation,
        name: &str,
    ) -> Result<Self> {
        let bytes = native_key_bytes(0, rows, width, name)?;
        reservation
            .try_grow(bytes)
            .map_err(|error| df_error(name, error))?;
        let mut indices = Vec::new();
        indices
            .try_reserve_exact(rows)
            .map_err(|error| df_error(name, error))?;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "key",
            field.data_type().clone(),
            field.is_nullable(),
        )]));
        let groups = new_group_values(schema, &GroupClustering::None)
            .map_err(|error| df_error(name, error))?;
        Ok(Self {
            groups,
            indices,
            width,
            reservation,
        })
    }

    fn intern(&mut self, array: ArrayRef, name: &str) -> Result<()> {
        let count = self
            .groups
            .len()
            .checked_add(array.len())
            .ok_or_else(|| df_error(name, "native group count overflowed"))?;
        let bytes = native_key_bytes(count, self.indices.capacity(), self.width, name)?;
        ensure_reservation(&self.reservation, bytes, name)?;
        self.groups
            .intern(&[array], &mut self.indices)
            .map_err(|error| df_error(name, error))?;
        self.validate_capacity(name)
    }

    fn validate_capacity(&self, name: &str) -> Result<()> {
        let actual = checked_bytes(
            self.groups.size(),
            [(self.indices.capacity(), size_of::<usize>())],
            name,
        )?;
        if actual > self.reservation.size() {
            return Err(df_error(name, "native keys exceeded reserved capacity"));
        }
        Ok(())
    }
}

fn native_key_width(data_type: &DataType) -> Option<usize> {
    match data_type {
        DataType::Boolean => Some(0),
        DataType::Int8 | DataType::UInt8 => Some(1),
        DataType::Int16 | DataType::UInt16 => Some(2),
        DataType::Int32 | DataType::UInt32 => Some(4),
        DataType::Int64 | DataType::UInt64 => Some(8),
        _ => None,
    }
}

fn native_key_bytes(count: usize, rows: usize, width: usize, name: &str) -> Result<usize> {
    let indices = checked_bytes(4096 + 128, [(rows, 2 * size_of::<usize>())], name)?;
    if width == 0 {
        return Ok(indices);
    }
    let values = count
        .max(128)
        .checked_next_power_of_two()
        .ok_or_else(|| df_error(name, "native value capacity overflowed"))?;
    let buckets = count
        .checked_mul(2)
        .and_then(|count| count.max(256).checked_next_power_of_two())
        .ok_or_else(|| df_error(name, "native bucket capacity overflowed"))?;
    checked_bytes(
        indices,
        [
            (64, 1),
            (buckets, 2 * (size_of::<(usize, u64)>() + 1)),
            (values, width),
            (values, width),
            (count.div_ceil(8), 1),
        ],
        name,
    )
}

struct PartialGroups {
    accumulators: Vec<grouped_sum::PartialAccumulator>,
    slots: Vec<usize>,
    sequential: Vec<bool>,
    seeded: usize,
    base_bytes: usize,
    empty_bytes: usize,
    group_bytes: usize,
    state_fields: usize,
    variable_bytes: usize,
    reservation: MemoryReservation,
}

impl PartialGroups {
    fn new(
        aggregates: &[Arc<AggregateFunctionExpr>],
        reservation: MemoryReservation,
        name: &str,
    ) -> Result<Self> {
        let base_bytes = checked_bytes(4096, [(aggregates.len(), 512)], name)?;
        reservation
            .try_grow(base_bytes)
            .map_err(|error| df_error(name, error))?;
        let (group_bytes, state_fields) = native_state_charge(aggregates, name)?;
        let accumulators = aggregates
            .iter()
            .map(|expr| grouped_sum::PartialAccumulator::new(expr, name))
            .collect::<Result<Vec<_>>>()?;
        let empty_bytes = accumulators.iter().try_fold(0, |bytes, accumulator| {
            checked_bytes(bytes, [(accumulator.size(), 1)], name)
        })?;
        ensure_reservation(
            &reservation,
            checked_bytes(base_bytes, [(empty_bytes, 1)], name)?,
            name,
        )?;
        Ok(Self {
            accumulators,
            slots: Vec::new(),
            sequential: vec![false; aggregates.len()],
            seeded: 0,
            base_bytes,
            empty_bytes,
            group_bytes,
            state_fields,
            variable_bytes: 0,
            reservation,
        })
    }

    fn add_slot(&mut self, slot: usize, name: &str) -> Result<usize> {
        let count = self
            .slots
            .len()
            .checked_add(1)
            .ok_or_else(|| df_error(name, "partial group count overflowed"))?;
        self.reserve(count, name)?;
        let rank = self.slots.len();
        self.slots.push(slot);
        Ok(rank)
    }

    fn reserve(&mut self, count: usize, name: &str) -> Result<()> {
        let capacity = self.capacity(count, name)?;
        let bytes = self.charge(capacity, name)?;
        ensure_reservation(&self.reservation, bytes, name)?;
        self.slots
            .try_reserve_exact(capacity - self.slots.len())
            .map_err(|error| df_error(name, error))?;
        Ok(())
    }

    fn capacity(&self, count: usize, name: &str) -> Result<usize> {
        if self.sequential.iter().any(|selected| *selected) {
            grouped_float::capacity(count, name)
        } else {
            count
                .max(4)
                .checked_next_power_of_two()
                .ok_or_else(|| df_error(name, "partial group capacity overflowed"))
        }
    }

    fn charge(&self, capacity: usize, name: &str) -> Result<usize> {
        let bitmap_bytes = checked_bytes(0, [(capacity.div_ceil(512), 64)], name)?;
        let bitmap_copies = checked_bytes(0, [(self.state_fields, 3)], name)?;
        checked_bytes(
            self.base_bytes,
            [
                (self.empty_bytes, 1),
                (capacity, self.group_bytes),
                (bitmap_bytes, bitmap_copies),
                (self.variable_bytes, variable_extrema::STATE_STRING_FACTOR),
            ],
            name,
        )
    }

    fn reserve_variable(&mut self, growth: usize, name: &str) -> Result<()> {
        if growth != 0 {
            self.variable_bytes = checked_bytes(self.variable_bytes, [(growth, 1)], name)?;
            self.reserve(self.slots.len(), name)?;
        }
        Ok(())
    }

    fn seed(
        &mut self,
        candidates: &CandidateMap,
        aggregates: &[Arc<AggregateFunctionExpr>],
        name: &str,
    ) -> Result<()> {
        if !self.sequential.iter().any(|selected| *selected) {
            return Ok(());
        }
        let slots = &self.slots;
        for (index, _) in aggregates.iter().enumerate() {
            if self.sequential[index] {
                let saved = (self.seeded..slots.len())
                    .map(|rank| (rank, candidates[&slots[rank]].group.aggregates.state(index)));
                self.accumulators[index].seed_batch(saved, slots.len(), name)?;
            }
        }
        self.seeded = self.slots.len();
        Ok(())
    }

    fn update(
        &mut self,
        arguments: &[Vec<ArrayRef>],
        filters: &[Option<&BooleanArray>],
        indices: &[usize],
        count: usize,
        name: &str,
    ) -> Result<()> {
        for (index, (accumulator, arguments)) in
            self.accumulators.iter_mut().zip(arguments).enumerate()
        {
            accumulator
                .update_batch(
                    arguments,
                    indices,
                    filters.get(index).copied().flatten(),
                    count,
                )
                .map_err(|error| df_error(name, error))?;
        }
        self.check_size(name)
    }

    fn check_size(&self, name: &str) -> Result<()> {
        let actual = self.accumulators.iter().try_fold(
            checked_bytes(
                self.base_bytes,
                [(self.slots.capacity(), size_of::<usize>())],
                name,
            )?,
            |total, accumulator| checked_bytes(total, [(accumulator.size(), 1)], name),
        )?;
        if actual > self.reservation.size() {
            return Err(df_error(
                name,
                format!(
                    "partial accumulator needs {actual} bytes; reserved {}",
                    self.reservation.size()
                ),
            ));
        }
        Ok(())
    }

    async fn merge_integer_history(
        &mut self,
        committed: &[Group],
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<()> {
        for (index, accumulator) in self.accumulators.iter_mut().enumerate() {
            if !accumulator.integer_sum() {
                continue;
            }
            // Built-in integer SUM merges commute under DataFusion's wrapping addition.
            for (chunk, slots) in self.slots.chunks(CHUNK_ROWS).enumerate() {
                context.check_cancelled()?;
                let start = chunk * CHUNK_ROWS;
                let saved = slots.iter().enumerate().map(|(offset, slot)| {
                    (
                        start + offset,
                        committed
                            .get(*slot)
                            .map_or(StateView::Borrowed(&[]), |group| {
                                group.aggregates.state(index)
                            }),
                    )
                });
                accumulator.seed_batch(saved, self.slots.len(), name)?;
                tokio::task::yield_now().await;
            }
        }
        self.check_size(name)
    }

    async fn merge(
        &mut self,
        candidates: &mut CandidateMap,
        committed: &[Group],
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<()> {
        context.check_cancelled()?;
        if self.slots.is_empty() {
            return Ok(());
        }
        self.merge_integer_history(committed, context, name).await?;
        let states = self.emit_states(name)?;
        self.merge_candidate_ranks(candidates, &states, context, name)
            .await
    }

    async fn merge_candidate_ranks(
        &mut self,
        candidates: &mut CandidateMap,
        states: &[Vec<ArrayRef>],
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<()> {
        for rank in 0..self.slots.len() {
            if rank % 128 == 0 {
                context.check_cancelled()?;
                tokio::task::yield_now().await;
            }
            let slot = self.slots[rank];
            let candidate = candidates
                .get_mut(&slot)
                .expect("candidate for partial group");
            self.merge_rank(candidate, states, rank, name)?;
        }
        Ok(())
    }

    fn emit_states(&mut self, name: &str) -> Result<Vec<Vec<ArrayRef>>> {
        self.accumulators
            .iter_mut()
            .map(|accumulator| {
                accumulator
                    .state(EmitTo::All)
                    .map_err(|error| df_error(name, error))
            })
            .collect::<Result<Vec<_>>>()
    }

    fn merge_rank(
        &self,
        candidate: &mut Candidate,
        states: &[Vec<ArrayRef>],
        rank: usize,
        name: &str,
    ) -> Result<()> {
        for (index, arrays) in states.iter().enumerate() {
            self.merge_aggregate_rank(candidate, index, arrays, rank, name)?;
        }
        Ok(())
    }

    fn merge_aggregate_rank(
        &self,
        candidate: &mut Candidate,
        index: usize,
        arrays: &[ArrayRef],
        rank: usize,
        name: &str,
    ) -> Result<()> {
        if self.sequential[index] || self.accumulators[index].integer_sum() {
            let state = arrays
                .iter()
                .map(|array| {
                    ScalarValue::try_from_array(array, rank).map_err(|error| df_error(name, error))
                })
                .collect::<Result<Vec<_>>>()?;
            let result = self.rank_result(index, &state, name)?;
            candidate.group.aggregates.replace(index, state, result);
        } else {
            let arrays = arrays
                .iter()
                .map(|array| array.slice(rank, 1))
                .collect::<Vec<_>>();
            candidate.accumulators[index]
                .as_mut()
                .expect("summary accumulator")
                .merge_batch(&arrays)
                .map_err(|error| df_error(name, error))?;
        }
        Ok(())
    }

    fn rank_result(&self, index: usize, state: &[ScalarValue], name: &str) -> Result<ScalarValue> {
        if self.accumulators[index].ordered_last() {
            ordered_last::result(state, self.accumulators[index].ignore_nulls(), name)
        } else {
            grouped_sum::result(state, name)
        }
    }
}

fn grouped_finalizer_charge(
    keys: &[GroupKey],
    aggregates: &[Arc<AggregateFunctionExpr>],
    name: &str,
) -> Result<usize> {
    if keys.is_empty() {
        return Ok(0);
    }
    aggregates
        .iter()
        .filter(|expr| expr.fun().name() == "avg")
        .try_fold(0_usize, |maximum, expr| {
            let fields = expr.state_fields().map_err(|error| df_error(name, error))?;
            let buffers = fields.iter().try_fold(4096, |bytes, field| {
                let width = primitive_buffer_charge(field.data_type(), name)?;
                checked_bytes(bytes, [(3, width), (3, 64)], name)
            })?;
            let result = primitive_buffer_charge(expr.field().data_type(), name)?;
            Ok(maximum.max(checked_bytes(buffers, [(3, result), (3, 64)], name)?))
        })
}

fn primitive_buffer_charge(data_type: &DataType, name: &str) -> Result<usize> {
    let width = data_type
        .primitive_width()
        .ok_or_else(|| df_error(name, "native SQL result has variable-width state"))?;
    Ok(checked_bytes(0, [(4, width)], name)?.max(64))
}

fn native_grouped_result(
    expression: &AggregateFunctionExpr,
    state: &[ScalarValue],
    name: &str,
) -> Result<ScalarValue> {
    let count = if state[0] == ScalarValue::UInt64(Some(0)) && state[1].is_null() {
        ScalarValue::UInt64(None)
    } else {
        state[0].clone()
    };
    let arrays = vec![
        count.to_array().map_err(|error| df_error(name, error))?,
        state[1].to_array().map_err(|error| df_error(name, error))?,
    ];
    let mut native = expression
        .create_groups_accumulator()
        .map_err(|error| df_error(name, error))?;
    native
        .merge_batch(&arrays, &[0], 1)
        .map_err(|error| df_error(name, error))?;
    let result = native
        .evaluate(EmitTo::All)
        .map_err(|error| df_error(name, error))?;
    ScalarValue::try_from_array(&result, 0).map_err(|error| df_error(name, error))
}

fn native_state_charge(
    aggregates: &[Arc<AggregateFunctionExpr>],
    name: &str,
) -> Result<(usize, usize)> {
    aggregates
        .iter()
        .try_fold((2 * size_of::<usize>(), 0), |(bytes, count), aggregate| {
            let fields = aggregate
                .state_fields()
                .map_err(|error| df_error(name, error))?;
            let count = checked_bytes(count, [(fields.len(), 1)], name)?;
            let bytes = fields.iter().try_fold(bytes, |bytes, field| {
                let width = variable_extrema::state_width(field.data_type(), name)?;
                let width = if ordered_last::selected(aggregate) {
                    width + size_of::<ScalarValue>() + 128
                } else {
                    width
                };
                checked_bytes(bytes, [(3, width)], name)
            })?;
            Ok((bytes, count))
        })
}

type CandidateMap = HashMap<usize, Candidate, RandomState>;
type KeyIndex = HashMap<Arc<[u8]>, usize, RandomState>;
type PreparedGroups = (Vec<(usize, Group)>, Vec<Option<Group>>);
type PreparedTransaction = (
    Vec<RecordBatch>,
    Vec<(usize, Group)>,
    Vec<Option<Group>>,
    Option<GroupContainer>,
);

struct GroupContainer {
    groups: Vec<Group>,
    index: KeyIndex,
    reservation: MemoryReservation,
}

type PreparedKeyedRecords = (Vec<RecordBatch>, usize);

struct PreparedKeyedOutput {
    records: Vec<RecordBatch>,
    checkpointing: bool,
    dirty: Option<dirty::DirtyGroups>,
}

pub(super) struct Transaction {
    keyed_sum: Option<keyed_sum::Transaction>,
    keyed_state: Option<keyed_state::Transaction>,
    container: Option<GroupContainer>,
    dirty: Option<dirty::DirtyGroups>,
    pub records: Vec<RecordBatch>,
    #[cfg(test)]
    pub rows: usize,
    groups: Vec<(usize, Group)>,
    track_updates: bool,
    checkpointing: bool,
    new_groups: Vec<Option<Group>>,
    _finalizer_reservation: Option<MemoryReservation>,
    _reservation: MemoryReservation,
    proof: Option<grouped_float::Proof>,
    coalesced: Option<Arc<global_record::coalescer::State>>,
}

impl Transaction {
    pub(super) fn changes_state(&self) -> bool {
        self.keyed_sum
            .as_ref()
            .is_some_and(keyed_sum::Transaction::changes_state)
            || self
                .keyed_state
                .as_ref()
                .is_some_and(keyed_state::Transaction::changes_state)
            || (self.track_updates && !self.groups.is_empty())
            || self.new_groups.iter().any(Option::is_some)
    }
    fn standard_group_count(&self, old_count: usize) -> usize {
        self.container.as_ref().map_or_else(
            || old_count.saturating_add(self.new_groups.len()),
            |container| container.groups.len(),
        )
    }

    fn standard_group<'a>(&'a self, old: &'a [Group], slot: usize) -> Option<&'a Group> {
        if let Some(container) = &self.container {
            return container.groups.get(slot);
        }
        if let Some((_, group)) = self.groups.iter().find(|(index, _)| *index == slot) {
            return Some(group);
        }
        if slot < old.len() {
            return old.get(slot);
        }
        self.new_groups.get(slot - old.len())?.as_ref()
    }
}

trait SnapshotTransaction {
    fn group_count(&self) -> usize;
    fn first_key(&self, slot: usize) -> Result<Arc<[u8]>>;
    fn dirty_chunks(&self) -> std::collections::BTreeSet<usize>;
    fn charge(&self) -> Result<usize>;
    fn record(
        &self,
        start: usize,
        end: usize,
        schema: SchemaRef,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<RecordBatch>;
}

impl SnapshotTransaction for keyed_sum::Transaction {
    fn group_count(&self) -> usize {
        self.group_count()
    }

    fn first_key(&self, slot: usize) -> Result<Arc<[u8]>> {
        self.first_key(slot)
    }

    fn dirty_chunks(&self) -> std::collections::BTreeSet<usize> {
        self.dirty_output_chunks()
    }

    fn charge(&self) -> Result<usize> {
        self.output_charge()
    }

    fn record(
        &self,
        start: usize,
        end: usize,
        schema: SchemaRef,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<RecordBatch> {
        self.record(start, end, schema, check)
    }
}

impl SnapshotTransaction for keyed_state::Transaction {
    fn group_count(&self) -> usize {
        self.group_count()
    }

    fn first_key(&self, slot: usize) -> Result<Arc<[u8]>> {
        self.first_key(slot)
    }

    fn dirty_chunks(&self) -> std::collections::BTreeSet<usize> {
        self.dirty_output_chunks()
    }

    fn charge(&self) -> Result<usize> {
        self.output_charge()
    }

    fn record(
        &self,
        start: usize,
        end: usize,
        schema: SchemaRef,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<RecordBatch> {
        self.record(start, end, schema, check)
    }
}

impl SnapshotTransaction for keyed_state::KeyedState {
    fn group_count(&self) -> usize {
        keyed_state::KeyedState::group_count(self)
    }

    fn first_key(&self, slot: usize) -> Result<Arc<[u8]>> {
        keyed_state::KeyedState::first_key(self, slot)
    }

    fn dirty_chunks(&self) -> std::collections::BTreeSet<usize> {
        (0..keyed_state::KeyedState::group_count(self).div_ceil(CHUNK_ROWS)).collect()
    }

    fn charge(&self) -> Result<usize> {
        keyed_state::KeyedState::output_charge(self, None)
    }

    fn record(
        &self,
        start: usize,
        end: usize,
        schema: SchemaRef,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<RecordBatch> {
        keyed_state::KeyedState::record(self, start, end, schema, check)
    }
}

impl IncrementalSql {
    pub async fn plan(
        runtime: &DataFusionRuntime,
        query: &ValidatedQuery,
        alias: &str,
        schema: SchemaRef,
        name: &str,
    ) -> Result<Option<Self>> {
        let (raw, analyzed) = runtime
            .incremental_sql_plan(query, alias, schema.clone(), name)
            .await?;
        Self::from_plan(runtime, query, schema, &raw, &analyzed, name)
    }

    pub(super) fn plan_sync(
        runtime: &DataFusionRuntime,
        query: &ValidatedQuery,
        alias: &str,
        logical_schema: SchemaRef,
        physical_schema: SchemaRef,
        name: &str,
    ) -> Result<Option<Self>> {
        let plans = prepare_sync_plan(runtime, query, alias, logical_schema, name)?;
        Self::from_plan(
            runtime,
            query,
            physical_schema,
            &plans.raw,
            &plans.analyzed,
            name,
        )
    }

    fn normalized_plans<'a>(
        raw: &'a LogicalPlan,
        analyzed: &'a LogicalPlan,
        normalized: Option<&'a normalize_groups::Plans>,
    ) -> (&'a LogicalPlan, &'a LogicalPlan) {
        normalized.map_or((raw, analyzed), |plans| (&plans.raw, &plans.analyzed))
    }

    pub(super) fn from_plan(
        runtime: &DataFusionRuntime,
        query: &ValidatedQuery,
        schema: SchemaRef,
        raw: &LogicalPlan,
        analyzed: &LogicalPlan,
        name: &str,
    ) -> Result<Option<Self>> {
        let normalized = normalize_groups::plans(runtime, query, raw, analyzed, &schema, name)?;
        let (raw, analyzed) = Self::normalized_plans(raw, analyzed, normalized.as_ref());
        let Some(variable_columns) = plan_inputs(raw, &schema, name)? else {
            return Ok(None);
        };
        let Some((projection, aggregate)) = shape(analyzed) else {
            return Ok(None);
        };
        let Some(PlanWork {
            projection_nodes,
            input_checks,
            input_nodes,
        }) = plan_work(
            projection,
            aggregate,
            analyzed,
            normalized.as_ref(),
            &schema,
        )
        else {
            return Ok(None);
        };
        let plan_bytes = initial_plan_charge(
            query,
            aggregate,
            &schema,
            aggregate.group_expr.len(),
            projection_nodes,
            input_nodes,
            name,
        )?;
        let reservation = plan_reservation(runtime, plan_bytes, name)?;
        let Some((plan, post_order)) = bound_plan(projection, aggregate, &schema, analyzed, name)
        else {
            return Ok(None);
        };
        let (aggregates, projection, aggregate_filters, predicate, post_filter, keys) = plan;
        let input_columns = input_columns(&aggregates, &keys, &aggregate_filters);
        let Some(aggregate_bytes) = aggregate_bytes(&aggregates, name)? else {
            return Ok(None);
        };
        let Some(NativePlan {
            global_records,
            sequential,
            converter,
            finalizer_bytes,
            keyed_sum,
            keyed_state,
        }) = native_plan(
            runtime,
            raw,
            &aggregates,
            &keys,
            (predicate.is_some(), input_nodes, aggregate_bytes),
            &reservation,
            name,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(Self::from_parts(PlanParts {
            keyed_sum,
            keyed_state,
            scratch: runtime.incremental_reservation(name),
            schema,
            aggregate,
            analyzed,
            aggregates,
            aggregate_filters,
            predicate,
            aggregate_bytes,
            finalizer_bytes,
            plan_bytes,
            projection,
            post_filter,
            post_order,
            projection_nodes,
            input_nodes,
            input_checks,
            input_columns,
            keys,
            variable_columns,
            converter,
            sequential,
            global_records,
            reservation,
        })))
    }

    fn from_parts(parts: PlanParts<'_>) -> Self {
        Self {
            output_mode: SqlAggregateOutputMode::Snapshot,
            projects_group_keys: projects_group_keys(&parts),
            changelog_aggregate_slots: None,
            keyed_sum: parts.keyed_sum,
            keyed_state: parts.keyed_state,
            ordered_last: parts
                .aggregates
                .iter()
                .any(|expression| ordered_last::selected(expression)),
            variable_extrema: variable_extrema_slots(&parts.aggregates),
            compact_budget: None,
            scratch: parts.scratch,
            snapshot_keys: snapshot_keys::SnapshotKeys::new(parts.reservation.new_empty()),
            schema: parts.schema,
            aggregate_schema: Arc::new(parts.aggregate.schema.as_arrow().clone()),
            output_schema: Arc::new(parts.analyzed.schema().as_arrow().clone()),
            aggregates: parts.aggregates,
            aggregate_filters: parts.aggregate_filters,
            predicate: parts.predicate,
            aggregate_bytes: parts.aggregate_bytes,
            finalizer_bytes: parts.finalizer_bytes,
            plan_bytes: parts.plan_bytes,
            projection: parts.projection,
            post_filter: parts.post_filter,
            post_order: parts.post_order,
            projection_nodes: parts.projection_nodes,
            input_nodes: parts.input_nodes,
            input_checks: parts.input_checks,
            input_columns: parts.input_columns,
            keys: parts.keys,
            variable_columns: parts.variable_columns,
            converter: parts.converter,
            groups: Vec::new(),
            dirty: dirty::DirtyGroups::empty(parts.reservation.new_empty()),
            sequential: parts.sequential,
            global_records: parts.global_records,
            container_fee: None,
            index: HashMap::with_hasher(RandomState::new()),
            reservation: parts.reservation,
            #[cfg(test)]
            keyed_output_batches: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            changelog_output_reservations: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            keyed_output_rows: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            finalized_groups: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            #[cfg(test)]
            partial_groups: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            #[cfg(test)]
            historical_key_lookups: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            #[cfg(test)]
            encoded_rows: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        }
    }

    pub(super) fn requires_ordered_last_proof(&self) -> bool {
        self.ordered_last
    }

    pub(in crate::operator::sql) fn set_compact_budget(
        &mut self,
        budget: Option<crate::StateBudget>,
        name: &str,
    ) -> Result<()> {
        Self::check_group_budget(self.group_count(), budget, name)?;
        self.compact_budget = budget;
        Ok(())
    }

    pub(in crate::operator::sql) fn check_group_budget(
        count: usize,
        budget: Option<crate::StateBudget>,
        name: &str,
    ) -> Result<()> {
        if budget.is_some_and(|budget| count as u64 > budget.max_rows()) {
            return Err(df_error(name, "SQL compact state group budget exceeded"));
        }
        Ok(())
    }

    pub(super) fn requires_grouped_float_proof(&self) -> bool {
        self.sequential.is_some()
    }

    pub(super) fn eager_input_checks(&self) -> &[Arc<dyn PhysicalExpr>] {
        &self.input_checks
    }

    pub(super) fn requires_global_record_proof(&self) -> bool {
        self.global_records.is_some()
    }

    pub(in crate::operator::sql) fn requires_global_coalescer(&self) -> bool {
        self.global_records
            .as_ref()
            .is_some_and(global_record::Proof::uses_coalescing)
    }

    fn native_policy(&self) -> &'static str {
        if self.ordered_last {
            "ordered_last_grouped_v1"
        } else if self.requires_global_record_proof() {
            "global-record-float-v1"
        } else if self.requires_grouped_float_proof() {
            "sequential-grouped-float-v1"
        } else {
            "exact-numeric-v1"
        }
    }

    pub(in crate::operator::sql) fn checkpoint_policy(&self) -> grouped_float::Policy {
        if self.ordered_last {
            return grouped_float::Policy::OrderedLastGroupedV1;
        }
        if let Some(global) = &self.global_records {
            return grouped_float::Policy::GlobalRecordFloatV1(global.policy.clone());
        }
        self.sequential
            .as_ref()
            .map_or(grouped_float::Policy::ExactNumericV1, |proof| {
                grouped_float::Policy::SequentialGroupedFloatV1(proof.policy.clone())
            })
    }

    pub(in crate::operator::sql) fn restore_grouped_proof(
        &mut self,
        policy: &grouped_float::Policy,
        groups: usize,
        rows: u64,
        name: &str,
    ) -> Result<()> {
        policy.validate(&self.checkpoint_policy(), rows, name)?;
        self.ensure_grouped_proof_empty(name)?;
        self.restore_sequential_proof(policy, groups, name)
    }

    fn ensure_grouped_proof_empty(&self, name: &str) -> Result<()> {
        if !self.groups.is_empty()
            || !self.index.is_empty()
            || self
                .keyed_sum
                .as_ref()
                .is_some_and(|keyed| !keyed.is_empty())
            || self
                .keyed_state
                .as_ref()
                .is_some_and(|keyed| !keyed.is_empty())
        {
            return Err(df_error(name, "restored proof requires an empty candidate"));
        }
        Ok(())
    }

    fn restore_sequential_proof(
        &mut self,
        policy: &grouped_float::Policy,
        groups: usize,
        name: &str,
    ) -> Result<()> {
        let grouped_float::Policy::SequentialGroupedFloatV1(policy) = policy else {
            return Ok(());
        };
        let layout = grouped_float::group_layout(&self.keys).expect("certified grouped key");
        let rows =
            usize::try_from(policy.max_record_rows).map_err(|error| df_error(name, error))?;
        self.sequential = Some(grouped_float::Proof::new(
            self.scratch.new_empty(),
            policy.config,
            groups,
            rows,
            layout,
            &self.aggregates,
            name,
        )?);
        Ok(())
    }

    fn prepare_grouped_proof(
        &self,
        records: &[RecordBatch],
        name: &str,
    ) -> Result<Option<grouped_float::Proof>> {
        self.sequential
            .as_ref()
            .map(|previous| {
                let previous_rows = usize::try_from(previous.policy.max_record_rows)
                    .map_err(|error| df_error(name, error))?;
                let rows = records
                    .iter()
                    .map(RecordBatch::num_rows)
                    .fold(previous_rows, usize::max);
                let layout =
                    grouped_float::group_layout(&self.keys).expect("certified grouped key");
                grouped_float::Proof::new(
                    self.scratch.new_empty(),
                    previous.policy.config,
                    self.group_count(),
                    rows,
                    layout,
                    &self.aggregates,
                    name,
                )
            })
            .transpose()
    }

    fn candidate(
        &self,
        previous: Option<&Group>,
        key: &[u8],
        record: Option<(&[ArrayRef], usize)>,
        name: &str,
    ) -> Result<Candidate> {
        let reservation = self.reservation.new_empty();
        let bytes = checked_bytes(
            self.aggregate_bytes,
            [
                (key.len(), 4),
                (self.keys.len(), size_of::<ScalarValue>()),
                (1, size_of::<Group>()),
                (1, size_of::<Candidate>()),
                (4, size_of::<(usize, Candidate)>()),
                (4, size_of::<(Arc<[u8]>, usize)>()),
                (1, size_of::<(usize, Group)>()),
                (8, size_of::<usize>()),
            ],
            name,
        )?;
        reservation
            .try_grow(bytes)
            .map_err(|error| df_error(name, error))?;
        let variable = variable_extrema::Bounds::new(
            &self.variable_extrema,
            previous,
            bytes,
            &reservation,
            name,
        )?;
        let (key, values) = if let Some(previous) = previous {
            (previous.key.clone(), previous.values.clone())
        } else {
            let values = self
                .keys
                .iter()
                .enumerate()
                .map(|(index, _)| {
                    let (record, row) = record.expect("grouped candidate has a row");
                    ScalarValue::try_from_array(&record[index], row)
                        .map_err(|error| df_error(name, error))
                })
                .collect::<Result<Vec<_>>>()?;
            (Arc::from(key), Arc::from(values))
        };
        let accumulators = self.candidate_accumulators(previous, name)?;
        Ok(Candidate {
            group: Group {
                key,
                values,
                aggregates: self.candidate_values(previous),
                reservation,
            },
            accumulators,
            variable,
        })
    }

    pub(super) const fn inline_integer_sum(&self) -> bool {
        self.keyed_sum.is_some()
    }

    fn candidate_values(&self, previous: Option<&Group>) -> GroupAggregates {
        let states = self
            .aggregates
            .iter()
            .enumerate()
            .map(|(index, expression)| {
                previous
                    .filter(|_| self.needs_owned_history(expression))
                    .map_or_else(Vec::new, |previous| {
                        previous.aggregates.state(index).to_vec()
                    })
            })
            .collect();
        GroupAggregates {
            states,
            results: vec![ScalarValue::Null; self.aggregates.len()],
        }
    }

    fn needs_owned_history(&self, expr: &AggregateFunctionExpr) -> bool {
        self.ordered_last
            || self.global_records.is_some()
            || (self.sequential.is_some() && grouped_float::selected(expr))
    }

    fn uses_grouped_accumulator(&self, expr: &AggregateFunctionExpr) -> bool {
        self.needs_owned_history(expr) || (!self.keys.is_empty() && grouped_sum::integer_sum(expr))
    }

    fn candidate_accumulators(
        &self,
        previous: Option<&Group>,
        name: &str,
    ) -> Result<Vec<Option<Box<dyn Accumulator>>>> {
        self.aggregates
            .iter()
            .enumerate()
            .map(|(index, expr)| {
                if self.uses_grouped_accumulator(expr) {
                    return Ok(None);
                }
                let mut accumulator = expr
                    .create_accumulator()
                    .map_err(|error| df_error(name, error))?;
                if let Some(previous) = previous {
                    let arrays = previous
                        .aggregates
                        .state(index)
                        .iter()
                        .map(ScalarValue::to_array)
                        .collect::<datafusion::error::Result<Vec<_>>>()
                        .map_err(|error| df_error(name, error))?;
                    accumulator
                        .merge_batch(&arrays)
                        .map_err(|error| df_error(name, error))?;
                }
                Ok(Some(accumulator))
            })
            .collect::<Result<Vec<_>>>()
    }

    pub(super) fn set_output_mode(&mut self, mode: SqlAggregateOutputMode) -> Result<()> {
        if mode == SqlAggregateOutputMode::Changelog {
            if self.post_order.is_some() {
                return Err(changelog_error(
                    "changelog does not support outer ORDER BY or LIMIT",
                ));
            }
            if self
                .output_schema
                .fields()
                .iter()
                .any(|field| field.name() == "_cf_op")
            {
                return Err(changelog_error("changelog reserves the _cf_op field name"));
            }
            if !self.projects_group_keys {
                return Err(changelog_error(
                    "every GROUP BY expression must appear exactly once in the projection",
                ));
            }
        }
        self.changelog_aggregate_slots = if mode == SqlAggregateOutputMode::Changelog {
            self.direct_changelog_aggregate_slots()
        } else {
            None
        };
        self.output_mode = mode;
        Ok(())
    }

    fn direct_changelog_aggregate_slots(&self) -> Option<Vec<usize>> {
        if self.keyed_state.is_none()
            || self.keys.is_empty()
            || self.post_filter.is_some()
            || self.post_order.is_some()
            || !self
                .aggregates
                .iter()
                .all(|aggregate| aggregate.field().data_type().is_numeric())
        {
            return None;
        }
        let mut slots = Vec::new();
        for expression in &self.projection {
            let column = expression.downcast_ref::<Column>()?;
            if let Some(slot) = column.index().checked_sub(self.keys.len()) {
                slots.push(slot);
            }
        }
        Some(slots)
    }

    pub async fn update(
        &mut self,
        batch: &Batch,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<Transaction> {
        self.update_with_input_owner(batch, None, context, name)
            .await
    }

    pub(super) async fn update_with_input_owner(
        &mut self,
        batch: &Batch,
        mut input_owner: Option<Arc<MemoryReservation>>,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<Transaction> {
        let table = batch.table_payload()?;
        self.validate_input_schema(batch.num_rows(), table.schema())?;
        if self.keyed_sum.is_some() {
            return self.update_keyed_sum(batch, context, name).await;
        }
        let baseline = if self.output_mode == SqlAggregateOutputMode::Changelog
            && self.changelog_aggregate_slots.is_none()
        {
            Some(self.visible_group_rows_current(context, name)?)
        } else {
            None
        };
        let mut transaction = if self.keyed_state.is_some() {
            self.update_keyed_aggregates(batch, input_owner, context, name)
                .await?
        } else {
            let proof = self.prepare_grouped_proof(table.batches(), name)?;
            let (reservation, workspace, mut candidates) =
                self.input_candidates(batch.num_rows(), name)?;
            candidates.proof = proof;
            let (rows_processed, coalesced) = self
                .update_candidate_records(
                    table.batches(),
                    (batch.num_rows(), &mut input_owner),
                    &mut candidates,
                    (&reservation, workspace),
                    context,
                    name,
                )
                .await?;
            self.finish_transaction(
                candidates,
                reservation,
                coalesced,
                context,
                name,
                (batch.num_rows() != 0, rows_processed),
            )
            .await?
        };
        if let Some(baseline) = baseline {
            let updated = self.visible_group_rows_transaction(&transaction, context, name)?;
            let mut changes = Vec::new();
            let mut old = baseline.into_iter();
            let mut new = updated.into_iter();
            for _ in 0..old.len().max(new.len()) {
                push_visible_changes(&mut changes, old.next().flatten(), new.next().flatten());
            }
            transaction.records = self.changelog_records(changes, name)?;
        }
        Ok(transaction)
    }

    async fn update_candidate_records(
        &self,
        records: &[RecordBatch],
        input: (usize, &mut Option<Arc<MemoryReservation>>),
        candidates: &mut InputCandidates,
        workspace: (&MemoryReservation, usize),
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<(usize, Option<Arc<global_record::coalescer::State>>)> {
        if self.global_records.is_some() {
            let coalesced = self
                .update_global_records(
                    records,
                    input.1.take(),
                    candidates.groups.get_mut(&0).expect("global candidate"),
                    context,
                    name,
                )
                .await?;
            Ok((input.0, coalesced))
        } else {
            let rows = self
                .update_records(records, candidates, workspace, context, name)
                .await?;
            Ok((rows, None))
        }
    }

    async fn update_global_keyed(
        &self,
        transaction: &mut keyed_state::Transaction,
        records: &[RecordBatch],
        input_owner: Option<Arc<MemoryReservation>>,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<(usize, Option<Arc<global_record::coalescer::State>>)> {
        let global = self.global_records.as_ref().expect("global record proof");
        transaction.touch_global()?;
        let previous = transaction.global_states();
        let (states, coalesced) = if records.iter().all(|record| record.num_rows() == 0) {
            let states = if previous.iter().any(|state| !state.is_empty()) {
                previous.clone()
            } else {
                self.aggregates
                    .iter()
                    .map(|expression| {
                        let mut accumulator = expression
                            .create_accumulator()
                            .map_err(|error| df_error(name, error))?;
                        accumulator.state().map_err(|error| df_error(name, error))
                    })
                    .collect::<Result<Vec<_>>>()?
            };
            (states, None)
        } else {
            let values = global
                .update(
                    (records, input_owner),
                    (
                        &self.aggregates,
                        &self.aggregate_filters,
                        &previous,
                        self.predicate.as_ref(),
                        &self.input_checks,
                    ),
                    self.scratch.new_empty(),
                    context,
                    name,
                )
                .await?;
            (values.values, values.coalesced)
        };
        for (index, state) in states.into_iter().enumerate() {
            let result = global.result(index, &state, name)?;
            transaction.set_global(index, state, result)?;
        }
        Ok((records.iter().map(RecordBatch::num_rows).sum(), coalesced))
    }

    async fn update_grouped_keyed(
        &self,
        transaction: &mut keyed_state::Transaction,
        records: &[RecordBatch],
        proof: &mut Option<grouped_float::Proof>,
        workspace: (&MemoryReservation, usize),
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<usize> {
        self.init_keyed_grouping(transaction, name)?;
        let rows = self.update_keyed_aggregate_records(
            records,
            transaction,
            proof,
            workspace,
            context,
            name,
        )?;
        self.finish_grouped_keyed(transaction, rows, context, name)
            .await?;
        Ok(rows)
    }

    fn init_keyed_grouping(
        &self,
        transaction: &mut keyed_state::Transaction,
        name: &str,
    ) -> Result<()> {
        if self.keys.is_empty() {
            transaction.init_global(&self.aggregates, name)
        } else {
            transaction.init_partial(
                &self.aggregates,
                self.ordered_last,
                self.sequential.is_some(),
                self.reservation.new_empty(),
                name,
            )
        }
    }

    async fn finish_grouped_keyed(
        &self,
        transaction: &mut keyed_state::Transaction,
        rows: usize,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<()> {
        if rows != 0 || !self.ordered_last {
            transaction
                .finish(
                    &self.aggregates,
                    &mut || context.check_cancelled(),
                    name,
                    &mut || {
                        #[cfg(test)]
                        self.finalized_groups
                            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    },
                )
                .await?;
        }
        Ok(())
    }

    async fn update_keyed_aggregates(
        &self,
        batch: &Batch,
        mut input_owner: Option<Arc<MemoryReservation>>,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<Transaction> {
        let keyed = self.keyed_state.as_ref().expect("keyed aggregate plan");
        let table = batch.table_payload()?;
        let (reservation, workspace) = self.input_workspace(batch.num_rows(), name)?;
        let mut proof = self.prepare_grouped_proof(table.batches(), name)?;
        let mut transaction = keyed.begin(self.compact_budget)?;
        let (rows, coalesced) = self
            .update_keyed_transaction(
                &mut transaction,
                table.batches(),
                (&mut input_owner, (&reservation, workspace)),
                &mut proof,
                context,
                name,
            )
            .await?;
        #[cfg(not(test))]
        let _ = rows;
        let finalizer_reservation = self.reservation.new_empty();
        ensure_reservation(&finalizer_reservation, self.finalizer_bytes, name)?;
        let prepared = if let Some(slots) = self.changelog_aggregate_slots.as_deref() {
            self.prepare_grouped_changes(&mut transaction, slots, &reservation, context, name)
        } else {
            self.prepare_keyed_records(&transaction, &reservation, context, name)
        };
        let PreparedKeyedOutput {
            records,
            checkpointing,
            dirty,
        } = self
            .prepare_keyed_output(prepared, &reservation, context, name)
            .await?;
        Ok(Transaction {
            keyed_sum: None,
            keyed_state: Some(transaction),
            container: None,
            dirty,
            records,
            #[cfg(test)]
            rows,
            groups: Vec::new(),
            track_updates: batch.num_rows() != 0,
            checkpointing,
            new_groups: Vec::new(),
            _finalizer_reservation: Some(finalizer_reservation),
            _reservation: reservation,
            proof,
            coalesced,
        })
    }

    async fn update_keyed_transaction(
        &self,
        transaction: &mut keyed_state::Transaction,
        records: &[RecordBatch],
        input: (
            &mut Option<Arc<MemoryReservation>>,
            (&MemoryReservation, usize),
        ),
        proof: &mut Option<grouped_float::Proof>,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<(usize, Option<Arc<global_record::coalescer::State>>)> {
        if self.global_records.is_some() {
            self.update_global_keyed(transaction, records, input.0.take(), context, name)
                .await
        } else {
            let rows = self
                .update_grouped_keyed(transaction, records, proof, input.1, context, name)
                .await?;
            Ok((rows, None))
        }
    }

    fn update_keyed_aggregate_records(
        &self,
        records: &[RecordBatch],
        transaction: &mut keyed_state::Transaction,
        proof: &mut Option<grouped_float::Proof>,
        workspace: (&MemoryReservation, usize),
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<usize> {
        let mut processed = 0;
        #[cfg(test)]
        let mut previous_touched = 0;
        context.check_cancelled()?;
        for record in records {
            for offset in (0..record.num_rows()).step_by(MORSEL_ROWS) {
                context.check_cancelled()?;
                let chunk = record.slice(offset, MORSEL_ROWS.min(record.num_rows() - offset));
                self.update_keyed_aggregate_chunk(
                    &chunk,
                    transaction,
                    workspace.0,
                    workspace.1,
                    context,
                    name,
                )?;
                #[cfg(test)]
                {
                    let touched = transaction.affected_count();
                    self.historical_key_lookups.fetch_add(
                        touched - previous_touched,
                        std::sync::atomic::Ordering::SeqCst,
                    );
                    previous_touched = touched;
                    self.partial_groups.fetch_max(
                        transaction.partial_count(),
                        std::sync::atomic::Ordering::SeqCst,
                    );
                }
                if let Some(proof) = proof.as_ref() {
                    let count = self
                        .keyed_state
                        .as_ref()
                        .expect("keyed aggregate plan")
                        .len();
                    let (_, width) =
                        grouped_float::group_layout(&self.keys).expect("certified grouped key");
                    proof.grow(count, width, &self.aggregates, name)?;
                }
                processed += chunk.num_rows();
            }
        }
        #[cfg(test)]
        self.encoded_rows.fetch_add(
            transaction.partial_count(),
            std::sync::atomic::Ordering::SeqCst,
        );
        Ok(processed)
    }

    fn update_keyed_aggregate_chunk(
        &self,
        chunk: &RecordBatch,
        transaction: &mut keyed_state::Transaction,
        reservation: &MemoryReservation,
        workspace: usize,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<()> {
        self.reserve_chunk(chunk, reservation, workspace, name)?;
        let selection = self
            .predicate
            .as_ref()
            .map(|predicate| predicate.evaluate(chunk, name))
            .transpose()?;
        let filtered = self.selected_chunk(chunk, selection.as_ref(), name)?;
        let (chunk, selection) = filtered
            .as_ref()
            .map_or((chunk, selection.as_ref()), |filtered| (filtered, None));
        if chunk.num_rows() == 0 {
            return Ok(());
        }
        let input = self.chunk_input(chunk, name)?;
        self.apply_keyed_aggregate_chunk(chunk, &input, selection, transaction, context, name)
    }

    fn apply_keyed_aggregate_chunk(
        &self,
        chunk: &RecordBatch,
        input: &ChunkInput,
        selection: Option<&BooleanArray>,
        transaction: &mut keyed_state::Transaction,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<()> {
        let filters = input.filters.iter().map(Option::as_ref).collect::<Vec<_>>();
        let combined = predicate::combine(selection, &filters, self.aggregates.len(), name)?;
        let filters = if selection.is_some() {
            combined.iter().map(Option::as_ref).collect::<Vec<_>>()
        } else {
            filters
        };
        transaction.apply_chunk(
            &input.keys,
            keyed_state::AggregateChunk::new(
                chunk.num_rows(),
                &input.arguments,
                &filters,
                selection,
                &self.variable_extrema,
            ),
            &mut || context.check_cancelled(),
            name,
        )
    }

    async fn update_keyed_sum(
        &self,
        batch: &Batch,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<Transaction> {
        let keyed = self.keyed_sum.as_ref().expect("keyed SUM plan");
        let (reservation, workspace) = self.input_workspace(batch.num_rows(), name)?;
        let mut transaction = keyed.begin(self.compact_budget)?;
        let rows = self
            .update_keyed_records(
                batch.table_payload()?.batches(),
                &mut transaction,
                (&reservation, workspace),
                context,
                name,
            )
            .await?;
        #[cfg(not(test))]
        let _ = rows;
        let prepared = match self.output_mode {
            SqlAggregateOutputMode::Snapshot => {
                self.prepare_keyed_records(&transaction, &reservation, context, name)
            }
            SqlAggregateOutputMode::Changelog => {
                self.prepare_sum_changes(&mut transaction, &reservation, context, name)
            }
        };
        let PreparedKeyedOutput {
            records,
            checkpointing,
            dirty,
        } = self
            .prepare_keyed_output(prepared, &reservation, context, name)
            .await?;
        Ok(Transaction {
            keyed_sum: Some(transaction),
            keyed_state: None,
            container: None,
            dirty,
            records,
            #[cfg(test)]
            rows,
            groups: Vec::new(),
            track_updates: batch.num_rows() != 0,
            checkpointing,
            new_groups: Vec::new(),
            _finalizer_reservation: None,
            _reservation: reservation,
            proof: None,
            coalesced: None,
        })
    }

    fn keyed_chunk_workspace(
        &self,
        rows: usize,
        context: &StreamOperatorContext<'_>,
        workspace: usize,
        name: &str,
    ) -> Result<(usize, Option<MemoryReservation>)> {
        let parallel_min = self
            .keyed_sum
            .as_ref()
            .map_or(usize::MAX, keyed_sum::KeyedSum::parallel_min_rows);
        if rows < parallel_min
            || self.predicate.is_some()
            || !self.variable_columns.is_empty()
            || context.job().morsel_owner().is_none()
            || context.job().morsel_worker_count() < 2
        {
            return Ok((MORSEL_ROWS, None));
        }
        // The group IDs and evaluated arguments outlive each routing slice.
        // Keep the extra credit only while processing this record.
        let rows = rows.min(SUM_PARALLEL_CHUNK_ROWS);
        let needed = self.input_workspace_charge(rows, name)?;
        let extra = self.scratch.new_empty();
        if extra.try_grow(needed.saturating_sub(workspace)).is_err() {
            return Ok((MORSEL_ROWS, None));
        }
        Ok((rows, Some(extra)))
    }

    async fn update_keyed_records(
        &self,
        records: &[RecordBatch],
        transaction: &mut keyed_sum::Transaction,
        workspace: (&MemoryReservation, usize),
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<usize> {
        let mut processed = 0;
        context.check_cancelled()?;
        for record in records {
            let (chunk_rows, _extra) =
                self.keyed_chunk_workspace(record.num_rows(), context, workspace.1, name)?;
            for offset in (0..record.num_rows()).step_by(chunk_rows) {
                context.check_cancelled()?;
                let chunk = record.slice(offset, chunk_rows.min(record.num_rows() - offset));
                self.update_keyed_chunk(
                    &chunk,
                    transaction,
                    workspace.0,
                    workspace.1,
                    context,
                    name,
                )
                .await?;
                processed += chunk.num_rows();
            }
        }
        Ok(processed)
    }

    async fn update_keyed_chunk(
        &self,
        chunk: &RecordBatch,
        transaction: &mut keyed_sum::Transaction,
        reservation: &MemoryReservation,
        workspace: usize,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<()> {
        self.reserve_chunk(chunk, reservation, workspace, name)?;
        let selection = self
            .predicate
            .as_ref()
            .map(|predicate| predicate.evaluate(chunk, name))
            .transpose()?;
        let filtered = self.selected_chunk(chunk, selection.as_ref(), name)?;
        let (chunk, selection) = filtered
            .as_ref()
            .map_or((chunk, selection.as_ref()), |filtered| (filtered, None));
        if chunk.num_rows() == 0 {
            return Ok(());
        }
        let input = self.chunk_input(chunk, name)?;
        transaction
            .apply_managed(
                &input.keys,
                &input.arguments[0][0],
                selection,
                input.filters.first().and_then(Option::as_ref),
                context,
            )
            .await
    }

    fn prepare_sum_changes(
        &self,
        transaction: &mut keyed_sum::Transaction,
        reservation: &MemoryReservation,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<PreparedKeyedRecords> {
        let width = self.keyed_output_charge(0, 1, name)?;
        let charge = |total, key_bytes, versions| {
            // Include key buffers, projected columns and any final concatenation.
            let row_bytes = checked_bytes(width, [(key_bytes, 3)], name)?;
            checked_bytes(total, [(row_bytes, versions)], name)
        };
        let reserve = |bytes| {
            let total = checked_bytes(reservation.size(), [(1, bytes)], name)?;
            #[cfg(test)]
            self.changelog_output_reservations
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            reservation
                .try_resize(total)
                .map_err(|error| df_error(name, error))
        };
        if self.projects_sum_columns() {
            let (aggregate, operations) = transaction.change_record(
                &self.aggregate_schema,
                || context.check_cancelled(),
                charge,
                reserve,
            )?;
            context.check_cancelled()?;
            let record = self.project_change_record(&aggregate, operations, name)?;
            return Ok((vec![record], transaction.group_count()));
        }
        let mut changes = Vec::new();
        let visible = |record: &RecordBatch| {
            visible_record_row(&self.keyed_output_record(record, name)?, name)
        };
        transaction.visit_changes(
            &self.aggregate_schema,
            || context.check_cancelled(),
            |key_bytes, versions| reserve(charge(0, key_bytes, versions)?),
            |previous, current| {
                let old = previous.as_ref().map(visible).transpose()?.flatten();
                push_visible_changes(&mut changes, old, visible(&current)?);
                Ok(())
            },
        )?;
        Ok((
            self.changelog_records(changes, name)?,
            transaction.group_count(),
        ))
    }

    fn prepare_grouped_changes(
        &self,
        transaction: &mut keyed_state::Transaction,
        slots: &[usize],
        reservation: &MemoryReservation,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<PreparedKeyedRecords> {
        let width = self.keyed_output_charge(0, 1, name)?;
        let (aggregate, operations) = transaction.change_record(
            &self.aggregate_schema,
            slots,
            || context.check_cancelled(),
            |total, key_bytes, versions| {
                let row_bytes = checked_bytes(width, [(key_bytes, 3)], name)?;
                checked_bytes(total, [(row_bytes, versions)], name)
            },
            |bytes| {
                let total = checked_bytes(reservation.size(), [(1, bytes)], name)?;
                reservation
                    .try_resize(total)
                    .map_err(|error| df_error(name, error))
            },
        )?;
        let record = self.project_change_record(&aggregate, operations, name)?;
        Ok((vec![record], transaction.group_count()))
    }

    fn project_change_record(
        &self,
        aggregate: &RecordBatch,
        operations: ArrayRef,
        name: &str,
    ) -> Result<RecordBatch> {
        let mut columns = self
            .keyed_output_record(aggregate, name)?
            .columns()
            .to_vec();
        columns.push(operations);
        RecordBatch::try_new(self.changelog_schema(), columns)
            .map_err(|error| df_error(name, error))
    }

    /// A changed sum is always visible when a direct output column retains its value.
    fn projects_sum_columns(&self) -> bool {
        if self.post_filter.is_some() || self.post_order.is_some() {
            return false;
        }
        let mut includes_sum = false;
        for expression in &self.projection {
            let Some(column) = expression.downcast_ref::<Column>() else {
                return false;
            };
            includes_sum |= column.index() == self.keys.len();
        }
        includes_sum
    }

    fn prepare_keyed_records<T: SnapshotTransaction>(
        &self,
        transaction: &T,
        reservation: &MemoryReservation,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<PreparedKeyedRecords> {
        let output_charge = self.keyed_sum_output_charge(transaction, name)?;
        reservation
            .try_grow(output_charge)
            .map_err(|error| df_error(name, error))?;
        let mut check = || context.check_cancelled();
        self.snapshot_keys.begin();
        let records = self.keyed_snapshot_records(transaction, &mut check, name)?;
        let groups = transaction.group_count();
        Ok((records, groups))
    }

    async fn prepare_keyed_output(
        &self,
        prepared: Result<PreparedKeyedRecords>,
        reservation: &MemoryReservation,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<PreparedKeyedOutput> {
        let (records, groups) = prepared?;
        let records = self
            .apply_output_order(records, reservation, context, name)
            .await?;
        let checkpointing = context.job().checkpointing();
        let dirty = if checkpointing {
            self.dirty.prepare(groups, name)?
        } else {
            None
        };
        Ok(PreparedKeyedOutput {
            records,
            checkpointing,
            dirty,
        })
    }

    fn keyed_sum_output_charge<T: SnapshotTransaction>(
        &self,
        transaction: &T,
        name: &str,
    ) -> Result<usize> {
        self.keyed_output_charge(transaction.charge()?, transaction.group_count(), name)
    }

    fn keyed_output_charge(&self, key_bytes: usize, rows: usize, name: &str) -> Result<usize> {
        let width = checked_bytes(
            0,
            [(self.aggregates.len(), 128), (self.projection_nodes, 128)],
            name,
        )?;
        checked_bytes(key_bytes, [(rows, width)], name)
    }

    fn keyed_snapshot_records<T: SnapshotTransaction>(
        &self,
        transaction: &T,
        check: &mut dyn FnMut() -> Result<()>,
        name: &str,
    ) -> Result<Vec<RecordBatch>> {
        let count = transaction.group_count();
        if count == 0 {
            let aggregate = transaction.record(0, 0, self.aggregate_schema.clone(), check)?;
            return Ok(vec![self.keyed_output_record(&aggregate, name)?]);
        }
        let dirty = transaction.dirty_chunks();
        let schema = self.keyed_snapshot_schema();
        let mut records = Vec::with_capacity(count.div_ceil(CHUNK_ROWS));
        for start in (0..count).step_by(CHUNK_ROWS) {
            check()?;
            records.push(self.keyed_snapshot_chunk(
                transaction,
                start,
                &dirty,
                &schema,
                check,
                name,
            )?);
        }
        Ok(records)
    }

    fn keyed_snapshot_chunk<T: SnapshotTransaction>(
        &self,
        transaction: &T,
        start: usize,
        dirty: &std::collections::BTreeSet<usize>,
        schema: &SchemaRef,
        check: &mut dyn FnMut() -> Result<()>,
        name: &str,
    ) -> Result<RecordBatch> {
        let chunk = start / CHUNK_ROWS;
        let first_key = transaction.first_key(start)?;
        if !dirty.contains(&chunk)
            && let Some(columns) = self.snapshot_keys.get_clean(chunk, &first_key)
        {
            return RecordBatch::try_new(schema.clone(), columns.to_vec())
                .map_err(|error| df_error(name, error));
        }
        let end = transaction.group_count().min(start + CHUNK_ROWS);
        let aggregate = transaction.record(start, end, self.aggregate_schema.clone(), check)?;
        let record = self.keyed_output_record(&aggregate, name)?;
        let columns = Arc::<[ArrayRef]>::from(record.columns().to_vec());
        self.snapshot_keys
            .stage(chunk, record.num_rows(), first_key, columns);
        Ok(record)
    }

    fn keyed_snapshot_schema(&self) -> SchemaRef {
        if self
            .post_order
            .as_ref()
            .is_some_and(output_order::OutputOrder::project_after_limit)
        {
            self.aggregate_schema.clone()
        } else {
            self.output_schema.clone()
        }
    }

    fn keyed_output_record(&self, aggregate: &RecordBatch, name: &str) -> Result<RecordBatch> {
        #[cfg(test)]
        self.keyed_output_batches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        #[cfg(test)]
        self.keyed_output_rows
            .fetch_add(aggregate.num_rows(), std::sync::atomic::Ordering::Relaxed);
        let aggregate = self.apply_having(aggregate.clone(), name)?;
        if self
            .post_order
            .as_ref()
            .is_some_and(output_order::OutputOrder::project_after_limit)
        {
            return Ok(aggregate);
        }
        self.project_output(&aggregate, name)
    }

    async fn finish_transaction(
        &mut self,
        mut candidates: InputCandidates,
        reservation: MemoryReservation,
        coalesced: Option<Arc<global_record::coalescer::State>>,
        context: &StreamOperatorContext<'_>,
        name: &str,
        input: (bool, usize),
    ) -> Result<Transaction> {
        self.finish_candidates(&mut candidates, context, name)
            .await?;
        let proof = candidates.proof.take();
        let (records, groups, new_groups, container) = self
            .prepare_transaction(candidates, &reservation, context, name)
            .await?;
        let checkpointing = context.job().checkpointing();
        let dirty = if checkpointing {
            self.dirty
                .prepare(self.groups.len() + new_groups.len(), name)?
        } else {
            None
        };
        Ok(Transaction {
            keyed_sum: None,
            keyed_state: None,
            records,
            track_updates: input.0,
            checkpointing,
            dirty,
            #[cfg(test)]
            rows: input.1,
            groups,
            new_groups,
            _finalizer_reservation: None,
            _reservation: reservation,
            proof,
            container,
            coalesced,
        })
    }

    async fn update_global_records(
        &self,
        records: &[RecordBatch],
        input_owner: Option<Arc<MemoryReservation>>,
        candidate: &mut Candidate,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<Option<Arc<global_record::coalescer::State>>> {
        let global = self.global_records.as_ref().expect("global record proof");
        let values = global
            .update(
                (records, input_owner),
                (
                    &self.aggregates,
                    &self.aggregate_filters,
                    candidate.group.aggregates.generic_states(),
                    self.predicate.as_ref(),
                    &self.input_checks,
                ),
                self.scratch.new_empty(),
                context,
                name,
            )
            .await?;
        let coalesced = values.coalesced;
        for (index, state) in values.values.into_iter().enumerate() {
            let result = global.result(index, &state, name)?;
            candidate.group.aggregates.replace(index, state, result);
        }
        Ok(coalesced)
    }

    async fn prepare_transaction(
        &mut self,
        candidates: InputCandidates,
        reservation: &MemoryReservation,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<PreparedTransaction> {
        self.snapshot_keys.begin();
        let count = self.output_count(&candidates, name)?;
        let records = self
            .output_records(count, &candidates.groups, reservation, context, name)
            .await?;
        let new_count = count - self.groups.len();
        let grow =
            new_count != 0 && (count > self.groups.capacity() || count > self.index.capacity());
        let container = grow
            .then(|| self.prepare_container(&candidates.groups, count, name))
            .transpose()?;
        let (groups, new_groups) = self
            .prepare_groups(candidates.groups, new_count, context)
            .await?;
        Ok((records, groups, new_groups, container))
    }

    fn validate_input_schema(&self, rows: usize, schema: &SchemaRef) -> Result<()> {
        if rows != 0 && schema != &self.schema {
            return Err(CalcFlowError::InvalidArgument {
                field: "batches".into(),
                message: "schemas must match".into(),
            });
        }
        Ok(())
    }

    fn requires_explicit_grouping(&self) -> bool {
        self.ordered_last || self.sequential.is_some() || self.compact_budget.is_some()
    }

    fn input_candidates(
        &self,
        rows: usize,
        name: &str,
    ) -> Result<(MemoryReservation, usize, InputCandidates)> {
        let (reservation, workspace) = self.input_workspace(rows, name)?;
        let partial = self.partial_groups(name)?;
        let native = if self.requires_explicit_grouping() {
            None
        } else {
            self.native_keys(rows, name)?
        };
        let mut candidates = InputCandidates {
            groups: HashMap::with_hasher(RandomState::new()),
            touched: HashMap::with_hasher(RandomState::new()),
            new_count: 0,
            native,
            partial,
            proof: None,
        };
        if self.keys.is_empty() {
            candidates
                .groups
                .insert(0, self.candidate(self.groups.first(), &[], None, name)?);
        }
        Ok((reservation, workspace, candidates))
    }

    fn partial_groups(&self, name: &str) -> Result<Option<PartialGroups>> {
        if self.keys.is_empty() {
            return Ok(None);
        }
        let mut partial = PartialGroups::new(&self.aggregates, self.reservation.new_empty(), name)?;
        if self.ordered_last {
            partial.sequential = vec![true; self.aggregates.len()];
        } else if self.sequential.is_some() {
            partial.sequential = self
                .aggregates
                .iter()
                .map(|expression| grouped_float::selected(expression))
                .collect();
        }
        Ok(Some(partial))
    }

    fn input_workspace(&self, rows: usize, name: &str) -> Result<(MemoryReservation, usize)> {
        let rows = if self.global_records.is_some() {
            0
        } else {
            rows
        };
        let reservation = self.scratch.new_empty();
        let workspace = self.input_workspace_charge(rows.min(CHUNK_ROWS), name)?;
        reservation
            .try_grow(workspace)
            .map_err(|error| df_error(name, error))?;
        Ok((reservation, workspace))
    }

    fn input_workspace_charge(&self, rows: usize, name: &str) -> Result<usize> {
        let width = checked_bytes(
            if self.keys.is_empty() { 0 } else { 128 },
            [
                (self.aggregates.len(), 32),
                (self.keys.len(), 24),
                (self.input_nodes.saturating_sub(self.aggregates.len()), 64),
            ],
            name,
        )?;
        let workspace = checked_bytes(
            4096,
            [
                (self.finalizer_bytes, 1),
                (rows, width),
                (self.schema.fields().len(), 256),
            ],
            name,
        )?;
        match &self.predicate {
            Some(predicate) => checked_bytes(
                workspace,
                [(predicate.workspace(rows, self.aggregates.len(), name)?, 1)],
                name,
            ),
            None => Ok(workspace),
        }
    }

    async fn update_records(
        &self,
        records: &[RecordBatch],
        candidates: &mut InputCandidates,
        workspace: (&MemoryReservation, usize),
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<usize> {
        #[cfg(test)]
        let mut rows = 0;
        #[cfg(not(test))]
        let rows = 0;
        for record in records {
            for offset in (0..record.num_rows()).step_by(CHUNK_ROWS) {
                context.check_cancelled()?;
                let chunk = record.slice(offset, CHUNK_ROWS.min(record.num_rows() - offset));
                self.update_chunk(&chunk, candidates, workspace.0, workspace.1, name)?;
                #[cfg(test)]
                {
                    rows += chunk.num_rows();
                }
                tokio::task::yield_now().await;
            }
        }
        Ok(rows)
    }

    async fn finish_candidates(
        &self,
        candidates: &mut InputCandidates,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<()> {
        let mut native = candidates.native.take();
        if let Some(native) = native.as_mut() {
            self.native_candidates(native, candidates, context, name)
                .await?;
        }
        if let Some(mut partial) = candidates.partial.take() {
            partial
                .merge(&mut candidates.groups, &self.groups, context, name)
                .await?;
        }
        drop(native);
        self.finalize_candidates(&mut candidates.groups, context, name)
            .await?;
        Ok(())
    }

    fn output_count(&self, candidates: &InputCandidates, name: &str) -> Result<usize> {
        let new_count = candidates
            .new_count
            .max(usize::from(self.keys.is_empty() && self.groups.is_empty()));
        let count = self
            .groups
            .len()
            .checked_add(new_count)
            .ok_or_else(|| df_error(name, "incremental group count overflowed"))?;
        Ok(count)
    }

    fn native_keys(&self, rows: usize, name: &str) -> Result<Option<NativeKeys>> {
        if !self.variable_extrema.is_empty() {
            return Ok(None);
        }
        self.keys
            .first()
            .filter(|_| self.keys.len() == 1)
            .and_then(|key| native_key_width(key.field.data_type()).map(|width| (key, width)))
            .map(|(key, width)| {
                NativeKeys::new(
                    &key.field,
                    rows.min(CHUNK_ROWS),
                    width,
                    self.scratch.new_empty(),
                    name,
                )
            })
            .transpose()
    }

    fn update_chunk(
        &self,
        chunk: &RecordBatch,
        candidates: &mut InputCandidates,
        reservation: &MemoryReservation,
        workspace: usize,
        name: &str,
    ) -> Result<()> {
        self.reserve_chunk(chunk, reservation, workspace, name)?;
        let selection = self
            .predicate
            .as_ref()
            .map(|predicate| predicate.evaluate(chunk, name))
            .transpose()?;
        let filtered = self.selected_chunk(chunk, selection.as_ref(), name)?;
        let (chunk, selection) = filtered
            .as_ref()
            .map_or((chunk, selection.as_ref()), |filtered| (filtered, None));
        if chunk.num_rows() == 0 {
            return Ok(());
        }
        let input = self.chunk_input(chunk, name)?;
        self.update_chunk_input(chunk.num_rows(), &input, selection, candidates, name)
    }

    fn selected_chunk(
        &self,
        chunk: &RecordBatch,
        selection: Option<&BooleanArray>,
        name: &str,
    ) -> Result<Option<RecordBatch>> {
        if self.input_nodes > self.aggregates.len()
            && let Some(selection) = selection
        {
            return Ok(Some(filter_columns(
                chunk,
                selection,
                &self.input_columns.all,
                name,
            )?));
        }
        Ok(None)
    }

    fn chunk_input(&self, chunk: &RecordBatch, name: &str) -> Result<ChunkInput> {
        input_checks::evaluate(&self.input_checks, chunk, name)?;
        let keys = group_key::evaluate(&self.keys, chunk, name)?;
        let (arguments, filters) = self.chunk_arguments(chunk, name)?;
        Ok(ChunkInput {
            keys,
            arguments,
            filters,
        })
    }

    fn chunk_arguments(&self, chunk: &RecordBatch, name: &str) -> Result<ChunkArguments> {
        let grouped = !self.keys.is_empty();
        let mut filters = if grouped {
            Vec::with_capacity(self.aggregate_filters.len())
        } else {
            self.filters(chunk, name)?
        };
        let mut arguments = Vec::with_capacity(self.aggregates.len());
        for (index, expression) in self.aggregates.iter().enumerate() {
            // DataFusion's grouped path applies each filter before evaluating
            // its arguments, while retaining all keys in the group index.
            if grouped && let Some(filter) = self.aggregate_filters.get(index) {
                filters.push(
                    filter
                        .as_deref()
                        .map(|filter| aggregate_filter(filter, chunk, name))
                        .transpose()?,
                );
            }
            arguments.push(Self::aggregate_arguments(
                expression,
                chunk,
                filters.get(index).and_then(Option::as_ref),
                &self.input_columns.by_aggregate[index],
                name,
            )?);
        }
        Ok((arguments, filters))
    }

    fn update_chunk_input(
        &self,
        rows: usize,
        input: &ChunkInput,
        selection: Option<&BooleanArray>,
        candidates: &mut InputCandidates,
        name: &str,
    ) -> Result<()> {
        let filters = input.filters.iter().map(Option::as_ref).collect::<Vec<_>>();
        let combined = predicate::combine(selection, &filters, self.aggregates.len(), name)?;
        let filters = if selection.is_some() {
            combined.iter().map(Option::as_ref).collect()
        } else {
            filters
        };
        if self.keys.is_empty() {
            return Self::update_global_chunk(
                rows,
                &input.arguments,
                &filters,
                &mut candidates.groups,
                name,
            );
        }
        if Self::update_native_chunk(
            &input.keys,
            &input.arguments,
            &filters,
            selection,
            candidates,
            name,
        )? {
            #[cfg(test)]
            self.partial_groups.fetch_max(
                candidates
                    .native
                    .as_ref()
                    .expect("native grouping")
                    .groups
                    .len(),
                std::sync::atomic::Ordering::SeqCst,
            );
            return Ok(());
        }
        self.update_grouped_chunk(
            &input.keys,
            &input.arguments,
            &filters,
            selection,
            candidates,
            name,
        )
    }

    fn update_global_chunk(
        rows: usize,
        arguments: &[Vec<ArrayRef>],
        filters: &[Option<&BooleanArray>],
        candidates: &mut CandidateMap,
        name: &str,
    ) -> Result<()> {
        let candidate = candidates.get_mut(&0).expect("global candidate");
        if let Some(variable) = candidate.variable.as_mut() {
            for row in 0..rows {
                variable.observe(arguments, filters, row, &candidate.group.reservation, name)?;
            }
        }
        update_global(arguments, filters, candidates, name)
    }

    fn update_native_chunk(
        keys: &[ArrayRef],
        arguments: &[Vec<ArrayRef>],
        filters: &[Option<&BooleanArray>],
        selection: Option<&BooleanArray>,
        candidates: &mut InputCandidates,
        name: &str,
    ) -> Result<bool> {
        let Some(native) = candidates.native.as_mut() else {
            return Ok(false);
        };
        native.intern_selected(keys[0].clone(), selection, name)?;
        let count = native.groups.len();
        let partial = candidates
            .partial
            .as_mut()
            .expect("grouped partial accumulators");
        partial.reserve(count, name)?;
        partial.update(arguments, filters, &native.indices, count, name)?;
        Ok(true)
    }

    fn filters(&self, chunk: &RecordBatch, name: &str) -> Result<Vec<Option<BooleanArray>>> {
        self.aggregate_filters
            .iter()
            .map(|expression| {
                expression
                    .as_ref()
                    .map(|expression| aggregate_filter(expression.as_ref(), chunk, name))
                    .transpose()
            })
            .collect()
    }

    fn reserve_chunk(
        &self,
        chunk: &RecordBatch,
        reservation: &MemoryReservation,
        workspace: usize,
        name: &str,
    ) -> Result<()> {
        let variable_bytes = self.variable_columns.iter().try_fold(0, |total, &index| {
            let bytes = chunk
                .column(index)
                .to_data()
                .get_slice_memory_size()
                .map_err(|error| df_error(name, error))?;
            checked_bytes(total, [(bytes, 4)], name)
        })?;
        let needed = checked_bytes(workspace, [(variable_bytes, 1)], name)?;
        ensure_reservation(reservation, needed, name)?;
        Ok(())
    }

    fn update_grouped_chunk(
        &self,
        key_arrays: &[ArrayRef],
        arguments: &[Vec<ArrayRef>],
        filters: &[Option<&BooleanArray>],
        selection: Option<&BooleanArray>,
        candidates: &mut InputCandidates,
        name: &str,
    ) -> Result<()> {
        let rows = key_arrays[0].len();
        #[cfg(test)]
        self.encoded_rows
            .fetch_add(rows, std::sync::atomic::Ordering::SeqCst);
        let encoded = self
            .converter
            .as_ref()
            .expect("grouped key converter")
            .convert_columns(key_arrays)
            .map_err(|error| df_error(name, error))?;
        let mut indices = Vec::with_capacity(rows);
        for row in 0..rows {
            if selection.is_some_and(|selection| !predicate::selected(selection, row)) {
                indices.push(0);
                continue;
            }
            let encoded_row = encoded.row(row);
            indices.push(self.group_rank(
                encoded_row.as_ref(),
                key_arrays,
                row,
                candidates,
                name,
            )?);
        }
        self.update_partial_chunk(arguments, filters, selection, &indices, candidates, name)
    }

    fn group_rank(
        &self,
        key: &[u8],
        arrays: &[ArrayRef],
        row: usize,
        candidates: &mut InputCandidates,
        name: &str,
    ) -> Result<usize> {
        if let Some(&rank) = candidates.touched.get(key) {
            return Ok(rank);
        }
        #[cfg(test)]
        self.historical_key_lookups
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let (slot, previous, new_count) = self.candidate_slot(key, candidates.new_count, name)?;
        self.grow_sequential_proof(candidates.proof.as_ref(), new_count, name)?;
        let candidate = self.candidate(previous, key, Some((arrays, row)), name)?;
        let rank = candidates
            .partial
            .as_mut()
            .expect("grouped partial accumulators")
            .add_slot(slot, name)?;
        candidates.touched.insert(candidate.group.key.clone(), rank);
        candidates.groups.insert(slot, candidate);
        candidates.new_count = new_count;
        Ok(rank)
    }

    fn grow_sequential_proof(
        &self,
        proof: Option<&grouped_float::Proof>,
        new_count: usize,
        name: &str,
    ) -> Result<()> {
        if let Some(proof) = proof {
            let count = self
                .groups
                .len()
                .checked_add(new_count)
                .ok_or_else(|| df_error(name, "sequential group count overflowed"))?;
            let (_, width) =
                grouped_float::group_layout(&self.keys).expect("certified grouped key");
            proof.grow(count, width, &self.aggregates, name)?;
        }
        Ok(())
    }

    fn update_partial_chunk(
        &self,
        arguments: &[Vec<ArrayRef>],
        filters: &[Option<&BooleanArray>],
        selection: Option<&BooleanArray>,
        indices: &[usize],
        candidates: &mut InputCandidates,
        name: &str,
    ) -> Result<()> {
        let partial = candidates
            .partial
            .as_mut()
            .expect("grouped partial accumulators");
        if !self.variable_extrema.is_empty() {
            let growth = variable_extrema::prepare_grouped(
                arguments,
                filters,
                selection,
                indices,
                &partial.slots,
                &mut candidates.groups,
                name,
            )?;
            partial.reserve_variable(growth, name)?;
        }
        partial.seed(&candidates.groups, &self.aggregates, name)?;
        partial.update(arguments, filters, indices, partial.slots.len(), name)?;
        #[cfg(test)]
        self.partial_groups
            .fetch_max(partial.slots.len(), std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }

    fn candidate_slot(
        &self,
        key: &[u8],
        new_count: usize,
        name: &str,
    ) -> Result<(usize, Option<&Group>, usize)> {
        let (slot, previous, new_count) = if let Some(&slot) = self.index.get(key) {
            (slot, self.groups.get(slot), new_count)
        } else {
            let slot = self
                .groups
                .len()
                .checked_add(new_count)
                .ok_or_else(|| df_error(name, "incremental group count overflowed"))?;
            let count = new_count
                .checked_add(1)
                .ok_or_else(|| df_error(name, "new group count overflowed"))?;
            (slot, None, count)
        };
        Self::check_group_budget(self.groups.len() + new_count, self.compact_budget, name)?;
        Ok((slot, previous, new_count))
    }

    async fn native_candidates(
        &self,
        native: &mut NativeKeys,
        candidates: &mut InputCandidates,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<()> {
        let keys = native
            .groups
            .emit(EmitTo::All)
            .map_err(|error| df_error(name, error))?;
        let count = keys[0].len();
        for start in (0..count).step_by(CHUNK_ROWS) {
            context.check_cancelled()?;
            let rows = CHUNK_ROWS.min(count - start);
            let arrays = keys
                .iter()
                .map(|array| array.slice(start, rows))
                .collect::<Vec<_>>();
            #[cfg(test)]
            self.encoded_rows
                .fetch_add(rows, std::sync::atomic::Ordering::SeqCst);
            let encoded = self
                .converter
                .as_ref()
                .expect("grouped key converter")
                .convert_columns(&arrays)
                .map_err(|error| df_error(name, error))?;
            self.native_candidate_rows(&arrays, &encoded, start, rows, candidates, name)?;
            tokio::task::yield_now().await;
        }
        Ok(())
    }

    fn native_candidate_rows(
        &self,
        arrays: &[ArrayRef],
        encoded: &datafusion::arrow::row::Rows,
        start: usize,
        rows: usize,
        candidates: &mut InputCandidates,
        name: &str,
    ) -> Result<()> {
        for row in 0..rows {
            let encoded_row = encoded.row(row);
            let key = encoded_row.as_ref();
            #[cfg(test)]
            self.historical_key_lookups
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let (slot, previous, new_count) =
                self.candidate_slot(key, candidates.new_count, name)?;
            let candidate = self.candidate(previous, key, Some((arrays, row)), name)?;
            let rank = candidates
                .partial
                .as_mut()
                .expect("grouped partial accumulators")
                .add_slot(slot, name)?;
            debug_assert_eq!(rank, start + row);
            candidates.groups.insert(slot, candidate);
            candidates.new_count = new_count;
        }
        Ok(())
    }

    fn aggregate_arguments(
        expression: &AggregateFunctionExpr,
        chunk: &RecordBatch,
        filter: Option<&BooleanArray>,
        needed: &[usize],
        name: &str,
    ) -> Result<Vec<ArrayRef>> {
        let arguments = expression.expressions();
        if let Some(filter) = filter
            && !arguments
                .iter()
                .all(|argument| argument.is::<Column>() || argument.is::<Literal>())
            && filter.true_count() < chunk.num_rows()
        {
            return filtered_arguments(expression, chunk, filter, needed, name);
        }
        arguments
            .iter()
            .chain(expression.order_bys().iter().map(|sort| &sort.expr))
            .map(|arg| {
                arg.evaluate(chunk)
                    .and_then(|value| value.into_array(chunk.num_rows()))
            })
            .collect::<datafusion::error::Result<Vec<_>>>()
            .map_err(|error| df_error(name, error))
    }

    fn candidate_result(
        &self,
        expression: &AggregateFunctionExpr,
        state: &[ScalarValue],
        accumulator: &mut dyn Accumulator,
        name: &str,
    ) -> Result<ScalarValue> {
        if !self.keys.is_empty() && expression.fun().name() == "avg" {
            native_grouped_result(expression, state, name)
        } else {
            accumulator
                .evaluate()
                .map_err(|error| df_error(name, error))
        }
    }

    async fn finalize_candidates(
        &self,
        candidates: &mut CandidateMap,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<()> {
        for (index, candidate) in candidates.values_mut().enumerate() {
            if index % 128 == 0 {
                if index != 0 {
                    tokio::task::yield_now().await;
                }
                context.check_cancelled()?;
            }
            self.finalize_candidate(candidate, name)?;
            #[cfg(test)]
            self.finalized_groups
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        Ok(())
    }

    fn finalize_candidate(&self, candidate: &mut Candidate, name: &str) -> Result<()> {
        for (index, accumulator) in candidate.accumulators.iter_mut().enumerate() {
            if let Some(accumulator) = accumulator {
                let state = accumulator.state().map_err(|error| df_error(name, error))?;
                let result = self.candidate_result(
                    &self.aggregates[index],
                    &state,
                    accumulator.as_mut(),
                    name,
                )?;
                candidate.group.aggregates.replace(index, state, result);
            }
        }
        Ok(())
    }

    fn visible_group_rows_current(
        &self,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<Vec<Option<Vec<ScalarValue>>>> {
        if let Some(state) = &self.keyed_state {
            return self.visible_keyed_rows(state, context, name);
        }
        let mut rows = Vec::with_capacity(self.groups.len());
        for (slot, group) in self.groups.iter().enumerate() {
            if slot % 128 == 0 {
                context.check_cancelled()?;
            }
            rows.push(self.changelog_standard_row(group, name)?);
        }
        Ok(rows)
    }

    fn visible_group_rows_transaction(
        &self,
        transaction: &Transaction,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<Vec<Option<Vec<ScalarValue>>>> {
        if let Some(state) = &transaction.keyed_state {
            return self.visible_keyed_rows(state, context, name);
        }
        let count = transaction.standard_group_count(self.groups.len());
        let mut rows = Vec::with_capacity(count);
        for slot in 0..count {
            if slot % 128 == 0 {
                context.check_cancelled()?;
            }
            rows.push(
                transaction
                    .standard_group(&self.groups, slot)
                    .map(|group| self.changelog_standard_row(group, name))
                    .transpose()?
                    .flatten(),
            );
        }
        Ok(rows)
    }

    fn visible_keyed_rows<T: SnapshotTransaction>(
        &self,
        state: &T,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<Vec<Option<Vec<ScalarValue>>>> {
        let count = state.group_count();
        let mut rows = Vec::with_capacity(count);
        for slot in 0..count {
            if slot % 128 == 0 {
                context.check_cancelled()?;
            }
            let aggregate = state.record(
                slot,
                slot + 1,
                self.aggregate_schema.clone(),
                &mut || Ok(()),
            )?;
            let record = self.keyed_output_record(&aggregate, name)?;
            rows.push(visible_record_row(&record, name)?);
        }
        Ok(rows)
    }

    fn changelog_standard_row(
        &self,
        group: &Group,
        name: &str,
    ) -> Result<Option<Vec<ScalarValue>>> {
        let groups = [group];
        let columns = (0..self.keys.len() + self.aggregates.len())
            .map(|column| self.scalar_output_column(groups.iter().copied(), column, name))
            .collect::<Result<Vec<_>>>()?;
        let aggregate = RecordBatch::try_new(self.aggregate_schema.clone(), columns)
            .map_err(|error| df_error(name, error))?;
        let record = self.keyed_output_record(&aggregate, name)?;
        visible_record_row(&record, name)
    }

    fn changelog_records(
        &self,
        mut changes: Vec<(Vec<ScalarValue>, &'static str)>,
        name: &str,
    ) -> Result<Vec<RecordBatch>> {
        if changes.is_empty() {
            return Ok(vec![RecordBatch::new_empty(self.changelog_schema())]);
        }
        let mut columns = (0..self.output_schema.fields().len())
            .map(|column| {
                ScalarValue::iter_to_array(
                    changes
                        .iter_mut()
                        .map(|(row, _)| std::mem::replace(&mut row[column], ScalarValue::Null)),
                )
                .map_err(|error| df_error(name, error))
            })
            .collect::<Result<Vec<_>>>()?;
        columns.push(Arc::new(StringArray::from(
            changes
                .iter()
                .map(|(_, operation)| *operation)
                .collect::<Vec<_>>(),
        )));
        Ok(vec![
            RecordBatch::try_new(self.changelog_schema(), columns)
                .map_err(|error| df_error(name, error))?,
        ])
    }

    fn changelog_schema(&self) -> SchemaRef {
        let mut fields = self.output_schema.fields().to_vec();
        fields.push(Arc::new(Field::new("_cf_op", DataType::Utf8, false)));
        Arc::new(Schema::new(fields))
    }

    async fn output_records(
        &self,
        count: usize,
        candidates: &CandidateMap,
        reservation: &MemoryReservation,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<Vec<RecordBatch>> {
        let output_charge = self.output_charge(count, candidates, context, name).await?;
        reservation
            .try_grow(output_charge)
            .map_err(|error| df_error(name, error))?;
        let records = self.output_chunks(count, candidates, context, name).await?;
        self.apply_output_order(records, reservation, context, name)
            .await
    }

    async fn output_chunks(
        &self,
        count: usize,
        candidates: &CandidateMap,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<Vec<RecordBatch>> {
        let mut records = Vec::new();
        for start in (0..count).step_by(CHUNK_ROWS) {
            context.check_cancelled()?;
            let end = count.min(start.saturating_add(CHUNK_ROWS));
            records.push(self.output_chunk(start, end, candidates, name)?);
            tokio::task::yield_now().await;
        }
        if records.is_empty() {
            let schema = if self
                .post_order
                .as_ref()
                .is_some_and(output_order::OutputOrder::project_after_limit)
            {
                self.aggregate_schema.clone()
            } else {
                self.output_schema.clone()
            };
            records.push(RecordBatch::new_empty(schema));
        }
        Ok(records)
    }

    async fn apply_output_order(
        &self,
        mut records: Vec<RecordBatch>,
        reservation: &MemoryReservation,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<Vec<RecordBatch>> {
        if let Some(order) = &self.post_order {
            records = order.apply(records, reservation, context, name).await?;
            if records.is_empty() {
                records.push(RecordBatch::new_empty(self.output_schema.clone()));
            } else if order.project_after_limit() {
                records = records
                    .iter()
                    .map(|record| self.project_output(record, name))
                    .collect::<Result<Vec<_>>>()?;
            }
        }
        Ok(records)
    }

    async fn output_charge(
        &self,
        count: usize,
        candidates: &CandidateMap,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<usize> {
        let width = checked_bytes(
            0,
            [
                (self.keys.len(), 128),
                (self.aggregates.len(), 128),
                (self.projection_nodes, 128),
            ],
            name,
        )?;
        let output_charge = checked_bytes(0, [(count, width)], name)?;
        let variable = !self.variable_extrema.is_empty();
        let output_charge =
            key_output_charge(output_charge, self.groups.iter(), variable, context, name).await?;
        key_output_charge(
            output_charge,
            candidates.values().map(|candidate| &candidate.group),
            variable,
            context,
            name,
        )
        .await
    }

    fn output_chunk(
        &self,
        start: usize,
        end: usize,
        candidates: &CandidateMap,
        name: &str,
    ) -> Result<RecordBatch> {
        let aggregate = self.aggregate_output_chunk(start, end, candidates, name)?;
        let aggregate = self.apply_having(aggregate, name)?;
        if self
            .post_order
            .as_ref()
            .is_some_and(output_order::OutputOrder::project_after_limit)
        {
            return Ok(aggregate);
        }
        self.project_output(&aggregate, name)
    }

    fn aggregate_output_chunk(
        &self,
        start: usize,
        end: usize,
        candidates: &CandidateMap,
        name: &str,
    ) -> Result<RecordBatch> {
        let groups = (start..end)
            .map(|slot| self.output_group(slot, candidates))
            .collect::<Vec<_>>();
        let key_columns = self.snapshot_key_columns(start, &groups, name)?;
        let aggregate_columns = (self.keys.len()..self.keys.len() + self.aggregates.len())
            .map(|column| self.scalar_output_column(groups.iter().copied(), column, name));
        let columns = key_columns
            .iter()
            .cloned()
            .map(Ok)
            .chain(aggregate_columns)
            .collect::<Result<Vec<ArrayRef>>>()?;
        RecordBatch::try_new(self.aggregate_schema.clone(), columns)
            .map_err(|error| df_error(name, error))
    }

    /// Key columns of one output chunk, shared across snapshots while the
    /// chunk's groups are unchanged; a changed chunk is rebuilt and cached.
    fn snapshot_key_columns(
        &self,
        start: usize,
        groups: &[&Group],
        name: &str,
    ) -> Result<Arc<[ArrayRef]>> {
        let Some(first) = groups.first().filter(|_| !self.keys.is_empty()) else {
            return Ok(Arc::from(Vec::new()));
        };
        let chunk = start / CHUNK_ROWS;
        if let Some(columns) = self.snapshot_keys.get(chunk, groups.len(), &first.key) {
            return Ok(columns);
        }
        let columns = (0..self.keys.len())
            .map(|column| self.borrowed_output_column(groups, column, name))
            .collect::<Result<Vec<_>>>()?;
        let columns = Arc::<[ArrayRef]>::from(columns);
        self.snapshot_keys.stage(
            chunk,
            groups.len(),
            Arc::clone(&first.key),
            Arc::clone(&columns),
        );
        Ok(columns)
    }

    fn output_group<'a>(&'a self, slot: usize, candidates: &'a CandidateMap) -> &'a Group {
        candidates
            .get(&slot)
            .map_or_else(|| &self.groups[slot], |candidate| &candidate.group)
    }

    fn scalar_output_column<'a>(
        &self,
        groups: impl Iterator<Item = &'a Group>,
        column: usize,
        name: &str,
    ) -> Result<ArrayRef> {
        ScalarValue::iter_to_array(groups.map(|group| {
            if column < self.keys.len() {
                group.values[column].clone()
            } else {
                group
                    .aggregates
                    .result(column - self.keys.len())
                    .into_owned()
            }
        }))
        .map_err(|error| df_error(name, error))
    }

    fn borrowed_output_column(
        &self,
        groups: &[&Group],
        column: usize,
        name: &str,
    ) -> Result<ArrayRef> {
        if self
            .keys
            .get(column)
            .is_some_and(|key| key.field.data_type() == &DataType::Utf8)
            && let Some(array) = utf8_key_output(groups, column, name)?
        {
            return Ok(array);
        }
        self.scalar_output_column(groups.iter().copied(), column, name)
    }

    fn apply_having(&self, aggregate: RecordBatch, name: &str) -> Result<RecordBatch> {
        if let Some(predicate) = &self.post_filter {
            let selection = predicate
                .evaluate(&aggregate)
                .and_then(|value| value.into_array(aggregate.num_rows()))
                .map_err(|error| df_error(name, error))?;
            let selection = selection
                .as_any()
                .downcast_ref::<BooleanArray>()
                .ok_or_else(|| df_error(name, "SQL HAVING is not Boolean"))?;
            datafusion::arrow::compute::filter_record_batch(&aggregate, selection)
                .map_err(|error| df_error(name, error))
        } else {
            Ok(aggregate)
        }
    }

    fn project_output(&self, aggregate: &RecordBatch, name: &str) -> Result<RecordBatch> {
        let output = self
            .projection
            .iter()
            .map(|expr| {
                expr.evaluate(aggregate)
                    .and_then(|value| value.into_array(aggregate.num_rows()))
                    .map_err(|error| df_error(name, error))
            })
            .collect::<Result<Vec<_>>>()?;
        RecordBatch::try_new(self.output_schema.clone(), output)
            .map_err(|error| df_error(name, error))
    }

    fn prepare_container(
        &self,
        candidates: &CandidateMap,
        count: usize,
        name: &str,
    ) -> Result<GroupContainer> {
        let capacity = count
            .max(4)
            .checked_next_power_of_two()
            .ok_or_else(|| df_error(name, "sequential container capacity overflowed"))?;
        let bytes = checked_bytes(
            4096,
            [
                (capacity, size_of::<Group>()),
                (
                    capacity,
                    4 * (size_of::<Arc<[u8]>>() + size_of::<usize>() + 1),
                ),
            ],
            name,
        )?;
        let reservation = self.reservation.new_empty();
        ensure_reservation(&reservation, bytes, name)?;
        let mut groups = Vec::new();
        groups
            .try_reserve_exact(capacity)
            .map_err(|error| df_error(name, error))?;
        let mut index = KeyIndex::with_hasher(RandomState::new());
        index
            .try_reserve(count)
            .map_err(|error| df_error(name, error))?;
        index.extend(self.index.iter().map(|(key, &slot)| (key.clone(), slot)));
        index.extend(
            candidates
                .iter()
                .map(|(&slot, candidate)| (candidate.group.key.clone(), slot)),
        );
        Ok(GroupContainer {
            groups,
            index,
            reservation,
        })
    }

    fn install_container(&mut self, mut container: GroupContainer) {
        container.groups.append(&mut self.groups);
        self.groups = container.groups;
        self.index = container.index;
        self.container_fee = Some(container.reservation);
    }

    fn reserve_groups(&mut self, new_count: usize, count: usize, name: &str) -> Result<()> {
        if self.keyed_sum.is_some() || self.keyed_state.is_some() {
            return Ok(());
        }
        if self.sequential.is_some() {
            let container = self.prepare_container(
                &CandidateMap::with_hasher(RandomState::new()),
                count,
                name,
            )?;
            self.install_container(container);
            return Ok(());
        }
        self.reserve_standard_groups(new_count, count, name)
    }

    fn reserve_standard_groups(
        &mut self,
        new_count: usize,
        count: usize,
        name: &str,
    ) -> Result<()> {
        if new_count == 0 {
            return Ok(());
        }
        let capacity = count
            .checked_next_power_of_two()
            .ok_or_else(|| df_error(name, "incremental capacity overflowed"))?;
        let charge = checked_bytes(
            self.plan_bytes,
            [
                (capacity, size_of::<Group>()),
                (
                    capacity,
                    4 * (size_of::<Arc<[u8]>>() + size_of::<usize>() + 1),
                ),
            ],
            name,
        )?;
        ensure_reservation(&self.reservation, charge, name)?;
        self.groups
            .try_reserve_exact(new_count)
            .map_err(|error| df_error(name, error))?;
        self.index
            .try_reserve(new_count)
            .map_err(|error| df_error(name, error))
    }

    async fn prepare_groups(
        &self,
        candidates: CandidateMap,
        new_count: usize,
        context: &StreamOperatorContext<'_>,
    ) -> Result<PreparedGroups> {
        let mut groups = Vec::with_capacity(candidates.len() - new_count);
        let mut new_groups = (0..new_count).map(|_| None).collect::<Vec<_>>();
        for (index, (slot, candidate)) in candidates.into_iter().enumerate() {
            if index % CHUNK_ROWS == 0 {
                context.check_cancelled()?;
                tokio::task::yield_now().await;
            }
            if slot < self.groups.len() {
                groups.push((slot, candidate.group));
            } else {
                new_groups[slot - self.groups.len()] = Some(candidate.group);
            }
        }
        Ok((groups, new_groups))
    }

    pub fn commit(&mut self, transaction: Transaction) {
        if transaction.keyed_sum.is_some() {
            self.commit_keyed_sum(transaction);
            return;
        }
        if transaction.keyed_state.is_some() {
            self.commit_keyed_state(transaction);
            return;
        }
        self.commit_standard(transaction);
    }

    fn commit_keyed_sum(&mut self, mut transaction: Transaction) {
        let committed = transaction
            .keyed_sum
            .take()
            .expect("keyed SUM transaction")
            .commit();
        self.install_dirty(transaction.dirty);
        if transaction.checkpointing && transaction.track_updates {
            for group in committed.affected {
                self.dirty.mark(group.index());
            }
        }
        self.snapshot_keys.install_staged();
    }

    fn commit_keyed_state(&mut self, mut transaction: Transaction) {
        let committed = transaction
            .keyed_state
            .take()
            .expect("keyed aggregate transaction")
            .commit();
        self.install_coalesced(transaction.coalesced);
        self.install_dirty(transaction.dirty);
        self.install_proof(transaction.proof);
        if transaction.checkpointing && transaction.track_updates {
            for group in committed.affected {
                self.dirty.mark(group.index());
            }
        }
        self.snapshot_keys.install_staged();
    }

    fn install_coalesced(&mut self, coalesced: Option<Arc<global_record::coalescer::State>>) {
        if let Some(coalesced) = coalesced {
            self.global_records
                .as_mut()
                .expect("global coalescer model")
                .coalesced = Some(coalesced);
        }
    }

    fn install_dirty(&mut self, dirty: Option<dirty::DirtyGroups>) {
        if let Some(dirty) = dirty {
            self.dirty = dirty;
        }
    }

    fn install_proof(&mut self, proof: Option<grouped_float::Proof>) {
        if let Some(proof) = proof {
            self.sequential = Some(proof);
        }
    }

    fn commit_standard(&mut self, transaction: Transaction) {
        self.install_coalesced(transaction.coalesced);
        self.install_dirty(transaction.dirty);
        if let Some(container) = transaction.container {
            self.install_container(container);
        }
        self.install_proof(transaction.proof);
        for (slot, group) in transaction.groups {
            if transaction.checkpointing && transaction.track_updates {
                self.dirty.mark(slot);
            }
            self.groups[slot] = group;
        }
        for group in transaction.new_groups.into_iter().flatten() {
            let slot = self.groups.len();
            if transaction.checkpointing {
                self.dirty.mark(slot);
            }
            self.index.insert(group.key.clone(), slot);
            self.groups.push(group);
        }
        self.snapshot_keys.install_staged();
    }

    pub(super) fn clear_checkpoint_changes(&mut self) {
        self.dirty.clear();
    }
}

fn aggregate_filter(
    expression: &dyn PhysicalExpr,
    chunk: &RecordBatch,
    name: &str,
) -> Result<BooleanArray> {
    let array = expression
        .evaluate(chunk)
        .and_then(|value| value.into_array(chunk.num_rows()))
        .map_err(|error| df_error(name, error))?;
    array
        .as_any()
        .downcast_ref::<BooleanArray>()
        .cloned()
        .ok_or_else(|| df_error(name, "SQL aggregate filter is not Boolean"))
}

fn input_columns(
    aggregates: &[Arc<AggregateFunctionExpr>],
    keys: &[GroupKey],
    filters: &[Option<Arc<dyn PhysicalExpr>>],
) -> InputColumns {
    use datafusion::physical_expr::utils::collect_columns;
    use std::collections::BTreeSet;
    let by_aggregate = aggregates
        .iter()
        .map(|aggregate| {
            aggregate
                .expressions()
                .iter()
                .chain(aggregate.order_bys().iter().map(|sort| &sort.expr))
                .flat_map(collect_columns)
                .map(|column| column.index())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let all = by_aggregate
        .iter()
        .flatten()
        .copied()
        .chain(
            keys.iter()
                .flat_map(|key| collect_columns(&key.expression))
                .map(|column| column.index()),
        )
        .chain(
            filters
                .iter()
                .flatten()
                .flat_map(collect_columns)
                .map(|column| column.index()),
        )
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    InputColumns { all, by_aggregate }
}

fn filter_columns(
    chunk: &RecordBatch,
    selection: &BooleanArray,
    needed: &[usize],
    name: &str,
) -> Result<RecordBatch> {
    use datafusion::arrow::{compute::FilterBuilder, record_batch::RecordBatchOptions};
    let predicate = FilterBuilder::new(selection).build();
    let columns = chunk
        .columns()
        .iter()
        .enumerate()
        .map(|(index, array)| {
            if needed.binary_search(&index).is_ok() {
                predicate
                    .filter(array.as_ref())
                    .map_err(|error| df_error(name, error))
            } else {
                Ok(array.slice(0, predicate.count()))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    RecordBatch::try_new_with_options(
        chunk.schema(),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(predicate.count())),
    )
    .map_err(|error| df_error(name, error))
}

fn filtered_arguments(
    expression: &AggregateFunctionExpr,
    chunk: &RecordBatch,
    filter: &BooleanArray,
    needed: &[usize],
    name: &str,
) -> Result<Vec<ArrayRef>> {
    use datafusion::arrow::array::{UInt32Array, new_null_array};
    let expressions = expression.expressions();
    let arguments = expressions
        .iter()
        .chain(expression.order_bys().iter().map(|sort| &sort.expr));
    if !filter.has_true() {
        return arguments
            .map(|argument| {
                argument
                    .data_type(chunk.schema_ref().as_ref())
                    .map(|dtype| new_null_array(&dtype, chunk.num_rows()))
                    .map_err(|error| df_error(name, error))
            })
            .collect();
    }
    let filtered = filter_columns(chunk, filter, needed, name)?;
    let mut selected = 0_u32;
    let indices = filter
        .iter()
        .map(|value| {
            (value == Some(true)).then(|| {
                let index = selected;
                selected += 1;
                index
            })
        })
        .collect::<UInt32Array>();
    arguments
        .map(|argument| {
            let array = argument
                .evaluate(&filtered)
                .and_then(|value| value.into_array(filtered.num_rows()))
                .map_err(|error| df_error(name, error))?;
            datafusion::arrow::compute::take(array.as_ref(), &indices, None)
                .map_err(|error| df_error(name, error))
        })
        .collect()
}

fn variable_extrema_slots(aggregates: &[Arc<AggregateFunctionExpr>]) -> Vec<usize> {
    aggregates
        .iter()
        .enumerate()
        .filter_map(|(index, expression)| {
            matches!(
                expression.field().data_type(),
                DataType::Utf8 | DataType::LargeUtf8
            )
            .then_some(index)
        })
        .collect()
}

fn initial_plan_charge(
    query: &ValidatedQuery,
    aggregate: &datafusion::logical_expr::Aggregate,
    schema: &SchemaRef,
    keys: usize,
    projection_nodes: usize,
    input_nodes: usize,
    name: &str,
) -> Result<usize> {
    let rebound_fields = if aggregate.input.schema().as_arrow() == schema.as_ref() {
        0
    } else {
        schema.fields().len()
    };
    checked_bytes(
        4096,
        [
            (keys, 256),
            (aggregate.aggr_expr.len(), 1024),
            (projection_nodes, 512),
            (input_nodes, 512),
            (schema.fields().len(), 256),
            (predicate::plan_nodes(&aggregate.input, schema), 512),
            (query.text().len(), 8),
            (name.len(), 4),
            (rebound_fields, 512),
        ],
        name,
    )
}

fn prepare_sync_plan(
    runtime: &DataFusionRuntime,
    query: &ValidatedQuery,
    alias: &str,
    schema: SchemaRef,
    name: &str,
) -> Result<crate::datafusion::compact::PaidSqlPlan> {
    let fields = super::ipc::schema_bytes(&schema).map_err(|error| df_error(name, error))?;
    let charge = checked_bytes(
        8192,
        [
            (query.text().len(), 16),
            (alias.len(), 16),
            (fields, 16),
            (schema.fields().len(), 512),
        ],
        name,
    )?;
    let reservation = runtime.incremental_reservation(name);
    ensure_reservation(&reservation, charge, name)?;
    runtime.incremental_sql_plan_sync(query, alias, schema, name, reservation)
}

fn grouped_layout(
    keys: &[GroupKey],
    aggregates: &[Arc<AggregateFunctionExpr>],
    name: &str,
) -> Result<(Option<RowConverter>, usize)> {
    Ok((
        row_converter(keys, name)?,
        grouped_finalizer_charge(keys, aggregates, name)?,
    ))
}

fn row_converter(keys: &[GroupKey], name: &str) -> Result<Option<RowConverter>> {
    if keys.is_empty() {
        return Ok(None);
    }
    RowConverter::new(
        keys.iter()
            .map(|key| SortField::new(key.field.data_type().clone()))
            .collect(),
    )
    .map(Some)
    .map_err(|error| df_error(name, error))
}

fn native_groups_supported(aggregates: &[Arc<AggregateFunctionExpr>]) -> bool {
    aggregates.iter().all(|expr| {
        grouped_sum::boolean_extrema(expr)
            || (expr.groups_accumulator_supported() && expr.create_groups_accumulator().is_ok())
    })
}

fn variable_columns(
    keys: &[Expr],
    aggregates: &[Expr],
    predicate: Option<&Expr>,
    schema: &SchemaRef,
    name: &str,
) -> Result<Vec<usize>> {
    let mut variable_columns = keys
        .iter()
        .flat_map(Expr::column_refs)
        .map(|column| {
            schema
                .index_of(&column.name)
                .map_err(|error| df_error(name, error))
        })
        .collect::<Result<std::collections::BTreeSet<_>>>()?;
    for expr in aggregates {
        if let Expr::AggregateFunction(function) = unalias(expr) {
            for argument in &function.params.args {
                insert_expression_columns(&mut variable_columns, argument, schema, name)?;
            }
        }
    }
    for column in predicate.into_iter().flat_map(Expr::column_refs) {
        variable_columns.insert(
            schema
                .index_of(&column.name)
                .map_err(|error| df_error(name, error))?,
        );
    }
    Ok(variable_columns
        .into_iter()
        .filter(|&index| {
            matches!(
                schema.field(index).data_type(),
                DataType::Utf8 | DataType::LargeUtf8
            )
        })
        .collect::<Vec<_>>())
}

fn insert_expression_columns(
    columns: &mut std::collections::BTreeSet<usize>,
    expression: &Expr,
    schema: &SchemaRef,
    name: &str,
) -> Result<()> {
    for column in expression.column_refs() {
        columns.insert(
            schema
                .index_of(&column.name)
                .map_err(|error| df_error(name, error))?,
        );
    }
    Ok(())
}

fn aggregate_bytes(aggregates: &[Arc<AggregateFunctionExpr>], name: &str) -> Result<Option<usize>> {
    let mut total = 0;
    for expr in aggregates {
        let (Ok(accumulator), Ok(fields)) = (expr.create_accumulator(), expr.state_fields()) else {
            return Ok(None);
        };
        total = checked_bytes(
            total,
            [
                (1, accumulator.size()),
                (1, size_of::<Box<dyn Accumulator>>()),
                (1, size_of::<Vec<ScalarValue>>()),
                (fields.len(), size_of::<ScalarValue>()),
                (1, size_of::<ScalarValue>()),
            ],
            name,
        )?;
    }
    Ok(Some(total))
}

fn shape(
    plan: &LogicalPlan,
) -> Option<(
    &datafusion::logical_expr::Projection,
    &datafusion::logical_expr::Aggregate,
)> {
    let projection = output_order::projection(plan)?;
    let aggregate = match projection.input.as_ref() {
        LogicalPlan::Aggregate(aggregate) => aggregate,
        LogicalPlan::Filter(filter) => {
            let LogicalPlan::Aggregate(aggregate) = filter.input.as_ref() else {
                return None;
            };
            aggregate
        }
        _ => return None,
    };
    if !matches!(aggregate.input.as_ref(), LogicalPlan::TableScan(_))
        && !matches!(aggregate.input.as_ref(), LogicalPlan::Filter(filter)
            if matches!(filter.input.as_ref(), LogicalPlan::TableScan(_)))
    {
        return None;
    }
    output_work(projection)?;
    Some((projection, aggregate))
}

// Group keys occupy the leading aggregate slots. Check the logical
// projection too because lowering can erase an explicit same-type cast.
fn projects_group_keys(parts: &PlanParts<'_>) -> bool {
    if parts.keys.is_empty() {
        return true;
    }
    let Some(projection) = output_order::projection(parts.analyzed) else {
        return false;
    };
    let mut seen = smallvec::SmallVec::<[bool; 8]>::from_elem(false, parts.keys.len());
    for (index, (logical, physical)) in projection.expr.iter().zip(&parts.projection).enumerate() {
        if let Expr::Column(_) = unalias(logical)
            && let Some(column) = physical.downcast_ref::<Column>()
            && let Some(found) = seen.get_mut(column.index())
        {
            if *found
                || projection.schema.field(index).data_type()
                    != parts.keys[column.index()].field.data_type()
            {
                return false;
            }
            *found = true;
        }
    }
    seen.iter().all(|&found| found)
}

fn unalias(mut expr: &Expr) -> &Expr {
    while let Expr::Alias(alias) = expr {
        expr = &alias.expr;
    }
    expr
}

fn key_type(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Boolean
            | DataType::Utf8
            | DataType::LargeUtf8
    )
}

fn eligible(expr: &Expr, logical: &DFSchema, floating_extrema: bool, global: bool) -> bool {
    let Expr::AggregateFunction(function) = unalias(expr) else {
        return false;
    };
    let params = &function.params;
    if function.func.name() == "last_value" {
        return !global
            && ordered_last::parameters(params, logical)
            && function.func == datafusion::functions_aggregate::first_last::last_value_udaf();
    }
    eligible_unordered(function, logical, floating_extrema, global)
}

fn eligible_unordered(
    function: &datafusion::logical_expr::expr::AggregateFunction,
    logical: &DFSchema,
    floating_extrema: bool,
    global: bool,
) -> bool {
    let params = &function.params;
    if !aggregate_parameters_supported(params) {
        return false;
    }
    if !aggregate_filter_supported(params, logical) {
        return false;
    }
    let builtin = datafusion::functions_aggregate::all_default_aggregate_functions()
        .into_iter()
        .any(|candidate| candidate.name() == function.func.name() && candidate == function.func);
    if !builtin {
        return false;
    }
    let count = function.func.name() == "count";
    if count
        && matches!(
            &params.args[0],
            Expr::Literal(ScalarValue::Int64(Some(1)), _)
        )
    {
        return true;
    }
    let Some(dtype) = argument_type(&params.args[0], logical) else {
        return false;
    };
    if count {
        count_argument_supported(&dtype)
    } else {
        aggregate_argument_supported(&dtype, function.func.name(), floating_extrema, global)
    }
}

fn aggregate_filter_supported(
    params: &datafusion::logical_expr::expr::AggregateFunctionParams,
    logical: &DFSchema,
) -> bool {
    params.filter.as_deref().is_none_or(|filter| {
        native_expression::aggregate_filter_work(filter, logical).is_some()
            && filter.get_type(logical).ok() == Some(DataType::Boolean)
    })
}

fn argument_type(expression: &Expr, schema: &DFSchema) -> Option<DataType> {
    native_expression::input_expression_work(expression, schema)?;
    expression.get_type(schema).ok()
}

fn aggregate_argument_supported(
    data_type: &DataType,
    function: &str,
    floating_extrema: bool,
    global: bool,
) -> bool {
    match function {
        "sum" => {
            exact_numeric(data_type) || matches!(data_type, DataType::Float32 | DataType::Float64)
        }
        "min" | "max" => extrema_argument_supported(data_type, floating_extrema),
        "bit_and" | "bit_or" | "bit_xor" => data_type.is_integer(),
        "avg" => {
            (global && data_type.is_integer())
                || matches!(
                    data_type,
                    DataType::Int32
                        | DataType::Int64
                        | DataType::UInt64
                        | DataType::Float32
                        | DataType::Float64
                        | DataType::Decimal32(_, 0..)
                        | DataType::Decimal64(_, 0..)
                        | DataType::Decimal128(_, 0..)
                        | DataType::Decimal256(_, 0..)
                )
        }
        _ => false,
    }
}

fn extrema_argument_supported(data_type: &DataType, global: bool) -> bool {
    exact_numeric(data_type)
        || matches!(
            data_type,
            DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Boolean
                | DataType::Date32
                | DataType::Date64
                | DataType::Time32(_)
                | DataType::Time64(_)
                | DataType::Timestamp(..)
                | DataType::Duration(_)
        )
        || (global && matches!(data_type, DataType::Float32 | DataType::Float64))
}

fn count_argument_supported(data_type: &DataType) -> bool {
    key_type(data_type)
        || exact_numeric(data_type)
        || matches!(data_type, DataType::Float32 | DataType::Float64)
}

fn exact_numeric(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Decimal32(..)
            | DataType::Decimal64(..)
            | DataType::Decimal128(..)
            | DataType::Decimal256(..)
    )
}

fn grouped_aggregates_supported(
    keys: &[GroupKey],
    aggregates: &[Arc<AggregateFunctionExpr>],
) -> bool {
    keys.is_empty() || native_groups_supported(aggregates)
}

fn utf8_output_capacity(bytes: usize, name: &str) -> Result<usize> {
    i32::try_from(bytes).map(|_| bytes).map_err(|_| {
        df_error(
            name,
            format!("UTF8 output exceeds i32 offset capacity: {bytes} bytes"),
        )
    })
}

fn utf8_key_output(groups: &[&Group], column: usize, name: &str) -> Result<Option<ArrayRef>> {
    let mut bytes = 0;
    for group in groups {
        let ScalarValue::Utf8(value) = &group.values[column] else {
            return Ok(None);
        };
        bytes = checked_bytes(bytes, [(value.as_ref().map_or(0, String::len), 1)], name)?;
    }
    let capacity = utf8_output_capacity(bytes, name)?;
    let mut builder = StringBuilder::with_capacity(groups.len(), capacity);
    for group in groups {
        let ScalarValue::Utf8(value) = &group.values[column] else {
            return Ok(None);
        };
        builder.append_option(value.as_deref());
    }
    Ok(Some(Arc::new(builder.finish())))
}

async fn key_output_charge<'a>(
    mut charge: usize,
    groups: impl Iterator<Item = &'a Group>,
    variable: bool,
    context: &StreamOperatorContext<'_>,
    name: &str,
) -> Result<usize> {
    for (index, group) in groups.enumerate() {
        if index % CHUNK_ROWS == 0 {
            context.check_cancelled()?;
            tokio::task::yield_now().await;
        }
        charge = checked_bytes(charge, [(group.key.len(), 4)], name)?;
        if variable {
            charge = checked_bytes(
                charge,
                [(variable_extrema::result_bytes(group, name)?, 4)],
                name,
            )?;
        }
    }
    Ok(charge)
}

fn aggregate_parameters_supported(
    params: &datafusion::logical_expr::expr::AggregateFunctionParams,
) -> bool {
    !params.distinct
        && params.order_by.is_empty()
        && params.null_treatment.is_none()
        && params.args.len() == 1
}

fn changelog_error(message: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: "sql.aggregate_output".into(),
        message: message.into(),
    }
}

fn visible_record_row(record: &RecordBatch, name: &str) -> Result<Option<Vec<ScalarValue>>> {
    match record.num_rows() {
        0 => Ok(None),
        1 => record
            .columns()
            .iter()
            .map(|column| {
                ScalarValue::try_from_array(column, 0).map_err(|error| df_error(name, error))
            })
            .collect::<Result<Vec<_>>>()
            .map(Some),
        _ => Err(df_error(
            name,
            "one aggregate group produced multiple visible rows",
        )),
    }
}

fn push_visible_changes(
    changes: &mut Vec<(Vec<ScalarValue>, &'static str)>,
    old: Option<Vec<ScalarValue>>,
    new: Option<Vec<ScalarValue>>,
) {
    if old
        .as_ref()
        .zip(new.as_ref())
        .is_some_and(|(old, new)| visible_row_eq(old, new))
    {
        return;
    }
    changes.extend(old.map(|row| (row, RETRACT)));
    changes.extend(new.map(|row| (row, UPSERT)));
}

fn changelog_operation_bytes(upserts: usize, retracts: usize, name: &str) -> Result<usize> {
    let bytes = checked_bytes(
        0,
        [(upserts, UPSERT.len()), (retracts, RETRACT.len())],
        name,
    )?;
    i32::try_from(bytes)
        .map_err(|_| df_error(name, "changelog operation tags exceed Arrow Utf8 offsets"))?;
    Ok(bytes)
}

fn visible_row_eq(left: &[ScalarValue], right: &[ScalarValue]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| visible_scalar_eq(left, right))
}

pub(super) fn visible_scalar_eq(left: &ScalarValue, right: &ScalarValue) -> bool {
    match (left, right) {
        (ScalarValue::Float64(left), ScalarValue::Float64(right)) => match (left, right) {
            (Some(left), Some(right)) => left.to_bits() == right.to_bits(),
            (None, None) => true,
            _ => false,
        },
        (ScalarValue::Float32(left), ScalarValue::Float32(right)) => match (left, right) {
            (Some(left), Some(right)) => left.to_bits() == right.to_bits(),
            (None, None) => true,
            _ => false,
        },
        _ => left == right,
    }
}

pub(super) fn ensure_reservation(
    reservation: &MemoryReservation,
    bytes: usize,
    name: &str,
) -> Result<()> {
    if bytes > reservation.size() {
        reservation
            .try_grow(bytes - reservation.size())
            .map_err(|error| df_error(name, error))?;
    }
    Ok(())
}

fn update_global(
    arguments: &[Vec<ArrayRef>],
    filters: &[Option<&BooleanArray>],
    candidates: &mut CandidateMap,
    name: &str,
) -> Result<()> {
    let candidate = candidates.get_mut(&0).expect("global candidate");
    for (index, (arguments, accumulator)) in arguments
        .iter()
        .zip(&mut candidate.accumulators)
        .enumerate()
    {
        let filtered;
        let arguments = if let Some(filter) = filters.get(index).copied().flatten() {
            filtered = arguments
                .iter()
                .map(|array| {
                    datafusion::arrow::compute::filter(array.as_ref(), filter)
                        .map_err(|error| df_error(name, error))
                })
                .collect::<Result<Vec<_>>>()?;
            &filtered
        } else {
            arguments
        };
        accumulator
            .as_mut()
            .expect("global summary accumulator")
            .update_batch(arguments)
            .map_err(|error| df_error(name, error))?;
    }
    Ok(())
}

struct PlanWork {
    projection_nodes: usize,
    input_checks: Vec<Arc<dyn PhysicalExpr>>,
    input_nodes: usize,
}

fn plan_work(
    projection: &datafusion::logical_expr::Projection,
    aggregate: &datafusion::logical_expr::Aggregate,
    analyzed: &LogicalPlan,
    normalized: Option<&normalize_groups::Plans>,
    schema: &SchemaRef,
) -> Option<PlanWork> {
    let projection_nodes = output_work(projection)
        .and_then(|nodes| nodes.checked_add(output_order::work_nodes(analyzed)?))?;
    let (input_checks, input_nodes) = input_checks::bind(aggregate, normalized, schema)?;
    Some(PlanWork {
        projection_nodes,
        input_checks,
        input_nodes,
    })
}

struct NativePlan {
    global_records: Option<global_record::Proof>,
    sequential: Option<grouped_float::Proof>,
    converter: Option<RowConverter>,
    finalizer_bytes: usize,
    keyed_sum: Option<keyed_sum::KeyedSum>,
    keyed_state: Option<keyed_state::KeyedState>,
}

fn native_plan(
    runtime: &DataFusionRuntime,
    raw: &LogicalPlan,
    aggregates: &[Arc<AggregateFunctionExpr>],
    keys: &[GroupKey],
    input: (bool, usize, usize),
    reservation: &MemoryReservation,
    name: &str,
) -> Result<Option<NativePlan>> {
    let Some(NativeStrategy {
        global_records,
        sequential,
    }) = native_strategy(
        runtime,
        &runtime.incremental_reservation(name),
        raw,
        aggregates,
        keys,
        (input.0, input.1),
        name,
    )?
    else {
        return Ok(None);
    };
    let (converter, finalizer_bytes) = grouped_layout(keys, aggregates, name)?;
    let keyed_sum = keyed_sum::KeyedSum::plan(keys, aggregates, reservation.new_empty())?;
    let keyed_state = if keyed_sum.is_some() {
        None
    } else {
        Some(keyed_state::KeyedState::new(
            keys,
            aggregates,
            input.2,
            reservation.new_empty(),
        )?)
    };
    Ok(Some(NativePlan {
        global_records,
        sequential,
        converter,
        finalizer_bytes,
        keyed_sum,
        keyed_state,
    }))
}

struct NativeStrategy {
    global_records: Option<global_record::Proof>,
    sequential: Option<grouped_float::Proof>,
}

fn native_strategy(
    runtime: &DataFusionRuntime,
    reservation: &MemoryReservation,
    raw: &LogicalPlan,
    aggregates: &[Arc<AggregateFunctionExpr>],
    keys: &[GroupKey],
    input: (bool, usize),
    name: &str,
) -> Result<Option<NativeStrategy>> {
    if aggregates.iter().any(|expr| ordered_last::selected(expr)) {
        return runtime.ordered_last_model_supported(name).map(|supported| {
            supported.then_some(NativeStrategy {
                global_records: None,
                sequential: None,
            })
        });
    }
    if !grouped_aggregates_supported(keys, aggregates) {
        return Ok(None);
    }
    let global_records = if global_record::raw_selected(raw) {
        global_record::Proof::new(runtime, aggregates, input.0, input.1, name)?
    } else {
        None
    };
    let sequential = if global_records.is_some() {
        None
    } else {
        match initial_grouped_proof(runtime, reservation, keys, aggregates, name)? {
            GroupStrategy::Unsupported => return Ok(None),
            GroupStrategy::Exact => None,
            GroupStrategy::Sequential(proof) => Some(proof),
        }
    };
    Ok(Some(NativeStrategy {
        global_records,
        sequential,
    }))
}

enum GroupStrategy {
    Unsupported,
    Exact,
    Sequential(grouped_float::Proof),
}

fn initial_grouped_proof(
    runtime: &DataFusionRuntime,
    reservation: &MemoryReservation,
    keys: &[GroupKey],
    aggregates: &[Arc<AggregateFunctionExpr>],
    name: &str,
) -> Result<GroupStrategy> {
    if aggregates
        .iter()
        .any(|expression| grouped_sum::selected(expression))
        && keys.is_empty()
    {
        return Ok(GroupStrategy::Unsupported);
    }
    if keys.is_empty()
        || !aggregates
            .iter()
            .any(|expression| grouped_float::selected(expression))
    {
        return Ok(GroupStrategy::Exact);
    }
    if !runtime.grouped_float_model_supported(name)? {
        return Ok(GroupStrategy::Unsupported);
    }
    let Some(layout) = grouped_float::group_layout(keys) else {
        return Ok(GroupStrategy::Unsupported);
    };
    grouped_float::Proof::new(
        reservation.new_empty(),
        runtime.compact_runtime_config(),
        0,
        0,
        layout,
        aggregates,
        name,
    )
    .map(GroupStrategy::Sequential)
}

fn sequential_group_key(aggregate: &datafusion::logical_expr::Aggregate) -> bool {
    !aggregate.group_expr.is_empty()
        && aggregate.group_expr.iter().all(|expression| {
            native_expression::aggregate_filter_work(expression, aggregate.input.schema()).is_some()
                && expression
                    .get_type(aggregate.input.schema())
                    .is_ok_and(|dtype| key_type(&dtype))
        })
}

fn plan_inputs(raw: &LogicalPlan, schema: &SchemaRef, name: &str) -> Result<Option<Vec<usize>>> {
    let Some((_, raw_aggregate)) = shape(raw) else {
        return Ok(None);
    };
    if !ordered_last::supported_shape(raw, &raw_aggregate.aggr_expr) {
        return Ok(None);
    }
    if !supported_input_filter(raw_aggregate, schema) {
        return Ok(None);
    }
    let global = raw_aggregate.group_expr.is_empty();
    let floating_extrema = global || sequential_group_key(raw_aggregate);
    if raw_aggregate.aggr_expr.is_empty()
        || !raw_aggregate
            .aggr_expr
            .iter()
            .all(|expr| eligible(expr, raw_aggregate.input.schema(), floating_extrema, global))
    {
        return Ok(None);
    }
    if !floating_extrema {
        return Ok(None);
    }
    let predicate = match raw_aggregate.input.as_ref() {
        LogicalPlan::Filter(filter) => Some(&filter.predicate),
        _ => None,
    };
    variable_columns(
        &raw_aggregate.group_expr,
        &raw_aggregate.aggr_expr,
        predicate,
        schema,
        name,
    )
    .map(Some)
}

fn supported_input_filter(
    aggregate: &datafusion::logical_expr::Aggregate,
    schema: &SchemaRef,
) -> bool {
    match aggregate.input.as_ref() {
        LogicalPlan::Filter(filter) => {
            predicate::InputPredicate::supported(&filter.predicate, schema)
        }
        _ => true,
    }
}

type PhysicalSqlPlan = (
    Vec<Arc<AggregateFunctionExpr>>,
    Vec<Arc<dyn PhysicalExpr>>,
    Vec<Option<Arc<dyn PhysicalExpr>>>,
    Option<predicate::InputPredicate>,
    Option<Arc<dyn PhysicalExpr>>,
    Vec<GroupKey>,
);

fn bound_plan(
    projection: &datafusion::logical_expr::Projection,
    aggregate: &datafusion::logical_expr::Aggregate,
    schema: &SchemaRef,
    analyzed: &LogicalPlan,
    name: &str,
) -> Option<(PhysicalSqlPlan, Option<output_order::OutputOrder>)> {
    let plan = physical_plan(projection, aggregate, schema)?;
    let order = match output_order::OutputOrder::bind(analyzed, name)? {
        output_order::OrderPlan::Identity => None,
        output_order::OrderPlan::Ordered(order) => Some(order),
    };
    Some((plan, order))
}

fn physical_plan(
    projection: &datafusion::logical_expr::Projection,
    aggregate: &datafusion::logical_expr::Aggregate,
    schema: &SchemaRef,
) -> Option<PhysicalSqlPlan> {
    let props = ExecutionProps::new();
    let input = input_schema(aggregate, schema)?;
    let keys = group_key::bind(aggregate, &input, schema, &props)?;
    let Ok(lowered) = aggregate
        .aggr_expr
        .iter()
        .map(|expr| {
            LoweredAggregateBuilder::new(
                expr,
                &input,
                schema,
                &props,
                &PhysicalPlanningContext::default(),
            )
            .build()
        })
        .collect::<datafusion::error::Result<Vec<_>>>()
    else {
        return None;
    };
    let aggregate_filters = lower_aggregate_filters(&lowered, schema)?;
    let aggregates = lowered
        .into_iter()
        .map(|lowered| lowered.aggregate)
        .collect();
    let post_filter = bind_post_filter(projection, aggregate, &props)?.0;
    let Ok(projection) = projection
        .expr
        .iter()
        .map(|expr| {
            create_physical_expr(
                expr,
                &aggregate.schema,
                &props,
                &PhysicalPlanningContext::default(),
            )
        })
        .collect::<datafusion::error::Result<Vec<_>>>()
    else {
        return None;
    };
    let predicate = match aggregate.input.as_ref() {
        LogicalPlan::Filter(filter) => Some(predicate::InputPredicate::new(
            &filter.predicate,
            &input,
            schema,
            &props,
        )?),
        _ => None,
    };
    Some((
        aggregates,
        projection,
        aggregate_filters,
        predicate,
        post_filter,
        keys,
    ))
}

fn input_schema<'a>(
    aggregate: &'a datafusion::logical_expr::Aggregate,
    schema: &SchemaRef,
) -> Option<Cow<'a, DFSchema>> {
    let logical = aggregate.input.schema();
    if logical.as_arrow() == schema.as_ref() {
        return Some(Cow::Borrowed(logical.as_ref()));
    }
    let scan = input_scan(aggregate)?;
    let source = scan.source.schema();
    let qualifiers = schema
        .fields()
        .iter()
        .map(|field| rebound_qualifier(scan, &source, logical, field).map(|qualifier| qualifier.0))
        .collect::<Option<Vec<_>>>()?;
    DFSchema::from_field_specific_qualified_schema(qualifiers, schema)
        .ok()
        .map(Cow::Owned)
}

fn input_scan(aggregate: &datafusion::logical_expr::Aggregate) -> Option<&TableScan> {
    match aggregate.input.as_ref() {
        LogicalPlan::TableScan(scan) => Some(scan),
        LogicalPlan::Filter(filter) => {
            let LogicalPlan::TableScan(scan) = filter.input.as_ref() else {
                return None;
            };
            Some(scan)
        }
        _ => None,
    }
}

struct ReboundQualifier(Option<TableReference>);

fn rebound_qualifier(
    scan: &TableScan,
    source: &SchemaRef,
    logical: &DFSchema,
    field: &datafusion::arrow::datatypes::FieldRef,
) -> Option<ReboundQualifier> {
    if let Ok(index) = logical.as_arrow().index_of(field.name()) {
        let (qualifier, original) = logical.qualified_field(index);
        (original == field).then(|| ReboundQualifier(qualifier.cloned()))
    } else {
        let original = source.field_with_name(field.name()).ok()?;
        (original == field.as_ref()).then(|| ReboundQualifier(Some(scan.table_name.clone())))
    }
}

fn lower_aggregate_filters(
    lowered: &[LoweredAggregate],
    schema: &SchemaRef,
) -> Option<Vec<Option<Arc<dyn PhysicalExpr>>>> {
    let aggregate_filters = lowered
        .iter()
        .map(|lowered| match &lowered.filter {
            None => Some(None),
            Some(filter) => {
                native_expression::describe_input(filter.as_ref(), schema, 0, "sql-filter").ok()?;
                (filter.data_type(schema).ok()? == DataType::Boolean).then(|| Some(filter.clone()))
            }
        })
        .collect::<Option<Vec<_>>>()?;
    Some(if aggregate_filters.iter().all(Option::is_none) {
        Vec::new()
    } else {
        aggregate_filters
    })
}

struct BoundPostFilter(Option<Arc<dyn PhysicalExpr>>);

fn bind_post_filter(
    projection: &datafusion::logical_expr::Projection,
    aggregate: &datafusion::logical_expr::Aggregate,
    props: &ExecutionProps,
) -> Option<BoundPostFilter> {
    let post_filter = match projection.input.as_ref() {
        LogicalPlan::Filter(filter) => Some(
            create_physical_expr(
                &filter.predicate,
                &aggregate.schema,
                props,
                &PhysicalPlanningContext::default(),
            )
            .ok()?,
        ),
        _ => None,
    };
    if post_filter.as_ref().is_some_and(|expression| {
        expression.data_type(aggregate.schema.as_arrow()).ok() != Some(DataType::Boolean)
    }) {
        return None;
    }
    Some(BoundPostFilter(post_filter))
}

fn df_error(name: &str, error: impl std::fmt::Display) -> CalcFlowError {
    CalcFlowError::DataFusion {
        node_id: Some(name.into()),
        message: error.to_string(),
    }
}

pub(super) fn checked_bytes(
    base: usize,
    terms: impl IntoIterator<Item = (usize, usize)>,
    name: &str,
) -> Result<usize> {
    terms.into_iter().try_fold(base, |total, (count, width)| {
        count
            .checked_mul(width)
            .and_then(|bytes| total.checked_add(bytes))
            .ok_or_else(|| df_error(name, "incremental memory charge overflowed"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn decimal_sum_expression() -> Arc<AggregateFunctionExpr> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int64, false),
            Field::new("value", DataType::Decimal256(60, 0), true),
        ]));
        let query = crate::expression::parse_select_query(
            "SELECT key, SUM(value) AS total FROM events GROUP BY key",
        )
        .unwrap();
        let runtime = DataFusionRuntime::new(crate::DataFusionConfig::default()).unwrap();
        let (_, analyzed) = runtime
            .incremental_sql_plan(&query, "events", schema.clone(), "totals")
            .await
            .unwrap();
        let (projection, aggregate) = shape(&analyzed).unwrap();
        physical_plan(projection, aggregate, &schema)
            .unwrap()
            .0
            .remove(0)
    }

    #[tokio::test]
    async fn test_sql_decimal_partial_growth_is_prepaid() {
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};
        let expression = decimal_sum_expression().await;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
        let reservation = MemoryConsumer::new("decimal-partial").register(&pool);
        let mut partial = PartialGroups::new(&[expression], reservation, "totals").unwrap();
        for slot in 0..1024 {
            partial.add_slot(slot, "totals").unwrap();
        }
        let values = ScalarValue::Decimal256(
            Some(datafusion::arrow::datatypes::i256::from_i128(1)),
            60,
            0,
        );
        partial
            .update(
                &[vec![values.to_array_of_size(1024).unwrap()]],
                &[],
                &(0..1024).collect::<Vec<_>>(),
                1024,
                "totals",
            )
            .unwrap();
        let previous = partial.accumulators[0].size();
        partial.add_slot(1024, "totals").unwrap();
        let prepaid = partial.reservation.size();
        partial
            .update(
                &[vec![values.to_array().unwrap()]],
                &[],
                &[1024],
                1025,
                "totals",
            )
            .unwrap();
        let peak = previous
            + partial.accumulators[0].size()
            + partial.slots.capacity() * size_of::<usize>();
        assert!(
            peak <= prepaid,
            "native capacity growth needs {peak} bytes; prepaid only {prepaid}"
        );
    }

    #[tokio::test]
    async fn test_sql_decimal_partial_pool_failure_precedes_capacity_growth() {
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};
        let expression = decimal_sum_expression().await;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
        let reservation = MemoryConsumer::new("decimal-partial").register(&pool);
        let mut partial = PartialGroups::new(&[expression], reservation, "totals").unwrap();
        for slot in 0..4 {
            partial.add_slot(slot, "totals").unwrap();
        }
        let before = (
            partial.slots.clone(),
            partial.slots.capacity(),
            partial.reservation.size(),
        );
        let pressure = MemoryConsumer::new("pressure").register(&pool);
        pressure.try_grow((1 << 20) - pool.reserved()).unwrap();
        assert!(partial.add_slot(4, "totals").is_err());
        assert_eq!(
            (
                partial.slots.clone(),
                partial.slots.capacity(),
                partial.reservation.size()
            ),
            before
        );
        drop(pressure);
        assert_eq!(partial.add_slot(4, "totals").unwrap(), 4);
        drop(partial);
        assert_eq!(pool.reserved(), 0);
    }

    async fn decimal_avg_expression() -> Arc<AggregateFunctionExpr> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int64, false),
            Field::new("value", DataType::Decimal256(60, 2), true),
        ]));
        let query = crate::expression::parse_select_query(
            "SELECT key, AVG(value) AS mean FROM events GROUP BY key",
        )
        .unwrap();
        let runtime = DataFusionRuntime::new(crate::DataFusionConfig::default()).unwrap();
        let (_, analyzed) = runtime
            .incremental_sql_plan(&query, "events", schema.clone(), "totals")
            .await
            .unwrap();
        let (projection, aggregate) = shape(&analyzed).unwrap();
        physical_plan(projection, aggregate, &schema)
            .unwrap()
            .0
            .remove(0)
    }

    fn native_avg_buffer_bytes(expression: &AggregateFunctionExpr, values: ArrayRef) -> usize {
        let count = values.len();
        let mut native = expression.create_groups_accumulator().unwrap();
        native
            .update_batch(&[values], &(0..count).collect::<Vec<_>>(), None, count)
            .unwrap();
        native
            .state(EmitTo::All)
            .unwrap()
            .iter()
            .map(|array| array.get_buffer_memory_size())
            .sum()
    }

    #[tokio::test]
    async fn test_sql_decimal_avg_partial_growth_and_extraction_are_prepaid() {
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};
        let expression = decimal_avg_expression().await;
        let fields = expression.state_fields().unwrap();
        assert_eq!(fields[0].data_type(), &DataType::UInt64);
        assert_eq!(fields[1].data_type(), &DataType::Decimal256(76, 2));
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
        let reservation = MemoryConsumer::new("decimal-avg-partial").register(&pool);
        let mut partial =
            PartialGroups::new(std::slice::from_ref(&expression), reservation, "totals").unwrap();
        for slot in 0..1024 {
            partial.add_slot(slot, "totals").unwrap();
        }
        let value = ScalarValue::Decimal256(
            Some(datafusion::arrow::datatypes::i256::from_i128(1)),
            60,
            2,
        );
        partial
            .update(
                &[vec![value.to_array_of_size(1024).unwrap()]],
                &[],
                &(0..1024).collect::<Vec<_>>(),
                1024,
                "totals",
            )
            .unwrap();
        let before = partial.accumulators[0].size();
        let previous_buffers =
            native_avg_buffer_bytes(&expression, value.to_array_of_size(1024).unwrap());
        let capacity = partial.slots.capacity();
        let prepaid = partial.reservation.size();
        let pressure = MemoryConsumer::new("pressure").register(&pool);
        pressure.try_grow((1 << 20) - pool.reserved()).unwrap();
        assert!(partial.add_slot(1024, "totals").is_err());
        assert_eq!(partial.slots.capacity(), capacity);
        assert_eq!(partial.accumulators[0].size(), before);
        assert_eq!(partial.reservation.size(), prepaid);
        drop(pressure);
        partial.add_slot(1024, "totals").unwrap();
        partial
            .update(
                &[vec![
                    ScalarValue::Decimal256(None, 60, 2).to_array().unwrap(),
                ]],
                &[],
                &[1024],
                1025,
                "totals",
            )
            .unwrap();
        let states = partial.accumulators[0].state(EmitTo::All).unwrap();
        assert_eq!(states[0].len(), 1025);
        assert_eq!(states[1].len(), 1025);
        assert!(states[0].is_null(1024));
        assert!(states[1].is_null(1024));
        assert!(!states[0].is_null(0));
        assert!(!states[1].is_null(0));
        let extracted = states
            .iter()
            .map(|array| array.get_buffer_memory_size())
            .sum::<usize>();
        let peak = previous_buffers + 2 * extracted + partial.slots.capacity() * size_of::<usize>();
        assert!(peak <= partial.reservation.size());
        assert_eq!(pool.reserved(), partial.reservation.size());
        drop(states);
        drop(partial);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn test_sql_empty_partial_accumulator_prepays_fixed_native_bytes_and_refunds_refusal() {
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};
        let expression = decimal_avg_expression().await;
        let native = expression.create_groups_accumulator().unwrap();
        let required = 4096 + 512 + native.size();
        // DataFusion reports heap buffers. The fixed allowance covers the accumulator itself.
        assert!(size_of_val(native.as_ref()) <= 512);
        for (limit, accepted) in [(required, true), (required - 1, false)] {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
            let result = PartialGroups::new(
                std::slice::from_ref(&expression),
                MemoryConsumer::new("empty-partial").register(&pool),
                "totals",
            );
            assert_eq!(result.is_ok(), accepted);
            if let Ok(mut partial) = result {
                partial
                    .update(
                        &[vec![datafusion::arrow::array::new_empty_array(
                            &DataType::Decimal256(60, 2),
                        )]],
                        &[],
                        &[],
                        0,
                        "totals",
                    )
                    .unwrap();
                assert_eq!(partial.reservation.size(), required);
                assert!(partial.slots.is_empty());
                assert_eq!(pool.reserved(), required);
            }
            assert_eq!(pool.reserved(), 0);
        }
    }

    #[derive(Debug, PartialEq)]
    enum BoundaryResult {
        Value(ScalarValue),
        Error,
        Panic,
    }

    fn boundary_outcome(result: std::thread::Result<Result<ScalarValue>>) -> BoundaryResult {
        match result {
            Ok(Ok(value)) => BoundaryResult::Value(value),
            Ok(Err(_)) => BoundaryResult::Error,
            Err(_) => BoundaryResult::Panic,
        }
    }

    async fn boundary_plan(value: &ScalarValue, grouped: bool) -> (IncrementalSql, RecordBatch) {
        let record = RecordBatch::try_from_iter_with_nullable([
            (
                "key",
                ScalarValue::Int64(Some(0)).to_array().unwrap(),
                false,
            ),
            ("value", value.to_array().unwrap(), true),
        ])
        .unwrap();
        let text = if grouped {
            "SELECT key, AVG(value) AS mean FROM events GROUP BY key"
        } else {
            "SELECT AVG(value) AS mean FROM events"
        };
        let query = crate::expression::parse_select_query(text).unwrap();
        let runtime = DataFusionRuntime::new(crate::DataFusionConfig::default()).unwrap();
        let plan = IncrementalSql::plan(&runtime, &query, "events", record.schema(), "totals")
            .await
            .unwrap()
            .unwrap();
        (plan, record)
    }

    fn reference_boundary(
        plan: &IncrementalSql,
        count: Option<u64>,
        sum: &ScalarValue,
    ) -> BoundaryResult {
        let expression = &plan.aggregates[0];
        let sum = sum
            .cast_to(expression.state_fields().unwrap()[1].data_type())
            .unwrap();
        let arrays = vec![
            ScalarValue::UInt64(count).to_array().unwrap(),
            sum.to_array().unwrap(),
        ];
        boundary_outcome(std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || {
                if plan.keys.is_empty() {
                    let mut scalar = expression.create_accumulator().unwrap();
                    scalar.merge_batch(&arrays).unwrap();
                    scalar.evaluate().map_err(|error| df_error("totals", error))
                } else {
                    let mut native = expression.create_groups_accumulator().unwrap();
                    native.merge_batch(&arrays, &[0], 1).unwrap();
                    let result = native
                        .evaluate(EmitTo::All)
                        .map_err(|error| df_error("totals", error))?;
                    ScalarValue::try_from_array(&result, 0)
                        .map_err(|error| df_error("totals", error))
                }
            },
        )))
    }

    async fn candidate_boundary(
        plan: &IncrementalSql,
        record: &RecordBatch,
        count: Option<u64>,
        sum: &ScalarValue,
    ) -> BoundaryResult {
        use futures::FutureExt;
        let arrays = vec![record.column(0).clone()];
        let keys = if plan.keys.is_empty() {
            None
        } else {
            Some((arrays.as_slice(), 0))
        };
        let mut candidate = plan.candidate(None, &[0], keys, "totals").unwrap();
        let sum = sum
            .cast_to(plan.aggregates[0].state_fields().unwrap()[1].data_type())
            .unwrap();
        candidate.accumulators[0]
            .as_mut()
            .unwrap()
            .merge_batch(&[
                ScalarValue::UInt64(Some(count.unwrap_or(0)))
                    .to_array()
                    .unwrap(),
                sum.to_array().unwrap(),
            ])
            .unwrap();
        let mut candidates = CandidateMap::with_hasher(RandomState::new());
        candidates.insert(0, candidate);
        let job = crate::StreamJobContext::new(
            1,
            "boundary",
            crate::JsonMap::new(),
            None,
            crate::CancellationToken::new(),
        );
        let context = StreamOperatorContext::new(&job, "totals", None);
        let (_reservation, _) = plan.input_workspace(0, "totals").unwrap();
        let result = std::panic::AssertUnwindSafe(async {
            plan.finalize_candidates(&mut candidates, &context, "totals")
                .await?;
            Ok(candidates[&0].group.aggregates.result(0).into_owned())
        })
        .catch_unwind()
        .await;
        boundary_outcome(result)
    }

    async fn assert_boundary_counts(value: ScalarValue, counts: &[u64], grouped: bool) {
        let (plan, record) = boundary_plan(&value, grouped).await;
        for count in counts {
            let reference = reference_boundary(&plan, Some(*count), &value);
            let candidate = candidate_boundary(&plan, &record, Some(*count), &value).await;
            assert_eq!(
                candidate, reference,
                "count={count}, grouped={grouped}, value={value:?}"
            );
        }
    }

    #[tokio::test]
    async fn test_sql_decimal_avg_grouped_count_conversion_boundary_matches_native() {
        assert_boundary_counts(
            ScalarValue::Decimal32(Some(8), 9, 0),
            &[
                1,
                i32::MAX as u64,
                (i32::MAX as u64) + 1,
                u64::from(u32::MAX),
                u64::from(u32::MAX) + 1,
                u64::from(u32::MAX) + 2,
            ],
            true,
        )
        .await;
        assert_boundary_counts(
            ScalarValue::Decimal64(Some(8), 18, 0),
            &[1, i64::MAX as u64, (i64::MAX as u64) + 1, u64::MAX],
            true,
        )
        .await;
    }

    #[tokio::test]
    async fn test_sql_decimal_avg_global_count_conversion_preserves_scalar() {
        assert_boundary_counts(
            ScalarValue::Decimal32(Some(8), 9, 0),
            &[0, 1, (i32::MAX as u64) + 1],
            false,
        )
        .await;
        assert_boundary_counts(
            ScalarValue::Decimal64(Some(8), 18, 0),
            &[0, 1, (i64::MAX as u64) + 1],
            false,
        )
        .await;
    }

    #[tokio::test]
    async fn test_sql_decimal_avg_unseen_seed_and_null_sum_match_native() {
        for value in [
            ScalarValue::Decimal32(None, 9, 0),
            ScalarValue::Decimal64(None, 18, 0),
            ScalarValue::Decimal128(None, 38, 0),
            ScalarValue::Decimal256(None, 76, 0),
        ] {
            let (plan, record) = boundary_plan(&value, true).await;
            for count in [None, Some(1), Some((i32::MAX as u64) + 1)] {
                assert_eq!(
                    candidate_boundary(&plan, &record, count, &value).await,
                    reference_boundary(&plan, count, &value)
                );
            }
        }
    }

    struct BoundaryReject;

    #[async_trait::async_trait]
    impl crate::StreamCollector for BoundaryReject {
        async fn emit(&mut self, _port: &str, _batch: Batch) -> Result<()> {
            Err(CalcFlowError::Operator {
                node_id: "boundary-reject".into(),
                message: "injected emit rejection".into(),
            })
        }
    }

    async fn boundary_rejected_update(value: ScalarValue, count: u64) {
        use crate::{OperatorMetadata, StreamOperator};
        use futures::FutureExt;
        let (plan, record) = boundary_plan(&value, true).await;
        let input = Batch::table(vec![record], crate::BatchMetadata::default()).unwrap();
        let mut operator = crate::SqlOperator::new(
            "totals",
            "SELECT key, AVG(value) AS mean FROM events GROUP BY key",
            vec!["events".into()],
            vec![],
        )
        .unwrap();
        let job = crate::StreamJobContext::new(
            1,
            "boundary",
            crate::JsonMap::new(),
            None,
            crate::CancellationToken::new(),
        );
        let context = StreamOperatorContext::new(&job, "totals", None);
        let mut collector = crate::EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("events", input.clone(), &context, &mut collector)
            .await
            .unwrap();
        collector.drain("output");
        let incremental = operator.incremental.as_mut().unwrap();
        incremental
            .keyed_state
            .as_ref()
            .expect("typed aggregate state")
            .set_state_field_for_test(
                0,
                0,
                crate::operator::keyed::GroupId::new(0).unwrap(),
                ScalarValue::UInt64(Some(count)),
            );
        let before = operator.checkpoint(crate::Epoch::INITIAL).unwrap();
        let failed = std::panic::AssertUnwindSafe(operator.process_data(
            "events",
            input.clone(),
            &context,
            &mut BoundaryReject,
        ))
        .catch_unwind()
        .await;
        assert!(
            matches!(failed, Ok(Err(CalcFlowError::Operator {node_id, ..})) if node_id == "boundary-reject")
        );
        let after = operator.checkpoint(crate::Epoch::INITIAL).unwrap();
        assert_eq!(before.inline_metadata, after.inline_metadata);
        assert!(Arc::ptr_eq(
            &before.segments["group-state"].bytes_arc(),
            &after.segments["group-state"].bytes_arc()
        ));
        assert_eq!(
            operator
                .incremental
                .as_ref()
                .unwrap()
                .keyed_state
                .as_ref()
                .expect("typed aggregate state")
                .state_field_for_test(0, 0, crate::operator::keyed::GroupId::new(0).unwrap()),
            ScalarValue::UInt64(Some(count))
        );
        operator
            .process_data("events", input, &context, &mut collector)
            .await
            .unwrap();
        let output = collector.drain("output");
        assert_eq!(output.len(), 1);
        let record = &output[0]
            .as_data()
            .unwrap()
            .table_payload()
            .unwrap()
            .batches()[0];
        let result = ScalarValue::try_from_array(record.column(1), 0).unwrap();
        assert_eq!(
            BoundaryResult::Value(result),
            reference_boundary(&plan, Some(count + 1), &value)
        );
    }

    #[tokio::test]
    async fn test_sql_decimal_avg_grouped_boundary_rejected_output_rolls_back_and_retries() {
        boundary_rejected_update(ScalarValue::Decimal32(Some(0), 9, 0), (i32::MAX as u64) + 1)
            .await;
        boundary_rejected_update(
            ScalarValue::Decimal64(Some(0), 18, 0),
            (i64::MAX as u64) + 1,
        )
        .await;
    }

    fn native_finalizer_peak(expression: &AggregateFunctionExpr, sum: &ScalarValue) -> usize {
        let count = ScalarValue::UInt64(if sum.is_null() { None } else { Some(1) });
        let sum = sum
            .cast_to(expression.state_fields().unwrap()[1].data_type())
            .unwrap();
        let arrays = vec![count.to_array().unwrap(), sum.to_array().unwrap()];
        let seed_bytes = arrays
            .iter()
            .map(|array| array.get_array_memory_size())
            .sum::<usize>()
            + arrays.capacity() * size_of::<ArrayRef>();
        let mut native = expression.create_groups_accumulator().unwrap();
        let owner_bytes = size_of_val(native.as_ref());
        native.merge_batch(&arrays, &[0], 1).unwrap();
        let state = native.state(EmitTo::All).unwrap();
        let state_bytes = state
            .iter()
            .map(|array| array.get_array_memory_size())
            .sum::<usize>()
            + state.capacity() * size_of::<ArrayRef>();
        let mut result_owner = expression.create_groups_accumulator().unwrap();
        result_owner.merge_batch(&arrays, &[0], 1).unwrap();
        let result = result_owner.evaluate(EmitTo::All).unwrap();
        seed_bytes + state_bytes + 2 * owner_bytes + result.get_array_memory_size()
    }

    async fn assert_native_finalizer_lease(value: ScalarValue) {
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};
        let (mut plan, record) = boundary_plan(&value, true).await;
        let peak = native_finalizer_peak(&plan.aggregates[0], &value);
        assert!(peak <= plan.finalizer_bytes);
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
        plan.reservation = MemoryConsumer::new("finalizer-test").register(&pool);
        plan.reservation.try_grow(plan.plan_bytes).unwrap();
        let job = crate::StreamJobContext::new(
            1,
            "finalizer-test",
            crate::JsonMap::new(),
            None,
            crate::CancellationToken::new(),
        );
        let context = StreamOperatorContext::new(&job, "totals", None);
        let input = Batch::table(vec![record], crate::BatchMetadata::default()).unwrap();
        let transaction = plan.update(&input, &context, "totals").await.unwrap();
        let Transaction {
            _reservation: lease,
            ..
        } = &transaction;
        assert!(lease.size() >= 4096 + plan.finalizer_bytes);
        let pressure = MemoryConsumer::new("pressure").register(&pool);
        pressure.try_grow((1 << 20) - pool.reserved()).unwrap();
        assert_eq!(pool.reserved(), 1 << 20);
        drop(transaction);
        assert!(pool.reserved() < 1 << 20);
        assert!(plan.groups.is_empty());
        drop(pressure);
        drop(plan);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn test_sql_decimal_avg_native_finalizer_peak_is_prepaid_until_transaction_drops() {
        for value in [
            ScalarValue::Decimal32(Some(8), 9, 0),
            ScalarValue::Decimal64(Some(8), 18, 0),
            ScalarValue::Decimal128(Some(8), 38, 0),
            ScalarValue::Decimal256(
                Some(datafusion::arrow::datatypes::i256::from_i128(8)),
                76,
                0,
            ),
        ] {
            let null = ScalarValue::try_from(&value.data_type()).unwrap();
            assert_native_finalizer_lease(value).await;
            assert_native_finalizer_lease(null).await;
        }
    }

    #[test]
    fn test_sql_incremental_touched_map_growth_fits_prepaid_containers() {
        use std::mem::MaybeUninit;
        let mut touched: KeyIndex = HashMap::with_hasher(RandomState::new());
        let mut groups: HashMap<usize, MaybeUninit<Candidate>, RandomState> =
            HashMap::with_hasher(RandomState::new());
        for count in 1..=16_384_usize {
            let old_touched = touched.allocation_size();
            let old_groups = groups.allocation_size();
            touched.insert(Arc::from(count.to_le_bytes()), count);
            groups.insert(count, MaybeUninit::uninit());
            let key_bytes = touched.allocation_size();
            let group_bytes = groups.allocation_size();
            let key_peak = if key_bytes == old_touched {
                key_bytes
            } else {
                key_bytes + old_touched
            };
            let group_peak = if group_bytes == old_groups {
                group_bytes
            } else {
                group_bytes + old_groups
            };
            let prepaid = checked_bytes(
                4096,
                [
                    (count, 4 * size_of::<(Arc<[u8]>, usize)>()),
                    (count, 4 * size_of::<(usize, Candidate)>()),
                    (count, size_of::<[usize; 8]>()),
                ],
                "totals",
            )
            .unwrap();
            assert!(
                key_peak + group_peak <= prepaid,
                "table growth exceeded reserved containers at {count} groups"
            );
        }
    }

    #[tokio::test]
    async fn test_sql_incremental_native_snapshots_preserve_accumulators() {
        let values = [
            ScalarValue::Int8(Some(1)),
            ScalarValue::Int16(Some(1)),
            ScalarValue::Int32(Some(1)),
            ScalarValue::Int64(Some(1)),
            ScalarValue::UInt8(Some(1)),
            ScalarValue::UInt16(Some(1)),
            ScalarValue::UInt32(Some(1)),
            ScalarValue::UInt64(Some(1)),
            ScalarValue::Boolean(Some(true)),
            ScalarValue::Utf8(Some("a".into())),
            ScalarValue::LargeUtf8(Some("a".into())),
        ];
        let record =
            RecordBatch::try_from_iter(values.iter().enumerate().map(|(index, value)| {
                (format!("value_{index}"), value.to_array_of_size(2).unwrap())
            }))
            .unwrap();
        let mut expressions = vec!["COUNT(*)".into()];
        for index in 0..values.len() {
            expressions.push(format!("COUNT(value_{index})"));
            if index < 8 {
                expressions.extend(
                    ["SUM", "MIN", "MAX"].map(|function| format!("{function}(value_{index})")),
                );
            }
        }
        let query = crate::expression::parse_select_query(&format!(
            "SELECT {} FROM events",
            expressions.join(", ")
        ))
        .unwrap();
        let runtime = DataFusionRuntime::new(crate::DataFusionConfig::default()).unwrap();
        let plan = IncrementalSql::plan(&runtime, &query, "events", record.schema(), "totals")
            .await
            .unwrap()
            .unwrap();
        let (arguments, _) = plan.chunk_arguments(&record, "totals").unwrap();
        for (expression, arguments) in plan.aggregates.iter().zip(arguments) {
            let mut accumulator = expression.create_accumulator().unwrap();
            accumulator.update_batch(&arguments).unwrap();
            let state = accumulator.state().unwrap();
            let value = accumulator.evaluate().unwrap();
            assert_eq!(accumulator.state().unwrap(), state);
            assert_eq!(accumulator.evaluate().unwrap(), value);
            accumulator.update_batch(&arguments).unwrap();
            let updated = accumulator.state().unwrap();
            let value = accumulator.evaluate().unwrap();
            assert_eq!(accumulator.state().unwrap(), updated);
            assert_eq!(accumulator.evaluate().unwrap(), value);
        }
    }

    fn partial_group_fixture() -> (RecordBatch, String) {
        let maximums = [
            ScalarValue::Int8(Some(i8::MAX)),
            ScalarValue::Int16(Some(i16::MAX)),
            ScalarValue::Int32(Some(i32::MAX)),
            ScalarValue::Int64(Some(i64::MAX)),
            ScalarValue::UInt8(Some(u8::MAX)),
            ScalarValue::UInt16(Some(u16::MAX)),
            ScalarValue::UInt32(Some(u32::MAX)),
            ScalarValue::UInt64(Some(u64::MAX)),
            ScalarValue::Boolean(Some(true)),
            ScalarValue::Utf8(Some("a".into())),
            ScalarValue::LargeUtf8(Some("a".into())),
        ];
        let mut columns = vec![(
            "key".into(),
            Arc::new(Int64Array::from(vec![0, 1, 0, 2])) as ArrayRef,
        )];
        let mut expressions = vec!["key".into(), "COUNT(*)".into()];
        for (index, value) in maximums.iter().enumerate() {
            let null = ScalarValue::try_from(&value.data_type()).unwrap();
            let one = if index < 8 {
                ScalarValue::Int64(Some(1))
                    .cast_to(&value.data_type())
                    .unwrap()
            } else {
                value.clone()
            };
            columns.push((
                format!("value_{index}"),
                ScalarValue::iter_to_array([value.clone(), null.clone(), one, null]).unwrap(),
            ));
            expressions.push(format!("COUNT(value_{index})"));
            if index < 8 {
                expressions.extend(
                    ["SUM", "MIN", "MAX"].map(|function| format!("{function}(value_{index})")),
                );
            }
        }
        let record = RecordBatch::try_from_iter(columns).unwrap();
        let query_text = format!("SELECT {} FROM events GROUP BY key", expressions.join(", "));
        (record, query_text)
    }

    #[test]
    fn test_sql_incremental_native_key_charge_overflow_returns_error() {
        let rows = (usize::MAX - 4224) / (2 * size_of::<usize>());
        assert!(native_key_bytes(0, rows, 8, "totals").is_err());
        assert!(native_key_bytes(usize::MAX, 0, 8, "totals").is_err());
    }

    #[test]
    fn test_sql_incremental_native_key_credit_covers_primitive_allocation_peaks() {
        let mut map = hashbrown::HashTable::<(usize, u64)>::with_capacity(128);
        let mut values = Vec::<u64>::with_capacity(128);
        for count in 1..=16384 {
            let old_map = map.allocation_size();
            let old_values = values.capacity() * size_of::<u64>();
            map.insert_unique(count as u64, (count - 1, count as u64), |entry| entry.1);
            values.push(count as u64);
            let new_map = map.allocation_size();
            let new_values = values.capacity() * size_of::<u64>();
            let map_peak = if new_map == old_map {
                new_map
            } else {
                old_map + new_map
            };
            let values_peak = if new_values == old_values {
                new_values
            } else {
                old_values + new_values
            };
            let peak = map_peak + values_peak;
            assert!(
                peak <= native_key_bytes(count, 1, 8, "totals").unwrap(),
                "unfunded native key capacity at {count}: {peak}"
            );
        }
    }

    #[test]
    fn test_sql_incremental_native_key_factory_preserves_dense_nullable_ranks() {
        use datafusion::{
            arrow::datatypes::{Field, Schema},
            physical_plan::aggregates::{group_values::new_group_values, order::GroupClustering},
        };
        let cases = vec![
            (
                ScalarValue::Int8(Some(i8::MIN)),
                ScalarValue::Int8(Some(i8::MAX)),
                ScalarValue::Int8(Some(0)),
            ),
            (
                ScalarValue::Int16(Some(i16::MIN)),
                ScalarValue::Int16(Some(i16::MAX)),
                ScalarValue::Int16(Some(0)),
            ),
            (
                ScalarValue::Int32(Some(i32::MIN)),
                ScalarValue::Int32(Some(i32::MAX)),
                ScalarValue::Int32(Some(0)),
            ),
            (
                ScalarValue::Int64(Some(i64::MIN)),
                ScalarValue::Int64(Some(i64::MAX)),
                ScalarValue::Int64(Some(0)),
            ),
            (
                ScalarValue::UInt8(Some(0)),
                ScalarValue::UInt8(Some(u8::MAX)),
                ScalarValue::UInt8(Some(1)),
            ),
            (
                ScalarValue::UInt16(Some(0)),
                ScalarValue::UInt16(Some(u16::MAX)),
                ScalarValue::UInt16(Some(1)),
            ),
            (
                ScalarValue::UInt32(Some(0)),
                ScalarValue::UInt32(Some(u32::MAX)),
                ScalarValue::UInt32(Some(1)),
            ),
            (
                ScalarValue::UInt64(Some(0)),
                ScalarValue::UInt64(Some(u64::MAX)),
                ScalarValue::UInt64(Some(1)),
            ),
            (
                ScalarValue::Boolean(Some(false)),
                ScalarValue::Boolean(Some(true)),
                ScalarValue::Boolean(Some(false)),
            ),
        ];
        for (low, high, other) in cases {
            let data_type = low.data_type();
            let null = ScalarValue::try_from(&data_type).unwrap();
            let first =
                ScalarValue::iter_to_array([null.clone(), low.clone(), low.clone(), high.clone()])
                    .unwrap();
            let second = ScalarValue::iter_to_array([
                high.clone(),
                other.clone(),
                null.clone(),
                low.clone(),
            ])
            .unwrap();
            let schema = Arc::new(Schema::new(vec![Field::new(
                "key",
                data_type.clone(),
                true,
            )]));
            let mut keys = new_group_values(schema, &GroupClustering::None).unwrap();
            let mut indices = Vec::new();
            keys.intern(&[first], &mut indices).unwrap();
            assert_eq!(indices, [0, 1, 1, 2]);
            assert_eq!(keys.len(), 3);
            keys.intern(&[second.slice(0, 0)], &mut indices).unwrap();
            assert!(indices.is_empty());
            keys.intern(&[second], &mut indices).unwrap();
            let boolean = data_type == DataType::Boolean;
            assert_eq!(indices, [2, if boolean { 1 } else { 3 }, 0, 1]);
            assert_eq!(keys.len(), if boolean { 3 } else { 4 });
            let emitted = keys.emit(EmitTo::All).unwrap();
            assert_eq!(emitted.len(), 1);
            assert_eq!(emitted[0].data_type(), &data_type);
            let mut expected = vec![null, low, high];
            if !boolean {
                expected.push(other);
            }
            let actual = (0..emitted[0].len())
                .map(|row| ScalarValue::try_from_array(&emitted[0], row).unwrap())
                .collect::<Vec<_>>();
            assert_eq!(actual, expected);
            assert_eq!(keys.len(), 0);
        }
    }

    #[tokio::test]
    async fn test_sql_incremental_native_partial_groups_merge_scalar_state() {
        use datafusion::logical_expr::EmitTo;
        let (record, query_text) = partial_group_fixture();
        let query = crate::expression::parse_select_query(&query_text).unwrap();
        let runtime = DataFusionRuntime::new(crate::DataFusionConfig::default()).unwrap();
        let plan = IncrementalSql::plan(&runtime, &query, "events", record.schema(), "totals")
            .await
            .unwrap()
            .unwrap();
        let (seed, _) = plan.chunk_arguments(&record.slice(0, 1), "totals").unwrap();
        let (first, _) = plan.chunk_arguments(&record.slice(1, 1), "totals").unwrap();
        let (second, _) = plan.chunk_arguments(&record.slice(2, 2), "totals").unwrap();
        let mut results = [Vec::new(), Vec::new(), Vec::new()];
        for (index, expression) in plan.aggregates.iter().enumerate() {
            assert!(expression.groups_accumulator_supported());
            let mut partial = expression.create_groups_accumulator().unwrap();
            partial.update_batch(&first[index], &[1], None, 2).unwrap();
            partial
                .update_batch(&second[index], &[0, 2], None, 3)
                .unwrap();
            let states = partial.state(EmitTo::All).unwrap();
            let fields = expression.state_fields().unwrap();
            assert_eq!(states.len(), fields.len());
            for (state, field) in states.iter().zip(fields) {
                assert_eq!(state.data_type(), field.data_type());
                assert_eq!(state.len(), 3);
            }
            for (rank, result) in results.iter_mut().enumerate() {
                let mut scalar = expression.create_accumulator().unwrap();
                if rank == 0 {
                    scalar.update_batch(&seed[index]).unwrap();
                }
                scalar
                    .merge_batch(
                        &states
                            .iter()
                            .map(|array| array.slice(rank, 1))
                            .collect::<Vec<_>>(),
                    )
                    .unwrap();
                result.push(scalar.evaluate().unwrap());
            }
        }
        let mut columns = vec![Arc::new(Int64Array::from(vec![0, 1, 2])) as ArrayRef];
        for column in 0..plan.aggregates.len() {
            columns.push(
                ScalarValue::iter_to_array(results.iter().map(|row| row[column].clone())).unwrap(),
            );
        }
        let aggregate = RecordBatch::try_new(plan.aggregate_schema.clone(), columns).unwrap();
        let actual = RecordBatch::try_new(
            plan.output_schema.clone(),
            plan.projection
                .iter()
                .map(|expr| expr.evaluate(&aggregate).unwrap().into_array(3).unwrap())
                .collect(),
        )
        .unwrap();
        let expected = runtime
            .sql(
                &query_text,
                &std::collections::BTreeMap::from([(
                    "events".into(),
                    Batch::table(vec![record], crate::BatchMetadata::default()).unwrap(),
                )]),
                None,
            )
            .await
            .unwrap();
        let mut expected_rows = (0..3)
            .map(|row| {
                expected.table_payload().unwrap().batches()[0]
                    .columns()
                    .iter()
                    .map(|column| ScalarValue::try_from_array(column, row).unwrap())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        expected_rows.sort_by_key(|row| row[0].to_string());
        let actual_rows = (0..3)
            .map(|row| {
                actual
                    .columns()
                    .iter()
                    .map(|column| ScalarValue::try_from_array(column, row).unwrap())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        assert_eq!(
            actual.schema(),
            expected.table_payload().unwrap().schema().clone()
        );
        assert_eq!(actual_rows, expected_rows);
    }
}

#[cfg(test)]
#[path = "compact_checkpoint_tests.rs"]
mod compact_checkpoint_tests;

#[cfg(test)]
#[path = "grouped_integer_tests.rs"]
mod grouped_integer_tests;

#[cfg(test)]
#[path = "compact_plan_tests.rs"]
mod compact_plan_tests;

fn plan_reservation(
    runtime: &DataFusionRuntime,
    bytes: usize,
    name: &str,
) -> Result<MemoryReservation> {
    let reservation = runtime.compact_state_reservation(name);
    ensure_reservation(&reservation, bytes, name)?;
    Ok(reservation)
}
