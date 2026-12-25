use super::compact_state::StateColumn as WireColumn;
use super::{
    AggregateFunctionExpr, ArrayRef, BooleanArray, CHUNK_ROWS, GroupKey, PartialGroups,
    RecordBatch, Result, ScalarValue, SchemaRef, df_error, global_record, grouped_float,
    grouped_sum, native_grouped_result, ordered_last, predicate, variable_extrema,
};
use crate::StateBudget;
use crate::operator::keyed::{ExportValue, GroupId, KeyCut, KeySchema, KeyStore, MORSEL_ROWS};
use datafusion::arrow::{array::Array, datatypes::FieldRef};
use datafusion::execution::memory_pool::MemoryReservation;
use sha2::{Digest, Sha256};
use std::{
    borrow::Cow,
    mem::size_of,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

#[path = "keyed_state_changelog.rs"]
mod changelog;

#[cfg(test)]
pub(super) type StateSnapshot = (Vec<ScalarValue>, Vec<Vec<ScalarValue>>, Vec<ScalarValue>);

const OUTPUT_SCALAR_OVERHEAD: usize = 64;

pub(super) struct KeyedState {
    state: Arc<Mutex<State>>,
    reservation: MemoryReservation,
}

impl Clone for KeyedState {
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
            reservation: self.reservation.new_empty(),
        }
    }
}

pub(super) struct State {
    keys: Option<KeyStore>,
    groups: usize,
    aggregates: Vec<AggregateState>,
    marks: Vec<u64>,
    generation: u64,
    active: bool,
    fingerprint: [u8; 32],
    global_key: Arc<[u8]>,
    reservation: MemoryReservation,
    group_charge: usize,
}

struct AggregateState {
    states: Vec<StateColumn>,
    result: StateColumn,
    initialized: Vec<bool>,
}

// Store signed/unsigned 64-bit integer and Float64 state/results at their nullable native width.
// Reservations still use the conservative ScalarValue charge, including
// for the materialized values retained by transaction undo.
enum StateColumn {
    Int64(Vec<Option<i64>>),
    UInt64(Vec<Option<u64>>),
    Float64(Vec<Option<f64>>),
    Scalars {
        null: ScalarValue,
        values: Vec<ScalarValue>,
    },
}

pub(super) struct Transaction {
    state: Arc<Mutex<State>>,
    cut: Option<KeyCut>,
    charge_cut: usize,
    old_groups: usize,
    generation: u64,
    limit: usize,
    affected: Vec<GroupId>,
    undo: UndoLog,
    leased: Vec<GroupId>,
    ranks: Vec<Option<usize>>,
    partial: Option<PartialGroups>,
    global_accumulators: Option<Vec<Box<dyn super::Accumulator>>>,
    undo_reservation: MemoryReservation,
    active: bool,
}

pub(super) struct UndoLog {
    groups: Vec<GroupId>,
    states: Vec<Vec<StateColumn>>,
    results: Vec<StateColumn>,
    initialized: Vec<Vec<bool>>,
}

#[derive(Clone, Copy)]
pub(super) struct RestoreSpec<'a> {
    key_count: usize,
    replace: bool,
    aggregates: &'a [Arc<AggregateFunctionExpr>],
    global: Option<&'a global_record::Proof>,
    sequential: bool,
}

impl<'a> RestoreSpec<'a> {
    pub(super) fn new(
        key_count: usize,
        replace: bool,
        aggregates: &'a [Arc<AggregateFunctionExpr>],
        global: Option<&'a global_record::Proof>,
        sequential: bool,
    ) -> Self {
        Self {
            key_count,
            replace,
            aggregates,
            global,
            sequential,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct AggregateChunk<'a> {
    rows: usize,
    arguments: &'a [Vec<ArrayRef>],
    filters: &'a [Option<&'a BooleanArray>],
    selection: Option<&'a BooleanArray>,
    variable: &'a [usize],
}

impl<'a> AggregateChunk<'a> {
    pub(super) fn new(
        rows: usize,
        arguments: &'a [Vec<ArrayRef>],
        filters: &'a [Option<&'a BooleanArray>],
        selection: Option<&'a BooleanArray>,
        variable: &'a [usize],
    ) -> Self {
        Self {
            rows,
            arguments,
            filters,
            selection,
            variable,
        }
    }
}

#[derive(Clone, Copy)]
struct RankMerge<'a> {
    index: usize,
    arrays: &'a [ArrayRef],
    rank: usize,
}

struct MergeChunkCtx<'a> {
    partial: &'a PartialGroups,
    aggregates: &'a [Arc<AggregateFunctionExpr>],
    count_flags: &'a [bool],
    states: &'a [Vec<ArrayRef>],
    name: &'a str,
}

pub(super) struct Committed {
    pub affected: Vec<GroupId>,
}

impl KeyedState {
    pub(super) fn new(
        keys: &[GroupKey],
        aggregates: &[Arc<AggregateFunctionExpr>],
        aggregate_bytes: usize,
        reservation: MemoryReservation,
    ) -> Result<Self> {
        let grouped = !keys.is_empty();
        let transaction_reservation = reservation.new_empty();
        let state_reservation = reservation.new_empty();
        let key_store = grouped
            .then(|| {
                let fields = keys.iter().map(|key| key.field.clone()).collect();
                KeySchema::groupable(fields).map(|schema| KeyStore::new(schema, reservation))
            })
            .transpose()?;
        let aggregates = aggregates
            .iter()
            .map(|expression| AggregateState::new(expression.as_ref()))
            .collect::<Result<Vec<_>>>()?;
        let fingerprint = key_store
            .as_ref()
            .map_or_else(global_fingerprint, KeyStore::layout_fingerprint);
        Ok(Self {
            state: Arc::new(Mutex::new(State {
                keys: key_store,
                groups: 0,
                aggregates,
                marks: Vec::new(),
                generation: 0,
                active: false,
                fingerprint,
                global_key: Arc::from([]),
                reservation: state_reservation,
                group_charge: aggregate_bytes,
            })),
            reservation: transaction_reservation,
        })
    }

    pub(super) fn len(&self) -> usize {
        self.lock().groups
    }

    pub(super) fn is_empty(&self) -> bool {
        self.lock().groups == 0
    }

    pub(super) fn layout_fingerprint(&self) -> [u8; 32] {
        self.lock().fingerprint
    }

    pub(super) fn global_states(&self) -> Vec<Vec<ScalarValue>> {
        let state = self.lock();
        (0..state.aggregates.len())
            .map(|aggregate| state.state(aggregate, GroupId::new(0).expect("global slot")))
            .collect()
    }

    pub(super) fn group_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .groups
    }

    pub(super) fn first_key(&self, slot: usize) -> Result<Arc<[u8]>> {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        match &state.keys {
            Some(keys) => Ok(keys.canonical(GroupId::new(slot)?)),
            None if slot == 0 && state.groups == 1 => Ok(state.global_key.clone()),
            None => Err(df_error("keyed aggregate", "global group slot is invalid")),
        }
    }

    pub(super) fn record(
        &self,
        start: usize,
        end: usize,
        schema: SchemaRef,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<RecordBatch> {
        check()?;
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .record(start, end, None, schema, false)
    }

    pub(super) fn begin(&self, budget: Option<StateBudget>) -> Result<Transaction> {
        let mut state = self.lock();
        if state.active {
            return Err(df_error(
                "keyed aggregate",
                "a keyed aggregate transaction is already active",
            ));
        }
        let cut = state.keys.as_ref().map(KeyStore::cut);
        let charge_cut = state.reservation.size();
        let old_groups = state.groups;
        let generation = state
            .generation
            .checked_add(1)
            .ok_or_else(|| df_error("keyed aggregate", "transaction generation overflowed"))?;
        state.generation = generation;
        state.active = true;
        let limit = budget.map_or(usize::MAX, |budget| {
            usize::try_from(budget.max_rows()).unwrap_or(usize::MAX)
        });
        let undo_reservation = self.reservation.new_empty();
        let mut transaction = Transaction {
            state: self.state.clone(),
            cut,
            charge_cut,
            old_groups,
            generation,
            limit,
            affected: Vec::new(),
            undo: UndoLog::empty(),
            leased: Vec::new(),
            ranks: Vec::new(),
            partial: None,
            global_accumulators: None,
            undo_reservation,
            active: true,
        };
        let initialized = if state.keys.is_none() {
            transaction.ensure_global(&mut state)
        } else {
            Ok(())
        };
        drop(state);
        initialized?;
        Ok(transaction)
    }

    pub(super) fn export(
        &self,
        slots: Option<&[usize]>,
        schema: SchemaRef,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<RecordBatch>> {
        self.lock().records(slots, schema, true, check)
    }

    pub(super) fn output_charge(&self, slots: Option<&[usize]>) -> Result<usize> {
        self.lock().snapshot_output_charge(slots)
    }

    pub(super) fn history_counts(
        &self,
        functions: &[String],
        historical_rows: u64,
        check: &dyn Fn() -> Result<()>,
        name: &str,
    ) -> Result<Vec<u64>> {
        let state = self.lock();
        let mut counts = vec![0u64; functions.len()];
        for row in 0..state.groups {
            if row % 128 == 0 {
                check()?;
            }
            for (index, function) in functions.iter().enumerate() {
                add_history_count(
                    &state,
                    row,
                    index,
                    function,
                    historical_rows,
                    &mut counts,
                    name,
                )?;
            }
        }
        Ok(counts)
    }

    pub(super) fn restore_records(
        &self,
        records: &[RecordBatch],
        spec: RestoreSpec<'_>,
        budget: Option<StateBudget>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        if records.iter().all(|record| record.num_rows() == 0) {
            check()?;
            return Ok(());
        }
        let mut transaction = self.begin(budget)?;
        let mut seen = std::collections::BTreeSet::new();
        for record in records {
            transaction.restore_record(record, &spec, &mut seen, check)?;
        }
        transaction.commit();
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn snapshot(&self) -> Vec<StateSnapshot> {
        let state = self.lock();
        (0..state.groups)
            .map(|slot| {
                let group = GroupId::new(slot).expect("dense test group");
                let keys = match &state.keys {
                    Some(keys) => keys
                        .columns(std::slice::from_ref(&group))
                        .unwrap()
                        .iter()
                        .map(|array| ScalarValue::try_from_array(array, 0).unwrap())
                        .collect(),
                    None => Vec::new(),
                };
                let states = state
                    .aggregates
                    .iter()
                    .map(|aggregate| {
                        aggregate
                            .states
                            .iter()
                            .map(|column| column.get(slot).into_owned())
                            .collect()
                    })
                    .collect();
                let results = state
                    .aggregates
                    .iter()
                    .map(|aggregate| aggregate.result.get(slot).into_owned())
                    .collect();
                (keys, states, results)
            })
            .collect()
    }

    #[cfg(test)]
    pub(super) fn per_value_charge_for_test(&self, slots: Option<&[usize]>) -> Result<usize> {
        self.lock().output_charge(slots)
    }

    #[cfg(test)]
    pub(super) fn record_for_test(&self, schema: SchemaRef) -> RecordBatch {
        let state = self.lock();
        state.record(0, state.groups, None, schema, false).unwrap()
    }

    #[cfg(test)]
    pub(super) fn set_state_field_for_test(
        &self,
        aggregate: usize,
        field: usize,
        group: GroupId,
        value: ScalarValue,
    ) {
        let mut state = self.lock();
        assert!(state.aggregates[aggregate].states[field].set(group.index(), value));
    }

    #[cfg(test)]
    pub(super) fn state_field_for_test(
        &self,
        aggregate: usize,
        field: usize,
        group: GroupId,
    ) -> ScalarValue {
        self.lock().aggregates[aggregate].states[field]
            .get(group.index())
            .into_owned()
    }

    pub(super) fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Transaction {
    pub(super) fn init_partial(
        &mut self,
        aggregates: &[Arc<AggregateFunctionExpr>],
        ordered_last: bool,
        sequential: bool,
        reservation: MemoryReservation,
        name: &str,
    ) -> Result<()> {
        let mut partial = PartialGroups::new(aggregates, reservation, name)?;
        partial.sequential = if ordered_last {
            vec![true; aggregates.len()]
        } else if sequential {
            aggregates
                .iter()
                .map(|expression| grouped_float::selected(expression))
                .collect()
        } else {
            vec![false; aggregates.len()]
        };
        let state = self.state.clone();
        let mut state = state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.keys.is_none() {
            self.rank(GroupId::new(0)?, &mut state, &mut partial, name)?;
        }
        self.partial = Some(partial);
        Ok(())
    }

    pub(super) fn init_global(
        &mut self,
        aggregates: &[Arc<AggregateFunctionExpr>],
        name: &str,
    ) -> Result<()> {
        self.touch_global()?;
        let state = self.state.clone();
        let state = state.lock().unwrap_or_else(PoisonError::into_inner);
        let group = GroupId::new(0)?;
        let accumulators = aggregates
            .iter()
            .enumerate()
            .map(|(index, expression)| {
                let mut accumulator = expression
                    .create_accumulator()
                    .map_err(|error| df_error(name, error))?;
                if state.initialized(index, group) {
                    merge(&mut *accumulator, &state.state(index, group), name)?;
                }
                Ok(accumulator)
            })
            .collect::<Result<Vec<_>>>()?;
        self.global_accumulators = Some(accumulators);
        Ok(())
    }

    fn apply_global(
        &mut self,
        arguments: &[Vec<ArrayRef>],
        filters: &[Option<&BooleanArray>],
        name: &str,
    ) -> Result<()> {
        let accumulators = self
            .global_accumulators
            .as_mut()
            .expect("scalar global accumulators");
        for (index, (arguments, accumulator)) in arguments.iter().zip(accumulators).enumerate() {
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
                .update_batch(arguments)
                .map_err(|error| df_error(name, error))?;
        }
        Ok(())
    }

    fn finish_global(
        &mut self,
        check: &mut (dyn FnMut() -> Result<()> + Send),
        progress: &mut (dyn FnMut() + Send),
        name: &str,
    ) -> Result<()> {
        let accumulators = self
            .global_accumulators
            .take()
            .expect("scalar global accumulators");
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let group = GroupId::new(0)?;
        for (index, mut accumulator) in accumulators.into_iter().enumerate() {
            check()?;
            let values = accumulator.state().map_err(|error| df_error(name, error))?;
            let result = accumulator
                .evaluate()
                .map_err(|error| df_error(name, error))?;
            state.set_state(index, group, values, result)?;
        }
        progress();
        Ok(())
    }

    fn route_groups(
        &self,
        state: &mut State,
        keys: &[ArrayRef],
        rows: usize,
        selection: Option<&BooleanArray>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<GroupId>> {
        match &mut state.keys {
            Some(store) => store.route_selected_with_limit(keys, selection, self.limit, check),
            None => Ok(vec![GroupId::new(0)?; rows]),
        }
    }

    fn rank_groups(
        &mut self,
        state: &mut State,
        partial: &mut PartialGroups,
        groups: Vec<GroupId>,
        selection: Option<&BooleanArray>,
        name: &str,
    ) -> Result<Vec<usize>> {
        let mut indices = Vec::with_capacity(groups.len());
        for (row, group) in groups.into_iter().enumerate() {
            if selection.is_some_and(|selection| !predicate::selected(selection, row)) {
                indices.push(0);
                continue;
            }
            indices.push(self.rank(group, state, partial, name)?);
        }
        Ok(indices)
    }

    pub(super) fn apply_chunk(
        &mut self,
        keys: &[ArrayRef],
        chunk: AggregateChunk<'_>,
        check: &mut dyn FnMut() -> Result<()>,
        name: &str,
    ) -> Result<()> {
        let AggregateChunk {
            rows,
            arguments,
            filters,
            selection,
            variable,
        } = chunk;
        if self.global_accumulators.is_some() {
            return self.apply_global(arguments, filters, name);
        }
        let state = self.state.clone();
        let mut state = state.lock().unwrap_or_else(PoisonError::into_inner);
        let groups = self.route_groups(&mut state, keys, rows, selection, check)?;
        self.grow(&mut state)?;
        let mut partial = self.partial.take().expect("partial aggregate state");
        let indices = self.rank_groups(&mut state, &mut partial, groups, selection, name)?;
        Self::observe_variable(&mut partial, arguments, filters, selection, variable, name)?;
        Self::seed(&state, &mut partial, name)?;
        partial.update(arguments, filters, &indices, partial.slots.len(), name)?;
        self.partial = Some(partial);
        Ok(())
    }

    pub(super) fn global_states(&self) -> Vec<Vec<ScalarValue>> {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        (0..state.aggregates.len())
            .map(|aggregate| state.state(aggregate, GroupId::new(0).expect("global slot")))
            .collect()
    }

    pub(super) fn touch_global(&mut self) -> Result<()> {
        let state = self.state.clone();
        let mut state = state.lock().unwrap_or_else(PoisonError::into_inner);
        self.touch(&mut state, GroupId::new(0)?)
    }

    pub(super) fn set_global(
        &mut self,
        aggregate: usize,
        values: Vec<ScalarValue>,
        result: ScalarValue,
    ) -> Result<()> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.set_state(aggregate, GroupId::new(0)?, values, result)
    }

    pub(super) async fn finish(
        &mut self,
        aggregates: &[Arc<AggregateFunctionExpr>],
        check: &mut (dyn FnMut() -> Result<()> + Send),
        name: &str,
        progress: &mut (dyn FnMut() + Send),
    ) -> Result<()> {
        if self.global_accumulators.is_some() {
            return self.finish_global(check, progress, name);
        }
        let Some(partial) = self.partial.take() else {
            return Ok(());
        };
        self.finish_partial(aggregates, partial, check, name, progress)
            .await
    }

    async fn finish_partial(
        &mut self,
        aggregates: &[Arc<AggregateFunctionExpr>],
        mut partial: PartialGroups,
        check: &mut (dyn FnMut() -> Result<()> + Send),
        name: &str,
        progress: &mut (dyn FnMut() + Send),
    ) -> Result<()> {
        {
            let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            Self::seed_integer_history(&state, &mut partial, name)?;
        }
        let states = partial.emit_states(name)?;
        let count_flags: Vec<bool> = aggregates
            .iter()
            .map(|expr| is_direct_count(expr))
            .collect();
        let total = partial.slots.len();
        for chunk_start in (0..total).step_by(128) {
            Self::finish_checkpoint(chunk_start, check).await?;
            let chunk_end = (chunk_start + 128).min(total);
            let ctx = MergeChunkCtx {
                partial: &partial,
                aggregates,
                count_flags: &count_flags,
                states: &states,
                name,
            };
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            for rank in chunk_start..chunk_end {
                let slot = partial.slots[rank];
                Self::merge_emitted_rank_locked(&mut state, &ctx, slot, rank)?;
                progress();
            }
        }
        Ok(())
    }

    async fn finish_checkpoint(
        rank: usize,
        check: &mut (dyn FnMut() -> Result<()> + Send),
    ) -> Result<()> {
        if !rank.is_multiple_of(128) {
            return Ok(());
        }
        if rank != 0 {
            tokio::task::yield_now().await;
        }
        check()
    }

    fn merge_emitted_rank_locked(
        state: &mut State,
        ctx: &MergeChunkCtx<'_>,
        slot: usize,
        rank: usize,
    ) -> Result<()> {
        let group = GroupId::new(slot)?;
        for (index, arrays) in ctx.states.iter().enumerate() {
            if ctx.count_flags[index] && try_merge_direct_count(state, index, group, arrays, rank) {
                continue;
            }
            Self::merge_rank(
                state,
                ctx.partial,
                ctx.aggregates[index].as_ref(),
                group,
                RankMerge {
                    index,
                    arrays,
                    rank,
                },
                ctx.name,
            )?;
        }
        Ok(())
    }

    pub(super) fn group_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .groups
    }

    pub(super) fn first_key(&self, slot: usize) -> Result<Arc<[u8]>> {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        match &state.keys {
            Some(keys) => Ok(keys.canonical(GroupId::new(slot)?)),
            None if slot == 0 && state.groups == 1 => Ok(state.global_key.clone()),
            None => Err(df_error("keyed aggregate", "global group slot is invalid")),
        }
    }

    pub(super) fn record(
        &self,
        start: usize,
        end: usize,
        schema: SchemaRef,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<RecordBatch> {
        check()?;
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .record(start, end, None, schema, false)
    }

    pub(super) fn dirty_output_chunks(&self) -> std::collections::BTreeSet<usize> {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let mut chunks = std::collections::BTreeSet::new();
        for idx in 0..self.undo.len() {
            if self.undo.changed(idx, &state) {
                chunks.insert(self.undo.groups[idx].index() / CHUNK_ROWS);
            }
        }
        for group in self
            .affected
            .iter()
            .filter(|group| group.index() >= self.old_groups)
        {
            chunks.insert(group.index() / CHUNK_ROWS);
        }
        chunks
    }

    pub(super) fn output_charge(&self) -> Result<usize> {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .snapshot_output_charge(None)
    }

    #[cfg(test)]
    pub(super) fn affected_count(&self) -> usize {
        self.affected.len()
    }

    #[cfg(test)]
    pub(super) fn partial_count(&self) -> usize {
        self.partial
            .as_ref()
            .map_or(0, |partial| partial.slots.len())
    }

    pub(super) fn changes_state(&self) -> bool {
        !self.affected.is_empty()
    }

    pub(super) fn commit(mut self) -> Committed {
        self.settle(true);
        Committed {
            affected: std::mem::take(&mut self.affected),
        }
    }

    fn ensure_global(&mut self, state: &mut State) -> Result<()> {
        if state.groups == 0 {
            state.grow(1)?;
            state.groups = 1;
        }
        state.marks.resize(state.groups, 0);
        self.ranks.resize(state.groups, None);
        self.touch(state, GroupId::new(0)?)
    }

    fn grow(&mut self, state: &mut State) -> Result<()> {
        let groups = state.keys.as_ref().map_or(state.groups, KeyStore::len);
        if groups != state.groups {
            state.grow(groups)?;
            state.groups = groups;
        }
        self.ranks.resize(groups, None);
        Ok(())
    }

    fn rank(
        &mut self,
        group: GroupId,
        state: &mut State,
        partial: &mut PartialGroups,
        name: &str,
    ) -> Result<usize> {
        if let Some(rank) = self.ranks[group.index()] {
            return Ok(rank);
        }
        let rank = partial.add_slot(group.index(), name)?;
        self.ranks[group.index()] = Some(rank);
        self.touch(state, group)?;
        Ok(rank)
    }

    fn record_existing_touch(&mut self, state: &mut State, group: GroupId) -> Result<()> {
        if let Some(keys) = &mut state.keys {
            keys.acquire(group)?;
            self.leased.push(group);
        }
        self.undo.push_group(state, group);
        Ok(())
    }

    fn touch(&mut self, state: &mut State, group: GroupId) -> Result<()> {
        if state.marks[group.index()] == self.generation {
            return Ok(());
        }
        let existing = group.index() < self.old_groups;
        let charge = if existing {
            UndoLog::charge(state, group)
        } else {
            size_of::<GroupId>()
        };
        self.undo_reservation
            .try_grow(charge)
            .map_err(|error| df_error("keyed aggregate", error))?;
        state.marks[group.index()] = self.generation;
        self.affected.push(group);
        if existing {
            self.record_existing_touch(state, group)?;
        }
        Ok(())
    }

    fn observe_variable(
        partial: &mut PartialGroups,
        arguments: &[Vec<ArrayRef>],
        filters: &[Option<&BooleanArray>],
        selection: Option<&BooleanArray>,
        variable: &[usize],
        name: &str,
    ) -> Result<()> {
        let mut growth = 0usize;
        for &aggregate in variable {
            for row in 0..arguments[aggregate][0].len() {
                let selected =
                    selection.is_none_or(|selection| predicate::selected(selection, row));
                let filtered = filters
                    .get(aggregate)
                    .copied()
                    .flatten()
                    .is_none_or(|filter| predicate::selected(filter, row));
                if selected && filtered {
                    let width = variable_extrema::array_bytes(&arguments[aggregate][0], row);
                    growth = growth
                        .checked_add(width)
                        .ok_or_else(|| df_error(name, "variable aggregate charge overflowed"))?;
                }
            }
        }
        partial.reserve_variable(growth, name)
    }

    fn seed(state: &State, partial: &mut PartialGroups, name: &str) -> Result<()> {
        let start = partial.seeded;
        let total = partial.slots.len();
        if start == total {
            return Ok(());
        }
        for index in 0..partial.accumulators.len() {
            if partial.sequential[index] {
                seed_aggregate_range(state, partial, index, start, total, name)?;
            }
        }
        partial.seeded = total;
        Ok(())
    }

    fn seed_integer_history(state: &State, partial: &mut PartialGroups, name: &str) -> Result<()> {
        let total = partial.slots.len();
        for index in 0..partial.accumulators.len() {
            if partial.accumulators[index].integer_sum() {
                seed_aggregate_range(state, partial, index, 0, total, name)?;
            }
        }
        partial.check_size(name)
    }

    fn merge_rank(
        state: &mut State,
        partial: &PartialGroups,
        expression: &AggregateFunctionExpr,
        group: GroupId,
        merge: RankMerge<'_>,
        name: &str,
    ) -> Result<()> {
        let RankMerge {
            index,
            arrays,
            rank,
        } = merge;
        if partial.sequential[index] || partial.accumulators[index].integer_sum() {
            return Self::merge_sequential_rank(state, partial, index, group, arrays, rank, name);
        }
        Self::merge_accumulator_rank(state, expression, index, group, arrays, rank, name)
    }

    fn merge_sequential_rank(
        state: &mut State,
        partial: &PartialGroups,
        index: usize,
        group: GroupId,
        arrays: &[ArrayRef],
        rank: usize,
        name: &str,
    ) -> Result<()> {
        if arrays.iter().all(Array::is_empty) {
            return Ok(());
        }
        if !partial.accumulators[index].ordered_last()
            && try_merge_sequential_typed(state, index, group, arrays, rank)
        {
            return Ok(());
        }
        let values = scalars(arrays, rank, name)?;
        let result = partial.rank_result(index, &values, name)?;
        state.set_state(index, group, values, result)
    }

    fn merge_accumulator_rank(
        state: &mut State,
        expression: &AggregateFunctionExpr,
        index: usize,
        group: GroupId,
        arrays: &[ArrayRef],
        rank: usize,
        name: &str,
    ) -> Result<()> {
        let mut accumulator =
            Self::rank_accumulator(state, expression, index, group, arrays, rank, name)?;
        let values = accumulator.state().map_err(|error| df_error(name, error))?;
        let result = Self::merged_rank_result(state, expression, &mut *accumulator, &values, name)?;
        state.set_state(index, group, values, result)
    }

    fn rank_accumulator(
        state: &State,
        expression: &AggregateFunctionExpr,
        index: usize,
        group: GroupId,
        arrays: &[ArrayRef],
        rank: usize,
        name: &str,
    ) -> Result<Box<dyn super::Accumulator>> {
        let mut accumulator = expression
            .create_accumulator()
            .map_err(|error| df_error(name, error))?;
        if state.initialized(index, group) {
            let previous = state.state(index, group);
            merge(&mut *accumulator, &previous, name)?;
        }
        let arrays = arrays
            .iter()
            .filter(|array| !array.is_empty())
            .map(|array| array.slice(rank, 1))
            .collect::<Vec<_>>();
        if !arrays.is_empty() {
            accumulator
                .merge_batch(&arrays)
                .map_err(|error| df_error(name, error))?;
        }
        Ok(accumulator)
    }

    fn merged_rank_result(
        state: &State,
        expression: &AggregateFunctionExpr,
        accumulator: &mut dyn super::Accumulator,
        values: &[ScalarValue],
        name: &str,
    ) -> Result<ScalarValue> {
        if state.keys.is_some() && expression.fun().name() == "avg" {
            native_grouped_result(expression, values, name)
        } else {
            accumulator
                .evaluate()
                .map_err(|error| df_error(name, error))
        }
    }

    fn restore_record(
        &mut self,
        record: &RecordBatch,
        spec: &RestoreSpec<'_>,
        seen: &mut std::collections::BTreeSet<GroupId>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        for start in (0..record.num_rows()).step_by(MORSEL_ROWS) {
            check()?;
            let rows = MORSEL_ROWS.min(record.num_rows() - start);
            let chunk = record.slice(start, rows);
            self.restore_chunk(&chunk, spec, seen, check)?;
        }
        if record.num_rows() == 0 {
            check()?;
        }
        Ok(())
    }

    fn restore_chunk(
        &mut self,
        chunk: &RecordBatch,
        spec: &RestoreSpec<'_>,
        seen: &mut std::collections::BTreeSet<GroupId>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        let keys = chunk.columns()[..spec.key_count].to_vec();
        let state = self.state.clone();
        let mut state = state.lock().unwrap_or_else(PoisonError::into_inner);
        let groups = self.route_groups(&mut state, &keys, chunk.num_rows(), None, check)?;
        self.grow(&mut state)?;
        for (row, group) in groups.into_iter().enumerate() {
            self.restore_group(&mut state, chunk, row, group, spec, seen)?;
        }
        Ok(())
    }

    fn restore_group(
        &mut self,
        state: &mut State,
        chunk: &RecordBatch,
        row: usize,
        group: GroupId,
        spec: &RestoreSpec<'_>,
        seen: &mut std::collections::BTreeSet<GroupId>,
    ) -> Result<()> {
        self.validate_restore_group(seen, group, spec.replace)?;
        self.touch(state, group)?;
        let mut column = spec.key_count;
        for index in 0..spec.aggregates.len() {
            column += spec.restore_aggregate(state, chunk, row, group, index, column)?;
        }
        Ok(())
    }

    fn validate_restore_group(
        &self,
        seen: &mut std::collections::BTreeSet<GroupId>,
        group: GroupId,
        replace: bool,
    ) -> Result<()> {
        if !seen.insert(group) || (group.index() < self.old_groups && !replace) {
            return Err(df_error(
                "keyed aggregate",
                "native state contains duplicate keys",
            ));
        }
        Ok(())
    }

    fn settle(&mut self, commit: bool) {
        if !self.active {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if !commit {
            self.undo.restore_all(&mut state);
            state.truncate(self.old_groups);
            state.reservation.resize(self.charge_cut);
            if let (Some(keys), Some(cut)) = (&mut state.keys, self.cut) {
                keys.rollback(cut);
            }
        }
        for group in self.leased.drain(..) {
            if let Some(keys) = &mut state.keys {
                let _ = keys.release(group);
            }
        }
        state.active = false;
        self.active = false;
    }
}

impl Drop for Transaction {
    fn drop(&mut self) {
        self.settle(false);
    }
}

impl RestoreSpec<'_> {
    fn restore_aggregate(
        &self,
        state: &mut State,
        chunk: &RecordBatch,
        row: usize,
        group: GroupId,
        index: usize,
        column: usize,
    ) -> Result<usize> {
        let expression = &self.aggregates[index];
        let width = expression
            .state_fields()
            .map_err(|error| df_error("keyed aggregate", error))?
            .len();
        let values = scalars(
            &chunk.columns()[column..column + width],
            row,
            "keyed aggregate",
        )?;
        let result = restored_result(
            index,
            expression.as_ref(),
            &values,
            state.keys.is_some(),
            self.global,
            self.sequential,
            "keyed aggregate",
        )?;
        state.set_state(index, group, values, result)?;
        Ok(width)
    }
}

impl AggregateState {
    fn new(expression: &AggregateFunctionExpr) -> Result<Self> {
        let fields = expression
            .state_fields()
            .map_err(|error| df_error("keyed aggregate", error))?;
        let states = fields
            .iter()
            .map(StateColumn::new)
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            states,
            result: StateColumn::new(&expression.field())?,
            initialized: Vec::new(),
        })
    }

    fn fixed_output_row_charge(aggregates: &[Self]) -> Option<usize> {
        aggregates
            .iter()
            .flat_map(|aggregate| {
                aggregate
                    .states
                    .iter()
                    .chain(std::iter::once(&aggregate.result))
            })
            .try_fold(0usize, |width, column| {
                width.checked_add(column.fixed_output_charge()?)
            })
    }

    fn grow(&mut self, groups: usize) {
        for column in &mut self.states {
            column.grow(groups);
        }
        self.result.grow(groups);
        self.initialized.resize(groups, false);
    }

    fn truncate(&mut self, groups: usize) {
        for column in &mut self.states {
            column.truncate(groups);
        }
        self.result.truncate(groups);
        self.initialized.truncate(groups);
    }
}

impl StateColumn {
    fn new(field: &FieldRef) -> Result<Self> {
        let null = ScalarValue::try_from(field.data_type())
            .map_err(|error| df_error("keyed aggregate", error))?;
        Ok(match null {
            ScalarValue::Int64(_) => Self::Int64(Vec::new()),
            ScalarValue::UInt64(_) => Self::UInt64(Vec::new()),
            ScalarValue::Float64(_) => Self::Float64(Vec::new()),
            _ => Self::Scalars {
                null,
                values: Vec::new(),
            },
        })
    }

    fn empty_like(&self) -> Self {
        match self {
            Self::Int64(_) => Self::Int64(Vec::new()),
            Self::UInt64(_) => Self::UInt64(Vec::new()),
            Self::Float64(_) => Self::Float64(Vec::new()),
            Self::Scalars { null, .. } => Self::Scalars {
                null: null.clone(),
                values: Vec::new(),
            },
        }
    }

    fn grow(&mut self, groups: usize) {
        match self {
            Self::Int64(values) => values.resize(groups, None),
            Self::UInt64(values) => values.resize(groups, None),
            Self::Float64(values) => values.resize(groups, None),
            Self::Scalars { null, values } => values.resize(groups, null.clone()),
        }
    }

    fn truncate(&mut self, groups: usize) {
        match self {
            Self::Int64(values) => values.truncate(groups),
            Self::UInt64(values) => values.truncate(groups),
            Self::Float64(values) => values.truncate(groups),
            Self::Scalars { values, .. } => values.truncate(groups),
        }
    }

    fn get(&self, slot: usize) -> Cow<'_, ScalarValue> {
        match self {
            Self::Int64(values) => Cow::Owned(ScalarValue::Int64(values[slot])),
            Self::UInt64(values) => Cow::Owned(ScalarValue::UInt64(values[slot])),
            Self::Float64(values) => Cow::Owned(ScalarValue::Float64(values[slot])),
            Self::Scalars { values, .. } => Cow::Borrowed(&values[slot]),
        }
    }

    fn set(&mut self, slot: usize, value: ScalarValue) -> bool {
        match (self, value) {
            (Self::Int64(values), ScalarValue::Int64(value)) => values[slot] = value,
            (Self::UInt64(values), ScalarValue::UInt64(value)) => values[slot] = value,
            (Self::Float64(values), ScalarValue::Float64(value)) => values[slot] = value,
            (Self::Scalars { null, values }, value) if value.data_type() == null.data_type() => {
                values[slot] = value;
            }
            _ => return false,
        }
        true
    }

    fn push_from(&mut self, src: &Self, slot: usize) {
        match (self, src) {
            (Self::Int64(dst), Self::Int64(src)) => dst.push(src[slot]),
            (Self::UInt64(dst), Self::UInt64(src)) => dst.push(src[slot]),
            (Self::Float64(dst), Self::Float64(src)) => dst.push(src[slot]),
            (Self::Scalars { values: dst, .. }, Self::Scalars { values: src, .. }) => {
                dst.push(src[slot].clone());
            }
            _ => unreachable!("undo column matches state column type"),
        }
    }

    fn restore_slot(&self, undo_idx: usize, dst: &mut Self, dst_slot: usize) {
        match (self, dst) {
            (Self::Int64(src), Self::Int64(dst)) => dst[dst_slot] = src[undo_idx],
            (Self::UInt64(src), Self::UInt64(dst)) => dst[dst_slot] = src[undo_idx],
            (Self::Float64(src), Self::Float64(dst)) => dst[dst_slot] = src[undo_idx],
            (Self::Scalars { values: src, .. }, Self::Scalars { values: dst, .. }) => {
                dst[dst_slot] = src[undo_idx].clone();
            }
            _ => unreachable!("undo column matches state column type"),
        }
    }

    fn eq_slot(&self, a: usize, other: &Self, b: usize) -> bool {
        match (self, other) {
            (Self::Int64(l), Self::Int64(r)) => l[a] == r[b],
            (Self::UInt64(l), Self::UInt64(r)) => l[a] == r[b],
            (Self::Float64(l), Self::Float64(r)) => {
                ScalarValue::Float64(l[a]) == ScalarValue::Float64(r[b])
            }
            (Self::Scalars { values: l, .. }, Self::Scalars { values: r, .. }) => l[a] == r[b],
            _ => false,
        }
    }

    pub(super) fn visible_eq_slot(&self, a: usize, other: &Self, b: usize) -> bool {
        match (self, other) {
            (Self::Int64(l), Self::Int64(r)) => l[a] == r[b],
            (Self::UInt64(l), Self::UInt64(r)) => l[a] == r[b],
            (Self::Float64(l), Self::Float64(r)) => f64_bits_eq(l[a], r[b]),
            (Self::Scalars { values: l, .. }, Self::Scalars { values: r, .. }) => {
                super::visible_scalar_eq(&l[a], &r[b])
            }
            _ => false,
        }
    }

    fn is_present(&self, slot: usize) -> bool {
        match self {
            Self::Int64(values) => values[slot].is_some(),
            Self::UInt64(values) => values[slot].is_some(),
            Self::Float64(values) => values[slot].is_some(),
            Self::Scalars { values, .. } => !values[slot].is_null(),
        }
    }

    fn scalar_size(&self, slot: usize) -> usize {
        match self {
            Self::Int64(_) | Self::UInt64(_) | Self::Float64(_) => size_of::<ScalarValue>(),
            Self::Scalars { values, .. } => values[slot].size(),
        }
    }

    fn export_value(&self, slot: usize) -> ExportValue<'_> {
        match self.get(slot) {
            Cow::Borrowed(ScalarValue::Utf8(value)) => ExportValue::Utf8(value.as_deref()),
            Cow::Borrowed(ScalarValue::LargeUtf8(value)) => {
                ExportValue::LargeUtf8(value.as_deref())
            }
            value => ExportValue::Scalar(value.into_owned()),
        }
    }

    fn fixed_output_charge(&self) -> Option<usize> {
        let charge = size_of::<ScalarValue>() + OUTPUT_SCALAR_OVERHEAD;
        let Self::Scalars { null, .. } = self else {
            return Some(charge);
        };
        // These ScalarValue variants charge only their inline size for present values and nulls.
        matches!(
            null,
            ScalarValue::Null
                | ScalarValue::Boolean(_)
                | ScalarValue::Int8(_)
                | ScalarValue::Int16(_)
                | ScalarValue::Int32(_)
                | ScalarValue::Int64(_)
                | ScalarValue::UInt8(_)
                | ScalarValue::UInt16(_)
                | ScalarValue::UInt32(_)
                | ScalarValue::UInt64(_)
                | ScalarValue::Float16(_)
                | ScalarValue::Float32(_)
                | ScalarValue::Float64(_)
                | ScalarValue::Decimal32(..)
                | ScalarValue::Decimal64(..)
                | ScalarValue::Decimal128(..)
                | ScalarValue::Decimal256(..)
        )
        .then_some(charge)
    }

    fn array(&self, groups: &[GroupId]) -> Result<ArrayRef> {
        match self {
            Self::Int64(values) => Ok(Arc::new(
                groups
                    .iter()
                    .map(|group| values[group.index()])
                    .collect::<datafusion::arrow::array::Int64Array>(),
            )),
            Self::UInt64(values) => Ok(Arc::new(
                groups
                    .iter()
                    .map(|group| values[group.index()])
                    .collect::<datafusion::arrow::array::UInt64Array>(),
            )),
            Self::Float64(values) => Ok(Arc::new(
                groups
                    .iter()
                    .map(|group| values[group.index()])
                    .collect::<datafusion::arrow::array::Float64Array>(),
            )),
            Self::Scalars { null, .. } if groups.is_empty() => {
                Ok(datafusion::arrow::array::new_empty_array(&null.data_type()))
            }
            Self::Scalars { values, .. } => {
                ScalarValue::iter_to_array(groups.iter().map(|group| values[group.index()].clone()))
                    .map_err(|error| df_error("keyed aggregate", error))
            }
        }
    }

    fn seed_array(&self, slots: &[usize]) -> Result<ArrayRef> {
        match self {
            Self::Int64(values) => Ok(Arc::new(
                slots
                    .iter()
                    .map(|&slot| values[slot])
                    .collect::<datafusion::arrow::array::Int64Array>(),
            )),
            Self::UInt64(values) => Ok(Arc::new(
                slots
                    .iter()
                    .map(|&slot| values[slot])
                    .collect::<datafusion::arrow::array::UInt64Array>(),
            )),
            Self::Float64(values) => Ok(Arc::new(
                slots
                    .iter()
                    .map(|&slot| values[slot])
                    .collect::<datafusion::arrow::array::Float64Array>(),
            )),
            Self::Scalars { values, .. } => {
                ScalarValue::iter_to_array(slots.iter().map(|&slot| values[slot].clone()))
                    .map_err(|error| df_error("keyed aggregate", error))
            }
        }
    }

    pub(super) fn version_array(
        &self,
        undo: Option<&Self>,
        versions: &[(GroupId, Option<usize>)],
    ) -> Result<ArrayRef> {
        match self {
            Self::Int64(cur) => Ok(Arc::new(
                versions
                    .iter()
                    .map(|&(g, u)| pick_version(cur, undo.and_then(Self::as_i64), g, u))
                    .collect::<datafusion::arrow::array::Int64Array>(),
            )),
            Self::UInt64(cur) => Ok(Arc::new(
                versions
                    .iter()
                    .map(|&(g, u)| pick_version(cur, undo.and_then(Self::as_u64), g, u))
                    .collect::<datafusion::arrow::array::UInt64Array>(),
            )),
            Self::Float64(cur) => Ok(Arc::new(
                versions
                    .iter()
                    .map(|&(g, u)| pick_version(cur, undo.and_then(Self::as_f64), g, u))
                    .collect::<datafusion::arrow::array::Float64Array>(),
            )),
            Self::Scalars { .. } => self.scalar_version_array(undo, versions),
        }
    }

    fn as_i64(&self) -> Option<&[Option<i64>]> {
        match self {
            Self::Int64(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<&[Option<u64>]> {
        match self {
            Self::UInt64(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<&[Option<f64>]> {
        match self {
            Self::Float64(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn scalar_version_array(
        &self,
        undo: Option<&Self>,
        versions: &[(GroupId, Option<usize>)],
    ) -> Result<ArrayRef> {
        let iter = versions.iter().map(|&(g, u)| {
            u.and_then(|idx| undo.map(|col| col.get(idx).into_owned()))
                .unwrap_or_else(|| self.get(g.index()).into_owned())
        });
        ScalarValue::iter_to_array(iter).map_err(|error| df_error("keyed aggregate", error))
    }
}

impl State {
    pub(super) fn export_value(
        &self,
        group: GroupId,
        column: WireColumn,
    ) -> Result<ExportValue<'_>> {
        match column {
            WireColumn::Key(index) => self
                .keys
                .as_ref()
                .ok_or_else(|| df_error("keyed export", "missing key columns"))?
                .export_value(group, index),
            WireColumn::Aggregate(aggregate, field) => {
                Ok(self.aggregates[aggregate].states[field].export_value(group.index()))
            }
        }
    }

    fn grow(&mut self, groups: usize) -> Result<()> {
        let new = groups.saturating_sub(self.groups);
        let width = self.aggregates.iter().try_fold(
            self.group_charge + size_of::<u64>(),
            |width: usize, aggregate| -> Result<usize> {
                let fields = aggregate.states.len() + 1;
                width
                    .checked_add(fields * size_of::<ScalarValue>() + size_of::<bool>())
                    .ok_or_else(|| df_error("keyed aggregate", "typed state width overflowed"))
            },
        )?;
        let charge = new
            .checked_mul(width)
            .ok_or_else(|| df_error("keyed aggregate", "typed state charge overflowed"))?;
        self.reservation
            .try_grow(charge)
            .map_err(|error| df_error("keyed aggregate", error))?;
        for aggregate in &mut self.aggregates {
            aggregate.grow(groups);
        }
        self.marks.resize(groups, 0);
        Ok(())
    }

    fn truncate(&mut self, groups: usize) {
        self.groups = groups;
        for aggregate in &mut self.aggregates {
            aggregate.truncate(groups);
        }
        self.marks.truncate(groups);
    }

    fn initialized(&self, aggregate: usize, group: GroupId) -> bool {
        self.aggregates[aggregate].initialized[group.index()]
    }

    fn state(&self, aggregate: usize, group: GroupId) -> Vec<ScalarValue> {
        if !self.initialized(aggregate, group) {
            return Vec::new();
        }
        self.aggregates[aggregate]
            .states
            .iter()
            .map(|column| column.get(group.index()).into_owned())
            .collect()
    }

    fn set_state(
        &mut self,
        aggregate: usize,
        group: GroupId,
        values: Vec<ScalarValue>,
        result: ScalarValue,
    ) -> Result<()> {
        let target = &mut self.aggregates[aggregate];
        if target.states.len() != values.len() {
            return Err(df_error("keyed aggregate", "aggregate state width differs"));
        }
        for (column, value) in target.states.iter_mut().zip(values) {
            if !column.set(group.index(), value) {
                return Err(df_error("keyed aggregate", "aggregate state type differs"));
            }
        }
        if !target.result.set(group.index(), result) {
            return Err(df_error("keyed aggregate", "aggregate result type differs"));
        }
        target.initialized[group.index()] = true;
        Ok(())
    }

    fn record(
        &self,
        start: usize,
        end: usize,
        slots: Option<&[usize]>,
        schema: SchemaRef,
        state: bool,
    ) -> Result<RecordBatch> {
        if start == end {
            return Ok(RecordBatch::new_empty(schema));
        }
        let groups = (start..end)
            .map(|row| GroupId::new(slots.map_or(row, |slots| slots[row])))
            .collect::<Result<Vec<_>>>()?;
        let mut columns = match &self.keys {
            Some(keys) => keys.columns(&groups)?,
            None => Vec::new(),
        };
        self.append_aggregate_columns(&mut columns, &groups, state)?;
        RecordBatch::try_new(schema, columns).map_err(|error| df_error("keyed aggregate", error))
    }

    fn append_aggregate_columns(
        &self,
        columns: &mut Vec<ArrayRef>,
        groups: &[GroupId],
        state: bool,
    ) -> Result<()> {
        if state {
            self.append_state_columns(columns, groups)
        } else {
            self.append_result_columns(columns, groups)
        }
    }

    fn append_state_columns(&self, columns: &mut Vec<ArrayRef>, groups: &[GroupId]) -> Result<()> {
        for aggregate in &self.aggregates {
            for column in &aggregate.states {
                columns.push(column.array(groups)?);
            }
        }
        Ok(())
    }

    fn append_result_columns(&self, columns: &mut Vec<ArrayRef>, groups: &[GroupId]) -> Result<()> {
        for aggregate in &self.aggregates {
            columns.push(aggregate.result.array(groups)?);
        }
        Ok(())
    }

    fn records(
        &self,
        slots: Option<&[usize]>,
        schema: SchemaRef,
        state: bool,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<RecordBatch>> {
        let count = slots.map_or(self.groups, <[usize]>::len);
        if count == 0 {
            check()?;
            return Ok(vec![RecordBatch::new_empty(schema)]);
        }
        let mut records = Vec::with_capacity(count.div_ceil(CHUNK_ROWS));
        for start in (0..count).step_by(CHUNK_ROWS) {
            check()?;
            let end = count.min(start + CHUNK_ROWS);
            records.push(self.record(start, end, slots, schema.clone(), state)?);
        }
        Ok(records)
    }

    fn snapshot_output_charge(&self, slots: Option<&[usize]>) -> Result<usize> {
        if let Some(keys) = &self.keys
            && keys.len() == self.groups
            && let Some(row_charge) = AggregateState::fixed_output_row_charge(&self.aggregates)
        {
            let key_bytes = match slots {
                None => keys.full_output_charge(),
                Some(slots) => keys.selected_output_charge(slots)?,
            };
            return slots
                .map_or(self.groups, <[usize]>::len)
                .checked_mul(row_charge)
                .and_then(|bytes| key_bytes.checked_add(bytes))
                .ok_or_else(|| df_error("keyed aggregate", "output charge overflowed"));
        }
        self.output_charge(slots)
    }

    // Variable-width aggregate columns require individual value charges.
    #[inline(never)]
    fn output_charge(&self, slots: Option<&[usize]>) -> Result<usize> {
        let count = slots.map_or(self.groups, <[usize]>::len);
        let groups = (0..count)
            .map(|row| GroupId::new(slots.map_or(row, |slots| slots[row])))
            .collect::<Result<Vec<_>>>()?;
        let keys = match &self.keys {
            Some(keys) => keys.output_charge(&groups)?,
            None => 0,
        };
        groups.iter().try_fold(keys, |total, group| {
            let mut values = self.aggregates.iter().flat_map(|aggregate| {
                aggregate
                    .states
                    .iter()
                    .chain(std::iter::once(&aggregate.result))
            });
            values.try_fold(total, |total, column| {
                total
                    .checked_add(column.get(group.index()).size())
                    .and_then(|total| total.checked_add(OUTPUT_SCALAR_OVERHEAD))
                    .ok_or_else(|| df_error("keyed aggregate", "output charge overflowed"))
            })
        })
    }
}

impl UndoLog {
    fn empty() -> Self {
        Self {
            groups: Vec::new(),
            states: Vec::new(),
            results: Vec::new(),
            initialized: Vec::new(),
        }
    }

    pub(super) fn len(&self) -> usize {
        self.groups.len()
    }

    fn ensure_columns(&mut self, state: &State) {
        if !self.results.is_empty() || state.aggregates.is_empty() {
            return;
        }
        self.states = state
            .aggregates
            .iter()
            .map(|agg| agg.states.iter().map(StateColumn::empty_like).collect())
            .collect();
        self.results = state
            .aggregates
            .iter()
            .map(|agg| agg.result.empty_like())
            .collect();
        self.initialized = (0..state.aggregates.len()).map(|_| Vec::new()).collect();
    }

    fn charge(state: &State, group: GroupId) -> usize {
        const UNDO_GROUP_OVERHEAD: usize = size_of::<GroupId>() * 2 + 3 * size_of::<Vec<u8>>();
        let slot = group.index();
        state.aggregates.iter().fold(
            UNDO_GROUP_OVERHEAD + state.group_charge,
            |charge, aggregate| {
                aggregate
                    .states
                    .iter()
                    .map(|column| column.scalar_size(slot))
                    .chain(std::iter::once(aggregate.result.scalar_size(slot)))
                    .fold(charge, usize::saturating_add)
            },
        )
    }

    fn push_group(&mut self, state: &State, group: GroupId) {
        self.ensure_columns(state);
        let slot = group.index();
        self.groups.push(group);
        for (agg_idx, agg) in state.aggregates.iter().enumerate() {
            for (f_idx, col) in agg.states.iter().enumerate() {
                self.states[agg_idx][f_idx].push_from(col, slot);
            }
            self.results[agg_idx].push_from(&agg.result, slot);
            self.initialized[agg_idx].push(agg.initialized[slot]);
        }
    }

    fn changed(&self, idx: usize, state: &State) -> bool {
        let slot = self.groups[idx].index();
        for (agg_idx, agg) in state.aggregates.iter().enumerate() {
            if agg.initialized[slot] != self.initialized[agg_idx][idx] {
                return true;
            }
            if !agg.result.eq_slot(slot, &self.results[agg_idx], idx) {
                return true;
            }
            if agg
                .states
                .iter()
                .enumerate()
                .any(|(f_idx, col)| !col.eq_slot(slot, &self.states[agg_idx][f_idx], idx))
            {
                return true;
            }
        }
        false
    }

    fn restore_all(&mut self, state: &mut State) {
        for idx in (0..self.groups.len()).rev() {
            let slot = self.groups[idx].index();
            for (agg_idx, agg) in state.aggregates.iter_mut().enumerate() {
                for (f_idx, col) in agg.states.iter_mut().enumerate() {
                    self.states[agg_idx][f_idx].restore_slot(idx, col, slot);
                }
                self.results[agg_idx].restore_slot(idx, &mut agg.result, slot);
                agg.initialized[slot] = self.initialized[agg_idx][idx];
            }
        }
        self.groups.clear();
        for cols in &mut self.states {
            for col in cols {
                col.truncate(0);
            }
        }
        for col in &mut self.results {
            col.truncate(0);
        }
        for init in &mut self.initialized {
            init.clear();
        }
    }
}

fn is_direct_count(expression: &AggregateFunctionExpr) -> bool {
    expression.fun().name() == "count"
        && !expression.is_distinct()
        && expression.order_bys().is_empty()
        && expression.field().data_type() == &datafusion::arrow::datatypes::DataType::Int64
}

#[inline]
fn f64_bits_eq(left: Option<f64>, right: Option<f64>) -> bool {
    match (left, right) {
        (Some(x), Some(y)) => x.to_bits() == y.to_bits(),
        (None, None) => true,
        _ => false,
    }
}

#[inline]
fn pick_version<T: Copy>(
    cur: &[Option<T>],
    prev: Option<&[Option<T>]>,
    group: GroupId,
    undo_idx: Option<usize>,
) -> Option<T> {
    undo_idx
        .and_then(|idx| prev.map(|p| p[idx]))
        .unwrap_or(cur[group.index()])
}

fn direct_count_delta(arrays: &[ArrayRef], rank: usize) -> Option<i64> {
    let [array] = arrays else {
        return None;
    };
    let deltas = array
        .as_any()
        .downcast_ref::<datafusion::arrow::array::Int64Array>()?;
    (rank < deltas.len() && deltas.is_valid(rank)).then(|| deltas.value(rank))
}

fn try_merge_direct_count(
    state: &mut State,
    index: usize,
    group: GroupId,
    arrays: &[ArrayRef],
    rank: usize,
) -> bool {
    let Some(delta) = direct_count_delta(arrays, rank) else {
        return false;
    };
    let slot = group.index();
    let agg = &mut state.aggregates[index];
    let ([StateColumn::Int64(state_vals)], StateColumn::Int64(result_vals)) =
        (agg.states.as_mut_slice(), &mut agg.result)
    else {
        return false;
    };
    let base = if agg.initialized[slot] {
        state_vals[slot].unwrap_or(0)
    } else {
        0
    };
    let Some(total) = base.checked_add(delta) else {
        return false;
    };
    state_vals[slot] = Some(total);
    result_vals[slot] = Some(total);
    agg.initialized[slot] = true;
    true
}

fn try_merge_sequential_typed(
    state: &mut State,
    index: usize,
    group: GroupId,
    arrays: &[ArrayRef],
    rank: usize,
) -> bool {
    let slot = group.index();
    let agg = &mut state.aggregates[index];
    match arrays {
        [arr] => merge_single_typed_state(agg, slot, arr, rank),
        [cnt_arr, sum_arr] => merge_avg_f64_state(agg, slot, cnt_arr, sum_arr, rank),
        _ => false,
    }
}

fn merge_single_typed_state(
    agg: &mut AggregateState,
    slot: usize,
    arr: &ArrayRef,
    rank: usize,
) -> bool {
    if let ([StateColumn::Float64(st)], StateColumn::Float64(res), Some(vals)) = (
        agg.states.as_mut_slice(),
        &mut agg.result,
        arr.as_any()
            .downcast_ref::<datafusion::arrow::array::Float64Array>(),
    ) {
        let val = vals.is_valid(rank).then_some(vals.value(rank));
        st[slot] = val;
        res[slot] = val;
        agg.initialized[slot] = true;
        return true;
    }
    if let ([StateColumn::Int64(st)], StateColumn::Int64(res), Some(vals)) = (
        agg.states.as_mut_slice(),
        &mut agg.result,
        arr.as_any()
            .downcast_ref::<datafusion::arrow::array::Int64Array>(),
    ) {
        let val = vals.is_valid(rank).then_some(vals.value(rank));
        st[slot] = val;
        res[slot] = val;
        agg.initialized[slot] = true;
        return true;
    }
    if let ([StateColumn::UInt64(st)], StateColumn::UInt64(res), Some(vals)) = (
        agg.states.as_mut_slice(),
        &mut agg.result,
        arr.as_any()
            .downcast_ref::<datafusion::arrow::array::UInt64Array>(),
    ) {
        let val = vals.is_valid(rank).then_some(vals.value(rank));
        st[slot] = val;
        res[slot] = val;
        agg.initialized[slot] = true;
        return true;
    }
    false
}

#[allow(
    clippy::cast_precision_loss,
    reason = "AVG(Float64) divides Float64 sum by UInt64 count per DataFusion semantics"
)]
fn merge_avg_f64_state(
    agg: &mut AggregateState,
    slot: usize,
    cnt_arr: &ArrayRef,
    sum_arr: &ArrayRef,
    rank: usize,
) -> bool {
    let (
        [StateColumn::UInt64(cnt_st), StateColumn::Float64(sum_st)],
        StateColumn::Float64(res),
        Some(cnts),
        Some(sums),
    ) = (
        agg.states.as_mut_slice(),
        &mut agg.result,
        cnt_arr
            .as_any()
            .downcast_ref::<datafusion::arrow::array::UInt64Array>(),
        sum_arr
            .as_any()
            .downcast_ref::<datafusion::arrow::array::Float64Array>(),
    )
    else {
        return false;
    };
    let cnt = cnts.is_valid(rank).then_some(cnts.value(rank));
    let sum = sums.is_valid(rank).then_some(sums.value(rank));
    cnt_st[slot] = cnt;
    sum_st[slot] = sum;
    res[slot] = sum.zip(cnt).map(|(s, c)| s / c as f64);
    agg.initialized[slot] = true;
    true
}

fn collect_seed_slots(
    agg: &AggregateState,
    partial: &PartialGroups,
    start: usize,
    total: usize,
    ordered_last: bool,
) -> (Vec<usize>, Vec<usize>) {
    let mut ranks = Vec::new();
    let mut slots = Vec::new();
    for rank in start..total {
        let slot = partial.slots[rank];
        if !agg.initialized[slot] {
            continue;
        }
        let present = if ordered_last {
            !agg.states.is_empty()
        } else {
            agg.states.last().is_some_and(|col| col.is_present(slot))
        };
        if present {
            ranks.push(rank);
            slots.push(slot);
        }
    }
    (ranks, slots)
}

fn seed_aggregate_range(
    state: &State,
    partial: &mut PartialGroups,
    index: usize,
    start: usize,
    total: usize,
    name: &str,
) -> Result<()> {
    let agg = &state.aggregates[index];
    let ordered_last = partial.accumulators[index].ordered_last();
    let (ranks, slots) = collect_seed_slots(agg, partial, start, total, ordered_last);
    if ranks.is_empty() {
        return Ok(());
    }
    let arrays = agg
        .states
        .iter()
        .map(|col| col.seed_array(&slots))
        .collect::<Result<Vec<_>>>()?;
    partial.accumulators[index].seed_arrays(&arrays, &ranks, total, name)
}

fn add_history_count(
    state: &State,
    row: usize,
    index: usize,
    function: &str,
    historical_rows: u64,
    counts: &mut [u64],
    name: &str,
) -> Result<()> {
    let Some(count) = history_count(state, row, index, function, name)? else {
        return Ok(());
    };
    counts[index] = counts[index]
        .checked_add(count)
        .filter(|total| *total <= historical_rows)
        .ok_or_else(|| df_error(name, "native aggregate count exceeds historical rows"))?;
    Ok(())
}

fn history_count(
    state: &State,
    row: usize,
    index: usize,
    function: &str,
    name: &str,
) -> Result<Option<u64>> {
    let Some(column) = state.aggregates[index].states.first() else {
        return Ok(None);
    };
    match (function, column.get(row).as_ref()) {
        ("count", ScalarValue::Int64(value)) => {
            let value = value.ok_or_else(|| df_error(name, "native COUNT state is null"))?;
            u64::try_from(value)
                .map(Some)
                .map_err(|_| df_error(name, "native COUNT state is negative"))
        }
        ("avg", ScalarValue::UInt64(value)) => Ok(Some(value.unwrap_or(0))),
        _ => Ok(None),
    }
}

fn scalars(arrays: &[ArrayRef], row: usize, name: &str) -> Result<Vec<ScalarValue>> {
    arrays
        .iter()
        .map(|array| ScalarValue::try_from_array(array, row).map_err(|error| df_error(name, error)))
        .collect()
}

fn merge(
    accumulator: &mut dyn super::Accumulator,
    values: &[ScalarValue],
    name: &str,
) -> Result<()> {
    if values.is_empty() {
        return Ok(());
    }
    let arrays = values
        .iter()
        .map(ScalarValue::to_array)
        .collect::<datafusion::error::Result<Vec<_>>>()
        .map_err(|error| df_error(name, error))?;
    accumulator
        .merge_batch(&arrays)
        .map_err(|error| df_error(name, error))
}

fn restored_result(
    aggregate: usize,
    expression: &AggregateFunctionExpr,
    values: &[ScalarValue],
    grouped: bool,
    global: Option<&global_record::Proof>,
    sequential: bool,
    name: &str,
) -> Result<ScalarValue> {
    if ordered_last::selected(expression) {
        return ordered_last::result(values, expression.ignore_nulls(), name);
    }
    if let Some(global) = global {
        return global.result(aggregate, values, name);
    }
    if sequential && grouped_sum::selected(expression) {
        return grouped_sum::result(values, name);
    }
    if grouped && expression.fun().name() == "avg" {
        return native_grouped_result(expression, values, name);
    }
    evaluate_restored_result(expression, values, name)
}

fn evaluate_restored_result(
    expression: &AggregateFunctionExpr,
    values: &[ScalarValue],
    name: &str,
) -> Result<ScalarValue> {
    let mut accumulator = expression
        .create_accumulator()
        .map_err(|error| df_error(name, error))?;
    merge(&mut *accumulator, values, name)?;
    accumulator
        .evaluate()
        .map_err(|error| df_error(name, error))
}

fn global_fingerprint() -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(b"shared-keyed-columns-v1/global-reserved-slot-zero-v1");
    digest.update(datafusion::DATAFUSION_VERSION.as_bytes());
    digest.finalize().into()
}

#[cfg(test)]
mod column_tests {
    use super::*;
    use datafusion::arrow::datatypes::{DataType, Field};

    #[test]
    fn test_int64_groups_retain_only_nullable_integers() {
        let field = Arc::new(Field::new("count", DataType::Int64, true));
        let mut column = StateColumn::new(&field).unwrap();
        let usage = allocation_counter::measure(|| column.grow(CHUNK_ROWS));
        assert_eq!(
            usize::try_from(usage.bytes_current).unwrap(),
            CHUNK_ROWS * size_of::<Option<i64>>(),
            "{usage:?}"
        );
        let group = GroupId::new(CHUNK_ROWS - 1).unwrap();
        assert!(column.array(&[group]).unwrap().is_null(0));
        assert!(column.set(group.index(), ScalarValue::Int64(Some(i64::MIN))));
        assert!(!column.set(group.index(), ScalarValue::UInt64(Some(7))));
        assert_eq!(
            *column.get(group.index()),
            ScalarValue::Int64(Some(i64::MIN))
        );
        column.truncate(group.index());
        column.grow(CHUNK_ROWS);
        assert_eq!(*column.get(group.index()), ScalarValue::Int64(None));
    }
}
