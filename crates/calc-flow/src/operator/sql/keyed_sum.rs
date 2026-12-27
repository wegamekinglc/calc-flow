use super::compact_state::StateColumn as WireColumn;
use super::{
    AggregateFunctionExpr, ArrayRef, BooleanArray, CHUNK_ROWS, GroupKey, Int64Array, RETRACT,
    RecordBatch, Result, ScalarValue, SchemaRef, UInt64Array, UPSERT, grouped_sum, predicate,
};
use crate::operator::keyed::{ExportValue, GroupId, KeyCut, KeySchema, KeyStore, MORSEL_ROWS};
use crate::runtime::streaming::morsel_pool::{
    ManagedMorsel, ManagedMorselRunner, MorselCost, MorselLease,
};
use crate::{CalcFlowError, StateBudget, StreamOperatorContext};
use datafusion::arrow::{array::Array, datatypes::DataType};
use datafusion::execution::memory_pool::MemoryReservation;
use futures::future::try_join_all;
use sha2::{Digest, Sha256};
#[cfg(feature = "benchmark-internals")]
use std::time::Instant;
use std::{
    mem::size_of,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

const DEFAULT_PARALLEL_MIN_ROWS: usize = 131_072;

#[derive(Clone)]
pub(super) struct KeyedSum {
    state: Arc<Mutex<KeyedSumState>>,
}

pub(super) struct KeyedSumState {
    keys: KeyStore,
    sums: PartitionedSums,
    generation: u64,
    active: bool,
    #[cfg(test)]
    panic_group: Option<GroupId>,
}

pub(super) struct Transaction {
    state: Arc<Mutex<KeyedSumState>>,
    cut: KeyCut,
    old_groups: usize,
    generation: u64,
    limit: usize,
    undo: Vec<(GroupId, SumValue)>,
    leased: Vec<GroupId>,
    affected: Vec<GroupId>,
    undo_reservation: MemoryReservation,
    active: bool,
}

pub(super) struct Committed {
    pub affected: Vec<GroupId>,
    _affected_reservation: MemoryReservation,
}

#[derive(Clone, Copy, PartialEq)]
enum SumValue {
    Int64(Option<i64>),
    UInt64(Option<u64>),
}

#[derive(Clone, Copy)]
enum SumKind {
    Int64,
    UInt64,
}

struct PartitionSlot {
    values: Vec<SumValue>,
    marks: Vec<u64>,
    pending_undo: Vec<(GroupId, SumValue)>,
}

impl PartitionSlot {
    fn new() -> Self {
        Self {
            values: Vec::new(),
            marks: Vec::new(),
            pending_undo: Vec::new(),
        }
    }
}

struct PartitionedSums {
    kind: SumKind,
    slots: Arc<Vec<Mutex<PartitionSlot>>>,
    groups: usize,
    parallel_min_rows: usize,
    #[cfg(test)]
    worker_ids: Arc<Mutex<std::collections::HashSet<std::thread::ThreadId>>>,
}

enum SumInput<'a> {
    Int64(&'a Int64Array),
    UInt64(&'a UInt64Array),
}

impl SumValue {
    fn record(self, keys: &[ArrayRef], schema: &SchemaRef) -> Result<RecordBatch> {
        let mut columns = keys.to_vec();
        columns.push(
            self.scalar()
                .to_array_of_size(1)
                .map_err(|error| super::df_error("keyed SUM", error))?,
        );
        RecordBatch::try_new(schema.clone(), columns)
            .map_err(|error| super::df_error("keyed SUM", error))
    }

    fn scalar(self) -> ScalarValue {
        match self {
            Self::Int64(value) => ScalarValue::Int64(value),
            Self::UInt64(value) => ScalarValue::UInt64(value),
        }
    }
}

impl KeyedSum {
    pub(super) fn plan(
        keys: &[GroupKey],
        aggregates: &[Arc<AggregateFunctionExpr>],
        reservation: MemoryReservation,
    ) -> Result<Option<Self>> {
        let [expression] = aggregates else {
            return Ok(None);
        };
        if keys.is_empty() || !grouped_sum::integer_sum(expression) {
            return Ok(None);
        }
        let fields = keys.iter().map(|key| key.field.clone()).collect();
        let schema = KeySchema::groupable(fields)?;
        let kind = match expression.field().data_type() {
            DataType::Int64 => SumKind::Int64,
            DataType::UInt64 => SumKind::UInt64,
            _ => return Ok(None),
        };
        let sums = PartitionedSums::new(kind, default_partitions());
        Ok(Some(Self {
            state: Arc::new(Mutex::new(KeyedSumState {
                keys: KeyStore::new(schema, reservation),
                sums,
                generation: 0,
                active: false,
                #[cfg(test)]
                panic_group: None,
            })),
        }))
    }

    pub(super) fn len(&self) -> usize {
        self.lock().keys.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.lock().keys.is_empty()
    }

    pub(super) fn parallel_min_rows(&self) -> usize {
        self.lock().sums.parallel_min_rows
    }

    pub(super) fn layout_fingerprint(&self) -> [u8; 32] {
        let state = self.lock();
        state.sums.layout_fingerprint(&state.keys)
    }

    #[cfg(test)]
    pub(super) fn with_partition_count_for_test(self, partitions: usize) -> Self {
        assert!(self.is_empty());
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .sums
            .set_partition_count(partitions);
        self
    }

    #[cfg(test)]
    pub(super) fn partition_count_for_test(&self) -> usize {
        self.lock().sums.partition_count()
    }

    #[cfg(test)]
    pub(super) fn owner_for_test(&self, group: GroupId) -> usize {
        self.lock().sums.owner(group)
    }

    #[cfg(test)]
    pub(super) fn force_parallel_for_test(&self) {
        self.lock().sums.parallel_min_rows = 1;
    }

    #[cfg(test)]
    pub(super) fn worker_count_for_test(&self) -> usize {
        self.lock().sums.worker_ids.lock().unwrap().len()
    }

    #[cfg(test)]
    pub(super) fn panic_group_for_test(&self, group: GroupId) {
        self.lock().panic_group = Some(group);
    }

    #[cfg(test)]
    pub(super) fn clear_panic_for_test(&self) {
        self.lock().panic_group = None;
    }

    pub(super) fn begin(&self, budget: Option<StateBudget>) -> Result<Transaction> {
        let mut state = self.lock();
        if state.active {
            return Err(super::df_error(
                "keyed SUM",
                "a keyed SUM transaction is already active",
            ));
        }
        let cut = state.keys.cut();
        let old_groups = state.keys.len();
        let generation = state
            .generation
            .checked_add(1)
            .ok_or_else(|| super::df_error("keyed SUM", "transaction generation overflowed"))?;
        state.generation = generation;
        state.active = true;
        let limit = budget.map_or(usize::MAX, |budget| {
            usize::try_from(budget.max_rows()).unwrap_or(usize::MAX)
        });
        Ok(Transaction {
            state: self.state.clone(),
            cut,
            old_groups,
            generation,
            limit,
            undo: Vec::new(),
            leased: Vec::new(),
            affected: Vec::new(),
            undo_reservation: state.keys.transaction_reservation(),
            active: true,
        })
    }

    pub(super) fn export(
        &self,
        slots: Option<&[usize]>,
        schema: SchemaRef,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<RecordBatch>> {
        self.lock().records(slots, schema, check)
    }

    pub(super) fn output_charge(&self, slots: Option<&[usize]>) -> Result<usize> {
        self.lock().output_charge(slots)
    }

    pub(super) fn restore_records(
        &self,
        records: &[RecordBatch],
        key_count: usize,
        replace: bool,
        budget: Option<StateBudget>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        let mut transaction = self.begin(budget)?;
        let mut seen = std::collections::BTreeSet::new();
        for record in records {
            for start in (0..record.num_rows()).step_by(MORSEL_ROWS) {
                check()?;
                let rows = MORSEL_ROWS.min(record.num_rows() - start);
                let chunk = record.slice(start, rows);
                transaction.restore_chunk(&chunk, key_count, replace, &mut seen, check)?;
            }
            if record.num_rows() == 0 {
                check()?;
            }
        }
        transaction.commit();
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn canonical_births(&self) -> usize {
        self.lock().keys.canonical_births()
    }

    #[cfg(test)]
    pub(super) fn next_id(&self) -> usize {
        self.lock().keys.next_id()
    }

    #[cfg(test)]
    pub(super) fn lease_counts(&self) -> Vec<u64> {
        self.lock().keys.lease_counts().to_vec()
    }

    #[cfg(test)]
    pub(super) fn reserved_bytes(&self) -> usize {
        self.lock().keys.reserved_bytes()
    }

    #[cfg(test)]
    pub(super) fn canonical_bytes(&self) -> Vec<Arc<[u8]>> {
        self.lock().keys.canonical_bytes()
    }

    pub(super) fn lock(&self) -> MutexGuard<'_, KeyedSumState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

pub(super) fn operation_bytes(upserts: usize, retracts: usize) -> Result<usize> {
    super::changelog_operation_bytes(upserts, retracts, "keyed SUM")
}

struct PreparedApply {
    groups: Vec<GroupId>,
    slots: Arc<Vec<Mutex<PartitionSlot>>>,
    kind: SumKind,
    parallel_min_rows: usize,
    #[cfg(test)]
    panic_group: Option<GroupId>,
    #[cfg(test)]
    worker_ids: Arc<Mutex<std::collections::HashSet<std::thread::ThreadId>>>,
}

fn route_groups_chunked(
    keys_store: &mut KeyStore,
    keys: &[ArrayRef],
    selection: Option<&BooleanArray>,
    limit: usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<GroupId>> {
    let total = keys[0].len();
    if total <= MORSEL_ROWS {
        return keys_store.route_selected_with_limit(keys, selection, limit, check);
    }
    let mut groups = Vec::with_capacity(total);
    for offset in (0..total).step_by(MORSEL_ROWS) {
        let len = MORSEL_ROWS.min(total - offset);
        let sliced_keys: Vec<ArrayRef> = keys.iter().map(|a| a.slice(offset, len)).collect();
        let sliced_sel = selection.map(|s| s.slice(offset, len));
        let part = keys_store.route_selected_with_limit(
            &sliced_keys,
            sliced_sel.as_ref(),
            limit,
            check,
        )?;
        groups.extend(part);
    }
    Ok(groups)
}

struct ChangeRecordBuf {
    versions: Vec<(GroupId, SumValue)>,
    records: Vec<RecordBatch>,
    operations: super::StringBuilder,
}

impl Transaction {
    #[cfg(test)]
    pub(super) fn change_log_bytes(&self) -> usize {
        size_of_val(self.affected.as_slice()) + size_of_val(self.undo.as_slice())
    }

    fn prepare_apply(
        &self,
        keys: &[ArrayRef],
        selection: Option<&BooleanArray>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<PreparedApply> {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let groups = route_groups_chunked(&mut guard.keys, keys, selection, self.limit, check)?;
        grow(&mut guard)?;
        Ok(PreparedApply {
            groups,
            slots: Arc::clone(&guard.sums.slots),
            kind: guard.sums.kind,
            parallel_min_rows: guard.sums.parallel_min_rows,
            #[cfg(test)]
            panic_group: guard.panic_group,
            #[cfg(test)]
            worker_ids: Arc::clone(&guard.sums.worker_ids),
        })
    }

    #[cfg(test)]
    pub(super) fn apply(
        &mut self,
        keys: &[ArrayRef],
        values: &ArrayRef,
        selection: Option<&BooleanArray>,
        filter: Option<&BooleanArray>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        let input = SumInput::new(values)?;
        let prepared = self.prepare_apply(keys, selection, check)?;
        self.apply_serial(&prepared, &input, selection, filter)
    }

    fn can_run_parallel(prepared: &PreparedApply, context: &StreamOperatorContext<'_>) -> bool {
        prepared.slots.len() > 1
            && prepared.groups.len() >= prepared.parallel_min_rows
            && context.job().morsel_owner().is_some()
            && context.job().morsel_worker_count() >= 2
    }

    pub(super) async fn apply_managed(
        &mut self,
        keys: &[ArrayRef],
        values: &ArrayRef,
        selection: Option<&BooleanArray>,
        filter: Option<&BooleanArray>,
        context: &StreamOperatorContext<'_>,
    ) -> Result<()> {
        #[cfg(feature = "benchmark-internals")]
        let route_started = Instant::now();
        let _ = SumInput::new(values)?;
        let prepared = self.prepare_apply(keys, selection, &mut || context.check_cancelled())?;
        #[cfg(feature = "benchmark-internals")]
        crate::benchmark_internals::note_keyed_sum_route_ns(
            u64::try_from(route_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
        );
        #[cfg(feature = "benchmark-internals")]
        let apply_started = Instant::now();
        let result = if Self::can_run_parallel(&prepared, context) {
            self.apply_parallel(prepared, values, selection, filter, context)
                .await
        } else {
            let input = SumInput::new(values)?;
            self.apply_serial(&prepared, &input, selection, filter)
        };
        #[cfg(feature = "benchmark-internals")]
        crate::benchmark_internals::note_keyed_sum_apply_ns(
            u64::try_from(apply_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
        );
        result
    }

    fn acquire_undo_range(&mut self, start: usize) -> Result<()> {
        if start >= self.undo.len() {
            return Ok(());
        }
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        for index in start..self.undo.len() {
            let group = self.undo[index].0;
            guard.keys.acquire(group)?;
            self.leased.push(group);
        }
        Ok(())
    }

    fn apply_serial(
        &mut self,
        prepared: &PreparedApply,
        input: &SumInput<'_>,
        selection: Option<&BooleanArray>,
        filter: Option<&BooleanArray>,
    ) -> Result<()> {
        let meta = SerialMeta {
            generation: self.generation,
            old_groups: self.old_groups,
            partitions: prepared.slots.len(),
            kind: prepared.kind,
        };
        let undo_start = self.undo.len();
        {
            let mut guards: Vec<MutexGuard<'_, PartitionSlot>> = prepared
                .slots
                .iter()
                .map(|slot| slot.lock().unwrap_or_else(PoisonError::into_inner))
                .collect();
            let mut undo = SerialTouchBuf {
                affected: &mut self.affected,
                undo: &mut self.undo,
                reservation: &self.undo_reservation,
            };
            if is_dense_serial(prepared, input, selection, filter) {
                apply_serial_dense(meta, &prepared.groups, input, &mut guards, &mut undo)?;
            } else {
                apply_serial_general(
                    meta,
                    prepared,
                    input,
                    (selection, filter),
                    &mut guards,
                    &mut undo,
                )?;
            }
        }
        self.acquire_undo_range(undo_start)
    }

    async fn apply_parallel(
        &mut self,
        prepared: PreparedApply,
        values: &ArrayRef,
        selection: Option<&BooleanArray>,
        filter: Option<&BooleanArray>,
        context: &StreamOperatorContext<'_>,
    ) -> Result<()> {
        let partition_count = prepared.slots.len();
        let total_rows = prepared.groups.len();
        let groups = Arc::new(prepared.groups);
        let runner = ManagedMorselRunner::new(context.job(), Some(partition_count))?;
        let op_id = context.operator_id();
        let task_id = context.task_id();
        let per_worker_rows = total_rows.div_ceil(partition_count);
        let mut futures = Vec::with_capacity(partition_count);
        for partition in 0..partition_count {
            let work = ParallelPartitionWork {
                partition,
                partitions: partition_count,
                slots: Arc::clone(&prepared.slots),
                groups: Arc::clone(&groups),
                values: Arc::clone(values),
                selection: selection.cloned(),
                filter: filter.cloned(),
                generation: self.generation,
                old_groups: self.old_groups,
                kind: prepared.kind,
                reservation: self.undo_reservation.new_empty(),
                #[cfg(test)]
                panic_group: prepared.panic_group,
                #[cfg(test)]
                worker_ids: Arc::clone(&prepared.worker_ids),
            };
            let cost = MorselCost {
                rows: per_worker_rows,
                scratch_bytes: 0,
                output_bytes: 0,
            };
            let morsel = ManagedMorsel::new(work, cost, run_partition_morsel);
            futures.push(runner.execute(op_id, task_id, morsel, |error| {
                map_morsel_error(op_id, error)
            }));
        }
        let outcomes = try_join_all(futures).await?;
        self.merge_parallel_outcomes(&prepared.slots, outcomes)
    }

    fn merge_parallel_outcomes(
        &mut self,
        slots: &[Mutex<PartitionSlot>],
        outcomes: Vec<ParallelOutcome>,
    ) -> Result<()> {
        let mut first_error = None;
        let mut to_acquire = Vec::new();
        for outcome in outcomes {
            let bytes = outcome.reservation.free();
            self.undo_reservation.grow(bytes);
            slots[outcome.partition]
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .pending_undo
                .clear();
            self.affected.extend(outcome.affected);
            for &(group, _) in &outcome.undo {
                to_acquire.push(group);
            }
            self.undo.extend(outcome.undo);
            if let Err(error) = outcome.result
                && first_error.is_none()
            {
                first_error = Some(error);
            }
        }
        if let Some(error) = first_error {
            return Err(error);
        }
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        for group in to_acquire {
            guard.keys.acquire(group)?;
            self.leased.push(group);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn records(
        &self,
        schema: SchemaRef,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<RecordBatch>> {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .records(None, schema, check)
    }

    pub(super) fn group_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .keys
            .len()
    }

    pub(super) fn first_key(&self, slot: usize) -> Result<Arc<[u8]>> {
        let group = GroupId::new(slot)?;
        Ok(self
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .keys
            .canonical(group))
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
            .record(start, end, None, schema)
    }

    pub(super) fn visit_changes(
        &mut self,
        schema: &SchemaRef,
        mut check: impl FnMut() -> Result<()>,
        mut reserve: impl FnMut(usize, usize) -> Result<()>,
        mut visit: impl FnMut(Option<RecordBatch>, RecordBatch) -> Result<()>,
    ) -> Result<()> {
        check()?;
        self.undo.sort_unstable_by_key(|(group, _)| *group);
        self.changed_groups(check, |state, group, previous, current| {
            reserve(
                state.keys.output_charge(&[group])?,
                1 + usize::from(previous.is_some()),
            )?;
            let keys = state.keys.columns(&[group])?;
            let before = previous
                .map(|value| value.record(&keys, schema))
                .transpose()?;
            visit(before, current.record(&keys, schema)?)
        })
    }

    fn measure_change_record(
        &self,
        check: &mut impl FnMut() -> Result<()>,
        charge: impl Fn(usize, usize, usize) -> Result<usize>,
    ) -> Result<(usize, usize, usize)> {
        let mut bytes = 0;
        let mut retracts = 0;
        let mut upserts = 0;
        self.changed_groups(check, |state, group, previous, _| {
            let retract = usize::from(previous.is_some());
            bytes = charge(bytes, state.keys.output_charge(&[group])?, 1 + retract)?;
            retracts += retract;
            upserts += 1;
            Ok(())
        })?;
        Ok((bytes, upserts, retracts))
    }

    fn push_change_version(
        state: &KeyedSumState,
        schema: &SchemaRef,
        group: GroupId,
        previous: Option<SumValue>,
        current: SumValue,
        buf: &mut ChangeRecordBuf,
    ) -> Result<()> {
        if buf.versions.len() + 1 + usize::from(previous.is_some()) > MORSEL_ROWS {
            state.flush_versions(schema, &mut buf.versions, &mut buf.records)?;
        }
        if let Some(previous) = previous {
            buf.versions.push((group, previous));
            buf.operations.append_value(RETRACT);
        }
        buf.versions.push((group, current));
        buf.operations.append_value(UPSERT);
        Ok(())
    }

    fn build_change_record(
        &self,
        schema: &SchemaRef,
        upserts: usize,
        retracts: usize,
        check: &mut impl FnMut() -> Result<()>,
    ) -> Result<(RecordBatch, ArrayRef)> {
        let tag_bytes = operation_bytes(upserts, retracts)?;
        let rows = upserts + retracts;
        let mut buf = ChangeRecordBuf {
            versions: Vec::with_capacity(rows.min(MORSEL_ROWS)),
            records: Vec::new(),
            operations: super::StringBuilder::with_capacity(rows, tag_bytes),
        };
        self.changed_groups(&mut *check, |state, group, previous, current| {
            Self::push_change_version(state, schema, group, previous, current, &mut buf)
        })?;
        check()?;
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .flush_versions(schema, &mut buf.versions, &mut buf.records)?;
        let record = combine_change_records(schema, &buf.records)?;
        Ok((record, Arc::new(buf.operations.finish())))
    }

    pub(super) fn change_record(
        &mut self,
        schema: &SchemaRef,
        mut check: impl FnMut() -> Result<()>,
        charge: impl Fn(usize, usize, usize) -> Result<usize>,
        reserve: impl FnOnce(usize) -> Result<()>,
    ) -> Result<(RecordBatch, ArrayRef)> {
        check()?;
        self.undo.sort_unstable_by_key(|(group, _)| *group);
        let (bytes, upserts, retracts) = self.measure_change_record(&mut check, charge)?;
        check()?;
        if bytes == 0 {
            return Ok((
                RecordBatch::new_empty(schema.clone()),
                datafusion::arrow::array::new_empty_array(&DataType::Utf8),
            ));
        }
        reserve(bytes)?;
        self.build_change_record(schema, upserts, retracts, &mut check)
    }

    fn changed_groups(
        &self,
        mut check: impl FnMut() -> Result<()>,
        mut visit: impl FnMut(&KeyedSumState, GroupId, Option<SumValue>, SumValue) -> Result<()>,
    ) -> Result<()> {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let locked = state.sums.lock_all();
        let null = state.sums.null();
        let existing = self
            .undo
            .iter()
            .map(|&(group, previous)| Result::Ok((group, Some(previous))));
        let added = (self.old_groups..state.keys.len()).map(|slot| Ok((GroupId::new(slot)?, None)));
        for (index, item) in existing.chain(added).enumerate() {
            if index % 128 == 0 {
                check()?;
            }
            let (group, previous) = item?;
            let current = locked.value(group, null);
            if previous != Some(current) {
                visit(&state, group, previous, current)?;
            }
        }
        Ok(())
    }

    pub(super) fn dirty_output_chunks(&self) -> std::collections::BTreeSet<usize> {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let locked = state.sums.lock_all();
        let null = state.sums.null();
        let mut chunks = std::collections::BTreeSet::new();
        for (group, previous) in &self.undo {
            if locked.value(*group, null) != *previous {
                chunks.insert(group.index() / CHUNK_ROWS);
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
            .output_charge(None)
    }

    pub(super) fn changes_state(&self) -> bool {
        !self.affected.is_empty()
    }

    pub(super) fn commit(mut self) -> Committed {
        self.settle(true);
        Committed {
            _affected_reservation: self
                .undo_reservation
                .split(size_of_val(self.affected.as_slice())),
            affected: std::mem::take(&mut self.affected),
        }
    }

    fn restore_chunk(
        &mut self,
        chunk: &RecordBatch,
        key_count: usize,
        replace: bool,
        seen: &mut std::collections::BTreeSet<GroupId>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        let keys = chunk.columns()[..key_count].to_vec();
        let input = SumInput::new(chunk.column(key_count))?;
        let state = self.state.clone();
        let (groups, slots, kind) = {
            let mut guard = state.lock().unwrap_or_else(PoisonError::into_inner);
            let groups = guard.keys.route_with_limit(&keys, self.limit, check)?;
            grow(&mut guard)?;
            (groups, Arc::clone(&guard.sums.slots), guard.sums.kind)
        };
        let partitions = slots.len();
        let meta = SerialMeta {
            generation: self.generation,
            old_groups: self.old_groups,
            partitions,
            kind,
        };
        let undo_start = self.undo.len();
        {
            let mut guards: Vec<MutexGuard<'_, PartitionSlot>> = slots
                .iter()
                .map(|slot| slot.lock().unwrap_or_else(PoisonError::into_inner))
                .collect();
            let mut undo = SerialTouchBuf {
                affected: &mut self.affected,
                undo: &mut self.undo,
                reservation: &self.undo_reservation,
            };
            for (row, group) in groups.into_iter().enumerate() {
                let owner = group.index() % partitions;
                Self::restore_row(
                    meta,
                    (row, group),
                    &input,
                    replace,
                    seen,
                    &mut guards[owner],
                    &mut undo,
                )?;
            }
        }
        self.acquire_undo_range(undo_start)
    }

    fn restore_row(
        meta: SerialMeta,
        entry: (usize, GroupId),
        input: &SumInput<'_>,
        replace: bool,
        seen: &mut std::collections::BTreeSet<GroupId>,
        slot: &mut PartitionSlot,
        undo: &mut SerialTouchBuf<'_>,
    ) -> Result<()> {
        let (row, group) = entry;
        if !seen.insert(group) || (group.index() < meta.old_groups && !replace) {
            return Err(super::df_error(
                "keyed SUM",
                "native state contains duplicate keys",
            ));
        }
        touch_group_unlocked(meta, group, slot, undo)?;
        slot.values[group.index() / meta.partitions] =
            input.value(row).unwrap_or_else(|| null_value(meta.kind));
        Ok(())
    }

    fn settle(&mut self, commit: bool) {
        if !self.active {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if commit {
            self.undo.clear();
            state.sums.clear_pending_slots();
        } else {
            state.sums.rollback_pending_slots();
            for (group, previous) in self.undo.drain(..).rev() {
                state.sums.set(group, Some(previous));
            }
            state.sums.truncate(self.old_groups);
            state.keys.rollback(self.cut);
        }
        for group in self.leased.drain(..) {
            let _ = state.keys.release(group);
        }
        state.active = false;
        self.active = false;
    }
}

#[derive(Clone, Copy)]
struct SerialMeta {
    generation: u64,
    old_groups: usize,
    partitions: usize,
    kind: SumKind,
}

struct SerialTouchBuf<'a> {
    affected: &'a mut Vec<GroupId>,
    undo: &'a mut Vec<(GroupId, SumValue)>,
    reservation: &'a MemoryReservation,
}

fn is_dense_serial(
    prepared: &PreparedApply,
    input: &SumInput<'_>,
    selection: Option<&BooleanArray>,
    filter: Option<&BooleanArray>,
) -> bool {
    #[cfg(test)]
    if prepared.panic_group.is_some() {
        return false;
    }
    #[cfg(not(test))]
    let _ = prepared;
    selection.is_none() && filter.is_none() && input.null_count() == 0
}

fn apply_serial_dense(
    meta: SerialMeta,
    groups: &[GroupId],
    input: &SumInput<'_>,
    guards: &mut [MutexGuard<'_, PartitionSlot>],
    undo: &mut SerialTouchBuf<'_>,
) -> Result<()> {
    match input {
        SumInput::Int64(arr) => {
            apply_serial_dense_i64(meta, groups, arr.values().as_ref(), guards, undo)
        }
        SumInput::UInt64(arr) => {
            apply_serial_dense_u64(meta, groups, arr.values().as_ref(), guards, undo)
        }
    }
}

fn apply_serial_dense_i64(
    meta: SerialMeta,
    groups: &[GroupId],
    values: &[i64],
    guards: &mut [MutexGuard<'_, PartitionSlot>],
    undo: &mut SerialTouchBuf<'_>,
) -> Result<()> {
    for (&group, &value) in groups.iter().zip(values) {
        let slot = &mut guards[group.index() % meta.partitions];
        let local = group.index() / meta.partitions;
        if slot.marks[local] != meta.generation {
            touch_group_unlocked(meta, group, slot, undo)?;
        }
        let SumValue::Int64(current) = &mut slot.values[local] else {
            unreachable!("typed SUM state and input were compiled together");
        };
        *current = Some(current.unwrap_or(0).wrapping_add(value));
    }
    Ok(())
}

fn apply_serial_dense_u64(
    meta: SerialMeta,
    groups: &[GroupId],
    values: &[u64],
    guards: &mut [MutexGuard<'_, PartitionSlot>],
    undo: &mut SerialTouchBuf<'_>,
) -> Result<()> {
    for (&group, &value) in groups.iter().zip(values) {
        let slot = &mut guards[group.index() % meta.partitions];
        let local = group.index() / meta.partitions;
        if slot.marks[local] != meta.generation {
            touch_group_unlocked(meta, group, slot, undo)?;
        }
        let SumValue::UInt64(current) = &mut slot.values[local] else {
            unreachable!("typed SUM state and input were compiled together");
        };
        *current = Some(current.unwrap_or(0).wrapping_add(value));
    }
    Ok(())
}

fn apply_serial_general(
    meta: SerialMeta,
    prepared: &PreparedApply,
    input: &SumInput<'_>,
    masks: (Option<&BooleanArray>, Option<&BooleanArray>),
    guards: &mut [MutexGuard<'_, PartitionSlot>],
    undo: &mut SerialTouchBuf<'_>,
) -> Result<()> {
    let (selection, filter) = masks;
    for (row, group) in prepared.groups.iter().copied().enumerate() {
        let owner = group.index() % meta.partitions;
        apply_row_serial(
            RowContext {
                generation: meta.generation,
                old_groups: meta.old_groups,
                partitions: meta.partitions,
                kind: meta.kind,
                input,
                selection,
                filter,
                row,
                group,
                #[cfg(test)]
                panic_group: prepared.panic_group,
            },
            &mut guards[owner],
            undo,
        )?;
    }
    Ok(())
}

fn grow(state: &mut KeyedSumState) -> Result<()> {
    let groups = state.keys.len();
    let new = groups.saturating_sub(state.sums.len());
    if new == 0 {
        return Ok(());
    }
    let width = state.sums.width() + size_of::<u64>();
    let bytes = new
        .checked_mul(width)
        .ok_or_else(|| super::df_error("keyed SUM", "typed state charge overflowed"))?;
    state.keys.charge(bytes)?;
    state.sums.grow(groups);
    Ok(())
}

#[derive(Clone, Copy)]
struct RowContext<'a> {
    generation: u64,
    old_groups: usize,
    partitions: usize,
    kind: SumKind,
    input: &'a SumInput<'a>,
    selection: Option<&'a BooleanArray>,
    filter: Option<&'a BooleanArray>,
    row: usize,
    group: GroupId,
    #[cfg(test)]
    panic_group: Option<GroupId>,
}

struct ParallelPartitionWork {
    partition: usize,
    partitions: usize,
    slots: Arc<Vec<Mutex<PartitionSlot>>>,
    groups: Arc<Vec<GroupId>>,
    values: ArrayRef,
    selection: Option<BooleanArray>,
    filter: Option<BooleanArray>,
    generation: u64,
    old_groups: usize,
    kind: SumKind,
    reservation: MemoryReservation,
    #[cfg(test)]
    panic_group: Option<GroupId>,
    #[cfg(test)]
    worker_ids: Arc<Mutex<std::collections::HashSet<std::thread::ThreadId>>>,
}

struct ParallelOutcome {
    partition: usize,
    affected: Vec<GroupId>,
    undo: Vec<(GroupId, SumValue)>,
    reservation: MemoryReservation,
    result: Result<()>,
}

fn map_morsel_error(operator_id: &str, error: CalcFlowError) -> CalcFlowError {
    match error {
        CalcFlowError::Cancelled { .. } => error,
        other => super::df_error(operator_id, other),
    }
}

fn run_partition_morsel(
    work: ParallelPartitionWork,
    lease: &MorselLease,
) -> Result<ParallelOutcome> {
    #[cfg(test)]
    work.worker_ids
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(std::thread::current().id());
    let input = SumInput::new(&work.values)?;
    let mut slot = work.slots[work.partition]
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let mut affected = Vec::new();
    let mut undo = Vec::new();
    let result = match catch_unwind(AssertUnwindSafe(|| {
        apply_partition_rows(&work, &input, &mut slot, lease, &mut affected, &mut undo)
    })) {
        Ok(res) => res,
        Err(payload) => Err(panic_error(payload.as_ref())),
    };
    Ok(ParallelOutcome {
        partition: work.partition,
        affected,
        undo,
        reservation: work.reservation,
        result,
    })
}

fn is_dense_worker(work: &ParallelPartitionWork, input: &SumInput<'_>) -> bool {
    #[cfg(test)]
    if work.panic_group.is_some() {
        return false;
    }
    work.selection.is_none() && work.filter.is_none() && input.null_count() == 0
}

fn apply_partition_rows(
    work: &ParallelPartitionWork,
    input: &SumInput<'_>,
    slot: &mut PartitionSlot,
    lease: &MorselLease,
    affected: &mut Vec<GroupId>,
    undo: &mut Vec<(GroupId, SumValue)>,
) -> Result<()> {
    if is_dense_worker(work, input) {
        return match input {
            SumInput::Int64(arr) => apply_partition_dense_i64(
                work,
                arr.values().as_ref(),
                slot,
                lease,
                (affected, undo),
            ),
            SumInput::UInt64(arr) => apply_partition_dense_u64(
                work,
                arr.values().as_ref(),
                slot,
                lease,
                (affected, undo),
            ),
        };
    }
    apply_partition_general(work, input, slot, lease, (affected, undo))
}

fn apply_partition_dense_i64(
    work: &ParallelPartitionWork,
    values: &[i64],
    slot: &mut PartitionSlot,
    lease: &MorselLease,
    logs: (&mut Vec<GroupId>, &mut Vec<(GroupId, SumValue)>),
) -> Result<()> {
    let (affected, undo) = logs;
    let meta = SerialMeta {
        generation: work.generation,
        old_groups: work.old_groups,
        partitions: work.partitions,
        kind: work.kind,
    };
    for (row, (&group, &value)) in work.groups.iter().zip(values).enumerate() {
        if row.is_multiple_of(4096) {
            lease.check()?;
        }
        if group.index() % meta.partitions != work.partition {
            continue;
        }
        let local = group.index() / meta.partitions;
        if slot.marks[local] != meta.generation {
            touch_worker_group(meta, group, slot, &work.reservation, affected, undo)?;
        }
        let SumValue::Int64(current) = &mut slot.values[local] else {
            unreachable!("typed SUM state and input were compiled together");
        };
        *current = Some(current.unwrap_or(0).wrapping_add(value));
    }
    Ok(())
}

fn apply_partition_dense_u64(
    work: &ParallelPartitionWork,
    values: &[u64],
    slot: &mut PartitionSlot,
    lease: &MorselLease,
    logs: (&mut Vec<GroupId>, &mut Vec<(GroupId, SumValue)>),
) -> Result<()> {
    let (affected, undo) = logs;
    let meta = SerialMeta {
        generation: work.generation,
        old_groups: work.old_groups,
        partitions: work.partitions,
        kind: work.kind,
    };
    for (row, (&group, &value)) in work.groups.iter().zip(values).enumerate() {
        if row.is_multiple_of(4096) {
            lease.check()?;
        }
        if group.index() % meta.partitions != work.partition {
            continue;
        }
        let local = group.index() / meta.partitions;
        if slot.marks[local] != meta.generation {
            touch_worker_group(meta, group, slot, &work.reservation, affected, undo)?;
        }
        let SumValue::UInt64(current) = &mut slot.values[local] else {
            unreachable!("typed SUM state and input were compiled together");
        };
        *current = Some(current.unwrap_or(0).wrapping_add(value));
    }
    Ok(())
}

fn apply_partition_general(
    work: &ParallelPartitionWork,
    input: &SumInput<'_>,
    slot: &mut PartitionSlot,
    lease: &MorselLease,
    logs: (&mut Vec<GroupId>, &mut Vec<(GroupId, SumValue)>),
) -> Result<()> {
    let (affected, undo) = logs;
    for (row, &group) in work.groups.iter().enumerate() {
        if row.is_multiple_of(1024) {
            lease.check()?;
        }
        if group.index() % work.partitions != work.partition {
            continue;
        }
        apply_row_worker(
            RowContext {
                generation: work.generation,
                old_groups: work.old_groups,
                partitions: work.partitions,
                kind: work.kind,
                input,
                selection: work.selection.as_ref(),
                filter: work.filter.as_ref(),
                row,
                group,
                #[cfg(test)]
                panic_group: work.panic_group,
            },
            slot,
            &work.reservation,
            affected,
            undo,
        )?;
    }
    Ok(())
}

fn panic_error(payload: &(dyn std::any::Any + Send)) -> CalcFlowError {
    super::df_error(
        "keyed SUM",
        format!(
            "partition worker panicked: {}",
            payload
                .downcast_ref::<&str>()
                .copied()
                .unwrap_or("non-string panic payload")
        ),
    )
}

fn apply_row_worker(
    context: RowContext<'_>,
    slot: &mut PartitionSlot,
    reservation: &MemoryReservation,
    affected: &mut Vec<GroupId>,
    undo: &mut Vec<(GroupId, SumValue)>,
) -> Result<()> {
    #[cfg(test)]
    assert!(
        context.panic_group != Some(context.group),
        "injected keyed SUM partition panic"
    );
    if context
        .selection
        .is_some_and(|selection| !predicate::selected(selection, context.row))
    {
        return Ok(());
    }
    touch_worker_group(
        SerialMeta {
            generation: context.generation,
            old_groups: context.old_groups,
            partitions: context.partitions,
            kind: context.kind,
        },
        context.group,
        slot,
        reservation,
        affected,
        undo,
    )?;
    if context
        .filter
        .is_some_and(|filter| !predicate::selected(filter, context.row))
    {
        return Ok(());
    }
    if let Some(value) = context.input.value(context.row) {
        add_value(
            &mut slot.values,
            context.group.index() / context.partitions,
            value,
        );
    }
    Ok(())
}

fn touch_worker_group(
    meta: SerialMeta,
    group: GroupId,
    slot: &mut PartitionSlot,
    reservation: &MemoryReservation,
    affected: &mut Vec<GroupId>,
    undo: &mut Vec<(GroupId, SumValue)>,
) -> Result<()> {
    let local = group.index() / meta.partitions;
    if slot.marks[local] == meta.generation {
        return Ok(());
    }
    let existing = usize::from(group.index() < meta.old_groups);
    let charge = size_of::<GroupId>() + existing * size_of::<(GroupId, SumValue)>();
    reservation
        .try_grow(charge)
        .map_err(|error| super::df_error("keyed SUM", error))?;
    slot.marks[local] = meta.generation;
    affected.push(group);
    if group.index() < meta.old_groups {
        let previous = slot
            .values
            .get(local)
            .copied()
            .unwrap_or_else(|| null_value(meta.kind));
        slot.pending_undo.push((group, previous));
        undo.push((group, previous));
    }
    Ok(())
}

fn apply_row_serial(
    context: RowContext<'_>,
    slot: &mut PartitionSlot,
    undo: &mut SerialTouchBuf<'_>,
) -> Result<()> {
    #[cfg(test)]
    assert!(
        context.panic_group != Some(context.group),
        "injected keyed SUM partition panic"
    );
    if context
        .selection
        .is_some_and(|selection| !predicate::selected(selection, context.row))
    {
        return Ok(());
    }
    touch_group_unlocked(
        SerialMeta {
            generation: context.generation,
            old_groups: context.old_groups,
            partitions: context.partitions,
            kind: context.kind,
        },
        context.group,
        slot,
        undo,
    )?;
    if context
        .filter
        .is_some_and(|filter| !predicate::selected(filter, context.row))
    {
        return Ok(());
    }
    if let Some(value) = context.input.value(context.row) {
        add_value(
            &mut slot.values,
            context.group.index() / context.partitions,
            value,
        );
    }
    Ok(())
}

fn touch_group_unlocked(
    meta: SerialMeta,
    group: GroupId,
    slot: &mut PartitionSlot,
    undo: &mut SerialTouchBuf<'_>,
) -> Result<()> {
    let local = group.index() / meta.partitions;
    if slot.marks[local] == meta.generation {
        return Ok(());
    }
    let existing = usize::from(group.index() < meta.old_groups);
    let charge = size_of::<GroupId>() + existing * size_of::<(GroupId, SumValue)>();
    undo.reservation
        .try_grow(charge)
        .map_err(|error| super::df_error("keyed SUM", error))?;
    slot.marks[local] = meta.generation;
    undo.affected.push(group);
    if group.index() < meta.old_groups {
        let previous = slot
            .values
            .get(local)
            .copied()
            .unwrap_or_else(|| null_value(meta.kind));
        undo.undo.push((group, previous));
    }
    Ok(())
}

fn add_value(values: &mut [SumValue], local: usize, value: SumValue) {
    let current = &mut values[local];
    match current {
        SumValue::Int64(current_value) => {
            let SumValue::Int64(value) = value else {
                unreachable!("typed SUM state and input were compiled together")
            };
            *current_value = value.map(|value| current_value.unwrap_or(0).wrapping_add(value));
        }
        SumValue::UInt64(current_value) => {
            let SumValue::UInt64(value) = value else {
                unreachable!("typed SUM state and input were compiled together")
            };
            *current_value = value.map(|value| current_value.unwrap_or(0).wrapping_add(value));
        }
    }
}

fn null_value(kind: SumKind) -> SumValue {
    match kind {
        SumKind::Int64 => SumValue::Int64(None),
        SumKind::UInt64 => SumValue::UInt64(None),
    }
}

impl Drop for Transaction {
    fn drop(&mut self) {
        self.settle(false);
    }
}

fn combine_change_records(schema: &SchemaRef, records: &[RecordBatch]) -> Result<RecordBatch> {
    match records {
        [] => Ok(RecordBatch::new_empty(schema.clone())),
        [only] => Ok(only.clone()),
        _ => datafusion::arrow::compute::concat_batches(schema, records)
            .map_err(|error| super::df_error("keyed SUM", error)),
    }
}

impl KeyedSumState {
    pub(super) fn export_value(
        &self,
        group: GroupId,
        column: WireColumn,
    ) -> Result<ExportValue<'_>> {
        match column {
            WireColumn::Key(index) => self.keys.export_value(group, index),
            WireColumn::Aggregate(0, 0) => Ok(ExportValue::Scalar(self.sums.value(group).scalar())),
            WireColumn::Aggregate(_, _) => {
                Err(super::df_error("keyed SUM", "unexpected checkpoint field"))
            }
        }
    }

    fn flush_versions(
        &self,
        schema: &SchemaRef,
        versions: &mut Vec<(GroupId, SumValue)>,
        records: &mut Vec<RecordBatch>,
    ) -> Result<()> {
        if versions.is_empty() {
            return Ok(());
        }
        let groups = versions.iter().map(|&(group, _)| group).collect::<Vec<_>>();
        let mut columns = self.keys.columns(&groups)?;
        columns.push(
            self.sums
                .values_array(versions.drain(..).map(|(_, value)| value)),
        );
        records.push(
            RecordBatch::try_new(schema.clone(), columns)
                .map_err(|error| super::df_error("keyed SUM", error))?,
        );
        Ok(())
    }

    fn records(
        &self,
        slots: Option<&[usize]>,
        schema: SchemaRef,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<RecordBatch>> {
        let count = slots.map_or(self.keys.len(), <[usize]>::len);
        if count == 0 {
            check()?;
            return Ok(vec![RecordBatch::new_empty(schema)]);
        }
        let mut records = Vec::with_capacity(count.div_ceil(CHUNK_ROWS));
        for start in (0..count).step_by(CHUNK_ROWS) {
            check()?;
            let end = count.min(start + CHUNK_ROWS);
            records.push(self.record(start, end, slots, schema.clone())?);
        }
        Ok(records)
    }

    fn record(
        &self,
        start: usize,
        end: usize,
        slots: Option<&[usize]>,
        schema: SchemaRef,
    ) -> Result<RecordBatch> {
        let groups = (start..end)
            .map(|row| {
                let slot = slots.map_or(row, |slots| slots[row]);
                GroupId::new(slot)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut columns = self.keys.columns(&groups)?;
        columns.push(self.sums.array(&groups));
        RecordBatch::try_new(schema, columns).map_err(|error| super::df_error("keyed SUM", error))
    }

    fn output_charge(&self, slots: Option<&[usize]>) -> Result<usize> {
        let Some(slots) = slots else {
            return Ok(self.keys.full_output_charge());
        };
        let groups = slots
            .iter()
            .copied()
            .map(GroupId::new)
            .collect::<Result<Vec<_>>>()?;
        self.keys.output_charge(&groups)
    }
}

impl<'a> SumInput<'a> {
    fn new(array: &'a ArrayRef) -> Result<Self> {
        match array.data_type() {
            DataType::Int64 => array
                .as_any()
                .downcast_ref::<Int64Array>()
                .map(SumInput::Int64)
                .ok_or_else(|| super::df_error("keyed SUM", "Int64 input array differs")),
            DataType::UInt64 => array
                .as_any()
                .downcast_ref::<UInt64Array>()
                .map(SumInput::UInt64)
                .ok_or_else(|| super::df_error("keyed SUM", "UInt64 input array differs")),
            _ => Err(super::df_error(
                "keyed SUM",
                "integer SUM input type differs",
            )),
        }
    }

    fn null_count(&self) -> usize {
        match self {
            Self::Int64(values) => values.null_count(),
            Self::UInt64(values) => values.null_count(),
        }
    }

    fn value(&self, row: usize) -> Option<SumValue> {
        match self {
            Self::Int64(values) if values.is_valid(row) => {
                Some(SumValue::Int64(Some(values.value(row))))
            }
            Self::UInt64(values) if values.is_valid(row) => {
                Some(SumValue::UInt64(Some(values.value(row))))
            }
            Self::Int64(_) | Self::UInt64(_) => None,
        }
    }
}

impl PartitionedSums {
    fn new(kind: SumKind, partitions: usize) -> Self {
        assert!(partitions > 0);
        Self {
            kind,
            slots: Arc::new(
                (0..partitions)
                    .map(|_| Mutex::new(PartitionSlot::new()))
                    .collect(),
            ),
            groups: 0,
            parallel_min_rows: DEFAULT_PARALLEL_MIN_ROWS,
            #[cfg(test)]
            worker_ids: Arc::new(Mutex::new(std::collections::HashSet::new())),
        }
    }

    fn layout_fingerprint(&self, keys: &KeyStore) -> [u8; 32] {
        let mut identity = keys.layout_fingerprint().to_vec();
        identity.extend_from_slice(b":fixed-group-id-modulo-v1:");
        identity.extend_from_slice(self.slots.len().to_string().as_bytes());
        Sha256::digest(identity).into()
    }

    #[cfg(test)]
    fn set_partition_count(&mut self, partitions: usize) {
        assert!(partitions > 0);
        assert_eq!(self.groups, 0);
        self.slots = Arc::new(
            (0..partitions)
                .map(|_| Mutex::new(PartitionSlot::new()))
                .collect(),
        );
    }

    #[cfg(test)]
    fn partition_count(&self) -> usize {
        self.slots.len()
    }

    fn owner(&self, group: GroupId) -> usize {
        group.index() % self.slots.len()
    }

    fn len(&self) -> usize {
        self.groups
    }

    fn width(&self) -> usize {
        let scalar = match self.kind {
            SumKind::Int64 => size_of::<Option<i64>>(),
            SumKind::UInt64 => size_of::<Option<u64>>(),
        };
        scalar + size_of::<(GroupId, SumValue)>() + 6 * size_of::<usize>()
    }

    fn partition_len(&self, partition: usize) -> usize {
        let partitions = self.slots.len();
        if partition < self.groups {
            (self.groups - 1 - partition) / partitions + 1
        } else {
            0
        }
    }

    fn grow(&mut self, groups: usize) {
        self.groups = self.groups.max(groups);
        let null = self.null();
        for (partition, slot) in self.slots.iter().enumerate() {
            let len = self.partition_len(partition);
            let mut guard = slot.lock().unwrap_or_else(PoisonError::into_inner);
            guard.values.resize(len, null);
            guard.marks.resize(len, 0);
        }
    }

    fn truncate(&mut self, groups: usize) {
        self.groups = groups;
        let null = self.null();
        for (partition, slot) in self.slots.iter().enumerate() {
            let len = self.partition_len(partition);
            let mut guard = slot.lock().unwrap_or_else(PoisonError::into_inner);
            guard.values.resize(len, null);
            guard.marks.fill(0);
            guard.marks.resize(len, 0);
            guard.pending_undo.clear();
        }
    }

    fn clear_pending_slots(&self) {
        for slot in self.slots.iter() {
            slot.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .pending_undo
                .clear();
        }
    }

    fn rollback_pending_slots(&self) {
        let partitions = self.slots.len();
        for slot in self.slots.iter() {
            let mut guard = slot.lock().unwrap_or_else(PoisonError::into_inner);
            let slot = &mut *guard;
            for (group, previous) in slot.pending_undo.drain(..).rev() {
                let local = group.index() / partitions;
                if local < slot.values.len() {
                    slot.values[local] = previous;
                }
            }
        }
    }

    fn value(&self, group: GroupId) -> SumValue {
        let local = group.index() / self.slots.len();
        self.slots[self.owner(group)]
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .values
            .get(local)
            .copied()
            .unwrap_or_else(|| self.null())
    }

    fn set(&mut self, group: GroupId, value: Option<SumValue>) {
        let null = self.null();
        let owner = self.owner(group);
        let local = group.index() / self.slots.len();
        self.slots[owner]
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .values[local] = value.unwrap_or(null);
    }

    fn lock_all(&self) -> PartitionGuards<'_> {
        PartitionGuards {
            guards: self
                .slots
                .iter()
                .map(|slot| slot.lock().unwrap_or_else(PoisonError::into_inner))
                .collect(),
        }
    }

    fn array(&self, groups: &[GroupId]) -> ArrayRef {
        let locked = self.lock_all();
        let null = self.null();
        self.values_array(groups.iter().map(|&group| locked.value(group, null)))
    }

    fn values_array(&self, values: impl Iterator<Item = SumValue>) -> ArrayRef {
        match self.kind {
            SumKind::Int64 => Arc::new(
                values
                    .map(|value| match value {
                        SumValue::Int64(value) => value,
                        SumValue::UInt64(_) => unreachable!(),
                    })
                    .collect::<Int64Array>(),
            ),
            SumKind::UInt64 => Arc::new(
                values
                    .map(|value| match value {
                        SumValue::UInt64(value) => value,
                        SumValue::Int64(_) => unreachable!(),
                    })
                    .collect::<UInt64Array>(),
            ),
        }
    }

    fn null(&self) -> SumValue {
        match self.kind {
            SumKind::Int64 => SumValue::Int64(None),
            SumKind::UInt64 => SumValue::UInt64(None),
        }
    }
}

struct PartitionGuards<'a> {
    guards: Vec<MutexGuard<'a, PartitionSlot>>,
}

impl PartitionGuards<'_> {
    fn value(&self, group: GroupId, null: SumValue) -> SumValue {
        let partitions = self.guards.len();
        let owner = group.index() % partitions;
        let local = group.index() / partitions;
        self.guards[owner]
            .values
            .get(local)
            .copied()
            .unwrap_or(null)
    }
}

fn default_partitions() -> usize {
    std::thread::available_parallelism().map_or(1, |available| available.get().min(4))
}
