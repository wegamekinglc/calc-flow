use std::sync::Arc;

use datafusion::arrow::{
    array::{ArrayRef, StringArray, TimestampMicrosecondArray},
    record_batch::RecordBatch,
};

use super::duration::{DurationUndo, WindowBeforeImage};
use super::{
    Array, DerivedBuilder, ENTITY_PARALLEL_MIN_ROWS, EntityRows, Float64NumericState,
    RollingKernelExecution, RollingKernelMetrics, RollingKernelPlan, RollingKernelState,
    RollingMetricsRecorder, RollingStage, RollingWork, StateCharge, StreamKernelUpdate,
    TimedSample, TypedEntityState, TypedFrame, TypedGroupInput, TypedRowInputs, TypedWindowState,
    WindowAccumulator, add_float64, dense_entity_ids, encode_arrays, internal_error,
    operator_error, remove_float64, valid_float64,
};
use crate::Result;

enum RoutedEntity {
    Cached { resident: usize, key_bytes: usize },
    Canonical(Vec<u8>),
}

struct InPlaceRouting<'a> {
    entities: Vec<RoutedEntity>,
    rows: EntityRows,
    entity_ids: Vec<usize>,
    direct_names: Vec<&'a str>,
}

pub(super) struct InPlaceUpdate {
    residents: Vec<usize>,
    key_bytes: Vec<usize>,
    new_local_keys: Vec<(usize, Vec<u8>)>,
    new_direct_keys: Vec<(usize, String)>,
    // Empty for an all-new batch. Otherwise aligned with residents, with None for new keys.
    undo: Vec<Option<TypedEntityUndo>>,
    duration_windows: Vec<WindowBeforeImage>,
    previous_charge: StateCharge,
}

struct TypedEntityUndo {
    transition_count: u64,
    groups: NumericGroupsUndo,
}

#[allow(
    clippy::large_enum_variant,
    reason = "single-group undo stays on the stack to avoid a per-batch allocation"
)]
enum NumericGroupsUndo {
    One(Float64NumericUndo),
    Many(Vec<Float64NumericUndo>),
    Durations(DurationUndo),
}

impl NumericGroupsUndo {
    fn as_mut_slice(&mut self) -> &mut [Float64NumericUndo] {
        match self {
            Self::One(group) => std::slice::from_mut(group),
            Self::Many(groups) => groups.as_mut_slice(),
            Self::Durations(_) => unreachable!("shared Duration uses its combined undo"),
        }
    }
}

struct Float64NumericUndo {
    accumulator: WindowAccumulator,
    original_remaining: usize,
    original_capacity: usize,
    evicted: EvictedSamples,
}

pub(super) enum EvictedSamples {
    None,
    One(TimedSample<f64>),
    Many(Vec<TimedSample<f64>>),
}

impl EvictedSamples {
    pub(super) fn push(&mut self, sample: TimedSample<f64>) {
        match self {
            Self::None => *self = Self::One(sample),
            Self::One(first) => {
                *self = Self::Many(vec![*first, sample]);
            }
            Self::Many(samples) => samples.push(sample),
        }
    }

    pub(super) fn restore(self, values: &mut std::collections::VecDeque<TimedSample<f64>>) {
        match self {
            Self::None => {}
            Self::One(sample) => values.push_front(sample),
            Self::Many(samples) => {
                for sample in samples.into_iter().rev() {
                    values.push_front(sample);
                }
            }
        }
    }
}

impl Float64NumericUndo {
    fn new(state: &Float64NumericState) -> Self {
        Self {
            accumulator: state.accumulator,
            original_remaining: state.samples.len(),
            original_capacity: state.samples.values.capacity(),
            evicted: EvictedSamples::None,
        }
    }

    fn rollback(self, state: &mut Float64NumericState) {
        state.accumulator = self.accumulator;
        state.samples.values.truncate(self.original_remaining);
        self.evicted.restore(&mut state.samples.values);
        state.samples.values.shrink_to(self.original_capacity);
    }
}

impl TypedEntityUndo {
    fn new(
        entity: &TypedEntityState,
        duration_windows: &mut Vec<WindowBeforeImage>,
    ) -> Result<Self> {
        fn snapshot(group: &TypedWindowState) -> Result<Float64NumericUndo> {
            match group {
                TypedWindowState::Numeric(state) => Ok(Float64NumericUndo::new(state)),
                _ => Err(internal_error(
                    "in-place rolling state does not match its numeric plan",
                )),
            }
        }

        let groups = match (entity.shared_duration.as_deref(), entity.groups.as_ref()) {
            (Some(tape), groups) => {
                NumericGroupsUndo::Durations(DurationUndo::new(tape, groups, duration_windows)?)
            }
            (None, [group]) => NumericGroupsUndo::One(snapshot(group)?),
            (None, groups) => {
                NumericGroupsUndo::Many(groups.iter().map(snapshot).collect::<Result<Vec<_>>>()?)
            }
        };
        Ok(Self {
            transition_count: entity.transition_count,
            groups,
        })
    }

    fn rollback(self, entity: &mut TypedEntityState, duration_windows: &[WindowBeforeImage]) {
        entity.transition_count = self.transition_count;
        match self.groups {
            NumericGroupsUndo::Durations(undo) => {
                let tape = entity
                    .shared_duration
                    .as_deref_mut()
                    .expect("shared Duration undo has its tape");
                undo.rollback(tape, &mut entity.groups, duration_windows);
            }
            NumericGroupsUndo::One(undo) => {
                if let TypedWindowState::Numeric(state) = &mut entity.groups[0] {
                    undo.rollback(state);
                }
            }
            NumericGroupsUndo::Many(undos) => {
                for (group, undo) in entity.groups.iter_mut().zip(undos) {
                    if let TypedWindowState::Numeric(state) = group {
                        undo.rollback(state);
                    }
                }
            }
        }
    }
}

fn inspect_residents(
    state: &mut RollingKernelState,
    entities: &mut [RoutedEntity],
    direct_names: &[&str],
    group_count: usize,
    node_id: &str,
) -> Result<Option<InPlaceUpdate>> {
    let mut previous_charge = StateCharge::default();
    let mut residents = Vec::with_capacity(entities.len());
    let mut key_bytes = Vec::with_capacity(entities.len());
    let mut new_local_keys = Vec::new();
    let entity_count = entities.len();
    let mut undo = Vec::new();
    let mut duration_windows = Vec::new();
    for (local, key) in entities.iter_mut().enumerate() {
        let (resident, encoded_bytes) = match key {
            RoutedEntity::Cached {
                resident,
                key_bytes,
            } => (*resident, *key_bytes),
            RoutedEntity::Canonical(bytes) => {
                let Some(&resident) = state.entities.get(bytes.as_slice()) else {
                    residents.push(usize::MAX);
                    key_bytes.push(bytes.len());
                    new_local_keys.push((local, std::mem::take(bytes)));
                    if !undo.is_empty() {
                        undo.push(None);
                    }
                    continue;
                };
                (resident, bytes.len())
            }
        };
        let entity = &state.states[resident];
        if Arc::strong_count(entity) != 1 {
            return Ok(None);
        }
        let charge = entity.charge(encoded_bytes, node_id)?;
        if matches!(key, RoutedEntity::Canonical(_))
            && let Some(name) = direct_names.get(local)
        {
            state
                .direct_entities
                .insert((*name).to_owned(), (resident, encoded_bytes));
        }
        previous_charge = previous_charge.checked_add(charge, node_id)?;
        residents.push(resident);
        key_bytes.push(encoded_bytes);
        if undo.is_empty() {
            undo.reserve_exact(entity_count);
            undo.resize_with(local, || None);
        }
        let previous = if state.share_durations {
            None
        } else {
            Some(TypedEntityUndo::new(entity, &mut duration_windows)?)
        };
        undo.push(previous);
    }
    if state.share_durations {
        duration_windows = snapshot_duration_windows(
            state,
            &residents,
            &mut undo,
            residents.len() - new_local_keys.len(),
            group_count,
            node_id,
        )?;
    }
    Ok(Some(InPlaceUpdate {
        new_direct_keys: Vec::new(),
        residents,
        key_bytes,
        undo,
        duration_windows,
        new_local_keys,
        previous_charge,
    }))
}

// Delay the pooled allocation until all resident entities passed the exclusivity check.
fn snapshot_duration_windows(
    state: &RollingKernelState,
    residents: &[usize],
    undo: &mut [Option<TypedEntityUndo>],
    existing: usize,
    group_count: usize,
    node_id: &str,
) -> Result<Vec<WindowBeforeImage>> {
    let window_count = existing
        .checked_mul(group_count)
        .ok_or_else(|| operator_error(node_id, "rolling undo window count overflowed"))?;
    let mut windows = Vec::new();
    windows.try_reserve_exact(window_count).map_err(|error| {
        operator_error(
            node_id,
            &format!("cannot reserve rolling undo windows: {error}"),
        )
    })?;
    for (&resident, previous) in residents.iter().zip(undo) {
        if let Some(entity) = state.states.get(resident) {
            *previous = Some(TypedEntityUndo::new(entity, &mut windows)?);
        }
    }
    Ok(windows)
}

impl InPlaceUpdate {
    fn resolve(
        plan: &RollingKernelPlan,
        state: &mut RollingKernelState,
        routing: InPlaceRouting<'_>,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<Option<(Self, EntityRows, Vec<usize>)>> {
        let InPlaceRouting {
            mut entities,
            rows,
            entity_ids,
            direct_names,
        } = routing;
        if let Some(recorder) = observer {
            recorder.add(RollingWork::ResolvedRows, entity_ids.len());
            recorder.add(RollingWork::TouchedEntities, entities.len());
        }
        let _stage = observer.map(|recorder| recorder.stage(RollingStage::StatePreparation));
        let Some(mut update) = inspect_residents(
            state,
            &mut entities,
            &direct_names,
            plan.groups.len(),
            node_id,
        )?
        else {
            return Ok(None);
        };
        for (local, key) in &update.new_local_keys {
            #[cfg(test)]
            super::INSTALLATION_VISITS.with(|count| count.set(count.get() + 1));
            let local = *local;
            let resident = state.states.len();
            state.entities.insert(key.clone(), resident);
            state
                .states
                .push(Arc::new(TypedEntityState::with_duration_storage(
                    &plan.groups,
                    rows[local].count,
                    state.share_durations,
                )));
            update.residents[local] = resident;
            if let Some(name) = direct_names.get(local) {
                let name = (*name).to_owned();
                state
                    .direct_entities
                    .insert(name.clone(), (resident, update.key_bytes[local]));
                update.new_direct_keys.push((resident, name));
            }
        }
        Ok(Some((update, rows, entity_ids)))
    }

    pub(super) fn charge_change(
        &self,
        base: &RollingKernelState,
        node_id: &str,
    ) -> Result<(StateCharge, StateCharge)> {
        let mut new = StateCharge::default();
        for (&resident, &key_bytes) in self.residents.iter().zip(&self.key_bytes) {
            let next = base.states[resident].charge(key_bytes, node_id)?;
            new = new.checked_add(next, node_id)?;
        }
        Ok((self.previous_charge, new))
    }

    pub(super) fn rollback(mut self, base: &mut RollingKernelState) {
        let mut undo = self.undo.into_iter().rev();
        for (local_index, &resident) in self.residents.iter().enumerate().rev() {
            if let Some(Some(previous)) = undo.next() {
                previous.rollback(
                    Arc::get_mut(&mut base.states[resident])
                        .expect("in-place rolling entities remain exclusive"),
                    &self.duration_windows,
                );
                continue;
            }
            let (key_local, key) = self
                .new_local_keys
                .pop()
                .expect("in-place rolling new entity has a resident key");
            debug_assert_eq!(key_local, local_index);
            base.entities.remove(key.as_slice());
            if let Some((direct_resident, name)) = self.new_direct_keys.pop() {
                debug_assert_eq!(direct_resident, resident);
                base.direct_entities.remove(&name);
            }
            debug_assert_eq!(resident, base.states.len() - 1);
            base.states.pop();
        }
    }
}

fn route_direct_entities<'a>(
    state: &RollingKernelState,
    entities: &'a StringArray,
    node_id: &str,
) -> Result<InPlaceRouting<'a>> {
    let values = (0..entities.len()).map(|row| entities.value(row));
    let (names, rows, entity_ids) = dense_entity_ids(values, state.states.len().max(16));
    let mut misses = Vec::new();
    let mut routed = names
        .iter()
        .copied()
        .enumerate()
        .map(|(local, name)| {
            if let Some(&(resident, key_bytes)) = state.direct_entities.get(name) {
                RoutedEntity::Cached {
                    resident,
                    key_bytes,
                }
            } else {
                misses.push((local, name));
                RoutedEntity::Canonical(Vec::new())
            }
        })
        .collect::<Vec<_>>();
    if !misses.is_empty() {
        let distinct: ArrayRef = Arc::new(StringArray::from_iter_values(
            misses.iter().map(|(_, name)| *name),
        ));
        let encoded = encode_arrays(&[distinct], node_id)?;
        for (row, (local, _)) in misses.iter().enumerate() {
            routed[*local] = RoutedEntity::Canonical(encoded.row(row).data().to_vec());
        }
        #[cfg(test)]
        super::record_direct_entity_key_encodings(misses.len());
    }
    Ok(InPlaceRouting {
        entities: routed,
        rows,
        entity_ids,
        direct_names: names,
    })
}

impl RollingKernelPlan {
    pub(in crate::operator::rolling) fn supports_inplace_ordered_stream(
        &self,
        input: &RecordBatch,
    ) -> bool {
        input.num_rows() < ENTITY_PARALLEL_MIN_ROWS
            && self.supports_deferred_history()
            && self.shared_rows.is_none()
            && super::mean::MeanKernel::compile(self).is_none()
    }

    fn route_in_place<'a>(
        &self,
        state: &RollingKernelState,
        input: &'a RecordBatch,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<InPlaceRouting<'a>> {
        let _stage = observer.map(|recorder| recorder.stage(RollingStage::EntityResolution));
        if let Some(super::DirectEntities::Utf8(entities)) =
            super::direct_entity_column(self, input)
        {
            return route_direct_entities(state, entities, node_id);
        }
        let routing = self.encoded_entity_routing(input, state.states.len().max(16), node_id)?;
        Ok(InPlaceRouting {
            entities: routing
                .keys
                .into_iter()
                .map(RoutedEntity::Canonical)
                .collect(),
            rows: routing.rows,
            entity_ids: routing.entity_ids,
            direct_names: Vec::new(),
        })
    }

    fn ordered_event_times(
        &self,
        input: &RecordBatch,
        node_id: &str,
    ) -> Result<TimestampMicrosecondArray> {
        Ok(input
            .column(self.event_time_index)
            .as_any()
            .downcast_ref::<TimestampMicrosecondArray>()
            .ok_or_else(|| {
                operator_error(
                    node_id,
                    "rolling event-time value is not a microsecond timestamp",
                )
            })?
            .clone())
    }

    pub(in crate::operator::rolling) fn prepare_ordered_stream_in_place(
        &self,
        state: &mut RollingKernelState,
        input: &RecordBatch,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<Option<StreamKernelUpdate>> {
        self.validate_state(state, node_id)?;
        let columns = self.typed_inputs(input, node_id)?;
        let event_times = self.ordered_event_times(input, node_id)?;
        let last_identity = self.last_ordered_identity(input, node_id)?;
        let routing = self.route_in_place(state, input, node_id, observer)?;
        let Some((mut in_place, entity_rows, entity_ids)) =
            InPlaceUpdate::resolve(self, state, routing, node_id, observer)?
        else {
            return Ok(None);
        };
        let inputs = TypedRowInputs {
            columns: &columns,
            event_times: &event_times,
            entity_ids: &entity_ids,
        };
        let result = self.eval_in_place_builders(
            inputs,
            &columns,
            input.num_rows(),
            state,
            &mut in_place,
            node_id,
            observer,
        );
        let update = self.build_in_place_update(
            in_place,
            entity_ids,
            entity_rows,
            input.num_rows(),
            last_identity,
        );
        complete_in_place_update(update, state, result)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal in-place execution borrows prepared inputs and state slices"
    )]
    fn eval_in_place_builders(
        &self,
        inputs: TypedRowInputs<'_>,
        columns: &[TypedGroupInput],
        input_rows: usize,
        state: &mut RollingKernelState,
        in_place: &mut InPlaceUpdate,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<Vec<ArrayRef>> {
        let mut builders = self
            .outputs
            .iter()
            .map(|output| DerivedBuilder::new_with_inputs(*output, input_rows, columns))
            .collect::<Result<Vec<_>>>()?;
        {
            let _stage = observer.map(|recorder| recorder.stage(RollingStage::NumericUpdate));
            fill_rows(
                self,
                inputs,
                state,
                in_place,
                &mut builders,
                node_id,
                observer,
            )?;
        }
        let _stage = observer.map(|recorder| recorder.stage(RollingStage::ArrowOutput));
        builders
            .into_iter()
            .map(DerivedBuilder::finish)
            .collect::<Result<Vec<_>>>()
    }

    fn build_in_place_update(
        &self,
        in_place: InPlaceUpdate,
        entity_ids: Vec<usize>,
        entity_rows: EntityRows,
        input_rows: usize,
        last_identity: Option<Vec<u8>>,
    ) -> StreamKernelUpdate {
        StreamKernelUpdate {
            execution: RollingKernelExecution {
                columns: Vec::new(),
                entity_ids,
                entity_rows,
                metrics: RollingKernelMetrics {
                    entities: in_place.residents.len(),
                    input_rows,
                    output_rows: input_rows,
                    ..RollingKernelMetrics::default()
                },
                state: RollingKernelState {
                    kernel_fingerprint: Some(self.fingerprint.clone()),
                    last_identity,
                    ..RollingKernelState::default()
                },
            },
            chunked_columns: None,
            in_place: Some(in_place),
            slab: None,
        }
    }
}

fn complete_in_place_update(
    mut update: StreamKernelUpdate,
    state: &mut RollingKernelState,
    result: Result<Vec<ArrayRef>>,
) -> Result<Option<StreamKernelUpdate>> {
    match result {
        Ok(columns) => {
            update.execution.columns = columns;
            Ok(Some(update))
        }
        Err(error) => {
            update.rollback(state);
            Err(error)
        }
    }
}

fn update_entity_groups_reversible(
    plan: &RollingKernelPlan,
    inputs: TypedRowInputs<'_>,
    row_index: usize,
    entity: &mut TypedEntityState,
    previous: Option<&mut TypedEntityUndo>,
    node_id: &str,
) -> Result<()> {
    let Some(previous) = previous else {
        return super::update_typed_groups(
            inputs.columns,
            inputs.event_times.value(row_index),
            entity,
            row_index,
            plan.nan_as_value,
            node_id,
        );
    };
    if let NumericGroupsUndo::Durations(undo) = &mut previous.groups {
        let samples = entity
            .shared_duration
            .as_deref_mut()
            .expect("shared Duration undo has its tape");
        let sample = samples.update(
            &mut entity.groups,
            &inputs.columns[0],
            row_index,
            inputs.event_times.value(row_index),
            plan.nan_as_value,
            node_id,
        )?;
        samples.commit(sample, |removed| undo.removed(removed));
        return Ok(());
    }
    for ((group, input), undo) in entity
        .groups
        .iter_mut()
        .zip(inputs.columns)
        .zip(previous.groups.as_mut_slice())
    {
        let (TypedWindowState::Numeric(group), TypedGroupInput::Single(input)) = (group, input)
        else {
            return Err(internal_error(
                "in-place rolling group state does not match its input plan",
            ));
        };
        group.update_reversible(
            inputs.event_times.value(row_index),
            valid_float64(input, row_index, plan.nan_as_value),
            undo,
            node_id,
        )?;
    }
    Ok(())
}

struct InPlaceRowContext<'a> {
    plan: &'a RollingKernelPlan,
    inputs: TypedRowInputs<'a>,
    builders: &'a mut [DerivedBuilder],
    node_id: &'a str,
}

fn process_row(
    context: &mut InPlaceRowContext<'_>,
    row_index: usize,
    local: usize,
    state: &mut RollingKernelState,
    update: &mut InPlaceUpdate,
    processed: &mut usize,
) -> Result<()> {
    let resident = update.residents[local];
    let entity = Arc::get_mut(&mut state.states[resident])
        .ok_or_else(|| internal_error("in-place rolling entity lost exclusive ownership"))?;
    entity.transition_count = entity.transition_count.checked_add(1).ok_or_else(|| {
        operator_error(
            context.node_id,
            "rolling entity transition count overflowed",
        )
    })?;
    *processed += 1;
    update_entity_groups_reversible(
        context.plan,
        context.inputs,
        row_index,
        entity,
        update.undo.get_mut(local).and_then(Option::as_mut),
        context.node_id,
    )?;
    super::append_typed_outputs::<false>(
        &context.plan.outputs,
        context.builders,
        entity,
        context.inputs.columns,
        row_index,
        context.node_id,
    )
}

fn fill_rows(
    plan: &RollingKernelPlan,
    inputs: TypedRowInputs<'_>,
    state: &mut RollingKernelState,
    update: &mut InPlaceUpdate,
    builders: &mut [DerivedBuilder],
    node_id: &str,
    observer: Option<&RollingMetricsRecorder>,
) -> Result<()> {
    let mut processed = 0;
    let mut context = InPlaceRowContext {
        plan,
        inputs,
        builders,
        node_id,
    };
    let result = (|| {
        for (row_index, &local) in inputs.entity_ids.iter().enumerate() {
            process_row(
                &mut context,
                row_index,
                local,
                state,
                update,
                &mut processed,
            )?;
        }
        Ok(())
    })();
    if let Some(recorder) = observer {
        recorder.add(RollingWork::NumericRows, processed);
    }
    result
}

impl Float64NumericState {
    fn update_reversible(
        &mut self,
        event_time: i64,
        sample: Option<f64>,
        undo: &mut Float64NumericUndo,
        node_id: &str,
    ) -> Result<()> {
        match self.samples.frame {
            TypedFrame::Rows(window) => {
                self.update_rows_reversible(event_time, sample, window, undo, node_id)
            }
            TypedFrame::Duration(_) => {
                self.update_duration_reversible(event_time, sample, undo, node_id)
            }
        }
    }

    fn update_rows_reversible(
        &mut self,
        event_time: i64,
        sample: Option<f64>,
        window: usize,
        undo: &mut Float64NumericUndo,
        node_id: &str,
    ) -> Result<()> {
        let leaving = (self.samples.values.len() >= window)
            .then(|| self.samples.values.front().and_then(|sample| sample.value))
            .flatten();
        self.accumulator
            .numeric
            .rows(leaving, sample)
            .map_err(|error| super::float_arithmetic_error(error, node_id))?;
        self.samples.push(event_time, sample);
        self.samples
            .expire_reversible(event_time, undo, |_| Ok(()))?;
        self.accumulator
            .numeric
            .finish_rows(
                window,
                self.samples.values.iter().map(|sample| sample.value),
            )
            .map_err(|error| super::float_arithmetic_error(error, node_id))
    }

    fn update_duration_reversible(
        &mut self,
        event_time: i64,
        sample: Option<f64>,
        undo: &mut Float64NumericUndo,
        node_id: &str,
    ) -> Result<()> {
        let accumulator = &mut self.accumulator;
        self.samples
            .expire_reversible(event_time, undo, |value| remove_float64(accumulator, value))?;
        self.accumulator.numeric.reset_if_empty();
        if let Some(sample) = sample {
            add_float64(&mut self.accumulator, sample, node_id)?;
        }
        self.samples.push(event_time, sample);
        self.accumulator
            .numeric
            .finish_duration(self.samples.values.iter().map(|sample| sample.value))
            .map_err(|error| super::float_arithmetic_error(error, node_id))
    }
}

impl super::SlidingSampleQueue<f64> {
    fn expire_reversible(
        &mut self,
        event_time: i64,
        undo: &mut Float64NumericUndo,
        mut on_remove: impl FnMut(f64) -> Result<()>,
    ) -> Result<()> {
        loop {
            let expired = match self.frame {
                TypedFrame::Rows(window) => self.values.len() > window,
                TypedFrame::Duration(micros) => {
                    let bound = i128::from(event_time) - i128::from(micros);
                    self.values
                        .front()
                        .is_some_and(|sample| i128::from(sample.event_time) <= bound)
                }
            };
            if !expired {
                return Ok(());
            }
            let sample = self
                .values
                .pop_front()
                .expect("an expiring rolling queue has a front sample");
            if undo.original_remaining > 0 {
                undo.original_remaining -= 1;
                undo.evicted.push(sample);
            }
            if let Some(value) = sample.value {
                on_remove(value)?;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warm_direct_routing_uses_one_slot_per_resident() {
        let names = (0..128).map(|id| format!("key-{id}")).collect::<Vec<_>>();
        let entities = StringArray::from_iter_values(&names);
        let encoded = encode_arrays(&[Arc::new(entities.clone()) as ArrayRef], "r").unwrap();
        let plan = super::super::TypedGroupPlan::Numeric {
            input_index: 0,
            frame: TypedFrame::Duration(6),
            dispersion: false,
        };
        let mut state = RollingKernelState::default();
        for (resident, name) in names.iter().enumerate() {
            let key = encoded.row(resident).data().to_vec();
            state
                .direct_entities
                .insert(name.clone(), (resident, key.len()));
            state.entities.insert(key, resident);
            state
                .states
                .push(Arc::new(TypedEntityState::new(&[plan], 1)));
        }
        let dense = allocation_counter::measure(|| {
            let values = (0..entities.len()).map(|row| entities.value(row));
            std::hint::black_box(dense_entity_ids(values, state.states.len().max(16)));
        });
        let routed = allocation_counter::measure(|| {
            std::hint::black_box(route_direct_entities(&state, &entities, "r").unwrap());
        });
        let scratch = routed.bytes_total - dense.bytes_total;
        let one_slot_per_resident = u64::try_from(names.len() * size_of::<Vec<u8>>()).unwrap();
        eprintln!(
            "additional direct routing storage {scratch} B for {} residents",
            names.len()
        );
        assert!(scratch <= one_slot_per_resident, "{routed:?} vs {dense:?}");
    }

    fn warm_state() -> Float64NumericState {
        let mut state = Float64NumericState::new(TypedFrame::Duration(6), 1);
        state.update(1, Some(1.0), "r").unwrap();
        state
    }

    #[test]
    fn new_duration_entities_need_no_saved_windows() {
        const ENTITIES: usize = 128;
        let groups = [3, 8, 15].map(|width| super::super::TypedGroupPlan::Numeric {
            input_index: 0,
            frame: TypedFrame::Duration(width),
            dispersion: true,
        });
        let plan = super::super::tests::plan(groups.to_vec(), vec![]);
        let names = StringArray::from_iter_values((0..ENTITIES).map(|i| format!("key-{i}")));
        let mut state = RollingKernelState {
            share_durations: true,
            ..Default::default()
        };
        let routing = route_direct_entities(&state, &names, "r").unwrap();
        let mut resolved = None;
        let allocations = allocation_counter::measure(|| {
            resolved = InPlaceUpdate::resolve(&plan, &mut state, routing, "r", None).unwrap();
        });
        let (update, _, _) = resolved.unwrap();
        assert_eq!(state.states.len(), ENTITIES);
        eprintln!(
            "new Duration state allocation {allocations:?}, saved windows {} (capacity {})",
            update.duration_windows.len(),
            update.duration_windows.capacity()
        );
        assert_eq!(update.duration_windows.capacity(), 0);
        assert_eq!(update.undo.capacity(), 0);
        update.rollback(&mut state);
        assert!(state.states.is_empty());
        assert!(state.entities.is_empty());
        assert!(state.direct_entities.is_empty());
    }

    #[test]
    fn shared_duration_inspection_uses_one_batch_of_window_before_images() {
        const ENTITIES: usize = 128;
        let plans = [3, 8, 15].map(|width| super::super::TypedGroupPlan::Numeric {
            input_index: 0,
            frame: TypedFrame::Duration(width),
            dispersion: true,
        });
        let mut state = RollingKernelState {
            share_durations: true,
            states: (0..ENTITIES)
                .map(|_| Arc::new(TypedEntityState::with_duration_storage(&plans, 1, true)))
                .collect(),
            ..RollingKernelState::default()
        };
        let mut keys = (0..ENTITIES)
            .map(|resident| RoutedEntity::Cached {
                resident,
                key_bytes: 8,
            })
            .collect::<Vec<_>>();
        let measured = allocation_counter::measure(|| {
            let inspected = inspect_residents(&mut state, &mut keys, &[], plans.len(), "r")
                .unwrap()
                .unwrap();
            assert_eq!(inspected.undo.len(), ENTITIES);
            assert!(inspected.undo.iter().all(Option::is_some));
            std::hint::black_box(inspected);
        });
        eprintln!("shared Duration inspection {measured:?}");
        assert!(measured.count_total <= 4, "{measured:?}");
    }

    #[test]
    fn test_shared_duration_undo_funds_all_accumulators_and_cursors_once() {
        let plans = [3, 8, 15].map(|width| super::super::TypedGroupPlan::Numeric {
            input_index: 0,
            frame: TypedFrame::Duration(width),
            dispersion: true,
        });
        let entity = TypedEntityState::with_duration_storage(&plans, 1, true);
        let measured = allocation_counter::measure(|| {
            std::hint::black_box(TypedEntityUndo::new(&entity, &mut Vec::new()).unwrap());
        });
        assert_eq!(measured.count_total, 1, "{measured:?}");
    }

    #[test]
    fn single_group_undo_snapshot_does_not_allocate() {
        let entity = TypedEntityState {
            groups: vec![TypedWindowState::Numeric(warm_state())].into_boxed_slice(),
            shared_duration: None,
            shared_rows: None,
            transition_count: 1,
        };
        let measured = allocation_counter::measure(|| {
            TypedEntityUndo::new(&entity, &mut Vec::new()).unwrap();
        });
        assert_eq!(measured.count_total, 0, "{measured:?}");
    }

    #[test]
    fn single_eviction_undo_does_not_allocate() {
        let mut state = warm_state();
        let mut undo = Float64NumericUndo::new(&state);
        let measured = allocation_counter::measure(|| {
            state
                .update_reversible(10, Some(10.0), &mut undo, "r")
                .unwrap();
        });
        assert_eq!(measured.count_total, 0, "{measured:?}");
    }
}
