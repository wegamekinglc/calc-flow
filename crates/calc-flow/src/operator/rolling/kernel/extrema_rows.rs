//! Single Float64 Rows extrema, preserving each queue's tie and expiry rules.

use super::{
    Arc, Array, DerivedBuilder, ExtremaValue, Float64Array, Float64Builder, FloatRowsExtrema,
    OutputStorage, Result, RollingKernelPlan, RollingMetricsRecorder, RollingWork, ScanKind,
    Statistic, TimedExtremaSample, TypedEntityState, TypedExtremaState, TypedFrame,
    TypedGroupInput, TypedGroupPlan, TypedOutputKind, TypedRowInputs, TypedWindowState,
    UInt64Builder, append_float_extrema, internal_error, operator_error, valid_float64,
    visit_single_rows,
};

#[cfg(test)]
thread_local! {
    pub(super) static ROW_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn try_fill(
    plan: &RollingKernelPlan,
    inputs: TypedRowInputs<'_>,
    states: &mut [Arc<TypedEntityState>],
    builders: &mut [DerivedBuilder],
    node: &str,
    observer: Option<&RollingMetricsRecorder>,
) -> Result<bool> {
    let ([group], [output], [TypedGroupInput::Single(values)], [builder]) = (
        plan.groups.as_slice(),
        plan.outputs.as_slice(),
        inputs.columns,
        builders,
    ) else {
        return Ok(false);
    };
    if output.group != 0 || states.len() > inputs.entity_ids.len() / 2 {
        return Ok(false);
    }
    let rows = Rows {
        inputs,
        values,
        minimum: output.min_periods,
        node,
        observer,
    };
    match (group, output.kind, builder) {
        (
            TypedGroupPlan::Extrema {
                frame: TypedFrame::Rows(window),
                storage: OutputStorage::Float64,
                ..
            },
            TypedOutputKind::Statistic(Statistic::Min | Statistic::Max),
            DerivedBuilder::Float(builder, OutputStorage::Float64),
        ) => rows.fill_values(*window, states, builder),
        (
            TypedGroupPlan::Scan {
                kind: ScanKind::Argmax | ScanKind::Argmin,
                window,
                storage: OutputStorage::Float64,
                ..
            },
            TypedOutputKind::Scan(ScanKind::Argmax | ScanKind::Argmin),
            DerivedBuilder::Count(builder),
        ) => rows.fill_ages(*window, states, builder),
        _ => Ok(false),
    }
}

struct Rows<'a> {
    inputs: TypedRowInputs<'a>,
    values: &'a Float64Array,
    minimum: u64,
    node: &'a str,
    observer: Option<&'a RollingMetricsRecorder>,
}

impl Rows<'_> {
    fn fill_values(
        self,
        window: usize,
        states: &mut [Arc<TypedEntityState>],
        builder: &mut Float64Builder,
    ) -> Result<bool> {
        let Self {
            inputs,
            values,
            minimum,
            node,
            observer,
        } = self;
        if let Some(cycle) = Cycle::prove(inputs, values, minimum, states, window, false) {
            let start = builder.values_slice().len();
            builder.append_value_n(0.0, values.len());
            let out = &mut builder.values_slice_mut()[start..];
            return cycle.visit(states, observer, |id, group| {
                let TypedWindowState::Extrema(state) = group else {
                    unreachable!()
                };
                cycle.value_column(id, state, out, node)
            });
        }
        visit_single_rows(states, inputs.entity_ids, node, observer, |group, row| {
            #[cfg(test)]
            ROW_VISITS.set(ROW_VISITS.get() + 1);
            let TypedWindowState::Extrema(state) = group else {
                return Err(internal_error("typed Float64 extrema state mismatch"));
            };
            let sample = valid_float64(values, row, false).map(ExtremaValue::Float);
            state.update(inputs.event_times.value(row), sample, node)?;
            if state.valid_count < minimum {
                builder.append_null();
                Ok(())
            } else {
                append_float_extrema(builder, state)
            }
        })?;
        Ok(true)
    }

    fn fill_ages(
        self,
        window: usize,
        states: &mut [Arc<TypedEntityState>],
        builder: &mut UInt64Builder,
    ) -> Result<bool> {
        let Self {
            inputs,
            values,
            minimum,
            node,
            observer,
        } = self;
        if let Some(cycle) = Cycle::prove(inputs, values, minimum, states, window, true) {
            let start = builder.values_slice().len();
            builder.append_value_n(0, values.len());
            let out = &mut builder.values_slice_mut()[start..];
            return cycle.visit(states, observer, |id, group| {
                let TypedWindowState::FloatRowsExtrema(state) = group else {
                    unreachable!()
                };
                cycle.age_column(id, state, out);
                Ok(())
            });
        }
        visit_single_rows(states, inputs.entity_ids, node, observer, |group, row| {
            #[cfg(test)]
            ROW_VISITS.set(ROW_VISITS.get() + 1);
            let TypedWindowState::FloatRowsExtrema(state) = group else {
                return Err(internal_error("typed Float64 arg extrema state mismatch"));
            };
            let position = state
                .position
                .checked_add(1)
                .ok_or_else(|| operator_error(node, "typed rolling scan ordinal overflowed"))?;
            state.advance(position, valid_float64(values, row, false));
            let age = if state.valid_count() < minimum {
                None
            } else {
                state.age()
            };
            builder.append_option(age);
            Ok(())
        })?;
        Ok(true)
    }
}

struct Cycle<'a> {
    values: &'a [f64],
    times: &'a [i64],
    width: usize,
    ticks: u64,
    window: usize,
}

impl<'a> Cycle<'a> {
    fn prove(
        inputs: TypedRowInputs<'a>,
        values: &'a Float64Array,
        minimum: u64,
        states: &[Arc<TypedEntityState>],
        window: usize,
        age: bool,
    ) -> Option<Self> {
        let width = states.len();
        let ids = inputs.entity_ids;
        if minimum > 1 || window == 0 || !complete_cycles(ids, width, window, values) {
            return None;
        }
        let ticks = u64::try_from(ids.len() / width).ok()?;
        // Keep row order whenever a counter might fail in the middle of a batch.
        if !states
            .iter()
            .all(|entity| ready(entity, window, ticks, age))
            || values.values().iter().any(|x| x.is_nan())
        {
            return None;
        }
        Some(Self {
            values: values.values(),
            times: inputs.event_times.values(),
            width,
            ticks,
            window,
        })
    }

    fn visit(
        &self,
        states: &mut [Arc<TypedEntityState>],
        observer: Option<&RollingMetricsRecorder>,
        mut advance: impl FnMut(usize, &mut TypedWindowState) -> Result<()>,
    ) -> Result<bool> {
        let mut copied = 0;
        for (id, entity) in states.iter_mut().enumerate() {
            copied += usize::from(Arc::strong_count(entity) > 1);
            let entity = Arc::make_mut(entity);
            entity.transition_count += self.ticks;
            advance(id, &mut entity.groups[0])?;
        }
        if let Some(recorder) = observer {
            recorder.add(RollingWork::CopiedEntities, copied);
            recorder.add(RollingWork::NumericRows, self.values.len());
        }
        Ok(true)
    }

    fn value_column(
        &self,
        id: usize,
        state: &mut TypedExtremaState,
        out: &mut [f64],
        node: &str,
    ) -> Result<()> {
        let window = u64::try_from(self.window).expect("window fits u64");
        let end = state.next_ordinal + self.ticks;
        let rows = (id..out.len()).step_by(self.width);
        for (ordinal, row) in (state.next_ordinal..end).zip(rows) {
            state.add_candidate(ordinal, ExtremaValue::Float(self.values[row]), node)?;
            if state
                .candidates
                .front()
                .is_some_and(|(pos, _)| ordinal - pos == window)
            {
                state.candidates.pop_front();
            }
            let Some((_, ExtremaValue::Float(value))) = state.candidates.front() else {
                unreachable!("inserting a dense Float64 sample leaves a candidate");
            };
            out[row] = *value;
        }
        state.next_ordinal = end;
        state.valid_count = window;
        // Reproduce the push-before-expire high-water mark for capacity charging.
        state.values.clear();
        let start = out.len() - self.width * (self.window + 1) + id;
        let rows = (start..out.len()).step_by(self.width);
        for (ordinal, row) in (end - (window + 1)..end).zip(rows) {
            state.values.push_back(TimedExtremaSample {
                ordinal,
                event_time: self.times[row],
                value: Some(ExtremaValue::Float(self.values[row])),
            });
        }
        state.values.pop_front();
        Ok(())
    }

    fn age_column(&self, id: usize, state: &mut FloatRowsExtrema, out: &mut [u64]) {
        for row in (id..out.len()).step_by(self.width) {
            state.advance(state.position + 1, Some(self.values[row]));
            out[row] = state.age().expect("dense sample leaves a candidate");
        }
    }
}

fn complete_cycles(ids: &[usize], width: usize, window: usize, values: &Float64Array) -> bool {
    values.len() == ids.len()
        && values.null_count() == 0
        && (1..=super::REPEATED_UTF8_MAX_PERIOD).contains(&width)
        && ids.len().is_multiple_of(width)
        && ids.len() / width > window
        && ids[..width].iter().copied().eq(0..width)
        && ids[width..] == ids[..ids.len() - width]
}

fn ready(entity: &TypedEntityState, window: usize, ticks: u64, age: bool) -> bool {
    if entity.transition_count.checked_add(ticks).is_none() {
        return false;
    }
    match (age, &*entity.groups) {
        (true, [TypedWindowState::FloatRowsExtrema(state)]) => {
            state.window == window
                && state.missing.is_empty()
                && state.position.checked_add(ticks).is_some()
        }
        (false, [TypedWindowState::Extrema(state)]) => value_queue_ready(state, window, ticks),
        _ => false,
    }
}

fn value_queue_ready(state: &TypedExtremaState, window: usize, ticks: u64) -> bool {
    matches!(state.frame, TypedFrame::Rows(n) if n == window)
        && state.next_ordinal.checked_add(ticks).is_some()
        && state.valid_count.checked_add(ticks).is_some()
        && usize::try_from(state.valid_count) == Ok(state.values.len())
        && state.candidates.iter().all(|(ordinal, value)| {
            *ordinal < state.next_ordinal && matches!(value, ExtremaValue::Float(_))
        })
}
