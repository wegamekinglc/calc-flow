//! One pairwise Rows window with a single covariance or correlation readout.

use super::{
    Arc, Array, DerivedBuilder, Float64Array, Float64Builder, OutputStorage, PairAccumulator,
    Result, RollingKernelPlan, RollingMetricsRecorder, TypedEntityState, TypedFrame,
    TypedGroupInput, TypedGroupPlan, TypedOutputKind, TypedOutputPlan, TypedRowInputs,
    TypedWindowState, append_pair, complete_cycles, internal_error, valid_float64_pair,
    visit_single_rows,
};

pub(super) fn try_fill(
    plan: &RollingKernelPlan,
    inputs: TypedRowInputs<'_>,
    states: &mut [Arc<TypedEntityState>],
    builders: &mut [DerivedBuilder],
    node: &str,
    observer: Option<&RollingMetricsRecorder>,
) -> Result<bool> {
    let (
        [
            TypedGroupPlan::Pair {
                frame: TypedFrame::Rows(window),
                ..
            },
        ],
        [output],
        [TypedGroupInput::Pair(left, right)],
        [DerivedBuilder::Float(builder, OutputStorage::Float64)],
    ) = (
        plan.groups.as_slice(),
        plan.outputs.as_slice(),
        inputs.columns,
        builders,
    )
    else {
        return Ok(false);
    };
    if output.group != 0
        || !matches!(
            output.kind,
            TypedOutputKind::Covariance | TypedOutputKind::Correlation
        )
        || states.len() > inputs.entity_ids.len() / 2
    {
        return Ok(false);
    }

    let rows = PairRows {
        left,
        right,
        times: inputs.event_times.values(),
        node,
        cycle: Cycle::prove(inputs, states, left, right, *window),
    };
    visit_single_rows(states, inputs.entity_ids, node, observer, |group, row| {
        rows.append(group, row, output, builder)
    })?;
    if let Some(cycle) = rows.cycle {
        cycle.retain_history(states, rows.times);
    }
    Ok(true)
}

struct PairRows<'a> {
    left: &'a Float64Array,
    right: &'a Float64Array,
    times: &'a [i64],
    node: &'a str,
    cycle: Option<Cycle<'a>>,
}

impl PairRows<'_> {
    #[inline]
    fn append(
        &self,
        group: &mut TypedWindowState,
        row: usize,
        output: &TypedOutputPlan,
        builder: &mut Float64Builder,
    ) -> Result<()> {
        let TypedWindowState::Pair(state) = group else {
            return Err(internal_error("typed rolling pair state mismatch"));
        };
        if let Some(cycle) = &self.cycle
            && row >= cycle.span
        {
            cycle.replace(&mut state.accumulator, row)?;
        } else {
            state.update(
                self.times[row],
                valid_float64_pair(self.left, self.right, row),
                self.node,
            )?;
        }
        if state.accumulator.valid_count < output.min_periods {
            builder.append_null();
            Ok(())
        } else {
            append_pair(builder, &state.accumulator, output)
        }
    }
}

struct Cycle<'a> {
    left: &'a [f64],
    right: &'a [f64],
    width: usize,
    window: usize,
    span: usize,
}

impl<'a> Cycle<'a> {
    fn prove(
        inputs: TypedRowInputs<'_>,
        states: &[Arc<TypedEntityState>],
        left: &'a Float64Array,
        right: &'a Float64Array,
        window: usize,
    ) -> Option<Self> {
        let width = states.len();
        if window < 2
            || !complete_cycles(inputs.entity_ids, width, window, left)
            || right.len() != left.len()
            || right.null_count() != 0
        {
            return None;
        }
        let ticks = u64::try_from(left.len() / width).ok()?;
        if states
            .iter()
            .any(|entity| entity.transition_count.checked_add(ticks).is_none())
            || !left
                .values()
                .iter()
                .chain(right.values().iter())
                .all(|x| x.is_finite())
        {
            return None;
        }
        Some(Self {
            left: left.values(),
            right: right.values(),
            width,
            window,
            span: width * window,
        })
    }

    #[inline]
    fn sample(&self, row: usize) -> (f64, f64) {
        (self.left[row], self.right[row])
    }

    // After one full window every leaving pair is finite and still in this input.
    #[inline]
    fn replace(&self, accumulator: &mut PairAccumulator, row: usize) -> Result<()> {
        let leaving = row - self.span;
        accumulator
            .family
            .pair(self.sample(row), self.sample(leaving));
        let history = (1..=self.window).map(|i| Some(self.sample(leaving + i * self.width)));
        accumulator.finish_rows(self.window, history)
    }

    fn retain_history(&self, states: &mut [Arc<TypedEntityState>], times: &[i64]) {
        // Keep the push-before-expire capacity charged by the ordinary queue.
        let start = self.left.len() - self.span - self.width;
        for (id, entity) in states.iter_mut().enumerate() {
            let TypedWindowState::Pair(state) = &mut Arc::make_mut(entity).groups[0] else {
                unreachable!("all pair states were visited");
            };
            state.samples.values.clear();
            for row in (start + id..self.left.len()).step_by(self.width) {
                state.samples.push(times[row], Some(self.sample(row)));
            }
            state.samples.values.pop_front();
        }
    }
}
