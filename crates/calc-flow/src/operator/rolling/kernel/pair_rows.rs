//! One pairwise Rows window with a single covariance or correlation readout.

use super::{
    Arc, Array, DerivedBuilder, Float64Array, Float64Builder, OutputStorage, PairAccumulator,
    Result, RollingKernelPlan, RollingMetricsRecorder, RollingWork, TypedEntityState, TypedFrame,
    TypedGroupInput, TypedGroupPlan, TypedOutputKind, TypedOutputPlan, TypedRowInputs,
    TypedWindowState, append_pair, complete_cycles, internal_error, valid_float64_pair,
    visit_single_rows,
};

fn match_pair_plan<'a>(
    plan: &'a RollingKernelPlan,
    inputs: TypedRowInputs<'a>,
    builders: &'a mut [DerivedBuilder],
) -> Option<(
    usize,
    &'a TypedOutputPlan,
    &'a Float64Array,
    &'a Float64Array,
    &'a mut Float64Builder,
)> {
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
        return None;
    };
    if output.group != 0
        || !matches!(
            output.kind,
            TypedOutputKind::Covariance | TypedOutputKind::Correlation
        )
    {
        return None;
    }
    Some((*window, output, left, right, builder))
}

pub(super) fn try_fill(
    plan: &RollingKernelPlan,
    inputs: TypedRowInputs<'_>,
    states: &mut [Arc<TypedEntityState>],
    builders: &mut [DerivedBuilder],
    node: &str,
    observer: Option<&RollingMetricsRecorder>,
) -> Result<bool> {
    let Some((window, output, left, right, builder)) = match_pair_plan(plan, inputs, builders)
    else {
        return Ok(false);
    };
    if states.len() > inputs.entity_ids.len() / 2 {
        return Ok(false);
    }
    let ctx = PairFillCtx {
        times: inputs.event_times.values(),
        output,
        node,
        observer,
    };
    fill_pair_rows(inputs, states, (left, right, window), ctx, builder)
}

fn fill_pair_rows(
    inputs: TypedRowInputs<'_>,
    states: &mut [Arc<TypedEntityState>],
    pair: (&Float64Array, &Float64Array, usize),
    ctx: PairFillCtx<'_>,
    builder: &mut Float64Builder,
) -> Result<bool> {
    let (left, right, window) = pair;
    let cycle = Cycle::prove(inputs, states, left, right, window);
    if let Some(cycle) = &cycle {
        let lanes = super::batch_periodic::stream_rolling_lanes(left.len(), cycle.width);
        if lanes > 1 {
            return cycle.fill_parallel(states, ctx, builder, lanes);
        }
    }
    let rows = PairRows {
        left,
        right,
        times: ctx.times,
        node: ctx.node,
        cycle,
    };
    visit_single_rows(
        states,
        inputs.entity_ids,
        ctx.node,
        ctx.observer,
        |group, row| rows.append(group, row, ctx.output, builder),
    )?;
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

    fn retain_entity_history(&self, state: &mut super::Float64PairState, id: usize, times: &[i64]) {
        let start = self.left.len() - self.span - self.width;
        state.samples.values.clear();
        for row in (start + id..self.left.len()).step_by(self.width) {
            state.samples.push(times[row], Some(self.sample(row)));
        }
        state.samples.values.pop_front();
    }

    fn retain_history(&self, states: &mut [Arc<TypedEntityState>], times: &[i64]) {
        // Keep the push-before-expire capacity charged by the ordinary queue.
        for (id, entity) in states.iter_mut().enumerate() {
            let TypedWindowState::Pair(state) = &mut Arc::make_mut(entity).groups[0] else {
                unreachable!("all pair states were visited");
            };
            self.retain_entity_history(state, id, times);
        }
    }

    fn eval_pair_value(accumulator: &PairAccumulator, output: &TypedOutputPlan) -> Option<f64> {
        if accumulator.valid_count < output.min_periods {
            return None;
        }
        let divisor = accumulator.valid_count - u64::from(output.ddof);
        if divisor == 0 {
            return None;
        }
        if accumulator.holds_infinity() {
            return Some(f64::NAN);
        }
        match output.kind {
            TypedOutputKind::Covariance => Some(
                accumulator
                    .family
                    .covariance(accumulator.valid_count, output.ddof),
            ),
            TypedOutputKind::Correlation => accumulator.family.correlation(accumulator.valid_count),
            _ => None,
        }
    }

    fn run_one_pair_entity(
        &self,
        id: usize,
        state: &mut super::Float64PairState,
        ctx: PairFillCtx<'_>,
        target: &mut PairLaneSlot<'_>,
    ) -> Result<()> {
        let warmup = self.window.min(target.ticks);
        for tick in 0..warmup {
            let row = tick * self.width + id;
            state.update(ctx.times[row], Some(self.sample(row)), ctx.node)?;
            target.buf[tick * target.lane_w + target.local] =
                Self::eval_pair_value(&state.accumulator, ctx.output);
        }
        for tick in warmup..target.ticks {
            let row = tick * self.width + id;
            self.replace(&mut state.accumulator, row)?;
            target.buf[tick * target.lane_w + target.local] =
                Self::eval_pair_value(&state.accumulator, ctx.output);
        }
        self.retain_entity_history(state, id, ctx.times);
        Ok(())
    }

    fn run_pair_lane(
        &self,
        id_start: usize,
        lane_states: &mut [Arc<TypedEntityState>],
        ctx: PairFillCtx<'_>,
    ) -> Result<PairLanePart> {
        let ticks = self.left.len() / self.width;
        let ticks_u64 = u64::try_from(ticks).expect("ticks fits u64");
        let lane_w = lane_states.len();
        let mut buf = vec![None; ticks * lane_w];
        let mut copied = 0;
        for (local, entity) in lane_states.iter_mut().enumerate() {
            copied += usize::from(Arc::strong_count(entity) > 1);
            let entity = Arc::make_mut(entity);
            entity.transition_count += ticks_u64;
            let [TypedWindowState::Pair(state)] = entity.groups.as_mut() else {
                return Err(internal_error("typed rolling pair state mismatch"));
            };
            let mut target = PairLaneSlot {
                local,
                lane_w,
                ticks,
                buf: &mut buf,
            };
            self.run_one_pair_entity(id_start + local, state, ctx, &mut target)?;
        }
        Ok(PairLanePart {
            lane_w,
            copied,
            buf,
        })
    }

    fn fill_parallel(
        &self,
        states: &mut [Arc<TypedEntityState>],
        ctx: PairFillCtx<'_>,
        builder: &mut Float64Builder,
        lanes: usize,
    ) -> Result<bool> {
        let ticks = self.left.len() / self.width;
        let chunk = self.width.div_ceil(lanes);
        let (first_states, rest_states) = states.split_at_mut(chunk.min(states.len()));
        let parts = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(lanes.saturating_sub(1));
            for (idx, lane_states) in rest_states.chunks_mut(chunk).enumerate() {
                let id_start = (idx + 1) * chunk;
                handles.push(scope.spawn(move || self.run_pair_lane(id_start, lane_states, ctx)));
            }
            let first = self.run_pair_lane(0, first_states, ctx)?;
            let mut all = Vec::with_capacity(handles.len() + 1);
            all.push(first);
            for handle in handles {
                all.push(handle.join().expect("pair lane worker panicked")?);
            }
            Result::Ok(all)
        })?;
        let copied = interleave_pair_lanes(&parts, ticks, builder);
        self.record_metrics(ctx.observer, copied);
        Ok(true)
    }

    fn record_metrics(&self, observer: Option<&RollingMetricsRecorder>, copied: usize) {
        if let Some(recorder) = observer {
            recorder.add(RollingWork::CopiedEntities, copied);
            recorder.add(RollingWork::NumericRows, self.left.len());
        }
    }
}

#[derive(Clone, Copy)]
struct PairFillCtx<'a> {
    times: &'a [i64],
    output: &'a TypedOutputPlan,
    node: &'a str,
    observer: Option<&'a RollingMetricsRecorder>,
}

struct PairLaneSlot<'a> {
    local: usize,
    lane_w: usize,
    ticks: usize,
    buf: &'a mut [Option<f64>],
}

struct PairLanePart {
    lane_w: usize,
    copied: usize,
    buf: Vec<Option<f64>>,
}

fn interleave_pair_lanes(
    parts: &[PairLanePart],
    ticks: usize,
    builder: &mut Float64Builder,
) -> usize {
    let copied = parts.iter().map(|part| part.copied).sum();
    for tick in 0..ticks {
        for part in parts {
            let base = tick * part.lane_w;
            for &val in &part.buf[base..base + part.lane_w] {
                builder.append_option(val);
            }
        }
    }
    copied
}
