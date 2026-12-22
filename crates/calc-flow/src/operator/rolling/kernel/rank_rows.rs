//! Rank the latest value in a short Rows window using a batch-local sorted slice.

use super::{
    Arc, DerivedBuilder, Float64Array, OutputStorage, Result, RollingKernelPlan,
    RollingMetricsRecorder, RollingWork, ScanKind, TypedEntityState, TypedFrame, TypedGroupInput,
    TypedGroupPlan, TypedOutputKind, TypedRowInputs, TypedScanSample, TypedScanState,
    TypedScanValue, TypedWindowState, complete_cycles, internal_error, typed_valid_count,
};

const MAX_WINDOW: usize = 64;

pub(super) fn try_fill(
    plan: &RollingKernelPlan,
    inputs: TypedRowInputs<'_>,
    states: &mut [Arc<TypedEntityState>],
    builders: &mut [DerivedBuilder],
    observer: Option<&RollingMetricsRecorder>,
) -> Result<bool> {
    let (
        [
            TypedGroupPlan::Scan {
                kind,
                window,
                storage: OutputStorage::Float64,
                ..
            },
        ],
        [output],
        [TypedGroupInput::Single(values)],
        [builder],
    ) = (
        plan.groups.as_slice(),
        plan.outputs.as_slice(),
        inputs.columns,
        builders,
    )
    else {
        return Ok(false);
    };
    if !matches!(kind, ScanKind::Rank | ScanKind::Quantile)
        || output.kind != TypedOutputKind::Scan(*kind)
        || output.group != 0
        || output.min_periods > 1
    {
        return Ok(false);
    }
    let Some(cycle) = Cycle::prove(inputs, states, *kind, *window, values) else {
        return Ok(false);
    };
    cycle.write_output(*kind, states, builder, observer)
}

fn ready(entity: &TypedEntityState, kind: ScanKind, window: usize, ticks: u64) -> bool {
    let [TypedWindowState::Scan(state)] = &*entity.groups else {
        return false;
    };
    state.kind == kind
        && matches!(state.frame, TypedFrame::Rows(n) if n == window)
        && entity.transition_count.checked_add(ticks).is_some()
        && state.next_ordinal.checked_add(ticks).is_some()
        && dense_history(state, window)
}

fn dense_history(state: &TypedScanState, window: usize) -> bool {
    state.recent.len() <= window
        && usize::try_from(state.valid_count) == Ok(state.recent.len())
        && state
            .recent
            .iter()
            .all(|sample| matches!(sample.value, Some(TypedScanValue::Float(v)) if !v.is_nan()))
}

struct Cycle<'a> {
    width: usize,
    window: usize,
    ticks: u64,
    values: &'a [f64],
    times: &'a [i64],
}

impl<'a> Cycle<'a> {
    fn prove(
        inputs: TypedRowInputs<'a>,
        states: &[Arc<TypedEntityState>],
        kind: ScanKind,
        window: usize,
        values: &'a Float64Array,
    ) -> Option<Self> {
        let width = states.len();
        if !(2..=MAX_WINDOW).contains(&window)
            || !complete_cycles(inputs.entity_ids, width, window, values)
        {
            return None;
        }
        let ticks = u64::try_from(values.len() / width).ok()?;
        if !states
            .iter()
            .all(|entity| ready(entity, kind, window, ticks))
            || values.values().iter().any(|x| x.is_nan())
        {
            return None;
        }
        Some(Self {
            window,
            width,
            ticks,
            values: values.values(),
            times: inputs.event_times.values(),
        })
    }

    fn write_output(
        &self,
        kind: ScanKind,
        states: &mut [Arc<TypedEntityState>],
        builder: &mut DerivedBuilder,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<bool> {
        let lanes = super::batch_periodic::stream_rolling_lanes(self.values.len(), self.width);
        let result = match (kind, builder) {
            (ScanKind::Rank, DerivedBuilder::Count(builder)) => {
                self.write_rank(states, builder, observer, lanes)
            }
            (ScanKind::Quantile, DerivedBuilder::Float(builder, OutputStorage::Float64)) => {
                self.write_quantile(states, builder, observer, lanes)
            }
            _ => return Ok(false),
        };
        result.map(|()| true)
    }

    fn write_rank(
        &self,
        states: &mut [Arc<TypedEntityState>],
        builder: &mut super::UInt64Builder,
        observer: Option<&RollingMetricsRecorder>,
        lanes: usize,
    ) -> Result<()> {
        let start = builder.values_slice().len();
        builder.append_value_n(0, self.values.len());
        let out = &mut builder.values_slice_mut()[start..];
        if lanes > 1 {
            self.fill_rank_parallel(states, out, observer, lanes)
        } else {
            self.fill(states, observer, |row, rank, _| out[row] = u64::from(rank))
        }
    }

    fn write_quantile(
        &self,
        states: &mut [Arc<TypedEntityState>],
        builder: &mut super::Float64Builder,
        observer: Option<&RollingMetricsRecorder>,
        lanes: usize,
    ) -> Result<()> {
        let start = builder.values_slice().len();
        // Only the first tick of a cold entity can have no denominator.
        for entity in states.iter() {
            builder.append_option((typed_valid_count(&entity.groups[0]) != 0).then_some(0.0));
        }
        builder.append_value_n(0.0, self.values.len() - self.width);
        let out = &mut builder.values_slice_mut()[start..];
        if lanes > 1 {
            self.fill_quantile_parallel(states, out, observer, lanes)
        } else {
            self.fill(states, observer, |row, rank, count| {
                if count > 1 {
                    out[row] = f64::from(rank) / f64::from(count - 1);
                }
            })
        }
    }

    fn fill_rank_parallel(
        &self,
        states: &mut [Arc<TypedEntityState>],
        out: &mut [u64],
        observer: Option<&RollingMetricsRecorder>,
        lanes: usize,
    ) -> Result<()> {
        let ticks = usize::try_from(self.ticks).expect("ticks fits usize");
        let chunk = self.width.div_ceil(lanes);
        let (first_states, rest_states) = states.split_at_mut(chunk.min(states.len()));
        let parts = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(lanes.saturating_sub(1));
            for (idx, lane_states) in rest_states.chunks_mut(chunk).enumerate() {
                let id_start = (idx + 1) * chunk;
                handles.push(scope.spawn(move || self.run_rank_lane(id_start, lane_states, ticks)));
            }
            let first = self.run_rank_lane(0, first_states, ticks)?;
            let mut all = Vec::with_capacity(handles.len() + 1);
            all.push(first);
            for handle in handles {
                all.push(handle.join().expect("rank lane worker panicked")?);
            }
            Result::Ok(all)
        })?;
        let copied = scatter_lanes(self.width, ticks, parts, out);
        self.record_metrics(observer, copied);
        Ok(())
    }

    fn run_rank_lane(
        &self,
        id_start: usize,
        lane_states: &mut [Arc<TypedEntityState>],
        ticks: usize,
    ) -> Result<LanePart<u64>> {
        let lane_w = lane_states.len();
        let mut buf = vec![0_u64; ticks * lane_w];
        let mut copied = 0;
        for (local, entity) in lane_states.iter_mut().enumerate() {
            copied += usize::from(Arc::strong_count(entity) > 1);
            let entity = Arc::make_mut(entity);
            entity.transition_count += self.ticks;
            let TypedWindowState::Scan(state) = &mut entity.groups[0] else {
                return Err(internal_error("typed rolling rank state mismatch"));
            };
            let mut tick = 0;
            self.column(id_start + local, state, &mut |_, rank, _| {
                buf[tick * lane_w + local] = u64::from(rank);
                tick += 1;
            });
        }
        Ok(LanePart {
            id_start,
            lane_w,
            copied,
            buf,
        })
    }

    fn fill_quantile_parallel(
        &self,
        states: &mut [Arc<TypedEntityState>],
        out: &mut [f64],
        observer: Option<&RollingMetricsRecorder>,
        lanes: usize,
    ) -> Result<()> {
        let ticks = usize::try_from(self.ticks).expect("ticks fits usize");
        let chunk = self.width.div_ceil(lanes);
        let (first_states, rest_states) = states.split_at_mut(chunk.min(states.len()));
        let parts = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(lanes.saturating_sub(1));
            for (idx, lane_states) in rest_states.chunks_mut(chunk).enumerate() {
                let id_start = (idx + 1) * chunk;
                handles.push(
                    scope.spawn(move || self.run_quantile_lane(id_start, lane_states, ticks)),
                );
            }
            let first = self.run_quantile_lane(0, first_states, ticks)?;
            let mut all = Vec::with_capacity(handles.len() + 1);
            all.push(first);
            for handle in handles {
                all.push(handle.join().expect("quantile lane worker panicked")?);
            }
            Result::Ok(all)
        })?;
        let copied = scatter_lanes(self.width, ticks, parts, out);
        self.record_metrics(observer, copied);
        Ok(())
    }

    fn run_quantile_lane(
        &self,
        id_start: usize,
        lane_states: &mut [Arc<TypedEntityState>],
        ticks: usize,
    ) -> Result<LanePart<f64>> {
        let lane_w = lane_states.len();
        let mut buf = vec![0.0_f64; ticks * lane_w];
        let mut copied = 0;
        for (local, entity) in lane_states.iter_mut().enumerate() {
            copied += usize::from(Arc::strong_count(entity) > 1);
            let entity = Arc::make_mut(entity);
            entity.transition_count += self.ticks;
            let TypedWindowState::Scan(state) = &mut entity.groups[0] else {
                return Err(internal_error("typed rolling rank state mismatch"));
            };
            let mut tick = 0;
            self.column(id_start + local, state, &mut |_, rank, count| {
                if count > 1 {
                    buf[tick * lane_w + local] = f64::from(rank) / f64::from(count - 1);
                }
                tick += 1;
            });
        }
        Ok(LanePart {
            id_start,
            lane_w,
            copied,
            buf,
        })
    }

    fn record_metrics(&self, observer: Option<&RollingMetricsRecorder>, copied: usize) {
        if let Some(recorder) = observer {
            recorder.add(RollingWork::CopiedEntities, copied);
            recorder.add(RollingWork::NumericRows, self.values.len());
        }
    }

    fn fill(
        &self,
        states: &mut [Arc<TypedEntityState>],
        observer: Option<&RollingMetricsRecorder>,
        mut put: impl FnMut(usize, u32, u32),
    ) -> Result<()> {
        let mut copied = 0;
        for (id, entity) in states.iter_mut().enumerate() {
            copied += usize::from(Arc::strong_count(entity) > 1);
            let entity = Arc::make_mut(entity);
            entity.transition_count += self.ticks;
            let TypedWindowState::Scan(state) = &mut entity.groups[0] else {
                return Err(internal_error("typed rolling rank state mismatch"));
            };
            self.column(id, state, &mut put);
        }
        self.record_metrics(observer, copied);
        Ok(())
    }

    fn column(&self, id: usize, state: &mut TypedScanState, put: &mut impl FnMut(usize, u32, u32)) {
        let mut sorted = [0.0; MAX_WINDOW];
        let mut count = state.recent.len();
        for (slot, sample) in sorted.iter_mut().zip(&state.recent) {
            *slot = sample_value(sample);
        }
        sorted[..count].sort_unstable_by(f64::total_cmp);
        let mut leaving = state
            .recent
            .iter()
            .map(sample_value)
            .chain(self.values[id..].iter().step_by(self.width).copied());
        let mut rank = 0;
        for row in (id..self.values.len()).step_by(self.width) {
            let old = (count == self.window).then(|| leaving.next().expect("full rank window"));
            rank = insert(&mut sorted, count, old, self.values[row]);
            count = (count + 1).min(self.window);
            put(row, rank, u32::try_from(count).expect("short rank window"));
        }
        let size = u32::try_from(self.window).expect("short rank window");
        state.latest_count = Some(u64::from(rank));
        state.latest_float = Some(f64::from(rank) / f64::from(size - 1));
        state.valid_count = u64::from(size);
        state.next_ordinal += self.ticks;
        // Rebuild the retained suffix with the same push-before-expire capacity.
        state.recent.clear();
        let first = self.values.len() - (self.window + 1) * self.width + id;
        let ordinals = state.next_ordinal - (state.valid_count + 1)..state.next_ordinal;
        for (ordinal, row) in ordinals.zip((first..self.values.len()).step_by(self.width)) {
            state.recent.push_back(TypedScanSample {
                ordinal,
                event_time: self.times[row],
                value: Some(TypedScanValue::Float(self.values[row])),
            });
        }
        state.recent.pop_front();
    }
}

fn sample_value(sample: &TypedScanSample) -> f64 {
    let Some(TypedScanValue::Float(value)) = sample.value else {
        unreachable!("rank window was checked before the first write");
    };
    value
}

struct LanePart<T> {
    id_start: usize,
    lane_w: usize,
    copied: usize,
    buf: Vec<T>,
}

fn scatter_lanes<T: Copy>(
    width: usize,
    ticks: usize,
    parts: Vec<LanePart<T>>,
    out: &mut [T],
) -> usize {
    let mut copied = 0;
    for part in parts {
        copied += part.copied;
        for tick in 0..ticks {
            let dst = tick * width + part.id_start;
            let src = tick * part.lane_w;
            out[dst..dst + part.lane_w].copy_from_slice(&part.buf[src..src + part.lane_w]);
        }
    }
    copied
}

// Strict lower bounds tie equal values, including positive and negative zero.
fn insert(sorted: &mut [f64; MAX_WINDOW], count: usize, old: Option<f64>, value: f64) -> u32 {
    let active = &sorted[..count];
    let removed = old.map_or(count, |old| active.partition_point(|&x| x < old));
    let mut rank = active.partition_point(|&x| x < value);
    if removed < rank {
        sorted.copy_within(removed + 1..rank, removed);
        rank -= 1;
    } else {
        sorted.copy_within(rank..removed, rank + 1);
    }
    sorted[rank] = value;
    u32::try_from(rank).expect("short rank window")
}
