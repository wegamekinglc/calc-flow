//! Single Float64 Rows extrema and unique scans, preserving tie and expiry rules.

use datafusion::arrow::array::{ArrayRef, UInt64Array};

use super::{
    Arc, DerivedBuilder, ExtremaValue, Float64Array, Float64Builder, FloatRowsExtrema,
    FloatRowsUnique, OutputStorage, Result, RollingKernelPlan, RollingMetricsRecorder, RollingWork,
    ScanKind, Statistic, TimedExtremaSample, TypedEntityState, TypedExtremaState, TypedFrame,
    TypedGroupInput, TypedGroupPlan, TypedOutputKind, TypedRowInputs, TypedWindowState,
    UInt64Builder, append_float_extrema, internal_error, operator_error, valid_float64,
    visit_single_rows,
};

const STRIP: usize = 8;
const TILE_TICKS: usize = 128;
const PARALLEL_MIN_ROWS: usize = 65_536;

#[cfg(test)]
thread_local! {
    pub(super) static ROW_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum CycleMode {
    Value,
    Age,
    Unique,
}

#[derive(Clone, Copy)]
enum DirectScanKind {
    Age { window: usize },
    Unique { window: usize },
}

fn match_direct_scan<'a>(
    plan: &RollingKernelPlan,
    inputs: TypedRowInputs<'a>,
    states_len: usize,
) -> Option<(DirectScanKind, &'a Float64Array, u64)> {
    let ([group], [output], [TypedGroupInput::Single(values)]) = (
        plan.groups.as_slice(),
        plan.outputs.as_slice(),
        inputs.columns,
    ) else {
        return None;
    };
    if output.group != 0
        || states_len > inputs.entity_ids.len() / 2
        || output.storage != OutputStorage::Count
    {
        return None;
    }
    let kind = match (group, output.kind) {
        (
            TypedGroupPlan::Scan {
                kind: ScanKind::Argmax | ScanKind::Argmin,
                window,
                storage: OutputStorage::Float64,
                ..
            },
            TypedOutputKind::Scan(ScanKind::Argmax | ScanKind::Argmin),
        ) => DirectScanKind::Age { window: *window },
        (
            TypedGroupPlan::Scan {
                kind: ScanKind::UniqueCount,
                window,
                storage: OutputStorage::Float64,
                ..
            },
            TypedOutputKind::Scan(ScanKind::UniqueCount),
        ) => DirectScanKind::Unique { window: *window },
        _ => return None,
    };
    Some((kind, values, output.min_periods))
}

/// Direct `UInt64Array` fast path for dense periodic `argmax`/`argmin`/`unique_count`
/// scans, avoiding an unused `UInt64Builder` allocation on large batches.
pub(super) fn try_fill_direct(
    plan: &RollingKernelPlan,
    inputs: TypedRowInputs<'_>,
    states: &mut [Arc<TypedEntityState>],
    observer: Option<&RollingMetricsRecorder>,
) -> Option<ArrayRef> {
    let (kind, values, minimum) = match_direct_scan(plan, inputs, states.len())?;
    let (window, mode) = match kind {
        DirectScanKind::Age { window } => (window, CycleMode::Age),
        DirectScanKind::Unique { window } => (window, CycleMode::Unique),
    };
    let cycle = Cycle::prove(inputs, values, minimum, states, window, mode)?;
    let out = cycle.eval_u64_direct(states, observer, mode);
    Some(Arc::new(UInt64Array::new(out.into(), None)))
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
        (
            TypedGroupPlan::Scan {
                kind: ScanKind::UniqueCount,
                window,
                storage: OutputStorage::Float64,
                ..
            },
            TypedOutputKind::Scan(ScanKind::UniqueCount),
            DerivedBuilder::Count(builder),
        ) => rows.fill_unique(*window, states, builder),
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
        if let Some(cycle) = Cycle::prove(inputs, values, minimum, states, window, CycleMode::Value)
        {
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
        if let Some(cycle) = Cycle::prove(inputs, values, minimum, states, window, CycleMode::Age) {
            cycle.fill_u64_builder(states, builder, observer, CycleMode::Age);
            return Ok(true);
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

    fn fill_unique(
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
        if let Some(cycle) =
            Cycle::prove(inputs, values, minimum, states, window, CycleMode::Unique)
        {
            cycle.fill_u64_builder(states, builder, observer, CycleMode::Unique);
            return Ok(true);
        }
        visit_single_rows(states, inputs.entity_ids, node, observer, |group, row| {
            #[cfg(test)]
            ROW_VISITS.set(ROW_VISITS.get() + 1);
            let TypedWindowState::FloatRowsUnique(state) = group else {
                return Err(internal_error("typed Float64 unique state mismatch"));
            };
            state.advance(valid_float64(values, row, false));
            let count = (state.valid_count >= minimum).then(|| state.distinct_count());
            builder.append_option(count);
            Ok(())
        })?;
        Ok(true)
    }
}

fn cycle_parallel_lanes(width: usize, rows: usize) -> usize {
    if rows < PARALLEL_MIN_ROWS || width < 4 {
        return 1;
    }
    let workers = tokio::runtime::Handle::try_current()
        .map_or(1, |handle| handle.metrics().num_workers())
        .min(8);
    if workers < 2 {
        return 1;
    }
    [8, 4, 2]
        .into_iter()
        .find(|&n| n <= workers && width.is_multiple_of(n) && rows / n >= 16_384)
        .unwrap_or(1)
}

#[derive(Clone, Copy)]
struct StripLayout<'a> {
    values: &'a [f64],
    width: usize,
    ticks: usize,
    j_start: usize,
    out_stride: usize,
    window_u64: u64,
}

#[inline]
fn candidate_worse<const DESCENDING: bool>(previous: f64, value: f64) -> bool {
    if DESCENDING {
        previous < value
    } else {
        previous > value
    }
}

fn load_extrema_ring(state: &FloatRowsExtrema, ring: &mut Vec<(u64, f64)>) -> (usize, usize) {
    let cap = (state.window + 1).next_power_of_two();
    if ring.len() < cap {
        ring.resize(cap, (0, 0.0));
    }
    let mut tail = 0;
    for &entry in &state.candidates {
        ring[tail] = entry;
        tail += 1;
    }
    (tail, cap - 1)
}

fn sync_extrema_candidates(
    state: &mut FloatRowsExtrema,
    ring: &[(u64, f64)],
    head: usize,
    tail: usize,
    peak_len: usize,
    mask: usize,
) {
    if state.candidates.capacity() < peak_len {
        state.candidates.clear();
        for _ in 0..peak_len {
            state.candidates.push_back((0, 0.0));
        }
    }
    state.candidates.clear();
    for idx in head..tail {
        state.candidates.push_back(ring[idx & mask]);
    }
}

#[derive(Clone, Copy, Default)]
struct RingMeta {
    head: usize,
    tail: usize,
    peak_len: usize,
    pos: u64,
    retained: usize,
    mask: usize,
}

#[inline]
fn run_age_warmup<const DESCENDING: bool>(
    src: &[f64],
    dst: &mut [u64],
    ring: &mut [(u64, f64)],
    meta: &mut RingMeta,
) {
    let mask = meta.mask;
    let head = meta.head;
    let mut tail = meta.tail;
    let mut peak = meta.peak_len;
    let mut pos = meta.pos;
    for (&value, slot) in src.iter().zip(dst.iter_mut()) {
        pos += 1;
        while tail > head && candidate_worse::<DESCENDING>(ring[(tail - 1) & mask].1, value) {
            tail -= 1;
        }
        ring[tail & mask] = (pos, value);
        tail += 1;
        peak = peak.max(tail - head);
        *slot = pos - ring[head & mask].0;
    }
    meta.tail = tail;
    meta.peak_len = peak;
    meta.pos = pos;
    meta.retained += src.len();
}

#[inline]
fn run_age_steady<const DESCENDING: bool>(
    src: &[f64],
    dst: &mut [u64],
    window_u64: u64,
    ring: &mut [(u64, f64)],
    meta: &mut RingMeta,
) {
    let mask = meta.mask;
    let mut head = meta.head;
    let mut tail = meta.tail;
    let mut peak = meta.peak_len;
    let mut pos = meta.pos;
    for (&value, slot) in src.iter().zip(dst.iter_mut()) {
        pos += 1;
        let leaving = pos - window_u64;
        if head < tail && ring[head & mask].0 == leaving {
            head += 1;
        }
        while tail > head && candidate_worse::<DESCENDING>(ring[(tail - 1) & mask].1, value) {
            tail -= 1;
        }
        ring[tail & mask] = (pos, value);
        tail += 1;
        peak = peak.max(tail - head);
        *slot = pos - ring[head & mask].0;
    }
    meta.head = head;
    meta.tail = tail;
    meta.peak_len = peak;
    meta.pos = pos;
}

#[inline]
fn run_age_contiguous<const DESCENDING: bool>(
    src: &[f64],
    dst: &mut [u64],
    window: usize,
    window_u64: u64,
    ring: &mut [(u64, f64)],
    meta: &mut RingMeta,
) {
    let warmup = window.saturating_sub(meta.retained).min(src.len());
    if warmup > 0 {
        run_age_warmup::<DESCENDING>(&src[..warmup], &mut dst[..warmup], ring, meta);
    }
    if warmup < src.len() {
        run_age_steady::<DESCENDING>(&src[warmup..], &mut dst[warmup..], window_u64, ring, meta);
    }
}

fn transpose_in_tile(
    values: &[f64],
    width: usize,
    global_j: usize,
    block_start: usize,
    bt: usize,
    sw: usize,
    in_tile: &mut [[f64; TILE_TICKS]; STRIP],
) {
    for t in 0..bt {
        let row = &values[(block_start + t) * width + global_j..][..sw];
        for (k, &val) in row.iter().enumerate() {
            in_tile[k][t] = val;
        }
    }
}

fn transpose_out_tile(
    out: &mut [u64],
    out_stride: usize,
    local_j: usize,
    block_start: usize,
    bt: usize,
    sw: usize,
    out_tile: &[[u64; TILE_TICKS]; STRIP],
) {
    for t in 0..bt {
        let row = &mut out[(block_start + t) * out_stride + local_j..][..sw];
        for (k, slot) in row.iter_mut().enumerate() {
            *slot = out_tile[k][t];
        }
    }
}

fn eval_age_strip_tiled<const DESCENDING: bool>(
    layout: StripLayout<'_>,
    local_j: usize,
    strip: &mut [Arc<TypedEntityState>],
    out: &mut [u64],
    rings: &mut [Vec<(u64, f64)>; STRIP],
) {
    let sw = strip.len();
    let global_j = layout.j_start + local_j;
    let window = usize::try_from(layout.window_u64).expect("window fits usize");
    let mut metas = [RingMeta::default(); STRIP];
    for (k, entity) in strip.iter().enumerate() {
        let TypedWindowState::FloatRowsExtrema(state) = &entity.groups[0] else {
            unreachable!()
        };
        let (tail, mask) = load_extrema_ring(state, &mut rings[k]);
        metas[k] = RingMeta {
            head: 0,
            tail,
            peak_len: tail,
            pos: state.position,
            retained: state.retained_rows,
            mask,
        };
    }
    let mut in_tile = [[0.0_f64; TILE_TICKS]; STRIP];
    let mut out_tile = [[0_u64; TILE_TICKS]; STRIP];
    for block_start in (0..layout.ticks).step_by(TILE_TICKS) {
        let bt = TILE_TICKS.min(layout.ticks - block_start);
        transpose_in_tile(
            layout.values,
            layout.width,
            global_j,
            block_start,
            bt,
            sw,
            &mut in_tile,
        );
        for k in 0..sw {
            run_age_contiguous::<DESCENDING>(
                &in_tile[k][..bt],
                &mut out_tile[k][..bt],
                window,
                layout.window_u64,
                &mut rings[k],
                &mut metas[k],
            );
        }
        transpose_out_tile(
            out,
            layout.out_stride,
            local_j,
            block_start,
            bt,
            sw,
            &out_tile,
        );
    }
    for (k, entity) in strip.iter_mut().enumerate() {
        let TypedWindowState::FloatRowsExtrema(state) = &mut Arc::make_mut(entity).groups[0] else {
            unreachable!()
        };
        let meta = metas[k];
        state.position = meta.pos;
        state.retained_rows = meta.retained;
        sync_extrema_candidates(
            state,
            &rings[k],
            meta.head,
            meta.tail,
            meta.peak_len,
            meta.mask,
        );
    }
}

fn eval_age_chunk(layout: StripLayout<'_>, chunk: &mut [Arc<TypedEntityState>], out: &mut [u64]) {
    let Some(first) = chunk.first() else {
        return;
    };
    let TypedWindowState::FloatRowsExtrema(first_state) = &first.groups[0] else {
        unreachable!()
    };
    let descending = first_state.descending;
    let mut rings: [Vec<(u64, f64)>; STRIP] = std::array::from_fn(|_| Vec::new());
    for local_j in (0..chunk.len()).step_by(STRIP) {
        let sw = STRIP.min(chunk.len() - local_j);
        let strip = &mut chunk[local_j..local_j + sw];
        if descending {
            eval_age_strip_tiled::<true>(layout, local_j, strip, out, &mut rings);
        } else {
            eval_age_strip_tiled::<false>(layout, local_j, strip, out, &mut rings);
        }
    }
}

fn eval_unique_strip(
    layout: StripLayout<'_>,
    local_j: usize,
    strip: &mut [Arc<TypedEntityState>],
    out: &mut [u64],
) {
    let sw = strip.len();
    let global_j = layout.j_start + local_j;
    let mut states: Vec<&mut FloatRowsUnique> = strip
        .iter_mut()
        .map(|entity| match &mut Arc::make_mut(entity).groups[0] {
            TypedWindowState::FloatRowsUnique(state) => state,
            _ => unreachable!(),
        })
        .collect();
    for tick in 0..layout.ticks {
        let src = &layout.values[tick * layout.width + global_j..][..sw];
        let dst = &mut out[tick * layout.out_stride + local_j..][..sw];
        for ((state, &val), slot) in states.iter_mut().zip(src).zip(dst) {
            *slot = state.advance_dense(val);
        }
    }
}

fn eval_u64_strips(
    layout: StripLayout<'_>,
    chunk: &mut [Arc<TypedEntityState>],
    out: &mut [u64],
    mode: CycleMode,
) {
    if mode == CycleMode::Age {
        eval_age_chunk(layout, chunk, out);
        return;
    }
    for local_j in (0..chunk.len()).step_by(STRIP) {
        let sw = STRIP.min(chunk.len() - local_j);
        let strip = &mut chunk[local_j..local_j + sw];
        match mode {
            CycleMode::Unique => eval_unique_strip(layout, local_j, strip, out),
            CycleMode::Age | CycleMode::Value => {
                unreachable!("u64 strips handle Unique only")
            }
        }
    }
}

fn interleave_u64_chunk(
    dst: &mut [u64],
    lanes: &[Vec<u64>],
    stride: usize,
    width: usize,
    start_tick: usize,
) {
    let chunk_ticks = dst.len() / width;
    for local_tick in 0..chunk_ticks {
        let src_start = (start_tick + local_tick) * stride;
        let dst_row = &mut dst[local_tick * width..(local_tick + 1) * width];
        for (lane_idx, lane) in lanes.iter().enumerate() {
            let off = lane_idx * stride;
            dst_row[off..off + stride].copy_from_slice(&lane[src_start..src_start + stride]);
        }
    }
}

fn interleave_u64_parallel(lanes: &[Vec<u64>], stride: usize, width: usize, out: &mut [u64]) {
    let ticks = out.len() / width;
    let chunk_ticks = ticks.div_ceil(lanes.len());
    let chunk_elems = chunk_ticks * width;
    std::thread::scope(|scope| {
        for (chunk_idx, dst) in out.chunks_mut(chunk_elems).enumerate() {
            let start_tick = chunk_idx * chunk_ticks;
            scope.spawn(move || interleave_u64_chunk(dst, lanes, stride, width, start_tick));
        }
    });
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
        mode: CycleMode,
    ) -> Option<Self> {
        let width = states.len();
        let ids = inputs.entity_ids;
        if minimum > 1 || window == 0 || !super::complete_cycles(ids, width, window, values) {
            return None;
        }
        let ticks = u64::try_from(ids.len() / width).ok()?;
        // Keep row order whenever a counter might fail in the middle of a batch.
        if !states
            .iter()
            .all(|entity| ready(entity, window, ticks, mode))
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

    fn prepare_entities(
        &self,
        states: &mut [Arc<TypedEntityState>],
        observer: Option<&RollingMetricsRecorder>,
    ) {
        let mut copied = 0;
        for entity in states.iter_mut() {
            copied += usize::from(Arc::strong_count(entity) > 1);
            Arc::make_mut(entity).transition_count += self.ticks;
        }
        if let Some(recorder) = observer {
            recorder.add(RollingWork::CopiedEntities, copied);
            recorder.add(RollingWork::NumericRows, self.values.len());
        }
    }

    fn eval_u64_into(
        &self,
        states: &mut [Arc<TypedEntityState>],
        out: &mut [u64],
        observer: Option<&RollingMetricsRecorder>,
        mode: CycleMode,
    ) {
        self.prepare_entities(states, observer);
        let ticks = usize::try_from(self.ticks).expect("ticks fit usize");
        let window_u64 = u64::try_from(self.window).expect("window fits u64");
        let lanes = cycle_parallel_lanes(self.width, self.values.len());
        if lanes <= 1 {
            let layout = StripLayout {
                values: self.values,
                width: self.width,
                ticks,
                j_start: 0,
                out_stride: self.width,
                window_u64,
            };
            eval_u64_strips(layout, states, out, mode);
            return;
        }
        let stride = self.width / lanes;
        let lane_outs: Vec<Vec<u64>> = std::thread::scope(|scope| {
            let handles = states
                .chunks_mut(stride)
                .enumerate()
                .map(|(lane_idx, chunk)| {
                    let layout = StripLayout {
                        values: self.values,
                        width: self.width,
                        ticks,
                        j_start: lane_idx * stride,
                        out_stride: stride,
                        window_u64,
                    };
                    scope.spawn(move || {
                        let mut lane_out = vec![0_u64; ticks * stride];
                        eval_u64_strips(layout, chunk, &mut lane_out, mode);
                        lane_out
                    })
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|h| h.join().expect("rolling scan lane worker panicked"))
                .collect()
        });
        interleave_u64_parallel(&lane_outs, stride, self.width, out);
    }

    fn eval_u64_direct(
        &self,
        states: &mut [Arc<TypedEntityState>],
        observer: Option<&RollingMetricsRecorder>,
        mode: CycleMode,
    ) -> Vec<u64> {
        let mut out = vec![0_u64; self.values.len()];
        self.eval_u64_into(states, &mut out, observer, mode);
        out
    }

    fn fill_u64_builder(
        &self,
        states: &mut [Arc<TypedEntityState>],
        builder: &mut UInt64Builder,
        observer: Option<&RollingMetricsRecorder>,
        mode: CycleMode,
    ) {
        let start = builder.values_slice().len();
        builder.append_value_n(0, self.values.len());
        let out = &mut builder.values_slice_mut()[start..];
        self.eval_u64_into(states, out, observer, mode);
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
}

fn ready(entity: &TypedEntityState, window: usize, ticks: u64, mode: CycleMode) -> bool {
    if entity.transition_count.checked_add(ticks).is_none() {
        return false;
    }
    match (mode, &*entity.groups) {
        (CycleMode::Age, [TypedWindowState::FloatRowsExtrema(state)]) => {
            state.window == window
                && state.missing.is_empty()
                && state.position.checked_add(ticks).is_some()
        }
        (CycleMode::Unique, [TypedWindowState::FloatRowsUnique(state)]) => state.window == window,
        (CycleMode::Value, [TypedWindowState::Extrema(state)]) => {
            value_queue_ready(state, window, ticks)
        }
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
