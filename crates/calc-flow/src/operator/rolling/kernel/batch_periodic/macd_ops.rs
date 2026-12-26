//! Entity-lane parallel periodic batch kernel for multi-component MACD
//! (`line`, `signal`, `histogram`) with exact [`next_ewma`] bit-parity.
//!
//! Multiple outputs sharing the same MACD group execute in a single pass.

use std::{
    ops::Range,
    sync::{Arc, Barrier, Mutex},
};

use datafusion::arrow::{
    array::{ArrayRef, Float64Array},
    datatypes::SchemaRef,
    record_batch::RecordBatch,
};
use parking_lot::RwLock;

use super::{batch_values, build_nulls, split_ranges, tick_offsets};
use crate::{
    Result,
    array::{MacdOptions, indicators::MacdParameters, rolling::next_ewma},
};

const MACD_MIN_PARALLEL_ROWS: usize = 131_072;
const MACD_SUPER_BATCHES: usize = 2;

#[derive(Clone, Copy)]
pub(super) struct MacdRunCtx<'a> {
    pub(super) batches: &'a [RecordBatch],
    pub(super) input_index: usize,
    pub(super) width: usize,
    pub(super) options: MacdOptions,
    pub(super) node_id: &'a str,
}

#[derive(Clone, Copy)]
struct MacdSpec {
    alphas: [f64; 3],
    min_periods: u64,
    fast_path: bool,
    need_signal: bool,
    components: [u8; 3],
    count: usize,
}

impl MacdSpec {
    fn new(options: MacdOptions, req: &[usize]) -> Self {
        let alphas = MacdParameters::new(options).alphas();
        let fast_path = alphas.iter().all(|&a| a.to_bits() != 1.0_f64.to_bits());
        let mut components = [0u8; 3];
        let mut need_signal = false;
        for (i, &c) in req.iter().enumerate() {
            components[i] = u8::try_from(c).expect("MACD component < 3");
            if c > 0 {
                need_signal = true;
            }
        }
        Self {
            alphas,
            min_periods: options.min_periods(),
            fast_path,
            need_signal,
            components,
            count: req.len(),
        }
    }
}

struct MacdLane {
    range: Range<usize>,
    spec: MacdSpec,
    fast: Vec<f64>,
    slow: Vec<f64>,
    signal: Vec<f64>,
    ticks_seen: u64,
}

impl MacdLane {
    fn new(range: Range<usize>, spec: MacdSpec) -> Self {
        let len = range.len();
        let signal = if spec.need_signal {
            vec![0.0; len]
        } else {
            Vec::new()
        };
        Self {
            range,
            spec,
            fast: vec![0.0; len],
            slow: vec![0.0; len],
            signal,
            ticks_seen: 0,
        }
    }

    fn eval_batch(&mut self, values: &[f64], width: usize) -> Vec<Vec<f64>> {
        let full_ticks = values.len() / width;
        let rem = values.len() % width;
        let lane_w = self.range.len();
        let partial = rem.saturating_sub(self.range.start).min(lane_w);
        let cap = full_ticks * lane_w + partial;
        let mut outs: Vec<Vec<f64>> = (0..self.spec.count).map(|_| vec![0.0_f64; cap]).collect();
        self.eval_full_ticks(values, width, full_ticks, &mut outs);
        if partial > 0 {
            let tick = self.ticks_seen + u64::try_from(full_ticks).unwrap_or(0);
            let off = full_ticks * width + self.range.start;
            let dst_off = full_ticks * lane_w;
            self.step_general(&values[off..off + partial], tick, dst_off, &mut outs);
        }
        self.ticks_seen += u64::try_from(full_ticks).unwrap_or(0);
        outs
    }

    fn eval_full_ticks(
        &mut self,
        values: &[f64],
        width: usize,
        full_ticks: usize,
        outs: &mut [Vec<f64>],
    ) {
        let lane_w = self.range.len();
        let mut local = 0_usize;
        if self.spec.fast_path {
            let steady_start =
                usize::try_from(self.spec.min_periods.saturating_sub(self.ticks_seen))
                    .unwrap_or(full_ticks)
                    .min(full_ticks);
            while local < steady_start {
                let tick = self.ticks_seen + u64::try_from(local).unwrap_or(0);
                let off = local * width + self.range.start;
                self.step_general(&values[off..off + lane_w], tick, local * lane_w, outs);
                local += 1;
            }
            if local < full_ticks {
                self.eval_steady_fast(values, width, local..full_ticks, outs);
                return;
            }
        }
        for idx in local..full_ticks {
            let tick = self.ticks_seen + u64::try_from(idx).unwrap_or(0);
            let off = idx * width + self.range.start;
            self.step_general(&values[off..off + lane_w], tick, idx * lane_w, outs);
        }
    }

    fn eval_steady_fast(
        &mut self,
        values: &[f64],
        width: usize,
        tick_range: Range<usize>,
        outs: &mut [Vec<f64>],
    ) {
        if !self.spec.need_signal {
            self.eval_steady_line_only(values, width, tick_range, &mut outs[0]);
            return;
        }
        let [af, as_, asig] = self.spec.alphas;
        let lane_w = self.range.len();
        let start = self.range.start;
        let fast = &mut self.fast[..lane_w];
        let slow = &mut self.slow[..lane_w];
        let signal = &mut self.signal[..lane_w];
        let spec = self.spec;
        for local in tick_range {
            let enter = &values[local * width + start..local * width + start + lane_w];
            let dst_off = local * lane_w;
            step_steady_signal_tick(
                enter,
                (fast, slow, signal),
                [af, as_, asig],
                spec,
                dst_off,
                outs,
            );
        }
    }

    fn eval_steady_line_only(
        &mut self,
        values: &[f64],
        width: usize,
        tick_range: Range<usize>,
        out: &mut [f64],
    ) {
        let [af, as_, _] = self.spec.alphas;
        let lane_w = self.range.len();
        let start = self.range.start;
        let fast = &mut self.fast[..lane_w];
        let slow = &mut self.slow[..lane_w];
        for local in tick_range {
            let enter = &values[local * width + start..local * width + start + lane_w];
            let dst = &mut out[local * lane_w..local * lane_w + lane_w];
            for j in 0..lane_w {
                let p = enter[j];
                let f = fast[j] + af * (p - fast[j]);
                let s = slow[j] + as_ * (p - slow[j]);
                fast[j] = f;
                slow[j] = s;
                dst[j] = f - s;
            }
        }
    }

    fn step_general(&mut self, enter: &[f64], tick: u64, dst_off: usize, outs: &mut [Vec<f64>]) {
        let [af, as_, asig] = self.spec.alphas;
        let line_ready = tick + 1 >= self.spec.min_periods;
        let sig_prev = (tick + 1).saturating_sub(self.spec.min_periods);
        for (j, &p) in enter.iter().enumerate() {
            let (_, f) = next_ewma(tick, self.fast[j], Some(p), af, false).unwrap_or((tick, p));
            let (_, s) = next_ewma(tick, self.slow[j], Some(p), as_, false).unwrap_or((tick, p));
            self.fast[j] = f;
            self.slow[j] = s;
            let line = if line_ready { f - s } else { 0.0 };
            let sg = if self.spec.need_signal && line_ready {
                let (_, next_sg) = next_ewma(sig_prev, self.signal[j], Some(line), asig, false)
                    .unwrap_or((sig_prev, line));
                self.signal[j] = next_sg;
                next_sg
            } else {
                0.0
            };
            write_components(self.spec, [line, sg, line - sg], dst_off + j, outs);
        }
    }
}

#[inline]
fn step_steady_signal_tick(
    enter: &[f64],
    state: (&mut [f64], &mut [f64], &mut [f64]),
    alphas: [f64; 3],
    spec: MacdSpec,
    dst_off: usize,
    outs: &mut [Vec<f64>],
) {
    let (fast, slow, signal) = state;
    let [af, as_, asig] = alphas;
    let lane_w = enter.len();
    if let [o0, o1, o2] = outs {
        let (c0, c1, c2) = (
            usize::from(spec.components[0]),
            usize::from(spec.components[1]),
            usize::from(spec.components[2]),
        );
        let d0 = &mut o0[dst_off..dst_off + lane_w];
        let d1 = &mut o1[dst_off..dst_off + lane_w];
        let d2 = &mut o2[dst_off..dst_off + lane_w];
        for j in 0..lane_w {
            let p = enter[j];
            let f = fast[j] + af * (p - fast[j]);
            let s = slow[j] + as_ * (p - slow[j]);
            fast[j] = f;
            slow[j] = s;
            let line = f - s;
            let sg = signal[j] + asig * (line - signal[j]);
            signal[j] = sg;
            let vals = [line, sg, line - sg];
            d0[j] = vals[c0];
            d1[j] = vals[c1];
            d2[j] = vals[c2];
        }
        return;
    }
    for j in 0..lane_w {
        let p = enter[j];
        let f = fast[j] + af * (p - fast[j]);
        let s = slow[j] + as_ * (p - slow[j]);
        fast[j] = f;
        slow[j] = s;
        let line = f - s;
        let sg = signal[j] + asig * (line - signal[j]);
        signal[j] = sg;
        write_components(spec, [line, sg, line - sg], dst_off + j, outs);
    }
}

#[inline]
fn write_components(spec: MacdSpec, vals: [f64; 3], idx: usize, outs: &mut [Vec<f64>]) {
    for (slot, &comp) in outs.iter_mut().zip(&spec.components[..spec.count]) {
        slot[idx] = vals[usize::from(comp)];
    }
}

fn component_min_periods(options: MacdOptions, component: usize) -> usize {
    let min_p = usize::try_from(options.min_periods()).expect("validated min_periods");
    if component == 0 {
        return min_p;
    }
    let sig_min = usize::try_from(options.signal_min_periods()).expect("validated signal_min");
    min_p + sig_min - 1
}

fn make_arrays(
    batch_vals: Vec<Vec<f64>>,
    cur_tick: usize,
    width: usize,
    rows: usize,
    options: MacdOptions,
    components: &[usize],
) -> Vec<ArrayRef> {
    batch_vals
        .into_iter()
        .zip(components)
        .map(|(vals, &comp)| {
            let min_p = component_min_periods(options, comp);
            let nulls = build_nulls(cur_tick, width, min_p, rows);
            Arc::new(Float64Array::new(vals.into(), nulls)) as ArrayRef
        })
        .collect()
}

fn execute_macd_serial(ctx: MacdRunCtx<'_>, components: &[usize]) -> Vec<Vec<ArrayRef>> {
    let spec = MacdSpec::new(ctx.options, components);
    let mut lane = MacdLane::new(0..ctx.width, spec);
    let mut out = Vec::with_capacity(ctx.batches.len());
    let mut cur_tick = 0_usize;
    for batch in ctx.batches {
        let vals = lane.eval_batch(batch_values(batch, ctx.input_index), ctx.width);
        out.push(make_arrays(
            vals,
            cur_tick,
            ctx.width,
            batch.num_rows(),
            ctx.options,
            components,
        ));
        cur_tick += batch.num_rows() / ctx.width;
    }
    out
}

fn macd_parallel_lanes(batches: &[RecordBatch], width: usize, workers: usize) -> usize {
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    if total_rows < MACD_MIN_PARALLEL_ROWS || width < 2 || workers <= 1 {
        1
    } else {
        workers.min(width)
    }
}

type LaneBuf = Vec<Vec<Vec<f64>>>;

fn interleave_one_component(
    lane_outs: &[parking_lot::RwLockReadGuard<'_, LaneBuf>],
    lane_ranges: &[Range<usize>],
    local_idx: usize,
    comp_idx: usize,
    rows: usize,
    width: usize,
) -> Vec<f64> {
    let full_ticks = rows / width;
    let rem = rows % width;
    let mut dst = Vec::with_capacity(rows);
    for tick in 0..full_ticks {
        for (lane_data, range) in lane_outs.iter().zip(lane_ranges) {
            let w = range.len();
            let slice = &lane_data[local_idx][comp_idx];
            dst.extend_from_slice(&slice[tick * w..(tick + 1) * w]);
        }
    }
    if rem > 0 {
        append_macd_tail(lane_outs, lane_ranges, (local_idx, comp_idx), rem, &mut dst);
    }
    dst
}

fn append_macd_tail(
    lane_outs: &[parking_lot::RwLockReadGuard<'_, LaneBuf>],
    lane_ranges: &[Range<usize>],
    coords: (usize, usize),
    rem: usize,
    dst: &mut Vec<f64>,
) {
    let (local_idx, comp) = coords;
    for (lane_data, range) in lane_outs.iter().zip(lane_ranges) {
        let take = rem.saturating_sub(range.start).min(range.len());
        if take > 0 {
            let slice = &lane_data[local_idx][comp];
            dst.extend_from_slice(&slice[slice.len() - take..]);
        }
    }
}

struct MacdParallelState<'a> {
    ctx: MacdRunCtx<'a>,
    spec: MacdSpec,
    components: &'a [usize],
    lane_ranges: &'a [Range<usize>],
    offsets: &'a [usize],
    lane_bufs: Vec<RwLock<LaneBuf>>,
    results: Vec<Mutex<Option<ArrayRef>>>,
    barrier: Barrier,
}

impl MacdParallelState<'_> {
    fn run_worker(&self, tid: usize, lane_count: usize) {
        let mut lane = MacdLane::new(self.lane_ranges[tid].clone(), self.spec);
        let comp_count = self.components.len();
        let total_batches = self.ctx.batches.len();
        let mut group_start = 0_usize;
        while group_start < total_batches {
            let group_end = (group_start + MACD_SUPER_BATCHES).min(total_batches);
            let group = &self.ctx.batches[group_start..group_end];
            let produced: LaneBuf = group
                .iter()
                .map(|b| lane.eval_batch(batch_values(b, self.ctx.input_index), self.ctx.width))
                .collect();
            *self.lane_bufs[tid].write() = produced;
            self.barrier.wait();
            self.interleave_tasks(tid, lane_count, group_start..group_end, comp_count);
            self.barrier.wait();
            group_start = group_end;
        }
    }

    fn interleave_tasks(
        &self,
        tid: usize,
        lane_count: usize,
        batch_range: Range<usize>,
        comp_count: usize,
    ) {
        let guards: Vec<_> = self.lane_bufs.iter().map(RwLock::read).collect();
        let tasks = batch_range.len() * comp_count;
        for task in (tid..tasks).step_by(lane_count) {
            let local_idx = task / comp_count;
            let comp_idx = task % comp_count;
            let b_idx = batch_range.start + local_idx;
            let rows = self.ctx.batches[b_idx].num_rows();
            let vals = interleave_one_component(
                &guards,
                self.lane_ranges,
                local_idx,
                comp_idx,
                rows,
                self.ctx.width,
            );
            let min_p = component_min_periods(self.ctx.options, self.components[comp_idx]);
            let nulls = build_nulls(self.offsets[b_idx], self.ctx.width, min_p, rows);
            let arr: ArrayRef = Arc::new(Float64Array::new(vals.into(), nulls));
            *self.results[b_idx * comp_count + comp_idx]
                .lock()
                .expect("macd result lock") = Some(arr);
        }
    }
}

/// Computes `components` (a non-empty slice of 1..=3 component ordinals `0..3`)
/// for one MACD group in a single entity-lane parallel pass, returning one
/// `Vec<ArrayRef>` (ordered matching `components`) per input `RecordBatch`.
pub(super) fn execute_macd_arrays(
    ctx: MacdRunCtx<'_>,
    components: &[usize],
    workers: usize,
) -> Vec<Vec<ArrayRef>> {
    let lane_count = macd_parallel_lanes(ctx.batches, ctx.width, workers);
    if lane_count <= 1 {
        return execute_macd_serial(ctx, components);
    }
    let spec = MacdSpec::new(ctx.options, components);
    let lane_ranges = split_ranges(ctx.width, lane_count);
    let offsets = tick_offsets(ctx.batches, ctx.width);
    let comp_count = components.len();
    let state = MacdParallelState {
        ctx,
        spec,
        components,
        lane_ranges: &lane_ranges,
        offsets: &offsets,
        lane_bufs: (0..lane_count).map(|_| RwLock::new(Vec::new())).collect(),
        results: (0..ctx.batches.len() * comp_count)
            .map(|_| Mutex::new(None))
            .collect(),
        barrier: Barrier::new(lane_count),
    };
    std::thread::scope(|scope| {
        for tid in 0..lane_count {
            let state_ref = &state;
            scope.spawn(move || state_ref.run_worker(tid, lane_count));
        }
    });
    let mut out = Vec::with_capacity(ctx.batches.len());
    for b_idx in 0..ctx.batches.len() {
        let mut cols = Vec::with_capacity(comp_count);
        for c in 0..comp_count {
            cols.push(
                state.results[b_idx * comp_count + c]
                    .lock()
                    .expect("macd final lock")
                    .take()
                    .expect("macd output filled"),
            );
        }
        out.push(cols);
    }
    out
}

/// Single-output MACD entry point returning output `RecordBatch`es directly.
pub(super) fn execute_macd_single(
    ctx: MacdRunCtx<'_>,
    component: usize,
    output_schema: &SchemaRef,
    workers: usize,
) -> Result<Vec<RecordBatch>> {
    let arrays = execute_macd_arrays(ctx, &[component], workers);
    ctx.batches
        .iter()
        .zip(arrays)
        .map(|(batch, mut cols)| {
            let arr = cols.pop().expect("single MACD component");
            let mut columns = batch.columns().to_vec();
            columns.push(arr);
            RecordBatch::try_new(Arc::clone(output_schema), columns).map_err(|error| {
                super::super::operator_error(
                    ctx.node_id,
                    &format!("periodic batch MACD output record is invalid: {error}"),
                )
            })
        })
        .collect()
}
