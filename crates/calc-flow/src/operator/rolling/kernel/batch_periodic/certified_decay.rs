//! Chunk-parallel, boundary-verified certified rolling `decay` kernel for
//! arbitrary finite `Float64` inputs.
//!
//! Each worker chunk primes speculatively from the latest scheduled reseed
//! boundary `k * window` and executes in parallel with zero ring writes.
//! Comparing the bitwise end-state of chunk `r - 1` against chunk `r`'s
//! assumed start-state proves 100% bit-identity with [`super::super::decay::OwnedDecay`]
//! and seamlessly replays any chunk whose predecessor triggered an early reseed.

use std::ops::Range;

use datafusion::arrow::{datatypes::SchemaRef, record_batch::RecordBatch};

use super::{
    append_column, batch_values, build_nulls, mean_parallel_lanes, split_ranges, tick_offsets,
    window_ops::collect_tail_slices,
};
use crate::{
    Result,
    operator::rolling::kernel::decay::{DecayFullConsts, Summary, weight},
};

#[derive(Clone, Copy)]
pub(super) struct CertifiedDecayCtx<'a> {
    pub(super) batches: &'a [RecordBatch],
    pub(super) input_index: usize,
    pub(super) width: usize,
    pub(super) window: usize,
    pub(super) min_periods: usize,
    pub(super) output_schema: &'a SchemaRef,
    pub(super) node_id: &'a str,
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct EntitySnap {
    pos: u32,
    neg: u32,
    since_seed: u32,
    summary_bits: [u64; 5],
}

#[derive(Clone)]
struct DecayEntity {
    pos: u32,
    neg: u32,
    since_seed: u32,
    summary: Summary,
}

impl DecayEntity {
    const fn new() -> Self {
        Self {
            pos: 0,
            neg: 0,
            since_seed: 0,
            summary: Summary {
                sum: 0.0,
                weighted: 0.0,
                sum_error: 0.0,
                weighted_error: 0.0,
                absolute_sum: 0.0,
            },
        }
    }

    fn snap(&self) -> EntitySnap {
        EntitySnap {
            pos: self.pos,
            neg: self.neg,
            since_seed: self.since_seed,
            summary_bits: self.summary.bits(),
        }
    }

    #[inline]
    fn remove_sample(&mut self, leaving: f64) {
        self.pos -= u32::from(leaving > 0.0);
        self.neg -= u32::from(leaving < 0.0);
        self.summary.remove(leaving);
    }

    #[inline]
    fn add_sample(&mut self, entering: f64, valid: usize) {
        self.pos += u32::from(entering > 0.0);
        self.neg += u32::from(entering < 0.0);
        self.summary.add(entering, valid);
    }

    #[inline]
    const fn one_sign(&self) -> bool {
        self.pos == 0 || self.neg == 0
    }
}

struct CertifiedDecayState {
    width: usize,
    window: usize,
    full_consts: Option<DecayFullConsts>,
    entities: Vec<DecayEntity>,
    tail: Vec<f64>,
    tail_ticks: usize,
    ticks_seen: usize,
}

fn load_prime_buf(ctx: CertifiedDecayCtx<'_>, start_batch: usize, need: usize) -> Vec<f64> {
    let mut buf = vec![0.0_f64; need.saturating_mul(ctx.width)];
    if need == 0 {
        return buf;
    }
    let slices = collect_tail_slices(ctx.batches, start_batch, ctx.width, need);
    let mut dst = 0;
    for (b_idx, range) in slices {
        let vals = batch_values(&ctx.batches[b_idx], ctx.input_index);
        let len = range.len() * ctx.width;
        buf[dst * ctx.width..dst * ctx.width + len]
            .copy_from_slice(&vals[range.start * ctx.width..range.start * ctx.width + len]);
        dst += range.len();
    }
    buf
}

#[derive(Clone, Copy)]
struct DecaySlice<'a> {
    values: &'a [f64],
    tail: &'a [f64],
    tail_ticks: usize,
    width: usize,
    window: usize,
}

#[inline]
fn sample_at(view: DecaySlice<'_>, local: usize, back: usize, j: usize) -> f64 {
    if local >= back {
        view.values[(local - back) * view.width + j]
    } else {
        view.tail[(view.tail_ticks - (back - local)) * view.width + j]
    }
}

fn reseed_entity(
    ent: &mut DecayEntity,
    view: DecaySlice<'_>,
    local: usize,
    valid: usize,
    j: usize,
) -> f64 {
    let mut summary = Summary::default();
    let mut numerator = 0.0;
    let mut denominator = 0.0;
    for ordinal in 1..=valid {
        let back = valid - ordinal;
        let val = sample_at(view, local, back, j);
        summary.add(val, ordinal);
        let w = weight(view.window - valid + ordinal);
        numerator += w * val;
        denominator += w;
    }
    ent.summary = summary;
    ent.since_seed = 0;
    numerator / denominator
}

#[inline]
fn step_entity_full(
    ent: &mut DecayEntity,
    entering: f64,
    leaving: f64,
    consts: &DecayFullConsts,
    view: DecaySlice<'_>,
    coords: (usize, usize),
) -> f64 {
    let (local, j) = coords;
    ent.remove_sample(leaving);
    ent.add_sample(entering, consts.window);
    ent.since_seed += 1;
    if ent.pos == 0 && ent.neg == 0 {
        ent.summary = Summary::default();
        ent.since_seed = 0;
        return 0.0;
    }
    if usize::try_from(ent.since_seed).unwrap_or(usize::MAX) >= consts.window {
        return reseed_entity(ent, view, local, consts.window, j);
    }
    if let Some(val) = ent.summary.certified_full(consts, ent.one_sign()) {
        return val;
    }
    reseed_entity(ent, view, local, consts.window, j)
}

#[inline]
fn step_entity(
    ent: &mut DecayEntity,
    entering: f64,
    leaving: Option<f64>,
    view: DecaySlice<'_>,
    coords: (usize, usize, usize),
) -> f64 {
    let (local, valid, j) = coords;
    if let Some(old) = leaving {
        ent.remove_sample(old);
    }
    ent.add_sample(entering, valid);
    ent.since_seed += 1;
    if ent.pos == 0 && ent.neg == 0 {
        ent.summary = Summary::default();
        ent.since_seed = 0;
        return 0.0;
    }
    if usize::try_from(ent.since_seed).unwrap_or(usize::MAX) >= view.window {
        return reseed_entity(ent, view, local, valid, j);
    }
    if let Some(val) = ent.summary.certified(view.window, valid, ent.one_sign()) {
        return val;
    }
    reseed_entity(ent, view, local, valid, j)
}

fn reseed_from_buf(ent: &mut DecayEntity, buf: &[f64], width: usize, window: usize, j: usize) {
    let mut summary = Summary::default();
    let mut pos = 0_u32;
    let mut neg = 0_u32;
    for tick in 0..window {
        let val = buf[tick * width + j];
        pos += u32::from(val > 0.0);
        neg += u32::from(val < 0.0);
        summary.add(val, tick + 1);
    }
    ent.pos = pos;
    ent.neg = neg;
    ent.summary = summary;
    ent.since_seed = 0;
}

impl CertifiedDecayState {
    fn primed(ctx: CertifiedDecayCtx<'_>, start_batch: usize, base_tick: usize) -> Self {
        let window = ctx.window;
        let width = ctx.width;
        let mut state = Self {
            width,
            window,
            full_consts: DecayFullConsts::new(window),
            entities: vec![DecayEntity::new(); width],
            tail: vec![0.0; window.saturating_mul(width)],
            tail_ticks: 0,
            ticks_seen: 0,
        };
        if base_tick == 0 {
            return state;
        }
        let anchor = (base_tick / window) * window;
        let buf_start = anchor.saturating_sub(window);
        let need = base_tick - buf_start;
        let buf = load_prime_buf(ctx, start_batch, need);
        if anchor == 0 {
            state.replay_buf(&buf, 0, base_tick, 0);
        } else {
            for j in 0..width {
                reseed_from_buf(&mut state.entities[j], &buf, width, window, j);
            }
            state.ticks_seen = anchor;
            state.replay_buf(&buf, window, base_tick - anchor, anchor);
        }
        let keep = window.min(base_tick);
        let src = (need - keep) * width;
        state.tail[..keep * width].copy_from_slice(&buf[src..src + keep * width]);
        state.tail_ticks = keep;
        state.ticks_seen = base_tick;
        state
    }

    fn replay_buf(&mut self, buf: &[f64], start_idx: usize, steps: usize, base_global: usize) {
        let width = self.width;
        let window = self.window;
        for step in 0..steps {
            let local = start_idx + step;
            let global = base_global + step;
            let valid = (global + 1).min(window);
            let leave_row = (global >= window)
                .then(|| &buf[(local - window) * width..(local - window + 1) * width]);
            let enter = &buf[local * width..(local + 1) * width];
            let view = DecaySlice {
                values: buf,
                tail: &self.tail,
                tail_ticks: self.tail_ticks,
                width,
                window,
            };
            for j in 0..width {
                let _ = step_entity(
                    &mut self.entities[j],
                    enter[j],
                    leave_row.map(|r| r[j]),
                    view,
                    (local, valid, j),
                );
            }
        }
    }

    fn snapshot(&self) -> Vec<EntitySnap> {
        self.entities.iter().map(DecayEntity::snap).collect()
    }

    fn eval_batch(&mut self, values: &[f64]) -> Vec<f64> {
        let width = self.width;
        let window = self.window;
        let full_ticks = values.len() / width;
        let rem = values.len() % width;
        let mut out = Vec::with_capacity(values.len());
        let prefix = full_ticks.min(window);
        for local in 0..prefix {
            self.eval_tick_general(values, local, width, &mut out);
        }
        self.eval_steady_ticks(values, prefix..full_ticks, &mut out);
        if rem > 0 {
            self.eval_tick_general(values, full_ticks, rem, &mut out);
        }
        self.update_tail(values, full_ticks);
        self.ticks_seen += full_ticks;
        out
    }

    fn eval_steady_ticks(&mut self, values: &[f64], range: Range<usize>, out: &mut Vec<f64>) {
        let width = self.width;
        let window = self.window;
        let view = DecaySlice {
            values,
            tail: &self.tail,
            tail_ticks: self.tail_ticks,
            width,
            window,
        };
        if let Some(consts) = self.full_consts {
            eval_steady_fast(&mut self.entities, values, range, &consts, view, out);
            return;
        }
        for local in range {
            let enter = &values[local * width..(local + 1) * width];
            let leave = &values[(local - window) * width..(local - window + 1) * width];
            for j in 0..width {
                let v = step_entity(
                    &mut self.entities[j],
                    enter[j],
                    Some(leave[j]),
                    view,
                    (local, window, j),
                );
                out.push(v);
            }
        }
    }
}

fn eval_steady_fast(
    entities: &mut [DecayEntity],
    values: &[f64],
    range: Range<usize>,
    consts: &DecayFullConsts,
    view: DecaySlice<'_>,
    out: &mut Vec<f64>,
) {
    let width = view.width;
    let window = view.window;
    for local in range {
        let enter = &values[local * width..(local + 1) * width];
        let leave = &values[(local - window) * width..(local - window + 1) * width];
        for j in 0..width {
            let v = step_entity_full(
                &mut entities[j],
                enter[j],
                leave[j],
                consts,
                view,
                (local, j),
            );
            out.push(v);
        }
    }
}

impl CertifiedDecayState {
    fn eval_tick_general(
        &mut self,
        values: &[f64],
        local: usize,
        lanes: usize,
        out: &mut Vec<f64>,
    ) {
        let width = self.width;
        let window = self.window;
        let global = self.ticks_seen + local;
        let valid = (global + 1).min(window);
        let leave = super::leave_row(
            values,
            &self.tail,
            self.tail_ticks,
            width,
            local,
            global,
            window,
        );
        let view = DecaySlice {
            values,
            tail: &self.tail,
            tail_ticks: self.tail_ticks,
            width,
            window,
        };
        let enter = &values[local * width..local * width + lanes];
        for (j, &x) in enter.iter().enumerate() {
            let v = step_entity(
                &mut self.entities[j],
                x,
                leave.map(|r| r[j]),
                view,
                (local, valid, j),
            );
            out.push(v);
        }
    }

    fn update_tail(&mut self, values: &[f64], full_ticks: usize) {
        let window = self.window;
        if window == 0 || full_ticks == 0 {
            return;
        }
        let width = self.width;
        if full_ticks >= window {
            let src = (full_ticks - window) * width;
            self.tail[..window * width].copy_from_slice(&values[src..src + window * width]);
            self.tail_ticks = window;
            return;
        }
        let keep = self.tail_ticks.min(window - full_ticks);
        if keep > 0 && self.tail_ticks > keep {
            let shift = (self.tail_ticks - keep) * width;
            self.tail.copy_within(shift..self.tail_ticks * width, 0);
        }
        let dst = keep * width;
        self.tail[dst..dst + full_ticks * width].copy_from_slice(&values[..full_ticks * width]);
        self.tail_ticks = keep + full_ticks;
    }
}

struct ChunkOut {
    batches: Vec<RecordBatch>,
    assumed_start: Vec<EntitySnap>,
    end_state: CertifiedDecayState,
}

fn eval_range_with_state(
    ctx: CertifiedDecayCtx<'_>,
    range: Range<usize>,
    base_tick: usize,
    state: &mut CertifiedDecayState,
) -> Result<Vec<RecordBatch>> {
    let mut out = Vec::with_capacity(range.len());
    let mut cur_tick = base_tick;
    for b_idx in range {
        let batch = &ctx.batches[b_idx];
        let vals = state.eval_batch(batch_values(batch, ctx.input_index));
        let nulls = build_nulls(cur_tick, ctx.width, ctx.min_periods, batch.num_rows());
        out.push(append_column(
            batch,
            vals,
            nulls,
            ctx.output_schema,
            ctx.node_id,
        )?);
        cur_tick += batch.num_rows() / ctx.width;
    }
    Ok(out)
}

fn run_speculative_chunk(
    ctx: CertifiedDecayCtx<'_>,
    range: Range<usize>,
    base_tick: usize,
) -> Result<ChunkOut> {
    let mut state = CertifiedDecayState::primed(ctx, range.start, base_tick);
    let assumed_start = if base_tick > 0 {
        state.snapshot()
    } else {
        Vec::new()
    };
    let batches = eval_range_with_state(ctx, range, base_tick, &mut state)?;
    Ok(ChunkOut {
        batches,
        assumed_start,
        end_state: state,
    })
}

pub(super) fn execute_certified_decay_parallel(
    ctx: CertifiedDecayCtx<'_>,
    workers: usize,
) -> Result<Vec<RecordBatch>> {
    let lanes = mean_parallel_lanes(ctx.batches, workers);
    if lanes <= 1 {
        let mut state = CertifiedDecayState::primed(ctx, 0, 0);
        return eval_range_with_state(ctx, 0..ctx.batches.len(), 0, &mut state);
    }
    let offsets = tick_offsets(ctx.batches, ctx.width);
    let ranges = split_ranges(ctx.batches.len(), lanes);
    let mut chunks = std::thread::scope(|scope| {
        let handles = ranges
            .iter()
            .cloned()
            .map(|range| {
                let base_tick = offsets[range.start];
                scope.spawn(move || run_speculative_chunk(ctx, range, base_tick))
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(super::super::internal_error(
                        "batch periodic certified decay lane panicked",
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()
    })?;
    let mut prev_state = chunks[0].end_state.clone_for_carry();
    let mut out = std::mem::take(&mut chunks[0].batches);
    for (chunk, range) in chunks.into_iter().skip(1).zip(ranges.into_iter().skip(1)) {
        if prev_state.snapshot() == chunk.assumed_start {
            out.extend(chunk.batches);
            prev_state = chunk.end_state;
        } else {
            let base_tick = offsets[range.start];
            let repaired = eval_range_with_state(ctx, range, base_tick, &mut prev_state)?;
            out.extend(repaired);
        }
    }
    Ok(out)
}

impl CertifiedDecayState {
    fn clone_for_carry(&self) -> Self {
        Self {
            width: self.width,
            window: self.window,
            full_consts: self.full_consts,
            entities: self.entities.clone(),
            tail: self.tail.clone(),
            tail_ticks: self.tail_ticks,
            ticks_seen: self.ticks_seen,
        }
    }
}
