//! Chunk-parallel, tail-primed periodic batch kernels for linear `decay`,
//! `lag`, `delta`, `count`, exact `Int64` rolling `sum`, and `unique_count`.

use std::ops::Range;

use datafusion::arrow::{array::Int64Array, datatypes::SchemaRef, record_batch::RecordBatch};

use super::{
    append_column, append_i64_column, append_u64_column, batch_values, build_nulls,
    mean_parallel_lanes, split_ranges, tick_offsets,
    window_ops::{MAX_RANK_WINDOW, collect_tail_slices},
};
use crate::Result;

const STRIP: usize = 8;

#[derive(Clone, Copy, Debug)]
pub(super) enum ExtraChunkOp {
    Decay { window: usize, min_periods: usize },
    Lag { periods: usize },
    Delta { periods: usize },
    Count { window: usize, min_periods: usize },
    SignedSum { window: usize, min_periods: usize },
    UniqueCount { window: usize, min_periods: usize },
}

#[derive(Clone, Copy)]
pub(super) struct ExtraChunkCtx<'a> {
    pub(super) batches: &'a [RecordBatch],
    pub(super) input_index: usize,
    pub(super) width: usize,
    pub(super) op: ExtraChunkOp,
    pub(super) output_schema: &'a SchemaRef,
    pub(super) node_id: &'a str,
}

fn batch_i64_values(batch: &RecordBatch, col: usize) -> &[i64] {
    batch
        .column(col)
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("validated Int64Array")
        .values()
}

fn prime_f64_tail(
    batches: &[RecordBatch],
    input_index: usize,
    start_batch: usize,
    width: usize,
    need: usize,
    cap_ticks: usize,
) -> (Vec<f64>, usize) {
    let mut tail = vec![0.0_f64; cap_ticks.max(need).saturating_mul(width)];
    if need == 0 {
        return (tail, 0);
    }
    let slices = collect_tail_slices(batches, start_batch, width, need);
    let mut dst_tick = 0;
    for (b_idx, range) in slices {
        let vals = batch_values(&batches[b_idx], input_index);
        let len = range.len() * width;
        tail[dst_tick * width..dst_tick * width + len]
            .copy_from_slice(&vals[range.start * width..range.start * width + len]);
        dst_tick += range.len();
    }
    (tail, dst_tick)
}

fn prime_i64_tail(
    batches: &[RecordBatch],
    input_index: usize,
    start_batch: usize,
    width: usize,
    need: usize,
    cap_ticks: usize,
) -> (Vec<i64>, usize) {
    let mut tail = vec![0_i64; cap_ticks.max(need).saturating_mul(width)];
    if need == 0 {
        return (tail, 0);
    }
    let slices = collect_tail_slices(batches, start_batch, width, need);
    let mut dst_tick = 0;
    for (b_idx, range) in slices {
        let vals = batch_i64_values(&batches[b_idx], input_index);
        let len = range.len() * width;
        tail[dst_tick * width..dst_tick * width + len]
            .copy_from_slice(&vals[range.start * width..range.start * width + len]);
        dst_tick += range.len();
    }
    (tail, dst_tick)
}

fn update_tail_slice<T: Copy>(
    tail: &mut [T],
    tail_ticks: &mut usize,
    values: &[T],
    full_ticks: usize,
    width: usize,
    cap_ticks: usize,
) {
    if cap_ticks == 0 || full_ticks == 0 {
        return;
    }
    if full_ticks >= cap_ticks {
        let src = (full_ticks - cap_ticks) * width;
        tail[..cap_ticks * width].copy_from_slice(&values[src..src + cap_ticks * width]);
        *tail_ticks = cap_ticks;
        return;
    }
    let keep = (*tail_ticks).min(cap_ticks - full_ticks);
    if keep > 0 && *tail_ticks > keep {
        let shift = (*tail_ticks - keep) * width;
        tail.copy_within(shift..*tail_ticks * width, 0);
    }
    let dst = keep * width;
    tail[dst..dst + full_ticks * width].copy_from_slice(&values[..full_ticks * width]);
    *tail_ticks = keep + full_ticks;
}

struct DecayAcc {
    window: usize,
    sums: Vec<f64>,
    weighted: Vec<f64>,
}

impl DecayAcc {
    #[allow(
        clippy::cast_precision_loss,
        reason = "window weight sums for window <= 4096 are exact in Float64"
    )]
    fn step_row(
        &mut self,
        enter: &[f64],
        leave: Option<&[f64]>,
        global: usize,
        out: &mut Vec<f64>,
    ) {
        let k = (global + 1).min(self.window);
        let denom = (k * (2 * self.window - k + 1) / 2) as f64;
        if let Some(old_row) = leave {
            let w_f64 = self.window as f64;
            for j in 0..enter.len() {
                let val = enter[j];
                let w_next = (self.weighted[j] - self.sums[j]) + w_f64 * val;
                let s_next = (self.sums[j] - old_row[j]) + val;
                self.weighted[j] = w_next;
                self.sums[j] = s_next;
                out.push(w_next / denom);
            }
        } else {
            let ord = k as f64;
            let shift = (self.window - k) as f64;
            for (j, &val) in enter.iter().enumerate() {
                let w_next = self.weighted[j] + ord * val;
                let s_next = self.sums[j] + val;
                self.weighted[j] = w_next;
                self.sums[j] = s_next;
                out.push((w_next + shift * s_next) / denom);
            }
        }
    }
}

struct DecayState {
    width: usize,
    acc: DecayAcc,
    tail: Vec<f64>,
    tail_ticks: usize,
    ticks_seen: usize,
}

impl DecayState {
    #[allow(
        clippy::cast_precision_loss,
        reason = "window ordinals are <= 4096 and exact in Float64"
    )]
    fn primed(ctx: ExtraChunkCtx<'_>, start_batch: usize, base_tick: usize, window: usize) -> Self {
        let need = window.min(base_tick);
        let (tail, tail_ticks) = prime_f64_tail(
            ctx.batches,
            ctx.input_index,
            start_batch,
            ctx.width,
            need,
            window,
        );
        let mut sums = vec![0.0_f64; ctx.width];
        let mut weighted = vec![0.0_f64; ctx.width];
        for tick in 0..tail_ticks {
            let ord = (tick + 1) as f64;
            let row = &tail[tick * ctx.width..(tick + 1) * ctx.width];
            for j in 0..ctx.width {
                sums[j] += row[j];
                weighted[j] += ord * row[j];
            }
        }
        Self {
            width: ctx.width,
            acc: DecayAcc {
                window,
                sums,
                weighted,
            },
            tail,
            tail_ticks,
            ticks_seen: base_tick,
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "window weight sums for window <= 4096 are exact in Float64"
    )]
    fn eval_batch(&mut self, values: &[f64]) -> Vec<f64> {
        let width = self.width;
        let window = self.acc.window;
        let full_ticks = values.len() / width;
        let rem = values.len() % width;
        let mut out = Vec::with_capacity(values.len());
        let prefix = full_ticks.min(window);
        for local in 0..prefix {
            let global = self.ticks_seen + local;
            let enter = &values[local * width..(local + 1) * width];
            let leave = prev_row(
                values,
                &self.tail,
                self.tail_ticks,
                width,
                local,
                global,
                window,
            );
            self.acc.step_row(enter, leave, global, &mut out);
        }
        let w_f64 = window as f64;
        let denom = (window * (window + 1) / 2) as f64;
        for local in prefix..full_ticks {
            let enter = &values[local * width..(local + 1) * width];
            let old = &values[(local - window) * width..(local - window + 1) * width];
            for j in 0..width {
                let val = enter[j];
                let w_next = (self.acc.weighted[j] - self.acc.sums[j]) + w_f64 * val;
                let s_next = (self.acc.sums[j] - old[j]) + val;
                self.acc.weighted[j] = w_next;
                self.acc.sums[j] = s_next;
                out.push(w_next / denom);
            }
        }
        if rem > 0 {
            let global = self.ticks_seen + full_ticks;
            let enter = &values[full_ticks * width..full_ticks * width + rem];
            let leave = prev_row(
                values,
                &self.tail,
                self.tail_ticks,
                width,
                full_ticks,
                global,
                window,
            );
            self.acc.step_row(enter, leave, global, &mut out);
        }
        update_tail_slice(
            &mut self.tail,
            &mut self.tail_ticks,
            values,
            full_ticks,
            width,
            window,
        );
        self.ticks_seen += full_ticks;
        out
    }
}

fn prev_row<'a, T>(
    values: &'a [T],
    tail: &'a [T],
    tail_ticks: usize,
    width: usize,
    local: usize,
    global: usize,
    offset: usize,
) -> Option<&'a [T]> {
    if global < offset {
        return None;
    }
    if local >= offset {
        let base = (local - offset) * width;
        return Some(&values[base..base + width]);
    }
    let row = tail_ticks - (offset - local);
    Some(&tail[row * width..(row + 1) * width])
}

fn run_decay_chunk(
    ctx: ExtraChunkCtx<'_>,
    range: Range<usize>,
    base_tick: usize,
    window: usize,
    min_periods: usize,
) -> Result<Vec<RecordBatch>> {
    let mut state = DecayState::primed(ctx, range.start, base_tick, window);
    let mut out = Vec::with_capacity(range.len());
    let mut cur_tick = base_tick;
    for b_idx in range {
        let batch = &ctx.batches[b_idx];
        let vals = state.eval_batch(batch_values(batch, ctx.input_index));
        let nulls = build_nulls(cur_tick, ctx.width, min_periods, batch.num_rows());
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

fn eval_lag_batch(
    vals: &[f64],
    tail: &[f64],
    tail_ticks: usize,
    width: usize,
    base_tick: usize,
    periods: usize,
) -> Vec<f64> {
    let full_ticks = vals.len() / width;
    let rem = vals.len() % width;
    let mut out = Vec::with_capacity(vals.len());
    let prefix = full_ticks.min(periods);
    for local in 0..prefix {
        let global = base_tick + local;
        if let Some(prev) = prev_row(vals, tail, tail_ticks, width, local, global, periods) {
            out.extend_from_slice(prev);
        } else {
            out.resize(out.len() + width, 0.0);
        }
    }
    if full_ticks > prefix {
        let start = (prefix - periods) * width;
        let end = (full_ticks - periods) * width;
        out.extend_from_slice(&vals[start..end]);
    }
    if rem > 0 {
        let global = base_tick + full_ticks;
        if let Some(prev) = prev_row(vals, tail, tail_ticks, width, full_ticks, global, periods) {
            out.extend_from_slice(&prev[..rem]);
        } else {
            out.resize(out.len() + rem, 0.0);
        }
    }
    out
}

fn eval_delta_batch(
    vals: &[f64],
    tail: &[f64],
    tail_ticks: usize,
    width: usize,
    base_tick: usize,
    periods: usize,
) -> Vec<f64> {
    let full_ticks = vals.len() / width;
    let rem = vals.len() % width;
    let mut out = Vec::with_capacity(vals.len());
    let prefix = full_ticks.min(periods);
    for local in 0..prefix {
        let global = base_tick + local;
        if let Some(prev) = prev_row(vals, tail, tail_ticks, width, local, global, periods) {
            let cur = &vals[local * width..(local + 1) * width];
            out.extend(cur.iter().zip(prev).map(|(&c, &p)| c - p));
        } else {
            out.resize(out.len() + width, 0.0);
        }
    }
    if full_ticks > prefix {
        let cur = &vals[prefix * width..full_ticks * width];
        let prev = &vals[(prefix - periods) * width..(full_ticks - periods) * width];
        out.extend(cur.iter().zip(prev).map(|(&c, &p)| c - p));
    }
    if rem > 0 {
        let global = base_tick + full_ticks;
        if let Some(prev) = prev_row(vals, tail, tail_ticks, width, full_ticks, global, periods) {
            let cur = &vals[full_ticks * width..full_ticks * width + rem];
            out.extend(cur.iter().zip(&prev[..rem]).map(|(&c, &p)| c - p));
        } else {
            out.resize(out.len() + rem, 0.0);
        }
    }
    out
}

fn run_lag_or_delta_chunk(
    ctx: ExtraChunkCtx<'_>,
    range: Range<usize>,
    base_tick: usize,
    periods: usize,
    is_delta: bool,
) -> Result<Vec<RecordBatch>> {
    let need = periods.min(base_tick);
    let (mut tail, mut tail_ticks) = prime_f64_tail(
        ctx.batches,
        ctx.input_index,
        range.start,
        ctx.width,
        need,
        periods,
    );
    let mut out = Vec::with_capacity(range.len());
    let mut cur_tick = base_tick;
    let min_periods = periods.saturating_add(1);
    for b_idx in range {
        let batch = &ctx.batches[b_idx];
        let src = batch_values(batch, ctx.input_index);
        let vals = if is_delta {
            eval_delta_batch(src, &tail, tail_ticks, ctx.width, cur_tick, periods)
        } else {
            eval_lag_batch(src, &tail, tail_ticks, ctx.width, cur_tick, periods)
        };
        let full_ticks = batch.num_rows() / ctx.width;
        update_tail_slice(
            &mut tail,
            &mut tail_ticks,
            src,
            full_ticks,
            ctx.width,
            periods,
        );
        let nulls = build_nulls(cur_tick, ctx.width, min_periods, batch.num_rows());
        out.push(append_column(
            batch,
            vals,
            nulls,
            ctx.output_schema,
            ctx.node_id,
        )?);
        cur_tick += full_ticks;
    }
    Ok(out)
}

fn eval_count_batch(rows: usize, width: usize, base_tick: usize, window: usize) -> Vec<u64> {
    let w_u64 = u64::try_from(window).expect("window fits u64");
    if base_tick + 1 >= window {
        return vec![w_u64; rows];
    }
    let full_ticks = rows / width;
    let rem = rows % width;
    let mut out = Vec::with_capacity(rows);
    for local in 0..full_ticks {
        let count = u64::try_from((base_tick + local + 1).min(window)).expect("count fits u64");
        out.resize(out.len() + width, count);
    }
    if rem > 0 {
        let count =
            u64::try_from((base_tick + full_ticks + 1).min(window)).expect("count fits u64");
        out.resize(out.len() + rem, count);
    }
    out
}

fn run_count_chunk(
    ctx: ExtraChunkCtx<'_>,
    range: Range<usize>,
    base_tick: usize,
    window: usize,
    min_periods: usize,
) -> Result<Vec<RecordBatch>> {
    let mut out = Vec::with_capacity(range.len());
    let mut cur_tick = base_tick;
    for b_idx in range {
        let batch = &ctx.batches[b_idx];
        let vals = eval_count_batch(batch.num_rows(), ctx.width, cur_tick, window);
        let nulls = build_nulls(cur_tick, ctx.width, min_periods, batch.num_rows());
        out.push(append_u64_column(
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

struct SignedSumState {
    width: usize,
    window: usize,
    sums: Vec<i64>,
    tail: Vec<i64>,
    tail_ticks: usize,
    ticks_seen: usize,
}

impl SignedSumState {
    fn primed(ctx: ExtraChunkCtx<'_>, start_batch: usize, base_tick: usize, window: usize) -> Self {
        let need = window.min(base_tick);
        let (tail, tail_ticks) = prime_i64_tail(
            ctx.batches,
            ctx.input_index,
            start_batch,
            ctx.width,
            need,
            window,
        );
        let mut sums = vec![0_i64; ctx.width];
        for tick in 0..tail_ticks {
            let row = &tail[tick * ctx.width..(tick + 1) * ctx.width];
            for (dst, &v) in sums.iter_mut().zip(row) {
                *dst += v;
            }
        }
        Self {
            width: ctx.width,
            window,
            sums,
            tail,
            tail_ticks,
            ticks_seen: base_tick,
        }
    }

    fn eval_batch(&mut self, values: &[i64]) -> Vec<i64> {
        let width = self.width;
        let window = self.window;
        let full_ticks = values.len() / width;
        let rem = values.len() % width;
        let mut out = Vec::with_capacity(values.len());
        let prefix = full_ticks.min(window);
        for local in 0..prefix {
            let global = self.ticks_seen + local;
            let enter = &values[local * width..(local + 1) * width];
            let leave = prev_row(
                values,
                &self.tail,
                self.tail_ticks,
                width,
                local,
                global,
                window,
            );
            for j in 0..width {
                let sum = self.sums[j] + enter[j] - leave.map_or(0, |s| s[j]);
                self.sums[j] = sum;
                out.push(sum);
            }
        }
        for local in prefix..full_ticks {
            let enter = &values[local * width..(local + 1) * width];
            let old = &values[(local - window) * width..(local - window + 1) * width];
            for j in 0..width {
                let sum = self.sums[j] + enter[j] - old[j];
                self.sums[j] = sum;
                out.push(sum);
            }
        }
        if rem > 0 {
            let global = self.ticks_seen + full_ticks;
            let enter = &values[full_ticks * width..full_ticks * width + rem];
            let leave = prev_row(
                values,
                &self.tail,
                self.tail_ticks,
                width,
                full_ticks,
                global,
                window,
            );
            for (j, &val) in enter.iter().enumerate() {
                let sum = self.sums[j] + val - leave.map_or(0, |s| s[j]);
                self.sums[j] = sum;
                out.push(sum);
            }
        }
        update_tail_slice(
            &mut self.tail,
            &mut self.tail_ticks,
            values,
            full_ticks,
            width,
            window,
        );
        self.ticks_seen += full_ticks;
        out
    }
}

fn run_signed_sum_chunk(
    ctx: ExtraChunkCtx<'_>,
    range: Range<usize>,
    base_tick: usize,
    window: usize,
    min_periods: usize,
) -> Result<Vec<RecordBatch>> {
    let mut state = SignedSumState::primed(ctx, range.start, base_tick, window);
    let mut out = Vec::with_capacity(range.len());
    let mut cur_tick = base_tick;
    for b_idx in range {
        let batch = &ctx.batches[b_idx];
        let vals = state.eval_batch(batch_i64_values(batch, ctx.input_index));
        let nulls = build_nulls(cur_tick, ctx.width, min_periods, batch.num_rows());
        out.push(append_i64_column(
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

#[derive(Clone, Copy)]
struct UniqueState {
    sorted: [u64; MAX_RANK_WINDOW],
    ring: [u64; MAX_RANK_WINDOW],
    head: usize,
    count: usize,
    distinct: u64,
}

#[inline]
fn canonical_f64_key(value: f64) -> u64 {
    if value == 0.0 { 0 } else { value.to_bits() }
}

impl UniqueState {
    const fn new() -> Self {
        Self {
            sorted: [0; MAX_RANK_WINDOW],
            ring: [0; MAX_RANK_WINDOW],
            head: 0,
            count: 0,
            distinct: 0,
        }
    }

    fn reset(&mut self) {
        self.head = 0;
        self.count = 0;
        self.distinct = 0;
    }

    #[inline]
    fn push_growing(&mut self, key: u64) -> u64 {
        self.ring[self.count] = key;
        let pos = self.sorted[..self.count].partition_point(|&x| x < key);
        if pos >= self.count || self.sorted[pos] != key {
            self.distinct += 1;
        }
        self.sorted.copy_within(pos..self.count, pos + 1);
        self.sorted[pos] = key;
        self.count += 1;
        self.distinct
    }

    #[inline]
    fn push_full(&mut self, key: u64, window: usize) -> u64 {
        let leaving = self.ring[self.head];
        self.ring[self.head] = key;
        self.head = (self.head + 1) % window;
        if leaving == key {
            return self.distinct;
        }
        let active = &self.sorted[..window];
        let removed = active.partition_point(|&x| x < leaving);
        if !has_adjacent_copy(active, removed, leaving) {
            self.distinct -= 1;
        }
        let mut ins = active.partition_point(|&x| x < key);
        if ins >= window || active[ins] != key {
            self.distinct += 1;
        }
        if removed < ins {
            self.sorted.copy_within(removed + 1..ins, removed);
            ins -= 1;
        } else {
            self.sorted.copy_within(ins..removed, ins + 1);
        }
        self.sorted[ins] = key;
        self.distinct
    }

    #[inline]
    fn push(&mut self, value: f64, window: usize) -> u64 {
        let key = canonical_f64_key(value);
        if self.count < window {
            self.push_growing(key)
        } else {
            self.push_full(key, window)
        }
    }
}

#[inline]
fn has_adjacent_copy(active: &[u64], idx: usize, key: u64) -> bool {
    (idx > 0 && active[idx - 1] == key) || (idx + 1 < active.len() && active[idx + 1] == key)
}

fn prime_unique_strip(
    ctx: ExtraChunkCtx<'_>,
    tail: &[(usize, Range<usize>)],
    j0: usize,
    window: usize,
    states: &mut [UniqueState],
) {
    let sw = states.len();
    for (b_idx, range) in tail {
        let vals = batch_values(&ctx.batches[*b_idx], ctx.input_index);
        for local in range.clone() {
            let slice = &vals[local * ctx.width + j0..][..sw];
            for (st, &v) in states.iter_mut().zip(slice) {
                let _ = st.push(v, window);
            }
        }
    }
}

fn eval_unique_batch(
    vals: &[f64],
    out: &mut [u64],
    width: usize,
    j0: usize,
    window: usize,
    states: &mut [UniqueState],
) {
    let sw = states.len();
    let full_ticks = vals.len() / width;
    for local in 0..full_ticks {
        let off = local * width + j0;
        let src = &vals[off..off + sw];
        let dst = &mut out[off..off + sw];
        for ((st, &v), slot) in states.iter_mut().zip(src).zip(dst) {
            *slot = st.push(v, window);
        }
    }
    let rem = vals.len() % width;
    let take = rem.saturating_sub(j0).min(sw);
    if take > 0 {
        let off = full_ticks * width + j0;
        let src = &vals[off..off + take];
        let dst = &mut out[off..off + take];
        for ((st, &v), slot) in states[..take].iter_mut().zip(src).zip(dst) {
            *slot = st.push(v, window);
        }
    }
}

fn run_unique_chunk(
    ctx: ExtraChunkCtx<'_>,
    range: Range<usize>,
    base_tick: usize,
    window: usize,
    min_periods: usize,
) -> Result<Vec<RecordBatch>> {
    let need = (window - 1).min(base_tick);
    let tail = collect_tail_slices(ctx.batches, range.start, ctx.width, need);
    let mut outs: Vec<Vec<u64>> = range
        .clone()
        .map(|i| vec![0_u64; ctx.batches[i].num_rows()])
        .collect();
    let mut states = [UniqueState::new(); STRIP];
    for j0 in (0..ctx.width).step_by(STRIP) {
        let sw = STRIP.min(ctx.width - j0);
        for st in &mut states[..sw] {
            st.reset();
        }
        prime_unique_strip(ctx, &tail, j0, window, &mut states[..sw]);
        for (local_idx, b_idx) in range.clone().enumerate() {
            let vals = batch_values(&ctx.batches[b_idx], ctx.input_index);
            eval_unique_batch(
                vals,
                &mut outs[local_idx],
                ctx.width,
                j0,
                window,
                &mut states[..sw],
            );
        }
    }
    let mut out = Vec::with_capacity(range.len());
    let mut cur_tick = base_tick;
    for (b_idx, vals) in range.zip(outs) {
        let batch = &ctx.batches[b_idx];
        let nulls = build_nulls(cur_tick, ctx.width, min_periods, batch.num_rows());
        out.push(append_u64_column(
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

fn run_extra_chunk(
    ctx: ExtraChunkCtx<'_>,
    range: Range<usize>,
    base_tick: usize,
) -> Result<Vec<RecordBatch>> {
    match ctx.op {
        ExtraChunkOp::Decay {
            window,
            min_periods,
        } => run_decay_chunk(ctx, range, base_tick, window, min_periods),
        ExtraChunkOp::Lag { periods } => {
            run_lag_or_delta_chunk(ctx, range, base_tick, periods, false)
        }
        ExtraChunkOp::Delta { periods } => {
            run_lag_or_delta_chunk(ctx, range, base_tick, periods, true)
        }
        ExtraChunkOp::Count {
            window,
            min_periods,
        } => run_count_chunk(ctx, range, base_tick, window, min_periods),
        ExtraChunkOp::SignedSum {
            window,
            min_periods,
        } => run_signed_sum_chunk(ctx, range, base_tick, window, min_periods),
        ExtraChunkOp::UniqueCount {
            window,
            min_periods,
        } => run_unique_chunk(ctx, range, base_tick, window, min_periods),
    }
}

pub(super) fn execute_extra_chunk_parallel(
    ctx: ExtraChunkCtx<'_>,
    workers: usize,
) -> Result<Vec<RecordBatch>> {
    let lanes = mean_parallel_lanes(ctx.batches, workers);
    if lanes <= 1 {
        return run_extra_chunk(ctx, 0..ctx.batches.len(), 0);
    }
    let offsets = tick_offsets(ctx.batches, ctx.width);
    let ranges = split_ranges(ctx.batches.len(), lanes);
    let parts = std::thread::scope(|scope| {
        let handles = ranges
            .into_iter()
            .map(|range| {
                let base_tick = offsets[range.start];
                scope.spawn(move || run_extra_chunk(ctx, range, base_tick))
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| {
                handle.join().unwrap_or_else(|_| {
                    Err(super::super::internal_error(
                        "batch periodic extra chunk lane panicked",
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()
    })?;
    Ok(parts.into_iter().flatten().collect())
}
