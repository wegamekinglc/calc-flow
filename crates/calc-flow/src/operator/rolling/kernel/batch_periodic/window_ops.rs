//! Chunk-parallel, tail-primed periodic batch kernels for bounded rolling
//! extrema (`min`, `max`), arg-extrema (`argmax`, `argmin`), and order-rank
//! (`rank`, `quantile`) operators.

use std::{cmp::Ordering, collections::VecDeque, ops::Range};

use datafusion::arrow::{array::ArrayRef, record_batch::RecordBatch};

use super::{
    batch_values, build_nulls, make_f64_array, make_u64_array, mean_parallel_lanes, split_ranges,
    tick_offsets,
};
use crate::Result;

const STRIP: usize = 8;
pub(super) const MAX_RANK_WINDOW: usize = 64;

#[derive(Clone, Copy, Debug)]
pub(super) enum WindowOp {
    Extrema {
        window: usize,
        min_periods: usize,
        descending: bool,
    },
    ArgExtrema {
        window: usize,
        min_periods: usize,
        descending: bool,
    },
    Rank {
        window: usize,
        min_periods: usize,
        quantile: bool,
    },
}

impl WindowOp {
    const fn window(self) -> usize {
        match self {
            Self::Extrema { window, .. }
            | Self::ArgExtrema { window, .. }
            | Self::Rank { window, .. } => window,
        }
    }

    const fn effective_min_periods(self) -> usize {
        match self {
            Self::Extrema { min_periods, .. } | Self::ArgExtrema { min_periods, .. } => min_periods,
            Self::Rank {
                min_periods,
                quantile,
                ..
            } => {
                if quantile && min_periods < 2 {
                    2
                } else {
                    min_periods
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct WindowRunCtx<'a> {
    pub(super) batches: &'a [RecordBatch],
    pub(super) input_index: usize,
    pub(super) width: usize,
    pub(super) op: WindowOp,
}

pub(super) fn collect_tail_slices(
    batches: &[RecordBatch],
    start_batch: usize,
    width: usize,
    need: usize,
) -> Vec<(usize, Range<usize>)> {
    let mut slices = Vec::new();
    let mut remaining = need;
    for b_idx in (0..start_batch).rev() {
        if remaining == 0 {
            break;
        }
        let full = batches[b_idx].num_rows() / width;
        let take = full.min(remaining);
        slices.push((b_idx, (full - take)..full));
        remaining -= take;
    }
    slices.reverse();
    slices
}

#[inline]
fn extrema_dominated(back: f64, incoming: f64, descending: bool) -> bool {
    let ord = back.total_cmp(&incoming);
    if descending {
        ord != Ordering::Greater
    } else {
        ord != Ordering::Less
    }
}

#[inline]
fn arg_dominated(back: f64, incoming: f64, descending: bool) -> bool {
    if descending {
        back < incoming
    } else {
        back > incoming
    }
}

pub(crate) struct MonoDeque {
    buf: VecDeque<(usize, f64)>,
}

impl MonoDeque {
    pub(crate) fn new(window: usize) -> Self {
        Self {
            buf: VecDeque::with_capacity(window),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.buf.clear();
    }

    #[inline]
    fn expire(&mut self, tick: usize, window: usize) {
        if self
            .buf
            .front()
            .is_some_and(|&(pos, _)| pos + window <= tick)
        {
            self.buf.pop_front();
        }
    }

    #[inline]
    pub(crate) fn push_extrema(
        &mut self,
        tick: usize,
        value: f64,
        window: usize,
        descending: bool,
    ) -> f64 {
        self.expire(tick, window);
        while self
            .buf
            .back()
            .is_some_and(|&(_, prev)| extrema_dominated(prev, value, descending))
        {
            self.buf.pop_back();
        }
        self.buf.push_back((tick, value));
        self.buf.front().expect("non-empty monotonic deque").1
    }

    #[inline]
    fn push_arg(&mut self, tick: usize, value: f64, window: usize, descending: bool) -> u64 {
        self.expire(tick, window);
        while self
            .buf
            .back()
            .is_some_and(|&(_, prev)| arg_dominated(prev, value, descending))
        {
            self.buf.pop_back();
        }
        self.buf.push_back((tick, value));
        let front_tick = self.buf.front().expect("non-empty monotonic deque").0;
        u64::try_from(tick - front_tick).expect("tick age fits u64")
    }

    /// Monotonic arg-extremum matching `SqlExtremumAgeAccumulator`: strictly
    /// greater/less under `f64::total_cmp` (oldest tie wins, `+0.0 > -0.0`).
    #[allow(
        clippy::cast_precision_loss,
        reason = "SQL argmax age returns Float64 matching SqlExtremumAgeAccumulator"
    )]
    #[inline]
    pub(crate) fn push_arg_total_cmp(
        &mut self,
        tick: usize,
        value: f64,
        window: usize,
        maximum: bool,
    ) -> f64 {
        self.expire(tick, window);
        while self.buf.back().is_some_and(|&(_, prev)| {
            let ord = value.total_cmp(&prev);
            if maximum {
                ord == Ordering::Greater
            } else {
                ord == Ordering::Less
            }
        }) {
            self.buf.pop_back();
        }
        self.buf.push_back((tick, value));
        let front_tick = self.buf.front().expect("non-empty monotonic deque").0;
        (tick - front_tick) as f64
    }
}

#[derive(Clone, Copy)]
struct RankState {
    sorted: [f64; MAX_RANK_WINDOW],
    ring: [f64; MAX_RANK_WINDOW],
    head: usize,
    count: usize,
}

impl RankState {
    const fn new() -> Self {
        Self {
            sorted: [0.0; MAX_RANK_WINDOW],
            ring: [0.0; MAX_RANK_WINDOW],
            head: 0,
            count: 0,
        }
    }

    fn reset(&mut self) {
        self.head = 0;
        self.count = 0;
    }

    #[inline]
    fn push(&mut self, value: f64, window: usize) -> (u32, usize) {
        let old = if self.count == window {
            let leaving = self.ring[self.head];
            self.ring[self.head] = value;
            self.head = (self.head + 1) % window;
            Some(leaving)
        } else {
            self.ring[self.count] = value;
            None
        };
        let rank = rank_insert(&mut self.sorted, self.count, old, value);
        self.count = (self.count + 1).min(window);
        (rank, self.count)
    }
}

#[inline]
fn rank_insert(
    sorted: &mut [f64; MAX_RANK_WINDOW],
    count: usize,
    old: Option<f64>,
    val: f64,
) -> u32 {
    let active = &sorted[..count];
    let removed = old.map_or(count, |leaving| active.partition_point(|&x| x < leaving));
    let mut rank = active.partition_point(|&x| x < val);
    if removed < rank {
        sorted.copy_within(removed + 1..rank, removed);
        rank -= 1;
    } else {
        sorted.copy_within(rank..removed, rank + 1);
    }
    sorted[rank] = val;
    u32::try_from(rank).expect("short rank window")
}

fn prime_extrema_strip(
    ctx: WindowRunCtx<'_>,
    tail: &[(usize, Range<usize>)],
    start_tick: usize,
    j0: usize,
    deques: &mut [MonoDeque],
    mode: (bool, bool),
) {
    let (descending, is_arg) = mode;
    let sw = deques.len();
    let window = ctx.op.window();
    let mut tick = start_tick;
    for (b_idx, range) in tail {
        let vals = batch_values(&ctx.batches[*b_idx], ctx.input_index);
        for local in range.clone() {
            let slice = &vals[local * ctx.width + j0..][..sw];
            for (dq, &v) in deques.iter_mut().zip(slice) {
                if is_arg {
                    let _ = dq.push_arg(tick, v, window, descending);
                } else {
                    let _ = dq.push_extrema(tick, v, window, descending);
                }
            }
            tick += 1;
        }
    }
}

#[derive(Clone, Copy)]
struct ExtremaBatchSpec {
    width: usize,
    j0: usize,
    base_tick: usize,
    window: usize,
    descending: bool,
}

fn eval_extrema_batch(
    vals: &[f64],
    out: &mut [f64],
    spec: ExtremaBatchSpec,
    deques: &mut [MonoDeque],
) -> usize {
    let sw = deques.len();
    let full_ticks = vals.len() / spec.width;
    for local in 0..full_ticks {
        let tick = spec.base_tick + local;
        let off = local * spec.width + spec.j0;
        let src = &vals[off..off + sw];
        let dst = &mut out[off..off + sw];
        for ((dq, &v), slot) in deques.iter_mut().zip(src).zip(dst) {
            *slot = dq.push_extrema(tick, v, spec.window, spec.descending);
        }
    }
    let rem = vals.len() % spec.width;
    let take = rem.saturating_sub(spec.j0).min(sw);
    if take > 0 {
        let off = full_ticks * spec.width + spec.j0;
        let tick = spec.base_tick + full_ticks;
        let src = &vals[off..off + take];
        let dst = &mut out[off..off + take];
        for ((dq, &v), slot) in deques[..take].iter_mut().zip(src).zip(dst) {
            *slot = dq.push_extrema(tick, v, spec.window, spec.descending);
        }
    }
    spec.base_tick + full_ticks
}

fn run_extrema_chunk(
    ctx: WindowRunCtx<'_>,
    range: Range<usize>,
    base_tick: usize,
    window: usize,
    descending: bool,
) -> Vec<ArrayRef> {
    let need = (window - 1).min(base_tick);
    let tail = collect_tail_slices(ctx.batches, range.start, ctx.width, need);
    let mut outs: Vec<Vec<f64>> = range
        .clone()
        .map(|i| vec![0.0; ctx.batches[i].num_rows()])
        .collect();
    let mut deques: Vec<MonoDeque> = (0..STRIP).map(|_| MonoDeque::new(window)).collect();
    for j0 in (0..ctx.width).step_by(STRIP) {
        let sw = STRIP.min(ctx.width - j0);
        for dq in &mut deques[..sw] {
            dq.clear();
        }
        prime_extrema_strip(
            ctx,
            &tail,
            base_tick - need,
            j0,
            &mut deques[..sw],
            (descending, false),
        );
        let mut cur_tick = base_tick;
        for (local_idx, b_idx) in range.clone().enumerate() {
            let vals = batch_values(&ctx.batches[b_idx], ctx.input_index);
            let spec = ExtremaBatchSpec {
                width: ctx.width,
                j0,
                base_tick: cur_tick,
                window,
                descending,
            };
            cur_tick = eval_extrema_batch(vals, &mut outs[local_idx], spec, &mut deques[..sw]);
        }
    }
    finish_f64_chunk(ctx, range, base_tick, outs)
}

fn eval_arg_batch(
    vals: &[f64],
    out: &mut [u64],
    spec: ExtremaBatchSpec,
    deques: &mut [MonoDeque],
) -> usize {
    let sw = deques.len();
    let full_ticks = vals.len() / spec.width;
    for local in 0..full_ticks {
        let tick = spec.base_tick + local;
        let off = local * spec.width + spec.j0;
        let src = &vals[off..off + sw];
        let dst = &mut out[off..off + sw];
        for ((dq, &v), slot) in deques.iter_mut().zip(src).zip(dst) {
            *slot = dq.push_arg(tick, v, spec.window, spec.descending);
        }
    }
    let rem = vals.len() % spec.width;
    let take = rem.saturating_sub(spec.j0).min(sw);
    if take > 0 {
        let off = full_ticks * spec.width + spec.j0;
        let tick = spec.base_tick + full_ticks;
        let src = &vals[off..off + take];
        let dst = &mut out[off..off + take];
        for ((dq, &v), slot) in deques[..take].iter_mut().zip(src).zip(dst) {
            *slot = dq.push_arg(tick, v, spec.window, spec.descending);
        }
    }
    spec.base_tick + full_ticks
}

fn run_arg_chunk(
    ctx: WindowRunCtx<'_>,
    range: Range<usize>,
    base_tick: usize,
    window: usize,
    descending: bool,
) -> Vec<ArrayRef> {
    let need = (window - 1).min(base_tick);
    let tail = collect_tail_slices(ctx.batches, range.start, ctx.width, need);
    let mut outs: Vec<Vec<u64>> = range
        .clone()
        .map(|i| vec![0_u64; ctx.batches[i].num_rows()])
        .collect();
    let mut deques: Vec<MonoDeque> = (0..STRIP).map(|_| MonoDeque::new(window)).collect();
    for j0 in (0..ctx.width).step_by(STRIP) {
        let sw = STRIP.min(ctx.width - j0);
        for dq in &mut deques[..sw] {
            dq.clear();
        }
        prime_extrema_strip(
            ctx,
            &tail,
            base_tick - need,
            j0,
            &mut deques[..sw],
            (descending, true),
        );
        let mut cur_tick = base_tick;
        for (local_idx, b_idx) in range.clone().enumerate() {
            let vals = batch_values(&ctx.batches[b_idx], ctx.input_index);
            let spec = ExtremaBatchSpec {
                width: ctx.width,
                j0,
                base_tick: cur_tick,
                window,
                descending,
            };
            cur_tick = eval_arg_batch(vals, &mut outs[local_idx], spec, &mut deques[..sw]);
        }
    }
    finish_u64_chunk(ctx, range, base_tick, outs)
}

fn prime_rank_strip(
    ctx: WindowRunCtx<'_>,
    tail: &[(usize, Range<usize>)],
    j0: usize,
    window: usize,
    states: &mut [RankState],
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

fn eval_rank_u64_batch(
    vals: &[f64],
    out: &mut [u64],
    width: usize,
    j0: usize,
    window: usize,
    states: &mut [RankState],
) {
    let sw = states.len();
    let full_ticks = vals.len() / width;
    for local in 0..full_ticks {
        let off = local * width + j0;
        let src = &vals[off..off + sw];
        let dst = &mut out[off..off + sw];
        for ((st, &v), slot) in states.iter_mut().zip(src).zip(dst) {
            let (rank, _) = st.push(v, window);
            *slot = u64::from(rank);
        }
    }
    let rem = vals.len() % width;
    let take = rem.saturating_sub(j0).min(sw);
    if take > 0 {
        let off = full_ticks * width + j0;
        let src = &vals[off..off + take];
        let dst = &mut out[off..off + take];
        for ((st, &v), slot) in states[..take].iter_mut().zip(src).zip(dst) {
            let (rank, _) = st.push(v, window);
            *slot = u64::from(rank);
        }
    }
}

#[inline]
fn quantile_value(rank: u32, count: usize) -> f64 {
    if count > 1 {
        f64::from(rank) / f64::from(u32::try_from(count - 1).expect("short rank window"))
    } else {
        0.0
    }
}

fn eval_quantile_f64_batch(
    vals: &[f64],
    out: &mut [f64],
    width: usize,
    j0: usize,
    window: usize,
    states: &mut [RankState],
) {
    let sw = states.len();
    let full_ticks = vals.len() / width;
    for local in 0..full_ticks {
        let off = local * width + j0;
        let src = &vals[off..off + sw];
        let dst = &mut out[off..off + sw];
        for ((st, &v), slot) in states.iter_mut().zip(src).zip(dst) {
            let (rank, count) = st.push(v, window);
            *slot = quantile_value(rank, count);
        }
    }
    let rem = vals.len() % width;
    let take = rem.saturating_sub(j0).min(sw);
    if take > 0 {
        let off = full_ticks * width + j0;
        let src = &vals[off..off + take];
        let dst = &mut out[off..off + take];
        for ((st, &v), slot) in states[..take].iter_mut().zip(src).zip(dst) {
            let (rank, count) = st.push(v, window);
            *slot = quantile_value(rank, count);
        }
    }
}

fn run_rank_u64_chunk(
    ctx: WindowRunCtx<'_>,
    range: Range<usize>,
    base_tick: usize,
    window: usize,
) -> Vec<ArrayRef> {
    let need = (window - 1).min(base_tick);
    let tail = collect_tail_slices(ctx.batches, range.start, ctx.width, need);
    let mut outs: Vec<Vec<u64>> = range
        .clone()
        .map(|i| vec![0_u64; ctx.batches[i].num_rows()])
        .collect();
    let mut states = [RankState::new(); STRIP];
    for j0 in (0..ctx.width).step_by(STRIP) {
        let sw = STRIP.min(ctx.width - j0);
        for st in &mut states[..sw] {
            st.reset();
        }
        prime_rank_strip(ctx, &tail, j0, window, &mut states[..sw]);
        for (local_idx, b_idx) in range.clone().enumerate() {
            let vals = batch_values(&ctx.batches[b_idx], ctx.input_index);
            eval_rank_u64_batch(
                vals,
                &mut outs[local_idx],
                ctx.width,
                j0,
                window,
                &mut states[..sw],
            );
        }
    }
    finish_u64_chunk(ctx, range, base_tick, outs)
}

fn run_quantile_f64_chunk(
    ctx: WindowRunCtx<'_>,
    range: Range<usize>,
    base_tick: usize,
    window: usize,
) -> Vec<ArrayRef> {
    let need = (window - 1).min(base_tick);
    let tail = collect_tail_slices(ctx.batches, range.start, ctx.width, need);
    let mut outs: Vec<Vec<f64>> = range
        .clone()
        .map(|i| vec![0.0; ctx.batches[i].num_rows()])
        .collect();
    let mut states = [RankState::new(); STRIP];
    for j0 in (0..ctx.width).step_by(STRIP) {
        let sw = STRIP.min(ctx.width - j0);
        for st in &mut states[..sw] {
            st.reset();
        }
        prime_rank_strip(ctx, &tail, j0, window, &mut states[..sw]);
        for (local_idx, b_idx) in range.clone().enumerate() {
            let vals = batch_values(&ctx.batches[b_idx], ctx.input_index);
            eval_quantile_f64_batch(
                vals,
                &mut outs[local_idx],
                ctx.width,
                j0,
                window,
                &mut states[..sw],
            );
        }
    }
    finish_f64_chunk(ctx, range, base_tick, outs)
}

fn finish_f64_chunk(
    ctx: WindowRunCtx<'_>,
    range: Range<usize>,
    base_tick: usize,
    outs: Vec<Vec<f64>>,
) -> Vec<ArrayRef> {
    let mut out = Vec::with_capacity(range.len());
    let mut cur_tick = base_tick;
    let min_periods = ctx.op.effective_min_periods();
    for (b_idx, vals) in range.zip(outs) {
        let batch = &ctx.batches[b_idx];
        let nulls = build_nulls(cur_tick, ctx.width, min_periods, batch.num_rows());
        out.push(make_f64_array(vals, nulls));
        cur_tick += batch.num_rows() / ctx.width;
    }
    out
}

fn finish_u64_chunk(
    ctx: WindowRunCtx<'_>,
    range: Range<usize>,
    base_tick: usize,
    outs: Vec<Vec<u64>>,
) -> Vec<ArrayRef> {
    let mut out = Vec::with_capacity(range.len());
    let mut cur_tick = base_tick;
    let min_periods = ctx.op.effective_min_periods();
    for (b_idx, vals) in range.zip(outs) {
        let batch = &ctx.batches[b_idx];
        let nulls = build_nulls(cur_tick, ctx.width, min_periods, batch.num_rows());
        out.push(make_u64_array(vals, nulls));
        cur_tick += batch.num_rows() / ctx.width;
    }
    out
}

fn run_window_chunk(ctx: WindowRunCtx<'_>, range: Range<usize>, base_tick: usize) -> Vec<ArrayRef> {
    match ctx.op {
        WindowOp::Extrema {
            window, descending, ..
        } => run_extrema_chunk(ctx, range, base_tick, window, descending),
        WindowOp::ArgExtrema {
            window, descending, ..
        } => run_arg_chunk(ctx, range, base_tick, window, descending),
        WindowOp::Rank {
            window,
            quantile: false,
            ..
        } => run_rank_u64_chunk(ctx, range, base_tick, window),
        WindowOp::Rank {
            window,
            quantile: true,
            ..
        } => run_quantile_f64_chunk(ctx, range, base_tick, window),
    }
}

pub(super) fn execute_window_parallel(
    ctx: WindowRunCtx<'_>,
    workers: usize,
) -> Result<Vec<ArrayRef>> {
    let lanes = mean_parallel_lanes(ctx.batches, workers);
    if lanes <= 1 {
        return Ok(run_window_chunk(ctx, 0..ctx.batches.len(), 0));
    }
    let offsets = tick_offsets(ctx.batches, ctx.width);
    let ranges = split_ranges(ctx.batches.len(), lanes);
    let parts = std::thread::scope(|scope| {
        let handles = ranges
            .into_iter()
            .map(|range| {
                let base_tick = offsets[range.start];
                scope.spawn(move || run_window_chunk(ctx, range, base_tick))
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| {
                handle.join().map_err(|_| {
                    super::super::internal_error("batch periodic window lane panicked")
                })
            })
            .collect::<Result<Vec<_>>>()
    })?;
    Ok(parts.into_iter().flatten().collect())
}
