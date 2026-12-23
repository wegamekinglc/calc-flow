//! Chunk-parallel, cadence-anchored compensated rolling kernels for arbitrary
//! finite `Float64` inputs (`mean`, `sum`, and dual-mean `difference`).
//!
//! Matches [`crate::accumulate::NumericAccumulator`] bit-for-bit by anchoring
//! each worker chunk at the latest cadence rebuild boundary `k * max(W, 64)`.

use std::ops::Range;

use datafusion::arrow::{datatypes::SchemaRef, record_batch::RecordBatch};

use super::{
    BatchOp, PeriodicOpPlan, append_column, batch_values, build_nulls, leave_row,
    mean_parallel_lanes, split_ranges, tick_offsets, window_ops::collect_tail_slices,
};
use crate::{Result, accumulate::two_sum};

#[inline]
fn clean_zero(value: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value }
}

#[inline]
fn add_row(vals: &mut [f64], errs: &mut [f64], enter: &[f64]) {
    for ((v, e), &x) in vals.iter_mut().zip(errs.iter_mut()).zip(enter) {
        let (s, err) = two_sum(*v, x);
        *v = s;
        *e += err;
    }
}

#[inline]
fn pair_row(vals: &mut [f64], errs: &mut [f64], enter: &[f64], leave: &[f64]) {
    for (((v, e), &x), &old) in vals.iter_mut().zip(errs.iter_mut()).zip(enter).zip(leave) {
        let (delta, d_err) = two_sum(x, -old);
        let (s, s_err) = two_sum(*v, delta);
        *v = s;
        *e += d_err + s_err;
    }
}

#[derive(Clone, Copy)]
struct SliceView<'a> {
    values: &'a [f64],
    tail: &'a [f64],
    tail_ticks: usize,
    width: usize,
}

fn history_row(view: SliceView<'_>, local: usize, back: usize) -> &[f64] {
    if local >= back {
        let base = (local - back) * view.width;
        &view.values[base..base + view.width]
    } else {
        let row = view.tail_ticks - (back - local);
        &view.tail[row * view.width..(row + 1) * view.width]
    }
}

struct CompSide {
    window: usize,
    cadence: usize,
    vals: Vec<f64>,
    errs: Vec<f64>,
    since_rebuild: usize,
}

impl CompSide {
    fn new(width: usize, window: usize) -> Self {
        Self {
            window,
            cadence: window.max(64),
            vals: vec![0.0; width],
            errs: vec![0.0; width],
            since_rebuild: 0,
        }
    }

    fn start_tick_for(&self, base_tick: usize) -> usize {
        if self.window <= 1 {
            return base_tick;
        }
        let anchor = (base_tick / self.cadence) * self.cadence;
        anchor.saturating_sub(self.window)
    }

    fn prime(&mut self, buf: &[f64], buf_start: usize, base_tick: usize, width: usize) {
        if self.window <= 1 || base_tick == 0 {
            return;
        }
        let anchor = (base_tick / self.cadence) * self.cadence;
        if anchor == 0 {
            self.prime_from_zero(buf, base_tick, width);
        } else {
            self.prime_from_anchor(buf, buf_start, anchor, base_tick, width);
        }
    }

    fn prime_from_zero(&mut self, buf: &[f64], base_tick: usize, width: usize) {
        for tick in 0..base_tick {
            let enter = &buf[tick * width..(tick + 1) * width];
            if tick < self.window {
                add_row(&mut self.vals, &mut self.errs, enter);
            } else {
                let leave = &buf[(tick - self.window) * width..(tick - self.window + 1) * width];
                pair_row(&mut self.vals, &mut self.errs, enter, leave);
            }
            self.since_rebuild += 1;
        }
    }

    fn prime_from_anchor(
        &mut self,
        buf: &[f64],
        buf_start: usize,
        anchor: usize,
        base_tick: usize,
        width: usize,
    ) {
        let seed_start = anchor - self.window;
        for tick in seed_start..anchor {
            let off = (tick - buf_start) * width;
            add_row(&mut self.vals, &mut self.errs, &buf[off..off + width]);
        }
        self.since_rebuild = 0;
        for tick in anchor..base_tick {
            let e_off = (tick - buf_start) * width;
            let l_off = (tick - self.window - buf_start) * width;
            pair_row(
                &mut self.vals,
                &mut self.errs,
                &buf[e_off..e_off + width],
                &buf[l_off..l_off + width],
            );
            self.since_rebuild += 1;
        }
    }

    fn rebuild_slice(&mut self, view: SliceView<'_>, local: usize, count: usize, lanes: usize) {
        self.vals[..lanes].fill(0.0);
        self.errs[..lanes].fill(0.0);
        for back in (0..count).rev() {
            let row = history_row(view, local, back);
            add_row(
                &mut self.vals[..lanes],
                &mut self.errs[..lanes],
                &row[..lanes],
            );
        }
        self.since_rebuild = 0;
    }

    fn step_general(&mut self, view: SliceView<'_>, local: usize, global: usize, lanes: usize) {
        if self.window == 1 {
            let enter = &view.values[local * view.width..local * view.width + lanes];
            for (j, &x) in enter.iter().enumerate() {
                self.vals[j] = clean_zero(x);
                self.errs[j] = 0.0;
            }
            return;
        }
        if self.since_rebuild + 1 == self.cadence {
            let count = (global + 1).min(self.window);
            self.rebuild_slice(view, local, count, lanes);
            return;
        }
        self.since_rebuild += 1;
        let enter = &view.values[local * view.width..local * view.width + lanes];
        match leave_row(
            view.values,
            view.tail,
            view.tail_ticks,
            view.width,
            local,
            global,
            self.window,
        ) {
            Some(leave) => pair_row(
                &mut self.vals[..lanes],
                &mut self.errs[..lanes],
                enter,
                &leave[..lanes],
            ),
            None => add_row(&mut self.vals[..lanes], &mut self.errs[..lanes], enter),
        }
    }
}

struct CompMeanState {
    width: usize,
    op: BatchOp,
    side_a: CompSide,
    side_b: Option<CompSide>,
    tail: Vec<f64>,
    tail_ticks: usize,
    ticks_seen: usize,
}

fn load_prime_buf(
    batches: &[RecordBatch],
    input_index: usize,
    start_batch: usize,
    width: usize,
    need: usize,
) -> Vec<f64> {
    let mut buf = vec![0.0_f64; need.saturating_mul(width)];
    if need == 0 {
        return buf;
    }
    let slices = collect_tail_slices(batches, start_batch, width, need);
    let mut dst = 0;
    for (b_idx, range) in slices {
        let vals = batch_values(&batches[b_idx], input_index);
        let len = range.len() * width;
        buf[dst * width..dst * width + len]
            .copy_from_slice(&vals[range.start * width..range.start * width + len]);
        dst += range.len();
    }
    buf
}

fn make_sides(width: usize, op: BatchOp) -> (CompSide, Option<CompSide>) {
    match op {
        BatchOp::SingleMean { window, .. } | BatchOp::SingleSum { window, .. } => {
            (CompSide::new(width, window), None)
        }
        BatchOp::DualMeanDiff {
            left_w, right_w, ..
        } => (
            CompSide::new(width, left_w),
            Some(CompSide::new(width, right_w)),
        ),
        _ => (CompSide::new(width, 1), None),
    }
}

impl CompMeanState {
    fn primed(
        batches: &[RecordBatch],
        input_index: usize,
        start_batch: usize,
        base_tick: usize,
        width: usize,
        op: BatchOp,
    ) -> Self {
        let (mut side_a, mut side_b) = make_sides(width, op);
        let max_w = op.max_window();
        let mut tail = vec![0.0_f64; max_w.saturating_mul(width)];
        let mut tail_ticks = 0;
        if base_tick > 0 {
            let mut start_tick = side_a.start_tick_for(base_tick);
            if let Some(ref b) = side_b {
                start_tick = start_tick.min(b.start_tick_for(base_tick));
            }
            let keep_start = base_tick.saturating_sub(max_w);
            let buf_start = start_tick.min(keep_start);
            let need = base_tick - buf_start;
            let buf = load_prime_buf(batches, input_index, start_batch, width, need);
            side_a.prime(&buf, buf_start, base_tick, width);
            if let Some(ref mut b) = side_b {
                b.prime(&buf, buf_start, base_tick, width);
            }
            tail_ticks = max_w.min(base_tick);
            let src = (need - tail_ticks) * width;
            tail[..tail_ticks * width].copy_from_slice(&buf[src..src + tail_ticks * width]);
        }
        Self {
            width,
            op,
            side_a,
            side_b,
            tail,
            tail_ticks,
            ticks_seen: base_tick,
        }
    }

    fn eval_batch(&mut self, values: &[f64]) -> Vec<f64> {
        let width = self.width;
        let full_ticks = values.len() / width;
        let rem = values.len() % width;
        let mut out = Vec::with_capacity(values.len());
        match self.op {
            BatchOp::SingleMean { window, .. } => {
                self.eval_single(values, full_ticks, window, true, &mut out);
            }
            BatchOp::SingleSum { window, .. } => {
                self.eval_single(values, full_ticks, window, false, &mut out);
            }
            BatchOp::DualMeanDiff {
                left_w, right_w, ..
            } => {
                self.eval_diff(values, full_ticks, left_w, right_w, &mut out);
            }
            _ => {}
        }
        if rem > 0 {
            self.eval_partial(values, full_ticks, rem, &mut out);
        }
        self.update_tail(values, full_ticks);
        self.ticks_seen += full_ticks;
        out
    }

    fn eval_single(
        &mut self,
        values: &[f64],
        ticks: usize,
        window: usize,
        is_mean: bool,
        out: &mut Vec<f64>,
    ) {
        if window == 1 {
            out.extend(values[..ticks * self.width].iter().map(|&x| clean_zero(x)));
            return;
        }
        let prefix = ticks.min(window);
        for local in 0..prefix {
            self.step_single_general(values, local, window, is_mean, out);
        }
        self.eval_single_steady(values, prefix..ticks, window, is_mean, out);
    }

    #[allow(clippy::cast_precision_loss, reason = "window count to Float64 mean")]
    fn eval_single_steady(
        &mut self,
        values: &[f64],
        range: Range<usize>,
        window: usize,
        is_mean: bool,
        out: &mut Vec<f64>,
    ) {
        let width = self.width;
        let denom = window as f64;
        let view = SliceView {
            values,
            tail: &self.tail,
            tail_ticks: self.tail_ticks,
            width,
        };
        for local in range {
            if self.side_a.since_rebuild + 1 == self.side_a.cadence {
                self.side_a.rebuild_slice(view, local, window, width);
                emit_single(&self.side_a.vals, &self.side_a.errs, denom, is_mean, out);
                continue;
            }
            self.side_a.since_rebuild += 1;
            let enter = &values[local * width..(local + 1) * width];
            let leave = &values[(local - window) * width..(local - window + 1) * width];
            step_single_fast(
                &mut self.side_a.vals,
                &mut self.side_a.errs,
                enter,
                leave,
                denom,
                is_mean,
                out,
            );
        }
    }

    #[allow(clippy::cast_precision_loss, reason = "window count to Float64 mean")]
    fn step_single_general(
        &mut self,
        values: &[f64],
        local: usize,
        window: usize,
        is_mean: bool,
        out: &mut Vec<f64>,
    ) {
        let global = self.ticks_seen + local;
        let view = SliceView {
            values,
            tail: &self.tail,
            tail_ticks: self.tail_ticks,
            width: self.width,
        };
        self.side_a.step_general(view, local, global, self.width);
        let denom = (global + 1).min(window) as f64;
        emit_single(&self.side_a.vals, &self.side_a.errs, denom, is_mean, out);
    }

    fn eval_diff(
        &mut self,
        values: &[f64],
        ticks: usize,
        left_w: usize,
        right_w: usize,
        out: &mut Vec<f64>,
    ) {
        let max_w = left_w.max(right_w);
        let prefix = if left_w == 1 || right_w == 1 {
            ticks
        } else {
            ticks.min(max_w)
        };
        for local in 0..prefix {
            self.step_diff_general(values, local, left_w, right_w, out);
        }
        self.eval_diff_steady(values, prefix..ticks, left_w, right_w, out);
    }

    #[allow(clippy::cast_precision_loss, reason = "window count to Float64 mean")]
    fn eval_diff_steady(
        &mut self,
        values: &[f64],
        range: Range<usize>,
        left_w: usize,
        right_w: usize,
        out: &mut Vec<f64>,
    ) {
        let width = self.width;
        let ld = left_w as f64;
        let rd = right_w as f64;
        for local in range {
            let side_b = self.side_b.as_mut().expect("dual diff has right side");
            let rebuild_a = self.side_a.since_rebuild + 1 == self.side_a.cadence;
            let rebuild_b = side_b.since_rebuild + 1 == side_b.cadence;
            if rebuild_a || rebuild_b {
                self.step_diff_general(values, local, left_w, right_w, out);
                continue;
            }
            self.side_a.since_rebuild += 1;
            side_b.since_rebuild += 1;
            let enter = &values[local * width..(local + 1) * width];
            let ll = &values[(local - left_w) * width..(local - left_w + 1) * width];
            let rl = &values[(local - right_w) * width..(local - right_w + 1) * width];
            step_diff_fast(&mut self.side_a, side_b, (enter, ll, rl), (ld, rd), out);
        }
    }

    #[allow(clippy::cast_precision_loss, reason = "window count to Float64 mean")]
    fn step_diff_general(
        &mut self,
        values: &[f64],
        local: usize,
        left_w: usize,
        right_w: usize,
        out: &mut Vec<f64>,
    ) {
        let global = self.ticks_seen + local;
        let width = self.width;
        let view = SliceView {
            values,
            tail: &self.tail,
            tail_ticks: self.tail_ticks,
            width,
        };
        self.side_a.step_general(view, local, global, width);
        let side_b = self.side_b.as_mut().expect("dual diff has right side");
        side_b.step_general(view, local, global, width);
        let ld = (global + 1).min(left_w) as f64;
        let rd = (global + 1).min(right_w) as f64;
        emit_diff(&self.side_a, side_b, ld, rd, width, out);
    }

    #[allow(clippy::cast_precision_loss, reason = "window count to Float64 mean")]
    fn eval_partial(&mut self, values: &[f64], full_ticks: usize, rem: usize, out: &mut Vec<f64>) {
        let global = self.ticks_seen + full_ticks;
        let view = SliceView {
            values,
            tail: &self.tail,
            tail_ticks: self.tail_ticks,
            width: self.width,
        };
        self.side_a.step_general(view, full_ticks, global, rem);
        match self.op {
            BatchOp::SingleMean { window, .. } => {
                let denom = (global + 1).min(window) as f64;
                emit_single(
                    &self.side_a.vals[..rem],
                    &self.side_a.errs[..rem],
                    denom,
                    true,
                    out,
                );
            }
            BatchOp::SingleSum { .. } => {
                emit_single(
                    &self.side_a.vals[..rem],
                    &self.side_a.errs[..rem],
                    1.0,
                    false,
                    out,
                );
            }
            BatchOp::DualMeanDiff {
                left_w, right_w, ..
            } => {
                let side_b = self.side_b.as_mut().expect("dual diff has right side");
                side_b.step_general(view, full_ticks, global, rem);
                let ld = (global + 1).min(left_w) as f64;
                let rd = (global + 1).min(right_w) as f64;
                emit_diff(&self.side_a, side_b, ld, rd, rem, out);
            }
            _ => {}
        }
    }

    fn update_tail(&mut self, values: &[f64], full_ticks: usize) {
        let max_w = self.op.max_window();
        if max_w == 0 || full_ticks == 0 {
            return;
        }
        let width = self.width;
        if full_ticks >= max_w {
            let src = (full_ticks - max_w) * width;
            self.tail[..max_w * width].copy_from_slice(&values[src..src + max_w * width]);
            self.tail_ticks = max_w;
            return;
        }
        let keep = self.tail_ticks.min(max_w - full_ticks);
        if keep > 0 && self.tail_ticks > keep {
            let shift = (self.tail_ticks - keep) * width;
            self.tail.copy_within(shift..self.tail_ticks * width, 0);
        }
        let dst = keep * width;
        self.tail[dst..dst + full_ticks * width].copy_from_slice(&values[..full_ticks * width]);
        self.tail_ticks = keep + full_ticks;
    }
}

#[inline]
fn emit_single(vals: &[f64], errs: &[f64], denom: f64, is_mean: bool, out: &mut Vec<f64>) {
    if is_mean {
        out.extend(vals.iter().zip(errs).map(|(&v, &e)| (v + e) / denom));
    } else {
        out.extend(vals.iter().zip(errs).map(|(&v, &e)| v + e));
    }
}

#[inline]
fn step_single_fast(
    vals: &mut [f64],
    errs: &mut [f64],
    enter: &[f64],
    leave: &[f64],
    denom: f64,
    is_mean: bool,
    out: &mut Vec<f64>,
) {
    for (((v, e), &x), &old) in vals.iter_mut().zip(errs.iter_mut()).zip(enter).zip(leave) {
        let (delta, d_err) = two_sum(x, -old);
        let (s, s_err) = two_sum(*v, delta);
        let err = *e + (d_err + s_err);
        *v = s;
        *e = err;
        let sum = s + err;
        out.push(if is_mean { sum / denom } else { sum });
    }
}

#[inline]
fn step_diff_fast(
    side_a: &mut CompSide,
    side_b: &mut CompSide,
    rows: (&[f64], &[f64], &[f64]),
    denoms: (f64, f64),
    out: &mut Vec<f64>,
) {
    let (enter, ll, rl) = rows;
    let (ld, rd) = denoms;
    for j in 0..enter.len() {
        let x = enter[j];
        let (dl, dle) = two_sum(x, -ll[j]);
        let (sl, sle) = two_sum(side_a.vals[j], dl);
        let el = side_a.errs[j] + (dle + sle);
        side_a.vals[j] = sl;
        side_a.errs[j] = el;

        let (dr, dre) = two_sum(x, -rl[j]);
        let (sr, sre) = two_sum(side_b.vals[j], dr);
        let er = side_b.errs[j] + (dre + sre);
        side_b.vals[j] = sr;
        side_b.errs[j] = er;
        out.push((sl + el) / ld - (sr + er) / rd);
    }
}

#[inline]
fn emit_diff(
    side_a: &CompSide,
    side_b: &CompSide,
    ld: f64,
    rd: f64,
    lanes: usize,
    out: &mut Vec<f64>,
) {
    for j in 0..lanes {
        let ml = (side_a.vals[j] + side_a.errs[j]) / ld;
        let mr = (side_b.vals[j] + side_b.errs[j]) / rd;
        out.push(ml - mr);
    }
}

fn run_comp_chunk(
    batches: &[RecordBatch],
    range: Range<usize>,
    base_tick: usize,
    width: usize,
    op_plan: PeriodicOpPlan,
    output_schema: &SchemaRef,
    node_id: &str,
) -> Result<Vec<RecordBatch>> {
    let mut state = CompMeanState::primed(
        batches,
        op_plan.input_index,
        range.start,
        base_tick,
        width,
        op_plan.op,
    );
    let mut out = Vec::with_capacity(range.len());
    let mut cur_tick = base_tick;
    let min_periods = op_plan.op.min_periods();
    for b_idx in range {
        let batch = &batches[b_idx];
        let vals = state.eval_batch(batch_values(batch, op_plan.input_index));
        let nulls = build_nulls(cur_tick, width, min_periods, batch.num_rows());
        out.push(append_column(batch, vals, nulls, output_schema, node_id)?);
        cur_tick += batch.num_rows() / width;
    }
    Ok(out)
}

pub(super) fn execute_compensated_mean_parallel(
    batches: &[RecordBatch],
    width: usize,
    op_plan: PeriodicOpPlan,
    output_schema: &SchemaRef,
    node_id: &str,
    workers: usize,
) -> Result<Vec<RecordBatch>> {
    let lanes = mean_parallel_lanes(batches, workers);
    if lanes <= 1 {
        return run_comp_chunk(
            batches,
            0..batches.len(),
            0,
            width,
            op_plan,
            output_schema,
            node_id,
        );
    }
    let offsets = tick_offsets(batches, width);
    let ranges = split_ranges(batches.len(), lanes);
    let parts = std::thread::scope(|scope| {
        let handles = ranges
            .into_iter()
            .map(|range| {
                let base_tick = offsets[range.start];
                scope.spawn(move || {
                    run_comp_chunk(
                        batches,
                        range,
                        base_tick,
                        width,
                        op_plan,
                        output_schema,
                        node_id,
                    )
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| {
                handle.join().unwrap_or_else(|_| {
                    Err(super::super::internal_error(
                        "batch periodic compensated mean lane panicked",
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()
    })?;
    Ok(parts.into_iter().flatten().collect())
}
