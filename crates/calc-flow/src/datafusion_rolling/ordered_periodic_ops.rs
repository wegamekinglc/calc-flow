//! Per-operation state kernels shared by periodic and indexed ordered SQL
//! window plans. Every sliding accumulator matches `DataFusion` 56 update-then-
//! retract order bit-for-bit.

use std::ops::Range;

use datafusion::arrow::{array::Float64Array, record_batch::RecordBatch};

use super::ordered_keys::collect_tail_slices;
use crate::operator::rolling::MonoDeque;

#[derive(Clone, Copy, Debug)]
pub(crate) enum PeriodicOp {
    Cumulative,
    Single {
        window: usize,
        min_periods: usize,
    },
    Diff {
        fast: usize,
        slow: usize,
        min_periods: usize,
    },
    Sum {
        window: usize,
        min_periods: usize,
    },
    Min {
        window: usize,
        min_periods: usize,
    },
    Max {
        window: usize,
        min_periods: usize,
    },
    Stddev {
        window: usize,
        min_periods: usize,
        pop: bool,
    },
}

impl PeriodicOp {
    pub(crate) const fn max_window(self) -> usize {
        match self {
            Self::Cumulative => 0,
            Self::Single { window, .. }
            | Self::Sum { window, .. }
            | Self::Min { window, .. }
            | Self::Max { window, .. }
            | Self::Stddev { window, .. } => window,
            Self::Diff { fast, slow, .. } => {
                if fast > slow {
                    fast
                } else {
                    slow
                }
            }
        }
    }

    pub(crate) const fn effective_min_periods(self) -> usize {
        match self {
            Self::Cumulative => 1,
            Self::Single { min_periods, .. }
            | Self::Diff { min_periods, .. }
            | Self::Sum { min_periods, .. }
            | Self::Min { min_periods, .. }
            | Self::Max { min_periods, .. } => min_periods,
            Self::Stddev {
                window,
                min_periods,
                pop,
            } => {
                if pop {
                    min_periods
                } else if window < 2 {
                    usize::MAX
                } else if min_periods < 2 {
                    2
                } else {
                    min_periods
                }
            }
        }
    }

    pub(crate) const fn needs_exact_sum(self) -> bool {
        matches!(
            self,
            Self::Cumulative | Self::Single { .. } | Self::Diff { .. } | Self::Sum { .. }
        )
    }

    pub(crate) const fn forbids_chunk_parallel(self) -> bool {
        matches!(self, Self::Stddev { .. })
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PeriodicWindowOp {
    pub(crate) value_col: usize,
    pub(crate) op: PeriodicOp,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PeriodicExecMode {
    Serial,
    ChunkParallel,
    EntityLanes,
}

/// Bit-exact `DataFusion` 56 `VarianceAccumulator` + `StddevAccumulator` state.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct StddevState {
    count: u64,
    mean: f64,
    m2: f64,
}

impl StddevState {
    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion VarianceAccumulator converts u64 count to f64"
    )]
    #[inline]
    pub(crate) fn update(&mut self, value: f64) {
        let new_count = self.count + 1;
        let delta1 = value - self.mean;
        let new_mean = delta1 / new_count as f64 + self.mean;
        let delta2 = value - new_mean;
        self.count = new_count;
        self.mean = new_mean;
        self.m2 += delta1 * delta2;
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion VarianceAccumulator converts u64 count to f64"
    )]
    #[inline]
    pub(crate) fn retract(&mut self, value: f64) {
        if self.count <= 1 {
            self.count = 0;
            self.mean = 0.0;
            self.m2 = 0.0;
            return;
        }
        let new_count = self.count - 1;
        let delta1 = self.mean - value;
        let new_mean = delta1 / new_count as f64 + self.mean;
        let delta2 = new_mean - value;
        self.count = new_count;
        self.mean = new_mean;
        self.m2 -= delta1 * delta2;
    }

    /// Runs `DataFusion` 56 `SlidingAggregateWindowExpr` order: update first, then retract.
    #[inline]
    pub(crate) fn step(&mut self, entering: f64, leaving: Option<f64>) {
        self.update(entering);
        if let Some(old) = leaving {
            self.retract(old);
        }
    }

    #[inline]
    pub(crate) fn step_full(&mut self, entering: f64, leaving: f64) {
        self.update(entering);
        self.retract(leaving);
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion VarianceAccumulator converts u64 count to f64"
    )]
    #[inline]
    pub(crate) fn eval(&self, pop: bool) -> Option<f64> {
        match self.count {
            0 => None,
            1 => pop.then_some(0.0),
            c => {
                let denom = if pop { c } else { c - 1 } as f64;
                Some((self.m2 / denom).sqrt())
            }
        }
    }
}

#[inline]
pub(crate) fn advance_sum(sum: f64, entering: f64, leaving: Option<f64>) -> f64 {
    let added = sum + entering;
    match leaving {
        Some(leave) => added - leave,
        None => added,
    }
}

pub(crate) fn batch_values(batch: &RecordBatch, value_col: usize) -> &[f64] {
    batch
        .column(value_col)
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("validated Float64Array")
        .values()
}

pub(crate) struct OpLaneState {
    full_width: usize,
    e_start: usize,
    lane_w: usize,
    op: PeriodicOp,
    sums_a: Vec<f64>,
    sums_b: Vec<f64>,
    deques: Vec<MonoDeque>,
    stddevs: Vec<StddevState>,
    tail: Vec<f64>,
    tail_ticks: usize,
    ticks_seen: usize,
}

impl OpLaneState {
    pub(crate) fn new(op: PeriodicOp, entities: Range<usize>, full_width: usize) -> Self {
        let lane_w = entities.len();
        let max_w = op.max_window();
        let needs_tail = !matches!(
            op,
            PeriodicOp::Cumulative | PeriodicOp::Min { .. } | PeriodicOp::Max { .. }
        );
        let sums_a = if op.needs_exact_sum() {
            vec![0.0; lane_w]
        } else {
            Vec::new()
        };
        let sums_b = if matches!(op, PeriodicOp::Diff { .. }) {
            vec![0.0; lane_w]
        } else {
            Vec::new()
        };
        let deques = match op {
            PeriodicOp::Min { window, .. } | PeriodicOp::Max { window, .. } => {
                (0..lane_w).map(|_| MonoDeque::new(window)).collect()
            }
            _ => Vec::new(),
        };
        let stddevs = if matches!(op, PeriodicOp::Stddev { .. }) {
            vec![StddevState::default(); lane_w]
        } else {
            Vec::new()
        };
        let tail = if needs_tail {
            vec![0.0; max_w.saturating_mul(lane_w)]
        } else {
            Vec::new()
        };
        Self {
            full_width,
            e_start: entities.start,
            lane_w,
            op,
            sums_a,
            sums_b,
            deques,
            stddevs,
            tail,
            tail_ticks: 0,
            ticks_seen: 0,
        }
    }

    pub(crate) fn prime_for_batch(
        &mut self,
        batches: &[RecordBatch],
        value_col: usize,
        start_batch: usize,
        base_tick: usize,
        prefix_sums: Option<&[Vec<f64>]>,
    ) {
        self.ticks_seen = base_tick;
        if base_tick == 0 {
            return;
        }
        match self.op {
            PeriodicOp::Cumulative => {
                if let Some(prefixes) = prefix_sums {
                    self.sums_a.copy_from_slice(&prefixes[start_batch]);
                }
            }
            PeriodicOp::Min { window, .. } => {
                self.prime_deques(batches, value_col, start_batch, base_tick, window, false);
            }
            PeriodicOp::Max { window, .. } => {
                self.prime_deques(batches, value_col, start_batch, base_tick, window, true);
            }
            PeriodicOp::Single { .. } | PeriodicOp::Diff { .. } | PeriodicOp::Sum { .. } => {
                self.prime_window_tail(batches, value_col, start_batch, base_tick);
                self.seed_sums_from_tail();
            }
            PeriodicOp::Stddev { .. } => {}
        }
    }

    fn prime_deques(
        &mut self,
        batches: &[RecordBatch],
        value_col: usize,
        start_batch: usize,
        base_tick: usize,
        window: usize,
        descending: bool,
    ) {
        let need = window.saturating_sub(1).min(base_tick);
        let slices = collect_tail_slices(batches, start_batch, self.full_width, need);
        let mut tick = base_tick - need;
        for (b_idx, tick_range) in slices {
            let values = batch_values(&batches[b_idx], value_col);
            for local in tick_range {
                let row = &values[local * self.full_width + self.e_start..];
                for (j, deque) in self.deques.iter_mut().enumerate() {
                    let _ = deque.push_extrema(tick, row[j], window, descending);
                }
                tick += 1;
            }
        }
    }

    fn prime_window_tail(
        &mut self,
        batches: &[RecordBatch],
        value_col: usize,
        start_batch: usize,
        base_tick: usize,
    ) {
        let need = self.op.max_window().min(base_tick);
        let slices = collect_tail_slices(batches, start_batch, self.full_width, need);
        let mut dst_tick = 0;
        for (b_idx, tick_range) in slices {
            let values = batch_values(&batches[b_idx], value_col);
            for local in tick_range {
                let src = local * self.full_width + self.e_start;
                let dst = dst_tick * self.lane_w;
                self.tail[dst..dst + self.lane_w].copy_from_slice(&values[src..src + self.lane_w]);
                dst_tick += 1;
            }
        }
        self.tail_ticks = dst_tick;
    }

    fn seed_sums_from_tail(&mut self) {
        match self.op {
            PeriodicOp::Single { window, .. } | PeriodicOp::Sum { window, .. } => {
                sum_tail_suffix(
                    &self.tail,
                    self.tail_ticks,
                    self.lane_w,
                    window,
                    &mut self.sums_a,
                );
            }
            PeriodicOp::Diff { fast, slow, .. } => {
                sum_tail_suffix(
                    &self.tail,
                    self.tail_ticks,
                    self.lane_w,
                    fast,
                    &mut self.sums_a,
                );
                sum_tail_suffix(
                    &self.tail,
                    self.tail_ticks,
                    self.lane_w,
                    slow,
                    &mut self.sums_b,
                );
            }
            _ => {}
        }
    }

    /// Evaluates one batch for entities `e_start..e_start + lane_w`.
    /// Outputs `full_ticks * lane_w + rem_in_lane` values.
    pub(crate) fn eval_batch(&mut self, values: &[f64], out: &mut Vec<f64>) {
        let full_ticks = values.len() / self.full_width;
        let rem = values.len() % self.full_width;
        let rem_in_lane = rem.saturating_sub(self.e_start).min(self.lane_w);
        out.clear();
        out.reserve(full_ticks * self.lane_w + rem_in_lane);
        self.eval_full_ticks(values, full_ticks, out);
        if rem_in_lane > 0 {
            self.eval_partial_tail(values, full_ticks, rem_in_lane, out);
        }
        if !self.tail.is_empty() {
            self.update_tail(values, full_ticks);
        }
        self.ticks_seen += full_ticks;
    }

    fn eval_full_ticks(&mut self, values: &[f64], full_ticks: usize, out: &mut Vec<f64>) {
        match self.op {
            PeriodicOp::Cumulative => self.eval_cumulative(values, full_ticks, out),
            PeriodicOp::Single { window, .. } => {
                self.eval_single(values, full_ticks, window, true, out);
            }
            PeriodicOp::Sum { window, .. } => {
                self.eval_single(values, full_ticks, window, false, out);
            }
            PeriodicOp::Diff { fast, slow, .. } => {
                self.eval_diff(values, full_ticks, fast, slow, out);
            }
            PeriodicOp::Min { window, .. } => {
                self.eval_extrema(values, full_ticks, window, false, out);
            }
            PeriodicOp::Max { window, .. } => {
                self.eval_extrema(values, full_ticks, window, true, out);
            }
            PeriodicOp::Stddev { window, pop, .. } => {
                self.eval_stddev(values, full_ticks, window, pop, out);
            }
        }
    }

    #[inline]
    fn row_slice<'a>(&self, values: &'a [f64], local: usize) -> &'a [f64] {
        let start = local * self.full_width + self.e_start;
        &values[start..start + self.lane_w]
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion AVG converts row count to Float64"
    )]
    fn eval_cumulative(&mut self, values: &[f64], ticks: usize, out: &mut Vec<f64>) {
        for local in 0..ticks {
            let denom = (self.ticks_seen + local + 1) as f64;
            let enter = self.row_slice(values, local);
            // Extend by one exact-size tick. Entities are independent within
            // a tick, while each sum still advances in input order.
            out.extend(self.sums_a.iter_mut().zip(enter).map(|(sum, &val)| {
                *sum += val;
                *sum / denom
            }));
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion AVG converts window size to Float64"
    )]
    fn eval_single(
        &mut self,
        values: &[f64],
        ticks: usize,
        window: usize,
        divide: bool,
        out: &mut Vec<f64>,
    ) {
        let prefix = ticks.min(window);
        for local in 0..prefix {
            self.step_single_prefix(values, local, window, divide, out);
        }
        let denom = window as f64;
        if divide {
            for local in prefix..ticks {
                let enter = self.row_slice(values, local);
                let leave = self.row_slice(values, local - window);
                let sums = &mut self.sums_a[..self.lane_w];
                out.extend(sums.iter_mut().zip(enter).zip(leave).map(|((s, &e), &l)| {
                    let sum = (*s + e) - l;
                    *s = sum;
                    sum / denom
                }));
            }
        } else {
            for local in prefix..ticks {
                let enter = self.row_slice(values, local);
                let leave = self.row_slice(values, local - window);
                let sums = &mut self.sums_a[..self.lane_w];
                out.extend(sums.iter_mut().zip(enter).zip(leave).map(|((s, &e), &l)| {
                    let sum = (*s + e) - l;
                    *s = sum;
                    sum
                }));
            }
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion AVG converts count to Float64"
    )]
    fn step_single_prefix(
        &mut self,
        values: &[f64],
        local: usize,
        window: usize,
        divide: bool,
        out: &mut Vec<f64>,
    ) {
        let global = self.ticks_seen + local;
        let enter = self.row_slice(values, local);
        let leave = leave_slice(
            values,
            &self.tail,
            LeaveGeom::from_state(self),
            local,
            window,
        );
        let denom = (global + 1).min(window) as f64;
        for j in 0..self.lane_w {
            let sum = advance_sum(self.sums_a[j], enter[j], leave.map(|s| s[j]));
            self.sums_a[j] = sum;
            out.push(if divide { sum / denom } else { sum });
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion AVG converts window sizes to Float64"
    )]
    fn eval_diff(
        &mut self,
        values: &[f64],
        ticks: usize,
        fast: usize,
        slow: usize,
        out: &mut Vec<f64>,
    ) {
        let prefix = ticks.min(fast.max(slow));
        for local in 0..prefix {
            self.step_diff_prefix(values, local, fast, slow, out);
        }
        let fast_div = fast as f64;
        let slow_div = slow as f64;
        for local in prefix..ticks {
            let enter = self.row_slice(values, local);
            let fl = self.row_slice(values, local - fast);
            let sl = self.row_slice(values, local - slow);
            let fast_sums = &mut self.sums_a[..self.lane_w];
            let slow_sums = &mut self.sums_b[..self.lane_w];
            out.extend(
                fast_sums
                    .iter_mut()
                    .zip(slow_sums.iter_mut())
                    .zip(enter)
                    .zip(fl.iter().zip(sl))
                    .map(|(((fs, ss), &val), (&f_leave, &s_leave))| {
                        let sf = (*fs + val) - f_leave;
                        *fs = sf;
                        let ss_next = (*ss + val) - s_leave;
                        *ss = ss_next;
                        sf / fast_div - ss_next / slow_div
                    }),
            );
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion AVG converts count to Float64"
    )]
    fn step_diff_prefix(
        &mut self,
        values: &[f64],
        local: usize,
        fast: usize,
        slow: usize,
        out: &mut Vec<f64>,
    ) {
        let global = self.ticks_seen + local;
        let enter = self.row_slice(values, local);
        let fl = leave_slice(values, &self.tail, LeaveGeom::from_state(self), local, fast);
        let sl = leave_slice(values, &self.tail, LeaveGeom::from_state(self), local, slow);
        let fd = (global + 1).min(fast) as f64;
        let sd = (global + 1).min(slow) as f64;
        for j in 0..self.lane_w {
            let val = enter[j];
            let sf = advance_sum(self.sums_a[j], val, fl.map(|s| s[j]));
            self.sums_a[j] = sf;
            let ss = advance_sum(self.sums_b[j], val, sl.map(|s| s[j]));
            self.sums_b[j] = ss;
            out.push(sf / fd - ss / sd);
        }
    }

    fn eval_extrema(
        &mut self,
        values: &[f64],
        ticks: usize,
        window: usize,
        descending: bool,
        out: &mut Vec<f64>,
    ) {
        for local in 0..ticks {
            let tick = self.ticks_seen + local;
            let enter = self.row_slice(values, local);
            for (deque, &val) in self.deques.iter_mut().zip(enter) {
                out.push(deque.push_extrema(tick, val, window, descending));
            }
        }
    }

    fn step_stddev_prefix(
        &mut self,
        values: &[f64],
        local: usize,
        window: usize,
        pop: bool,
        out: &mut Vec<f64>,
    ) {
        let enter = self.row_slice(values, local);
        let leave = leave_slice(
            values,
            &self.tail,
            LeaveGeom::from_state(self),
            local,
            window,
        );
        for j in 0..self.lane_w {
            self.stddevs[j].step(enter[j], leave.map(|s| s[j]));
            out.push(self.stddevs[j].eval(pop).unwrap_or(0.0));
        }
    }

    fn eval_stddev(
        &mut self,
        values: &[f64],
        ticks: usize,
        window: usize,
        pop: bool,
        out: &mut Vec<f64>,
    ) {
        let prefix = ticks.min(window);
        for local in 0..prefix {
            self.step_stddev_prefix(values, local, window, pop, out);
        }
        for local in prefix..ticks {
            let enter = self.row_slice(values, local);
            let leave = self.row_slice(values, local - window);
            for j in 0..self.lane_w {
                self.stddevs[j].step_full(enter[j], leave[j]);
                out.push(self.stddevs[j].eval(pop).unwrap_or(0.0));
            }
        }
    }

    fn eval_partial_tail(
        &mut self,
        values: &[f64],
        full_ticks: usize,
        rem_in_lane: usize,
        out: &mut Vec<f64>,
    ) {
        let start = full_ticks * self.full_width + self.e_start;
        let enter = &values[start..start + rem_in_lane];
        match self.op {
            PeriodicOp::Cumulative => self.partial_cumulative(enter, full_ticks, out),
            PeriodicOp::Single { window, .. } => {
                self.partial_single(values, enter, full_ticks, window, true, out);
            }
            PeriodicOp::Sum { window, .. } => {
                self.partial_single(values, enter, full_ticks, window, false, out);
            }
            PeriodicOp::Diff { fast, slow, .. } => {
                self.partial_diff(values, enter, full_ticks, fast, slow, out);
            }
            PeriodicOp::Min { window, .. } => {
                self.partial_extrema(enter, full_ticks, window, false, out);
            }
            PeriodicOp::Max { window, .. } => {
                self.partial_extrema(enter, full_ticks, window, true, out);
            }
            PeriodicOp::Stddev { window, pop, .. } => {
                self.partial_stddev(values, enter, full_ticks, window, pop, out);
            }
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion AVG converts count to Float64"
    )]
    fn partial_cumulative(&mut self, enter: &[f64], full_ticks: usize, out: &mut Vec<f64>) {
        let denom = (self.ticks_seen + full_ticks + 1) as f64;
        for (j, &val) in enter.iter().enumerate() {
            let sum = self.sums_a[j] + val;
            self.sums_a[j] = sum;
            out.push(sum / denom);
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion AVG converts count to Float64"
    )]
    fn partial_single(
        &mut self,
        values: &[f64],
        enter: &[f64],
        full_ticks: usize,
        window: usize,
        divide: bool,
        out: &mut Vec<f64>,
    ) {
        let leave = leave_slice(
            values,
            &self.tail,
            LeaveGeom::from_state(self),
            full_ticks,
            window,
        );
        let denom = (self.ticks_seen + full_ticks + 1).min(window) as f64;
        for (j, &val) in enter.iter().enumerate() {
            let sum = advance_sum(self.sums_a[j], val, leave.map(|s| s[j]));
            self.sums_a[j] = sum;
            out.push(if divide { sum / denom } else { sum });
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion AVG converts count to Float64"
    )]
    fn partial_diff(
        &mut self,
        values: &[f64],
        enter: &[f64],
        full_ticks: usize,
        fast: usize,
        slow: usize,
        out: &mut Vec<f64>,
    ) {
        let fl = leave_slice(
            values,
            &self.tail,
            LeaveGeom::from_state(self),
            full_ticks,
            fast,
        );
        let sl = leave_slice(
            values,
            &self.tail,
            LeaveGeom::from_state(self),
            full_ticks,
            slow,
        );
        let global = self.ticks_seen + full_ticks;
        let fd = (global + 1).min(fast) as f64;
        let sd = (global + 1).min(slow) as f64;
        for (j, &val) in enter.iter().enumerate() {
            let sf = advance_sum(self.sums_a[j], val, fl.map(|s| s[j]));
            let ss = advance_sum(self.sums_b[j], val, sl.map(|s| s[j]));
            self.sums_a[j] = sf;
            self.sums_b[j] = ss;
            out.push(sf / fd - ss / sd);
        }
    }

    fn partial_extrema(
        &mut self,
        enter: &[f64],
        full_ticks: usize,
        window: usize,
        descending: bool,
        out: &mut Vec<f64>,
    ) {
        let tick = self.ticks_seen + full_ticks;
        for (j, &val) in enter.iter().enumerate() {
            out.push(self.deques[j].push_extrema(tick, val, window, descending));
        }
    }

    fn partial_stddev(
        &mut self,
        values: &[f64],
        enter: &[f64],
        full_ticks: usize,
        window: usize,
        pop: bool,
        out: &mut Vec<f64>,
    ) {
        let leave = leave_slice(
            values,
            &self.tail,
            LeaveGeom::from_state(self),
            full_ticks,
            window,
        );
        for (j, &val) in enter.iter().enumerate() {
            self.stddevs[j].step(val, leave.map(|s| s[j]));
            out.push(self.stddevs[j].eval(pop).unwrap_or(0.0));
        }
    }

    fn update_tail(&mut self, values: &[f64], full_ticks: usize) {
        let max_w = self.op.max_window();
        if max_w == 0 || full_ticks == 0 {
            return;
        }
        if full_ticks >= max_w {
            let start_tick = full_ticks - max_w;
            for dst_tick in 0..max_w {
                let src = (start_tick + dst_tick) * self.full_width + self.e_start;
                let dst = dst_tick * self.lane_w;
                self.tail[dst..dst + self.lane_w].copy_from_slice(&values[src..src + self.lane_w]);
            }
            self.tail_ticks = max_w;
            return;
        }
        self.append_small_tail(values, full_ticks, max_w);
    }

    fn append_small_tail(&mut self, values: &[f64], full_ticks: usize, max_w: usize) {
        let keep = self.tail_ticks.min(max_w - full_ticks);
        if keep > 0 && self.tail_ticks > keep {
            let shift = (self.tail_ticks - keep) * self.lane_w;
            self.tail
                .copy_within(shift..self.tail_ticks * self.lane_w, 0);
        }
        for local in 0..full_ticks {
            let src = local * self.full_width + self.e_start;
            let dst = (keep + local) * self.lane_w;
            self.tail[dst..dst + self.lane_w].copy_from_slice(&values[src..src + self.lane_w]);
        }
        self.tail_ticks = keep + full_ticks;
    }
}

#[derive(Clone, Copy)]
struct LeaveGeom {
    tail_ticks: usize,
    full_width: usize,
    e_start: usize,
    lane_w: usize,
    ticks_seen: usize,
}

impl LeaveGeom {
    const fn from_state(state: &OpLaneState) -> Self {
        Self {
            tail_ticks: state.tail_ticks,
            full_width: state.full_width,
            e_start: state.e_start,
            lane_w: state.lane_w,
            ticks_seen: state.ticks_seen,
        }
    }
}

#[inline]
fn leave_slice<'a>(
    values: &'a [f64],
    tail: &'a [f64],
    geom: LeaveGeom,
    local: usize,
    window: usize,
) -> Option<&'a [f64]> {
    if geom.ticks_seen + local < window {
        return None;
    }
    if local >= window {
        let start = (local - window) * geom.full_width + geom.e_start;
        return Some(&values[start..start + geom.lane_w]);
    }
    let row = geom.tail_ticks - (window - local);
    Some(&tail[row * geom.lane_w..(row + 1) * geom.lane_w])
}

fn sum_tail_suffix(
    tail: &[f64],
    tail_ticks: usize,
    lane_w: usize,
    window: usize,
    sums: &mut [f64],
) {
    let take = tail_ticks.min(window);
    let first = tail_ticks - take;
    for tick in first..tail_ticks {
        let row = &tail[tick * lane_w..(tick + 1) * lane_w];
        for (dst, &val) in sums.iter_mut().zip(row) {
            *dst += val;
        }
    }
}
