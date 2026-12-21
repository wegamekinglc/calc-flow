//! Zero-barrier periodic execution engine shared by `OrderedAvg` and
//! `OrderedRolling`. When inputs satisfy exact binary64 summation bounds,
//! super-chunks prime independently and execute in parallel via `.buffered(lanes)`.

use std::{ops::Range, sync::Arc};

use datafusion::{
    arrow::{
        array::{ArrayRef, BooleanBufferBuilder, Float64Array},
        buffer::NullBuffer,
        datatypes::SchemaRef,
        record_batch::RecordBatch,
    },
    common::{DataFusionError, Result as DataFusionResult, runtime::SpawnedTask},
    physical_plan::{
        SendableRecordBatchStream, metrics::BaselineMetrics, stream::RecordBatchStreamAdapter,
    },
};
use futures::{StreamExt, stream};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use super::ordered_keys::{OutputCol, TILE_ROWS, build_super_chunks, project_slice};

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
}

impl PeriodicOp {
    pub(crate) const fn max_window(self) -> usize {
        match self {
            Self::Cumulative => 0,
            Self::Single { window, .. } => window,
            Self::Diff { fast, slow, .. } => {
                if fast > slow {
                    fast
                } else {
                    slow
                }
            }
        }
    }

    const fn min_periods(self) -> usize {
        match self {
            Self::Cumulative => 1,
            Self::Single { min_periods, .. } | Self::Diff { min_periods, .. } => min_periods,
        }
    }
}

#[derive(Debug)]
pub(crate) struct PeriodicPlan {
    pub(crate) batches: Arc<[RecordBatch]>,
    pub(crate) value_col: usize,
    pub(crate) output_cols: Arc<[OutputCol]>,
    pub(crate) width: usize,
    pub(crate) op: PeriodicOp,
    pub(crate) lanes: usize,
    pub(crate) offload: bool,
    pub(crate) batch_prefix_sums: Option<Arc<[Vec<f64>]>>,
}

struct LaneState {
    width: usize,
    op: PeriodicOp,
    sums_a: Vec<f64>,
    sums_b: Vec<f64>,
    tail: Vec<f64>,
    tail_ticks: usize,
    ticks_seen: usize,
}

impl LaneState {
    fn new(width: usize, op: PeriodicOp) -> Self {
        let max_w = op.max_window();
        let sums_b = match op {
            PeriodicOp::Diff { .. } => vec![0.0; width],
            PeriodicOp::Cumulative | PeriodicOp::Single { .. } => Vec::new(),
        };
        Self {
            width,
            op,
            sums_a: vec![0.0; width],
            sums_b,
            tail: vec![0.0; max_w.saturating_mul(width)],
            tail_ticks: 0,
            ticks_seen: 0,
        }
    }

    fn prime_for_batch(&mut self, plan: &PeriodicPlan, start_batch: usize, base_tick: usize) {
        self.ticks_seen = base_tick;
        if base_tick == 0 {
            return;
        }
        if matches!(self.op, PeriodicOp::Cumulative) {
            if let Some(prefixes) = plan.batch_prefix_sums.as_ref() {
                self.sums_a.copy_from_slice(&prefixes[start_batch]);
            }
            return;
        }
        self.prime_window_tail(plan, start_batch, base_tick);
        self.seed_sums_from_tail();
    }

    fn prime_window_tail(&mut self, plan: &PeriodicPlan, start_batch: usize, base_tick: usize) {
        let need = self.op.max_window().min(base_tick);
        let mut slices = Vec::new();
        let mut remaining = need;
        for b_idx in (0..start_batch).rev() {
            if remaining == 0 {
                break;
            }
            let full = plan.batches[b_idx].num_rows() / self.width;
            let take = full.min(remaining);
            slices.push((b_idx, (full - take)..full));
            remaining -= take;
        }
        slices.reverse();
        let mut dst_tick = 0;
        for (b_idx, tick_range) in slices {
            let values = batch_values(&plan.batches[b_idx], plan.value_col);
            let src_start = tick_range.start * self.width;
            let len = tick_range.len() * self.width;
            let dst_start = dst_tick * self.width;
            self.tail[dst_start..dst_start + len]
                .copy_from_slice(&values[src_start..src_start + len]);
            dst_tick += tick_range.len();
        }
        self.tail_ticks = dst_tick;
    }

    fn seed_sums_from_tail(&mut self) {
        match self.op {
            PeriodicOp::Cumulative => {}
            PeriodicOp::Single { window, .. } => {
                sum_tail_suffix(
                    &self.tail,
                    self.tail_ticks,
                    self.width,
                    window,
                    &mut self.sums_a,
                );
            }
            PeriodicOp::Diff { fast, slow, .. } => {
                sum_tail_suffix(
                    &self.tail,
                    self.tail_ticks,
                    self.width,
                    fast,
                    &mut self.sums_a,
                );
                sum_tail_suffix(
                    &self.tail,
                    self.tail_ticks,
                    self.width,
                    slow,
                    &mut self.sums_b,
                );
            }
        }
    }

    fn eval_batch(&mut self, values: &[f64], out: &mut Vec<f64>) {
        let width = self.width;
        let full_ticks = values.len() / width;
        let rem = values.len() % width;
        out.clear();
        out.reserve(values.len());
        match self.op {
            PeriodicOp::Cumulative => self.eval_cumulative(values, full_ticks, out),
            PeriodicOp::Single { window, .. } => {
                self.eval_single(values, full_ticks, window, out);
            }
            PeriodicOp::Diff { fast, slow, .. } => {
                self.eval_diff(values, full_ticks, fast, slow, out);
            }
        }
        if rem > 0 {
            self.eval_partial_tail(values, full_ticks, rem, out);
        }
        self.update_tail(values, full_ticks);
        self.ticks_seen += full_ticks;
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion AVG converts row count to Float64"
    )]
    fn eval_cumulative(&mut self, values: &[f64], ticks: usize, out: &mut Vec<f64>) {
        let width = self.width;
        for local in 0..ticks {
            let denom = (self.ticks_seen + local + 1) as f64;
            let enter = &values[local * width..(local + 1) * width];
            for (sum_slot, &val) in self.sums_a.iter_mut().zip(enter) {
                let sum = *sum_slot + val;
                *sum_slot = sum;
                out.push(sum / denom);
            }
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion AVG converts window size to Float64"
    )]
    fn eval_single(&mut self, values: &[f64], ticks: usize, window: usize, out: &mut Vec<f64>) {
        let width = self.width;
        let prefix = ticks.min(window);
        for local in 0..prefix {
            self.step_single_prefix(values, local, window, out);
        }
        let denom = window as f64;
        for local in prefix..ticks {
            let enter = &values[local * width..(local + 1) * width];
            let leave = &values[(local - window) * width..(local - window + 1) * width];
            for j in 0..width {
                let sum = (self.sums_a[j] + enter[j]) - leave[j];
                self.sums_a[j] = sum;
                out.push(sum / denom);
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
        out: &mut Vec<f64>,
    ) {
        let width = self.width;
        let global = self.ticks_seen + local;
        let enter = &values[local * width..(local + 1) * width];
        if global < window {
            let denom = (global + 1) as f64;
            for (sum_slot, &val) in self.sums_a.iter_mut().zip(enter) {
                let sum = *sum_slot + val;
                *sum_slot = sum;
                out.push(sum / denom);
            }
            return;
        }
        let leave = tail_row_slice(&self.tail, self.tail_ticks, width, window - local);
        let denom = window as f64;
        for j in 0..width {
            let sum = (self.sums_a[j] + enter[j]) - leave[j];
            self.sums_a[j] = sum;
            out.push(sum / denom);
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
        let width = self.width;
        let max_w = fast.max(slow);
        let prefix = ticks.min(max_w);
        for local in 0..prefix {
            self.step_diff_prefix(values, local, fast, slow, out);
        }
        let fast_div = fast as f64;
        let slow_div = slow as f64;
        for local in prefix..ticks {
            let enter = &values[local * width..(local + 1) * width];
            let fast_leave = &values[(local - fast) * width..(local - fast + 1) * width];
            let slow_leave = &values[(local - slow) * width..(local - slow + 1) * width];
            for j in 0..width {
                let val = enter[j];
                let sf = (self.sums_a[j] + val) - fast_leave[j];
                self.sums_a[j] = sf;
                let ss = (self.sums_b[j] + val) - slow_leave[j];
                self.sums_b[j] = ss;
                out.push(sf / fast_div - ss / slow_div);
            }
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
        let width = self.width;
        let global = self.ticks_seen + local;
        let enter = &values[local * width..(local + 1) * width];
        let fast_denom = (global + 1).min(fast) as f64;
        let slow_denom = (global + 1).min(slow) as f64;
        let fast_leave = leave_slice(
            values,
            &self.tail,
            self.tail_ticks,
            width,
            local,
            global,
            fast,
        );
        let slow_leave = leave_slice(
            values,
            &self.tail,
            self.tail_ticks,
            width,
            local,
            global,
            slow,
        );
        for j in 0..width {
            let val = enter[j];
            let sf = advance_sum(self.sums_a[j], val, fast_leave.map(|s| s[j]));
            self.sums_a[j] = sf;
            let ss = advance_sum(self.sums_b[j], val, slow_leave.map(|s| s[j]));
            self.sums_b[j] = ss;
            out.push(sf / fast_denom - ss / slow_denom);
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion AVG converts count to Float64"
    )]
    fn eval_partial_tail(
        &mut self,
        values: &[f64],
        full_ticks: usize,
        rem: usize,
        out: &mut Vec<f64>,
    ) {
        let width = self.width;
        let global = self.ticks_seen + full_ticks;
        let enter = &values[full_ticks * width..full_ticks * width + rem];
        match self.op {
            PeriodicOp::Cumulative => {
                let denom = (global + 1) as f64;
                for (j, &val) in enter.iter().enumerate() {
                    let sum = self.sums_a[j] + val;
                    self.sums_a[j] = sum;
                    out.push(sum / denom);
                }
            }
            PeriodicOp::Single { window, .. } => {
                let leave = leave_slice(
                    values,
                    &self.tail,
                    self.tail_ticks,
                    width,
                    full_ticks,
                    global,
                    window,
                );
                let denom = (global + 1).min(window) as f64;
                for (j, &val) in enter.iter().enumerate() {
                    let sum = advance_sum(self.sums_a[j], val, leave.map(|s| s[j]));
                    self.sums_a[j] = sum;
                    out.push(sum / denom);
                }
            }
            PeriodicOp::Diff { fast, slow, .. } => {
                let fl = leave_slice(
                    values,
                    &self.tail,
                    self.tail_ticks,
                    width,
                    full_ticks,
                    global,
                    fast,
                );
                let sl = leave_slice(
                    values,
                    &self.tail,
                    self.tail_ticks,
                    width,
                    full_ticks,
                    global,
                    slow,
                );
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
        }
    }

    fn update_tail(&mut self, values: &[f64], full_ticks: usize) {
        let max_w = self.op.max_window();
        if max_w == 0 || full_ticks == 0 {
            return;
        }
        let width = self.width;
        if full_ticks >= max_w {
            let src_start = (full_ticks - max_w) * width;
            self.tail[..max_w * width]
                .copy_from_slice(&values[src_start..src_start + max_w * width]);
            self.tail_ticks = max_w;
            return;
        }
        self.append_small_tail(values, full_ticks, max_w);
    }

    fn append_small_tail(&mut self, values: &[f64], full_ticks: usize, max_w: usize) {
        let width = self.width;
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

fn sum_tail_suffix(tail: &[f64], tail_ticks: usize, width: usize, window: usize, sums: &mut [f64]) {
    let take = tail_ticks.min(window);
    let first = tail_ticks - take;
    for tick in first..tail_ticks {
        let row = &tail[tick * width..(tick + 1) * width];
        for (dst, &val) in sums.iter_mut().zip(row) {
            *dst += val;
        }
    }
}

fn tail_row_slice(tail: &[f64], tail_ticks: usize, width: usize, back: usize) -> &[f64] {
    let row = tail_ticks - back;
    &tail[row * width..(row + 1) * width]
}

fn leave_slice<'a>(
    values: &'a [f64],
    tail: &'a [f64],
    tail_ticks: usize,
    width: usize,
    local: usize,
    global: usize,
    window: usize,
) -> Option<&'a [f64]> {
    if global < window {
        return None;
    }
    if local >= window {
        let base = (local - window) * width;
        return Some(&values[base..base + width]);
    }
    Some(tail_row_slice(tail, tail_ticks, width, window - local))
}

#[inline]
fn advance_sum(sum: f64, entering: f64, leaving: Option<f64>) -> f64 {
    let added = sum + entering;
    match leaving {
        Some(leave) => added - leave,
        None => added,
    }
}

fn slice_nulls(
    base_tick: usize,
    width: usize,
    min_periods: usize,
    start_row: usize,
    len: usize,
) -> Option<NullBuffer> {
    let null_ticks = min_periods.saturating_sub(1).saturating_sub(base_tick);
    let null_rows = null_ticks.saturating_mul(width);
    if start_row >= null_rows {
        return None;
    }
    let local_nulls = (null_rows - start_row).min(len);
    let mut builder = BooleanBufferBuilder::new(len);
    builder.append_n(local_nulls, false);
    builder.append_n(len - local_nulls, true);
    Some(NullBuffer::new(builder.finish()))
}

fn batch_values(batch: &RecordBatch, value_col: usize) -> &[f64] {
    batch
        .column(value_col)
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("validated Float64Array")
        .values()
}

fn emit_batch_slices(
    plan: &PeriodicPlan,
    batch: &RecordBatch,
    out_vals: Vec<f64>,
    base_tick: usize,
    size: usize,
    schema: &SchemaRef,
) -> DataFusionResult<Vec<RecordBatch>> {
    let rows = batch.num_rows();
    let array = Float64Array::new(out_vals.into(), None);
    let min_periods = plan.op.min_periods();
    let mut emitted = Vec::with_capacity(rows.div_ceil(size));
    for start in (0..rows).step_by(size) {
        let len = size.min(rows - start);
        let slice = array.slice(start, len);
        let computed: ArrayRef = match slice_nulls(base_tick, plan.width, min_periods, start, len) {
            Some(nulls) => Arc::new(Float64Array::new(slice.values().clone(), Some(nulls))),
            None => Arc::new(slice),
        };
        emitted.push(project_slice(
            batch,
            &plan.output_cols,
            &computed,
            start,
            len,
            schema,
        )?);
    }
    Ok(emitted)
}

fn tick_offsets(batches: &[RecordBatch], width: usize) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(batches.len());
    let mut ticks = 0_usize;
    for batch in batches {
        offsets.push(ticks);
        ticks += batch.num_rows() / width;
    }
    offsets
}

fn run_parallel_chunk(
    plan: &PeriodicPlan,
    range: Range<usize>,
    base_tick: usize,
    size: usize,
    schema: &SchemaRef,
    metrics: &BaselineMetrics,
    stop: &CancellationToken,
) -> DataFusionResult<Vec<RecordBatch>> {
    let timer = metrics.elapsed_compute().timer();
    let mut state = LaneState::new(plan.width, plan.op);
    state.prime_for_batch(plan, range.start, base_tick);
    let mut out = Vec::new();
    let mut cur_tick = base_tick;
    for b_idx in range {
        if stop.is_cancelled() {
            return Err(DataFusionError::Execution(
                "ordered periodic window cancelled".into(),
            ));
        }
        let batch = &plan.batches[b_idx];
        let mut out_vals = Vec::new();
        state.eval_batch(batch_values(batch, plan.value_col), &mut out_vals);
        out.extend(emit_batch_slices(
            plan, batch, out_vals, cur_tick, size, schema,
        )?);
        cur_tick += batch.num_rows() / plan.width;
    }
    let rows: usize = out.iter().map(RecordBatch::num_rows).sum();
    metrics.record_output(rows);
    timer.done();
    Ok(out)
}

fn run_serial_producer(
    plan: &PeriodicPlan,
    schema: &SchemaRef,
    size: usize,
    metrics: &BaselineMetrics,
    tx: &mpsc::Sender<DataFusionResult<RecordBatch>>,
    stop: &CancellationToken,
) {
    let timer = metrics.elapsed_compute().timer();
    let mut state = LaneState::new(plan.width, plan.op);
    let mut base_tick = 0_usize;
    for batch in plan.batches.iter() {
        if stop.is_cancelled() {
            break;
        }
        let mut out_vals = Vec::new();
        state.eval_batch(batch_values(batch, plan.value_col), &mut out_vals);
        match emit_batch_slices(plan, batch, out_vals, base_tick, size, schema) {
            Ok(emitted) => {
                if !send_batches(emitted, tx, metrics, stop) {
                    break;
                }
            }
            Err(error) => {
                let _ = tx.blocking_send(Err(error));
                break;
            }
        }
        base_tick += batch.num_rows() / plan.width;
    }
    timer.done();
}

fn send_batches(
    batches: Vec<RecordBatch>,
    sender: &mpsc::Sender<DataFusionResult<RecordBatch>>,
    metrics: &BaselineMetrics,
    stop: &CancellationToken,
) -> bool {
    for batch in batches {
        if stop.is_cancelled() {
            return false;
        }
        let rows = batch.num_rows();
        if sender.blocking_send(Ok(batch)).is_err() {
            return false;
        }
        metrics.record_output(rows);
    }
    true
}

impl PeriodicPlan {
    pub(crate) fn execute(
        self: &Arc<Self>,
        schema: SchemaRef,
        size: usize,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let size = size.clamp(1, TILE_ROWS);
        if !self.offload {
            return self.execute_inline(schema, size, metrics);
        }
        if self.lanes >= 2 {
            return self.execute_parallel_chunks(schema, size, metrics);
        }
        self.execute_serial_offload(schema, size, metrics)
    }

    fn execute_parallel_chunks(
        self: &Arc<Self>,
        schema: SchemaRef,
        size: usize,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let offsets = tick_offsets(&self.batches, self.width);
        let chunks: Vec<(Range<usize>, usize)> = build_super_chunks(&self.batches, self.lanes)
            .into_iter()
            .map(|range| {
                let base = offsets[range.start];
                (range, base)
            })
            .collect();
        let plan = Arc::clone(self);
        let output = Arc::clone(&schema);
        let metrics = Arc::new(metrics);
        let lanes = self.lanes;
        let stream = stream::iter(chunks)
            .map(move |(range, base_tick)| {
                let plan = Arc::clone(&plan);
                let output = Arc::clone(&output);
                let metrics = Arc::clone(&metrics);
                async move {
                    let stop = CancellationToken::new();
                    let _guard = stop.clone().drop_guard();
                    SpawnedTask::spawn_blocking(move || {
                        run_parallel_chunk(&plan, range, base_tick, size, &output, &metrics, &stop)
                    })
                    .await
                    .map_err(|error| DataFusionError::Execution(error.to_string()))?
                }
            })
            .buffered(lanes)
            .flat_map(|result| match result {
                Ok(batches) => stream::iter(batches.into_iter().map(Ok).collect::<Vec<_>>()),
                Err(error) => stream::iter(vec![Err(error)]),
            });
        Box::pin(RecordBatchStreamAdapter::new(schema, stream))
    }

    fn execute_serial_offload(
        self: &Arc<Self>,
        schema: SchemaRef,
        size: usize,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let (tx, rx) = mpsc::channel(32);
        let plan = Arc::clone(self);
        let output = Arc::clone(&schema);
        let stop = CancellationToken::new();
        let worker_stop = stop.clone();
        let handle = SpawnedTask::spawn_blocking(move || {
            run_serial_producer(&plan, &output, size, &metrics, &tx, &worker_stop);
        });
        let guard = Arc::new(stop.drop_guard());
        let stream = stream::unfold((rx, guard, handle), |(mut rx, guard, handle)| async move {
            rx.recv().await.map(|item| (item, (rx, guard, handle)))
        });
        Box::pin(RecordBatchStreamAdapter::new(schema, stream))
    }

    fn execute_inline(
        self: &Arc<Self>,
        schema: SchemaRef,
        size: usize,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let plan = Arc::clone(self);
        let output = Arc::clone(&schema);
        let mut state = LaneState::new(plan.width, plan.op);
        let mut base_tick = 0_usize;
        let batches = stream::iter(0..plan.batches.len())
            .then(move |idx| async move {
                if idx != 0 {
                    tokio::task::yield_now().await;
                }
                idx
            })
            .flat_map(move |idx| {
                let timer = metrics.elapsed_compute().timer();
                let batch = &plan.batches[idx];
                let mut out_vals = Vec::new();
                state.eval_batch(batch_values(batch, plan.value_col), &mut out_vals);
                let result = emit_batch_slices(&plan, batch, out_vals, base_tick, size, &output);
                base_tick += batch.num_rows() / plan.width;
                let items: Vec<DataFusionResult<RecordBatch>> = match result {
                    Ok(emitted) => {
                        let rows: usize = emitted.iter().map(RecordBatch::num_rows).sum();
                        metrics.record_output(rows);
                        emitted.into_iter().map(Ok).collect()
                    }
                    Err(error) => vec![Err(error)],
                };
                timer.done();
                stream::iter(items)
            });
        Box::pin(RecordBatchStreamAdapter::new(schema, batches))
    }
}
