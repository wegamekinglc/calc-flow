//! Entity-lane parallel periodic batch kernels for Wilder `rsi` and `atr`.
//!
//! Each lane evaluates a disjoint entity range from tick `0` through EOF using
//! the exact `nonnegative` Wilder seed/recurrence and `rsi_strength` readout.

use std::ops::Range;

use datafusion::arrow::{datatypes::SchemaRef, record_batch::RecordBatch};

use super::{
    EwmaGroupMeta, SUPER_BATCH_COUNT, append_column, batch_values, build_nulls,
    ewma_parallel_lanes, interleave_ewma_group, split_ranges, tick_offsets,
};
use crate::{Result, array::indicators::rsi_strength};

pub(super) const INDICATOR_MAX_ABS: f64 = 1e150;

#[derive(Clone, Copy, Debug)]
pub(super) enum IndicatorOp {
    Rsi {
        period: usize,
    },
    Atr {
        low_index: usize,
        close_index: usize,
        period: usize,
    },
}

#[derive(Clone, Copy)]
pub(super) struct IndicatorRunCtx<'a> {
    pub(super) batches: &'a [RecordBatch],
    pub(super) input_index: usize,
    pub(super) width: usize,
    pub(super) op: IndicatorOp,
    pub(super) output_schema: &'a SchemaRef,
    pub(super) node_id: &'a str,
}

#[inline]
fn nonnegative(value: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value }
}

#[inline]
fn wilder_step(prev: f64, sample: f64, count: u64, denom: f64) -> f64 {
    if count == 1 {
        nonnegative(sample)
    } else {
        nonnegative(prev + (sample - prev) / denom)
    }
}

struct RsiLane {
    range: Range<usize>,
    period: u64,
    prev_price: Vec<f64>,
    mean_gain: Vec<f64>,
    mean_loss: Vec<f64>,
    ticks_seen: u64,
}

impl RsiLane {
    fn new(range: Range<usize>, period: usize) -> Self {
        let len = range.len();
        Self {
            range,
            period: u64::try_from(period).unwrap_or(u64::MAX),
            prev_price: vec![0.0; len],
            mean_gain: vec![0.0; len],
            mean_loss: vec![0.0; len],
            ticks_seen: 0,
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "Wilder RSI denominator matches u64-to-f64 contract"
    )]
    fn step_slice(&mut self, enter: &[f64], tick: u64, out: &mut Vec<f64>) {
        if tick == 0 {
            self.prev_price[..enter.len()].copy_from_slice(enter);
            out.resize(out.len() + enter.len(), 0.0);
            return;
        }
        let count = tick.min(self.period);
        let denom = count as f64;
        for (j, &price) in enter.iter().enumerate() {
            let delta = price - self.prev_price[j];
            self.prev_price[j] = price;
            let gain = if delta > 0.0 { delta } else { 0.0 };
            let loss = if delta < 0.0 { -delta } else { 0.0 };
            let mg = wilder_step(self.mean_gain[j], gain, count, denom);
            let ml = wilder_step(self.mean_loss[j], loss, count, denom);
            self.mean_gain[j] = mg;
            self.mean_loss[j] = ml;
            out.push(if count == self.period {
                rsi_strength(mg, ml)
            } else {
                0.0
            });
        }
    }

    fn eval_batch(&mut self, values: &[f64], width: usize) -> Vec<f64> {
        let full_ticks = values.len() / width;
        let rem = values.len() % width;
        let lane_w = self.range.len();
        let partial = rem.saturating_sub(self.range.start).min(lane_w);
        let mut out = Vec::with_capacity(full_ticks * lane_w + partial);
        for local in 0..full_ticks {
            let tick = self.ticks_seen + u64::try_from(local).unwrap_or(0);
            let off = local * width + self.range.start;
            self.step_slice(&values[off..off + lane_w], tick, &mut out);
        }
        if partial > 0 {
            let tick = self.ticks_seen + u64::try_from(full_ticks).unwrap_or(0);
            let off = full_ticks * width + self.range.start;
            self.step_slice(&values[off..off + partial], tick, &mut out);
        }
        self.ticks_seen += u64::try_from(full_ticks).unwrap_or(0);
        out
    }
}

struct AtrLane {
    range: Range<usize>,
    period: u64,
    prev_close: Vec<f64>,
    mean_tr: Vec<f64>,
    ticks_seen: u64,
}

impl AtrLane {
    fn new(range: Range<usize>, period: usize) -> Self {
        let len = range.len();
        Self {
            range,
            period: u64::try_from(period).unwrap_or(u64::MAX),
            prev_close: vec![0.0; len],
            mean_tr: vec![0.0; len],
            ticks_seen: 0,
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "Wilder ATR denominator matches u64-to-f64 contract"
    )]
    fn step_slice(&mut self, cols: (&[f64], &[f64], &[f64]), tick: u64, out: &mut Vec<f64>) {
        let (high, low, close) = cols;
        if tick == 0 {
            self.prev_close[..close.len()].copy_from_slice(close);
            out.resize(out.len() + close.len(), 0.0);
            return;
        }
        let count = tick.min(self.period);
        let denom = count as f64;
        for j in 0..close.len() {
            let h = high[j];
            let l = low[j];
            let pc = self.prev_close[j];
            self.prev_close[j] = close[j];
            let tr = nonnegative((h - l).max((h - pc).abs()).max((l - pc).abs()));
            let mt = wilder_step(self.mean_tr[j], tr, count, denom);
            self.mean_tr[j] = mt;
            out.push(if count == self.period { mt } else { 0.0 });
        }
    }

    fn eval_batch(&mut self, cols: (&[f64], &[f64], &[f64]), width: usize) -> Vec<f64> {
        let (high, low, close) = cols;
        let full_ticks = close.len() / width;
        let rem = close.len() % width;
        let lane_w = self.range.len();
        let partial = rem.saturating_sub(self.range.start).min(lane_w);
        let mut out = Vec::with_capacity(full_ticks * lane_w + partial);
        for local in 0..full_ticks {
            let tick = self.ticks_seen + u64::try_from(local).unwrap_or(0);
            let off = local * width + self.range.start;
            self.step_slice(
                (
                    &high[off..off + lane_w],
                    &low[off..off + lane_w],
                    &close[off..off + lane_w],
                ),
                tick,
                &mut out,
            );
        }
        if partial > 0 {
            let tick = self.ticks_seen + u64::try_from(full_ticks).unwrap_or(0);
            let off = full_ticks * width + self.range.start;
            self.step_slice(
                (
                    &high[off..off + partial],
                    &low[off..off + partial],
                    &close[off..off + partial],
                ),
                tick,
                &mut out,
            );
        }
        self.ticks_seen += u64::try_from(full_ticks).unwrap_or(0);
        out
    }
}

fn execute_rsi_serial(ctx: IndicatorRunCtx<'_>, period: usize) -> Result<Vec<RecordBatch>> {
    let mut lane = RsiLane::new(0..ctx.width, period);
    let mut out = Vec::with_capacity(ctx.batches.len());
    let mut cur_tick = 0_usize;
    let min_periods = period.saturating_add(1);
    for batch in ctx.batches {
        let vals = lane.eval_batch(batch_values(batch, ctx.input_index), ctx.width);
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

fn execute_rsi_parallel(
    ctx: IndicatorRunCtx<'_>,
    period: usize,
    workers: usize,
) -> Result<Vec<RecordBatch>> {
    let lane_count = ewma_parallel_lanes(ctx.batches, ctx.width, workers);
    if lane_count <= 1 {
        return execute_rsi_serial(ctx, period);
    }
    let lane_ranges = split_ranges(ctx.width, lane_count);
    let mut lanes: Vec<RsiLane> = lane_ranges
        .iter()
        .map(|range| RsiLane::new(range.clone(), period))
        .collect();
    let min_periods = period.saturating_add(1);
    let mut out = Vec::with_capacity(ctx.batches.len());
    let mut base_tick = 0_usize;
    for group in ctx.batches.chunks(SUPER_BATCH_COUNT) {
        let lane_outs: Vec<Vec<Vec<f64>>> = std::thread::scope(|scope| {
            let handles = lanes
                .iter_mut()
                .map(|lane| {
                    scope.spawn(move || {
                        group
                            .iter()
                            .map(|b| lane.eval_batch(batch_values(b, ctx.input_index), ctx.width))
                            .collect::<Vec<_>>()
                    })
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|h| h.join().expect("rsi lane worker panicked"))
                .collect()
        });
        let offsets = tick_offsets(group, ctx.width);
        let meta = EwmaGroupMeta {
            group,
            lane_outs: &lane_outs,
            lane_ranges: &lane_ranges,
            offsets: &offsets,
            base_tick,
            width: ctx.width,
            min_periods,
            output_schema: ctx.output_schema,
            node_id: ctx.node_id,
        };
        out.extend(interleave_ewma_group(&meta, lane_count)?);
        base_tick += group
            .iter()
            .map(|b| b.num_rows() / ctx.width)
            .sum::<usize>();
    }
    Ok(out)
}

fn execute_atr_serial(
    ctx: IndicatorRunCtx<'_>,
    low_index: usize,
    close_index: usize,
    period: usize,
) -> Result<Vec<RecordBatch>> {
    let mut lane = AtrLane::new(0..ctx.width, period);
    let mut out = Vec::with_capacity(ctx.batches.len());
    let mut cur_tick = 0_usize;
    let min_periods = period.saturating_add(1);
    for batch in ctx.batches {
        let cols = (
            batch_values(batch, ctx.input_index),
            batch_values(batch, low_index),
            batch_values(batch, close_index),
        );
        let vals = lane.eval_batch(cols, ctx.width);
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

fn execute_atr_parallel(
    ctx: IndicatorRunCtx<'_>,
    low_index: usize,
    close_index: usize,
    period: usize,
    workers: usize,
) -> Result<Vec<RecordBatch>> {
    let lane_count = ewma_parallel_lanes(ctx.batches, ctx.width, workers);
    if lane_count <= 1 {
        return execute_atr_serial(ctx, low_index, close_index, period);
    }
    let lane_ranges = split_ranges(ctx.width, lane_count);
    let mut lanes: Vec<AtrLane> = lane_ranges
        .iter()
        .map(|range| AtrLane::new(range.clone(), period))
        .collect();
    let min_periods = period.saturating_add(1);
    let mut out = Vec::with_capacity(ctx.batches.len());
    let mut base_tick = 0_usize;
    for group in ctx.batches.chunks(SUPER_BATCH_COUNT) {
        let lane_outs: Vec<Vec<Vec<f64>>> = std::thread::scope(|scope| {
            let handles = lanes
                .iter_mut()
                .map(|lane| {
                    scope.spawn(move || {
                        group
                            .iter()
                            .map(|b| {
                                let cols = (
                                    batch_values(b, ctx.input_index),
                                    batch_values(b, low_index),
                                    batch_values(b, close_index),
                                );
                                lane.eval_batch(cols, ctx.width)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|h| h.join().expect("atr lane worker panicked"))
                .collect()
        });
        let offsets = tick_offsets(group, ctx.width);
        let meta = EwmaGroupMeta {
            group,
            lane_outs: &lane_outs,
            lane_ranges: &lane_ranges,
            offsets: &offsets,
            base_tick,
            width: ctx.width,
            min_periods,
            output_schema: ctx.output_schema,
            node_id: ctx.node_id,
        };
        out.extend(interleave_ewma_group(&meta, lane_count)?);
        base_tick += group
            .iter()
            .map(|b| b.num_rows() / ctx.width)
            .sum::<usize>();
    }
    Ok(out)
}

pub(super) fn execute_indicator_parallel(
    ctx: IndicatorRunCtx<'_>,
    workers: usize,
) -> Result<Vec<RecordBatch>> {
    match ctx.op {
        IndicatorOp::Rsi { period } => execute_rsi_parallel(ctx, period, workers),
        IndicatorOp::Atr {
            low_index,
            close_index,
            period,
        } => execute_atr_parallel(ctx, low_index, close_index, period, workers),
    }
}
