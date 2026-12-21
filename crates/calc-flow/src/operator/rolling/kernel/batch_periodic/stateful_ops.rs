//! Entity-lane parallel periodic batch kernels for stateful rolling dispersion
//! (`variance`, `stddev`) and pairwise (`correlation`, `covariance`) operators.
//!
//! Each lane processes a disjoint contiguous entity range from tick `0` through
//! EOF using the shared compensated [`NumericAccumulator`] and [`PairAccumulator`]
//! transitions so rebuild cadences and rounding bits match the scalar path.

use std::ops::Range;

use datafusion::arrow::{
    array::BooleanBufferBuilder, buffer::NullBuffer, datatypes::SchemaRef,
    record_batch::RecordBatch,
};

use super::{
    EwmaGroupMeta, SUPER_BATCH_COUNT, append_column, batch_values, build_nulls,
    ewma_parallel_lanes, interleave_ewma_group, split_ranges, tick_offsets,
};
use crate::{
    Result,
    accumulate::NumericAccumulator,
    operator::rolling::{
        PairAccumulator,
        kernel::{float_arithmetic_error, internal_error},
    },
};

#[derive(Clone, Copy, Debug)]
pub(super) enum StatefulOp {
    Dispersion {
        window: usize,
        min_periods: usize,
        ddof: u8,
        is_stddev: bool,
    },
    Pair {
        right_index: usize,
        window: usize,
        min_periods: usize,
        ddof: u8,
        is_corr: bool,
    },
}

#[derive(Clone, Copy)]
pub(super) struct StatefulRunCtx<'a> {
    pub(super) batches: &'a [RecordBatch],
    pub(super) input_index: usize,
    pub(super) width: usize,
    pub(super) op: StatefulOp,
    pub(super) output_schema: &'a SchemaRef,
    pub(super) node_id: &'a str,
}

#[derive(Clone, Copy)]
struct DispersionCfg {
    window: usize,
    min_periods: u64,
    ddof: u8,
    is_stddev: bool,
}

struct DispersionLane {
    range: Range<usize>,
    cfg: DispersionCfg,
    accs: Vec<NumericAccumulator>,
    ring: Vec<f64>,
    head: usize,
    filled: usize,
}

#[inline]
const fn ring_step(filled: usize, head: usize, window: usize) -> (bool, usize, usize, usize) {
    if filled == window {
        (true, head, (head + 1) % window, window)
    } else {
        (false, filled, 0, filled + 1)
    }
}

impl DispersionLane {
    fn new(range: Range<usize>, cfg: DispersionCfg) -> Self {
        let len = range.len();
        Self {
            range,
            cfg,
            accs: vec![NumericAccumulator::default(); len],
            ring: vec![0.0; len.saturating_mul(cfg.window)],
            head: 0,
            filled: 0,
        }
    }

    #[inline]
    fn step_entity(
        &mut self,
        j: usize,
        entering: f64,
        step: (bool, usize, usize, usize),
        node_id: &str,
    ) -> Result<f64> {
        let (is_full, slot, next_head, next_len) = step;
        let window = self.cfg.window;
        let base = j * window;
        let leaving = is_full.then(|| self.ring[base + slot]);
        self.ring[base + slot] = entering;
        let slice = &self.ring[base..base + window];
        let history = (0..next_len).map(|k| Some(slice[(next_head + k) % window]));
        self.accs[j]
            .advance_periodic(leaving, Some(entering), window, history)
            .map_err(|err| float_arithmetic_error(err, node_id))?;
        let valid = self.accs[j].valid_count;
        if valid < self.cfg.min_periods || valid <= u64::from(self.cfg.ddof) {
            return Ok(0.0);
        }
        Ok(if self.cfg.is_stddev {
            self.accs[j].stddev(self.cfg.ddof)
        } else {
            self.accs[j].variance(self.cfg.ddof)
        })
    }

    fn eval_partial(
        &mut self,
        values: &[f64],
        off: usize,
        partial: usize,
        node_id: &str,
        out: &mut Vec<f64>,
    ) -> Result<()> {
        let step = ring_step(self.filled, self.head, self.cfg.window);
        let enter = &values[off..off + partial];
        for (j, &val) in enter.iter().enumerate() {
            out.push(self.step_entity(j, val, step, node_id)?);
        }
        Ok(())
    }

    fn eval_batch(&mut self, values: &[f64], width: usize, node_id: &str) -> Result<Vec<f64>> {
        let full_ticks = values.len() / width;
        let rem = values.len() % width;
        let lane_w = self.range.len();
        let partial = rem.saturating_sub(self.range.start).min(lane_w);
        let mut out = Vec::with_capacity(full_ticks * lane_w + partial);
        for local in 0..full_ticks {
            let step = ring_step(self.filled, self.head, self.cfg.window);
            let enter = &values[local * width + self.range.start..][..lane_w];
            for (j, &val) in enter.iter().enumerate() {
                out.push(self.step_entity(j, val, step, node_id)?);
            }
            self.head = step.2;
            self.filled = step.3;
        }
        if partial > 0 {
            let off = full_ticks * width + self.range.start;
            self.eval_partial(values, off, partial, node_id, &mut out)?;
        }
        Ok(out)
    }
}

fn execute_dispersion_serial(
    ctx: StatefulRunCtx<'_>,
    cfg: DispersionCfg,
) -> Result<Vec<RecordBatch>> {
    let mut lane = DispersionLane::new(0..ctx.width, cfg);
    let mut out = Vec::with_capacity(ctx.batches.len());
    let mut cur_tick = 0_usize;
    let eff_min = usize::try_from(cfg.min_periods)
        .unwrap_or(usize::MAX)
        .max(usize::from(cfg.ddof) + 1);
    for batch in ctx.batches {
        let vals = lane.eval_batch(batch_values(batch, ctx.input_index), ctx.width, ctx.node_id)?;
        let nulls = build_nulls(cur_tick, ctx.width, eff_min, batch.num_rows());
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

fn eval_dispersion_group(
    lanes: &mut [DispersionLane],
    group: &[RecordBatch],
    input_index: usize,
    width: usize,
    node_id: &str,
) -> Result<Vec<Vec<Vec<f64>>>> {
    std::thread::scope(|scope| {
        let handles = lanes
            .iter_mut()
            .map(|lane| {
                scope.spawn(move || {
                    group
                        .iter()
                        .map(|batch| {
                            lane.eval_batch(batch_values(batch, input_index), width, node_id)
                        })
                        .collect::<Result<Vec<_>>>()
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(internal_error("dispersion lane panicked")))
            })
            .collect()
    })
}

fn execute_dispersion_parallel(
    ctx: StatefulRunCtx<'_>,
    cfg: DispersionCfg,
    workers: usize,
) -> Result<Vec<RecordBatch>> {
    let lane_count = ewma_parallel_lanes(ctx.batches, ctx.width, workers);
    if lane_count <= 1 {
        return execute_dispersion_serial(ctx, cfg);
    }
    let lane_ranges = split_ranges(ctx.width, lane_count);
    let mut lanes: Vec<DispersionLane> = lane_ranges
        .iter()
        .map(|range| DispersionLane::new(range.clone(), cfg))
        .collect();
    let eff_min = usize::try_from(cfg.min_periods)
        .unwrap_or(usize::MAX)
        .max(usize::from(cfg.ddof) + 1);
    let mut out = Vec::with_capacity(ctx.batches.len());
    let mut base_tick = 0_usize;
    for group in ctx.batches.chunks(SUPER_BATCH_COUNT) {
        let lane_outs =
            eval_dispersion_group(&mut lanes, group, ctx.input_index, ctx.width, ctx.node_id)?;
        let offsets = tick_offsets(group, ctx.width);
        let meta = EwmaGroupMeta {
            group,
            lane_outs: &lane_outs,
            lane_ranges: &lane_ranges,
            offsets: &offsets,
            base_tick,
            width: ctx.width,
            min_periods: eff_min,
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

#[derive(Clone, Copy)]
struct PairCfg {
    right_index: usize,
    window: usize,
    min_periods: u64,
    ddof: u8,
    is_corr: bool,
}

struct PairBatchOut {
    values: Vec<f64>,
    valid: Vec<u8>,
    has_null: bool,
}

struct PairLane {
    range: Range<usize>,
    cfg: PairCfg,
    accs: Vec<PairAccumulator>,
    ring_x: Vec<f64>,
    ring_y: Vec<f64>,
    head: usize,
    filled: usize,
}

#[inline]
fn read_pair(acc: &PairAccumulator, cfg: PairCfg) -> Option<f64> {
    if acc.valid_count < cfg.min_periods || acc.valid_count <= u64::from(cfg.ddof) {
        return None;
    }
    if cfg.is_corr {
        acc.family.correlation(acc.valid_count)
    } else {
        Some(acc.family.covariance(acc.valid_count, cfg.ddof))
    }
}

impl PairLane {
    fn new(range: Range<usize>, cfg: PairCfg) -> Self {
        let len = range.len();
        let cap = len.saturating_mul(cfg.window);
        Self {
            range,
            cfg,
            accs: vec![PairAccumulator::default(); len],
            ring_x: vec![0.0; cap],
            ring_y: vec![0.0; cap],
            head: 0,
            filled: 0,
        }
    }

    #[inline]
    fn step_entity(
        &mut self,
        j: usize,
        sample: (f64, f64),
        step: (bool, usize, usize, usize),
        node_id: &str,
    ) -> Result<Option<f64>> {
        let (is_full, slot, next_head, next_len) = step;
        let window = self.cfg.window;
        let base = j * window;
        if is_full {
            let old = (self.ring_x[base + slot], self.ring_y[base + slot]);
            self.ring_x[base + slot] = sample.0;
            self.ring_y[base + slot] = sample.1;
            self.accs[j].family.pair(sample, old);
        } else {
            self.accs[j].add_values(sample.0, sample.1, node_id)?;
            self.ring_x[base + slot] = sample.0;
            self.ring_y[base + slot] = sample.1;
        }
        let sx = &self.ring_x[base..base + window];
        let sy = &self.ring_y[base..base + window];
        let history = (0..next_len).map(|k| {
            let idx = (next_head + k) % window;
            Some((sx[idx], sy[idx]))
        });
        self.accs[j].finish_rows(window, history)?;
        Ok(read_pair(&self.accs[j], self.cfg))
    }

    fn eval_partial(
        &mut self,
        cols: (&[f64], &[f64]),
        off: usize,
        partial: usize,
        node_id: &str,
        out: &mut PairBatchOut,
    ) -> Result<()> {
        let step = ring_step(self.filled, self.head, self.cfg.window);
        for j in 0..partial {
            let sample = (cols.0[off + j], cols.1[off + j]);
            let res = self.step_entity(j, sample, step, node_id)?;
            push_pair_opt(out, res);
        }
        Ok(())
    }

    fn eval_batch(
        &mut self,
        left: &[f64],
        right: &[f64],
        width: usize,
        node_id: &str,
    ) -> Result<PairBatchOut> {
        let full_ticks = left.len() / width;
        let rem = left.len() % width;
        let lane_w = self.range.len();
        let partial = rem.saturating_sub(self.range.start).min(lane_w);
        let cap = full_ticks * lane_w + partial;
        let mut out = PairBatchOut {
            values: Vec::with_capacity(cap),
            valid: Vec::with_capacity(cap),
            has_null: false,
        };
        for local in 0..full_ticks {
            let step = ring_step(self.filled, self.head, self.cfg.window);
            let off = local * width + self.range.start;
            for j in 0..lane_w {
                let sample = (left[off + j], right[off + j]);
                let res = self.step_entity(j, sample, step, node_id)?;
                push_pair_opt(&mut out, res);
            }
            self.head = step.2;
            self.filled = step.3;
        }
        if partial > 0 {
            let off = full_ticks * width + self.range.start;
            self.eval_partial((left, right), off, partial, node_id, &mut out)?;
        }
        Ok(out)
    }
}

#[inline]
fn push_pair_opt(out: &mut PairBatchOut, value: Option<f64>) {
    if let Some(v) = value {
        out.values.push(v);
        out.valid.push(1);
    } else {
        out.values.push(0.0);
        out.valid.push(0);
        out.has_null = true;
    }
}

fn nulls_from_flags(flags: &[u8], has_null: bool) -> Option<NullBuffer> {
    if !has_null {
        return None;
    }
    let mut builder = BooleanBufferBuilder::new(flags.len());
    for &flag in flags {
        builder.append(flag != 0);
    }
    Some(NullBuffer::new(builder.finish()))
}

fn append_pair_tail(
    lane_batches: &[Vec<PairBatchOut>],
    lane_ranges: &[Range<usize>],
    local_idx: usize,
    rem: usize,
    any_null: bool,
    values: &mut Vec<f64>,
    flags: &mut Vec<u8>,
) {
    for (lane_data, range) in lane_batches.iter().zip(lane_ranges) {
        let take = rem.saturating_sub(range.start).min(range.len());
        if take > 0 {
            let item = &lane_data[local_idx];
            values.extend_from_slice(&item.values[item.values.len() - take..]);
            if any_null {
                flags.extend_from_slice(&item.valid[item.valid.len() - take..]);
            }
        }
    }
}

fn interleave_pair_batch(
    lane_batches: &[Vec<PairBatchOut>],
    lane_ranges: &[Range<usize>],
    local_idx: usize,
    rows: usize,
    width: usize,
) -> (Vec<f64>, Option<NullBuffer>) {
    let any_null = lane_batches.iter().any(|l| l[local_idx].has_null);
    let full_ticks = rows / width;
    let rem = rows % width;
    let mut values = Vec::with_capacity(rows);
    let mut flags = Vec::with_capacity(if any_null { rows } else { 0 });
    for tick in 0..full_ticks {
        for (lane_data, range) in lane_batches.iter().zip(lane_ranges) {
            let w = range.len();
            let item = &lane_data[local_idx];
            values.extend_from_slice(&item.values[tick * w..(tick + 1) * w]);
            if any_null {
                flags.extend_from_slice(&item.valid[tick * w..(tick + 1) * w]);
            }
        }
    }
    if rem > 0 {
        append_pair_tail(
            lane_batches,
            lane_ranges,
            local_idx,
            rem,
            any_null,
            &mut values,
            &mut flags,
        );
    }
    (values, nulls_from_flags(&flags, any_null))
}

fn execute_pair_serial(ctx: StatefulRunCtx<'_>, cfg: PairCfg) -> Result<Vec<RecordBatch>> {
    let mut lane = PairLane::new(0..ctx.width, cfg);
    let mut out = Vec::with_capacity(ctx.batches.len());
    for batch in ctx.batches {
        let res = lane.eval_batch(
            batch_values(batch, ctx.input_index),
            batch_values(batch, cfg.right_index),
            ctx.width,
            ctx.node_id,
        )?;
        let nulls = nulls_from_flags(&res.valid, res.has_null);
        out.push(append_column(
            batch,
            res.values,
            nulls,
            ctx.output_schema,
            ctx.node_id,
        )?);
    }
    Ok(out)
}

fn eval_pair_group(
    lanes: &mut [PairLane],
    group: &[RecordBatch],
    left_index: usize,
    right_index: usize,
    width: usize,
    node_id: &str,
) -> Result<Vec<Vec<PairBatchOut>>> {
    std::thread::scope(|scope| {
        let handles = lanes
            .iter_mut()
            .map(|lane| {
                scope.spawn(move || {
                    group
                        .iter()
                        .map(|batch| {
                            lane.eval_batch(
                                batch_values(batch, left_index),
                                batch_values(batch, right_index),
                                width,
                                node_id,
                            )
                        })
                        .collect::<Result<Vec<_>>>()
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(internal_error("pair lane panicked")))
            })
            .collect()
    })
}

fn execute_pair_parallel(
    ctx: StatefulRunCtx<'_>,
    cfg: PairCfg,
    workers: usize,
) -> Result<Vec<RecordBatch>> {
    let lane_count = ewma_parallel_lanes(ctx.batches, ctx.width, workers);
    if lane_count <= 1 {
        return execute_pair_serial(ctx, cfg);
    }
    let lane_ranges = split_ranges(ctx.width, lane_count);
    let mut lanes: Vec<PairLane> = lane_ranges
        .iter()
        .map(|range| PairLane::new(range.clone(), cfg))
        .collect();
    let mut out = Vec::with_capacity(ctx.batches.len());
    for group in ctx.batches.chunks(SUPER_BATCH_COUNT) {
        let lane_outs = eval_pair_group(
            &mut lanes,
            group,
            ctx.input_index,
            cfg.right_index,
            ctx.width,
            ctx.node_id,
        )?;
        for (local_idx, batch) in group.iter().enumerate() {
            let (vals, nulls) = interleave_pair_batch(
                &lane_outs,
                &lane_ranges,
                local_idx,
                batch.num_rows(),
                ctx.width,
            );
            out.push(append_column(
                batch,
                vals,
                nulls,
                ctx.output_schema,
                ctx.node_id,
            )?);
        }
    }
    Ok(out)
}

pub(super) fn execute_stateful_parallel(
    ctx: StatefulRunCtx<'_>,
    workers: usize,
) -> Result<Vec<RecordBatch>> {
    match ctx.op {
        StatefulOp::Dispersion {
            window,
            min_periods,
            ddof,
            is_stddev,
        } => {
            let cfg = DispersionCfg {
                window,
                min_periods: u64::try_from(min_periods).unwrap_or(u64::MAX),
                ddof,
                is_stddev,
            };
            execute_dispersion_parallel(ctx, cfg, workers)
        }
        StatefulOp::Pair {
            right_index,
            window,
            min_periods,
            ddof,
            is_corr,
        } => {
            let cfg = PairCfg {
                right_index,
                window,
                min_periods: u64::try_from(min_periods).unwrap_or(u64::MAX),
                ddof,
                is_corr,
            };
            execute_pair_parallel(ctx, cfg, workers)
        }
    }
}
