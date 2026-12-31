//! Batch-resident & periodic-parallel slab fast paths for indicators, lag/delta, and cumulative ops.

use std::{
    ops::Range,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use datafusion::arrow::{
    array::{Array, ArrayRef, BooleanBufferBuilder, Float64Array},
    buffer::NullBuffer,
};

const OUTPUT_CHUNK_ROWS: usize = 64_000;

use super::{
    EntityRow, TypedCumulativeState, TypedEwmaState, TypedGroupInput, TypedGroupPlan,
    TypedOutputKind, TypedOutputPlan, column_base, ordered_error, read_atr, read_cumulative,
    read_macd, read_rsi, save_ewma_states, write_atr, write_fields, write_macd, write_rsi,
};
use crate::{
    CalcFlowError, Result,
    array::indicators::{AtrKernel, MacdKernel, MacdParameters, RsiKernel},
    operator::rolling::{
        Statistic,
        cumulative::NumericValue,
        kernel::{OutputStorage, valid_float64},
    },
    state::{EntityId, StateTable},
};

struct FloatOut {
    values: Vec<f64>,
    valid: Option<BooleanBufferBuilder>,
    capacity: usize,
}

impl FloatOut {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            values: Vec::with_capacity(capacity),
            valid: None,
            capacity,
        }
    }

    #[inline]
    fn push_opt(&mut self, value: Option<f64>) {
        if let Some(v) = value {
            if let Some(mask) = &mut self.valid {
                mask.append(true);
            }
            self.values.push(v);
        } else {
            let len = self.values.len();
            let mask = self.valid.get_or_insert_with(|| {
                let mut builder = BooleanBufferBuilder::new(self.capacity);
                builder.append_n(len, true);
                builder
            });
            mask.append(false);
            self.values.push(0.0);
        }
    }

    fn finish(self) -> ArrayRef {
        let nulls = self.valid.map(|mut mask| NullBuffer::new(mask.finish()));
        Arc::new(Float64Array::new(self.values.into(), nulls))
    }
}

fn is_periodic_cycle(entities_len: usize, locals: &[usize], rows: usize) -> bool {
    entities_len > 0
        && locals.len() == entities_len
        && rows > entities_len
        && rows.is_multiple_of(entities_len)
}

fn parallel_lanes_min(
    entities_len: usize,
    locals: &[usize],
    rows: usize,
    min_rows: usize,
) -> usize {
    if !is_periodic_cycle(entities_len, locals, rows) || rows < min_rows || entities_len < 4 {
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
        .find(|&n| n <= workers && entities_len.is_multiple_of(n) && rows / n >= 16_384)
        .unwrap_or(1)
}

fn parallel_lanes(entities_len: usize, locals: &[usize], rows: usize) -> usize {
    parallel_lanes_min(entities_len, locals, rows, 65_536)
}

fn interleave_f64_chunk(
    dst: &mut [f64],
    lanes: &[&[f64]],
    stride: usize,
    width: usize,
    start_tick: usize,
) {
    let chunk_ticks = dst.len() / width;
    for local_tick in 0..chunk_ticks {
        let src_start = (start_tick + local_tick) * stride;
        let dst_row = &mut dst[local_tick * width..(local_tick + 1) * width];
        for (lane_idx, src) in lanes.iter().enumerate() {
            let off = lane_idx * stride;
            dst_row[off..off + stride].copy_from_slice(&src[src_start..src_start + stride]);
        }
    }
}

fn interleave_f64_dense_parallel(lanes: &[&[f64]], stride: usize, total_rows: usize) -> ArrayRef {
    let width = stride * lanes.len();
    let ticks = total_rows / width;
    let chunk_ticks = ticks.div_ceil(lanes.len());
    let chunk_elems = chunk_ticks * width;
    let mut values = vec![0.0_f64; total_rows];
    std::thread::scope(|scope| {
        for (chunk_idx, dst) in values.chunks_mut(chunk_elems).enumerate() {
            let start_tick = chunk_idx * chunk_ticks;
            scope.spawn(move || interleave_f64_chunk(dst, lanes, stride, width, start_tick));
        }
    });
    Arc::new(Float64Array::new(values.into(), None))
}

fn interleave_float_lanes(lane_outputs: &[FloatOut], stride: usize, total_rows: usize) -> ArrayRef {
    let any_nulls = lane_outputs.iter().any(|out| out.valid.is_some());
    if !any_nulls && lane_outputs.len() >= 2 && total_rows >= 250_000 {
        let slices: Vec<&[f64]> = lane_outputs
            .iter()
            .map(|out| out.values.as_slice())
            .collect();
        return interleave_f64_dense_parallel(&slices, stride, total_rows);
    }
    let mut values = Vec::with_capacity(total_rows);
    let mut valid = any_nulls.then(|| BooleanBufferBuilder::new(total_rows));
    let ticks = lane_outputs[0].values.len() / stride;
    for tick in 0..ticks {
        let start = tick * stride;
        let end = start + stride;
        for lane in lane_outputs {
            values.extend_from_slice(&lane.values[start..end]);
            if let Some(mask) = &mut valid {
                append_lane_mask(mask, lane.valid.as_ref(), start, end);
            }
        }
    }
    let nulls = valid.map(|mut mask| NullBuffer::new(mask.finish()));
    Arc::new(Float64Array::new(values.into(), nulls))
}

#[inline]
fn append_lane_mask(
    dst: &mut BooleanBufferBuilder,
    src: Option<&BooleanBufferBuilder>,
    start: usize,
    end: usize,
) {
    if let Some(bits) = src {
        dst.append_packed_range(start..end, bits.as_slice());
    } else {
        dst.append_n(end - start, true);
    }
}

fn pick_earliest_error<T>(
    results: Vec<std::result::Result<T, (usize, CalcFlowError)>>,
) -> Result<Vec<T>> {
    let mut ok = Vec::with_capacity(results.len());
    let mut earliest: Option<(usize, CalcFlowError)> = None;
    for res in results {
        match res {
            Ok(val) => ok.push(val),
            Err((row, err)) => {
                if earliest.as_ref().is_none_or(|(best, _)| row < *best) {
                    earliest = Some((row, err));
                }
            }
        }
    }
    if let Some((_, err)) = earliest {
        return Err(err);
    }
    Ok(ok)
}

pub(in super::super) struct BatchFastArgs<'a> {
    pub(in super::super) resolved: &'a [EntityId],
    pub(in super::super) locals: &'a [usize],
    pub(in super::super) positions: &'a [u64],
    pub(in super::super) groups: &'a [TypedGroupPlan],
    pub(in super::super) inputs: &'a [TypedGroupInput],
    pub(in super::super) outputs: &'a [TypedOutputPlan],
    pub(in super::super) input_rows: usize,
    pub(in super::super) node_id: &'a str,
}

impl BatchFastArgs<'_> {
    // Routing retains either one ID per row or the first verified cycle.
    // Serial execution includes any partial last cycle. Parallel lanes still
    // require whole cycles because they produce equal-length outputs.
    fn row_locals(&self) -> impl Iterator<Item = usize> {
        self.locals.iter().copied().cycle().take(self.input_rows)
    }
}

type FastHandler = fn(&mut StateTable, &BatchFastArgs<'_>) -> Result<Option<Vec<ArrayRef>>>;

pub(in super::super) fn try_fill_indicators_fast(
    table: &mut StateTable,
    args: &BatchFastArgs<'_>,
) -> Result<Option<Vec<ArrayRef>>> {
    const HANDLERS: [FastHandler; 6] = [
        try_fill_rsi,
        try_fill_atr,
        try_fill_macd,
        try_fill_lag1_f64,
        try_fill_cumulative_f64,
        try_fill_ewma,
    ];
    for handler in HANDLERS {
        if let Some(cols) = handler(table, args)? {
            return Ok(Some(cols));
        }
    }
    Ok(None)
}

fn match_rsi_plan<'a>(args: &'a BatchFastArgs<'_>) -> Option<(&'a Float64Array, &'a str, u64)> {
    let [TypedGroupPlan::Rsi { .. }] = args.groups else {
        return None;
    };
    let [TypedGroupInput::Rsi(input, field, period)] = args.inputs else {
        return None;
    };
    let [output] = args.outputs else {
        return None;
    };
    let ok = output.kind == TypedOutputKind::Rsi && output.storage == OutputStorage::Float64;
    ok.then_some((input, field.as_str(), *period))
}

fn save_rsi_kernels(
    table: &mut StateTable,
    resolved: &[EntityId],
    kernels: Vec<RsiKernel>,
) -> Result<()> {
    for (&entity, kernel) in resolved.iter().zip(kernels) {
        write_rsi(table, entity, 1, kernel)?;
    }
    Ok(())
}

fn eval_rsi_dispatch(
    kernels: &mut [RsiKernel],
    args: &BatchFastArgs<'_>,
    input: &Float64Array,
    field: &str,
    period: u64,
) -> Result<ArrayRef> {
    let lanes = parallel_lanes(args.resolved.len(), args.locals, args.input_rows);
    if lanes > 1 {
        eval_rsi_parallel(kernels, args, input, field, period, lanes)
    } else {
        eval_rsi_serial(kernels, args, input, field, period)
    }
}

fn try_fill_rsi(table: &mut StateTable, args: &BatchFastArgs<'_>) -> Result<Option<Vec<ArrayRef>>> {
    let Some((input, field, period)) = match_rsi_plan(args) else {
        return Ok(None);
    };
    let mut kernels = args
        .resolved
        .iter()
        .map(|&entity| read_rsi(table, entity, 1))
        .collect::<Result<Vec<_>>>()?;
    let array = eval_rsi_dispatch(&mut kernels, args, input, field, period)?;
    save_rsi_kernels(table, args.resolved, kernels)?;
    Ok(Some(vec![array]))
}

fn eval_rsi_serial(
    kernels: &mut [RsiKernel],
    args: &BatchFastArgs<'_>,
    input: &Float64Array,
    field: &str,
    period: u64,
) -> Result<ArrayRef> {
    let mut out = FloatOut::with_capacity(args.input_rows);
    let mut pos = args.positions.to_vec();
    for (row, local) in args.row_locals().enumerate() {
        let ordered = pos[local];
        pos[local] += 1;
        let sample = input.is_valid(row).then_some(input.value(row));
        let val = kernels[local].push(sample, period, field).map_err(|err| {
            ordered_error(
                err,
                EntityRow {
                    entity: args.resolved[local],
                    first: false,
                    ordered_position: ordered,
                    node_id: args.node_id,
                },
            )
        })?;
        out.push_opt(val);
    }
    Ok(out.finish())
}

#[derive(Clone, Copy)]
struct LaneCtx<'a> {
    entities: &'a [EntityId],
    base_pos: &'a [u64],
    width: usize,
    start: usize,
    ticks: usize,
    node_id: &'a str,
}

fn eval_rsi_parallel(
    kernels: &mut [RsiKernel],
    args: &BatchFastArgs<'_>,
    input: &Float64Array,
    field: &str,
    period: u64,
    lanes: usize,
) -> Result<ArrayRef> {
    let width = kernels.len();
    let stride = width / lanes;
    let ticks = args.input_rows / width;
    let lane_res = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(lanes);
        for (lane, chunk) in kernels.chunks_mut(stride).enumerate() {
            let start = lane * stride;
            let ctx = LaneCtx {
                entities: &args.resolved[start..start + stride],
                base_pos: &args.positions[start..start + stride],
                width,
                start,
                ticks,
                node_id: args.node_id,
            };
            handles.push(scope.spawn(move || run_rsi_lane(chunk, ctx, input, field, period)));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("rsi lane worker panicked"))
            .collect::<Vec<_>>()
    });
    let outs = pick_earliest_error(lane_res)?;
    Ok(interleave_float_lanes(&outs, stride, args.input_rows))
}

fn run_rsi_lane(
    kernels: &mut [RsiKernel],
    ctx: LaneCtx<'_>,
    input: &Float64Array,
    field: &str,
    period: u64,
) -> std::result::Result<FloatOut, (usize, CalcFlowError)> {
    let stride = kernels.len();
    let mut out = FloatOut::with_capacity(ctx.ticks * stride);
    for tick in 0..ctx.ticks {
        let row_base = tick * ctx.width + ctx.start;
        let tick_u64 = u64::try_from(tick).unwrap_or(u64::MAX);
        for (off, kernel) in kernels.iter_mut().enumerate() {
            let row = row_base + off;
            let sample = input.is_valid(row).then_some(input.value(row));
            let val = kernel.push(sample, period, field).map_err(|err| {
                let ordered = ctx.base_pos[off].saturating_add(tick_u64);
                (
                    row,
                    ordered_error(
                        err,
                        EntityRow {
                            entity: ctx.entities[off],
                            first: false,
                            ordered_position: ordered,
                            node_id: ctx.node_id,
                        },
                    ),
                )
            })?;
            out.push_opt(val);
        }
    }
    Ok(out)
}

fn match_atr_plan<'a>(
    args: &'a BatchFastArgs<'_>,
) -> Option<(&'a [Float64Array; 3], [&'a str; 3], u64)> {
    let [TypedGroupPlan::Atr { .. }] = args.groups else {
        return None;
    };
    let [TypedGroupInput::Atr(inputs, fields, period)] = args.inputs else {
        return None;
    };
    let [output] = args.outputs else {
        return None;
    };
    let ok = output.kind == TypedOutputKind::Atr && output.storage == OutputStorage::Float64;
    ok.then(|| (inputs, fields.each_ref().map(String::as_str), *period))
}

fn save_atr_kernels(
    table: &mut StateTable,
    resolved: &[EntityId],
    kernels: Vec<AtrKernel>,
) -> Result<()> {
    for (&entity, kernel) in resolved.iter().zip(kernels) {
        write_atr(table, entity, 1, kernel)?;
    }
    Ok(())
}

fn eval_atr_dispatch(
    kernels: &mut [AtrKernel],
    args: &BatchFastArgs<'_>,
    inputs: &[Float64Array; 3],
    fields: [&str; 3],
    period: u64,
) -> Result<ArrayRef> {
    let lanes = parallel_lanes(args.resolved.len(), args.locals, args.input_rows);
    if lanes > 1 {
        eval_atr_parallel(kernels, args, inputs, fields, period, lanes)
    } else {
        eval_atr_serial(kernels, args, inputs, fields, period)
    }
}

fn try_fill_atr(table: &mut StateTable, args: &BatchFastArgs<'_>) -> Result<Option<Vec<ArrayRef>>> {
    let Some((inputs, field_refs, period)) = match_atr_plan(args) else {
        return Ok(None);
    };
    let mut kernels = args
        .resolved
        .iter()
        .map(|&entity| read_atr(table, entity, 1))
        .collect::<Result<Vec<_>>>()?;
    let array = eval_atr_dispatch(&mut kernels, args, inputs, field_refs, period)?;
    save_atr_kernels(table, args.resolved, kernels)?;
    Ok(Some(vec![array]))
}

#[inline]
fn atr_sample(inputs: &[Float64Array; 3], dense: bool, row: usize) -> [Option<f64>; 3] {
    if dense {
        [
            Some(inputs[0].values()[row]),
            Some(inputs[1].values()[row]),
            Some(inputs[2].values()[row]),
        ]
    } else {
        [
            inputs[0].is_valid(row).then_some(inputs[0].value(row)),
            inputs[1].is_valid(row).then_some(inputs[1].value(row)),
            inputs[2].is_valid(row).then_some(inputs[2].value(row)),
        ]
    }
}

fn eval_atr_serial(
    kernels: &mut [AtrKernel],
    args: &BatchFastArgs<'_>,
    inputs: &[Float64Array; 3],
    fields: [&str; 3],
    period: u64,
) -> Result<ArrayRef> {
    let dense = inputs.iter().all(|a| a.null_count() == 0);
    let mut out = FloatOut::with_capacity(args.input_rows);
    let mut pos = args.positions.to_vec();
    for (row, local) in args.row_locals().enumerate() {
        let ordered = pos[local];
        pos[local] += 1;
        let val = kernels[local]
            .push(atr_sample(inputs, dense, row), period, fields)
            .map_err(|err| {
                ordered_error(
                    err,
                    EntityRow {
                        entity: args.resolved[local],
                        first: false,
                        ordered_position: ordered,
                        node_id: args.node_id,
                    },
                )
            })?;
        out.push_opt(val);
    }
    Ok(out.finish())
}

fn eval_atr_parallel(
    kernels: &mut [AtrKernel],
    args: &BatchFastArgs<'_>,
    inputs: &[Float64Array; 3],
    fields: [&str; 3],
    period: u64,
    lanes: usize,
) -> Result<ArrayRef> {
    let width = kernels.len();
    let stride = width / lanes;
    let ticks = args.input_rows / width;
    let lane_res = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(lanes);
        for (lane, chunk) in kernels.chunks_mut(stride).enumerate() {
            let start = lane * stride;
            let ctx = LaneCtx {
                entities: &args.resolved[start..start + stride],
                base_pos: &args.positions[start..start + stride],
                width,
                start,
                ticks,
                node_id: args.node_id,
            };
            handles.push(scope.spawn(move || run_atr_lane(chunk, ctx, inputs, fields, period)));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("atr lane worker panicked"))
            .collect::<Vec<_>>()
    });
    let outs = pick_earliest_error(lane_res)?;
    Ok(interleave_float_lanes(&outs, stride, args.input_rows))
}

fn run_atr_lane(
    kernels: &mut [AtrKernel],
    ctx: LaneCtx<'_>,
    inputs: &[Float64Array; 3],
    fields: [&str; 3],
    period: u64,
) -> std::result::Result<FloatOut, (usize, CalcFlowError)> {
    let stride = kernels.len();
    let dense = inputs.iter().all(|a| a.null_count() == 0);
    let mut out = FloatOut::with_capacity(ctx.ticks * stride);
    for tick in 0..ctx.ticks {
        let row_base = tick * ctx.width + ctx.start;
        let tick_u64 = u64::try_from(tick).unwrap_or(u64::MAX);
        for (off, kernel) in kernels.iter_mut().enumerate() {
            let row = row_base + off;
            let val = kernel
                .push(atr_sample(inputs, dense, row), period, fields)
                .map_err(|err| {
                    let ordered = ctx.base_pos[off].saturating_add(tick_u64);
                    (
                        row,
                        ordered_error(
                            err,
                            EntityRow {
                                entity: ctx.entities[off],
                                first: false,
                                ordered_position: ordered,
                                node_id: ctx.node_id,
                            },
                        ),
                    )
                })?;
            out.push_opt(val);
        }
    }
    Ok(out)
}

fn macd_output_component(output: &TypedOutputPlan) -> Option<usize> {
    let TypedOutputKind::Macd(comp) = output.kind else {
        return None;
    };
    (output.group == 0 && output.storage == OutputStorage::Float64 && comp < 3).then_some(comp)
}

fn match_macd_plan<'a>(
    args: &'a BatchFastArgs<'_>,
) -> Option<(&'a Float64Array, MacdParameters, Vec<usize>)> {
    let [TypedGroupPlan::Macd { options, .. }] = args.groups else {
        return None;
    };
    let [TypedGroupInput::Single(input)] = args.inputs else {
        return None;
    };
    let comps = args
        .outputs
        .iter()
        .map(macd_output_component)
        .collect::<Option<Vec<_>>>()?;
    Some((input, MacdParameters::new(*options), comps))
}

fn save_macd_kernels(
    table: &mut StateTable,
    resolved: &[EntityId],
    kernels: Vec<MacdKernel>,
) -> Result<()> {
    for (&entity, kernel) in resolved.iter().zip(kernels) {
        write_macd(table, entity, 1, kernel)?;
    }
    Ok(())
}

fn eval_macd_dispatch(
    kernels: &mut [MacdKernel],
    args: &BatchFastArgs<'_>,
    input: &Float64Array,
    params: &MacdParameters,
    comps: &[usize],
) -> Result<Vec<ArrayRef>> {
    let lanes = parallel_lanes(args.resolved.len(), args.locals, args.input_rows);
    if lanes > 1 {
        eval_macd_parallel(kernels, args, input, params, comps, lanes)
    } else {
        eval_macd_serial(kernels, args, input, params, comps)
    }
}

fn try_fill_macd(
    table: &mut StateTable,
    args: &BatchFastArgs<'_>,
) -> Result<Option<Vec<ArrayRef>>> {
    let Some((input, params, comps)) = match_macd_plan(args) else {
        return Ok(None);
    };
    let mut kernels = args
        .resolved
        .iter()
        .map(|&entity| read_macd(table, entity, 1))
        .collect::<Result<Vec<_>>>()?;
    let arrays = eval_macd_dispatch(&mut kernels, args, input, &params, &comps)?;
    save_macd_kernels(table, args.resolved, kernels)?;
    Ok(Some(arrays))
}

fn eval_macd_serial(
    kernels: &mut [MacdKernel],
    args: &BatchFastArgs<'_>,
    input: &Float64Array,
    params: &MacdParameters,
    comps: &[usize],
) -> Result<Vec<ArrayRef>> {
    let mut outs: Vec<FloatOut> = (0..comps.len())
        .map(|_| FloatOut::with_capacity(args.input_rows))
        .collect();
    for (row, local) in args.row_locals().enumerate() {
        let sample = input.is_valid(row).then_some(input.value(row));
        let vals = kernels[local].push(sample, params)?;
        for (out, &comp) in outs.iter_mut().zip(comps) {
            out.push_opt(vals[comp]);
        }
    }
    Ok(outs.into_iter().map(FloatOut::finish).collect())
}

fn eval_macd_parallel(
    kernels: &mut [MacdKernel],
    args: &BatchFastArgs<'_>,
    input: &Float64Array,
    params: &MacdParameters,
    comps: &[usize],
    lanes: usize,
) -> Result<Vec<ArrayRef>> {
    let width = kernels.len();
    let stride = width / lanes;
    let ticks = args.input_rows / width;
    let lane_res = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(lanes);
        for (lane, chunk) in kernels.chunks_mut(stride).enumerate() {
            let start = lane * stride;
            handles
                .push(scope.spawn(move || {
                    run_macd_lane(chunk, input, params, comps, width, start, ticks)
                }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("macd lane worker panicked"))
            .collect::<Vec<_>>()
    });
    let lane_vecs = pick_earliest_error(lane_res)?;
    let mut arrays = Vec::with_capacity(comps.len());
    for col_idx in 0..comps.len() {
        let col_lanes: Vec<&FloatOut> = lane_vecs.iter().map(|v| &v[col_idx]).collect();
        arrays.push(interleave_float_refs(&col_lanes, stride, args.input_rows));
    }
    Ok(arrays)
}

fn run_macd_lane(
    kernels: &mut [MacdKernel],
    input: &Float64Array,
    params: &MacdParameters,
    comps: &[usize],
    width: usize,
    start: usize,
    ticks: usize,
) -> std::result::Result<Vec<FloatOut>, (usize, CalcFlowError)> {
    let stride = kernels.len();
    let mut outs: Vec<FloatOut> = (0..comps.len())
        .map(|_| FloatOut::with_capacity(ticks * stride))
        .collect();
    for tick in 0..ticks {
        let row_base = tick * width + start;
        for (off, kernel) in kernels.iter_mut().enumerate() {
            let row = row_base + off;
            let sample = input.is_valid(row).then_some(input.value(row));
            let vals = kernel.push(sample, params).map_err(|err| (row, err))?;
            for (out, &comp) in outs.iter_mut().zip(comps) {
                out.push_opt(vals[comp]);
            }
        }
    }
    Ok(outs)
}

fn interleave_float_refs(lane_outputs: &[&FloatOut], stride: usize, total_rows: usize) -> ArrayRef {
    let any_nulls = lane_outputs.iter().any(|out| out.valid.is_some());
    if !any_nulls && lane_outputs.len() >= 2 && total_rows >= 250_000 {
        let slices: Vec<&[f64]> = lane_outputs
            .iter()
            .map(|out| out.values.as_slice())
            .collect();
        return interleave_f64_dense_parallel(&slices, stride, total_rows);
    }
    let mut values = Vec::with_capacity(total_rows);
    let mut valid = any_nulls.then(|| BooleanBufferBuilder::new(total_rows));
    let ticks = lane_outputs[0].values.len() / stride;
    for tick in 0..ticks {
        let start = tick * stride;
        let end = start + stride;
        for lane in lane_outputs {
            values.extend_from_slice(&lane.values[start..end]);
            if let Some(mask) = &mut valid {
                append_lane_mask(mask, lane.valid.as_ref(), start, end);
            }
        }
    }
    let nulls = valid.map(|mut mask| NullBuffer::new(mask.finish()));
    Arc::new(Float64Array::new(values.into(), nulls))
}

fn is_lag1_f64_group(group: &TypedGroupPlan) -> bool {
    matches!(
        group,
        TypedGroupPlan::Lag {
            periods: 1,
            storage: OutputStorage::Float64,
            ..
        }
    )
}

fn lag1_output_is_delta(output: &TypedOutputPlan) -> Option<bool> {
    if output.storage != OutputStorage::Float64 {
        return None;
    }
    match output.kind {
        TypedOutputKind::Lag => Some(false),
        TypedOutputKind::Delta => Some(true),
        _ => None,
    }
}

fn match_lag1_plan<'a>(args: &'a BatchFastArgs<'_>) -> Option<(&'a Float64Array, Vec<bool>)> {
    if args.groups.is_empty() || !args.groups.iter().all(is_lag1_f64_group) {
        return None;
    }
    let TypedGroupInput::Single(input) = args.inputs.first()? else {
        return None;
    };
    let is_delta = args
        .outputs
        .iter()
        .map(lag1_output_is_delta)
        .collect::<Option<Vec<_>>>()?;
    Some((input, is_delta))
}

fn try_fill_lag1_f64(
    table: &mut StateTable,
    args: &BatchFastArgs<'_>,
) -> Result<Option<Vec<ArrayRef>>> {
    let Some((input, is_delta)) = match_lag1_plan(args) else {
        return Ok(None);
    };
    let mut prev = args
        .resolved
        .iter()
        .map(|&entity| table.f64_lag(0, entity, 1))
        .collect::<Result<Vec<_>>>()?;
    let lanes = parallel_lanes_min(args.resolved.len(), args.locals, args.input_rows, 262_144);
    let arrays = if lanes > 1 {
        eval_lag1_parallel(&mut prev, args, input, &is_delta, lanes)
    } else {
        eval_lag1_serial(&mut prev, args, input, &is_delta)
    };
    for (&entity, &last) in args.resolved.iter().zip(&prev) {
        table.push_f64(0, entity, last)?;
    }
    Ok(Some(arrays))
}

#[inline]
fn emit_lag1_row(
    outs: &mut [FloatOut],
    is_delta: &[bool],
    reference: Option<f64>,
    current: Option<f64>,
) {
    for (out, &delta) in outs.iter_mut().zip(is_delta) {
        let val = if delta {
            current.zip(reference).map(|(c, r)| c - r)
        } else {
            reference
        };
        out.push_opt(val);
    }
}

fn eval_lag1_serial(
    prev: &mut [Option<f64>],
    args: &BatchFastArgs<'_>,
    input: &Float64Array,
    is_delta: &[bool],
) -> Vec<ArrayRef> {
    let mut outs: Vec<FloatOut> = (0..is_delta.len())
        .map(|_| FloatOut::with_capacity(args.input_rows))
        .collect();
    for (row, local) in args.row_locals().enumerate() {
        let current = input.is_valid(row).then_some(input.value(row));
        let reference = prev[local];
        prev[local] = current;
        emit_lag1_row(&mut outs, is_delta, reference, current);
    }
    outs.into_iter().map(FloatOut::finish).collect()
}

fn eval_lag1_parallel(
    prev: &mut [Option<f64>],
    args: &BatchFastArgs<'_>,
    input: &Float64Array,
    is_delta: &[bool],
    lanes: usize,
) -> Vec<ArrayRef> {
    let width = prev.len();
    let stride = width / lanes;
    let ticks = args.input_rows / width;
    let lane_vecs = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(lanes);
        for (lane, chunk) in prev.chunks_mut(stride).enumerate() {
            let start = lane * stride;
            handles.push(scope.spawn(move || {
                let mut outs: Vec<FloatOut> = (0..is_delta.len())
                    .map(|_| FloatOut::with_capacity(ticks * stride))
                    .collect();
                for tick in 0..ticks {
                    let row_base = tick * width + start;
                    for (off, slot) in chunk.iter_mut().enumerate() {
                        let row = row_base + off;
                        let current = input.is_valid(row).then_some(input.value(row));
                        let reference = *slot;
                        *slot = current;
                        emit_lag1_row(&mut outs, is_delta, reference, current);
                    }
                }
                outs
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("lag1 lane worker panicked"))
            .collect::<Vec<_>>()
    });
    (0..is_delta.len())
        .map(|col_idx| {
            let col_lanes: Vec<&FloatOut> = lane_vecs.iter().map(|v| &v[col_idx]).collect();
            interleave_float_refs(&col_lanes, stride, args.input_rows)
        })
        .collect()
}

#[derive(Clone, Copy)]
struct CumGroupSpec<'a> {
    statistic: Statistic,
    input: &'a Float64Array,
}

fn collect_cum_f64_groups<'a>(args: &'a BatchFastArgs<'_>) -> Option<Vec<CumGroupSpec<'a>>> {
    if args.groups.is_empty()
        || !args
            .outputs
            .iter()
            .all(|o| o.storage == OutputStorage::Float64)
    {
        return None;
    }
    let mut specs = Vec::with_capacity(args.groups.len());
    for (group, input) in args.groups.iter().zip(args.inputs) {
        let (
            TypedGroupPlan::Cumulative {
                statistic,
                storage: OutputStorage::Float64,
                ..
            },
            TypedGroupInput::Single(arr),
        ) = (group, input)
        else {
            return None;
        };
        specs.push(CumGroupSpec {
            statistic: *statistic,
            input: arr,
        });
    }
    Some(specs)
}

fn load_cum_states(
    table: &StateTable,
    resolved: &[EntityId],
    specs: &[CumGroupSpec<'_>],
    bases: &[usize],
) -> Result<Vec<Vec<TypedCumulativeState>>> {
    specs
        .iter()
        .zip(bases)
        .map(|(spec, &base)| {
            resolved
                .iter()
                .map(|&entity| {
                    read_cumulative(table, entity, base, spec.statistic, OutputStorage::Float64)
                })
                .collect()
        })
        .collect()
}

fn save_cum_states(
    table: &mut StateTable,
    resolved: &[EntityId],
    bases: &[usize],
    states: Vec<Vec<TypedCumulativeState>>,
) -> Result<()> {
    for (base, group_states) in bases.iter().copied().zip(states) {
        for (&entity, summary) in resolved.iter().zip(group_states) {
            write_fields(table, entity, base, &summary.accumulator.columns())?;
        }
    }
    Ok(())
}

fn eval_cum_dispatch(
    states: &mut [Vec<TypedCumulativeState>],
    specs: &[CumGroupSpec<'_>],
    args: &BatchFastArgs<'_>,
) -> Result<Vec<ArrayRef>> {
    let lanes = parallel_lanes(args.resolved.len(), args.locals, args.input_rows);
    if lanes > 1 {
        eval_cum_parallel(states, specs, args, lanes)
    } else {
        eval_cum_serial(states, specs, args)
    }
}

fn try_fill_cumulative_f64(
    table: &mut StateTable,
    args: &BatchFastArgs<'_>,
) -> Result<Option<Vec<ArrayRef>>> {
    let Some(specs) = collect_cum_f64_groups(args) else {
        return Ok(None);
    };
    let bases: Vec<usize> = (0..args.groups.len())
        .map(|idx| column_base(args.groups, idx))
        .collect();
    let mut states = load_cum_states(table, args.resolved, &specs, &bases)?;
    let arrays = eval_cum_dispatch(&mut states, &specs, args)?;
    save_cum_states(table, args.resolved, &bases, states)?;
    Ok(Some(arrays))
}

#[inline]
fn update_cum_f64(
    summary: &mut TypedCumulativeState,
    spec: CumGroupSpec<'_>,
    row: usize,
    node_id: &str,
) -> Result<()> {
    if let Some(v) = valid_float64(spec.input, row, false) {
        summary.accumulator.add_numeric(
            NumericValue::Float(v.to_bits()),
            spec.statistic,
            node_id,
        )?;
    }
    Ok(())
}

#[inline]
fn step_cum_row(
    states: &mut [Vec<TypedCumulativeState>],
    specs: &[CumGroupSpec<'_>],
    args: &BatchFastArgs<'_>,
    local: usize,
    row: usize,
    outs: &mut [FloatOut],
) -> Result<()> {
    for (g_idx, spec) in specs.iter().enumerate() {
        update_cum_f64(&mut states[g_idx][local], *spec, row, args.node_id)?;
    }
    for (out, plan) in outs.iter_mut().zip(args.outputs) {
        let val = states[plan.group][local].accumulator.float_readout(
            specs[plan.group].statistic,
            plan.min_periods,
            plan.ddof,
        )?;
        out.push_opt(val);
    }
    Ok(())
}

fn eval_cum_serial(
    states: &mut [Vec<TypedCumulativeState>],
    specs: &[CumGroupSpec<'_>],
    args: &BatchFastArgs<'_>,
) -> Result<Vec<ArrayRef>> {
    let mut outs: Vec<FloatOut> = (0..args.outputs.len())
        .map(|_| FloatOut::with_capacity(args.input_rows))
        .collect();
    for (row, local) in args.row_locals().enumerate() {
        step_cum_row(states, specs, args, local, row, &mut outs)?;
    }
    Ok(outs.into_iter().map(FloatOut::finish).collect())
}

fn split_cum_lanes(
    states: &mut [Vec<TypedCumulativeState>],
    lanes: usize,
    stride: usize,
) -> Vec<Vec<Vec<TypedCumulativeState>>> {
    let mut lane_states: Vec<Vec<Vec<TypedCumulativeState>>> = (0..lanes)
        .map(|_| Vec::with_capacity(states.len()))
        .collect();
    for group_vec in states.iter_mut() {
        let mut drained = std::mem::take(group_vec).into_iter();
        for lane in &mut lane_states {
            lane.push(drained.by_ref().take(stride).collect());
        }
    }
    lane_states
}

fn rejoin_cum_lanes(
    states: &mut [Vec<TypedCumulativeState>],
    lane_states: Vec<Vec<Vec<TypedCumulativeState>>>,
) {
    for lane in lane_states {
        for (g_idx, chunk) in lane.into_iter().enumerate() {
            states[g_idx].extend(chunk);
        }
    }
}

fn eval_cum_parallel(
    states: &mut [Vec<TypedCumulativeState>],
    specs: &[CumGroupSpec<'_>],
    args: &BatchFastArgs<'_>,
    lanes: usize,
) -> Result<Vec<ArrayRef>> {
    let width = args.resolved.len();
    let stride = width / lanes;
    let ticks = args.input_rows / width;
    let mut lane_states = split_cum_lanes(states, lanes, stride);
    let lane_res = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(lanes);
        for (lane_idx, lane_group_states) in lane_states.iter_mut().enumerate() {
            let start = lane_idx * stride;
            let outputs = args.outputs;
            let node_id = args.node_id;
            handles.push(scope.spawn(move || {
                run_cum_lane(
                    lane_group_states,
                    specs,
                    outputs,
                    width,
                    start,
                    ticks,
                    node_id,
                )
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("cumulative lane worker panicked"))
            .collect::<Vec<_>>()
    });
    rejoin_cum_lanes(states, lane_states);
    let lane_vecs = pick_earliest_error(lane_res)?;
    let arrays = (0..args.outputs.len())
        .map(|col_idx| {
            let col_lanes: Vec<&FloatOut> = lane_vecs.iter().map(|v| &v[col_idx]).collect();
            interleave_float_refs(&col_lanes, stride, args.input_rows)
        })
        .collect();
    Ok(arrays)
}

fn run_cum_lane(
    lane_states: &mut [Vec<TypedCumulativeState>],
    specs: &[CumGroupSpec<'_>],
    outputs: &[TypedOutputPlan],
    width: usize,
    start: usize,
    ticks: usize,
    node_id: &str,
) -> std::result::Result<Vec<FloatOut>, (usize, CalcFlowError)> {
    let stride = lane_states[0].len();
    let mut outs: Vec<FloatOut> = (0..outputs.len())
        .map(|_| FloatOut::with_capacity(ticks * stride))
        .collect();
    for tick in 0..ticks {
        let row_base = tick * width + start;
        for (off, row) in (row_base..row_base + stride).enumerate() {
            for (g_idx, spec) in specs.iter().enumerate() {
                update_cum_f64(&mut lane_states[g_idx][off], *spec, row, node_id)
                    .map_err(|err| (row, err))?;
            }
            for (out, plan) in outs.iter_mut().zip(outputs) {
                let val = lane_states[plan.group][off]
                    .accumulator
                    .float_readout(specs[plan.group].statistic, plan.min_periods, plan.ddof)
                    .map_err(|err| (row, err))?;
                out.push_opt(val);
            }
        }
    }
    Ok(outs)
}

const F64_EXP_MASK: u64 = 0x7ff0_0000_0000_0000;

#[inline]
fn all_finite_f64(values: &[f64]) -> bool {
    values
        .iter()
        .all(|v| (v.to_bits() & F64_EXP_MASK) != F64_EXP_MASK)
}

fn match_ewma_plan<'a>(args: &'a BatchFastArgs<'_>) -> Option<(TypedEwmaState, &'a Float64Array)> {
    let [
        TypedGroupPlan::Ewma {
            alpha, cumulative, ..
        },
    ] = args.groups
    else {
        return None;
    };
    let [TypedGroupInput::Single(input)] = args.inputs else {
        return None;
    };
    let ok = !args.outputs.is_empty()
        && args.outputs.iter().all(|o| {
            o.group == 0 && o.kind == TypedOutputKind::Ewma && o.storage == OutputStorage::Float64
        });
    ok.then(|| (TypedEwmaState::new(*alpha, *cumulative), input))
}

fn try_fill_ewma(
    table: &mut StateTable,
    args: &BatchFastArgs<'_>,
) -> Result<Option<Vec<ArrayRef>>> {
    let Some((seed, input)) = match_ewma_plan(args) else {
        return Ok(None);
    };
    let mut states = args
        .resolved
        .iter()
        .map(|&entity| seed.load(table, entity, 1))
        .collect::<Result<Vec<_>>>()?;
    let arrays = eval_ewma_dispatch(&mut states, args, input)?;
    save_ewma_states(table, args.resolved, states)?;
    Ok(Some(arrays))
}

fn eval_ewma_dispatch(
    states: &mut [TypedEwmaState],
    args: &BatchFastArgs<'_>,
    input: &Float64Array,
) -> Result<Vec<ArrayRef>> {
    let lanes = parallel_lanes_min(args.resolved.len(), args.locals, args.input_rows, 250_000);
    if lanes > 1 {
        eval_ewma_parallel(states, args, input, lanes)
    } else {
        eval_ewma_serial(states, args, input)
    }
}

fn ewma_dense_count(states: &[TypedEwmaState], min_periods: u64, ticks: usize) -> Option<u64> {
    let first = states.first()?;
    if first.valid_count == 0
        || first.valid_count < min_periods
        || first.alpha.to_bits() == 1.0_f64.to_bits()
    {
        return None;
    }
    let ticks_u64 = u64::try_from(ticks).ok()?;
    first.valid_count.checked_add(ticks_u64)?;
    let uniform_finite = states
        .iter()
        .all(|s| s.valid_count == first.valid_count && s.value.is_finite());
    uniform_finite.then_some(first.valid_count)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "cumulative mean uses the released Float64 sample count conversion"
)]
#[inline]
fn step_ewma_vals_tick(
    vals: &mut [f64],
    src: &[f64],
    next_count: u64,
    cumulative: bool,
    alpha: f64,
    out: &mut Vec<f64>,
) {
    if cumulative {
        let denom = next_count as f64;
        for (v, &sample) in vals.iter_mut().zip(src) {
            let diff = sample - *v;
            *v = if diff.is_finite() {
                *v + diff / denom
            } else {
                let w = 1.0 / denom;
                *v * (1.0 - w) + sample * w
            };
        }
    } else {
        for (v, &sample) in vals.iter_mut().zip(src) {
            *v += alpha * (sample - *v);
        }
    }
    out.extend_from_slice(vals);
}

fn ewma_chunked_start_count(
    states: &[TypedEwmaState],
    min_periods: u64,
    ticks: usize,
) -> Option<(u64, bool)> {
    if let Some(count) = ewma_dense_count(states, min_periods, ticks) {
        return Some((count, false));
    }
    let first = states.first()?;
    if first.valid_count == 0
        && min_periods <= 1
        && first.alpha.to_bits() != 1.0_f64.to_bits()
        && states.iter().all(|s| s.valid_count == 0)
    {
        return Some((0, true));
    }
    None
}

fn fill_ewma_block(
    vals: &mut [f64],
    values: &[f64],
    geom: (usize, usize, usize, usize),
    cur_count: &mut u64,
    params: (bool, f64, bool),
) -> Option<Vec<f64>> {
    let (width, start, t_start, t_end) = geom;
    let (cumulative, alpha, seed_first) = params;
    let stride = vals.len();
    let mut block = Vec::with_capacity((t_end - t_start) * stride);
    let loop_start = if seed_first {
        let src = &values[start..start + stride];
        if !all_finite_f64(src) {
            return None;
        }
        vals.copy_from_slice(src);
        *cur_count = 1;
        block.extend_from_slice(vals);
        1
    } else {
        t_start
    };
    for tick in loop_start..t_end {
        let src = &values[tick * width + start..][..stride];
        if !all_finite_f64(src) {
            return None;
        }
        *cur_count += 1;
        step_ewma_vals_tick(vals, src, *cur_count, cumulative, alpha, &mut block);
    }
    Some(block)
}

fn run_ewma_lane_blocks(
    states: &mut [TypedEwmaState],
    values: &[f64],
    geom: (usize, usize, usize, usize),
    min_periods: u64,
) -> Option<Vec<Vec<f64>>> {
    let (width, start, ticks, chunk_ticks) = geom;
    let (mut cur_count, seed_first_tick) = ewma_chunked_start_count(states, min_periods, ticks)?;
    let alpha = states[0].alpha;
    let cumulative = states[0].cumulative;
    let mut vals: Vec<f64> = states.iter().map(|s| s.value).collect();
    let mut blocks = Vec::with_capacity(ticks.div_ceil(chunk_ticks));
    for t_start in (0..ticks).step_by(chunk_ticks) {
        let t_end = (t_start + chunk_ticks).min(ticks);
        let block = fill_ewma_block(
            &mut vals,
            values,
            (width, start, t_start, t_end),
            &mut cur_count,
            (cumulative, alpha, t_start == 0 && seed_first_tick),
        )?;
        blocks.push(block);
    }
    for (state, val) in states.iter_mut().zip(vals) {
        state.value = val;
        state.valid_count = cur_count;
    }
    Some(blocks)
}

fn run_ewma_chunked_lanes(
    trial: &mut [TypedEwmaState],
    values: &[f64],
    geom: (usize, usize, usize, usize),
    min_periods: u64,
    lanes: usize,
) -> Option<Vec<Vec<Vec<f64>>>> {
    let (width, stride, ticks, chunk_ticks) = geom;
    let lane_res: Vec<Option<Vec<Vec<f64>>>> = std::thread::scope(|scope| {
        let mut iter = trial.chunks_mut(stride).enumerate();
        let (_, first_chunk) = iter.next().expect("lanes >= 2");
        let handles: Vec<_> = iter
            .map(|(lane_idx, chunk)| {
                scope.spawn(move || {
                    run_ewma_lane_blocks(
                        chunk,
                        values,
                        (width, lane_idx * stride, ticks, chunk_ticks),
                        min_periods,
                    )
                })
            })
            .collect();
        let mut out = Vec::with_capacity(lanes);
        out.push(run_ewma_lane_blocks(
            first_chunk,
            values,
            (width, 0, ticks, chunk_ticks),
            min_periods,
        ));
        for h in handles {
            out.push(h.join().expect("ewma chunk worker panicked"));
        }
        out
    });
    lane_res.into_iter().collect()
}

type ChunkSlot = Mutex<Option<(Range<usize>, Vec<ArrayRef>)>>;

fn interleave_ewma_blocks_parallel(
    lane_blocks: &[Vec<Vec<f64>>],
    width: usize,
    stride: usize,
    ticks: usize,
    chunk_ticks: usize,
    lanes: usize,
) -> super::super::super::ChunkedColumns {
    let block_count = lane_blocks[0].len();
    let next = AtomicUsize::new(0);
    let slots: Vec<ChunkSlot> = (0..block_count).map(|_| Mutex::new(None)).collect();
    let workers = lanes.min(block_count).max(1);
    let run_worker = || loop {
        let b_idx = next.fetch_add(1, Ordering::Relaxed);
        if b_idx >= block_count {
            break;
        }
        let t_start = b_idx * chunk_ticks;
        let t_end = (t_start + chunk_ticks).min(ticks);
        let b_ticks = t_end - t_start;
        let mut out = Vec::with_capacity(b_ticks * width);
        for local_t in 0..b_ticks {
            let src_start = local_t * stride;
            let src_end = src_start + stride;
            for lane in lane_blocks {
                out.extend_from_slice(&lane[b_idx][src_start..src_end]);
            }
        }
        let arr: ArrayRef = Arc::new(Float64Array::new(out.into(), None));
        *slots[b_idx].lock().expect("ewma chunk slot lock") =
            Some((t_start * width..t_end * width, vec![arr]));
    };
    std::thread::scope(|scope| {
        let handles: Vec<_> = (1..workers).map(|_| scope.spawn(run_worker)).collect();
        run_worker();
        for handle in handles {
            let _ = handle.join();
        }
    });
    slots
        .into_iter()
        .map(|s| s.into_inner().expect("ewma slot").expect("ewma filled"))
        .collect()
}

fn ewma_chunked_plan<'a>(
    args: &'a BatchFastArgs<'a>,
) -> Option<(TypedEwmaState, &'a Float64Array, usize)> {
    if args.outputs.len() != 1 || args.input_rows <= OUTPUT_CHUNK_ROWS {
        return None;
    }
    let (seed, input) = match_ewma_plan(args)?;
    if input.null_count() != 0 {
        return None;
    }
    let lanes = parallel_lanes_min(args.resolved.len(), args.locals, args.input_rows, 250_000);
    (lanes >= 2).then_some((seed, input, lanes))
}

pub(in crate::operator::rolling::kernel::slab) fn try_fill_ewma_chunked(
    table: &mut StateTable,
    args: &BatchFastArgs<'_>,
) -> Result<Option<super::super::super::ChunkedColumns>> {
    let Some((seed, input, lanes)) = ewma_chunked_plan(args) else {
        return Ok(None);
    };
    let mut trial = args
        .resolved
        .iter()
        .map(|&entity| seed.load(table, entity, 1))
        .collect::<Result<Vec<_>>>()?;
    let width = trial.len();
    let stride = width / lanes;
    let ticks = args.input_rows / width;
    let chunk_ticks = (OUTPUT_CHUNK_ROWS / width).max(1);
    let Some(lane_blocks) = run_ewma_chunked_lanes(
        &mut trial,
        input.values(),
        (width, stride, ticks, chunk_ticks),
        args.outputs[0].min_periods,
        lanes,
    ) else {
        return Ok(None);
    };
    let chunks =
        interleave_ewma_blocks_parallel(&lane_blocks, width, stride, ticks, chunk_ticks, lanes);
    save_ewma_states(table, args.resolved, trial)?;
    Ok(Some(chunks))
}

fn run_ewma_dense_burst(
    states: &mut [TypedEwmaState],
    values: &[f64],
    geom: (usize, usize, usize),
    tick: &mut usize,
    mut count: u64,
    out: &mut Vec<f64>,
) {
    let (width, start, ticks) = geom;
    let stride = states.len();
    let alpha = states[0].alpha;
    let cumulative = states[0].cumulative;
    let mut vals: Vec<f64> = states.iter().map(|s| s.value).collect();
    while *tick < ticks {
        let src = &values[*tick * width + start..][..stride];
        if !all_finite_f64(src) {
            break;
        }
        count += 1;
        step_ewma_vals_tick(&mut vals, src, count, cumulative, alpha, out);
        *tick += 1;
    }
    for (state, val) in states.iter_mut().zip(vals) {
        state.value = val;
        state.valid_count = count;
    }
}

fn step_ewma_scalar_tick(
    states: &mut [TypedEwmaState],
    input: &Float64Array,
    row_base: usize,
    outputs: &[TypedOutputPlan],
    node_id: &str,
    outs: &mut [FloatOut],
) -> std::result::Result<(), (usize, CalcFlowError)> {
    for (off, state) in states.iter_mut().enumerate() {
        let row = row_base + off;
        state
            .update(valid_float64(input, row, false), node_id)
            .map_err(|err| (row, err))?;
        for (out, plan) in outs.iter_mut().zip(outputs) {
            out.push_opt((state.valid_count >= plan.min_periods).then_some(state.value));
        }
    }
    Ok(())
}

fn run_ewma_single_dense_lane(
    states: &mut [TypedEwmaState],
    input: &Float64Array,
    width: usize,
    start: usize,
    ticks: usize,
    output: TypedOutputPlan,
    node_id: &str,
) -> std::result::Result<FloatOut, (usize, CalcFlowError)> {
    let stride = states.len();
    let values = input.values();
    let mut out = FloatOut::with_capacity(ticks * stride);
    let mut tick = 0_usize;
    while tick < ticks {
        if out.valid.is_none()
            && let Some(count) = ewma_dense_count(states, output.min_periods, ticks - tick)
        {
            run_ewma_dense_burst(
                states,
                values,
                (width, start, ticks),
                &mut tick,
                count,
                &mut out.values,
            );
            if tick == ticks {
                break;
            }
        }
        step_ewma_scalar_tick(
            states,
            input,
            tick * width + start,
            std::slice::from_ref(&output),
            node_id,
            std::slice::from_mut(&mut out),
        )?;
        tick += 1;
    }
    Ok(out)
}

fn run_ewma_lane(
    states: &mut [TypedEwmaState],
    input: &Float64Array,
    outputs: &[TypedOutputPlan],
    width: usize,
    start: usize,
    ticks: usize,
    node_id: &str,
) -> std::result::Result<Vec<FloatOut>, (usize, CalcFlowError)> {
    if let [output] = outputs
        && input.null_count() == 0
    {
        return run_ewma_single_dense_lane(states, input, width, start, ticks, *output, node_id)
            .map(|out| vec![out]);
    }
    let stride = states.len();
    let mut outs: Vec<FloatOut> = (0..outputs.len())
        .map(|_| FloatOut::with_capacity(ticks * stride))
        .collect();
    for tick in 0..ticks {
        step_ewma_scalar_tick(
            states,
            input,
            tick * width + start,
            outputs,
            node_id,
            &mut outs,
        )?;
    }
    Ok(outs)
}

fn eval_ewma_periodic_serial(
    states: &mut [TypedEwmaState],
    args: &BatchFastArgs<'_>,
    input: &Float64Array,
) -> Result<Vec<ArrayRef>> {
    let width = states.len();
    let ticks = args.input_rows / width;
    let rem = args.input_rows % width;
    let mut outs = run_ewma_lane(states, input, args.outputs, width, 0, ticks, args.node_id)
        .map_err(|(_, err)| err)?;
    if rem > 0 {
        step_ewma_scalar_tick(
            &mut states[..rem],
            input,
            ticks * width,
            args.outputs,
            args.node_id,
            &mut outs,
        )
        .map_err(|(_, err)| err)?;
    }
    Ok(outs.into_iter().map(FloatOut::finish).collect())
}

fn eval_ewma_serial(
    states: &mut [TypedEwmaState],
    args: &BatchFastArgs<'_>,
    input: &Float64Array,
) -> Result<Vec<ArrayRef>> {
    let width = states.len();
    if width > 0 && args.locals.len() == width && args.input_rows > width {
        return eval_ewma_periodic_serial(states, args, input);
    }
    let mut outs: Vec<FloatOut> = (0..args.outputs.len())
        .map(|_| FloatOut::with_capacity(args.input_rows))
        .collect();
    for (row, local) in args.row_locals().enumerate() {
        let state = &mut states[local];
        state.update(valid_float64(input, row, false), args.node_id)?;
        for (out, plan) in outs.iter_mut().zip(args.outputs) {
            out.push_opt((state.valid_count >= plan.min_periods).then_some(state.value));
        }
    }
    Ok(outs.into_iter().map(FloatOut::finish).collect())
}

fn eval_ewma_parallel(
    states: &mut [TypedEwmaState],
    args: &BatchFastArgs<'_>,
    input: &Float64Array,
    lanes: usize,
) -> Result<Vec<ArrayRef>> {
    let width = states.len();
    let stride = width / lanes;
    let ticks = args.input_rows / width;
    let lane_res =
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(lanes);
            for (lane_idx, chunk) in states.chunks_mut(stride).enumerate() {
                let start = lane_idx * stride;
                let outputs = args.outputs;
                let node_id = args.node_id;
                handles.push(scope.spawn(move || {
                    run_ewma_lane(chunk, input, outputs, width, start, ticks, node_id)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("ewma lane worker panicked"))
                .collect::<Vec<_>>()
        });
    let lane_vecs = pick_earliest_error(lane_res)?;
    let arrays = (0..args.outputs.len())
        .map(|col_idx| {
            let col_lanes: Vec<&FloatOut> = lane_vecs.iter().map(|v| &v[col_idx]).collect();
            interleave_float_refs(&col_lanes, stride, args.input_rows)
        })
        .collect();
    Ok(arrays)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::{
        array::{ArrayRef, Float64Array, StringArray, TimestampMicrosecondArray, UInt64Array},
        compute::concat_batches,
        datatypes::{DataType, Field, Schema, TimeUnit},
        record_batch::RecordBatch,
    };
    use serde_json::json;

    use crate::{
        Batch, BatchMetadata, CancellationToken, EdgeCollector, EventTime, OperatorMetadata,
        RollingOperator, RollingSpec, StreamJobContext, StreamOperator, StreamOperatorContext,
    };

    #[derive(Clone, Copy)]
    struct BatchSpec {
        rows: usize,
        entities: usize,
        start_row: usize,
        with_nulls: bool,
        infs: &'static [usize],
    }

    fn ohlc_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("sym", DataType::Utf8, false),
            Field::new("seq", DataType::UInt64, false),
            Field::new("px", DataType::Float64, true),
            Field::new("hi", DataType::Float64, true),
            Field::new("lo", DataType::Float64, true),
        ]))
    }

    fn sample_price(spec: BatchSpec, row: usize) -> Option<f64> {
        if spec.infs.contains(&row) {
            return Some(f64::INFINITY);
        }
        let abs = spec.start_row + row;
        let null_row = spec.with_nulls && abs.is_multiple_of(313);
        let base = 50.0 + f64::from(u32::try_from((abs * 29) % 500).unwrap()) * 0.1;
        (!null_row).then_some(base)
    }

    fn ohlc_batch(schema: &Arc<Schema>, spec: BatchSpec) -> (Batch, EventTime) {
        let keys: Vec<String> = (0..spec.entities).map(|e| format!("E{e:02}")).collect();
        let mut ts = Vec::with_capacity(spec.rows);
        let mut syms = Vec::with_capacity(spec.rows);
        let mut seqs = Vec::with_capacity(spec.rows);
        let mut px = Vec::with_capacity(spec.rows);
        let mut hi = Vec::with_capacity(spec.rows);
        let mut lo = Vec::with_capacity(spec.rows);
        for row in 0..spec.rows {
            let abs = spec.start_row + row;
            ts.push(
                1_700_000_000_000_000_i64 + i64::try_from(abs / spec.entities).unwrap() * 1_000,
            );
            syms.push(keys[abs % spec.entities].as_str());
            seqs.push(u64::try_from(abs).unwrap());
            let base = sample_price(spec, row);
            px.push(base);
            hi.push(base.map(|v| v + 1.5));
            lo.push(base.map(|v| v - 1.5));
        }
        let max_ts = *ts.last().unwrap_or(&1_700_000_000_000_000);
        let rec = RecordBatch::try_new(
            Arc::clone(schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(ts).with_timezone("UTC")) as ArrayRef,
                Arc::new(StringArray::from(syms)),
                Arc::new(UInt64Array::from(seqs)),
                Arc::new(Float64Array::from(px)),
                Arc::new(Float64Array::from(hi)),
                Arc::new(Float64Array::from(lo)),
            ],
        )
        .unwrap();
        (
            Batch::table(vec![rec], BatchMetadata::default()).unwrap(),
            EventTime::from_micros(max_ts),
        )
    }

    fn rolling_spec(outputs: &serde_json::Value, layout_ver: u32) -> RollingSpec {
        serde_json::from_value(json!({
            "configuration_version": 1,
            "state_layout_version": layout_ver,
            "partition_by": ["sym"],
            "event_time": "ts",
            "sequence_by": ["seq"],
            "outputs": outputs,
            "allowed_lateness_micros": 0,
            "late_policy": {"kind": "error", "scope": "envelope"},
            "value_policy": "stateful_numeric_v1"
        }))
        .unwrap()
    }

    async fn run_batches(
        op: &mut RollingOperator,
        batches: Vec<(Batch, EventTime)>,
        job_id: u64,
    ) -> crate::Result<Vec<Vec<RecordBatch>>> {
        let job = StreamJobContext::new(
            job_id,
            "test",
            crate::JsonMap::new(),
            None,
            CancellationToken::new(),
        );
        let ctx = StreamOperatorContext::new(&job, "r", None);
        let mut out = Vec::with_capacity(batches.len());
        for (batch, watermark) in batches {
            let expected_rows = batch.num_rows();
            let mut col = EdgeCollector::new(op.output_ports().to_vec());
            op.process_data("input", batch, &ctx, &mut col).await?;
            op.on_watermark(watermark, &ctx, &mut col).await?;
            let recs: Vec<RecordBatch> = col
                .drain("output")
                .into_iter()
                .flat_map(|m| {
                    m.as_data()
                        .unwrap()
                        .table_payload()
                        .unwrap()
                        .batches()
                        .to_vec()
                })
                .collect();
            let got_rows: usize = recs.iter().map(RecordBatch::num_rows).sum();
            assert_eq!(got_rows, expected_rows);
            out.push(recs);
        }
        Ok(out)
    }

    #[tokio::test]
    async fn partial_entity_cycle_matches_uncompressed_indicator_batches() {
        let schema = ohlc_schema();
        let batch = |start_row, rows| {
            ohlc_batch(
                &schema,
                BatchSpec {
                    rows,
                    entities: 4,
                    start_row,
                    with_nulls: true,
                    infs: &[],
                },
            )
        };
        // A single batch retains only the first four routing IDs. Splitting at
        // a time boundary keeps both batches below the UTF-8 compression limit.
        for (layout, output) in [
            (
                6,
                json!({"kind":"macd_component","primitive_version":1,"input":"px","output":"line","component":"line"}),
            ),
            (
                5,
                json!({"kind":"rsi","primitive_version":1,"input":"px","output":"rsi","period":14}),
            ),
            (
                5,
                json!({"kind":"atr","primitive_version":1,"high":"hi","low":"lo","close":"px","output":"atr","period":14}),
            ),
            (
                1,
                json!({"kind":"lag","primitive_version":1,"input":"px","output":"lag1","periods":1}),
            ),
            (
                5,
                json!({"kind":"cumulative_sum","primitive_version":1,"input":"px","output":"csum","min_periods":1}),
            ),
            (
                5,
                json!({"kind":"cumulative_mean","primitive_version":1,"input":"px","output":"cmean","min_periods":1}),
            ),
            (
                5,
                json!({"kind":"ewma","primitive_version":1,"input":"px","output":"ema","span":5,"min_periods":1}),
            ),
        ] {
            let spec = rolling_spec(&json!([output]), layout);
            let mut whole = RollingOperator::new("r", Arc::clone(&schema), spec.clone()).unwrap();
            let mut split = RollingOperator::new("r", Arc::clone(&schema), spec).unwrap();
            let actual = run_batches(&mut whole, vec![batch(0, 1027)], 1)
                .await
                .unwrap();
            let expected = run_batches(&mut split, vec![batch(0, 512), batch(512, 515)], 2)
                .await
                .unwrap();
            let output_schema = actual[0][0].schema();
            assert_eq!(
                concat_batches(&output_schema, actual.iter().flatten()).unwrap(),
                concat_batches(&output_schema, expected.iter().flatten()).unwrap(),
                "{output}"
            );
        }
    }

    async fn assert_stream_matches_serial_warm(
        outputs: &serde_json::Value,
        layout_ver: u32,
        rows: usize,
    ) {
        let schema = ohlc_schema();
        let spec = rolling_spec(outputs, layout_ver);
        let batches = vec![
            ohlc_batch(
                &schema,
                BatchSpec {
                    rows: 16,
                    entities: 16,
                    start_row: 0,
                    with_nulls: false,
                    infs: &[],
                },
            ),
            ohlc_batch(
                &schema,
                BatchSpec {
                    rows,
                    entities: 16,
                    start_row: 16,
                    with_nulls: true,
                    infs: &[],
                },
            ),
            ohlc_batch(
                &schema,
                BatchSpec {
                    rows,
                    entities: 16,
                    start_row: 16 + rows,
                    with_nulls: false,
                    infs: &[],
                },
            ),
        ];
        let mut par_op = RollingOperator::new("r", Arc::clone(&schema), spec.clone()).unwrap();
        let mut ser_op = RollingOperator::new("r", schema, spec).unwrap();
        let par_out = run_batches(&mut par_op, batches.clone(), 1).await.unwrap();
        let ser_rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let ser_out = tokio::task::spawn_blocking(move || {
            ser_rt
                .block_on(run_batches(&mut ser_op, batches, 2))
                .unwrap()
        })
        .await
        .unwrap();
        assert_eq!(par_out, ser_out);
    }

    async fn assert_parallel_error_matches_serial(outputs: &serde_json::Value, layout_ver: u32) {
        // Two non-finite rows in different lanes: lane 3 (tick 200, entity 13) precedes lane 0 (tick 400, entity 2).
        const BAD_ROWS: [usize; 2] = [200 * 16 + 13, 400 * 16 + 2];
        let schema = ohlc_schema();
        let spec = rolling_spec(outputs, layout_ver);
        let batches = vec![
            ohlc_batch(
                &schema,
                BatchSpec {
                    rows: 16,
                    entities: 16,
                    start_row: 0,
                    with_nulls: false,
                    infs: &[],
                },
            ),
            ohlc_batch(
                &schema,
                BatchSpec {
                    rows: 65_536,
                    entities: 16,
                    start_row: 16,
                    with_nulls: false,
                    infs: &BAD_ROWS,
                },
            ),
        ];
        let mut par_op = RollingOperator::new("r", Arc::clone(&schema), spec.clone()).unwrap();
        let mut ser_op = RollingOperator::new("r", schema, spec).unwrap();
        let par_err = run_batches(&mut par_op, batches.clone(), 1)
            .await
            .unwrap_err()
            .to_string();
        let ser_rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let ser_err = tokio::task::spawn_blocking(move || {
            ser_rt
                .block_on(run_batches(&mut ser_op, batches, 2))
                .unwrap_err()
                .to_string()
        })
        .await
        .unwrap();
        assert_eq!(par_err, ser_err);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn parallel_batch_fast_indicators_and_cum_match_serial_with_nulls() {
        assert_stream_matches_serial_warm(
            &json!([{"kind":"rsi","primitive_version":1,"input":"px","output":"rsi14","period":14}]),
            5,
            65_536,
        )
        .await;
        assert_stream_matches_serial_warm(
            &json!([{"kind":"atr","primitive_version":1,"high":"hi","low":"lo","close":"px","output":"atr14","period":14}]),
            5,
            65_536,
        )
        .await;
        assert_stream_matches_serial_warm(
            &json!([
                {"kind":"macd_component","primitive_version":1,"input":"px","output":"line","component":"line"},
                {"kind":"macd_component","primitive_version":1,"input":"px","output":"sig","component":"signal"},
                {"kind":"macd_component","primitive_version":1,"input":"px","output":"hist","component":"histogram"}
            ]),
            6,
            65_536,
        )
        .await;
        assert_stream_matches_serial_warm(
            &json!([
                {"kind":"cumulative_sum","primitive_version":1,"input":"px","output":"csum","min_periods":1},
                {"kind":"cumulative_max","primitive_version":1,"input":"px","output":"cmax","min_periods":1}
            ]),
            5,
            65_536,
        )
        .await;
        assert_stream_matches_serial_warm(
            &json!([
                {"kind":"lag","primitive_version":1,"input":"px","output":"lag1","periods":1},
                {"kind":"delta","primitive_version":1,"input":"px","output":"delta1","periods":1}
            ]),
            1,
            262_144,
        )
        .await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn parallel_batch_fast_errors_pick_earliest_row_deterministically() {
        assert_parallel_error_matches_serial(
            &json!([{"kind":"rsi","primitive_version":1,"input":"px","output":"rsi14","period":14}]),
            5,
        )
        .await;
        assert_parallel_error_matches_serial(
            &json!([{"kind":"atr","primitive_version":1,"high":"hi","low":"lo","close":"px","output":"atr14","period":14}]),
            5,
        )
        .await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn parallel_ewma_and_average_match_serial_with_nulls_and_infs() {
        assert_stream_matches_serial_warm(
            &json!([{"kind":"cumulative_mean","primitive_version":1,"input":"px","output":"avg","min_periods":1}]),
            5,
            262_144,
        )
        .await;
        assert_stream_matches_serial_warm(
            &json!([{"kind":"cumulative_mean","primitive_version":1,"input":"px","output":"avg","min_periods":5}]),
            5,
            262_144,
        )
        .await;
        assert_stream_matches_serial_warm(
            &json!([{"kind":"ewma","primitive_version":1,"input":"px","output":"ema","span":9,"min_periods":1}]),
            5,
            262_144,
        )
        .await;
        // Also verify dense finite periodic batches (no nulls) and infinities match serial bit-for-bit.
        let schema = ohlc_schema();
        for output in [
            json!([{"kind":"cumulative_mean","primitive_version":1,"input":"px","output":"avg","min_periods":1}]),
            json!([{"kind":"ewma","primitive_version":1,"input":"px","output":"ema","span":7,"min_periods":3}]),
        ] {
            let spec = rolling_spec(&output, 5);
            let batches = vec![
                ohlc_batch(
                    &schema,
                    BatchSpec {
                        rows: 16,
                        entities: 16,
                        start_row: 0,
                        with_nulls: false,
                        infs: &[],
                    },
                ),
                ohlc_batch(
                    &schema,
                    BatchSpec {
                        rows: 262_144,
                        entities: 16,
                        start_row: 16,
                        with_nulls: false,
                        infs: &[1024],
                    },
                ),
                ohlc_batch(
                    &schema,
                    BatchSpec {
                        rows: 262_144,
                        entities: 16,
                        start_row: 262_160,
                        with_nulls: false,
                        infs: &[],
                    },
                ),
            ];
            let mut par_op = RollingOperator::new("r", Arc::clone(&schema), spec.clone()).unwrap();
            let mut ser_op = RollingOperator::new("r", Arc::clone(&schema), spec).unwrap();
            let par_out = run_batches(&mut par_op, batches.clone(), 1).await.unwrap();
            let ser_rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let ser_out = tokio::task::spawn_blocking(move || {
                ser_rt
                    .block_on(run_batches(&mut ser_op, batches, 2))
                    .unwrap()
            })
            .await
            .unwrap();
            assert_eq!(par_out, ser_out, "{output}");
        }
    }
}
