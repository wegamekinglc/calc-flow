//! Batch-resident & periodic-parallel slab fast paths for indicators, lag/delta, and cumulative ops.

use std::sync::Arc;

use datafusion::arrow::{
    array::{Array, ArrayRef, BooleanBufferBuilder, Float64Array},
    buffer::NullBuffer,
};

use super::{
    EntityRow, TypedCumulativeState, TypedGroupInput, TypedGroupPlan, TypedOutputKind,
    TypedOutputPlan, column_base, ordered_error, read_atr, read_cumulative, read_macd, read_rsi,
    write_atr, write_fields, write_macd, write_rsi,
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

fn interleave_float_lanes(lane_outputs: &[FloatOut], stride: usize, total_rows: usize) -> ArrayRef {
    let any_nulls = lane_outputs.iter().any(|out| out.valid.is_some());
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

type FastHandler = fn(&mut StateTable, &BatchFastArgs<'_>) -> Result<Option<Vec<ArrayRef>>>;

pub(in super::super) fn try_fill_indicators_fast(
    table: &mut StateTable,
    args: &BatchFastArgs<'_>,
) -> Result<Option<Vec<ArrayRef>>> {
    const HANDLERS: [FastHandler; 5] = [
        try_fill_rsi,
        try_fill_atr,
        try_fill_macd,
        try_fill_lag1_f64,
        try_fill_cumulative_f64,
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
    let width = kernels.len();
    let periodic = is_periodic_cycle(width, args.locals, args.input_rows);
    let mut out = FloatOut::with_capacity(args.input_rows);
    let mut pos = args.positions.to_vec();
    for row in 0..args.input_rows {
        let local = if periodic {
            row % width
        } else {
            args.locals[row]
        };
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
    let width = kernels.len();
    let periodic = is_periodic_cycle(width, args.locals, args.input_rows);
    let dense = inputs.iter().all(|a| a.null_count() == 0);
    let mut out = FloatOut::with_capacity(args.input_rows);
    let mut pos = args.positions.to_vec();
    for row in 0..args.input_rows {
        let local = if periodic {
            row % width
        } else {
            args.locals[row]
        };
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
    let width = kernels.len();
    let periodic = is_periodic_cycle(width, args.locals, args.input_rows);
    let mut outs: Vec<FloatOut> = (0..comps.len())
        .map(|_| FloatOut::with_capacity(args.input_rows))
        .collect();
    for row in 0..args.input_rows {
        let local = if periodic {
            row % width
        } else {
            args.locals[row]
        };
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
    let width = prev.len();
    let periodic = is_periodic_cycle(width, args.locals, args.input_rows);
    let mut outs: Vec<FloatOut> = (0..is_delta.len())
        .map(|_| FloatOut::with_capacity(args.input_rows))
        .collect();
    for row in 0..args.input_rows {
        let local = if periodic {
            row % width
        } else {
            args.locals[row]
        };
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
    let width = args.resolved.len();
    let periodic = is_periodic_cycle(width, args.locals, args.input_rows);
    let mut outs: Vec<FloatOut> = (0..args.outputs.len())
        .map(|_| FloatOut::with_capacity(args.input_rows))
        .collect();
    for row in 0..args.input_rows {
        let local = if periodic {
            row % width
        } else {
            args.locals[row]
        };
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::{
        array::{ArrayRef, Float64Array, StringArray, TimestampMicrosecondArray, UInt64Array},
        datatypes::{DataType, Field, Schema, TimeUnit},
        record_batch::RecordBatch,
    };
    use serde_json::json;

    use crate::{
        Batch, BatchMetadata, CancellationToken, EdgeCollector, OperatorMetadata, RollingOperator,
        RollingSpec, StreamJobContext, StreamOperator, StreamOperatorContext,
    };

    fn ohlc_batch(rows: usize, entities: usize, with_nulls: bool) -> (Arc<Schema>, RecordBatch) {
        let schema = Arc::new(Schema::new(vec![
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
        ]));
        let keys: Vec<String> = (0..entities).map(|e| format!("E{e:02}")).collect();
        let mut ts = Vec::with_capacity(rows);
        let mut syms = Vec::with_capacity(rows);
        let mut seqs = Vec::with_capacity(rows);
        let mut px = Vec::with_capacity(rows);
        let mut hi = Vec::with_capacity(rows);
        let mut lo = Vec::with_capacity(rows);
        for r in 0..rows {
            ts.push(1_700_000_000_000_000_i64 + i64::try_from(r / entities).unwrap() * 1_000);
            syms.push(keys[r % entities].as_str());
            seqs.push(u64::try_from(r).unwrap());
            let base = 50.0 + f64::from(u32::try_from((r * 29) % 500).unwrap()) * 0.1;
            let null_row = with_nulls && r.is_multiple_of(313);
            px.push((!null_row).then_some(base));
            hi.push((!null_row).then_some(base + 1.5));
            lo.push((!null_row).then_some(base - 1.5));
        }
        let rec = RecordBatch::try_new(
            Arc::clone(&schema),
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
        (schema, rec)
    }

    async fn assert_stream_matches_serial_and_checkpoint(
        outputs: serde_json::Value,
        layout_ver: u32,
        rows: usize,
        with_nulls: bool,
    ) {
        let (schema, rec) = ohlc_batch(rows, 16, with_nulls);
        let spec: RollingSpec = serde_json::from_value(json!({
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
        .unwrap();
        let mut par_op = RollingOperator::new("r", Arc::clone(&schema), spec.clone()).unwrap();
        let mut ser_op = RollingOperator::new("r", schema, spec).unwrap();
        let batch = Batch::table(vec![rec], BatchMetadata::default()).unwrap();
        let job = StreamJobContext::new(
            1,
            "test",
            crate::JsonMap::new(),
            None,
            CancellationToken::new(),
        );
        let ctx = StreamOperatorContext::new(&job, "r", None);
        let mut par_col = EdgeCollector::new(par_op.output_ports().to_vec());
        par_op
            .process_data("input", batch.clone(), &ctx, &mut par_col)
            .await
            .unwrap();
        let par_out = par_col.drain("output");
        let ser_rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let ser_out = tokio::task::spawn_blocking(move || {
            let job = StreamJobContext::new(
                2,
                "test",
                crate::JsonMap::new(),
                None,
                CancellationToken::new(),
            );
            let ctx = StreamOperatorContext::new(&job, "r", None);
            let mut col = EdgeCollector::new(ser_op.output_ports().to_vec());
            ser_rt
                .block_on(ser_op.process_data("input", batch, &ctx, &mut col))
                .unwrap();
            col.drain("output")
        })
        .await
        .unwrap();
        assert_eq!(par_out.len(), ser_out.len());
        for (p, s) in par_out.iter().zip(&ser_out) {
            assert_eq!(
                p.as_data().unwrap().table_payload().unwrap().batches(),
                s.as_data().unwrap().table_payload().unwrap().batches()
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn parallel_batch_fast_indicators_and_cum_match_serial_with_nulls() {
        assert_stream_matches_serial_and_checkpoint(
            json!([{"kind":"rsi","primitive_version":1,"input":"px","output":"rsi14","period":14}]),
            5,
            65_536,
            true,
        )
        .await;
        assert_stream_matches_serial_and_checkpoint(
            json!([{"kind":"atr","primitive_version":1,"high":"hi","low":"lo","close":"px","output":"atr14","period":14}]),
            5,
            65_536,
            true,
        )
        .await;
        assert_stream_matches_serial_and_checkpoint(
            json!([
                {"kind":"macd_component","primitive_version":1,"input":"px","output":"line","component":"line"},
                {"kind":"macd_component","primitive_version":1,"input":"px","output":"sig","component":"signal"},
                {"kind":"macd_component","primitive_version":1,"input":"px","output":"hist","component":"histogram"}
            ]),
            6,
            65_536,
            true,
        )
        .await;
        assert_stream_matches_serial_and_checkpoint(
            json!([
                {"kind":"cumulative_sum","primitive_version":1,"input":"px","output":"csum","min_periods":1},
                {"kind":"cumulative_max","primitive_version":1,"input":"px","output":"cmax","min_periods":1}
            ]),
            5,
            65_536,
            true,
        )
        .await;
        assert_stream_matches_serial_and_checkpoint(
            json!([
                {"kind":"lag","primitive_version":1,"input":"px","output":"lag1","periods":1},
                {"kind":"delta","primitive_version":1,"input":"px","output":"delta1","periods":1}
            ]),
            1,
            262_144,
            true,
        )
        .await;
    }
}
