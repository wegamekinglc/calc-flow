//! L1-tiled single-pass parallel evaluator for pure `Float64` elementwise
//! `PreparedPlan` graphs.

use datafusion::arrow::{array::AsArray, datatypes::Float64Type};

use super::{
    Descriptor, Output, Step,
    document::Kind,
    operation::{Operation, Scalar},
};
use crate::{
    Result,
    array::{ArrayDType, ArrayExecutionOptions, NativeArray, parallel},
};

const TILE_LEN: usize = 256;
const MAX_FUSED_TEMPS: usize = 32;
const MIN_FUSED_PARALLEL: usize = 65_536;
type Tile = [f64; TILE_LEN];

#[derive(Clone, Copy)]
enum FusedUnary {
    Neg,
    Abs,
    Sqrt,
    Log,
    Exp,
}

#[derive(Clone, Copy)]
enum FusedBinary {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

#[derive(Clone, Copy)]
enum FusedOperand {
    Input(usize),
    Lit(f64),
    Temp(usize),
}

#[derive(Clone, Copy)]
enum FusedStepOp {
    Unary(FusedUnary, FusedOperand),
    Binary(FusedBinary, FusedOperand, FusedOperand),
}

#[derive(Clone, Copy)]
struct FusedStep {
    op: FusedStepOp,
    dst_temp: Option<usize>,
}

pub(super) struct FusedFloatGraph {
    steps: Vec<FusedStep>,
    temp_count: usize,
}

fn scalar_f64(operation: &Operation) -> Option<f64> {
    match operation {
        Operation::Literal(Scalar::F64(value)) => Some(*value),
        _ => None,
    }
}

fn fused_unary_kind(kind: Kind) -> Option<FusedUnary> {
    match kind {
        Kind::Neg => Some(FusedUnary::Neg),
        Kind::Abs => Some(FusedUnary::Abs),
        Kind::Sqrt => Some(FusedUnary::Sqrt),
        Kind::Log => Some(FusedUnary::Log),
        Kind::Exp => Some(FusedUnary::Exp),
        _ => None,
    }
}

fn fused_binary_kind(kind: Kind) -> Option<FusedBinary> {
    match kind {
        Kind::Add => Some(FusedBinary::Add),
        Kind::Subtract => Some(FusedBinary::Sub),
        Kind::Multiply => Some(FusedBinary::Mul),
        Kind::Divide => Some(FusedBinary::Div),
        Kind::Pow => Some(FusedBinary::Pow),
        _ => None,
    }
}

fn compile_fused_binary(
    binary: FusedBinary,
    args: &[usize],
    slot_map: &[Option<FusedOperand>],
) -> Option<FusedStepOp> {
    let [left, right] = args else {
        return None;
    };
    let lhs = slot_map[*left]?;
    let rhs = slot_map[*right]?;
    let ok = !matches!(binary, FusedBinary::Pow)
        || matches!(rhs, FusedOperand::Lit(exp) if exp.is_finite() && exp.abs() <= 64.0);
    ok.then_some(FusedStepOp::Binary(binary, lhs, rhs))
}

fn compile_fused_op(
    kind: Kind,
    args: &[usize],
    slot_map: &[Option<FusedOperand>],
) -> Option<FusedStepOp> {
    if let Some(unary) = fused_unary_kind(kind) {
        let [arg] = args else {
            return None;
        };
        return Some(FusedStepOp::Unary(unary, slot_map[*arg]?));
    }
    compile_fused_binary(fused_binary_kind(kind)?, args, slot_map)
}

enum StepCompile {
    Literal,
    Emit(FusedStep),
}

enum DstSlot {
    Final,
    Temp(usize),
}

fn compile_step(
    kind: Kind,
    step: &Step,
    descriptors: &[Descriptor],
    output_slot: usize,
    slot_map: &mut [Option<FusedOperand>],
    next_temp: &mut usize,
) -> Option<StepCompile> {
    if matches!(kind, Kind::Literal) {
        slot_map[step.first_result] = Some(FusedOperand::Lit(scalar_f64(&step.operation)?));
        return Some(StepCompile::Literal);
    }
    if descriptors[step.first_result].dtype != ArrayDType::Float64 {
        return None;
    }
    let op = compile_fused_op(kind, &step.arguments, slot_map)?;
    let dst_temp = match assign_dst_temp(step.first_result, output_slot, slot_map, next_temp)? {
        DstSlot::Final => None,
        DstSlot::Temp(t) => Some(t),
    };
    Some(StepCompile::Emit(FusedStep { op, dst_temp }))
}

fn assign_dst_temp(
    slot: usize,
    output_slot: usize,
    slot_map: &mut [Option<FusedOperand>],
    next_temp: &mut usize,
) -> Option<DstSlot> {
    if slot == output_slot {
        return Some(DstSlot::Final);
    }
    if *next_temp >= MAX_FUSED_TEMPS {
        return None;
    }
    let temp = *next_temp;
    *next_temp += 1;
    slot_map[slot] = Some(FusedOperand::Temp(temp));
    Some(DstSlot::Temp(temp))
}

fn collect_input_slices<'a>(inputs: &[&'a NativeArray], shape: &[usize]) -> Option<Vec<&'a [f64]>> {
    let mut slices = Vec::with_capacity(inputs.len());
    for input in inputs {
        let arrow = input.as_arrow();
        if input.shape() != shape || arrow.null_count() != 0 {
            return None;
        }
        slices.push(arrow.as_primitive::<Float64Type>().values().as_ref());
    }
    Some(slices)
}

fn inputs_are_valid(
    input_count: usize,
    descriptors: &[Descriptor],
    steps: &[Step],
    output_slot: usize,
) -> bool {
    output_slot >= input_count
        && steps.len() >= 2
        && descriptors[..input_count]
            .iter()
            .all(|desc| desc.dtype == ArrayDType::Float64)
}

fn init_input_slots(total_slots: usize, input_count: usize) -> Vec<Option<FusedOperand>> {
    let mut slot_map = vec![None; total_slots];
    for (idx, slot) in slot_map.iter_mut().enumerate().take(input_count) {
        *slot = Some(FusedOperand::Input(idx));
    }
    slot_map
}

impl FusedFloatGraph {
    pub(super) fn try_compile(
        input_count: usize,
        descriptors: &[Descriptor],
        step_kinds: &[Kind],
        steps: &[Step],
        outputs: &[Output],
    ) -> Option<Self> {
        let [output] = outputs else {
            return None;
        };
        if !inputs_are_valid(input_count, descriptors, steps, output.slot) {
            return None;
        }
        let mut slot_map = init_input_slots(descriptors.len(), input_count);
        let mut fused_steps = Vec::with_capacity(steps.len());
        let mut next_temp = 0usize;
        for (&kind, step) in step_kinds.iter().zip(steps) {
            if let StepCompile::Emit(fused) = compile_step(
                kind,
                step,
                descriptors,
                output.slot,
                &mut slot_map,
                &mut next_temp,
            )? {
                fused_steps.push(fused);
            }
        }
        (fused_steps.len() >= 2 && fused_steps.last().is_some_and(|s| s.dst_temp.is_none()))
            .then_some(Self {
                steps: fused_steps,
                temp_count: next_temp,
            })
    }

    pub(super) fn try_execute(
        &self,
        inputs: &[&NativeArray],
        execution: &ArrayExecutionOptions,
    ) -> Option<Result<Vec<NativeArray>>> {
        let first = inputs.first()?;
        let shape = first.shape();
        let len = first.element_count();
        if len == 0 || shape.is_empty() {
            return None;
        }
        let slices = collect_input_slices(inputs, shape)?;
        let lanes = parallel::array_lanes(len, MIN_FUSED_PARALLEL);
        if let Err(err) = check_output_limits(len, shape, self.temp_count, lanes, execution) {
            return Some(Err(err));
        }
        let mut output = vec![0.0_f64; len];
        parallel::for_each_chunk_mut(&mut output, lanes, TILE_LEN, |chunk_start, dst_chunk| {
            self.eval_chunk(&slices, chunk_start, dst_chunk);
        });
        Some(NativeArray::from_f64(output, shape.to_vec(), None).map(|arr| vec![arr]))
    }

    fn eval_chunk(&self, inputs: &[&[f64]], chunk_start: usize, dst_chunk: &mut [f64]) {
        let mut temps = vec![[0.0_f64; TILE_LEN]; self.temp_count];
        for (local_start, dst_tile) in dst_chunk.chunks_mut(TILE_LEN).enumerate() {
            let offset = chunk_start + local_start * TILE_LEN;
            for &step in &self.steps {
                match step.dst_temp {
                    Some(t) => {
                        let (prev, cur) = temps.split_at_mut(t);
                        eval_fused_step(
                            step.op,
                            inputs,
                            prev,
                            offset,
                            &mut cur[0][..dst_tile.len()],
                        );
                    }
                    None => {
                        eval_fused_step(step.op, inputs, &temps, offset, dst_tile);
                    }
                }
            }
        }
    }
}

fn check_output_limits(
    len: usize,
    shape: &[usize],
    temp_count: usize,
    lanes: usize,
    execution: &ArrayExecutionOptions,
) -> Result<()> {
    let bytes = len
        .checked_mul(size_of::<f64>())
        .and_then(|v| v.checked_add(size_of_val(shape)))
        .ok_or_else(|| crate::array::invalid("graph.output", "output byte count overflowed"))?;
    let scratch = temp_count
        .checked_mul(size_of::<Tile>())
        .and_then(|per_lane| per_lane.checked_mul(lanes))
        .ok_or_else(|| crate::array::invalid("scratch.bytes", "tile byte count overflowed"))?;
    execution.validate_allocation(len, bytes, scratch)
}

#[derive(Clone, Copy)]
enum Resolved<'a> {
    Slice(&'a [f64]),
    Lit(f64),
}

#[inline]
fn resolve<'a>(
    op: FusedOperand,
    inputs: &[&'a [f64]],
    temps: &'a [Tile],
    offset: usize,
    len: usize,
) -> Resolved<'a> {
    match op {
        FusedOperand::Input(i) => Resolved::Slice(&inputs[i][offset..offset + len]),
        FusedOperand::Lit(v) => Resolved::Lit(v),
        FusedOperand::Temp(t) => Resolved::Slice(&temps[t][..len]),
    }
}

#[inline]
fn eval_fused_step(
    op: FusedStepOp,
    inputs: &[&[f64]],
    temps: &[Tile],
    offset: usize,
    dst: &mut [f64],
) {
    let len = dst.len();
    match op {
        FusedStepOp::Unary(u, a) => eval_unary(u, resolve(a, inputs, temps, offset, len), dst),
        FusedStepOp::Binary(b, a, c) => eval_binary(
            b,
            resolve(a, inputs, temps, offset, len),
            resolve(c, inputs, temps, offset, len),
            dst,
        ),
    }
}

#[inline]
fn eval_unary(op: FusedUnary, arg: Resolved<'_>, dst: &mut [f64]) {
    match arg {
        Resolved::Slice(src) => apply_unary_slice(op, src, dst),
        Resolved::Lit(v) => dst.fill(apply_unary_scalar(op, v)),
    }
}

#[inline]
fn apply_unary_scalar(op: FusedUnary, v: f64) -> f64 {
    match op {
        FusedUnary::Neg => -v,
        FusedUnary::Abs => v.abs(),
        FusedUnary::Sqrt => v.sqrt(),
        FusedUnary::Log => v.ln(),
        FusedUnary::Exp => v.exp(),
    }
}

#[inline]
fn apply_unary_slice(op: FusedUnary, src: &[f64], dst: &mut [f64]) {
    match op {
        FusedUnary::Neg => dst.iter_mut().zip(src).for_each(|(d, &x)| *d = -x),
        FusedUnary::Abs => dst.iter_mut().zip(src).for_each(|(d, &x)| *d = x.abs()),
        FusedUnary::Sqrt => dst.iter_mut().zip(src).for_each(|(d, &x)| *d = x.sqrt()),
        FusedUnary::Log => dst.iter_mut().zip(src).for_each(|(d, &x)| *d = x.ln()),
        FusedUnary::Exp => dst.iter_mut().zip(src).for_each(|(d, &x)| *d = x.exp()),
    }
}

#[inline]
fn eval_binary(op: FusedBinary, left: Resolved<'_>, right: Resolved<'_>, dst: &mut [f64]) {
    match (left, right) {
        (Resolved::Slice(xs), Resolved::Slice(ys)) => apply_bin_ss(op, xs, ys, dst),
        (Resolved::Slice(xs), Resolved::Lit(lit)) => apply_bin_sl(op, xs, lit, dst),
        (Resolved::Lit(lit), Resolved::Slice(ys)) => apply_bin_ls(op, lit, ys, dst),
        (Resolved::Lit(x), Resolved::Lit(y)) => dst.fill(apply_bin_scalar(op, x, y)),
    }
}

#[inline]
fn apply_bin_scalar(op: FusedBinary, x: f64, y: f64) -> f64 {
    match op {
        FusedBinary::Add => x + y,
        FusedBinary::Sub => x - y,
        FusedBinary::Mul => x * y,
        FusedBinary::Div => x / y,
        FusedBinary::Pow => x.powf(y),
    }
}

#[inline]
fn apply_bin_ss(op: FusedBinary, xs: &[f64], ys: &[f64], dst: &mut [f64]) {
    match op {
        FusedBinary::Add => dst
            .iter_mut()
            .zip(xs)
            .zip(ys)
            .for_each(|((d, &x), &y)| *d = x + y),
        FusedBinary::Sub => dst
            .iter_mut()
            .zip(xs)
            .zip(ys)
            .for_each(|((d, &x), &y)| *d = x - y),
        FusedBinary::Mul => dst
            .iter_mut()
            .zip(xs)
            .zip(ys)
            .for_each(|((d, &x), &y)| *d = x * y),
        FusedBinary::Div => dst
            .iter_mut()
            .zip(xs)
            .zip(ys)
            .for_each(|((d, &x), &y)| *d = x / y),
        FusedBinary::Pow => dst
            .iter_mut()
            .zip(xs)
            .zip(ys)
            .for_each(|((d, &x), &y)| *d = x.powf(y)),
    }
}

#[inline]
fn apply_bin_sl(op: FusedBinary, xs: &[f64], lit: f64, dst: &mut [f64]) {
    match op {
        FusedBinary::Add => dst.iter_mut().zip(xs).for_each(|(d, &x)| *d = x + lit),
        FusedBinary::Sub => dst.iter_mut().zip(xs).for_each(|(d, &x)| *d = x - lit),
        FusedBinary::Mul => dst.iter_mut().zip(xs).for_each(|(d, &x)| *d = x * lit),
        FusedBinary::Div => dst.iter_mut().zip(xs).for_each(|(d, &x)| *d = x / lit),
        FusedBinary::Pow => dst.iter_mut().zip(xs).for_each(|(d, &x)| *d = x.powf(lit)),
    }
}

#[inline]
fn apply_bin_ls(op: FusedBinary, lit: f64, ys: &[f64], dst: &mut [f64]) {
    match op {
        FusedBinary::Add => dst.iter_mut().zip(ys).for_each(|(d, &y)| *d = lit + y),
        FusedBinary::Sub => dst.iter_mut().zip(ys).for_each(|(d, &y)| *d = lit - y),
        FusedBinary::Mul => dst.iter_mut().zip(ys).for_each(|(d, &y)| *d = lit * y),
        FusedBinary::Div => dst.iter_mut().zip(ys).for_each(|(d, &y)| *d = lit / y),
        FusedBinary::Pow => dst.iter_mut().zip(ys).for_each(|(d, &y)| *d = lit.powf(y)),
    }
}
