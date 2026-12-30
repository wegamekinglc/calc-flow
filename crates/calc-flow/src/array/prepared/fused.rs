//! L1-tiled single-pass parallel evaluator for pure `Float64` and `Float32`
//! elementwise `PreparedPlan` and `native:array` provider graphs.

use std::collections::BTreeMap;

use datafusion::arrow::{
    array::AsArray,
    datatypes::{Float32Type, Float64Type},
};

use super::{
    Descriptor, Output, Step,
    document::Kind,
    operation::{Operation, Scalar},
};
use crate::{
    Result,
    array::{
        ArrayDType, ArrayExecutionOptions, NativeArray, parallel,
        provider::{
            infer::Descriptor as ProviderDescriptor,
            ir::{
                Binary as ProviderBinary, DType as ProviderDType, Node as ProviderNode,
                Program as ProviderProgram, Unary as ProviderUnary,
            },
        },
    },
};

const TILE_LEN: usize = 256;
const MAX_FUSED_TEMPS: usize = 32;
const MIN_FUSED_PARALLEL: usize = 65_536;
const FUSED_CHECK_BAND: usize = 262_144;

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
enum FusedOperand<T> {
    Input(usize),
    Lit(T),
    Temp(usize),
}

#[derive(Clone, Copy)]
enum FusedStepOp<T> {
    Unary(FusedUnary, FusedOperand<T>),
    Binary(FusedBinary, FusedOperand<T>, FusedOperand<T>),
}

#[derive(Clone, Copy)]
struct FusedStep<T> {
    op: FusedStepOp<T>,
    dst_temp: Option<usize>,
}

trait FusedFloat: Copy + Default + Send + Sync + 'static {
    const DTYPE: ArrayDType;
    fn scalar_from_operation(operation: &Operation) -> Option<Self>;
    fn neg(self) -> Self;
    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn ln(self) -> Self;
    fn exp(self) -> Self;
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn mul(self, rhs: Self) -> Self;
    fn div(self, rhs: Self) -> Self;
    fn powf(self, rhs: Self) -> Self;
    fn is_valid_pow_exponent(self) -> bool;
    fn extract_slice(array: &NativeArray) -> Option<&[Self]>;
    fn into_native(values: Vec<Self>, shape: Vec<usize>) -> Result<NativeArray>;
}

impl FusedFloat for f64 {
    const DTYPE: ArrayDType = ArrayDType::Float64;
    fn scalar_from_operation(operation: &Operation) -> Option<Self> {
        match operation {
            Operation::Literal(Scalar::F64(value)) => Some(*value),
            _ => None,
        }
    }
    #[inline]
    fn neg(self) -> Self {
        -self
    }
    #[inline]
    fn abs(self) -> Self {
        self.abs()
    }
    #[inline]
    fn sqrt(self) -> Self {
        self.sqrt()
    }
    #[inline]
    fn ln(self) -> Self {
        self.ln()
    }
    #[inline]
    fn exp(self) -> Self {
        self.exp()
    }
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    #[inline]
    fn div(self, rhs: Self) -> Self {
        self / rhs
    }
    #[inline]
    fn powf(self, rhs: Self) -> Self {
        self.powf(rhs)
    }
    #[inline]
    fn is_valid_pow_exponent(self) -> bool {
        self.is_finite() && self.abs() <= 64.0
    }
    fn extract_slice(array: &NativeArray) -> Option<&[Self]> {
        let arrow = array.as_arrow();
        (array.dtype() == ArrayDType::Float64 && arrow.null_count() == 0)
            .then(|| arrow.as_primitive::<Float64Type>().values().as_ref())
    }
    fn into_native(values: Vec<Self>, shape: Vec<usize>) -> Result<NativeArray> {
        NativeArray::from_f64(values, shape, None)
    }
}

impl FusedFloat for f32 {
    const DTYPE: ArrayDType = ArrayDType::Float32;
    fn scalar_from_operation(operation: &Operation) -> Option<Self> {
        match operation {
            Operation::Literal(Scalar::F32(value)) => Some(*value),
            _ => None,
        }
    }
    #[inline]
    fn neg(self) -> Self {
        -self
    }
    #[inline]
    fn abs(self) -> Self {
        self.abs()
    }
    #[inline]
    fn sqrt(self) -> Self {
        self.sqrt()
    }
    #[inline]
    fn ln(self) -> Self {
        self.ln()
    }
    #[inline]
    fn exp(self) -> Self {
        self.exp()
    }
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    #[inline]
    fn div(self, rhs: Self) -> Self {
        self / rhs
    }
    #[inline]
    fn powf(self, rhs: Self) -> Self {
        self.powf(rhs)
    }
    #[inline]
    fn is_valid_pow_exponent(self) -> bool {
        self.is_finite() && self.abs() <= 64.0
    }
    fn extract_slice(array: &NativeArray) -> Option<&[Self]> {
        let arrow = array.as_arrow();
        (array.dtype() == ArrayDType::Float32 && arrow.null_count() == 0)
            .then(|| arrow.as_primitive::<Float32Type>().values().as_ref())
    }
    fn into_native(values: Vec<Self>, shape: Vec<usize>) -> Result<NativeArray> {
        NativeArray::from_f32(values, shape, None)
    }
}

#[derive(Clone)]
struct FusedKernel<T> {
    steps: Vec<FusedStep<T>>,
    temp_count: usize,
}

#[derive(Clone)]
pub(in crate::array) struct FusedFloatGraph {
    inner: FusedInner,
}

#[derive(Clone)]
enum FusedInner {
    F64(FusedKernel<f64>),
    F32(FusedKernel<f32>),
}

fn fused_unary_kind(kind: Kind, allow_transcendental: bool) -> Option<FusedUnary> {
    let op = match kind {
        Kind::Neg => return Some(FusedUnary::Neg),
        Kind::Abs => return Some(FusedUnary::Abs),
        Kind::Sqrt => FusedUnary::Sqrt,
        Kind::Log => FusedUnary::Log,
        Kind::Exp => FusedUnary::Exp,
        _ => return None,
    };
    allow_transcendental.then_some(op)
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

fn compile_fused_binary<T: FusedFloat>(
    binary: FusedBinary,
    args: &[usize],
    slot_map: &[Option<FusedOperand<T>>],
) -> Option<FusedStepOp<T>> {
    let [left, right] = args else {
        return None;
    };
    let lhs = slot_map[*left]?;
    let rhs = slot_map[*right]?;
    let ok = !matches!(binary, FusedBinary::Pow)
        || matches!(rhs, FusedOperand::Lit(exp) if exp.is_valid_pow_exponent());
    ok.then_some(FusedStepOp::Binary(binary, lhs, rhs))
}

fn compile_fused_op<T: FusedFloat>(
    kind: Kind,
    args: &[usize],
    slot_map: &[Option<FusedOperand<T>>],
    allow_transcendental: bool,
) -> Option<FusedStepOp<T>> {
    if let Some(unary) = fused_unary_kind(kind, allow_transcendental) {
        let [arg] = args else {
            return None;
        };
        return Some(FusedStepOp::Unary(unary, slot_map[*arg]?));
    }
    compile_fused_binary(fused_binary_kind(kind)?, args, slot_map)
}

enum StepCompile<T> {
    Literal,
    Emit(FusedStep<T>),
}

enum DstSlot {
    Final,
    Temp(usize),
}

fn assign_dst_temp<T>(
    slot: usize,
    output_slot: usize,
    slot_map: &mut [Option<FusedOperand<T>>],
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

fn compile_prepared_step<T: FusedFloat>(
    kind: Kind,
    step: &Step,
    descriptors: &[Descriptor],
    output_slot: usize,
    slot_map: &mut [Option<FusedOperand<T>>],
    next_temp: &mut usize,
) -> Option<StepCompile<T>> {
    if matches!(kind, Kind::Literal) {
        slot_map[step.first_result] = Some(FusedOperand::Lit(T::scalar_from_operation(
            &step.operation,
        )?));
        return Some(StepCompile::Literal);
    }
    if descriptors[step.first_result].dtype != T::DTYPE {
        return None;
    }
    let allow_transcendental = T::DTYPE == ArrayDType::Float64;
    let op = compile_fused_op(kind, &step.arguments, slot_map, allow_transcendental)?;
    let dst_temp = match assign_dst_temp(step.first_result, output_slot, slot_map, next_temp)? {
        DstSlot::Final => None,
        DstSlot::Temp(t) => Some(t),
    };
    Some(StepCompile::Emit(FusedStep { op, dst_temp }))
}

fn compile_prepared_kernel<T: FusedFloat>(
    input_count: usize,
    descriptors: &[Descriptor],
    step_kinds: &[Kind],
    steps: &[Step],
    output_slot: usize,
) -> Option<FusedKernel<T>> {
    let mut slot_map = vec![None; descriptors.len()];
    for (idx, slot) in slot_map.iter_mut().enumerate().take(input_count) {
        *slot = Some(FusedOperand::Input(idx));
    }
    let mut fused_steps = Vec::with_capacity(steps.len());
    let mut next_temp = 0usize;
    for (&kind, step) in step_kinds.iter().zip(steps) {
        if let StepCompile::Emit(fused) = compile_prepared_step(
            kind,
            step,
            descriptors,
            output_slot,
            &mut slot_map,
            &mut next_temp,
        )? {
            fused_steps.push(fused);
        }
    }
    (fused_steps.len() >= 2 && fused_steps.last().is_some_and(|s| s.dst_temp.is_none())).then_some(
        FusedKernel {
            steps: fused_steps,
            temp_count: next_temp,
        },
    )
}

fn provider_unary_kind(function: ProviderUnary, allow_transcendental: bool) -> Option<FusedUnary> {
    let op = match function {
        ProviderUnary::Neg => return Some(FusedUnary::Neg),
        ProviderUnary::Abs => return Some(FusedUnary::Abs),
        ProviderUnary::Sqrt => FusedUnary::Sqrt,
        ProviderUnary::Log => FusedUnary::Log,
        ProviderUnary::Exp => FusedUnary::Exp,
        ProviderUnary::LogicalNot => return None,
    };
    allow_transcendental.then_some(op)
}

fn provider_binary_kind(function: ProviderBinary) -> Option<FusedBinary> {
    match function {
        ProviderBinary::Add => Some(FusedBinary::Add),
        ProviderBinary::Subtract => Some(FusedBinary::Sub),
        ProviderBinary::Multiply => Some(FusedBinary::Mul),
        ProviderBinary::Divide => Some(FusedBinary::Div),
        ProviderBinary::Pow => Some(FusedBinary::Pow),
        _ => None,
    }
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "validated finite float32 provider literals match infer::literal"
)]
fn provider_literal_f32(dtype: ProviderDType, value: &serde_json::Value) -> Option<f32> {
    (dtype == ProviderDType::Float32)
        .then(|| value.as_f64().map(|v| v as f32))
        .flatten()
        .filter(|v| v.is_finite())
}

fn provider_literal_f64(dtype: ProviderDType, value: &serde_json::Value) -> Option<f64> {
    (dtype == ProviderDType::Float64)
        .then(|| value.as_f64())
        .flatten()
        .filter(|v| v.is_finite())
}

struct ProviderCompiler<'a, T: FusedFloat> {
    indices: &'a BTreeMap<String, usize>,
    descriptors: &'a [ProviderDescriptor],
    expected_dtype: ProviderDType,
    output_idx: usize,
    allow_transcendental: bool,
    slot_map: Vec<Option<FusedOperand<T>>>,
    fused_steps: Vec<FusedStep<T>>,
    next_temp: usize,
}

fn is_valid_binary_rhs<T: FusedFloat>(binary: FusedBinary, rhs: FusedOperand<T>) -> bool {
    !matches!(binary, FusedBinary::Pow)
        || matches!(rhs, FusedOperand::Lit(exp) if exp.is_valid_pow_exponent())
}

impl<T: FusedFloat> ProviderCompiler<'_, T> {
    fn push_step(&mut self, idx: usize, op: FusedStepOp<T>) -> Option<()> {
        let dst_temp = match assign_dst_temp(
            idx,
            self.output_idx,
            &mut self.slot_map,
            &mut self.next_temp,
        )? {
            DstSlot::Final => None,
            DstSlot::Temp(t) => Some(t),
        };
        self.fused_steps.push(FusedStep { op, dst_temp });
        Some(())
    }

    fn compile_unary(&mut self, idx: usize, function: ProviderUnary, input: &str) -> Option<()> {
        if self.descriptors[idx].dtype != self.expected_dtype {
            return None;
        }
        let unary = provider_unary_kind(function, self.allow_transcendental)?;
        let arg = self.slot_map[*self.indices.get(input)?]?;
        self.push_step(idx, FusedStepOp::Unary(unary, arg))
    }

    fn compile_binary(
        &mut self,
        idx: usize,
        function: ProviderBinary,
        left: &str,
        right: &str,
    ) -> Option<()> {
        if self.descriptors[idx].dtype != self.expected_dtype {
            return None;
        }
        let binary = provider_binary_kind(function)?;
        let lhs = self.slot_map[*self.indices.get(left)?]?;
        let rhs = self.slot_map[*self.indices.get(right)?]?;
        if !is_valid_binary_rhs(binary, rhs) {
            return None;
        }
        self.push_step(idx, FusedStepOp::Binary(binary, lhs, rhs))
    }

    fn compile_node(
        &mut self,
        idx: usize,
        node: &ProviderNode,
        input_positions: &BTreeMap<&str, usize>,
        extract_literal: &impl Fn(ProviderDType, &serde_json::Value) -> Option<T>,
    ) -> Option<()> {
        match node {
            ProviderNode::Input { name, .. } => {
                self.slot_map[idx] =
                    Some(FusedOperand::Input(*input_positions.get(name.as_str())?));
                Some(())
            }
            ProviderNode::Literal { dtype, value, .. } => {
                self.slot_map[idx] = Some(FusedOperand::Lit(extract_literal(*dtype, value)?));
                Some(())
            }
            ProviderNode::Unary {
                function, input, ..
            } => self.compile_unary(idx, *function, input),
            ProviderNode::Binary {
                function,
                left,
                right,
                ..
            } => self.compile_binary(idx, *function, left, right),
            _ => None,
        }
    }
}

fn compile_provider_kernel<T: FusedFloat>(
    program: &ProviderProgram,
    order: &[usize],
    indices: &BTreeMap<String, usize>,
    descriptors: &[ProviderDescriptor],
    expected_dtype: ProviderDType,
    output_idx: usize,
    extract_literal: impl Fn(ProviderDType, &serde_json::Value) -> Option<T>,
) -> Option<FusedKernel<T>> {
    let input_positions: BTreeMap<&str, usize> = program
        .inputs
        .iter()
        .enumerate()
        .map(|(i, inp)| (inp.name.as_str(), i))
        .collect();
    let mut compiler = ProviderCompiler {
        indices,
        descriptors,
        expected_dtype,
        output_idx,
        allow_transcendental: expected_dtype == ProviderDType::Float64,
        slot_map: vec![None; program.nodes.len()],
        fused_steps: Vec::with_capacity(order.len()),
        next_temp: 0,
    };
    for &idx in order {
        compiler.compile_node(idx, &program.nodes[idx], &input_positions, &extract_literal)?;
    }
    let valid = compiler.fused_steps.len() >= 2
        && compiler
            .fused_steps
            .last()
            .is_some_and(|s| s.dst_temp.is_none());
    valid.then_some(FusedKernel {
        steps: compiler.fused_steps,
        temp_count: compiler.next_temp,
    })
}

fn uniform_prepared_dtype(input_count: usize, descriptors: &[Descriptor]) -> Option<ArrayDType> {
    if input_count == 0 {
        return None;
    }
    let dtype = descriptors.first()?.dtype;
    descriptors[..input_count]
        .iter()
        .all(|desc| desc.dtype == dtype)
        .then_some(dtype)
}

fn uniform_provider_dtype(program: &ProviderProgram) -> Option<ProviderDType> {
    let dtype = program.inputs.first()?.dtype;
    program
        .inputs
        .iter()
        .all(|inp| inp.dtype == dtype)
        .then_some(dtype)
}

fn compile_prepared_inner(
    dtype: ArrayDType,
    input_count: usize,
    descriptors: &[Descriptor],
    step_kinds: &[Kind],
    steps: &[Step],
    output_slot: usize,
) -> Option<FusedInner> {
    match dtype {
        ArrayDType::Float64 => Some(FusedInner::F64(compile_prepared_kernel(
            input_count,
            descriptors,
            step_kinds,
            steps,
            output_slot,
        )?)),
        ArrayDType::Float32 => Some(FusedInner::F32(compile_prepared_kernel(
            input_count,
            descriptors,
            step_kinds,
            steps,
            output_slot,
        )?)),
        _ => None,
    }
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
        if output.slot < input_count || steps.len() < 2 {
            return None;
        }
        let dtype = uniform_prepared_dtype(input_count, descriptors)?;
        let inner = compile_prepared_inner(
            dtype,
            input_count,
            descriptors,
            step_kinds,
            steps,
            output.slot,
        )?;
        Some(Self { inner })
    }

    pub(in crate::array) fn try_compile_provider(
        program: &ProviderProgram,
        order: &[usize],
        indices: &BTreeMap<String, usize>,
        descriptors: &[ProviderDescriptor],
    ) -> Option<Self> {
        let [output] = program.outputs.as_slice() else {
            return None;
        };
        let dtype = uniform_provider_dtype(program)?;
        let output_idx = *indices.get(&output.node)?;
        let inner = match dtype {
            ProviderDType::Float64 => FusedInner::F64(compile_provider_kernel(
                program,
                order,
                indices,
                descriptors,
                ProviderDType::Float64,
                output_idx,
                provider_literal_f64,
            )?),
            ProviderDType::Float32 => FusedInner::F32(compile_provider_kernel(
                program,
                order,
                indices,
                descriptors,
                ProviderDType::Float32,
                output_idx,
                provider_literal_f32,
            )?),
            ProviderDType::Bool => return None,
        };
        Some(Self { inner })
    }

    pub(super) fn try_execute(
        &self,
        inputs: &[&NativeArray],
        execution: &ArrayExecutionOptions,
    ) -> Option<Result<Vec<NativeArray>>> {
        match &self.inner {
            FusedInner::F64(kernel) => kernel
                .try_execute(inputs, execution, None, true)
                .map(|res| res.map(|arr| vec![arr])),
            FusedInner::F32(kernel) => kernel
                .try_execute(inputs, execution, None, true)
                .map(|res| res.map(|arr| vec![arr])),
        }
    }

    /// Executes a compiled provider graph in one L1-tiled pass with cooperative
    /// cancellation. Falls back (`None`) for tiny arrays or tight budgets that
    /// already passed preflight without tile scratch.
    pub(in crate::array) fn try_execute_provider(
        &self,
        inputs: &[&NativeArray],
        execution: &ArrayExecutionOptions,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Option<Result<NativeArray>> {
        let first = inputs.first()?;
        if first.element_count() < 1024 {
            return None;
        }
        match &self.inner {
            FusedInner::F64(kernel) => kernel.try_execute(inputs, execution, Some(check), false),
            FusedInner::F32(kernel) => kernel.try_execute(inputs, execution, Some(check), false),
        }
    }
}

impl<T: FusedFloat> FusedKernel<T> {
    fn try_execute(
        &self,
        inputs: &[&NativeArray],
        execution: &ArrayExecutionOptions,
        check: Option<&mut dyn FnMut() -> Result<()>>,
        strict_limits: bool,
    ) -> Option<Result<NativeArray>> {
        let first = inputs.first()?;
        let shape = first.shape();
        let len = first.element_count();
        if len == 0 || shape.is_empty() {
            return None;
        }
        let slices = collect_input_slices::<T>(inputs, shape)?;
        let lanes = parallel::array_lanes(len, MIN_FUSED_PARALLEL);
        if let Err(err) = check_output_limits::<T>(len, shape, self.temp_count, lanes, execution) {
            return strict_limits.then_some(Err(err));
        }
        let mut output = vec![T::default(); len];
        if let Some(check) = check {
            let band = FUSED_CHECK_BAND.saturating_mul(lanes.max(1));
            if let Err(err) = parallel::for_each_chunk_mut_checked(
                &mut output,
                lanes,
                TILE_LEN,
                band,
                check,
                |chunk_start, dst_chunk| {
                    self.eval_chunk(&slices, chunk_start, dst_chunk);
                },
            ) {
                return Some(Err(err));
            }
        } else {
            parallel::for_each_chunk_mut(&mut output, lanes, TILE_LEN, |chunk_start, dst_chunk| {
                self.eval_chunk(&slices, chunk_start, dst_chunk);
            });
        }
        Some(T::into_native(output, shape.to_vec()))
    }

    fn eval_chunk(&self, inputs: &[&[T]], chunk_start: usize, dst_chunk: &mut [T]) {
        let mut temps = vec![[T::default(); TILE_LEN]; self.temp_count];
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

fn collect_input_slices<'a, T: FusedFloat>(
    inputs: &[&'a NativeArray],
    shape: &[usize],
) -> Option<Vec<&'a [T]>> {
    let mut slices = Vec::with_capacity(inputs.len());
    for input in inputs {
        if input.shape() != shape {
            return None;
        }
        slices.push(T::extract_slice(input)?);
    }
    Some(slices)
}

fn check_output_limits<T>(
    len: usize,
    shape: &[usize],
    temp_count: usize,
    lanes: usize,
    execution: &ArrayExecutionOptions,
) -> Result<()> {
    let bytes = len
        .checked_mul(size_of::<T>())
        .and_then(|v| v.checked_add(size_of_val(shape)))
        .ok_or_else(|| crate::array::invalid("graph.output", "output byte count overflowed"))?;
    let scratch = temp_count
        .checked_mul(size_of::<[T; TILE_LEN]>())
        .and_then(|per_lane| per_lane.checked_mul(lanes))
        .ok_or_else(|| crate::array::invalid("scratch.bytes", "tile byte count overflowed"))?;
    execution.validate_allocation(len, bytes, scratch)
}

#[derive(Clone, Copy)]
enum Resolved<'a, T> {
    Slice(&'a [T]),
    Lit(T),
}

#[inline]
fn resolve<'a, T: Copy>(
    op: FusedOperand<T>,
    inputs: &[&'a [T]],
    temps: &'a [[T; TILE_LEN]],
    offset: usize,
    len: usize,
) -> Resolved<'a, T> {
    match op {
        FusedOperand::Input(i) => Resolved::Slice(&inputs[i][offset..offset + len]),
        FusedOperand::Lit(v) => Resolved::Lit(v),
        FusedOperand::Temp(t) => Resolved::Slice(&temps[t][..len]),
    }
}

#[inline]
fn eval_fused_step<T: FusedFloat>(
    op: FusedStepOp<T>,
    inputs: &[&[T]],
    temps: &[[T; TILE_LEN]],
    offset: usize,
    dst: &mut [T],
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
fn eval_unary<T: FusedFloat>(op: FusedUnary, arg: Resolved<'_, T>, dst: &mut [T]) {
    match arg {
        Resolved::Slice(src) => apply_unary_slice(op, src, dst),
        Resolved::Lit(v) => dst.fill(apply_unary_scalar(op, v)),
    }
}

#[inline]
fn apply_unary_scalar<T: FusedFloat>(op: FusedUnary, v: T) -> T {
    match op {
        FusedUnary::Neg => v.neg(),
        FusedUnary::Abs => v.abs(),
        FusedUnary::Sqrt => v.sqrt(),
        FusedUnary::Log => v.ln(),
        FusedUnary::Exp => v.exp(),
    }
}

#[inline]
fn apply_unary_slice<T: FusedFloat>(op: FusedUnary, src: &[T], dst: &mut [T]) {
    match op {
        FusedUnary::Neg => dst.iter_mut().zip(src).for_each(|(d, &x)| *d = x.neg()),
        FusedUnary::Abs => dst.iter_mut().zip(src).for_each(|(d, &x)| *d = x.abs()),
        FusedUnary::Sqrt => dst.iter_mut().zip(src).for_each(|(d, &x)| *d = x.sqrt()),
        FusedUnary::Log => dst.iter_mut().zip(src).for_each(|(d, &x)| *d = x.ln()),
        FusedUnary::Exp => dst.iter_mut().zip(src).for_each(|(d, &x)| *d = x.exp()),
    }
}

#[inline]
fn eval_binary<T: FusedFloat>(
    op: FusedBinary,
    left: Resolved<'_, T>,
    right: Resolved<'_, T>,
    dst: &mut [T],
) {
    match (left, right) {
        (Resolved::Slice(xs), Resolved::Slice(ys)) => apply_bin_ss(op, xs, ys, dst),
        (Resolved::Slice(xs), Resolved::Lit(lit)) => apply_bin_sl(op, xs, lit, dst),
        (Resolved::Lit(lit), Resolved::Slice(ys)) => apply_bin_ls(op, lit, ys, dst),
        (Resolved::Lit(x), Resolved::Lit(y)) => dst.fill(apply_bin_scalar(op, x, y)),
    }
}

#[inline]
fn apply_bin_scalar<T: FusedFloat>(op: FusedBinary, x: T, y: T) -> T {
    match op {
        FusedBinary::Add => x.add(y),
        FusedBinary::Sub => x.sub(y),
        FusedBinary::Mul => x.mul(y),
        FusedBinary::Div => x.div(y),
        FusedBinary::Pow => x.powf(y),
    }
}

#[inline]
fn apply_bin_ss<T: FusedFloat>(op: FusedBinary, xs: &[T], ys: &[T], dst: &mut [T]) {
    match op {
        FusedBinary::Add => dst
            .iter_mut()
            .zip(xs)
            .zip(ys)
            .for_each(|((d, &x), &y)| *d = x.add(y)),
        FusedBinary::Sub => dst
            .iter_mut()
            .zip(xs)
            .zip(ys)
            .for_each(|((d, &x), &y)| *d = x.sub(y)),
        FusedBinary::Mul => dst
            .iter_mut()
            .zip(xs)
            .zip(ys)
            .for_each(|((d, &x), &y)| *d = x.mul(y)),
        FusedBinary::Div => dst
            .iter_mut()
            .zip(xs)
            .zip(ys)
            .for_each(|((d, &x), &y)| *d = x.div(y)),
        FusedBinary::Pow => dst
            .iter_mut()
            .zip(xs)
            .zip(ys)
            .for_each(|((d, &x), &y)| *d = x.powf(y)),
    }
}

#[inline]
fn apply_bin_sl<T: FusedFloat>(op: FusedBinary, xs: &[T], lit: T, dst: &mut [T]) {
    match op {
        FusedBinary::Add => dst.iter_mut().zip(xs).for_each(|(d, &x)| *d = x.add(lit)),
        FusedBinary::Sub => dst.iter_mut().zip(xs).for_each(|(d, &x)| *d = x.sub(lit)),
        FusedBinary::Mul => dst.iter_mut().zip(xs).for_each(|(d, &x)| *d = x.mul(lit)),
        FusedBinary::Div => dst.iter_mut().zip(xs).for_each(|(d, &x)| *d = x.div(lit)),
        FusedBinary::Pow => dst.iter_mut().zip(xs).for_each(|(d, &x)| *d = x.powf(lit)),
    }
}

#[inline]
fn apply_bin_ls<T: FusedFloat>(op: FusedBinary, lit: T, ys: &[T], dst: &mut [T]) {
    match op {
        FusedBinary::Add => dst.iter_mut().zip(ys).for_each(|(d, &y)| *d = lit.add(y)),
        FusedBinary::Sub => dst.iter_mut().zip(ys).for_each(|(d, &y)| *d = lit.sub(y)),
        FusedBinary::Mul => dst.iter_mut().zip(ys).for_each(|(d, &y)| *d = lit.mul(y)),
        FusedBinary::Div => dst.iter_mut().zip(ys).for_each(|(d, &y)| *d = lit.div(y)),
        FusedBinary::Pow => dst.iter_mut().zip(ys).for_each(|(d, &y)| *d = lit.powf(y)),
    }
}
