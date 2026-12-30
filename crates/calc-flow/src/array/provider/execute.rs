use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use super::{
    budget,
    infer::{self, Descriptor, Plan, Shape},
    ir::{Binary, Input, Node, Unary},
};
use crate::{
    Batch, BatchMetadata, Result,
    array::{self, ArrayExecutionOptions, ArrayView, NativeArray, elementwise, invalid},
};

type Check<'a> = &'a mut dyn FnMut() -> Result<()>;

pub(super) struct Prepared {
    costs: Vec<budget::Cost>,
}

pub(super) fn reserve(plan: &Arc<Plan>, reserved: usize) -> Result<Arc<Plan>> {
    if reserved == 0 {
        return Ok(Arc::clone(plan));
    }
    let mut program = plan.program.clone();
    program.execution.max_allocation_bytes = program
        .execution
        .max_allocation_bytes
        .checked_sub(reserved)
        .ok_or_else(|| {
            invalid(
                "outputs.bytes",
                "reserved allocations exceed program allocation limit",
            )
        })?;
    Ok(Arc::new(Plan {
        program,
        order: plan.order.clone(),
        indices: plan.indices.clone(),
        release: plan.release.clone(),
        fused: plan.fused.clone(),
    }))
}
pub(super) fn reserved_error(error: crate::CalcFlowError, reserved: usize) -> crate::CalcFlowError {
    match error {
        crate::CalcFlowError::InvalidArgument { field, message }
            if reserved != 0
                && (field.starts_with("outputs.") || field.starts_with("scratch.")) =>
        {
            invalid(
                &field,
                format!("{message}; {reserved} bytes reserved for native static inputs"),
            )
        }
        error => error,
    }
}

pub(super) fn prepare(plan: &Plan, inputs: &BTreeMap<String, Batch>) -> Result<Prepared> {
    let descriptors = inputs_descriptors(plan, inputs)?;
    prepare_descriptors(plan, &descriptors)
}
pub(super) fn prepare_descriptors(
    plan: &Plan,
    descriptors: &BTreeMap<String, Descriptor>,
) -> Result<Prepared> {
    let concrete = infer::infer(plan, descriptors)?;
    prepare_inferred(plan, &concrete)
}
pub(super) fn prepare_inferred(plan: &Plan, concrete: &[Descriptor]) -> Result<Prepared> {
    final_elements(plan, concrete)?;
    Ok(Prepared {
        costs: budget::preflight(plan, concrete)?,
    })
}
fn final_elements(plan: &Plan, descriptors: &[Descriptor]) -> Result<()> {
    let elements = plan
        .program
        .outputs
        .iter()
        .try_fold(0_usize, |total, output| {
            total
                .checked_add(descriptors[plan.indices[&output.node]].shape.len()?)
                .ok_or_else(|| invalid("outputs.elements", "output element count overflowed"))
        })?;
    if elements > plan.program.execution.max_elements {
        return Err(invalid(
            "outputs.elements",
            "named output elements exceed limit",
        ));
    }
    Ok(())
}

enum Slot {
    Borrowed(Batch),
    Owned(NativeArray),
}

impl Slot {
    fn as_native(&self) -> Result<&NativeArray> {
        match self {
            Self::Borrowed(batch) => native(batch, "nodes.backend"),
            Self::Owned(array) => Ok(array),
        }
    }

    fn into_batch(self) -> Result<Batch> {
        match self {
            Self::Borrowed(batch) => Batch::external(
                Arc::clone(batch.external_payload()?),
                BatchMetadata::default(),
            ),
            Self::Owned(array) => Batch::external(Arc::new(array), BatchMetadata::default()),
        }
    }

    fn clone_batch(&self) -> Result<Batch> {
        match self {
            Self::Borrowed(batch) => Batch::external(
                Arc::clone(batch.external_payload()?),
                BatchMetadata::default(),
            ),
            Self::Owned(array) => {
                Batch::external(Arc::new(array.clone()), BatchMetadata::default())
            }
        }
    }
}

struct Run<'a> {
    plan: &'a Plan,
    values: Vec<Option<Slot>>,
    retained: usize,
    observed: BTreeSet<usize>,
}
impl Run<'_> {
    fn step(
        &mut self,
        pos: usize,
        index: usize,
        inputs: &BTreeMap<String, Batch>,
        cost: budget::Cost,
        check: Check<'_>,
    ) -> Result<Slot> {
        let node = &self.plan.program.nodes[index];
        if let Node::Input { name, .. } = node {
            return Ok(Slot::Borrowed(inputs[name].clone()));
        }
        let remaining = self.plan.program.execution.max_allocation_bytes - self.retained;
        if cost.peak > remaining {
            return Err(invalid(
                "outputs.bytes",
                "program output and scratch bytes exceed limit",
            ));
        }
        let options = self
            .plan
            .program
            .execution
            .options()
            .with_max_allocation_bytes(remaining);
        let release = &self.plan.release[pos];
        let array =
            if let Some(reused) = self.try_evaluate_reusing(node, release, &options, check)? {
                reused
            } else {
                evaluate(node, self.plan, &self.values, &options, check)?
            };
        self.retained = budget::add_retained(
            self.retained,
            self.array_charge(&array),
            self.plan.program.execution.max_allocation_bytes,
        )?;
        Ok(Slot::Owned(array))
    }

    fn try_take_owned_f64(&mut self, slot_idx: usize) -> Option<elementwise::OwnedF64> {
        let is_owned_f64 = matches!(
            self.values[slot_idx].as_ref(),
            Some(Slot::Owned(array)) if array.dtype() == array::ArrayDType::Float64
        );
        if !is_owned_f64 {
            return None;
        }
        let Some(Slot::Owned(array)) = self.values[slot_idx].take() else {
            return None;
        };
        match array.try_take_f64() {
            Ok(owned) => Some(owned),
            Err(array) => {
                self.values[slot_idx] = Some(Slot::Owned(array));
                None
            }
        }
    }

    fn try_reuse_unary(
        &mut self,
        function: Unary,
        input: &str,
        release: &[usize],
        options: &ArrayExecutionOptions,
        check: Check<'_>,
    ) -> Result<Option<NativeArray>> {
        if matches!(function, Unary::LogicalNot) {
            return Ok(None);
        }
        let arg_idx = self.plan.indices[input];
        if !release.contains(&arg_idx) {
            return Ok(None);
        }
        let Some(owned) = self.try_take_owned_f64(arg_idx) else {
            return Ok(None);
        };
        check()?;
        let out = eval_unary_owned(function, owned, options)?;
        check()?;
        Ok(Some(out))
    }

    fn can_reuse_operand_pair(
        &self,
        target_idx: usize,
        target: &str,
        other: &str,
        release: &[usize],
    ) -> Result<bool> {
        if !release.contains(&target_idx) {
            return Ok(false);
        }
        let target_view = operand(target, self.plan, &self.values)?.view();
        let other_view = operand(other, self.plan, &self.values)?.view();
        Ok(elementwise::can_reuse_left(target_view, other_view))
    }

    fn select_binary_reuse_operand<'b>(
        &self,
        function: Binary,
        left: &'b str,
        right: &'b str,
        release: &[usize],
    ) -> Result<Option<(usize, &'b str)>> {
        let left_idx = self.plan.indices[left];
        let right_idx = self.plan.indices[right];
        if left_idx == right_idx {
            return Ok(None);
        }
        if self.can_reuse_operand_pair(left_idx, left, right, release)? {
            return Ok(Some((left_idx, right)));
        }
        if matches!(function, Binary::Add | Binary::Multiply)
            && self.can_reuse_operand_pair(right_idx, right, left, release)?
        {
            return Ok(Some((right_idx, left)));
        }
        Ok(None)
    }

    #[inline]
    fn eval_reused_binary(
        &self,
        function: Binary,
        owned: elementwise::OwnedF64,
        other_id: &str,
        options: &ArrayExecutionOptions,
        check: Check<'_>,
    ) -> Result<NativeArray> {
        check()?;
        let other_view = operand(other_id, self.plan, &self.values)?.view();
        let out = eval_binary_owned(function, owned, other_view, options)?;
        check()?;
        Ok(out)
    }

    fn try_reuse_binary(
        &mut self,
        function: Binary,
        left: &str,
        right: &str,
        release: &[usize],
        options: &ArrayExecutionOptions,
        check: Check<'_>,
    ) -> Result<Option<NativeArray>> {
        if !is_reusable_binary(function) {
            return Ok(None);
        }
        let Some((take_idx, other_id)) =
            self.select_binary_reuse_operand(function, left, right, release)?
        else {
            return Ok(None);
        };
        let Some(owned) = self.try_take_owned_f64(take_idx) else {
            return Ok(None);
        };
        self.eval_reused_binary(function, owned, other_id, options, check)
            .map(Some)
    }

    fn try_evaluate_reusing(
        &mut self,
        node: &Node,
        release: &[usize],
        options: &ArrayExecutionOptions,
        check: Check<'_>,
    ) -> Result<Option<NativeArray>> {
        match node {
            Node::Unary {
                function, input, ..
            } => self.try_reuse_unary(*function, input, release, options, check),
            Node::Binary {
                function,
                left,
                right,
                ..
            } => self.try_reuse_binary(*function, left, right, release, options, check),
            _ => Ok(None),
        }
    }

    fn array_charge(&mut self, array: &NativeArray) -> usize {
        if self.observed.insert(Arc::as_ptr(array.as_arrow()).addr()) {
            array.retained_buffer_bytes()
        } else {
            size_of_val(array.shape())
        }
    }
    fn publish(mut self) -> Result<BTreeMap<String, Batch>> {
        let mut counts = vec![0_usize; self.plan.program.nodes.len()];
        for output in &self.plan.program.outputs {
            counts[self.plan.indices[&output.node]] += 1;
        }
        self.plan
            .program
            .outputs
            .iter()
            .map(|output| {
                let idx = self.plan.indices[&output.node];
                counts[idx] -= 1;
                let batch = if counts[idx] == 0 {
                    self.values[idx]
                        .take()
                        .expect("validated output was computed")
                        .into_batch()?
                } else {
                    self.values[idx]
                        .as_ref()
                        .expect("validated output was computed")
                        .clone_batch()?
                };
                Ok((output.name.clone(), batch))
            })
            .collect()
    }
}

fn try_run_fused(
    plan: &Plan,
    inputs: &BTreeMap<String, Batch>,
    check: Check<'_>,
) -> Result<Option<BTreeMap<String, Batch>>> {
    let Some(fused) = &plan.fused else {
        return Ok(None);
    };
    let mut input_arrays = Vec::with_capacity(plan.program.inputs.len());
    for input in &plan.program.inputs {
        input_arrays.push(native(&inputs[&input.name], "inputs.backend")?);
    }
    let options = plan.program.execution.options();
    let Some(result) = fused.try_execute_provider(&input_arrays, &options, check) else {
        return Ok(None);
    };
    let array = result?;
    check()?;
    let output_name = plan.program.outputs[0].name.clone();
    let batch = Batch::external(Arc::new(array), BatchMetadata::default())?;
    Ok(Some(BTreeMap::from([(output_name, batch)])))
}

fn eval_unary_owned(
    function: Unary,
    owned: elementwise::OwnedF64,
    options: &ArrayExecutionOptions,
) -> Result<NativeArray> {
    match function {
        Unary::Neg => elementwise::neg_owned(owned, options),
        Unary::Abs => elementwise::abs_owned(owned, options),
        Unary::Sqrt => elementwise::sqrt_owned(owned, options),
        Unary::Log => elementwise::log_owned(owned, options),
        Unary::Exp => elementwise::exp_owned(owned, options),
        Unary::LogicalNot => unreachable!("logical not filtered before reuse"),
    }
}

fn is_reusable_binary(function: Binary) -> bool {
    matches!(
        function,
        Binary::Add | Binary::Subtract | Binary::Multiply | Binary::Divide
    )
}

fn eval_binary_owned(
    function: Binary,
    owned: elementwise::OwnedF64,
    other: ArrayView<'_>,
    options: &ArrayExecutionOptions,
) -> Result<NativeArray> {
    match function {
        Binary::Add => elementwise::add_owned(owned, other, options),
        Binary::Subtract => elementwise::subtract_owned(owned, other, options),
        Binary::Multiply => elementwise::multiply_owned(owned, other, options),
        Binary::Divide => elementwise::divide_owned(owned, other, options),
        _ => unreachable!("non-arithmetic binary filtered before reuse"),
    }
}

fn execute_unfused_steps(
    run: &mut Run<'_>,
    inputs: &BTreeMap<String, Batch>,
    prepared: &Prepared,
    check: Check<'_>,
) -> Result<()> {
    for (pos, &index) in run.plan.order.iter().enumerate() {
        check()?;
        run.values[index] = Some(run.step(pos, index, inputs, prepared.costs[index], check)?);
        for &dead in &run.plan.release[pos] {
            run.values[dead] = None;
        }
    }
    Ok(())
}

pub(super) fn run(
    plan: &Plan,
    inputs: &BTreeMap<String, Batch>,
    prepared: &Prepared,
    check: Check<'_>,
) -> Result<BTreeMap<String, Batch>> {
    check()?;
    if let Some(outputs) = try_run_fused(plan, inputs, check)? {
        return Ok(outputs);
    }
    let mut run = Run {
        plan,
        values: (0..plan.program.nodes.len()).map(|_| None).collect(),
        retained: 0,
        observed: borrowed_data(inputs)?,
    };
    execute_unfused_steps(&mut run, inputs, prepared, check)?;
    check()?;
    run.publish()
}

fn borrowed_data(inputs: &BTreeMap<String, Batch>) -> Result<BTreeSet<usize>> {
    inputs
        .values()
        .map(|batch| {
            native(batch, "inputs.backend").map(|array| Arc::as_ptr(array.as_arrow()).addr())
        })
        .collect()
}

fn inputs_descriptors(
    plan: &Plan,
    inputs: &BTreeMap<String, Batch>,
) -> Result<BTreeMap<String, Descriptor>> {
    if inputs.len() != plan.program.inputs.len() {
        return Err(invalid("inputs", "input names differ from declarations"));
    }
    let mut descriptors = BTreeMap::new();
    for input in &plan.program.inputs {
        let batch = inputs
            .get(&input.name)
            .ok_or_else(|| invalid("inputs", "input names differ from declarations"))?;
        descriptors.insert(
            input.name.clone(),
            input_descriptor(input, batch, plan.program.ir_version)?,
        );
    }
    Ok(descriptors)
}
pub(super) fn input_descriptor(input: &Input, batch: &Batch, version: u8) -> Result<Descriptor> {
    let field = format!("inputs.{}", input.name);
    let value = native(batch, &format!("{field}.backend"))?;
    if value.dtype() != input.dtype.native() {
        return Err(invalid(
            &format!("{field}.dtype"),
            "dtype differs from declaration",
        ));
    }
    let shape = input_shape(version, value.shape(), &field)?;
    validate_input_shape(&input.shape, shape, &field)?;
    Ok(Descriptor {
        dtype: input.dtype,
        shape,
        nullable: value.as_arrow().null_count() != 0,
        validity: value.as_arrow().nulls().is_some(),
    })
}
fn input_shape(version: u8, shape: &[usize], field: &str) -> Result<Shape> {
    if version == 1 {
        return native_shape(shape, field);
    }
    if shape.len() > 2 {
        return Err(invalid(
            &format!("{field}.shape"),
            "native IR version 2 requires rank zero through two",
        ));
    }
    Shape::known(shape)
}

pub(super) fn native_shape(shape: &[usize], field: &str) -> Result<Shape> {
    match shape {
        [] => Ok(Shape::Scalar),
        [len] => Ok(Shape::Vector(Some(*len))),
        _ => Err(invalid(
            &format!("{field}.shape"),
            "native IR version 1 requires rank zero or one",
        )),
    }
}

fn validate_input_shape(expected: &[Option<usize>], shape: Shape, field: &str) -> Result<()> {
    let matches = expected.len() == shape.rank()
        && expected
            .iter()
            .zip(shape.dimensions())
            .all(|(declared, actual)| declared.is_none() || *declared == actual);
    if matches {
        Ok(())
    } else {
        Err(invalid(
            &format!("{field}.shape"),
            "shape differs from declaration",
        ))
    }
}
fn native<'a>(batch: &'a Batch, field: &str) -> Result<&'a NativeArray> {
    batch
        .external_payload()
        .ok()
        .and_then(|payload| payload.as_any().downcast_ref::<NativeArray>())
        .ok_or_else(|| invalid(field, "requires native array storage"))
}
fn operand<'a>(id: &str, plan: &Plan, values: &'a [Option<Slot>]) -> Result<&'a NativeArray> {
    values[plan.indices[id]]
        .as_ref()
        .expect("dependencies were computed")
        .as_native()
}
fn evaluate(
    node: &Node,
    plan: &Plan,
    values: &[Option<Slot>],
    options: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    let get = |id: &str| operand(id, plan, values);
    match node {
        Node::Literal { dtype, value, .. } => {
            copy_literal(infer::literal(*dtype, value)?, options, check)
        }
        Node::Unary {
            function, input, ..
        } => unary(*function, get(input)?.view(), options, check),
        Node::Binary {
            function,
            left,
            right,
            ..
        } => binary_operands(*function, left, right, &get, options, check),
        _ => structural(node, &get, options, check),
    }
}
fn binary_operands<'a>(
    function: Binary,
    left: &str,
    right: &str,
    get: &impl Fn(&str) -> Result<&'a NativeArray>,
    options: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    binary(
        function,
        get(left)?.view(),
        get(right)?.view(),
        options,
        check,
    )
}
fn copy_literal(
    value: ArrayView<'_>,
    options: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    elementwise::where_checked(
        ArrayView::scalar_boolean(Some(true)),
        value,
        value,
        options,
        check,
    )
}
fn structural<'a>(
    node: &Node,
    get: &impl Fn(&str) -> Result<&'a NativeArray>,
    options: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    if let Node::Where {
        condition,
        if_true,
        if_false,
        ..
    } = node
    {
        return elementwise::where_checked(
            get(condition)?.view(),
            get(if_true)?.view(),
            get(if_false)?.view(),
            options,
            check,
        );
    }
    stateful(node, get, options, check)
}
fn stateful<'a>(
    node: &Node,
    get: &impl Fn(&str) -> Result<&'a NativeArray>,
    options: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    match node {
        Node::Reduce { input, .. } => reduce(node, get(input)?, options, check),
        Node::RollingMean { input, .. } => rolling_mean(node, get(input)?, options, check),
        Node::RollingStd {
            input,
            window,
            min_periods,
            ddof,
            ..
        } => {
            let parameters =
                array::RollingStdOptions::new(*window, *min_periods, ddof.unwrap_or(1))?;
            array::sequence::stddev::rolling_std_checked(
                get(input)?.view(),
                parameters,
                options,
                check,
            )
        }
        Node::Ewma { input, .. } => ewma(node, get(input)?, options, check),
        _ => layout(node, get, options, check),
    }
}
fn rolling_mean(
    node: &Node,
    input: &NativeArray,
    execution: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    let Node::RollingMean {
        window,
        min_periods,
        ..
    } = node
    else {
        unreachable!("rolling node was selected")
    };
    let options = array::RollingMeanOptions::new(*window)?.with_min_periods(*min_periods)?;
    array::rolling_mean::rolling_mean_checked(input.float_view()?, options, execution, check)
}
fn ewma(
    node: &Node,
    input: &NativeArray,
    execution: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    let Node::Ewma {
        span, min_periods, ..
    } = node
    else {
        unreachable!("EWMA node was selected")
    };
    let options = array::EwmaOptions::new(*span)?.with_min_periods(*min_periods)?;
    array::rolling::ewma::ewma_checked(input.float_view()?, options, execution, check)
}
fn unary(
    function: Unary,
    input: ArrayView<'_>,
    options: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    let operation = match function {
        Unary::Neg => elementwise::neg_checked,
        Unary::Abs => elementwise::abs_checked,
        Unary::Sqrt => elementwise::sqrt_checked,
        Unary::Log => elementwise::log_checked,
        Unary::Exp => elementwise::exp_checked,
        Unary::LogicalNot => elementwise::logical_not_checked,
    };
    operation(input, options, check)
}
fn binary(
    function: Binary,
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    options: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    match function {
        Binary::Add | Binary::Subtract | Binary::Multiply | Binary::Divide | Binary::Pow => {
            arithmetic(function, left, right, options, check)
        }
        Binary::LogicalAnd | Binary::LogicalOr | Binary::LogicalXor => {
            logic(function, left, right, options, check)
        }
        _ => comparison(function, left, right, options, check),
    }
}
fn arithmetic(
    function: Binary,
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    options: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    let operation = match function {
        Binary::Add => elementwise::add_checked,
        Binary::Subtract => elementwise::subtract_checked,
        Binary::Multiply => elementwise::multiply_checked,
        Binary::Divide => elementwise::divide_checked,
        Binary::Pow => elementwise::pow_checked,
        _ => unreachable!("arithmetic was selected"),
    };
    operation(left, right, options, check)
}
fn logic(
    function: Binary,
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    options: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    let operation = match function {
        Binary::LogicalAnd => elementwise::logical_and_checked,
        Binary::LogicalOr => elementwise::logical_or_checked,
        Binary::LogicalXor => elementwise::logical_xor_checked,
        _ => unreachable!("logic was selected"),
    };
    operation(left, right, options, check)
}
fn comparison(
    function: Binary,
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    options: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    let operation = match function {
        Binary::Equal => elementwise::equal_checked,
        Binary::NotEqual => elementwise::not_equal_checked,
        Binary::Less => elementwise::less_checked,
        Binary::LessEqual => elementwise::less_equal_checked,
        Binary::Greater => elementwise::greater_checked,
        Binary::GreaterEqual => elementwise::greater_equal_checked,
        _ => unreachable!("comparison was selected"),
    };
    operation(left, right, options, check)
}
fn reduce(
    node: &Node,
    input: &NativeArray,
    execution: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    let Node::Reduce {
        function,
        skip_nulls,
        axis,
        keepdims,
        ddof,
        ..
    } = node
    else {
        unreachable!("reduction node was selected")
    };
    let operation = function.native(*ddof);
    let options = array::ReductionOptions::default()
        .with_skip_nulls(*skip_nulls)
        .with_axis(*axis)
        .with_keepdims(*keepdims);
    array::reduction::reduce_checked(input.view(), operation, options, execution, check)
}

fn layout<'a>(
    node: &Node,
    get: &impl Fn(&str) -> Result<&'a NativeArray>,
    options: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    match node {
        Node::Matmul { left, right, .. } => matmul(left, right, get, options, check),
        Node::Reshape { input, shape, .. } => {
            array::matrix::reshape_checked(get(input)?, shape, options, check)
        }
        Node::Transpose { input, .. } => {
            array::matrix::transpose_checked(get(input)?, options, check)
        }
        _ => unreachable!("other node categories were handled separately"),
    }
}
fn matmul<'a>(
    left: &str,
    right: &str,
    get: &impl Fn(&str) -> Result<&'a NativeArray>,
    options: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    array::matrix::matmul_checked(get(left)?.view(), get(right)?.view(), options, check)
}

#[cfg(test)]
mod reservation_tests {
    use super::super::ir::{DType, Execution, Input, Output, Program};
    use super::*;
    #[test]
    fn test_numeric_preflight_keeps_static_retention_reserved_and_reports_the_reason() {
        let plan = Arc::new(
            infer::plan(Program {
                ir_version: 2,
                inputs: vec![Input {
                    name: "x".into(),
                    dtype: DType::Float64,
                    shape: vec![Some(2)],
                }],
                nodes: vec![
                    Node::Input {
                        id: "x".into(),
                        name: "x".into(),
                    },
                    Node::Unary {
                        id: "y".into(),
                        function: Unary::Neg,
                        input: "x".into(),
                    },
                ],
                outputs: vec![Output {
                    name: "output".into(),
                    node: "y".into(),
                    assertion: None,
                }],
                execution: Execution {
                    max_elements: 2,
                    max_allocation_bytes: 64,
                },
            })
            .unwrap(),
        );
        let value = NativeArray::from_f64(vec![1.0, 2.0], vec![2], None).unwrap();
        let inputs = BTreeMap::from([(
            "x".into(),
            Batch::external(Arc::new(value), BatchMetadata::default()).unwrap(),
        )]);
        let admitted = reserve(&plan, 40).unwrap();
        assert!(prepare(&admitted, &inputs).is_ok());
        let tight = reserve(&plan, 41).unwrap();
        let error = prepare(&tight, &inputs)
            .err()
            .expect("reserved bytes must remain live");
        let error = reserved_error(error, 41);
        assert!(
            matches!(error, crate::CalcFlowError::InvalidArgument{field,message} if field=="outputs.bytes" && message.contains("41 bytes reserved for native static inputs"))
        );
        assert_eq!(plan.program.execution.max_allocation_bytes, 64);
    }

    fn build_fused_test_program(dtype: DType) -> Program {
        Program {
            ir_version: 2,
            inputs: vec![
                Input {
                    name: "a".into(),
                    dtype,
                    shape: vec![None],
                },
                Input {
                    name: "b".into(),
                    dtype,
                    shape: vec![None],
                },
            ],
            nodes: vec![
                Node::Input {
                    id: "a".into(),
                    name: "a".into(),
                },
                Node::Input {
                    id: "b".into(),
                    name: "b".into(),
                },
                Node::Binary {
                    id: "t1".into(),
                    function: Binary::Add,
                    left: "a".into(),
                    right: "b".into(),
                },
                Node::Binary {
                    id: "t2".into(),
                    function: Binary::Subtract,
                    left: "a".into(),
                    right: "b".into(),
                },
                Node::Binary {
                    id: "t3".into(),
                    function: Binary::Multiply,
                    left: "t1".into(),
                    right: "t2".into(),
                },
                Node::Unary {
                    id: "out".into(),
                    function: Unary::Abs,
                    input: "t3".into(),
                },
            ],
            outputs: vec![Output {
                name: "output".into(),
                node: "out".into(),
                assertion: None,
            }],
            execution: Execution::default(),
        }
    }

    fn build_fused_test_inputs(dtype: DType, len: usize) -> BTreeMap<String, Batch> {
        let wrap = |arr| Batch::external(Arc::new(arr), BatchMetadata::default()).unwrap();
        match dtype {
            DType::Float64 => {
                let a: Vec<f64> = (0..len)
                    .map(|i| f64::from(u16::try_from(i % 97).unwrap()) * 0.25 - 5.0)
                    .collect();
                let b: Vec<f64> = (0..len)
                    .map(|i| f64::from(u16::try_from(i % 31).unwrap()) * 0.5 + 1.0)
                    .collect();
                BTreeMap::from([
                    (
                        "a".into(),
                        wrap(NativeArray::from_f64(a, vec![len], None).unwrap()),
                    ),
                    (
                        "b".into(),
                        wrap(NativeArray::from_f64(b, vec![len], None).unwrap()),
                    ),
                ])
            }
            DType::Float32 => {
                let a: Vec<f32> = (0..len)
                    .map(|i| f32::from(u16::try_from(i % 97).unwrap()) * 0.25 - 5.0)
                    .collect();
                let b: Vec<f32> = (0..len)
                    .map(|i| f32::from(u16::try_from(i % 31).unwrap()) * 0.5 + 1.0)
                    .collect();
                BTreeMap::from([
                    (
                        "a".into(),
                        wrap(NativeArray::from_f32(a, vec![len], None).unwrap()),
                    ),
                    (
                        "b".into(),
                        wrap(NativeArray::from_f32(b, vec![len], None).unwrap()),
                    ),
                ])
            }
            DType::Bool => unreachable!(),
        }
    }

    #[test]
    fn p9_s35_provider_fused_f64_and_f32_match_unfused_exact_bits() {
        use datafusion::arrow::array::AsArray;
        use datafusion::arrow::datatypes::{Float32Type, Float64Type};

        let len = 4096_usize;
        for dtype in [DType::Float64, DType::Float32] {
            let plan = infer::plan(build_fused_test_program(dtype)).unwrap();
            assert!(
                plan.fused.is_some(),
                "expected provider plan to fuse {dtype:?}"
            );
            let unfused_plan = Plan {
                program: plan.program.clone(),
                order: plan.order.clone(),
                indices: plan.indices.clone(),
                release: plan.release.clone(),
                fused: None,
            };
            let inputs = build_fused_test_inputs(dtype, len);
            let prep_fused = prepare(&plan, &inputs).unwrap();
            let prep_unfused = prepare(&unfused_plan, &inputs).unwrap();
            let fused_out = run(&plan, &inputs, &prep_fused, &mut || Ok(())).unwrap();
            let unfused_out = run(&unfused_plan, &inputs, &prep_unfused, &mut || Ok(())).unwrap();
            let fa = native(&fused_out["output"], "out").unwrap();
            let ua = native(&unfused_out["output"], "out").unwrap();
            match dtype {
                DType::Float64 => {
                    let lhs = fa.as_arrow().as_primitive::<Float64Type>().values();
                    let rhs = ua.as_arrow().as_primitive::<Float64Type>().values();
                    for i in 0..len {
                        assert_eq!(lhs[i].to_bits(), rhs[i].to_bits());
                    }
                }
                DType::Float32 => {
                    let lhs = fa.as_arrow().as_primitive::<Float32Type>().values();
                    let rhs = ua.as_arrow().as_primitive::<Float32Type>().values();
                    for i in 0..len {
                        assert_eq!(lhs[i].to_bits(), rhs[i].to_bits());
                    }
                }
                DType::Bool => unreachable!(),
            }
        }
    }
}
