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

struct Run<'a> {
    plan: &'a Plan,
    values: Vec<Option<Batch>>,
    retained: usize,
    observed: BTreeSet<usize>,
}
impl Run<'_> {
    fn step(
        &mut self,
        index: usize,
        inputs: &BTreeMap<String, Batch>,
        cost: budget::Cost,
        check: Check<'_>,
    ) -> Result<Batch> {
        let node = &self.plan.program.nodes[index];
        if let Node::Input { name, .. } = node {
            return Ok(inputs[name].clone());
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
        let array = evaluate(node, self.plan, &self.values, &options, check)?;
        self.retained = budget::add_retained(
            self.retained,
            self.array_charge(&array),
            self.plan.program.execution.max_allocation_bytes,
        )?;
        Batch::external(Arc::new(array), BatchMetadata::default())
    }
    fn array_charge(&mut self, array: &NativeArray) -> usize {
        if self.observed.insert(Arc::as_ptr(array.as_arrow()).addr()) {
            array.retained_buffer_bytes()
        } else {
            size_of_val(array.shape())
        }
    }
    fn publish(&self) -> Result<BTreeMap<String, Batch>> {
        self.plan
            .program
            .outputs
            .iter()
            .map(|output| {
                let value = self.values[self.plan.indices[&output.node]]
                    .as_ref()
                    .expect("validated output was computed");
                Ok((
                    output.name.clone(),
                    Batch::external(
                        Arc::clone(value.external_payload()?),
                        BatchMetadata::default(),
                    )?,
                ))
            })
            .collect()
    }
}

pub(super) fn run(
    plan: &Plan,
    inputs: &BTreeMap<String, Batch>,
    prepared: &Prepared,
    check: Check<'_>,
) -> Result<BTreeMap<String, Batch>> {
    check()?;
    let mut run = Run {
        plan,
        values: vec![None; plan.program.nodes.len()],
        retained: 0,
        observed: borrowed_data(inputs)?,
    };
    for &index in &plan.order {
        check()?;
        run.values[index] = Some(run.step(index, inputs, prepared.costs[index], check)?);
    }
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
fn operand<'a>(id: &str, plan: &Plan, values: &'a [Option<Batch>]) -> Result<&'a NativeArray> {
    native(
        values[plan.indices[id]]
            .as_ref()
            .expect("dependencies were computed"),
        "nodes.backend",
    )
}
fn evaluate(
    node: &Node,
    plan: &Plan,
    values: &[Option<Batch>],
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
}
