//! Reusable finite native array graphs over borrowed input owners.

use std::collections::BTreeSet;

use smallvec::SmallVec;

use super::{ArrayDType, ArrayExecutionOptions, NativeArray, invalid, provider::shape::Shape};
use crate::Result;

mod document;
pub(in crate::array) mod fused;
mod operation;
mod run;

use document::{Document, Input, Node, Reference};
pub(in crate::array) use fused::FusedFloatGraph;
use operation::Operation;

#[derive(Clone, Copy)]
struct Descriptor {
    dtype: ArrayDType,
    shape: Shape,
}

struct Step {
    operation: Operation,
    arguments: SmallVec<[usize; 4]>,
    first_result: usize,
    release: SmallVec<[usize; 4]>,
}

struct Output {
    slot: usize,
    clone: bool,
}

/// A validated graph of finite array operations.
///
/// A run borrows input owners, evaluates each node once, and returns the
/// requested ports in declaration order. Independent runs use independent
/// temporary storage, so the plan can be shared between threads.
pub struct PreparedPlan {
    inputs: Vec<Input>,
    steps: Vec<Step>,
    outputs: Vec<Output>,
    slot_count: usize,
    execution: ArrayExecutionOptions,
    fused: Option<FusedFloatGraph>,
}

impl PreparedPlan {
    /// Compiles a data-only graph with ordered input, node and output lists.
    ///
    /// Node indices address inputs first, then previously declared operations.
    /// Each input has port 0, and a multi-output operation numbers ports in
    /// its eager result struct's declared order. Input shapes can use `null`
    /// for extents supplied by each run.
    ///
    /// ```
    /// use calc_flow::{Result, array::{ArrayExecutionOptions, NativeArray, prepared::PreparedPlan}};
    /// # fn main() -> Result<()> {
    /// let graph = r#"{
    ///   "inputs": [{"name": "price", "dtype": "float64", "shape": [null]}],
    ///   "nodes": [{"op": "sma", "inputs": [{"node": 0, "port": 0}], "time_period": 2}],
    ///   "outputs": [{"node": 1, "port": 0}]
    /// }"#;
    /// let plan = PreparedPlan::from_json(graph, ArrayExecutionOptions::default())?;
    /// let price = NativeArray::from_f64(vec![1.0, 2.0], vec![2], None)?;
    /// assert_eq!(plan.run(&[&price])?[0].as_arrow().null_count(), 1);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an invalid argument for malformed or oversized graphs, invalid
    /// references, incompatible declarations or invalid operation parameters.
    pub fn from_json(graph: &str, execution: ArrayExecutionOptions) -> Result<Self> {
        if graph.len() > 1024 * 1024 {
            return Err(invalid("graph", "graph JSON cannot exceed 1 MiB"));
        }
        let doc: Document =
            serde_json::from_str(graph).map_err(|error| invalid("graph", error.to_string()))?;
        compile(doc, execution)
    }

    /// Returns the logical names in the input order expected by a run.
    pub fn input_names(&self) -> impl Iterator<Item = &str> {
        self.inputs.iter().map(|input| input.name.as_str())
    }

    /// Returns the number of requested outputs, including repeated references.
    pub const fn output_count(&self) -> usize {
        self.outputs.len()
    }

    /// Executes the graph over a set of read-only input owners.
    ///
    /// Allocation limits bound concurrent graph-owned value, validity, shape
    /// and scratch bytes. Borrowed input storage is shared with the caller.
    /// The element limit applies to each operation and to the published arrays
    /// in total.
    ///
    /// # Errors
    ///
    /// Returns an invalid argument for mismatched inputs, failed operation
    /// admission, or exceeded resource limits.
    pub fn run(&self, inputs: &[&NativeArray]) -> Result<Vec<NativeArray>> {
        self.validate_bindings(inputs)?;
        run::execute(self, inputs)
    }

    fn validate_bindings(&self, inputs: &[&NativeArray]) -> Result<()> {
        if inputs.len() != self.inputs.len() {
            return Err(invalid(
                "graph.inputs",
                "input array count differs from plan",
            ));
        }
        for (spec, array) in self.inputs.iter().zip(inputs) {
            if array.dtype() != spec.dtype.into() {
                return Err(invalid(
                    &format!("inputs.{}.dtype", spec.name),
                    "dtype differs from plan",
                ));
            }
            if array.shape().len() != spec.shape.len()
                || array
                    .shape()
                    .iter()
                    .zip(&spec.shape)
                    .any(|(actual, expected)| expected.is_some_and(|expected| *actual != expected))
            {
                return Err(invalid(
                    &format!("inputs.{}.shape", spec.name),
                    "shape differs from plan",
                ));
            }
        }
        Ok(())
    }
}

fn compile(doc: Document, execution: ArrayExecutionOptions) -> Result<PreparedPlan> {
    const MAX_NODES: usize = 512;
    if doc.outputs.is_empty()
        || doc.outputs.len() > MAX_NODES
        || doc.inputs.len().saturating_add(doc.nodes.len()) > MAX_NODES
    {
        return Err(invalid(
            "graph",
            "expected 1–512 outputs and at most 512 inputs and nodes",
        ));
    }
    let mut descriptors = describe_inputs(&doc.inputs)?;
    let input_count = descriptors.len();
    let mut ends: Vec<_> = (0..=input_count).collect();
    let step_kinds: Vec<_> = doc.nodes.iter().map(|node| node.op).collect();
    let mut steps = compile_steps(doc.nodes, &mut descriptors, &mut ends, execution)?;
    let slot_count = descriptors.len();
    let output_slots = doc
        .outputs
        .iter()
        .map(|reference| resolve(reference, &ends))
        .collect::<Result<Vec<_>>>()?;
    let outputs = schedule(
        &mut steps,
        &ends[input_count..],
        &output_slots,
        input_count,
        slot_count,
    )?;
    let fused =
        FusedFloatGraph::try_compile(input_count, &descriptors, &step_kinds, &steps, &outputs);
    Ok(PreparedPlan {
        inputs: doc.inputs,
        steps,
        outputs,
        slot_count,
        execution,
        fused,
    })
}

fn describe_inputs(inputs: &[Input]) -> Result<Vec<Descriptor>> {
    let mut names = BTreeSet::new();
    let mut descriptors = Vec::new();
    for input in inputs {
        if input.name.is_empty() || !names.insert(input.name.as_str()) || input.shape.len() > 2 {
            return Err(invalid(
                "graph.inputs",
                "expected unique nonempty input names and rank at most two",
            ));
        }
        let shape = Shape::from_declaration(&input.shape);
        shape.elements()?;
        descriptors.push(Descriptor {
            dtype: input.dtype.into(),
            shape,
        });
    }
    Ok(descriptors)
}

fn compile_steps(
    nodes: Vec<Node>,
    descriptors: &mut Vec<Descriptor>,
    ends: &mut Vec<usize>,
    execution: ArrayExecutionOptions,
) -> Result<Vec<Step>> {
    let mut steps = Vec::with_capacity(nodes.len());
    for node in nodes {
        let operation = Operation::compile(node.op, node.parameters, execution)?;
        if node.inputs.len() != operation.arity() {
            return Err(invalid(
                "graph.nodes.inputs",
                "operand count differs from operation arity",
            ));
        }
        let arguments = node
            .inputs
            .iter()
            .map(|reference| resolve(reference, ends))
            .collect::<Result<SmallVec<_>>>()?;
        let operands = arguments
            .iter()
            .map(|&slot| descriptors[slot])
            .collect::<SmallVec<[_; 4]>>();
        let first_result = descriptors.len();
        descriptors.extend(operation::output_descriptors(
            node.op, &operation, &operands,
        )?);
        ends.push(descriptors.len());
        steps.push(Step {
            operation,
            arguments,
            first_result,
            release: SmallVec::new(),
        });
    }
    Ok(steps)
}

fn resolve(reference: &Reference, ends: &[usize]) -> Result<usize> {
    if let Some((&start, &end)) = reference
        .node
        .checked_add(1)
        .and_then(|next| ends.get(reference.node).zip(ends.get(next)))
        && reference.port < end - start
    {
        Ok(start + reference.port)
    } else {
        Err(invalid(
            "graph.reference",
            "reference must address an existing input or earlier output port",
        ))
    }
}

fn schedule(
    steps: &mut [Step],
    ends: &[usize],
    output_slots: &[usize],
    input_count: usize,
    slot_count: usize,
) -> Result<Vec<Output>> {
    let mut pinned = vec![false; slot_count];
    let outputs = output_slots
        .iter()
        .rev()
        .map(|&slot| {
            let clone = slot < input_count || std::mem::replace(&mut pinned[slot], true);
            Output { slot, clone }
        })
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let last_use = last_uses(steps, ends, input_count, &pinned)?;
    for (slot, step) in last_use.into_iter().enumerate() {
        if let Some(step) = step {
            steps[step].release.push(slot);
        }
    }
    Ok(outputs)
}

fn last_uses(
    steps: &[Step],
    ends: &[usize],
    input_count: usize,
    pinned: &[bool],
) -> Result<Vec<Option<usize>>> {
    let mut used = pinned.to_vec();
    let mut last_use = vec![None; pinned.len()];
    for (index, step) in steps.iter().enumerate().rev() {
        let ports = step.first_result..ends[index + 1];
        if !used[ports.clone()].iter().any(|&needed| needed) {
            return Err(invalid("graph.nodes", "unreachable operation"));
        }
        for &slot in &step.arguments {
            used[slot] = true;
            if slot >= input_count && !pinned[slot] {
                last_use[slot].get_or_insert(index);
            }
        }
        for slot in ports {
            if !pinned[slot] {
                last_use[slot].get_or_insert(index);
            }
        }
    }
    Ok(last_use)
}

#[cfg(test)]
mod tests;
