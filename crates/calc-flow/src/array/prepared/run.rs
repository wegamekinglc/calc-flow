use smallvec::{SmallVec, smallvec};

use super::{
    PreparedPlan, Step,
    operation::{Operation, Results},
};
use crate::{
    Result,
    array::{ArrayExecutionOptions, NativeArray, elementwise, invalid},
};
use datafusion::arrow::buffer::Buffer;

type Slots = SmallVec<[Option<NativeArray>; 8]>;
type BufferKey = (usize, usize);

pub(super) fn execute(plan: &PreparedPlan, inputs: &[&NativeArray]) -> Result<Vec<NativeArray>> {
    if let Some(fused) = &plan.fused
        && let Some(result) = fused.try_execute(inputs, &plan.execution)
    {
        return result;
    }
    let mut slots = smallvec![None; plan.slot_count - inputs.len()];
    let mut memory = Memory::default();
    for step in &plan.steps {
        let limits = remaining(plan, memory.bytes)?;
        let results = evaluate(step, inputs, &mut slots, &mut memory, &limits)?;
        for (offset, value) in results.into_iter().enumerate() {
            memory.add(&Footprint::new(&value))?;
            slots[step.first_result + offset - inputs.len()] = Some(value);
        }
        for &slot in &step.release {
            if let Some(value) = slots[slot - inputs.len()].take() {
                memory.remove(&Footprint::new(&value));
            }
        }
    }
    publish(plan, inputs, &mut slots, &memory)
}

fn try_reuse_unary(
    step: &Step,
    inputs: &[&NativeArray],
    slots: &mut Slots,
    memory: &mut Memory,
    limits: &ArrayExecutionOptions,
) -> Result<Option<Results>> {
    let Operation::Unary {
        owned: Some(owned), ..
    } = &step.operation
    else {
        return Ok(None);
    };
    let arg = step.arguments[0];
    if !step.release.contains(&arg)
        || operand(inputs, slots, arg).dtype() != crate::array::ArrayDType::Float64
    {
        return Ok(None);
    }
    let index = arg - inputs.len();
    let value = slots[index].take().expect("unary operand is available");
    let footprint = Footprint::new(&value);
    match value.try_take_f64() {
        Ok(values) => {
            let output = owned(values, limits)?;
            memory.remove(&footprint);
            #[cfg(test)]
            assert_eq!(footprint.values, buffer_key(output.value_buffer()));
            Ok(Some(smallvec![output]))
        }
        Err(value) => {
            slots[index] = Some(value);
            Ok(None)
        }
    }
}

fn can_reuse_binary_slot(
    step: &Step,
    inputs: &[&NativeArray],
    slots: &Slots,
    left: usize,
    right: usize,
) -> bool {
    left != right
        && step.release.contains(&left)
        && elementwise::can_reuse_left(
            operand(inputs, slots, left).view(),
            operand(inputs, slots, right).view(),
        )
}

fn try_reuse_binary(
    step: &Step,
    inputs: &[&NativeArray],
    slots: &mut Slots,
    memory: &mut Memory,
    limits: &ArrayExecutionOptions,
) -> Result<Option<Results>> {
    let Operation::Binary {
        owned: Some(owned), ..
    } = &step.operation
    else {
        return Ok(None);
    };
    let left = step.arguments[0];
    let right = step.arguments[1];
    if !can_reuse_binary_slot(step, inputs, slots, left, right) {
        return Ok(None);
    }
    let index = left - inputs.len();
    let value = slots[index].take().expect("left operand is available");
    let footprint = Footprint::new(&value);
    match value.try_take_f64() {
        Ok(values) => {
            let output = owned(values, operand(inputs, slots, right).view(), limits)?;
            memory.remove(&footprint);
            #[cfg(test)]
            assert_eq!(footprint.values, buffer_key(output.value_buffer()));
            Ok(Some(smallvec![output]))
        }
        Err(value) => {
            slots[index] = Some(value);
            Ok(None)
        }
    }
}

fn evaluate(
    step: &Step,
    inputs: &[&NativeArray],
    slots: &mut Slots,
    memory: &mut Memory,
    limits: &ArrayExecutionOptions,
) -> Result<Results> {
    if let Some(reused) = try_reuse_unary(step, inputs, slots, memory, limits)? {
        return Ok(reused);
    }
    if let Some(reused) = try_reuse_binary(step, inputs, slots, memory, limits)? {
        return Ok(reused);
    }
    let args = step
        .arguments
        .iter()
        .map(|&slot| operand(inputs, slots, slot))
        .collect::<SmallVec<[_; 4]>>();
    step.operation.evaluate(&args, limits)
}

fn publish(
    plan: &PreparedPlan,
    inputs: &[&NativeArray],
    slots: &mut Slots,
    memory: &Memory,
) -> Result<Vec<NativeArray>> {
    let (elements, cloned_shape_bytes) = plan.outputs.iter().try_fold(
        (0usize, 0usize),
        |(elements, bytes), output| -> Result<_> {
            let array = operand(inputs, slots, output.slot);
            let elements = elements
                .checked_add(array.element_count())
                .ok_or_else(bytes_overflow)?;
            let bytes = if output.clone {
                bytes
                    .checked_add(size_of_val(array.shape()))
                    .ok_or_else(bytes_overflow)?
            } else {
                bytes
            };
            Ok((elements, bytes))
        },
    )?;
    remaining(plan, memory.bytes)?.validate_allocation(elements, cloned_shape_bytes, 0)?;
    Ok(plan
        .outputs
        .iter()
        .map(|output| {
            if output.clone {
                operand(inputs, slots, output.slot).clone()
            } else {
                slots[output.slot - inputs.len()]
                    .take()
                    .expect("terminal output was retained")
            }
        })
        .collect())
}

fn operand<'a>(inputs: &[&'a NativeArray], slots: &'a Slots, slot: usize) -> &'a NativeArray {
    if slot < inputs.len() {
        inputs[slot]
    } else {
        slots[slot - inputs.len()]
            .as_ref()
            .expect("referenced slot is live")
    }
}

fn remaining(plan: &PreparedPlan, used: usize) -> Result<ArrayExecutionOptions> {
    let bytes = plan
        .execution
        .max_allocation_bytes()
        .checked_sub(used)
        .ok_or_else(|| {
            invalid(
                "outputs.output.bytes",
                "live graph storage exceeds allocation limit",
            )
        })?;
    Ok(plan.execution.with_max_allocation_bytes(bytes))
}

struct Footprint {
    shape_bytes: usize,
    values: BufferKey,
    validity: Option<BufferKey>,
}
impl Footprint {
    fn new(value: &NativeArray) -> Self {
        Self {
            shape_bytes: size_of_val(value.shape()),
            values: buffer_key(value.value_buffer()),
            validity: value
                .as_arrow()
                .nulls()
                .map(|nulls| buffer_key(nulls.inner().inner())),
        }
    }
    fn buffers(&self) -> impl Iterator<Item = BufferKey> {
        std::iter::once(self.values)
            .chain(self.validity)
            .filter(|&(_, bytes)| bytes != 0)
    }
}

fn buffer_key(buffer: &Buffer) -> BufferKey {
    (buffer.data_ptr().as_ptr().addr(), buffer.capacity())
}

#[derive(Default)]
struct Memory {
    bytes: usize,
    buffers: SmallVec<[(BufferKey, usize); 8]>,
}
impl Memory {
    fn add(&mut self, footprint: &Footprint) -> Result<()> {
        self.bytes = self
            .bytes
            .checked_add(footprint.shape_bytes)
            .ok_or_else(bytes_overflow)?;
        for (key, bytes) in footprint.buffers() {
            if let Some((_, refs)) = self
                .buffers
                .iter_mut()
                .find(|(existing, _)| *existing == (key, bytes))
            {
                *refs += 1;
            } else {
                self.bytes = self.bytes.checked_add(bytes).ok_or_else(bytes_overflow)?;
                self.buffers.push(((key, bytes), 1));
            }
        }
        Ok(())
    }
    fn remove(&mut self, footprint: &Footprint) {
        self.bytes -= footprint.shape_bytes;
        for key in footprint.buffers() {
            let index = self
                .buffers
                .iter()
                .position(|(existing, _)| *existing == key)
                .expect("live buffer is tracked");
            self.buffers[index].1 -= 1;
            if self.buffers[index].1 == 0 {
                self.bytes -= key.1;
                self.buffers.swap_remove(index);
            }
        }
    }
}

fn bytes_overflow() -> crate::CalcFlowError {
    invalid(
        "outputs.output.bytes",
        "graph resource count overflowed usize",
    )
}
