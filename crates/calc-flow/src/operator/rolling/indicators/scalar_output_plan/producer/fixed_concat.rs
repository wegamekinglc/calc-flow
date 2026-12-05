use super::{Check, Result, fallback, invalid};
use datafusion::arrow::{
    array::{
        Array, ArrayData, ArrayRef, Capacities, MutableArrayData, OffsetSizeTrait, make_array,
    },
    datatypes::DataType,
};

/// Apply the mutable child-copy boundary quoted by the fixed-list planner.
/// Arrow's normal fixed-list concat can copy the entire backing values of
/// list-view children, even when only a small range is selected.
pub(super) fn concat(
    arrays: &[&dyn Array],
    dtype: &DataType,
    check: Check<'_>,
) -> Result<ArrayRef> {
    let inputs = prepare_inputs(arrays, dtype, check)?;
    let capacity = capacities(dtype, inputs.len(), &|index| &inputs[index], check)?;
    let mut output =
        MutableArrayData::try_with_capacities(inputs.iter().collect(), false, capacity)
            .map_err(|_| invalid("fixed concat capacity"))?;
    extend(&mut output, &inputs, check)?;
    Ok(make_array(output.freeze()))
}

fn prepare_inputs(
    arrays: &[&dyn Array],
    dtype: &DataType,
    check: Check<'_>,
) -> Result<Vec<ArrayData>> {
    let mut inputs = Vec::with_capacity(arrays.len());
    for array in arrays {
        check()?;
        if array.data_type() != dtype {
            return Err(invalid("fixed concat input type"));
        }
        inputs.push(array.to_data());
    }
    fallback::validate_data(&inputs, check)?;
    Ok(inputs)
}

fn extend(output: &mut MutableArrayData<'_>, inputs: &[ArrayData], check: Check<'_>) -> Result<()> {
    for (index, input) in inputs.iter().enumerate() {
        check()?;
        output
            .try_extend(index, 0, input.len())
            .map_err(|_| invalid("fixed concat range"))?;
    }
    check()
}

fn capacities<'a>(
    dtype: &DataType,
    count: usize,
    at: &dyn Fn(usize) -> &'a ArrayData,
    check: Check<'_>,
) -> Result<Capacities> {
    let rows = (0..count).try_fold(0usize, |rows, index| {
        check()?;
        add(rows, at(index).len())
    })?;
    match dtype {
        DataType::FixedSizeList(field, _) if specialized(field.data_type()) => {
            let child = capacities(
                field.data_type(),
                count,
                &|index| &at(index).child_data()[0],
                check,
            )?;
            Ok(Capacities::List(rows, Some(Box::new(child))))
        }
        DataType::Utf8 | DataType::Binary => byte_capacity::<i32>(rows, count, at, check),
        DataType::LargeUtf8 | DataType::LargeBinary => byte_capacity::<i64>(rows, count, at, check),
        _ => Ok(Capacities::Array(rows)),
    }
}

fn specialized(dtype: &DataType) -> bool {
    matches!(
        dtype,
        DataType::FixedSizeList(..)
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Binary
            | DataType::LargeBinary
    )
}

fn byte_capacity<'a, O: OffsetSizeTrait>(
    rows: usize,
    count: usize,
    at: &dyn Fn(usize) -> &'a ArrayData,
    check: Check<'_>,
) -> Result<Capacities> {
    let data_bytes = (0..count).try_fold(0usize, |bytes, index| {
        check()?;
        let data = at(index);
        let offsets = data.buffer::<O>(0);
        let span = offsets[data.len()]
            .as_usize()
            .checked_sub(offsets[0].as_usize())
            .ok_or_else(|| invalid("fixed concat byte offsets"))?;
        add(bytes, span)
    })?;
    Ok(Capacities::Binary(rows, Some(data_bytes)))
}

fn add(left: usize, right: usize) -> Result<usize> {
    left.checked_add(right)
        .ok_or_else(|| invalid("fixed concat capacity"))
}
