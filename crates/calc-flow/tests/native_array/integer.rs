use std::sync::Arc;

use calc_flow::{
    CalcFlowError,
    array::{
        self, ArrayDType, ArrayExecutionOptions, ArrayView, NativeArray, Reduction,
        ReductionOptions, RsiOptions,
    },
};
use datafusion::arrow::{
    array::{Array, Int32Array, cast::AsArray},
    datatypes::{DataType, Int32Type},
};

#[test]
fn test_int32_arrow_buffer_and_nullable_layout() {
    let source = Arc::new(
        Int32Array::from(vec![Some(6), None, Some(-3), Some(4), Some(i32::MAX), None]).slice(1, 4),
    );
    let input = NativeArray::from_arrow(source.clone(), vec![4]).unwrap();
    assert_eq!(input.as_arrow().data_type(), &DataType::Int32);
    let matrix = array::reshape(&input, &[2, 2], &ArrayExecutionOptions::default()).unwrap();

    let stored = matrix.as_arrow().as_primitive::<Int32Type>();
    assert_eq!(stored.values().as_ptr(), source.values().as_ptr());
    assert_eq!(
        stored.nulls().unwrap().offset(),
        source.nulls().unwrap().offset()
    );
    assert_eq!(
        stored.nulls().unwrap().buffer().as_ptr(),
        source.nulls().unwrap().buffer().as_ptr()
    );

    let execution = ArrayExecutionOptions::default();
    let bytes = 2 * size_of::<usize>() + 4 * size_of::<i32>() + 1;
    let transposed =
        array::transpose(&matrix, &execution.with_max_allocation_bytes(bytes)).unwrap();
    assert_eq!(
        transposed
            .as_arrow()
            .as_primitive::<Int32Type>()
            .iter()
            .collect::<Vec<_>>(),
        [None, Some(4), Some(-3), Some(i32::MAX)]
    );
    assert!(array::transpose(&matrix, &execution.with_max_allocation_bytes(bytes - 1)).is_err());
}

#[test]
fn test_int32_comparisons_and_selection_preserve_nullability() {
    let input = NativeArray::from_arrow(
        Arc::new(Int32Array::from(vec![Some(i32::MIN), None, Some(i32::MAX)])),
        vec![3],
    )
    .unwrap();
    let zero = ArrayView::scalar_i32(Some(0));
    let execution = ArrayExecutionOptions::default();
    let mask = array::less(input.view(), zero, &execution).unwrap();
    assert_eq!(
        mask.as_arrow().as_boolean().iter().collect::<Vec<_>>(),
        [Some(true), None, Some(false)]
    );
    let output = array::where_(mask.view(), input.view(), zero, &execution).unwrap();
    assert_eq!(output.as_arrow().data_type(), &DataType::Int32);
    assert_eq!(
        output
            .as_arrow()
            .as_primitive::<Int32Type>()
            .iter()
            .collect::<Vec<_>>(),
        [Some(i32::MIN), Some(0), Some(0)]
    );
    assert!(matches!(
        array::neg(input.view(), &execution),
        Err(CalcFlowError::InvalidArgument { field, .. }) if field == "inputs.input.dtype"
    ));
    assert!(array::equal(input.view(), ArrayView::scalar_f64(Some(0.0)), &execution).is_err());
    assert!(
        array::where_(
            mask.view(),
            input.view(),
            ArrayView::scalar_f64(Some(0.0)),
            &execution
        )
        .is_err()
    );
}

#[test]
fn test_int32_owned_buffers_and_floating_only_kernels() {
    let values = vec![i32::MIN, -7, 0, i32::MAX];
    let pointer = values.as_ptr();
    let input = NativeArray::from_i32(values, vec![4], None).unwrap();
    assert_eq!(input.dtype(), ArrayDType::Int32);
    assert_eq!(
        input.estimated_bytes(),
        4 * size_of::<i32>() + size_of::<usize>()
    );
    assert_eq!(
        input
            .as_arrow()
            .as_primitive::<Int32Type>()
            .values()
            .as_ptr(),
        pointer
    );
    assert!(input.float_view().is_err());
    let execution = ArrayExecutionOptions::default();
    let result = array::reduce(
        input.view(),
        Reduction::Mean,
        ReductionOptions::default(),
        &execution,
    );
    assert!(
        matches!(result, Err(CalcFlowError::InvalidArgument { field, .. }) if field == "input.dtype")
    );
    let result = array::rsi(input.view(), RsiOptions::new(2).unwrap(), &execution);
    assert!(
        matches!(result, Err(CalcFlowError::InvalidArgument { field, .. }) if field == "input.dtype")
    );
    let matrix = array::reshape(&input, &[2, 2], &execution).unwrap();
    let result = array::matmul(matrix.view(), matrix.view(), &execution);
    assert!(
        matches!(result, Err(CalcFlowError::InvalidArgument { field, .. }) if field == "inputs.left.dtype")
    );
}
