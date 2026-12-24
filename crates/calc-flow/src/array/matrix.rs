use std::{
    ops::{Add, Mul},
    sync::Arc,
};

use datafusion::arrow::{
    array::{BooleanArray, PrimitiveArray, cast::AsArray},
    buffer::{BooleanBuffer, Buffer, NullBuffer},
    datatypes::{ArrowPrimitiveType, Float32Type, Float64Type, Int32Type},
};

use super::{
    ArrayDType, ArrayExecutionOptions, ArrayView, FloatValues, NativeArray, control, elementwise,
    invalid,
};
use crate::Result;

type Check<'a> = &'a mut dyn FnMut() -> Result<()>;

#[path = "matrix/matmul.rs"]
mod matmul_fast;
#[path = "matrix/transpose.rs"]
mod transpose_fast;

/// Multiplies packed rank-2 floating operands in increasing inner-index order.
///
/// Each product and addition uses the promoted dtype, starting from positive
/// zero. There is no FMA, reassociation or wider hidden accumulator.
///
/// ```
/// use calc_flow::{Result, array::{self, ArrayExecutionOptions, NativeArray}};
/// # fn main() -> Result<()> {
/// let left = NativeArray::from_f32(vec![1.0, 2.0], vec![1, 2], None)?;
/// let right = NativeArray::from_f32(vec![3.0, 4.0], vec![2, 1], None)?;
/// let product = array::matmul(left.view(), right.view(), &ArrayExecutionOptions::default())?;
/// assert_eq!(product.shape(), &[1, 1]);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns `InvalidArgument` for non-floating/nullable operands, incompatible
/// matrix dimensions, zero output width or exceeded execution limits.
pub fn matmul(
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    execution: &ArrayExecutionOptions,
) -> Result<NativeArray> {
    matmul_impl(left, right, execution, None)
}

pub(super) fn matmul_checked(
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    execution: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    check()?;
    let result = matmul_impl(left, right, execution, Some(check));
    control::finish(result, check)
}

fn matmul_impl(
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    execution: &ArrayExecutionOptions,
    check: Option<Check<'_>>,
) -> Result<NativeArray> {
    let plan = Product::new(left, right)?;
    let bytes = elementwise::required_shape_bytes(plan.dtype, plan.len, 2, false)?;
    execution.validate_allocation(plan.len, bytes, 0)?;
    let left = left.packed_float().expect("validated floating matrix");
    let right = right.packed_float().expect("validated floating matrix");
    match (left, right) {
        (FloatValues::Float32(a), FloatValues::Float32(b)) => {
            matmul_fast::matmul_dense::<f32, _, _>(a, b, plan, check)
        }
        (FloatValues::Float64(a), FloatValues::Float32(b)) => {
            matmul_fast::matmul_dense::<f64, _, _>(a, b, plan, check)
        }
        (FloatValues::Float32(a), FloatValues::Float64(b)) => {
            matmul_fast::matmul_dense::<f64, _, _>(a, b, plan, check)
        }
        (FloatValues::Float64(a), FloatValues::Float64(b)) => {
            matmul_fast::matmul_dense::<f64, _, _>(a, b, plan, check)
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Product {
    pub(super) rows: usize,
    pub(super) inner: usize,
    pub(super) columns: usize,
    pub(super) len: usize,
    pub(super) dtype: ArrayDType,
}

impl Product {
    fn new(left: ArrayView<'_>, right: ArrayView<'_>) -> Result<Self> {
        let [rows, inner] = matrix_operand(left, "inputs.left")?;
        let [right_inner, columns] = matrix_operand(right, "inputs.right")?;
        if inner != right_inner || columns == 0 {
            return Err(invalid(
                "inputs.right.shape",
                "expected matching inner size and positive output width",
            ));
        }
        let len = rows.checked_mul(columns).ok_or_else(|| {
            invalid(
                "outputs.output.elements",
                "matrix element count overflowed usize",
            )
        })?;
        let dtype = product_dtype(left.dtype(), right.dtype());
        Ok(Self {
            rows,
            inner,
            columns,
            len,
            dtype,
        })
    }
}

fn product_dtype(left: ArrayDType, right: ArrayDType) -> ArrayDType {
    if left == ArrayDType::Float32 && right == ArrayDType::Float32 {
        ArrayDType::Float32
    } else {
        ArrayDType::Float64
    }
}

fn matrix_operand(input: ArrayView<'_>, field: &str) -> Result<[usize; 2]> {
    if !input.dtype().is_float() {
        return Err(invalid(
            &format!("{field}.dtype"),
            "expected floating-point values",
        ));
    }
    let [rows, columns] = input.shape() else {
        return Err(invalid(&format!("{field}.shape"), "expected rank two"));
    };
    if input.has_nulls() {
        return Err(invalid(
            &format!("{field}.validity"),
            "matmul does not accept actual nulls",
        ));
    }
    Ok([*rows, *columns])
}

pub(super) trait Numeric: Copy + Default + Add<Output = Self> + Mul<Output = Self> {
    fn wrap(
        values: Vec<Self>,
        shape: Vec<usize>,
        validity: Option<NullBuffer>,
    ) -> Result<NativeArray>;
}

impl Numeric for f32 {
    fn wrap(
        values: Vec<Self>,
        shape: Vec<usize>,
        validity: Option<NullBuffer>,
    ) -> Result<NativeArray> {
        NativeArray::from_f32(values, shape, validity)
    }
}

impl Numeric for f64 {
    fn wrap(
        values: Vec<Self>,
        shape: Vec<usize>,
        validity: Option<NullBuffer>,
    ) -> Result<NativeArray> {
        NativeArray::from_f64(values, shape, validity)
    }
}

pub(super) fn empty_product<T: Numeric>(plan: Product, check: Check<'_>) -> Result<NativeArray> {
    let mut values = Vec::with_capacity(plan.len);
    for start in (0..plan.len).step_by(control::CHECK_INTERVAL) {
        check()?;
        values.resize(
            (start + control::CHECK_INTERVAL).min(plan.len),
            T::default(),
        );
    }
    T::wrap(values, vec![plan.rows, plan.columns], None)
}

/// Returns an owned shape alias sharing the input's immutable Arrow storage.
///
/// # Errors
///
/// Returns `InvalidArgument` for unsupported rank, changed element count,
/// overflow or exceeded element/descriptor allocation limits.
pub fn reshape(
    input: &NativeArray,
    shape: &[usize],
    execution: &ArrayExecutionOptions,
) -> Result<NativeArray> {
    reshape_checked(input, shape, execution, &mut || Ok(()))
}

pub(super) fn reshape_checked(
    input: &NativeArray,
    shape: &[usize],
    execution: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    check()?;
    let _ = input.view().reshape(shape)?;
    let bytes = shape
        .len()
        .checked_mul(size_of::<usize>())
        .ok_or_else(|| invalid("outputs.output.bytes", "shape byte count overflowed usize"))?;
    execution.validate_allocation(input.element_count(), bytes, 0)?;
    control::finish(input.with_shape(shape.to_vec()), check)
}

/// Swaps matrix axes into packed row-major order, preserving raw bits and nulls.
///
/// Scalars/vectors are identity aliases. Empty or size-one matrix axes also
/// share storage; other matrices allocate packed values and validity.
///
/// # Errors
///
/// Returns `InvalidArgument` if result elements or new buffers exceed limits.
pub fn transpose(input: &NativeArray, execution: &ArrayExecutionOptions) -> Result<NativeArray> {
    let [rows, columns] = input.shape() else {
        return reshape(input, input.shape(), execution);
    };
    if transpose_alias(input) {
        return reshape(input, &[*columns, *rows], execution);
    }
    if input.as_arrow().nulls().is_none() && input.dtype() != ArrayDType::Boolean {
        return transpose_dense_unchecked(input, execution);
    }
    transpose_checked(input, execution, &mut || Ok(()))
}

fn transpose_dense_unchecked(
    input: &NativeArray,
    execution: &ArrayExecutionOptions,
) -> Result<NativeArray> {
    let bytes = elementwise::required_shape_bytes(input.dtype(), input.element_count(), 2, false)?;
    execution.validate_allocation(input.element_count(), bytes, 0)?;
    match input.dtype() {
        ArrayDType::Float32 => {
            transpose_fast::transpose_primitive_dense::<Float32Type>(input, None)
        }
        ArrayDType::Float64 => {
            transpose_fast::transpose_primitive_dense::<Float64Type>(input, None)
        }
        ArrayDType::Int32 => transpose_fast::transpose_primitive_dense::<Int32Type>(input, None),
        ArrayDType::Boolean => unreachable!("boolean routed to checked copy"),
    }
}

pub(super) fn transpose_checked(
    input: &NativeArray,
    execution: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    check()?;
    let [rows, columns] = input.shape() else {
        return reshape_checked(input, input.shape(), execution, check);
    };
    if transpose_alias(input) {
        return reshape_checked(input, &[*columns, *rows], execution, check);
    }
    transpose_copy(input, execution, check)
}

fn transpose_alias(input: &NativeArray) -> bool {
    input.element_count() == 0 || input.shape()[0] == 1 || input.shape()[1] == 1
}

fn transpose_copy(
    input: &NativeArray,
    execution: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    let bytes = elementwise::required_shape_bytes(
        input.dtype(),
        input.element_count(),
        2,
        input.as_arrow().nulls().is_some(),
    )?;
    execution.validate_allocation(input.element_count(), bytes, 0)?;
    let result = match input.dtype() {
        ArrayDType::Float32 => transpose_primitive::<Float32Type>(input, check),
        ArrayDType::Float64 => transpose_primitive::<Float64Type>(input, check),
        ArrayDType::Int32 => transpose_primitive::<Int32Type>(input, check),
        ArrayDType::Boolean => transpose_boolean(input, check),
    };
    control::finish(result, check)
}

struct ValidityCopy<'a> {
    source: Option<&'a NullBuffer>,
    bits: Option<Vec<u8>>,
    len: usize,
}

impl<'a> ValidityCopy<'a> {
    fn new(input: &'a NativeArray) -> Self {
        let source = input.as_arrow().nulls();
        Self {
            source,
            bits: source.map(|_| vec![0; input.element_count().div_ceil(8)]),
            len: input.element_count(),
        }
    }
    fn record(&mut self, output: usize, source: usize) {
        if let Some(bits) = &mut self.bits {
            set_bit(
                bits,
                output,
                self.source
                    .expect("planned validity exists")
                    .is_valid(source),
            );
        }
    }
    fn finish(self) -> Option<NullBuffer> {
        self.bits
            .map(|bits| NullBuffer::new(BooleanBuffer::new(Buffer::from_vec(bits), 0, self.len)))
    }
}

fn set_bit(bits: &mut [u8], index: usize, value: bool) {
    if value {
        bits[index / 8] |= 1 << (index % 8);
    }
}

fn transpose_source(input: &NativeArray, output: usize) -> usize {
    let rows = input.shape()[0];
    let columns = input.shape()[1];
    (output % rows) * columns + output / rows
}

fn transpose_primitive<T: ArrowPrimitiveType>(
    input: &NativeArray,
    check: Check<'_>,
) -> Result<NativeArray>
where
    T::Native: Copy + Default + Send + Sync,
{
    if input.as_arrow().nulls().is_none() {
        return transpose_fast::transpose_primitive_dense::<T>(input, Some(check));
    }
    let mut values = Vec::with_capacity(input.element_count());
    let mut validity = ValidityCopy::new(input);
    let source = input.as_arrow().as_primitive::<T>().values();
    for index in 0..input.element_count() {
        control::checkpoint(index, check)?;
        let from = transpose_source(input, index);
        values.push(source[from]);
        validity.record(index, from);
    }
    NativeArray::from_arrow(
        Arc::new(PrimitiveArray::<T>::new(values.into(), validity.finish())),
        vec![input.shape()[1], input.shape()[0]],
    )
}

fn transpose_boolean(input: &NativeArray, check: Check<'_>) -> Result<NativeArray> {
    let source = input
        .as_arrow()
        .as_any()
        .downcast_ref::<BooleanArray>()
        .expect("dtype selected Boolean");
    let mut values = vec![0; input.element_count().div_ceil(8)];
    let mut validity = ValidityCopy::new(input);
    for index in 0..input.element_count() {
        control::checkpoint(index, check)?;
        let from = transpose_source(input, index);
        set_bit(&mut values, index, source.value(from));
        validity.record(index, from);
    }
    NativeArray::from_boolean(
        BooleanBuffer::new(Buffer::from_vec(values), 0, input.element_count()),
        vec![input.shape()[1], input.shape()[0]],
        validity.finish(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_matmul_f64(
        left: &[f64],
        right: &[f64],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Vec<f64> {
        let mut out = vec![0.0_f64; rows * cols];
        for i in 0..rows {
            for k in 0..inner {
                let a = left[i * inner + k];
                for j in 0..cols {
                    out[i * cols + j] += a * right[k * cols + j];
                }
            }
        }
        out
    }

    #[test]
    fn matmul_fast_matches_reference_bits_on_non_multiple_and_parallel_shapes() {
        let exec = ArrayExecutionOptions::default();
        for (rows, inner, cols) in [(71_usize, 83_usize, 67_usize), (131, 137, 129)] {
            let left: Vec<f64> = (0..rows * inner)
                .map(|i| (f64::from(u32::try_from(i % 29).unwrap()) - 14.0) * 0.125)
                .collect();
            let right: Vec<f64> = (0..inner * cols)
                .map(|i| (f64::from(u32::try_from(i % 23).unwrap()) - 11.0) * 0.25)
                .collect();
            let a = NativeArray::from_f64(left.clone(), vec![rows, inner], None).unwrap();
            let b = NativeArray::from_f64(right.clone(), vec![inner, cols], None).unwrap();
            let actual = matmul(a.view(), b.view(), &exec).unwrap();
            let checked = matmul_checked(a.view(), b.view(), &exec, &mut || Ok(())).unwrap();
            let expected = ref_matmul_f64(&left, &right, rows, inner, cols);
            let act_vals = actual.as_arrow().as_primitive::<Float64Type>().values();
            let chk_vals = checked.as_arrow().as_primitive::<Float64Type>().values();
            for (i, &exp) in expected.iter().enumerate() {
                assert_eq!(act_vals[i].to_bits(), exp.to_bits(), "matmul idx={i}");
                assert_eq!(chk_vals[i].to_bits(), exp.to_bits(), "checked idx={i}");
            }
        }
    }

    #[test]
    fn transpose_tiled_preserves_raw_bits_on_non_multiple_and_parallel_shapes() {
        let exec = ArrayExecutionOptions::default();
        for (rows, cols) in [(71_usize, 83_usize), (401, 353)] {
            let mut data: Vec<f64> = (0..rows * cols)
                .map(|i| f64::from(u32::try_from(i).unwrap()) * 0.5)
                .collect();
            data[0] = -0.0;
            data[17] = f64::from_bits(0x7ff8_0000_0000_0123);
            let input = NativeArray::from_f64(data.clone(), vec![rows, cols], None).unwrap();
            let actual = transpose(&input, &exec).unwrap();
            let checked = transpose_checked(&input, &exec, &mut || Ok(())).unwrap();
            assert_eq!(actual.shape(), &[cols, rows]);
            let act_vals = actual.as_arrow().as_primitive::<Float64Type>().values();
            let chk_vals = checked.as_arrow().as_primitive::<Float64Type>().values();
            for c in 0..cols {
                for r in 0..rows {
                    let expected = data[r * cols + c].to_bits();
                    assert_eq!(act_vals[c * rows + r].to_bits(), expected);
                    assert_eq!(chk_vals[c * rows + r].to_bits(), expected);
                }
            }
        }
    }

    #[test]
    fn parallel_checked_matmul_and_transpose_cancel_before_superband() {
        let exec = ArrayExecutionOptions::default();
        let mat = NativeArray::from_f64(vec![1.0; 131 * 131], vec![131, 131], None).unwrap();
        let mut calls = 0_usize;
        let err = matmul_checked(mat.view(), mat.view(), &exec, &mut || {
            calls += 1;
            if calls == 2 {
                Err(crate::CalcFlowError::Cancelled {
                    run_id: "s19".into(),
                })
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert!(matches!(err, crate::CalcFlowError::Cancelled { .. }));

        let big = NativeArray::from_f64(vec![2.0; 401 * 353], vec![401, 353], None).unwrap();
        let mut tcalls = 0_usize;
        let terr = transpose_checked(&big, &exec, &mut || {
            tcalls += 1;
            if tcalls == 2 {
                Err(crate::CalcFlowError::Cancelled {
                    run_id: "s19".into(),
                })
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert!(matches!(terr, crate::CalcFlowError::Cancelled { .. }));
    }
}
