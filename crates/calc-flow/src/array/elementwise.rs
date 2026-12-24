use datafusion::arrow::{
    array::ArrowNativeTypeOp,
    buffer::{BooleanBuffer, Buffer, NullBuffer},
};
use datafusion::common::float_semantics::normalize_float;

use super::{ArrayDType, ArrayExecutionOptions, NativeArray, control, invalid};
use crate::Result;

mod packed;
mod view;

pub use view::ArrayView;

#[derive(Clone, Copy)]
struct Shape {
    len: usize,
    dimensions: [usize; 2],
    rank: usize,
}

impl Shape {
    fn owned(self) -> Vec<usize> {
        self.dimensions[2 - self.rank..].to_vec()
    }
}

pub(super) const fn broadcast_extent(left: usize, right: usize) -> Option<usize> {
    if left == right || right == 1 {
        Some(left)
    } else if left == 1 {
        Some(right)
    } else {
        None
    }
}

fn padded_shape(input: ArrayView<'_>) -> [usize; 2] {
    match input.shape() {
        [] => [1, 1],
        [columns] => [1, *columns],
        [rows, columns] => [*rows, *columns],
        _ => unreachable!("array views have rank at most two"),
    }
}

fn resolve_shape(inputs: &[(ArrayView<'_>, &str)]) -> Result<Shape> {
    let rank = inputs
        .iter()
        .map(|(input, _)| input.shape().len())
        .max()
        .expect("elementwise operations have an input");
    let mut dimensions: Option<[usize; 2]> = None;
    for &(input, field) in inputs.iter().filter(|(input, _)| !input.is_scalar()) {
        let current = padded_shape(input);
        dimensions = Some(match dimensions {
            None => current,
            Some([rows, columns]) if rank == 2 => {
                let extent = |left, right| {
                    broadcast_extent(left, right)
                        .ok_or_else(|| invalid(field, "operand extents must agree or be one"))
                };
                [extent(rows, current[0])?, extent(columns, current[1])?]
            }
            Some(previous) if previous == current => current,
            Some(_) => return Err(invalid(field, "expected identical shapes or a scalar")),
        });
    }
    let dimensions = dimensions.unwrap_or([1, 1]);
    let len = dimensions[0]
        .checked_mul(dimensions[1])
        .ok_or_else(|| invalid("outputs.output.elements", "element count overflowed usize"))?;
    Ok(Shape {
        len,
        dimensions,
        rank,
    })
}

#[derive(Clone, Copy)]
enum Position {
    Identity,
    Constant,
    Row(usize),
    Column(usize),
}

impl Position {
    fn at(self, index: usize) -> usize {
        match self {
            Self::Identity => index,
            Self::Constant => 0,
            Self::Row(width) => index / width,
            Self::Column(width) => index % width,
        }
    }
}

#[derive(Clone, Copy)]
struct BroadcastView<'a> {
    input: ArrayView<'a>,
    position: Position,
}

impl<'a> BroadcastView<'a> {
    fn new(input: ArrayView<'a>, output: Shape) -> Self {
        if input.len() == 1 {
            return Self {
                input,
                position: Position::Constant,
            };
        }
        let [input_rows, input_columns] = padded_shape(input);
        let [rows, columns] = output.dimensions;
        // Indexing only runs for nonempty outputs, so columns is nonzero then.
        let position = match (input_rows == rows, input_columns == columns) {
            (true, true) => Position::Identity,
            (false, true) => Position::Column(columns),
            (true, false) => Position::Row(columns),
            (false, false) => unreachable!("both input extents would have to be one"),
        };
        Self { input, position }
    }

    fn number32(&self, index: usize) -> Option<f32> {
        self.input.number32(self.position.at(index))
    }

    fn number64(&self, index: usize) -> Option<f64> {
        self.input.number64(self.position.at(index))
    }

    fn int32(&self, index: usize) -> Option<i32> {
        self.input.int32(self.position.at(index))
    }

    fn boolean(&self, index: usize) -> Option<bool> {
        self.input.boolean(self.position.at(index))
    }
}

fn numeric_dtype(input: ArrayView<'_>, field: &str) -> Result<ArrayDType> {
    match input.dtype() {
        ArrayDType::Float32 | ArrayDType::Float64 => Ok(input.dtype()),
        ArrayDType::Boolean | ArrayDType::Int32 => {
            Err(invalid(field, "expected a floating-point operand"))
        }
    }
}

fn numeric_promotion(left: ArrayView<'_>, right: ArrayView<'_>) -> Result<ArrayDType> {
    let left = numeric_dtype(left, "inputs.left.dtype")?;
    let right = numeric_dtype(right, "inputs.right.dtype")?;
    Ok(
        if left == ArrayDType::Float32 && right == ArrayDType::Float32 {
            ArrayDType::Float32
        } else {
            ArrayDType::Float64
        },
    )
}

fn validate_output(
    dtype: ArrayDType,
    shape: Shape,
    nullable: bool,
    execution: &ArrayExecutionOptions,
) -> Result<()> {
    let bytes = required_shape_bytes(dtype, shape.len, shape.rank, nullable)?;
    execution.validate_allocation(shape.len, bytes, 0)
}

pub(super) fn required_bytes(
    dtype: ArrayDType,
    len: usize,
    scalar: bool,
    nullable: bool,
) -> Result<usize> {
    required_shape_bytes(dtype, len, usize::from(!scalar), nullable)
}

pub(super) fn required_shape_bytes(
    dtype: ArrayDType,
    len: usize,
    rank: usize,
    nullable: bool,
) -> Result<usize> {
    let shape_bytes = rank
        .checked_mul(size_of::<usize>())
        .ok_or_else(|| invalid("outputs.output.bytes", "shape byte count overflowed usize"))?;
    let values = match dtype {
        ArrayDType::Float32 => len.checked_mul(size_of::<f32>()),
        ArrayDType::Float64 => len.checked_mul(size_of::<f64>()),
        ArrayDType::Int32 => len.checked_mul(size_of::<i32>()),
        ArrayDType::Boolean => Some(len.div_ceil(8)),
    };
    values
        .and_then(|bytes| bytes.checked_add(if nullable { len.div_ceil(8) } else { 0 }))
        .and_then(|bytes| bytes.checked_add(shape_bytes))
        .ok_or_else(|| invalid("outputs.output.bytes", "output byte count overflowed usize"))
}

struct Validity {
    bits: Option<Vec<u8>>,
    len: usize,
    has_nulls: bool,
}

impl Validity {
    fn new(len: usize, nullable: bool) -> Self {
        Self {
            bits: nullable.then(|| vec![0; len.div_ceil(8)]),
            len,
            has_nulls: false,
        }
    }

    fn record(&mut self, index: usize, valid: bool) {
        if valid {
            if let Some(bits) = &mut self.bits {
                bits[index / 8] |= 1 << (index % 8);
            }
        } else {
            self.has_nulls = true;
        }
    }

    fn finish(self) -> Option<NullBuffer> {
        self.has_nulls.then(|| {
            let bits = self
                .bits
                .expect("nullable output requires a planned bitmap");
            NullBuffer::new(BooleanBuffer::new(Buffer::from_vec(bits), 0, self.len))
        })
    }
}

trait PrimitiveOutput: Copy + Default {
    const DTYPE: ArrayDType;

    fn wrap(
        values: Vec<Self>,
        shape: Vec<usize>,
        validity: Option<NullBuffer>,
    ) -> Result<NativeArray>;
}

impl PrimitiveOutput for f32 {
    const DTYPE: ArrayDType = ArrayDType::Float32;

    fn wrap(
        values: Vec<Self>,
        shape: Vec<usize>,
        validity: Option<NullBuffer>,
    ) -> Result<NativeArray> {
        NativeArray::from_f32(values, shape, validity)
    }
}

impl PrimitiveOutput for f64 {
    const DTYPE: ArrayDType = ArrayDType::Float64;

    fn wrap(
        values: Vec<Self>,
        shape: Vec<usize>,
        validity: Option<NullBuffer>,
    ) -> Result<NativeArray> {
        NativeArray::from_f64(values, shape, validity)
    }
}

impl PrimitiveOutput for i32 {
    const DTYPE: ArrayDType = ArrayDType::Int32;

    fn wrap(
        values: Vec<Self>,
        shape: Vec<usize>,
        validity: Option<NullBuffer>,
    ) -> Result<NativeArray> {
        NativeArray::from_i32(values, shape, validity)
    }
}

fn primitive_output<T: PrimitiveOutput>(
    shape: Shape,
    nullable: bool,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
    mut row: impl FnMut(usize) -> Option<T>,
) -> Result<NativeArray> {
    check()?;
    validate_output(T::DTYPE, shape, nullable, execution)?;
    let mut values = vec![T::default(); shape.len];
    let mut validity = Validity::new(shape.len, nullable);
    for (index, value) in values.iter_mut().enumerate() {
        control::checkpoint(index, check)?;
        let result = row(index);
        if let Some(result) = result {
            *value = result;
        }
        validity.record(index, result.is_some());
    }
    let result = T::wrap(values, shape.owned(), validity.finish())?;
    check()?;
    Ok(result)
}

#[allow(
    clippy::unnecessary_wraps,
    reason = "matches &mut dyn FnMut() -> Result<()> fallback signature"
)]
fn noop_check() -> Result<()> {
    Ok(())
}

#[derive(Clone, Copy)]
struct EvalLayout<'a> {
    dtype: ArrayDType,
    shape: Shape,
    nullable: bool,
    execution: &'a ArrayExecutionOptions,
}

fn numeric_unary(
    input: ArrayView<'_>,
    execution: &ArrayExecutionOptions,
    heavy: bool,
    operation32: Option<fn(f32) -> f32>,
    operation64: impl Fn(f64) -> f64 + Sync,
) -> Result<NativeArray> {
    let dtype = numeric_dtype(input, "inputs.input.dtype")?;
    let shape = resolve_shape(&[(input, "inputs.input.shape")])?;
    if let (ArrayDType::Float32, Some(operation32)) = (dtype, operation32) {
        if let Some(fast) = packed::try_unary_f32(input, shape, execution, None, operation32) {
            return fast;
        }
        return primitive_output(
            shape,
            input.has_nulls(),
            execution,
            &mut noop_check,
            |index| input.number32(index).map(operation32),
        );
    }
    if let Some(fast) = packed::try_unary_f64(input, shape, execution, None, heavy, &operation64) {
        return fast;
    }
    primitive_output(
        shape,
        input.has_nulls(),
        execution,
        &mut noop_check,
        |index| input.number64(index).map(&operation64),
    )
}

fn numeric_unary_checked(
    input: ArrayView<'_>,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
    heavy: bool,
    operation32: Option<fn(f32) -> f32>,
    operation64: impl Fn(f64) -> f64 + Sync,
) -> Result<NativeArray> {
    let dtype = numeric_dtype(input, "inputs.input.dtype")?;
    let shape = resolve_shape(&[(input, "inputs.input.shape")])?;
    if let (ArrayDType::Float32, Some(operation32)) = (dtype, operation32) {
        if let Some(fast) = packed::try_unary_f32(input, shape, execution, Some(check), operation32)
        {
            return fast;
        }
        return primitive_output(shape, input.has_nulls(), execution, check, |index| {
            input.number32(index).map(operation32)
        });
    }
    if let Some(fast) =
        packed::try_unary_f64(input, shape, execution, Some(check), heavy, &operation64)
    {
        return fast;
    }
    primitive_output(shape, input.has_nulls(), execution, check, |index| {
        input.number64(index).map(&operation64)
    })
}

fn numeric_binary_fallback(
    layout: EvalLayout<'_>,
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    check: &mut dyn FnMut() -> Result<()>,
    operation32: impl Fn(f32, f32) -> f32,
    operation64: impl Fn(f64, f64) -> f64,
) -> Result<NativeArray> {
    let left = BroadcastView::new(left, layout.shape);
    let right = BroadcastView::new(right, layout.shape);
    match layout.dtype {
        ArrayDType::Float32 => primitive_output(
            layout.shape,
            layout.nullable,
            layout.execution,
            check,
            |index| {
                left.number32(index)
                    .zip(right.number32(index))
                    .map(|(l, r)| operation32(l, r))
            },
        ),
        ArrayDType::Float64 => primitive_output(
            layout.shape,
            layout.nullable,
            layout.execution,
            check,
            |index| {
                left.number64(index)
                    .zip(right.number64(index))
                    .map(|(l, r)| operation64(l, r))
            },
        ),
        ArrayDType::Boolean | ArrayDType::Int32 => unreachable!("floating dtype was validated"),
    }
}

fn try_binary_packed(
    layout: EvalLayout<'_>,
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    check: Option<&mut dyn FnMut() -> Result<()>>,
    heavy: bool,
    operation32: &(impl Fn(f32, f32) -> f32 + Sync),
    operation64: &(impl Fn(f64, f64) -> f64 + Sync),
) -> Option<Result<NativeArray>> {
    match layout.dtype {
        ArrayDType::Float32 => packed::try_binary_f32(
            left,
            right,
            layout.shape,
            layout.execution,
            check,
            heavy,
            operation32,
        ),
        ArrayDType::Float64 => packed::try_binary_f64(
            left,
            right,
            layout.shape,
            layout.execution,
            check,
            heavy,
            operation64,
        ),
        ArrayDType::Boolean | ArrayDType::Int32 => None,
    }
}

fn numeric_binary(
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    execution: &ArrayExecutionOptions,
    heavy: bool,
    operation32: impl Fn(f32, f32) -> f32 + Sync,
    operation64: impl Fn(f64, f64) -> f64 + Sync,
) -> Result<NativeArray> {
    let dtype = numeric_promotion(left, right)?;
    let shape = resolve_shape(&[(left, "inputs.left.shape"), (right, "inputs.right.shape")])?;
    let layout = EvalLayout {
        dtype,
        shape,
        nullable: left.has_nulls() || right.has_nulls(),
        execution,
    };
    if let Some(fast) =
        try_binary_packed(layout, left, right, None, heavy, &operation32, &operation64)
    {
        return fast;
    }
    numeric_binary_fallback(
        layout,
        left,
        right,
        &mut noop_check,
        operation32,
        operation64,
    )
}

fn numeric_binary_checked(
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
    heavy: bool,
    operation32: impl Fn(f32, f32) -> f32 + Sync,
    operation64: impl Fn(f64, f64) -> f64 + Sync,
) -> Result<NativeArray> {
    let dtype = numeric_promotion(left, right)?;
    let shape = resolve_shape(&[(left, "inputs.left.shape"), (right, "inputs.right.shape")])?;
    let layout = EvalLayout {
        dtype,
        shape,
        nullable: left.has_nulls() || right.has_nulls(),
        execution,
    };
    if let Some(fast) = try_binary_packed(
        layout,
        left,
        right,
        Some(check),
        heavy,
        &operation32,
        &operation64,
    ) {
        return fast;
    }
    numeric_binary_fallback(layout, left, right, check, operation32, operation64)
}

pub(super) struct OwnedF64 {
    pub values: Vec<f64>,
    pub validity: Option<NullBuffer>,
    pub shape: Box<[usize]>,
}

fn numeric_owned(
    left: OwnedF64,
    right: ArrayView<'_>,
    execution: &ArrayExecutionOptions,
    operation: impl Fn(f64, f64) -> f64 + Sync,
) -> Result<NativeArray> {
    let OwnedF64 {
        mut values,
        validity,
        shape,
    } = left;
    let len = values.len();
    let rank = shape.len();
    let mut dimensions = [1; 2];
    dimensions[2 - rank..].copy_from_slice(&shape);
    let shape_out = Shape {
        len,
        dimensions,
        rank,
    };
    let left_nullable = validity.as_ref().is_some_and(|mask| mask.null_count() != 0);
    let nullable = left_nullable || right.has_nulls();
    // The live input already accounts for the reused values and shape.
    let bytes = required_shape_bytes(ArrayDType::Float64, len, rank, nullable)?
        - size_of_val(values.as_slice())
        - size_of_val(shape.as_ref());
    execution.validate_allocation(len, bytes, 0)?;
    if !nullable && packed::apply_owned_binary_dense(&mut values, &shape, right, &operation) {
        return NativeArray::from_f64(values, shape.into_vec(), None);
    }
    let validity = update_broadcast_values(
        &mut values,
        validity.as_ref(),
        BroadcastView::new(right, shape_out),
        nullable,
        operation,
    );
    NativeArray::from_f64(values, shape.into_vec(), validity)
}

fn update_broadcast_values(
    values: &mut [f64],
    validity: Option<&NullBuffer>,
    right: BroadcastView<'_>,
    nullable: bool,
    mut operation: impl FnMut(f64, f64) -> f64,
) -> Option<NullBuffer> {
    let mut output_validity = Validity::new(values.len(), nullable);
    for (index, value) in values.iter_mut().enumerate() {
        let result = if validity.is_none_or(|mask| mask.is_valid(index)) {
            right.number64(index).map(|right| operation(*value, right))
        } else {
            None
        };
        output_validity.record(index, result.is_some());
        *value = result.unwrap_or_default();
    }
    output_validity.finish()
}

pub(super) fn can_reuse_left(left: ArrayView<'_>, right: ArrayView<'_>) -> bool {
    left.dtype() == ArrayDType::Float64
        && right.dtype().is_float()
        && resolve_shape(&[(left, "inputs.left.shape"), (right, "inputs.right.shape")])
            .is_ok_and(|output| left.shape() == &output.dimensions[2 - output.rank..])
}

macro_rules! unary {
    ($name:ident, $checked:ident, $owned:ident, $heavy:expr, $doc:literal, $f32:expr, $f64:expr) => {
        #[doc = $doc]
        #[doc = "\n# Errors\n\nReturns `InvalidArgument` for non-floating input or exceeded output limits."]
        pub fn $name(input: ArrayView<'_>, execution: &ArrayExecutionOptions) -> Result<NativeArray> {
            numeric_unary(input, execution, $heavy, $f32, $f64)
        }
        pub(super) fn $checked(input: ArrayView<'_>, execution: &ArrayExecutionOptions, check: &mut dyn FnMut() -> Result<()>) -> Result<NativeArray> {
            numeric_unary_checked(input, execution, check, $heavy, $f32, $f64)
        }
        pub(super) fn $owned(left: OwnedF64, execution: &ArrayExecutionOptions) -> Result<NativeArray> {
            packed::unary_owned_f64(left, execution, $heavy, $f64)
        }
    };
}

unary!(
    neg,
    neg_checked,
    neg_owned,
    false,
    "Negates floating values, propagating nulls.",
    Some(|value| -value),
    |value| -value
);
unary!(
    abs,
    abs_checked,
    abs_owned,
    false,
    "Returns floating absolute values, propagating nulls.",
    Some(f32::abs),
    f64::abs
);
unary!(
    sqrt,
    sqrt_checked,
    sqrt_owned,
    true,
    "Returns Float64 square roots. Negative finite values yield valid NaNs.",
    None,
    f64::sqrt
);
unary!(
    log,
    log_checked,
    log_owned,
    true,
    "Returns Float64 natural logarithms with valid IEEE special values.",
    None,
    f64::ln
);
unary!(
    exp,
    exp_checked,
    exp_owned,
    true,
    "Returns Float64 exponentials with valid IEEE special values.",
    None,
    f64::exp
);

macro_rules! binary {
    ($name:ident, $checked:ident, $owned:ident, $doc:literal, $operator:tt) => {
        #[doc = $doc]
        #[doc = "\n# Errors\n\nReturns `InvalidArgument` for incompatible floating operands, operand shapes, or output limits."]
        pub fn $name(left: ArrayView<'_>, right: ArrayView<'_>, execution: &ArrayExecutionOptions) -> Result<NativeArray> {
            numeric_binary(left, right, execution, false, |left, right| left $operator right, |left, right| left $operator right)
        }
        pub(super) fn $checked(left: ArrayView<'_>, right: ArrayView<'_>, execution: &ArrayExecutionOptions, check: &mut dyn FnMut() -> Result<()>) -> Result<NativeArray> {
            numeric_binary_checked(left, right, execution, check, false, |left, right| left $operator right, |left, right| left $operator right)
        }
        pub(super) fn $owned(left: OwnedF64, right: ArrayView<'_>, execution: &ArrayExecutionOptions) -> Result<NativeArray> {
            numeric_owned(left, right, execution, |left, right| left $operator right)
        }
    };
}

binary!(add, add_checked, add_owned, "Adds floating operands with scalar or matrix-axis broadcasting.", +);
binary!(subtract, subtract_checked, subtract_owned, "Subtracts floating operands with scalar or matrix-axis broadcasting.", -);
binary!(multiply, multiply_checked, multiply_owned, "Multiplies floating operands with scalar or matrix-axis broadcasting.", *);
binary!(divide, divide_checked, divide_owned, "Divides floating operands; division by zero remains an IEEE value.", /);

/// Raises floating values to a bounded, valid scalar exponent.
///
/// # Errors
///
/// Returns [`crate::CalcFlowError::InvalidArgument`] for incompatible operands,
/// a non-scalar/null/non-finite exponent, exponent magnitude above 64, or limits.
pub fn pow(
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    execution: &ArrayExecutionOptions,
) -> Result<NativeArray> {
    validate_pow_inputs(left, right)?;
    numeric_binary(left, right, execution, true, f32::powf, f64::powf)
}

fn validate_pow_inputs(left: ArrayView<'_>, right: ArrayView<'_>) -> Result<()> {
    numeric_dtype(left, "inputs.left.dtype")?;
    numeric_dtype(right, "inputs.right.dtype")?;
    if !right.is_scalar() {
        return Err(invalid("inputs.right.shape", "exponent must be a scalar"));
    }
    let exponent = right.number64(0);
    if exponent.is_none_or(|value| !value.is_finite() || value.abs() > 64.0) {
        return Err(invalid(
            "right.value",
            "requires a finite non-null scalar exponent with magnitude at most 64",
        ));
    }
    Ok(())
}

pub(super) fn pow_checked(
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<NativeArray> {
    validate_pow_inputs(left, right)?;
    numeric_binary_checked(left, right, execution, check, true, f32::powf, f64::powf)
}

fn boolean_dtype(input: ArrayView<'_>, field: &str) -> Result<()> {
    if input.dtype() == ArrayDType::Boolean {
        Ok(())
    } else {
        Err(invalid(field, "expected a Boolean operand"))
    }
}

fn boolean_output(
    shape: Shape,
    nullable: bool,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
    mut row: impl FnMut(usize) -> Option<bool>,
) -> Result<NativeArray> {
    check()?;
    validate_output(ArrayDType::Boolean, shape, nullable, execution)?;
    let mut values = vec![0_u8; shape.len.div_ceil(8)];
    let mut validity = Validity::new(shape.len, nullable);
    for index in 0..shape.len {
        control::checkpoint(index, check)?;
        let result = row(index);
        if result == Some(true) {
            values[index / 8] |= 1 << (index % 8);
        }
        validity.record(index, result.is_some());
    }
    let result = NativeArray::from_boolean(
        BooleanBuffer::new(Buffer::from_vec(values), 0, shape.len),
        shape.owned(),
        validity.finish(),
    )?;
    check()?;
    Ok(result)
}

// Shape validation has proved the non-scalar operand is contiguous whenever
// it already holds every output position.
fn packed_scalar_f64<'a>(
    left: ArrayView<'a>,
    right: ArrayView<'a>,
    shape: Shape,
) -> Option<(&'a [f64], ArrayView<'a>, bool)> {
    let (scalar, vector, scalar_on_left) = if left.is_scalar() {
        (left, right, true)
    } else {
        (right, left, false)
    };
    if !scalar.is_scalar() || vector.len() != shape.len {
        return None;
    }
    Some((vector.packed_f64()?, scalar, scalar_on_left))
}

fn compare_dtype(left: ArrayView<'_>, right: ArrayView<'_>) -> Result<ArrayDType> {
    if left.dtype() == ArrayDType::Int32 && right.dtype() == ArrayDType::Int32 {
        Ok(ArrayDType::Int32)
    } else {
        numeric_promotion(left, right)
    }
}

fn compare_int_fallback(
    layout: EvalLayout<'_>,
    left: BroadcastView<'_>,
    right: BroadcastView<'_>,
    check: &mut dyn FnMut() -> Result<()>,
    mut compare_integer: impl FnMut(i32, i32) -> bool,
) -> Result<NativeArray> {
    boolean_output(
        layout.shape,
        layout.nullable,
        layout.execution,
        check,
        |index| Some(compare_integer(left.int32(index)?, right.int32(index)?)),
    )
}

fn compare_f32_fallback(
    layout: EvalLayout<'_>,
    left: BroadcastView<'_>,
    right: BroadcastView<'_>,
    check: &mut dyn FnMut() -> Result<()>,
    mut compare_f32: impl FnMut(f32, f32) -> bool,
) -> Result<NativeArray> {
    boolean_output(
        layout.shape,
        layout.nullable,
        layout.execution,
        check,
        |index| {
            Some(compare_f32(
                normalize_float(left.number32(index)?),
                normalize_float(right.number32(index)?),
            ))
        },
    )
}

fn compare_f64_fallback(
    layout: EvalLayout<'_>,
    left: BroadcastView<'_>,
    right: BroadcastView<'_>,
    check: &mut dyn FnMut() -> Result<()>,
    mut compare_f64: impl FnMut(f64, f64) -> bool,
) -> Result<NativeArray> {
    boolean_output(
        layout.shape,
        layout.nullable,
        layout.execution,
        check,
        |index| {
            Some(compare_f64(
                normalize_float(left.number64(index)?),
                normalize_float(right.number64(index)?),
            ))
        },
    )
}

fn compare_fallback(
    layout: EvalLayout<'_>,
    left: BroadcastView<'_>,
    right: BroadcastView<'_>,
    check: &mut dyn FnMut() -> Result<()>,
    compare_f32: impl FnMut(f32, f32) -> bool,
    compare_f64: impl FnMut(f64, f64) -> bool,
    compare_integer: impl FnMut(i32, i32) -> bool,
) -> Result<NativeArray> {
    match layout.dtype {
        ArrayDType::Int32 => compare_int_fallback(layout, left, right, check, compare_integer),
        ArrayDType::Float32 => compare_f32_fallback(layout, left, right, check, compare_f32),
        ArrayDType::Float64 => compare_f64_fallback(layout, left, right, check, compare_f64),
        ArrayDType::Boolean => unreachable!("numeric comparisons require numeric operands"),
    }
}

fn compare(
    (left, right): (ArrayView<'_>, ArrayView<'_>),
    execution: &ArrayExecutionOptions,
    mut check: Option<&mut dyn FnMut() -> Result<()>>,
    op: packed::CmpOp,
    compare_f32: impl FnMut(f32, f32) -> bool,
    compare_f64: impl FnMut(f64, f64) -> bool,
    compare_integer: impl FnMut(i32, i32) -> bool,
) -> Result<NativeArray> {
    let dtype = compare_dtype(left, right)?;
    let shape = resolve_shape(&[(left, "inputs.left.shape"), (right, "inputs.right.shape")])?;
    let nullable = left.has_nulls() || right.has_nulls();
    if !nullable
        && let Some(fast) =
            packed::try_compare(left, right, dtype, shape, execution, &mut check, op)
    {
        return fast;
    }
    let layout = EvalLayout {
        dtype,
        shape,
        nullable,
        execution,
    };
    compare_fallback(
        layout,
        BroadcastView::new(left, shape),
        BroadcastView::new(right, shape),
        check.unwrap_or(&mut noop_check),
        compare_f32,
        compare_f64,
        compare_integer,
    )
}

fn boolean_binary(
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    execution: &ArrayExecutionOptions,
    mut check: Option<&mut dyn FnMut() -> Result<()>>,
    fast_op: packed::BoolBinOp,
    mut operation: impl FnMut(Option<bool>, Option<bool>) -> Option<bool>,
) -> Result<NativeArray> {
    boolean_dtype(left, "inputs.left.dtype")?;
    boolean_dtype(right, "inputs.right.dtype")?;
    let shape = resolve_shape(&[(left, "inputs.left.shape"), (right, "inputs.right.shape")])?;
    if let Some(fast) =
        packed::try_boolean_binary(left, right, shape, execution, &mut check, fast_op)
    {
        return fast;
    }
    let nullable = left.has_nulls() || right.has_nulls();
    let left = BroadcastView::new(left, shape);
    let right = BroadcastView::new(right, shape);
    boolean_output(
        shape,
        nullable,
        execution,
        check.unwrap_or(&mut noop_check),
        |index| operation(left.boolean(index), right.boolean(index)),
    )
}

macro_rules! ordered {
    ($name:ident, $checked:ident, $operator:tt, $compare_float:ident, $cmp_op:ident) => {
        #[doc = concat!("Compares floating or Int32 operands using `", stringify!($operator), "`, propagating nulls.")]
        #[doc = "\nFloating comparisons use IEEE total order with signed zeros treated as equal."]
        #[doc = "\n# Errors\n\nReturns `InvalidArgument` for incompatible floating or Int32 operands, operand shapes, or output limits."]
        pub fn $name(left: ArrayView<'_>, right: ArrayView<'_>, execution: &ArrayExecutionOptions) -> Result<NativeArray> {
            compare((left, right), execution, None, packed::CmpOp::$cmp_op, ArrowNativeTypeOp::$compare_float, ArrowNativeTypeOp::$compare_float, |left, right| left $operator right)
        }
        pub(super) fn $checked(left: ArrayView<'_>, right: ArrayView<'_>, execution: &ArrayExecutionOptions, check: &mut dyn FnMut() -> Result<()>) -> Result<NativeArray> {
            compare((left, right), execution, Some(check), packed::CmpOp::$cmp_op, ArrowNativeTypeOp::$compare_float, ArrowNativeTypeOp::$compare_float, |left, right| left $operator right)
        }
    };
}

ordered!(less, less_checked, <, is_lt, Lt);
ordered!(less_equal, less_equal_checked, <=, is_le, Le);
ordered!(greater, greater_checked, >, is_gt, Gt);
ordered!(greater_equal, greater_equal_checked, >=, is_ge, Ge);

macro_rules! equality {
    ($name:ident, $checked:ident, $operator:tt, $compare_float:ident, $cmp_op:ident, $bool_op:ident) => {
        #[doc = concat!("Compares floating, Int32 or Boolean operands using `", stringify!($operator), "`, propagating nulls.")]
        #[doc = "\nFloating comparisons use IEEE total order with signed zeros treated as equal."]
        #[doc = "\n# Errors\n\nReturns `InvalidArgument` for incompatible operand types or shapes, or output limits."]
        pub fn $name(left: ArrayView<'_>, right: ArrayView<'_>, execution: &ArrayExecutionOptions) -> Result<NativeArray> {
            if left.dtype() == ArrayDType::Boolean {
                boolean_binary(left, right, execution, None, packed::BoolBinOp::$bool_op, |left, right| Some(left? $operator right?))
            } else {
                compare((left, right), execution, None, packed::CmpOp::$cmp_op, ArrowNativeTypeOp::$compare_float, ArrowNativeTypeOp::$compare_float, |left, right| left $operator right)
            }
        }
        pub(super) fn $checked(left: ArrayView<'_>, right: ArrayView<'_>, execution: &ArrayExecutionOptions, check: &mut dyn FnMut() -> Result<()>) -> Result<NativeArray> {
            if left.dtype() == ArrayDType::Boolean {
                boolean_binary(left, right, execution, Some(check), packed::BoolBinOp::$bool_op, |left, right| Some(left? $operator right?))
            } else {
                compare((left, right), execution, Some(check), packed::CmpOp::$cmp_op, ArrowNativeTypeOp::$compare_float, ArrowNativeTypeOp::$compare_float, |left, right| left $operator right)
            }
        }
    };
}

equality!(equal, equal_checked, ==, is_eq, Eq, Eq);
equality!(not_equal, not_equal_checked, !=, is_ne, Ne, Ne);

fn logical_not_impl(
    input: ArrayView<'_>,
    execution: &ArrayExecutionOptions,
    mut check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    boolean_dtype(input, "inputs.input.dtype")?;
    let shape = resolve_shape(&[(input, "inputs.input.shape")])?;
    if let Some(fast) = packed::try_logical_not(input, shape, execution, &mut check) {
        return fast;
    }
    boolean_output(
        shape,
        input.has_nulls(),
        execution,
        check.unwrap_or(&mut noop_check),
        |index| input.boolean(index).map(|value| !value),
    )
}

/// Negates Boolean values, propagating nulls.
///
/// # Errors
///
/// Returns [`crate::CalcFlowError::InvalidArgument`] for non-Boolean input or limits.
pub fn logical_not(input: ArrayView<'_>, execution: &ArrayExecutionOptions) -> Result<NativeArray> {
    logical_not_impl(input, execution, None)
}

pub(super) fn logical_not_checked(
    input: ArrayView<'_>,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<NativeArray> {
    logical_not_impl(input, execution, Some(check))
}

fn kleene_and(left: Option<bool>, right: Option<bool>) -> Option<bool> {
    match (left, right) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), Some(true)) => Some(true),
        _ => None,
    }
}

fn kleene_or(left: Option<bool>, right: Option<bool>) -> Option<bool> {
    match (left, right) {
        (Some(true), _) | (_, Some(true)) => Some(true),
        (Some(false), Some(false)) => Some(false),
        _ => None,
    }
}

macro_rules! logical {
    ($name:ident, $checked:ident, $bool_op:ident, $doc:literal, $operation:expr) => {
        #[doc = $doc]
        #[doc = "\n# Errors\n\nReturns `InvalidArgument` for non-Boolean operands, operand shapes, or output limits."]
        pub fn $name(left: ArrayView<'_>, right: ArrayView<'_>, execution: &ArrayExecutionOptions) -> Result<NativeArray> {
            boolean_binary(left, right, execution, None, packed::BoolBinOp::$bool_op, $operation)
        }
        pub(super) fn $checked(left: ArrayView<'_>, right: ArrayView<'_>, execution: &ArrayExecutionOptions, check: &mut dyn FnMut() -> Result<()>) -> Result<NativeArray> {
            boolean_binary(left, right, execution, Some(check), packed::BoolBinOp::$bool_op, $operation)
        }
    };
}

logical!(
    logical_and,
    logical_and_checked,
    And,
    "Computes Kleene AND: false AND null is false.",
    kleene_and
);
logical!(
    logical_or,
    logical_or_checked,
    Or,
    "Computes Kleene OR: true OR null is true.",
    kleene_or
);
logical!(
    logical_xor,
    logical_xor_checked,
    Xor,
    "Computes Boolean XOR, propagating either null.",
    |left, right| Some(left? ^ right?)
);

fn branch_dtype(if_true: ArrayView<'_>, if_false: ArrayView<'_>) -> Result<ArrayDType> {
    match (if_true.dtype(), if_false.dtype()) {
        (ArrayDType::Boolean, ArrayDType::Boolean) => Ok(ArrayDType::Boolean),
        (ArrayDType::Int32, ArrayDType::Int32) => Ok(ArrayDType::Int32),
        (ArrayDType::Int32, _) | (_, ArrayDType::Int32) => Err(invalid(
            "if_false.dtype",
            "an Int32 branch requires another Int32 branch",
        )),
        (ArrayDType::Float32, ArrayDType::Float32) => Ok(ArrayDType::Float32),
        (ArrayDType::Boolean, _) | (_, ArrayDType::Boolean) => Err(invalid(
            "if_false.dtype",
            "branches must both be Boolean or both be floating-point",
        )),
        (ArrayDType::Float32, ArrayDType::Float64)
        | (ArrayDType::Float64, ArrayDType::Float32 | ArrayDType::Float64) => {
            Ok(ArrayDType::Float64)
        }
    }
}

fn select<'a, T>(
    condition: Option<bool>,
    if_true: BroadcastView<'a>,
    if_false: BroadcastView<'a>,
    index: usize,
    value: impl FnOnce(&BroadcastView<'a>, usize) -> Option<T>,
) -> Option<T> {
    if condition == Some(true) {
        value(&if_true, index)
    } else {
        value(&if_false, index)
    }
}

fn selection_layout(
    condition: ArrayView<'_>,
    if_true: ArrayView<'_>,
    if_false: ArrayView<'_>,
) -> Result<(ArrayDType, Shape, bool)> {
    boolean_dtype(condition, "condition.dtype")?;
    let dtype = branch_dtype(if_true, if_false)?;
    let shape = resolve_shape(&[
        (condition, "condition.shape"),
        (if_true, "if_true.shape"),
        (if_false, "if_false.shape"),
    ])?;
    let nullable = if_true.has_nulls() || if_false.has_nulls();
    Ok((dtype, shape, nullable))
}

/// Selects values using a Boolean condition and explicit scalar broadcasting.
///
/// A false or null condition selects the false branch, as in SQL `CASE WHEN`.
/// Only the selected branch value is read. Both branches participate in dtype,
/// shape, and allocation validation.
///
/// # Examples
///
/// ```
/// use calc_flow::{Result, array::{ArrayExecutionOptions, ArrayView, where_}};
/// # fn main() -> Result<()> {
/// let result = where_(
///     ArrayView::scalar_boolean(Some(true)),
///     ArrayView::scalar_f32(Some(2.0)),
///     ArrayView::scalar_f64(Some(3.0)),
///     &ArrayExecutionOptions::default(),
/// )?;
/// assert!(result.shape().is_empty());
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`crate::CalcFlowError::InvalidArgument`] for a non-Boolean condition,
/// incompatible branch dtypes, operand shapes, or exceeded output limits.
pub fn where_(
    condition: ArrayView<'_>,
    if_true: ArrayView<'_>,
    if_false: ArrayView<'_>,
    execution: &ArrayExecutionOptions,
) -> Result<NativeArray> {
    where_impl(condition, if_true, if_false, execution, None)
}

pub(super) fn where_checked(
    condition: ArrayView<'_>,
    if_true: ArrayView<'_>,
    if_false: ArrayView<'_>,
    execution: &ArrayExecutionOptions,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<NativeArray> {
    where_impl(condition, if_true, if_false, execution, Some(check))
}

enum DenseWhere<'a> {
    Scalar(&'a BooleanBuffer, (&'a [f64], ArrayView<'a>, bool)),
    Pair(&'a BooleanBuffer, &'a [f64], &'a [f64]),
}

fn classify_where_f64<'a>(
    condition: ArrayView<'a>,
    if_true: ArrayView<'a>,
    if_false: ArrayView<'a>,
    shape: Shape,
) -> Option<DenseWhere<'a>> {
    if condition.has_nulls() || condition.len() != shape.len {
        return None;
    }
    let bits = condition.packed_boolean()?;
    if let Some(operands) = packed_scalar_f64(if_true, if_false, shape) {
        return Some(DenseWhere::Scalar(bits, operands));
    }
    if if_true.len() == shape.len && if_false.len() == shape.len {
        let (lhs, rhs) = if_true.packed_f64().zip(if_false.packed_f64())?;
        return Some(DenseWhere::Pair(bits, lhs, rhs));
    }
    None
}

fn where_fallback(
    layout: EvalLayout<'_>,
    condition: BroadcastView<'_>,
    if_true: BroadcastView<'_>,
    if_false: BroadcastView<'_>,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<NativeArray> {
    match layout.dtype {
        ArrayDType::Float32 => primitive_output(
            layout.shape,
            layout.nullable,
            layout.execution,
            check,
            |index| {
                select(
                    condition.boolean(index),
                    if_true,
                    if_false,
                    index,
                    BroadcastView::number32,
                )
            },
        ),
        ArrayDType::Float64 => primitive_output(
            layout.shape,
            layout.nullable,
            layout.execution,
            check,
            |index| {
                select(
                    condition.boolean(index),
                    if_true,
                    if_false,
                    index,
                    BroadcastView::number64,
                )
            },
        ),
        ArrayDType::Int32 => primitive_output(
            layout.shape,
            layout.nullable,
            layout.execution,
            check,
            |index| {
                select(
                    condition.boolean(index),
                    if_true,
                    if_false,
                    index,
                    BroadcastView::int32,
                )
            },
        ),
        ArrayDType::Boolean => boolean_output(
            layout.shape,
            layout.nullable,
            layout.execution,
            check,
            |index| {
                select(
                    condition.boolean(index),
                    if_true,
                    if_false,
                    index,
                    BroadcastView::boolean,
                )
            },
        ),
    }
}

fn where_impl(
    condition: ArrayView<'_>,
    if_true: ArrayView<'_>,
    if_false: ArrayView<'_>,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    let (dtype, shape, nullable) = selection_layout(condition, if_true, if_false)?;
    if dtype == ArrayDType::Float64 && !nullable {
        match classify_where_f64(condition, if_true, if_false, shape) {
            Some(DenseWhere::Scalar(bits, operands)) => {
                return packed::where_f64_scalar(bits, operands, shape, execution, check);
            }
            Some(DenseWhere::Pair(bits, lhs, rhs)) => {
                return packed::where_f64_pair(bits, lhs, rhs, shape, execution, check);
            }
            None => {}
        }
    }
    let layout = EvalLayout {
        dtype,
        shape,
        nullable,
        execution,
    };
    where_fallback(
        layout,
        BroadcastView::new(condition, shape),
        BroadcastView::new(if_true, shape),
        BroadcastView::new(if_false, shape),
        check.unwrap_or(&mut noop_check),
    )
}
