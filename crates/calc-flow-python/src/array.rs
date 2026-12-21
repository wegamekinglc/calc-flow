use crate::arrow_compat;
use calc_flow::array::{
    ArrayDType, ArrayExecutionOptions, ArrayView, EwmaOptions, NativeArray, Reduction,
    ReductionOptions, RollingMeanOptions, RollingStdOptions,
};
use datafusion::arrow::{
    array::{Array, BooleanArray, PrimitiveArray, cast::AsArray},
    buffer::{BooleanBuffer, Buffer},
    datatypes::{ArrowPrimitiveType, Float32Type, Float64Type, Int32Type},
};
use numpy::{PyArrayDescrMethods, PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::{
    exceptions::{PyBufferError, PyTypeError, PyValueError},
    intern,
    prelude::*,
    types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyString, PyTuple},
};

const NUMPY_F32: &str = if cfg!(target_endian = "little") {
    "<f4"
} else {
    ">f4"
};
const NUMPY_F64: &str = if cfg!(target_endian = "little") {
    "<f8"
} else {
    ">f8"
};

const NUMPY_I32: &str = if cfg!(target_endian = "little") {
    "<i4"
} else {
    ">i4"
};

/// Immutable CPU array owner with read-only Arrow backing buffers.
#[pyclass(name = "NativeArray", frozen, module = "calc_flow._native")]
pub(crate) struct PyNativeArray {
    pub(crate) inner: NativeArray,
}

impl PyNativeArray {
    pub(crate) fn from_inner(inner: NativeArray) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyNativeArray {
    #[getter]
    fn dtype(&self) -> PyResult<&'static str> {
        match self.inner.dtype() {
            ArrayDType::Float32 => Ok("float32"),
            ArrayDType::Float64 => Ok("float64"),
            ArrayDType::Int32 => Ok("int32"),
            ArrayDType::Boolean => Ok("bool"),
            _ => Err(invalid("input.dtype", "unsupported native array dtype")),
        }
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.shape().iter().copied())
    }

    #[getter]
    fn element_count(&self) -> usize {
        self.inner.element_count()
    }

    #[getter]
    fn estimated_bytes(&self) -> usize {
        self.inner.estimated_bytes()
    }

    #[getter]
    fn retained_buffer_bytes(&self) -> usize {
        self.inner.retained_buffer_bytes()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }

    /// Export Arrow values and preserved validity without importing `NumPy`.
    fn to_arrow(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        arrow_compat::export_array_data(py, &self.inner.to_arrow_data())
    }

    /// Version 3 `NumPy` view. The read-only result retains this owner as its base.
    #[getter]
    fn __array_interface__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (address, dtype) = self.numpy_view_layout()?;
        let interface = PyDict::new(py);
        interface.set_item("version", 3)?;
        interface.set_item("shape", self.shape(py)?)?;
        interface.set_item("typestr", dtype)?;
        interface.set_item("data", (address, true))?;
        Ok(interface)
    }

    /// Export a read-only `NumPy` array, copying by default.
    ///
    /// Borrow only dense floating-point or Int32 storage with `copy=false`. Filling
    /// missing values requires a copy.
    #[pyo3(signature = (*, fill_value=None, copy=true))]
    fn to_numpy(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        fill_value: Option<&Bound<'_, PyAny>>,
        copy: bool,
    ) -> PyResult<Py<PyAny>> {
        if !copy {
            if fill_value.is_some() {
                return Err(PyValueError::new_err(
                    "copy=False does not accept fill_value",
                ));
            }
            return py
                .import(intern!(py, "numpy"))?
                .getattr(intern!(py, "asarray"))?
                .call1((slf,))
                .map(Bound::unbind);
        }
        slf.numpy_copy(py, fill_value)
    }
}

impl PyNativeArray {
    fn numpy_view_layout(&self) -> PyResult<(usize, &'static str)> {
        let arrow = self.inner.as_arrow();
        if arrow.null_count() != 0 {
            return Err(PyBufferError::new_err(
                "nullable arrays require Arrow or to_numpy(fill_value=...)",
            ));
        }
        match self.inner.dtype() {
            ArrayDType::Float32 => Ok((
                arrow.as_primitive::<Float32Type>().values().as_ptr().addr(),
                NUMPY_F32,
            )),
            ArrayDType::Float64 => Ok((
                arrow.as_primitive::<Float64Type>().values().as_ptr().addr(),
                NUMPY_F64,
            )),
            ArrayDType::Int32 => Ok((
                arrow.as_primitive::<Int32Type>().values().as_ptr().addr(),
                NUMPY_I32,
            )),
            _ => Err(PyBufferError::new_err(
                "packed Boolean values require a copy",
            )),
        }
    }

    fn numpy_copy(
        &self,
        py: Python<'_>,
        fill_value: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let arrow = self.inner.as_arrow();
        let fill = numpy_fill(py, fill_value, self.inner.dtype(), arrow.null_count())?;

        let (bytes, dtype) = match self.inner.dtype() {
            ArrayDType::Float32 => {
                let dtype = intern!(py, "float32");
                let bytes = primitive_numpy_bytes(
                    py,
                    arrow.as_primitive::<Float32Type>(),
                    fill,
                    dtype,
                    |scalar| scalar.extract::<f32>().map(f32::to_ne_bytes),
                )?;
                (bytes, dtype)
            }
            ArrayDType::Float64 => {
                let dtype = intern!(py, "float64");
                let bytes = primitive_numpy_bytes(
                    py,
                    arrow.as_primitive::<Float64Type>(),
                    fill,
                    dtype,
                    |scalar| scalar.extract::<f64>().map(f64::to_ne_bytes),
                )?;
                (bytes, dtype)
            }
            ArrayDType::Int32 => {
                let dtype = intern!(py, "int32");
                let bytes = primitive_numpy_bytes(
                    py,
                    arrow.as_primitive::<Int32Type>(),
                    fill,
                    dtype,
                    |scalar| scalar.extract::<i32>().map(i32::to_ne_bytes),
                )?;
                (bytes, dtype)
            }
            ArrayDType::Boolean => (
                boolean_numpy_bytes(py, arrow.as_boolean(), fill)?,
                intern!(py, "bool"),
            ),
            _ => return Err(invalid("input.dtype", "unsupported native array dtype")),
        };
        reshape_numpy(py, self.inner.shape(), bytes, dtype)
    }
}

pub(crate) fn numpy_snapshot(values: &Bound<'_, PyAny>) -> PyResult<NativeArray> {
    let dtype = values
        .cast::<numpy::PyUntypedArray>()
        .map_err(|_| invalid("input.dtype", "expected a NumPy ndarray"))?
        .dtype();
    if dtype.is_native_byteorder() == Some(false) {
        return Err(invalid(
            "input.dtype",
            "expected native-endian bool, float32, float64 or int32",
        ));
    }
    typed_numpy_snapshot(values, &dtype)
}

fn typed_numpy_snapshot(
    values: &Bound<'_, PyAny>,
    dtype: &Bound<'_, numpy::PyArrayDescr>,
) -> PyResult<NativeArray> {
    use numpy::npyffi::NPY_TYPES;

    const BOOL: i32 = NPY_TYPES::NPY_BOOL as i32;
    const FLOAT: i32 = NPY_TYPES::NPY_FLOAT as i32;
    const DOUBLE: i32 = NPY_TYPES::NPY_DOUBLE as i32;
    match dtype.num() {
        BOOL => boolean_numpy_snapshot(values),
        FLOAT => f32_numpy_snapshot(values),
        DOUBLE => f64_numpy_snapshot(values),
        _ => int32_numpy_snapshot(values, dtype),
    }
}

fn int32_numpy_snapshot(
    values: &Bound<'_, PyAny>,
    dtype: &Bound<'_, numpy::PyArrayDescr>,
) -> PyResult<NativeArray> {
    if !dtype.is_equiv_to(&numpy::dtype::<i32>(values.py())) {
        return Err(invalid(
            "input.dtype",
            "expected native-endian bool, float32, float64 or int32",
        ));
    }
    let (values, shape) = copy_numpy::<i32>(values)?;
    NativeArray::from_i32(values, shape, None).map_err(crate::error::to_py_err)
}

fn pack_bool_slice(values: &[bool]) -> BooleanBuffer {
    let (groups, tail) = values.as_chunks::<8>();
    let mut bytes = Vec::with_capacity(values.len().div_ceil(8));
    for group in groups {
        let mut byte = 0_u8;
        for (bit, &flag) in group.iter().enumerate() {
            byte |= u8::from(flag) << bit;
        }
        bytes.push(byte);
    }
    if !tail.is_empty() {
        let mut byte = 0_u8;
        for (bit, &flag) in tail.iter().enumerate() {
            byte |= u8::from(flag) << bit;
        }
        bytes.push(byte);
    }
    BooleanBuffer::new(Buffer::from_vec(bytes), 0, values.len())
}

fn boolean_numpy_snapshot(values: &Bound<'_, PyAny>) -> PyResult<NativeArray> {
    let array = values
        .cast::<PyArrayDyn<bool>>()
        .map_err(|_| invalid("input.dtype", "expected a typed NumPy ndarray"))?;
    let shape = array.shape().to_vec();
    let readonly = array.readonly();
    let bits = if let Ok(slice) = readonly.as_slice() {
        pack_bool_slice(slice)
    } else {
        let copied: Vec<bool> = readonly.as_array().iter().copied().collect();
        pack_bool_slice(&copied)
    };
    NativeArray::from_boolean(bits, shape, None).map_err(crate::error::to_py_err)
}

fn f32_numpy_snapshot(values: &Bound<'_, PyAny>) -> PyResult<NativeArray> {
    let (values, shape) = copy_numpy::<f32>(values)?;
    NativeArray::from_f32(values, shape, None).map_err(crate::error::to_py_err)
}

fn f64_numpy_snapshot(values: &Bound<'_, PyAny>) -> PyResult<NativeArray> {
    let (values, shape) = copy_numpy::<f64>(values)?;
    NativeArray::from_f64(values, shape, None).map_err(crate::error::to_py_err)
}

fn copy_numpy<T: numpy::Element + Copy>(
    values: &Bound<'_, PyAny>,
) -> PyResult<(Vec<T>, Vec<usize>)> {
    let array = values
        .cast::<PyArrayDyn<T>>()
        .map_err(|_| invalid("input.dtype", "expected a typed NumPy ndarray"))?;
    let shape = array.shape().to_vec();
    let readonly = array.readonly();
    let copied = if let Ok(slice) = readonly.as_slice() {
        slice.to_vec()
    } else {
        readonly.as_array().iter().copied().collect()
    };
    Ok((copied, shape))
}

fn numpy_fill<'py, 'a>(
    py: Python<'py>,
    fill_value: Option<&'a Bound<'py, PyAny>>,
    dtype: ArrayDType,
    null_count: usize,
) -> PyResult<Option<&'a Bound<'py, PyAny>>> {
    if let Some(fill) = fill_value {
        validate_numpy_fill(py, fill, dtype)?;
    }
    match (null_count, fill_value) {
        (0, _) => Ok(None),
        (_, Some(fill)) => Ok(Some(fill)),
        (_, None) => Err(PyValueError::new_err(
            "null values require an explicit numeric fill_value",
        )),
    }
}

fn validate_numpy_fill(py: Python<'_>, fill: &Bound<'_, PyAny>, dtype: ArrayDType) -> PyResult<()> {
    if dtype == ArrayDType::Int32 {
        return validate_int32_fill(py, fill);
    }
    if (dtype != ArrayDType::Boolean && fill.is_instance(&py.get_type::<PyBool>())?)
        || !(fill.is_instance(&py.get_type::<PyInt>())?
            || fill.is_instance(&py.get_type::<PyFloat>())?)
    {
        return Err(PyTypeError::new_err("fill_value must be numeric"));
    }
    Ok(())
}

fn validate_int32_fill(py: Python<'_>, fill: &Bound<'_, PyAny>) -> PyResult<()> {
    if !fill.is_instance(&py.get_type::<PyInt>())? || fill.is_instance(&py.get_type::<PyBool>())? {
        return Err(PyTypeError::new_err("int32 fill_value must be an integer"));
    }
    fill.extract::<i32>().map(|_| ())
}

fn primitive_numpy_bytes<'py, T: ArrowPrimitiveType, const WIDTH: usize>(
    py: Python<'py>,
    array: &PrimitiveArray<T>,
    fill: Option<&Bound<'py, PyAny>>,
    dtype: &Bound<'py, PyString>,
    encode_fill: impl FnOnce(Bound<'py, PyAny>) -> PyResult<[u8; WIDTH]>,
) -> PyResult<Bound<'py, PyBytes>> {
    let bytes = array.values().inner().as_slice();
    let (Some(nulls), Some(fill)) = (array.nulls(), fill) else {
        return Ok(PyBytes::new(py, bytes));
    };
    // Convert the scalar as NumPy does on assignment, including float32 overflow.
    let fill = encode_fill(
        py.import(intern!(py, "numpy"))?
            .getattr(dtype)?
            .call1((fill,))?,
    )?;
    let chunks = nulls.inner().bit_chunks();
    PyBytes::new_with(py, bytes.len(), |output| {
        output.copy_from_slice(bytes);
        for (block, valid) in output.chunks_mut(64 * WIDTH).zip(chunks.iter_padded()) {
            // The last bitmap word may contain padding beyond the slice.
            let mut missing = !valid & (u64::MAX >> (64 - block.len() / WIDTH));
            while missing != 0 {
                let start = missing.trailing_zeros() as usize * WIDTH;
                block[start..start + WIDTH].copy_from_slice(&fill);
                missing &= missing - 1;
            }
        }
        Ok(())
    })
}

fn boolean_numpy_bytes<'py>(
    py: Python<'py>,
    array: &BooleanArray,
    fill: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let values = array.values().bit_chunks();
    let filled = fill.map(Bound::is_truthy).transpose()?;
    PyBytes::new_with(py, array.len(), |output| {
        if let (Some(nulls), Some(filled)) = (array.nulls(), filled) {
            let fill_bits = if filled { u64::MAX } else { 0 };
            let valid = nulls.inner().bit_chunks();
            unpack_boolean(
                output,
                values
                    .iter_padded()
                    .zip(valid.iter_padded())
                    .map(|(bits, valid)| (bits & valid) | (fill_bits & !valid)),
            );
        } else {
            unpack_boolean(output, values.iter_padded());
        }
        Ok(())
    })
}

fn unpack_boolean(output: &mut [u8], bits: impl Iterator<Item = u64>) {
    for (block, bits) in output.chunks_mut(64).zip(bits) {
        for (chunk, packed) in block.chunks_mut(8).zip(bits.to_le_bytes()) {
            let expanded: [u8; 8] = std::array::from_fn(|index| (packed >> index) & 1);
            chunk.copy_from_slice(&expanded[..chunk.len()]);
        }
    }
}

fn reshape_numpy(
    py: Python<'_>,
    shape: &[usize],
    bytes: Bound<'_, PyBytes>,
    dtype: &Bound<'_, PyString>,
) -> PyResult<Py<PyAny>> {
    let values = numpy::get_array_module(py)?
        .getattr(intern!(py, "frombuffer"))?
        .call1((bytes, dtype))?;
    let shape = PyTuple::new(py, shape)?;
    Ok(values
        .call_method1(intern!(py, "reshape"), (shape,))?
        .unbind())
}

fn invalid(field: &str, message: &str) -> PyErr {
    crate::error::to_py_err(calc_flow::CalcFlowError::InvalidArgument {
        field: field.into(),
        message: message.into(),
    })
}

#[pyfunction]
fn _native_array_from_numpy(values: &Bound<'_, PyAny>) -> PyResult<PyNativeArray> {
    numpy_snapshot(values).map(PyNativeArray::from_inner)
}

#[pyfunction]
fn _native_array_from_bytes(
    values: &Bound<'_, PyBytes>,
    dtype: &str,
    shape: Vec<usize>,
) -> PyResult<PyNativeArray> {
    let values = values.as_bytes();
    let width = value_width(dtype)?;
    if !values.len().is_multiple_of(width) {
        return Err(invalid("input.bytes", "incomplete typed value"));
    }
    let len = values.len() / width;
    validate_snapshot_shape(len, &shape)?;
    let array = match dtype {
        "bool" => NativeArray::from_boolean(
            BooleanBuffer::collect_bool(values.len(), |index| values[index] != 0),
            shape,
            None,
        ),
        "float32" => NativeArray::from_f32(
            values
                .chunks_exact(4)
                .map(|chunk| f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect(),
            shape,
            None,
        ),
        "int32" => NativeArray::from_i32(
            values
                .chunks_exact(4)
                .map(|chunk| i32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect(),
            shape,
            None,
        ),
        _ => NativeArray::from_f64(
            values
                .chunks_exact(8)
                .map(|chunk| {
                    f64::from_ne_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ])
                })
                .collect(),
            shape,
            None,
        ),
    }
    .map_err(crate::error::to_py_err)?;
    Ok(PyNativeArray::from_inner(array))
}

fn value_width(dtype: &str) -> PyResult<usize> {
    match dtype {
        "bool" => Ok(1),
        "float32" | "int32" => Ok(4),
        "float64" => Ok(8),
        _ => Err(invalid(
            "input.dtype",
            "expected bool, float32, float64 or int32",
        )),
    }
}

fn validate_snapshot_shape(len: usize, shape: &[usize]) -> PyResult<()> {
    if shape.len() > 2 {
        return Err(invalid("input.shape", "expected rank at most two"));
    }
    let count = shape.iter().try_fold(1_usize, |count, dimension| {
        count
            .checked_mul(*dimension)
            .ok_or_else(|| invalid("input.shape", "element count overflowed usize"))
    })?;
    if count != len {
        return Err(invalid("input.shape", "shape must match flat values"));
    }
    Ok(())
}

#[pyfunction]
fn _native_array_from_arrow(
    values: &Bound<'_, PyAny>,
    shape: Vec<usize>,
) -> PyResult<PyNativeArray> {
    let array = arrow_compat::import_array_data(values)?;
    NativeArray::from_arrow_data(array, shape)
        .map(PyNativeArray::from_inner)
        .map_err(crate::error::to_py_err)
}

#[pyfunction(signature = (array, operation, options, max_elements, max_allocation_bytes, ddof=None))]
fn _native_array_reduce(
    py: Python<'_>,
    array: &PyNativeArray,
    operation: &str,
    options: (bool, Option<usize>, bool),
    max_elements: usize,
    max_allocation_bytes: usize,
    ddof: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyNativeArray> {
    let function = match operation {
        "var" => Reduction::Variance {
            ddof: reduction_ddof(ddof)?,
        },
        "std" => Reduction::Stddev {
            ddof: reduction_ddof(ddof)?,
        },
        _ if ddof.is_some() => return Err(invalid("options.ddof", "only var and std accept ddof")),
        "sum" => Reduction::Sum,
        "mean" => Reduction::Mean,
        "min" => Reduction::Min,
        "max" => Reduction::Max,
        _ => return Err(invalid("operation", "unsupported native reduction")),
    };
    let input = &array.inner;
    let execution = ArrayExecutionOptions::default()
        .with_max_elements(max_elements)
        .with_max_allocation_bytes(max_allocation_bytes);
    py.detach(move || {
        calc_flow::array::reduce(
            input.view(),
            function,
            ReductionOptions::default()
                .with_skip_nulls(options.0)
                .with_axis(options.1)
                .with_keepdims(options.2),
            &execution,
        )
    })
    .map(PyNativeArray::from_inner)
    .map_err(crate::error::to_py_err)
}

fn reduction_ddof(value: Option<&Bound<'_, PyAny>>) -> PyResult<u8> {
    let Some(value) = value else {
        return Ok(1);
    };
    if !value.is_exact_instance_of::<PyInt>() {
        return Err(PyTypeError::new_err("options.ddof must be an integer"));
    }
    value
        .extract::<u8>()
        .ok()
        .filter(|ddof| *ddof <= 1)
        .ok_or_else(|| invalid("options.ddof", "expected 0 or 1"))
}

#[pyfunction]
fn _native_array_ewma(
    py: Python<'_>,
    array: &PyNativeArray,
    span: u64,
    min_periods: u64,
    max_elements: usize,
    max_allocation_bytes: usize,
) -> PyResult<PyNativeArray> {
    let options = EwmaOptions::new(span)
        .and_then(|options| options.with_min_periods(min_periods))
        .map_err(crate::error::to_py_err)?;
    let execution = ArrayExecutionOptions::default()
        .with_max_elements(max_elements)
        .with_max_allocation_bytes(max_allocation_bytes);
    let input = &array.inner;
    py.detach(move || calc_flow::array::ewma(input.float_view()?, options, &execution))
        .map(PyNativeArray::from_inner)
        .map_err(crate::error::to_py_err)
}

#[pyfunction]
fn _native_array_rolling_mean(
    py: Python<'_>,
    array: &PyNativeArray,
    window: u64,
    min_periods: u64,
    max_elements: usize,
    max_allocation_bytes: usize,
) -> PyResult<PyNativeArray> {
    let options = RollingMeanOptions::new(window)
        .and_then(|options| options.with_min_periods(min_periods))
        .map_err(crate::error::to_py_err)?;
    let input = &array.inner;
    let execution = execution_limits(max_elements, max_allocation_bytes);
    py.detach(move || calc_flow::array::rolling_mean(input.float_view()?, options, &execution))
        .map(PyNativeArray::from_inner)
        .map_err(crate::error::to_py_err)
}

#[pyfunction]
fn _native_array_rolling_std(
    py: Python<'_>,
    array: &PyNativeArray,
    window: u64,
    min_periods: u64,
    ddof: u8,
    max_elements: usize,
    max_allocation_bytes: usize,
) -> PyResult<PyNativeArray> {
    let options =
        RollingStdOptions::new(window, min_periods, ddof).map_err(crate::error::to_py_err)?;
    let input = &array.inner;
    let execution = execution_limits(max_elements, max_allocation_bytes);
    py.detach(move || calc_flow::array::rolling_std(input.view(), options, &execution))
        .map(PyNativeArray::from_inner)
        .map_err(crate::error::to_py_err)
}

fn execution_limits(max_elements: usize, max_allocation_bytes: usize) -> ArrayExecutionOptions {
    ArrayExecutionOptions::default()
        .with_max_elements(max_elements)
        .with_max_allocation_bytes(max_allocation_bytes)
}

type UnaryFunction =
    for<'a, 'b> fn(ArrayView<'a>, &'b ArrayExecutionOptions) -> calc_flow::Result<NativeArray>;
type BinaryFunction = for<'a, 'b, 'c> fn(
    ArrayView<'a>,
    ArrayView<'b>,
    &'c ArrayExecutionOptions,
) -> calc_flow::Result<NativeArray>;

fn unary_function(operation: &str) -> PyResult<UnaryFunction> {
    Ok(match operation {
        "neg" => calc_flow::array::neg,
        "abs" => calc_flow::array::abs,
        "sqrt" => calc_flow::array::sqrt,
        "log" => calc_flow::array::log,
        "exp" => calc_flow::array::exp,
        "logical_not" => calc_flow::array::logical_not,
        _ => return Err(invalid("operation", "unsupported native unary operation")),
    })
}

fn binary_function(operation: &str) -> PyResult<BinaryFunction> {
    Ok(match operation {
        "add" => calc_flow::array::add,
        "subtract" => calc_flow::array::subtract,
        "multiply" => calc_flow::array::multiply,
        "divide" => calc_flow::array::divide,
        "pow" => calc_flow::array::pow,
        _ => return comparison_function(operation),
    })
}

fn comparison_function(operation: &str) -> PyResult<BinaryFunction> {
    Ok(match operation {
        "equal" => calc_flow::array::equal,
        "not_equal" => calc_flow::array::not_equal,
        "less" => calc_flow::array::less,
        "less_equal" => calc_flow::array::less_equal,
        "greater" => calc_flow::array::greater,
        "greater_equal" => calc_flow::array::greater_equal,
        _ => return logical_function(operation),
    })
}

fn logical_function(operation: &str) -> PyResult<BinaryFunction> {
    Ok(match operation {
        "logical_and" => calc_flow::array::logical_and,
        "logical_or" => calc_flow::array::logical_or,
        "logical_xor" => calc_flow::array::logical_xor,
        _ => return Err(invalid("operation", "unsupported native binary operation")),
    })
}

#[pyfunction]
fn _native_array_unary(
    py: Python<'_>,
    array: &PyNativeArray,
    operation: &str,
    max_elements: usize,
    max_allocation_bytes: usize,
) -> PyResult<PyNativeArray> {
    let function = unary_function(operation)?;
    let input = &array.inner;
    let execution = execution_limits(max_elements, max_allocation_bytes);
    py.detach(move || function(input.view(), &execution))
        .map(PyNativeArray::from_inner)
        .map_err(crate::error::to_py_err)
}

#[pyfunction]
fn _native_array_binary(
    py: Python<'_>,
    left: &PyNativeArray,
    right: &PyNativeArray,
    operation: &str,
    max_elements: usize,
    max_allocation_bytes: usize,
) -> PyResult<PyNativeArray> {
    let function = binary_function(operation)?;
    let left = &left.inner;
    let right = &right.inner;
    let execution = execution_limits(max_elements, max_allocation_bytes);
    py.detach(move || function(left.view(), right.view(), &execution))
        .map(PyNativeArray::from_inner)
        .map_err(crate::error::to_py_err)
}

#[pyfunction]
fn _native_array_where(
    py: Python<'_>,
    condition: &PyNativeArray,
    if_true: &PyNativeArray,
    if_false: &PyNativeArray,
    max_elements: usize,
    max_allocation_bytes: usize,
) -> PyResult<PyNativeArray> {
    let condition = &condition.inner;
    let if_true = &if_true.inner;
    let if_false = &if_false.inner;
    let execution = execution_limits(max_elements, max_allocation_bytes);
    py.detach(move || {
        calc_flow::array::where_(
            condition.view(),
            if_true.view(),
            if_false.view(),
            &execution,
        )
    })
    .map(PyNativeArray::from_inner)
    .map_err(crate::error::to_py_err)
}

#[pyfunction]
fn _native_array_matmul(
    py: Python<'_>,
    left: &PyNativeArray,
    right: &PyNativeArray,
    max_elements: usize,
    max_allocation_bytes: usize,
) -> PyResult<PyNativeArray> {
    let left = &left.inner;
    let right = &right.inner;
    let execution = execution_limits(max_elements, max_allocation_bytes);
    py.detach(move || calc_flow::array::matmul(left.view(), right.view(), &execution))
        .map(PyNativeArray::from_inner)
        .map_err(crate::error::to_py_err)
}

#[pyfunction]
fn _native_array_reshape(
    py: Python<'_>,
    array: &PyNativeArray,
    shape: Vec<usize>,
    max_elements: usize,
    max_allocation_bytes: usize,
) -> PyResult<PyNativeArray> {
    let input = &array.inner;
    let execution = execution_limits(max_elements, max_allocation_bytes);
    py.detach(move || calc_flow::array::reshape(input, &shape, &execution))
        .map(PyNativeArray::from_inner)
        .map_err(crate::error::to_py_err)
}

#[pyfunction]
fn _native_array_transpose(
    py: Python<'_>,
    array: &PyNativeArray,
    max_elements: usize,
    max_allocation_bytes: usize,
) -> PyResult<PyNativeArray> {
    let input = &array.inner;
    let execution = execution_limits(max_elements, max_allocation_bytes);
    py.detach(move || calc_flow::array::transpose(input, &execution))
        .map(PyNativeArray::from_inner)
        .map_err(crate::error::to_py_err)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyNativeArray>()?;
    register_ingestion(module)?;
    register_calculations(module)
}

fn register_ingestion(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_native_array_from_numpy, module)?)?;
    module.add_function(wrap_pyfunction!(_native_array_from_bytes, module)?)?;
    module.add_function(wrap_pyfunction!(_native_array_from_arrow, module)?)
}

fn register_calculations(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_native_array_reduce, module)?)?;
    module.add_function(wrap_pyfunction!(_native_array_ewma, module)?)?;
    module.add_function(wrap_pyfunction!(_native_array_rolling_mean, module)?)?;
    module.add_function(wrap_pyfunction!(_native_array_rolling_std, module)?)?;
    register_elementwise(module)
}

fn register_elementwise(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_native_array_unary, module)?)?;
    module.add_function(wrap_pyfunction!(_native_array_binary, module)?)?;
    module.add_function(wrap_pyfunction!(_native_array_where, module)?)?;
    register_matrix(module)
}

fn register_matrix(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_native_array_matmul, module)?)?;
    module.add_function(wrap_pyfunction!(_native_array_reshape, module)?)?;
    module.add_function(wrap_pyfunction!(_native_array_transpose, module)?)
}
