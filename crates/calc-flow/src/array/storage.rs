use std::{any::Any, borrow::Cow, fmt, sync::Arc};

use datafusion::arrow::{
    array::{
        Array, ArrayData, ArrayRef, BooleanArray, Float32Array, Float64Array, Int32Array,
        make_array,
    },
    buffer::{BooleanBuffer, Buffer, NullBuffer, ScalarBuffer},
    datatypes::DataType,
};

use super::{
    ArrayDType, ArrayView, FloatValues, FloatView, boolean_visible_bytes, byte_width,
    bytes_overflow, invalid, validate_validity, visible_bytes,
};
use crate::{ExternalPayload, Result};

/// Immutable packed rank-0/1/2 storage for floats, signed Int32 and Boolean.
///
/// Values and validity use Arrow's shared read-only buffers. Clones retain
/// the same storage; accessors never expose mutable caller-owned data.
#[derive(Clone)]
pub struct NativeArray {
    values: ArrayRef,
    // PrimitiveArray advances its value pointer, leaving a nonzero validity
    // offset. Preserve the incoming paired buffers for Arrow C Data export.
    export_data: Option<Arc<ArrayData>>,
    dtype: ArrayDType,
    shape: Box<[usize]>,
    visible_bytes: usize,
    retained_bytes: usize,
}

impl NativeArray {
    /// Takes ownership of a Float32, Float64, Int32 or Boolean Arrow array without copying.
    ///
    /// Preserves values, validity, and their slice offsets. Shape `[]` denotes
    /// one scalar; `[n]` denotes a vector, and `[rows, columns]` a packed matrix.
    ///
    /// # Errors
    ///
    /// Returns [`crate::CalcFlowError::InvalidArgument`] for an unsupported
    /// concrete Arrow type, invalid shape or validity, or byte-count overflow.
    pub fn from_arrow(values: ArrayRef, shape: Vec<usize>) -> Result<Self> {
        if let Some(array) = values.as_any().downcast_ref::<BooleanArray>() {
            validate_shape(array.len(), &shape)?;
            validate_validity(array.len(), array.nulls())?;
            let visible_bytes = boolean_visible_bytes(array.values(), array.nulls(), shape.len())?;
            let retained_bytes = retained_bytes(
                array.values().inner().capacity(),
                array.nulls(),
                shape.len(),
            )?;
            return Ok(Self {
                values,
                export_data: None,
                dtype: ArrayDType::Boolean,
                shape: shape.into_boxed_slice(),
                visible_bytes,
                retained_bytes,
            });
        }
        let (dtype, len, validity, capacity) =
            if let Some(array) = values.as_any().downcast_ref::<Int32Array>() {
                (
                    ArrayDType::Int32,
                    array.len(),
                    array.nulls(),
                    array.values().inner().capacity(),
                )
            } else {
                let (view, capacity) = arrow_view(&values)?;
                (view.dtype(), view.len(), view.validity(), capacity)
            };
        let (visible_bytes, retained_bytes) =
            validate_parts(len, dtype, &shape, validity, capacity)?;
        Ok(Self {
            dtype,
            values,
            export_data: None,
            shape: shape.into_boxed_slice(),
            visible_bytes,
            retained_bytes,
        })
    }

    /// Takes packed Arrow data with support for exporting nullable primitive slices.
    ///
    /// Prefer this constructor when importing raw Arrow data with a shared
    /// nonzero array offset. Constructing a typed primitive array advances the
    /// values pointer; retaining the source layout keeps its validity buffer
    /// shareable upon export.
    ///
    /// ```
    /// use calc_flow::{Result, array::NativeArray};
    /// use datafusion::arrow::array::{Array, Float64Array};
    ///
    /// # fn main() -> Result<()> {
    /// let data = Float64Array::from(vec![Some(1.0), None, Some(3.0)]).to_data();
    /// let slice = NativeArray::from_arrow_data(data.slice(1, 2), vec![2])?;
    /// assert_eq!(slice.to_arrow_data().offset(), 1);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::from_arrow`] for an unsupported
    /// type, invalid shape or validity, or byte-count overflow.
    pub fn from_arrow_data(data: ArrayData, shape: Vec<usize>) -> Result<Self> {
        if !matches!(
            data.data_type(),
            DataType::Boolean | DataType::Float32 | DataType::Float64 | DataType::Int32
        ) {
            return Err(invalid(
                "input.dtype",
                format!(
                    "expected a bool, float32, float64 or int32 array; received {}",
                    data.data_type()
                ),
            ));
        }
        if data.offset() != 0
            && data
                .nulls()
                .is_some_and(|validity| validity.offset() == data.offset())
            && matches!(
                data.data_type(),
                DataType::Float32 | DataType::Float64 | DataType::Int32
            )
        {
            let mut array = Self::from_arrow(make_array(data.clone()), shape)?;
            array.export_data = Some(Arc::new(data));
            return Ok(array);
        }
        Self::from_arrow(make_array(data), shape)
    }

    pub(super) fn with_shape(&self, shape: Vec<usize>) -> Result<Self> {
        let mut view = Self::from_arrow(Arc::clone(&self.values), shape)?;
        view.export_data.clone_from(&self.export_data);
        Ok(view)
    }

    /// Takes ownership of packed Boolean values and optional validity.
    ///
    /// # Errors
    ///
    /// Returns [`crate::CalcFlowError::InvalidArgument`] for an invalid shape,
    /// mismatched validity length, or byte-count overflow before construction.
    pub fn from_boolean(
        values: BooleanBuffer,
        shape: Vec<usize>,
        validity: Option<NullBuffer>,
    ) -> Result<Self> {
        validate_shape(values.len(), &shape)?;
        validate_validity(values.len(), validity.as_ref())?;
        boolean_visible_bytes(&values, validity.as_ref(), shape.len())?;
        retained_bytes(values.inner().capacity(), validity.as_ref(), shape.len())?;
        Self::from_arrow(Arc::new(BooleanArray::new(values, validity)), shape)
    }

    /// Takes ownership of single-precision values and optional validity.
    ///
    /// All descriptors are validated before constructing new Arrow storage.
    /// The values retain their exact IEEE bits and original precision.
    ///
    /// # Errors
    ///
    /// Returns [`crate::CalcFlowError::InvalidArgument`] for invalid shape,
    /// mismatched validity length, or byte-count overflow.
    pub fn from_f32(
        values: Vec<f32>,
        shape: Vec<usize>,
        validity: Option<NullBuffer>,
    ) -> Result<Self> {
        validate_vec(
            values.len(),
            values.capacity(),
            ArrayDType::Float32,
            &shape,
            validity.as_ref(),
        )?;
        let array = Float32Array::try_new(ScalarBuffer::from(values), validity)
            .map_err(|error| invalid("input.validity", error.to_string()))?;
        Self::from_arrow(Arc::new(array), shape)
    }

    /// Takes ownership of double-precision values and optional validity.
    ///
    /// All descriptors are validated before constructing new Arrow storage.
    /// NaNs, infinities, and signed zeros are preserved without normalization.
    ///
    /// # Errors
    ///
    /// Returns [`crate::CalcFlowError::InvalidArgument`] for invalid shape,
    /// mismatched validity length, or byte-count overflow.
    pub fn from_f64(
        values: Vec<f64>,
        shape: Vec<usize>,
        validity: Option<NullBuffer>,
    ) -> Result<Self> {
        validate_vec(
            values.len(),
            values.capacity(),
            ArrayDType::Float64,
            &shape,
            validity.as_ref(),
        )?;
        let array = Float64Array::try_new(ScalarBuffer::from(values), validity)
            .map_err(|error| invalid("input.validity", error.to_string()))?;
        Self::from_arrow(Arc::new(array), shape)
    }

    /// Takes ownership of signed 32-bit values and optional validity.
    ///
    /// ```
    /// use calc_flow::{Result, array::{ArrayDType, NativeArray}};
    /// # fn main() -> Result<()> {
    /// let indices = NativeArray::from_i32(vec![5, 9], vec![2], None)?;
    /// assert_eq!(indices.dtype(), ArrayDType::Int32);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::CalcFlowError::InvalidArgument`] for invalid shape,
    /// validity length or byte-count overflow.
    pub fn from_i32(
        values: Vec<i32>,
        shape: Vec<usize>,
        validity: Option<NullBuffer>,
    ) -> Result<Self> {
        validate_vec(
            values.len(),
            values.capacity(),
            ArrayDType::Int32,
            &shape,
            validity.as_ref(),
        )?;
        let array = Int32Array::try_new(ScalarBuffer::from(values), validity)
            .map_err(|error| invalid("input.validity", error.to_string()))?;
        Self::from_arrow(Arc::new(array), shape)
    }

    pub(super) fn value_buffer(&self) -> &Buffer {
        let array = self.values.as_any();
        match self.dtype {
            ArrayDType::Float32 => array
                .downcast_ref::<Float32Array>()
                .unwrap()
                .values()
                .inner(),
            ArrayDType::Float64 => array
                .downcast_ref::<Float64Array>()
                .unwrap()
                .values()
                .inner(),
            ArrayDType::Int32 => array.downcast_ref::<Int32Array>().unwrap().values().inner(),
            ArrayDType::Boolean => array
                .downcast_ref::<BooleanArray>()
                .unwrap()
                .values()
                .inner(),
        }
    }

    pub(super) fn try_take_f64(self) -> std::result::Result<super::elementwise::OwnedF64, Self> {
        if self.dtype != ArrayDType::Float64
            || self.export_data.is_some()
            || Arc::strong_count(&self.values) != 1
        {
            return Err(self);
        }
        let buffer = self.value_buffer().clone();
        let validity = self.values.nulls().cloned();
        let len = self.element_count();
        let Self {
            values,
            shape,
            visible_bytes,
            retained_bytes,
            ..
        } = self;
        drop(values);
        match buffer.into_vec() {
            Ok(values) => Ok(super::elementwise::OwnedF64 {
                values,
                validity,
                shape,
            }),
            Err(buffer) => Err(Self {
                values: Arc::new(Float64Array::new(
                    ScalarBuffer::new(buffer, 0, len),
                    validity,
                )),
                export_data: None,
                dtype: ArrayDType::Float64,
                shape,
                visible_bytes,
                retained_bytes,
            }),
        }
    }

    /// Returns the exact element type.
    pub const fn dtype(&self) -> ArrayDType {
        self.dtype
    }

    /// Returns the scalar, vector or packed row-major matrix shape.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the logical row count, including null positions.
    pub fn len(&self) -> usize {
        self.shape.first().copied().unwrap_or(1)
    }

    /// Returns the number of physical positions, including null values.
    pub fn element_count(&self) -> usize {
        self.values.len()
    }

    /// Returns whether the logical row count is zero.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the shared read-only Arrow array without copying.
    pub const fn as_arrow(&self) -> &ArrayRef {
        &self.values
    }

    /// Returns packed Arrow data for export, preserving an imported slice's
    /// paired value and validity buffers when they carry a common offset.
    pub fn to_arrow_data(&self) -> Cow<'_, ArrayData> {
        if let Some(data) = &self.export_data {
            Cow::Borrowed(data)
        } else {
            Cow::Owned(self.values.to_data())
        }
    }

    /// Borrows values without copying and preserves the stored scalar shape.
    #[expect(
        clippy::missing_panics_doc,
        reason = "Private storage is validated by every constructor before it can be borrowed."
    )]
    pub fn view(&self) -> ArrayView<'_> {
        let view = if let Some(array) = self.values.as_any().downcast_ref::<BooleanArray>() {
            ArrayView::from_boolean(array.values(), array.nulls())
                .expect("native Boolean storage was validated at construction")
        } else if let Some(array) = self.values.as_any().downcast_ref::<Int32Array>() {
            ArrayView::from_i32(array.values(), array.nulls())
                .expect("native Int32 storage was validated at construction")
        } else {
            ArrayView::from_float(
                arrow_view(&self.values)
                    .map(|(view, _)| view)
                    .expect("native floating storage was validated at construction"),
            )
        };
        view.reshape(&self.shape)
            .expect("native shape was validated at construction")
    }

    /// Borrows the stored primitive values and validity for synchronous work.
    ///
    /// # Errors
    ///
    /// Returns [`crate::CalcFlowError::InvalidArgument`] if the storage is not
    /// floating-point or has matrix shape.
    pub fn float_view(&self) -> Result<FloatView<'_>> {
        if self.shape.len() == 2 {
            return Err(invalid(
                "input.shape",
                "matrix sequence requires an explicit vector reshape",
            ));
        }
        arrow_view(&self.values).map(|(view, _)| view)
    }

    /// Returns visible typed bytes, bitmap byte span, and shape entries.
    ///
    /// This is the logical per-consumer queue charge; it excludes fixed
    /// object/allocator overhead and is not a process RSS measurement.
    pub const fn estimated_bytes(&self) -> usize {
        self.visible_bytes
    }

    /// Returns exposed backing-buffer capacities plus shape entries.
    ///
    /// Slices can retain a larger allocation than their visible charge. This
    /// does not measure external owners' other allocations or process RSS.
    pub const fn retained_buffer_bytes(&self) -> usize {
        self.retained_bytes
    }
}

impl fmt::Debug for NativeArray {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NativeArray")
            .field("dtype", &self.dtype)
            .field("shape", &self.shape)
            .field("null_count", &self.values.null_count())
            .finish_non_exhaustive()
    }
}

impl ExternalPayload for NativeArray {
    fn backend(&self) -> &'static str {
        "native"
    }

    fn len(&self) -> usize {
        self.len()
    }

    fn estimated_bytes(&self) -> usize {
        self.estimated_bytes()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

fn arrow_view(values: &ArrayRef) -> Result<(FloatView<'_>, usize)> {
    if let Some(array) = values.as_any().downcast_ref::<Float32Array>() {
        return Ok((
            FloatView::try_new(FloatValues::Float32(array.values()), array.nulls())?,
            array.values().inner().capacity(),
        ));
    }
    if let Some(array) = values.as_any().downcast_ref::<Float64Array>() {
        return Ok((
            FloatView::try_new(FloatValues::Float64(array.values()), array.nulls())?,
            array.values().inner().capacity(),
        ));
    }
    Err(invalid(
        "input.dtype",
        format!(
            "expected Float32/Float64 primitive array, received {}",
            values.data_type()
        ),
    ))
}

fn validate_parts(
    len: usize,
    dtype: ArrayDType,
    shape: &[usize],
    validity: Option<&NullBuffer>,
    capacity_bytes: usize,
) -> Result<(usize, usize)> {
    validate_shape(len, shape)?;
    validate_validity(len, validity)?;
    let visible = visible_bytes(len, dtype, validity, shape.len())?;
    Ok((
        visible,
        retained_bytes(capacity_bytes, validity, shape.len())?,
    ))
}

fn retained_bytes(
    capacity_bytes: usize,
    validity: Option<&NullBuffer>,
    rank: usize,
) -> Result<usize> {
    let bitmap = validity.map_or(0, |validity| validity.buffer().capacity());
    let shape_bytes = rank
        .checked_mul(size_of::<usize>())
        .ok_or_else(bytes_overflow)?;
    capacity_bytes
        .checked_add(bitmap)
        .and_then(|bytes| bytes.checked_add(shape_bytes))
        .ok_or_else(bytes_overflow)
}

fn validate_vec(
    len: usize,
    capacity: usize,
    dtype: ArrayDType,
    shape: &[usize],
    validity: Option<&NullBuffer>,
) -> Result<()> {
    validate_shape(len, shape)?;
    validate_validity(len, validity)?;
    let capacity_bytes = capacity
        .checked_mul(byte_width(dtype))
        .ok_or_else(bytes_overflow)?;
    validate_parts(len, dtype, shape, validity, capacity_bytes)?;
    Ok(())
}

fn validate_shape(len: usize, shape: &[usize]) -> Result<()> {
    let expected = super::shape_elements(shape)?;
    if expected != len {
        return Err(invalid(
            "input.shape",
            format!("expected {expected} elements, received {len}"),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
