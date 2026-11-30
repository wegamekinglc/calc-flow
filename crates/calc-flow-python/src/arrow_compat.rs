use std::sync::Arc;

use arrow_array::ffi_stream::ArrowArrayStreamReader;
use arrow_pyarrow::{FromPyArrow, IntoPyArrow, ToPyArrow};
use datafusion::arrow::{
    array::{ArrayData, ArrayRef, make_array},
    datatypes::{DataType, Schema, SchemaRef},
    record_batch::{RecordBatch, RecordBatchReader},
};
use pyo3::{
    exceptions::{PyAttributeError, PyTypeError},
    intern,
    prelude::*,
    sync::PyOnceLock,
    types::{PyCapsule, PyModule, PyString},
};
use pyo3_arrow::{PyArray, PyDataType, PyRecordBatchReader, PySchema, PyTable};

pub(crate) fn supports_capsules(py: Python<'_>) -> PyResult<bool> {
    static SUPPORTS_CAPSULES: PyOnceLock<bool> = PyOnceLock::new();
    SUPPORTS_CAPSULES
        .get_or_try_init(py, || {
            let arrow = py.import(intern!(py, "pyarrow"))?;
            arrow
                .getattr(intern!(py, "Table"))?
                .hasattr(intern!(py, "__arrow_c_stream__"))
        })
        .copied()
}

pub(crate) fn import_table(value: &Bound<'_, PyAny>) -> PyResult<(Vec<RecordBatch>, SchemaRef)> {
    let py = value.py();
    match value.getattr(intern!(py, "__arrow_c_stream__")) {
        Ok(export) => {
            let capsule = export.call0()?.cast_into::<PyCapsule>()?;
            Ok(PyTable::from_arrow_pycapsule(&capsule)?.into_inner())
        }
        Err(error) if error.is_instance_of::<PyAttributeError>(py) => import_legacy_table(value),
        Err(error) => Err(error),
    }
}

fn table_type_error() -> PyErr {
    PyTypeError::new_err("table must implement the Arrow C stream interface")
}

fn import_legacy_table(value: &Bound<'_, PyAny>) -> PyResult<(Vec<RecordBatch>, SchemaRef)> {
    let py = value.py();
    if supports_capsules(py)? {
        return Err(table_type_error());
    }
    let arrow = py.import(intern!(py, "pyarrow"))?;
    if is_pyarrow_instance(value, &arrow, intern!(py, "Table"))? {
        let reader = value.call_method0(intern!(py, "to_reader"))?;
        return collect_legacy_reader(&reader);
    }
    import_legacy_records(value, &arrow)
}

fn import_legacy_records(
    value: &Bound<'_, PyAny>,
    arrow: &Bound<'_, PyModule>,
) -> PyResult<(Vec<RecordBatch>, SchemaRef)> {
    let py = value.py();
    if is_pyarrow_instance(value, arrow, intern!(py, "RecordBatchReader"))? {
        return collect_legacy_reader(value);
    }
    if !is_pyarrow_instance(value, arrow, intern!(py, "RecordBatch"))? {
        return Err(table_type_error());
    }
    let batch = RecordBatch::from_pyarrow_bound(value)?;
    let schema = batch.schema();
    Ok((vec![batch], schema))
}

fn collect_legacy_reader(value: &Bound<'_, PyAny>) -> PyResult<(Vec<RecordBatch>, SchemaRef)> {
    let reader = ArrowArrayStreamReader::from_pyarrow_bound(value)?;
    let schema = reader.schema();
    let batches = reader
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| PyTypeError::new_err(error.to_string()))?;
    PyTable::try_new(batches, schema).map(PyTable::into_inner)
}

pub(crate) fn export_table(
    py: Python<'_>,
    reader: Box<dyn RecordBatchReader + Send>,
) -> PyResult<Bound<'_, PyAny>> {
    if supports_capsules(py)? {
        let reader = PyRecordBatchReader::new(reader);
        py.import(intern!(py, "pyarrow"))?
            .getattr(intern!(py, "table"))?
            .call1((reader.into_pyobject(py)?,))
    } else {
        reader
            .into_pyarrow(py)?
            .call_method0(intern!(py, "read_all"))
    }
}

pub(crate) fn is_arrow_stream(
    value: &Bound<'_, PyAny>,
    arrow: &Bound<'_, PyModule>,
) -> PyResult<bool> {
    let py = value.py();
    if value.hasattr(intern!(py, "__arrow_c_stream__"))? {
        Ok(true)
    } else if supports_capsules(py)? {
        Ok(false)
    } else {
        is_legacy_arrow_stream(value, arrow)
    }
}

fn is_legacy_arrow_stream(value: &Bound<'_, PyAny>, arrow: &Bound<'_, PyModule>) -> PyResult<bool> {
    for name in ["ChunkedArray", "Table", "RecordBatch", "RecordBatchReader"] {
        if is_pyarrow_instance(value, arrow, name)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn is_pyarrow_instance<'py>(
    value: &Bound<'py, PyAny>,
    arrow: &Bound<'py, PyModule>,
    name: impl IntoPyObject<'py, Target = PyString>,
) -> PyResult<bool> {
    value.is_instance(&arrow.getattr(name)?)
}

pub(crate) fn import_array(value: &Bound<'_, PyAny>) -> PyResult<ArrayRef> {
    let py = value.py();
    if supports_capsules(py)? {
        let (schema, array): (Bound<'_, PyCapsule>, Bound<'_, PyCapsule>) = value
            .call_method0(intern!(py, "__arrow_c_array__"))?
            .extract()?;
        return PyArray::from_arrow_pycapsule(&schema, &array).map(|array| array.into_inner().0);
    }
    ArrayData::from_pyarrow_bound(value).map(make_array)
}

pub(crate) fn export_array(py: Python<'_>, array: ArrayRef) -> PyResult<Py<PyAny>> {
    if supports_capsules(py)? {
        return PyArray::from_array_ref(array)
            .to_pyarrow(py)
            .map(Bound::unbind);
    }
    array.to_data().to_pyarrow(py).map(Bound::unbind)
}

pub(crate) fn import_data_type(value: &Bound<'_, PyAny>) -> PyResult<DataType> {
    if supports_capsules(value.py())? {
        return value.extract::<PyDataType>().map(PyDataType::into_inner);
    }
    DataType::from_pyarrow_bound(value)
}

pub(crate) fn export_data_type<'py>(
    py: Python<'py>,
    dtype: &DataType,
) -> PyResult<Bound<'py, PyAny>> {
    if supports_capsules(py)? {
        return PyDataType::new(dtype.clone()).into_pyarrow(py);
    }
    dtype.to_pyarrow(py)
}

pub(crate) struct ArrowSchema(pub(crate) SchemaRef);

impl<'py> FromPyObject<'_, 'py> for ArrowSchema {
    type Error = PyErr;

    fn extract(value: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if supports_capsules(value.py())? {
            return value
                .extract::<PySchema>()
                .map(|schema| Self(schema.into_inner()));
        }
        Schema::from_pyarrow_bound(&value).map(|schema| Self(Arc::new(schema)))
    }
}

impl ArrowSchema {
    pub(crate) fn into_inner(self) -> SchemaRef {
        self.0
    }

    pub(crate) fn into_pyarrow(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        if supports_capsules(py)? {
            return PySchema::new(self.0).into_pyarrow(py);
        }
        self.0.to_pyarrow(py)
    }
}
