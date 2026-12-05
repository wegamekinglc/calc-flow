use std::sync::Arc;

use arrow_array::ffi_stream::RecordBatchStreamReader;
use arrow_pyarrow::{FromPyArrow, IntoPyArrow, Table, ToPyArrow};
use datafusion::arrow::{
    array::{Array, ArrayData, ArrayRef, make_array},
    datatypes::{DataType, Schema, SchemaRef},
    record_batch::{RecordBatch, RecordBatchReader},
};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    intern,
    prelude::*,
    sync::PyOnceLock,
    types::{PyModule, PyString},
};

// Retain the resolved callable so arrow-pyarrow only sees one lookup on the producer.
#[pyclass(frozen)]
struct ArrowCapsuleExport(Py<PyAny>);

#[pymethods]
impl ArrowCapsuleExport {
    fn __arrow_c_stream__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.0.call0(py)
    }

    fn __arrow_c_schema__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.0.call0(py)
    }
}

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
    if let Some(export) = value.getattr_opt(intern!(py, "__arrow_c_stream__"))? {
        let export = Bound::new(py, ArrowCapsuleExport(export.unbind()))?;
        return collect_reader(export.as_any());
    }
    import_legacy_table(value)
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
        return collect_reader(&reader);
    }
    import_legacy_records(value, &arrow)
}

fn import_legacy_records(
    value: &Bound<'_, PyAny>,
    arrow: &Bound<'_, PyModule>,
) -> PyResult<(Vec<RecordBatch>, SchemaRef)> {
    let py = value.py();
    if is_pyarrow_instance(value, arrow, intern!(py, "RecordBatchReader"))? {
        return collect_reader(value);
    }
    if !is_pyarrow_instance(value, arrow, intern!(py, "RecordBatch"))? {
        return Err(table_type_error());
    }
    let batch = RecordBatch::from_pyarrow_bound(value)?;
    let schema = batch.schema();
    Ok((vec![batch], schema))
}

fn collect_reader(value: &Bound<'_, PyAny>) -> PyResult<(Vec<RecordBatch>, SchemaRef)> {
    let reader = RecordBatchStreamReader::from_pyarrow_bound(value)?;
    let schema = reader.schema();
    let batches = reader
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| PyTypeError::new_err(error.to_string()))?;
    Table::try_new(batches, schema)
        .map(Table::into_inner)
        .map_err(|error| PyTypeError::new_err(error.to_string()))
}

pub(crate) fn export_table(
    py: Python<'_>,
    reader: Box<dyn RecordBatchReader + Send>,
) -> PyResult<Bound<'_, PyAny>> {
    let reader = reader.into_pyarrow(py)?;
    if supports_capsules(py)? {
        py.import(intern!(py, "pyarrow"))?
            .getattr(intern!(py, "table"))?
            .call1((reader,))
    } else {
        reader.call_method0(intern!(py, "read_all"))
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
    import_array_data(value).map(make_array)
}

pub(crate) fn import_array_data(value: &Bound<'_, PyAny>) -> PyResult<ArrayData> {
    ArrayData::from_pyarrow_bound(value)
}

pub(crate) fn export_array(py: Python<'_>, array: &dyn Array) -> PyResult<Py<PyAny>> {
    export_array_data(py, &array.to_data())
}

pub(crate) fn export_array_data(py: Python<'_>, data: &ArrayData) -> PyResult<Py<PyAny>> {
    data.to_pyarrow(py).map(Bound::unbind)
}

pub(crate) fn import_data_type(value: &Bound<'_, PyAny>) -> PyResult<DataType> {
    DataType::from_pyarrow_bound(value)
}

pub(crate) fn export_data_type<'py>(
    py: Python<'py>,
    dtype: &DataType,
) -> PyResult<Bound<'py, PyAny>> {
    dtype.to_pyarrow(py)
}

pub(crate) struct ArrowSchema(pub(crate) SchemaRef);

impl<'py> FromPyObject<'_, 'py> for ArrowSchema {
    type Error = PyErr;

    fn extract(value: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let py = value.py();
        let schema = if supports_capsules(py)? {
            let export = value
                .getattr_opt(intern!(py, "__arrow_c_schema__"))?
                .ok_or_else(|| PyValueError::new_err("schema must implement __arrow_c_schema__"))?;
            let export = Bound::new(py, ArrowCapsuleExport(export.unbind()))?;
            Schema::from_pyarrow_bound(export.as_any())?
        } else {
            Schema::from_pyarrow_bound(&value)?
        };
        Ok(Self(Arc::new(schema)))
    }
}

impl ArrowSchema {
    pub(crate) fn into_inner(self) -> SchemaRef {
        self.0
    }

    pub(crate) fn into_pyarrow(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        self.0.to_pyarrow(py)
    }
}
