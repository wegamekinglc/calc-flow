use std::{
    collections::{HashMap, HashSet},
    fmt,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use crate::arrow_compat;
use datafusion::arrow::{
    datatypes::{Field, Schema},
    record_batch::{RecordBatch, RecordBatchIterator, RecordBatchOptions, RecordBatchReader},
};
use ndarray::{ArrayD, IxDyn};
use num_complex::{Complex32, Complex64};
use numpy::{Element, IntoPyArray};
use parking_lot::RwLock;
use pyo3::{
    PyTraverseError, PyVisit,
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    intern,
    prelude::*,
    types::{PyAny, PyBool, PyDict, PyInt, PyList, PyString, PyTuple},
};

const MAX_METADATA_DEPTH: usize = calc_flow::MAX_JSON_DEPTH;
const METADATA_TYPE_MESSAGE: &str = "metadata must be a JSON-compatible mapping";
const METADATA_INTEGER_MESSAGE: &str = "metadata integers must be in the portable JSON range -9223372036854775808 to 18446744073709551615";
const CLEARED_BATCH_MESSAGE: &str = "Batch has been cleared by garbage collection";
const MAX_OWNED_NUMPY_RANK: usize = 16;
const MAX_OWNED_NUMPY_DIMENSION: usize = 1_000_000;
const MAX_OWNED_NUMPY_ELEMENTS: usize = 10_000_000;

fn validate_owned_numpy_shape(shape: &[usize]) -> Result<(), &'static str> {
    if shape.is_empty() {
        return Err("owned NumPy shape must have at least one dimension");
    }
    if shape.len() > MAX_OWNED_NUMPY_RANK {
        return Err("owned NumPy shape must have at most 16 dimensions");
    }

    let mut elements = 1_usize;
    for &dimension in shape {
        if dimension == 0 {
            return Err("owned NumPy shape dimensions must be positive");
        }
        if dimension > MAX_OWNED_NUMPY_DIMENSION {
            return Err("owned NumPy shape dimension exceeds 1000000");
        }
        if elements > MAX_OWNED_NUMPY_ELEMENTS / dimension {
            return Err("owned NumPy shape element count exceeds 10000000");
        }
        elements *= dimension;
    }
    Ok(())
}

#[pyclass(name = "_OwnedArrayToken", frozen, module = "calc_flow._native")]
struct OwnedArrayToken {
    object: RwLock<Option<Py<PyAny>>>,
    consumed: AtomicBool,
}

impl OwnedArrayToken {
    fn consume(&self, object: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut expected = self.object.write();
        let Some(expected_object) = expected.as_ref() else {
            return Err(PyValueError::new_err(
                "owned array token was already consumed",
            ));
        };
        if !expected_object.bind(object.py()).is(object) {
            return Err(PyValueError::new_err(
                "owned array token does not match the array",
            ));
        }
        self.consumed
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| PyValueError::new_err("owned array token was already consumed"))?;
        expected.take();
        Ok(())
    }
}

fn owned_numpy<T>(py: Python<'_>, shape: &[usize]) -> PyResult<(Py<PyAny>, Py<OwnedArrayToken>)>
where
    T: Clone + Default + Element,
{
    let array = ArrayD::<T>::default(IxDyn(shape)).into_pyarray(py);
    let object = array.into_any().unbind();
    let token = Py::new(
        py,
        OwnedArrayToken {
            object: RwLock::new(Some(object.clone_ref(py))),
            consumed: AtomicBool::new(false),
        },
    )?;
    Ok((object, token))
}

pub(crate) struct PythonPayload {
    #[allow(
        dead_code,
        reason = "the stored reference owns the Python payload for the full Batch lifetime"
    )]
    pub(crate) object: Py<PyAny>,
    backend: String,
    len: usize,
    estimated_bytes: usize,
}

/// Charges a payload's visible byte cost: the host object's own `nbytes`
/// report when it exposes one (`NumPy` and JAX arrays report their exact
/// visible bytes, including views and empty arrays), otherwise a logical
/// per-element charge of one `u64` per element. The per-element fallback is
/// the documented convention for opaque hosts without an `nbytes` report: it
/// prices queue occupancy, is not a memory bound, and can sit below a large
/// non-array host's true footprint. Charges are logical queue occupancy, not
/// RSS (spec S10.2). A host that exposes `nbytes` whose value does not fit a
/// `usize` (for example a Python arbitrary-precision integer) is charged
/// `usize::MAX`: the contract never under-reports, so an unmeasurable
/// payload receives the most conservative charge rather than the small
/// per-element fallback.
fn estimate_payload_bytes(object: &Bound<'_, PyAny>, len: usize) -> usize {
    let Ok(nbytes) = object.getattr("nbytes") else {
        return len.saturating_mul(size_of::<u64>());
    };
    nbytes.extract::<usize>().unwrap_or(usize::MAX)
}

impl PythonPayload {
    pub(crate) fn backend(&self) -> &str {
        &self.backend
    }
}

impl fmt::Debug for PythonPayload {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PythonPayload")
            .field("backend", &self.backend)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl calc_flow::ExternalPayload for PythonPayload {
    fn backend(&self) -> &str {
        &self.backend
    }

    fn len(&self) -> usize {
        self.len
    }

    fn estimated_bytes(&self) -> usize {
        self.estimated_bytes
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[pyclass(name = "Batch", frozen, module = "calc_flow._native")]
pub(crate) struct PyBatch {
    inner: RwLock<Option<calc_flow::Batch>>,
}

impl PyBatch {
    pub(crate) fn from_inner(inner: calc_flow::Batch) -> Self {
        Self {
            inner: RwLock::new(Some(inner)),
        }
    }

    pub(crate) fn clone_inner(&self) -> PyResult<calc_flow::Batch> {
        #[cfg(test)]
        tests::CLONE_REQUESTS.set(tests::CLONE_REQUESTS.get() + 1);
        self.read_inner(Clone::clone)
    }

    fn read_inner<T>(&self, read: impl FnOnce(&calc_flow::Batch) -> T) -> PyResult<T> {
        self.inner
            .read()
            .as_ref()
            .map(read)
            .ok_or_else(|| PyRuntimeError::new_err(CLEARED_BATCH_MESSAGE))
    }

    pub(crate) fn from_inner_python(py: Python<'_>, inner: calc_flow::Batch) -> PyResult<Self> {
        Ok(Self::from_inner(rehome_python_payload(py, inner)?))
    }

    fn table_reader(&self) -> PyResult<Box<dyn RecordBatchReader + Send>> {
        // Keep the immutable table alive independently of the Python wrapper.
        // The stream needs one owned record at a time, even for a many-block filter.
        let table = self
            .read_inner(|batch| batch.table_payload().cloned())?
            .map_err(|_| PyTypeError::new_err("array batches do not contain a PyArrow table"))?;
        let schema = table.schema().clone();
        let records = (0..table.batches().len()).map(move |i| Ok(table.batches()[i].clone()));
        Ok(Box::new(RecordBatchIterator::new(records, schema)))
    }

    pub(crate) fn python_payload(&self) -> PyResult<calc_flow::Batch> {
        let batch = self.clone_inner()?;
        let payload = batch.external_payload().map_err(|_| {
            PyTypeError::new_err("table batches do not contain a Python array payload")
        })?;
        if payload.as_any().downcast_ref::<PythonPayload>().is_none() {
            return Err(PyTypeError::new_err(
                "array batch payload was not created by the Python host",
            ));
        }
        Ok(batch)
    }
}

// Source and sink handoff and GC traversal all probe for Python owners.
fn python_owner(batch: &calc_flow::Batch) -> Option<&PythonPayload> {
    if batch.kind() == calc_flow::BatchKind::Table {
        return None;
    }
    batch.external_payload().ok()?.as_any().downcast_ref()
}

pub(crate) fn python_payload_root(batch: &calc_flow::Batch) -> Option<&Py<PyAny>> {
    python_owner(batch).map(|payload| &payload.object)
}

pub(crate) fn rehome_python_payload(
    py: Python<'_>,
    batch: calc_flow::Batch,
) -> PyResult<calc_flow::Batch> {
    let Some(payload) = python_owner(&batch) else {
        return Ok(batch);
    };
    let payload = PythonPayload {
        object: payload.object.clone_ref(py),
        backend: payload.backend.clone(),
        len: payload.len,
        estimated_bytes: payload.estimated_bytes,
    };
    calc_flow::Batch::external(Arc::new(payload), batch.metadata().clone())
        .map_err(crate::error::to_py_err)
}

pub(crate) fn batch_from_python_array(
    py: Python<'_>,
    object: Py<PyAny>,
    backend: String,
    metadata: calc_flow::BatchMetadata,
) -> PyResult<calc_flow::Batch> {
    let shape: Vec<usize> = object.bind(py).getattr("shape")?.extract()?;
    let len = shape.first().copied().unwrap_or(1);
    let estimated_bytes = estimate_payload_bytes(object.bind(py), len);
    calc_flow::Batch::external(
        Arc::new(PythonPayload {
            object,
            backend,
            len,
            estimated_bytes,
        }),
        metadata,
    )
    .map_err(crate::error::to_py_err)
}

#[pymethods]
impl PyBatch {
    #[staticmethod]
    fn _new_owned_numpy(
        py: Python<'_>,
        shape: &Bound<'_, PyAny>,
        dtype: &str,
    ) -> PyResult<(Py<PyAny>, Py<OwnedArrayToken>)> {
        let shape: Vec<usize> = shape.extract()?;
        validate_owned_numpy_shape(&shape).map_err(PyValueError::new_err)?;
        match dtype {
            "int8" => owned_numpy::<i8>(py, &shape),
            "int16" => owned_numpy::<i16>(py, &shape),
            "int32" => owned_numpy::<i32>(py, &shape),
            "int64" => owned_numpy::<i64>(py, &shape),
            "uint8" => owned_numpy::<u8>(py, &shape),
            "uint16" => owned_numpy::<u16>(py, &shape),
            "uint32" => owned_numpy::<u32>(py, &shape),
            "uint64" => owned_numpy::<u64>(py, &shape),
            "float32" => owned_numpy::<f32>(py, &shape),
            "float64" => owned_numpy::<f64>(py, &shape),
            "complex64" => owned_numpy::<Complex32>(py, &shape),
            "complex128" => owned_numpy::<Complex64>(py, &shape),
            _ => Err(PyValueError::new_err(format!(
                "owned NumPy arrays require a supported native numeric dtype; received {dtype}"
            ))),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (array, *, backend, token, metadata))]
    fn _from_owned_array(
        py: Python<'_>,
        array: Py<PyAny>,
        backend: String,
        token: Option<PyRef<'_, OwnedArrayToken>>,
        metadata: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let len = match (backend.as_str(), token) {
            ("numpy", Some(token)) => {
                token.consume(array.bind(py))?;
                let flags = array.bind(py).getattr("flags")?;
                if flags.getattr("owndata")?.extract::<bool>()? {
                    return Err(PyValueError::new_err(
                        "owned NumPy array must use binding-owned storage",
                    ));
                }
                array.bind(py).call_method1("setflags", (false,))?;
                let shape: Vec<usize> = array.bind(py).getattr("shape")?.extract()?;
                shape.first().copied().unwrap_or(1)
            }
            ("numpy", None) => {
                return Err(PyTypeError::new_err(
                    "NumPy owned arrays require an ownership token",
                ));
            }
            ("jax", None) => {
                let jax = py.import("jax")?;
                if !array.bind(py).is_instance(&jax.getattr("Array")?)? {
                    return Err(PyTypeError::new_err("JAX owned arrays require a jax.Array"));
                }
                let shape: Vec<usize> = array.bind(py).getattr("shape")?.extract()?;
                shape.first().copied().unwrap_or(1)
            }
            ("jax", Some(_)) => {
                return Err(PyTypeError::new_err(
                    "JAX owned arrays do not accept a NumPy ownership token",
                ));
            }
            _ => {
                return Err(PyValueError::new_err(
                    "owned array backend must be 'numpy' or 'jax'",
                ));
            }
        };
        let metadata = metadata_from_python(py, Some(metadata))?;
        let estimated_bytes = estimate_payload_bytes(array.bind(py), len);
        let payload = PythonPayload {
            object: array,
            backend,
            len,
            estimated_bytes,
        };
        let inner = calc_flow::Batch::external(Arc::new(payload), metadata)
            .map_err(crate::error::to_py_err)?;
        Ok(Self::from_inner(inner))
    }

    #[staticmethod]
    #[pyo3(signature = (table, metadata=None, *, active_entities=None))]
    fn from_pyarrow(
        py: Python<'_>,
        table: &Bound<'_, PyAny>,
        metadata: Option<&Bound<'_, PyAny>>,
        active_entities: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        table_batch_from_pyarrow(table, || {
            metadata_from_python_with_active_entities(py, metadata, active_entities)
        })
    }

    #[pyo3(name = "_replace_table")]
    fn replace_table(&self, table: &Bound<'_, PyAny>) -> PyResult<Self> {
        let inner = self.clone_inner()?;
        if inner.table_payload().is_err() {
            return Err(PyTypeError::new_err(
                "only table batches can replace their PyArrow table",
            ));
        }
        let metadata = inner.metadata().clone();
        table_batch_from_pyarrow(table, || Ok(metadata))
    }

    #[staticmethod]
    #[pyo3(signature = (array, *, backend, metadata=None, active_entities=None))]
    fn from_array(
        py: Python<'_>,
        array: &Bound<'_, PyAny>,
        backend: String,
        metadata: Option<&Bound<'_, PyAny>>,
        active_entities: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if backend == "native" {
            return native_array_batch(py, array, metadata, active_entities);
        }
        let (object, len) = prepare_python_array(py, array, &backend)?;
        let metadata = metadata_from_python_with_active_entities(py, metadata, active_entities)?;
        external_array_batch(py, object, len, backend, metadata)
    }

    #[pyo3(name = "_replace_array")]
    fn replace_array(&self, py: Python<'_>, array: &Bound<'_, PyAny>) -> PyResult<Self> {
        let inner = self.clone_inner()?;
        let payload = inner.external_payload().map_err(|_| {
            PyTypeError::new_err("only Python array batches can replace their array")
        })?;
        let backend = payload
            .as_any()
            .downcast_ref::<PythonPayload>()
            .ok_or_else(|| {
                PyTypeError::new_err("only Python array batches can replace their array")
            })?
            .backend()
            .to_owned();
        let metadata = inner.metadata().clone();
        let (object, len) = prepare_python_array(py, array, &backend)?;
        external_array_batch(py, object, len, backend, metadata)
    }

    #[pyo3(name = "_with_metadata_from")]
    fn with_metadata_from(
        &self,
        py: Python<'_>,
        source: &PyBatch,
        updates: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let inner = self.clone_inner()?;
        let source_inner = source.clone_inner()?;
        let updates = metadata_from_python(py, Some(updates))?;
        let mut attributes = source_inner.metadata().attributes().clone();
        attributes.extend(updates.attributes().clone());
        let metadata = calc_flow::BatchMetadata::new(
            source_inner.metadata().source(),
            source_inner.metadata().sequence(),
            attributes,
        )
        .map_err(crate::error::to_py_err)?;
        Self::from_inner_python(py, inner.with_metadata(metadata))
    }

    #[staticmethod]
    fn _from_external(
        object: Py<PyAny>,
        backend: String,
        len: usize,
        metadata: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let py = metadata.py();
        let metadata = metadata_from_python(py, Some(metadata))?;
        let estimated_bytes = estimate_payload_bytes(object.bind(py), len);
        let payload = PythonPayload {
            object,
            backend,
            len,
            estimated_bytes,
        };
        let inner = calc_flow::Batch::external(Arc::new(payload), metadata)
            .map_err(crate::error::to_py_err)?;
        Ok(Self::from_inner(inner))
    }

    fn to_pyarrow<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        arrow_compat::export_table(py, self.table_reader()?)
    }

    #[pyo3(name = "_arrow_schema")]
    fn arrow_schema<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let schema = self
            .read_inner(|batch| {
                batch
                    .table_payload()
                    .map(|table| Arc::clone(table.schema()))
            })?
            .map_err(|_| PyTypeError::new_err("array batches do not contain a PyArrow table"))?;
        arrow_compat::export_schema(py, &schema)
    }

    #[pyo3(name = "_strip_arrow_metadata")]
    fn strip_arrow_metadata(slf: Bound<'_, Self>) -> PyResult<Option<Py<Self>>> {
        let py = slf.py();
        let status = inspect_arrow_metadata(&slf.borrow())?;
        match status {
            ArrowMetadataStatus::NotTable => Err(PyTypeError::new_err(
                "array batches do not contain a PyArrow table",
            )),
            ArrowMetadataStatus::Encoded => Ok(None),
            ArrowMetadataStatus::Clean => Ok(Some(slf.unbind())),
            ArrowMetadataStatus::Present => strip_and_wrap(py, &slf.borrow()).map(Some),
        }
    }

    #[getter]
    fn array(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let inner = self.clone_inner()?;
        let payload = inner
            .external_payload()
            .map_err(|_| PyTypeError::new_err("table batches do not contain an array"))?;
        if let Some(native) = payload
            .as_any()
            .downcast_ref::<calc_flow::array::NativeArray>()
        {
            return Ok(
                Py::new(py, crate::array::PyNativeArray::from_inner(native.clone()))?.into_any(),
            );
        }
        let payload = payload
            .as_any()
            .downcast_ref::<PythonPayload>()
            .ok_or_else(|| {
                PyTypeError::new_err("array batch payload was not created by the Python host")
            })?;
        Ok(payload.object.clone_ref(py))
    }

    #[getter]
    fn backend(&self) -> PyResult<String> {
        let inner = self.clone_inner()?;
        let payload = inner
            .external_payload()
            .map_err(|_| PyTypeError::new_err("table batches do not have an array backend"))?;
        if payload.as_any().is::<calc_flow::array::NativeArray>() {
            return Ok("native".into());
        }
        let payload = payload
            .as_any()
            .downcast_ref::<PythonPayload>()
            .ok_or_else(|| {
                PyTypeError::new_err("array batch payload was not created by the Python host")
            })?;
        Ok(payload.backend().into())
    }

    #[getter]
    fn kind(&self) -> PyResult<&'static str> {
        Ok(match self.read_inner(calc_flow::Batch::kind)? {
            calc_flow::BatchKind::Table => "table",
            calc_flow::BatchKind::Array => "array",
        })
    }

    #[getter]
    fn num_rows(&self) -> PyResult<usize> {
        self.read_inner(calc_flow::Batch::num_rows)
    }

    #[getter]
    fn metadata<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.clone_inner()?;
        metadata_to_python(py, inner.metadata())
    }

    #[allow(
        clippy::needless_pass_by_value,
        reason = "PyO3's garbage-collector protocol requires PyVisit by value"
    )]
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        let guard = self.inner.read();
        let Some(inner) = guard.as_ref() else {
            return Ok(());
        };
        if let Some(root) = python_payload_root(inner) {
            visit.call(root)?;
        }
        Ok(())
    }

    fn __clear__(&self) {
        let inner = self.inner.write().take();
        drop(inner);
    }
}

enum ArrowMetadataStatus {
    NotTable,
    Encoded,
    Clean,
    Present,
}

fn classify_schema_metadata(schema: &Schema) -> ArrowMetadataStatus {
    if arrow_compat::schema_has_encoded_metadata(schema) {
        ArrowMetadataStatus::Encoded
    } else if schema.metadata().is_empty()
        && schema.fields().iter().all(|f| f.metadata().is_empty())
    {
        ArrowMetadataStatus::Clean
    } else {
        ArrowMetadataStatus::Present
    }
}

fn inspect_arrow_metadata(batch: &PyBatch) -> PyResult<ArrowMetadataStatus> {
    batch.read_inner(|inner| {
        inner
            .table_payload()
            .map_or(ArrowMetadataStatus::NotTable, |table| {
                classify_schema_metadata(table.schema())
            })
    })
}

fn strip_and_wrap(py: Python<'_>, batch: &PyBatch) -> PyResult<Py<PyBatch>> {
    let inner = batch.clone_inner()?;
    let stripped = strip_table_arrow_metadata(&inner)?;
    Py::new(py, PyBatch::from_inner(stripped))
}

fn strip_table_arrow_metadata(inner: &calc_flow::Batch) -> PyResult<calc_flow::Batch> {
    let table = inner
        .table_payload()
        .map_err(|_| PyTypeError::new_err("array batches do not contain a PyArrow table"))?;
    let fields: Vec<Field> = table
        .schema()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone().with_metadata(HashMap::new()))
        .collect();
    let stripped_schema = Arc::new(Schema::new(fields));
    let records = table
        .batches()
        .iter()
        .map(|record| {
            let options = RecordBatchOptions::new().with_row_count(Some(record.num_rows()));
            RecordBatch::try_new_with_options(
                Arc::clone(&stripped_schema),
                record.columns().to_vec(),
                &options,
            )
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    calc_flow::Batch::table(records, inner.metadata().clone()).map_err(crate::error::to_py_err)
}

fn table_batch_from_pyarrow(
    table: &Bound<'_, PyAny>,
    metadata: impl FnOnce() -> PyResult<calc_flow::BatchMetadata>,
) -> PyResult<PyBatch> {
    let (mut batches, schema) = arrow_compat::import_table(table)?;
    if batches.is_empty() {
        batches.push(RecordBatch::new_empty(schema));
    }
    let metadata = metadata()?;
    let inner = calc_flow::Batch::table(batches, metadata).map_err(crate::error::to_py_err)?;
    Ok(PyBatch::from_inner(inner))
}

fn prepare_python_array(
    py: Python<'_>,
    array: &Bound<'_, PyAny>,
    backend: &str,
) -> PyResult<(Py<PyAny>, usize)> {
    let prepared = py
        .import(intern!(py, "calc_flow.array"))?
        .getattr(intern!(py, "_prepare_array"))?
        .call1((array, backend))?;
    prepared.extract()
}

fn external_array_batch(
    py: Python<'_>,
    object: Py<PyAny>,
    len: usize,
    backend: String,
    metadata: calc_flow::BatchMetadata,
) -> PyResult<PyBatch> {
    let estimated_bytes = estimate_payload_bytes(object.bind(py), len);
    let payload = PythonPayload {
        object,
        backend,
        len,
        estimated_bytes,
    };
    let inner =
        calc_flow::Batch::external(Arc::new(payload), metadata).map_err(crate::error::to_py_err)?;
    Ok(PyBatch::from_inner(inner))
}

fn native_array_batch(
    py: Python<'_>,
    array: &Bound<'_, PyAny>,
    metadata: Option<&Bound<'_, PyAny>>,
    active_entities: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyBatch> {
    let native: PyRef<'_, crate::array::PyNativeArray> = array.extract()?;
    let metadata = metadata_from_python_with_active_entities(py, metadata, active_entities)?;
    let inner = calc_flow::Batch::external(Arc::new(native.inner.clone()), metadata)
        .map_err(crate::error::to_py_err)?;
    Ok(PyBatch::from_inner(inner))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<OwnedArrayToken>()?;
    module.add_class::<PyBatch>()
}

pub(crate) fn metadata_from_python_with_active_entities(
    py: Python<'_>,
    metadata: Option<&Bound<'_, PyAny>>,
    active_entities: Option<&Bound<'_, PyAny>>,
) -> PyResult<calc_flow::BatchMetadata> {
    let metadata = metadata_from_python(py, metadata)?;
    let Some(value) = active_entities else {
        return Ok(metadata);
    };
    if value.is_instance_of::<PyBool>() || !value.is_instance_of::<PyInt>() {
        return Err(PyTypeError::new_err(
            "active_entities must be a positive integer",
        ));
    }
    let active_entities: usize = value.extract()?;
    metadata
        .with_datafusion_active_entities(active_entities)
        .map_err(crate::error::to_py_err)
}

pub(crate) fn metadata_from_python(
    py: Python<'_>,
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<calc_flow::BatchMetadata> {
    let Some(value) = value else {
        return Ok(calc_flow::BatchMetadata::default());
    };

    let mapping_type = py
        .import(intern!(py, "collections.abc"))?
        .getattr(intern!(py, "Mapping"))?;
    if !value.is_instance(&mapping_type)? {
        return Err(PyTypeError::new_err(METADATA_TYPE_MESSAGE));
    }

    let copied = py.get_type::<PyDict>().call1((value,))?;
    validate_json_containers(&copied, 0, &mut HashSet::new())?;

    let kwargs = PyDict::new(py);
    kwargs.set_item(intern!(py, "allow_nan"), false)?;
    let encoded: String = py
        .import(intern!(py, "json"))?
        .getattr(intern!(py, "dumps"))?
        .call((copied,), Some(&kwargs))?
        .extract()?;
    let attributes = serde_json::from_str(&encoded)
        .map_err(|error| PyTypeError::new_err(format!("{METADATA_TYPE_MESSAGE}: {error}")))?;
    calc_flow::BatchMetadata::new("", 0, attributes).map_err(crate::error::to_py_err)
}

pub(crate) fn metadata_to_python<'py>(
    py: Python<'py>,
    metadata: &calc_flow::BatchMetadata,
) -> PyResult<Bound<'py, PyAny>> {
    if metadata.attributes().is_empty() {
        return Ok(PyDict::new(py).into_any());
    }
    let encoded = serde_json::to_string(metadata.attributes())
        .map_err(|error| PyTypeError::new_err(error.to_string()))?;
    py.import(intern!(py, "json"))?
        .getattr(intern!(py, "loads"))?
        .call1((encoded,))
}

fn validate_json_containers(
    value: &Bound<'_, PyAny>,
    depth: usize,
    ancestors: &mut HashSet<usize>,
) -> PyResult<()> {
    if depth > MAX_METADATA_DEPTH {
        return Err(PyTypeError::new_err(format!(
            "{METADATA_TYPE_MESSAGE}: nesting exceeds {MAX_METADATA_DEPTH} levels"
        )));
    }

    if let Ok(mapping) = value.cast::<PyDict>() {
        validate_container(value, ancestors, |ancestors| {
            for (key, nested) in mapping {
                if !key.is_instance_of::<PyString>() {
                    return Err(PyTypeError::new_err(
                        "metadata JSON object keys must be strings",
                    ));
                }
                validate_json_containers(&nested, depth + 1, ancestors)?;
            }
            Ok(())
        })
    } else if let Ok(items) = value.cast::<PyList>() {
        validate_container(value, ancestors, |ancestors| {
            for nested in items {
                validate_json_containers(&nested, depth + 1, ancestors)?;
            }
            Ok(())
        })
    } else if let Ok(items) = value.cast::<PyTuple>() {
        validate_container(value, ancestors, |ancestors| {
            for nested in items {
                validate_json_containers(&nested, depth + 1, ancestors)?;
            }
            Ok(())
        })
    } else if value.is_instance_of::<PyBool>() {
        Ok(())
    } else if value.is_instance_of::<PyInt>() {
        if value.extract::<i64>().is_ok() || value.extract::<u64>().is_ok() {
            Ok(())
        } else {
            Err(PyTypeError::new_err(METADATA_INTEGER_MESSAGE))
        }
    } else {
        Ok(())
    }
}

fn validate_container(
    value: &Bound<'_, PyAny>,
    ancestors: &mut HashSet<usize>,
    validate_children: impl FnOnce(&mut HashSet<usize>) -> PyResult<()>,
) -> PyResult<()> {
    let identity = value.as_ptr() as usize;
    if !ancestors.insert(identity) {
        return Err(PyValueError::new_err(
            "metadata must be an acyclic JSON-compatible mapping",
        ));
    }
    let result = validate_children(ancestors);
    ancestors.remove(&identity);
    result
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_pyarrow::{IntoPyArrow, Table};
    use datafusion::arrow::{
        array::{Array, ArrayRef, Int64Array},
        datatypes::{DataType, Field, Schema},
    };
    use pyo3::{
        IntoPyObject,
        exceptions::{PyTypeError, PyValueError},
        types::{PyDict, PyList, PySlice, PyTuple},
    };

    use super::*;

    thread_local! {
        pub(super) static CLONE_REQUESTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[test]
    fn reading_the_python_kind_never_clones_the_envelope() {
        Python::initialize();
        Python::attach(|py| {
            let (records, _) = table().0.into_inner();
            let inner =
                calc_flow::Batch::table(records, calc_flow::BatchMetadata::default()).unwrap();
            let batch = Py::new(py, PyBatch::from_inner(inner)).unwrap();
            let before = CLONE_REQUESTS.get();
            for _ in 0..64 {
                let kind = batch
                    .bind(py)
                    .getattr("kind")
                    .unwrap()
                    .extract::<String>()
                    .unwrap();
                assert_eq!(kind, "table");
            }
            assert_eq!(CLONE_REQUESTS.get() - before, 0);
        });
    }

    #[test]
    fn exporting_table_chunks_avoids_envelope_clones() {
        Python::initialize();
        Python::attach(|py| {
            let (records, _) = table().0.into_inner();
            let records = vec![records[0].clone(); 4];
            let inner =
                calc_flow::Batch::table(records, calc_flow::BatchMetadata::default()).unwrap();
            let batch = PyBatch::from_inner(inner);
            let before = CLONE_REQUESTS.get();
            assert_eq!(batch.num_rows().unwrap(), 12);
            let exported = batch.to_pyarrow(py).unwrap();
            assert_eq!(
                exported.call_method0("to_batches").unwrap().len().unwrap(),
                4
            );
            assert_eq!(CLONE_REQUESTS.get() - before, 0);
        });
    }

    #[test]
    fn exporting_table_chunks_clones_only_the_record_being_read() {
        let (table, values) = table();
        let (records, _) = table.into_inner();
        let input = vec![records[0].clone(); 4];
        let inner = calc_flow::Batch::table(input, calc_flow::BatchMetadata::default()).unwrap();
        let batch = PyBatch::from_inner(inner);
        let before = Arc::strong_count(&values);
        let mut reader = batch.table_reader().unwrap();
        assert_eq!(Arc::strong_count(&values), before);
        batch.__clear__();
        let first = reader.next().unwrap().unwrap();
        assert!(Arc::ptr_eq(first.column(0), &values));
        assert_eq!(Arc::strong_count(&values), before + 1);
        drop(first);
        assert_eq!(Arc::strong_count(&values), before);
        drop(reader);
        assert_eq!(Arc::strong_count(&values), before - 4);
    }

    #[test]
    fn table_handoff_skips_array_payload_errors() {
        Python::initialize();
        Python::attach(|py| {
            let (records, _) = table().0.into_inner();
            let input =
                calc_flow::Batch::table(records, calc_flow::BatchMetadata::default()).unwrap();
            let allocations = allocation_counter::measure(|| {
                let output = rehome_python_payload(py, input.clone()).unwrap();
                assert!(python_payload_root(&output).is_none());
                assert_eq!(output.num_rows(), 3);
            });
            assert_eq!(allocations.count_total, 0);
        });
    }

    fn table() -> (Table, ArrayRef) {
        let values: ArrayRef = Arc::new(Int64Array::from(vec![1, 2, 3]));
        let schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int64,
            false,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![values.clone()]).unwrap();
        (Table::try_new(vec![batch], schema).unwrap(), values)
    }

    #[test]
    fn table_batch_preserves_buffers_and_metadata() {
        Python::initialize();
        Python::attach(|py| {
            let metadata = PyDict::new(py);
            metadata
                .set_item("nested", PyDict::new(py))
                .expect("metadata should be valid");
            let (table, values) = table();
            let table = table.into_pyarrow(py).unwrap();

            let batch = PyBatch::from_pyarrow(py, &table, Some(metadata.as_any()), None).unwrap();

            assert_eq!(batch.kind().unwrap(), "table");
            assert_eq!(batch.num_rows().unwrap(), 3);
            let inner = batch.clone_inner().unwrap();
            let inner_values = inner.table_payload().unwrap().batches()[0].column(0);
            assert_eq!(
                inner_values.to_data().buffers()[0].as_ptr(),
                values.to_data().buffers()[0].as_ptr()
            );
            let returned = batch.metadata(py).unwrap();
            assert!(
                returned
                    .cast::<PyDict>()
                    .unwrap()
                    .contains("nested")
                    .unwrap()
            );
            assert_eq!(batch.to_pyarrow(py).unwrap().len().unwrap(), 3);
        });
    }

    #[test]
    fn table_batch_records_active_entities_metadata() {
        Python::initialize();
        Python::attach(|py| {
            let (table, _) = table();
            let table = table.into_pyarrow(py).unwrap();
            let entities = 4_i64.into_pyobject(py).unwrap();
            let batch = PyBatch::from_pyarrow(py, &table, None, Some(entities.as_any())).unwrap();
            let inner = batch.clone_inner().unwrap();
            assert_eq!(
                inner.metadata().attributes()[calc_flow::DATAFUSION_ACTIVE_ENTITIES_METADATA_KEY]
                    .as_u64(),
                Some(4)
            );

            let zero = 0_i64.into_pyobject(py).unwrap();
            assert!(PyBatch::from_pyarrow(py, &table, None, Some(zero.as_any())).is_err());

            let conflict = PyDict::new(py);
            conflict
                .set_item(calc_flow::DATAFUSION_ACTIVE_ENTITIES_METADATA_KEY, 2)
                .unwrap();
            assert!(PyBatch::from_pyarrow(
                py,
                &table,
                Some(conflict.as_any()),
                Some(entities.as_any()),
            )
            .is_err());
        });
    }

    #[test]
    fn empty_table_gets_a_schema_preserving_zero_row_batch() {
        Python::initialize();
        Python::attach(|py| {
            let schema = Arc::new(Schema::new(vec![Field::new(
                "value",
                DataType::Int64,
                false,
            )]));
            let batch = PyBatch::from_pyarrow(
                py,
                &Table::try_new(Vec::new(), schema.clone())
                    .unwrap()
                    .into_pyarrow(py)
                    .unwrap(),
                None,
                None,
            )
            .unwrap();

            let inner = batch.clone_inner().unwrap();
            let table = inner.table_payload().unwrap();
            assert_eq!(table.schema(), &schema);
            assert_eq!(table.batches().len(), 1);
            assert_eq!(table.batches()[0].num_rows(), 0);
        });
    }

    #[test]
    fn external_batch_owns_and_describes_python_payload() {
        Python::initialize();
        Python::attach(|py| {
            let object = PyList::new(py, [1, 2]).unwrap().unbind().into_any();
            let metadata = PyDict::new(py);
            let batch =
                PyBatch::_from_external(object, "numpy".into(), 2, metadata.as_any()).unwrap();

            assert_eq!(batch.kind().unwrap(), "array");
            assert_eq!(batch.num_rows().unwrap(), 2);
            let inner = batch.clone_inner().unwrap();
            let payload = inner.external_payload().unwrap();
            let payload = payload.as_any().downcast_ref::<PythonPayload>().unwrap();
            assert_eq!(payload.backend, "numpy");
            assert_eq!(payload.len, 2);
            assert_eq!(payload.object.bind(py).len().unwrap(), 2);
            assert!(format!("{payload:?}").contains("numpy"));
            let error = batch.to_pyarrow(py).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    #[test]
    fn replace_array_preserves_full_metadata_without_python_serialization() {
        Python::initialize();
        Python::attach(|py| {
            crate::tests::load_source_module(py, "calc_flow.array");
            let metadata = calc_flow::BatchMetadata::new(
                "source",
                7,
                std::collections::BTreeMap::from([(
                    "tag".to_owned(),
                    serde_json::Value::Bool(true),
                )]),
            )
            .unwrap();
            let first = py
                .import("numpy")
                .unwrap()
                .call_method1("arange", (3,))
                .unwrap();
            let batch = PyBatch::from_inner(
                batch_from_python_array(py, first.unbind(), "numpy".into(), metadata.clone())
                    .unwrap(),
            );
            let second = py
                .import("numpy")
                .unwrap()
                .call_method1("arange", (4,))
                .unwrap();
            let replaced = batch.replace_array(py, &second).unwrap();
            let inner = replaced.clone_inner().unwrap();
            assert_eq!(inner.metadata(), &metadata);
            assert_eq!(inner.num_rows(), 4);
        });
    }

    #[test]
    fn replace_table_preserves_full_metadata_without_python_serialization() {
        Python::initialize();
        Python::attach(|py| {
            let metadata = calc_flow::BatchMetadata::new(
                "source",
                9,
                std::collections::BTreeMap::from([(
                    "tag".to_owned(),
                    serde_json::Value::Bool(true),
                )]),
            )
            .unwrap();
            let (source_table, _) = table();
            let py_table = source_table.into_pyarrow(py).unwrap();
            let batch = table_batch_from_pyarrow(&py_table, || Ok(metadata.clone())).unwrap();
            let (replacement, _) = table();
            let replacement = replacement.into_pyarrow(py).unwrap();
            let replaced = batch.replace_table(&replacement).unwrap();
            let inner = replaced.clone_inner().unwrap();
            assert_eq!(inner.metadata(), &metadata);
            assert_eq!(inner.num_rows(), 3);
        });
    }

    #[test]
    fn with_metadata_from_preserves_source_and_merges_updates() {
        Python::initialize();
        Python::attach(|py| {
            let source_metadata = calc_flow::BatchMetadata::new(
                "source",
                11,
                std::collections::BTreeMap::from([(
                    "base".to_owned(),
                    serde_json::Value::Bool(true),
                )]),
            )
            .unwrap();
            let (source_table, _) = table();
            let source_table = source_table.into_pyarrow(py).unwrap();
            let source =
                table_batch_from_pyarrow(&source_table, || Ok(source_metadata.clone())).unwrap();
            let (output_table, _) = table();
            let output_table = output_table.into_pyarrow(py).unwrap();
            let output =
                table_batch_from_pyarrow(&output_table, || Ok(calc_flow::BatchMetadata::default()))
                    .unwrap();
            let updates = PyDict::new(py);
            updates.set_item("extra", 7_i64).unwrap();
            let merged = output
                .with_metadata_from(py, &source, updates.as_any())
                .unwrap();
            let inner = merged.clone_inner().unwrap();
            assert_eq!(inner.metadata().source(), "source");
            assert_eq!(inner.metadata().sequence(), 11);
            assert_eq!(inner.metadata().attributes().len(), 2);
            assert_eq!(
                inner.metadata().attributes()["base"],
                serde_json::Value::Bool(true)
            );
            assert_eq!(
                inner.metadata().attributes()["extra"],
                serde_json::Value::from(7)
            );
        });
    }

    #[test]
    fn empty_metadata_to_python_returns_an_empty_dict() {
        Python::initialize();
        Python::attach(|py| {
            let value = metadata_to_python(py, &calc_flow::BatchMetadata::default()).unwrap();
            assert!(value.cast::<PyDict>().unwrap().is_empty());
        });
    }

    #[test]
    fn metadata_conversion_validates_shape_keys_cycles_and_depth() {
        Python::initialize();
        Python::attach(|py| {
            assert_eq!(
                metadata_from_python(py, None).unwrap(),
                calc_flow::BatchMetadata::default()
            );

            let not_mapping = PyList::empty(py);
            let error = metadata_from_python(py, Some(not_mapping.as_any())).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));

            let invalid_key = PyDict::new(py);
            invalid_key.set_item(1, "value").unwrap();
            let error = metadata_from_python(py, Some(invalid_key.as_any())).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));

            let circular = PyDict::new(py);
            circular.set_item("self", &circular).unwrap();
            let error = metadata_from_python(py, Some(circular.as_any())).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));

            let root = PyList::empty(py);
            let mut current = root.clone().into_any();
            for _ in 0..=MAX_METADATA_DEPTH {
                let parent = PyList::empty(py);
                parent.append(current).unwrap();
                current = parent.into_any();
            }
            let deep = PyDict::new(py);
            deep.set_item("value", current).unwrap();
            let error = metadata_from_python(py, Some(deep.as_any())).unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py));
        });
    }

    #[test]
    fn invalid_external_backend_uses_core_error_mapping() {
        Python::initialize();
        Python::attach(|py| {
            let object = PyList::empty(py).unbind().into_any();
            let metadata = PyDict::new(py);
            let Err(error) = PyBatch::_from_external(object, String::new(), 0, metadata.as_any())
            else {
                panic!("an empty backend must be rejected");
            };
            assert!(error.is_instance_of::<crate::error::ConfigError>(py));
        });
    }

    #[test]
    fn cleared_batch_rejects_every_payload_accessor() {
        Python::initialize();
        Python::attach(|py| {
            let (table, _) = table();
            let table = table.into_pyarrow(py).unwrap();
            let batch = PyBatch::from_pyarrow(py, &table, None, None).unwrap();

            batch.__clear__();

            for error in [
                batch.clone_inner().unwrap_err(),
                batch.kind().unwrap_err(),
                batch.num_rows().unwrap_err(),
                batch.metadata(py).unwrap_err(),
                batch.to_pyarrow(py).unwrap_err(),
            ] {
                assert!(error.is_instance_of::<PyRuntimeError>(py));
                assert_eq!(error.value(py).to_string(), CLEARED_BATCH_MESSAGE);
            }
            batch.__clear__();
        });
    }

    #[test]
    fn external_batch_payload_can_drop_on_a_background_thread() {
        Python::initialize();
        let inner = Python::attach(|py| {
            let object = PyList::new(py, [1, 2]).unwrap().unbind().into_any();
            let metadata = PyDict::new(py);
            PyBatch::_from_external(object, "numpy".into(), 2, metadata.as_any())
                .unwrap()
                .clone_inner()
                .unwrap()
        });

        std::thread::spawn(move || drop(inner)).join().unwrap();
        Python::attach(|_| {});
    }

    #[test]
    fn owned_numpy_shape_validation_rejects_every_allocation_bound() {
        assert_eq!(
            validate_owned_numpy_shape(&[]).unwrap_err(),
            "owned NumPy shape must have at least one dimension"
        );
        assert_eq!(
            validate_owned_numpy_shape(&[1; 17]).unwrap_err(),
            "owned NumPy shape must have at most 16 dimensions"
        );
        assert_eq!(
            validate_owned_numpy_shape(&[0]).unwrap_err(),
            "owned NumPy shape dimensions must be positive"
        );
        assert_eq!(
            validate_owned_numpy_shape(&[1_000_001]).unwrap_err(),
            "owned NumPy shape dimension exceeds 1000000"
        );
        assert_eq!(
            validate_owned_numpy_shape(&[1_000_000, 11]).unwrap_err(),
            "owned NumPy shape element count exceeds 10000000"
        );
    }

    #[test]
    fn owned_numpy_adoption_preserves_identity_and_irreversible_read_only_state() {
        Python::initialize();
        Python::attach(|py| {
            let shape = PyTuple::new(py, [2, 2]).unwrap();
            let (object, token) = PyBatch::_new_owned_numpy(py, shape.as_any(), "float64").unwrap();
            let identity = object.bind(py).as_ptr();
            let pointer: usize = object
                .bind(py)
                .getattr("__array_interface__")
                .unwrap()
                .get_item("data")
                .unwrap()
                .get_item(0)
                .unwrap()
                .extract()
                .unwrap();
            let metadata = PyDict::new(py);

            let batch = PyBatch::_from_owned_array(
                py,
                object,
                "numpy".into(),
                Some(token.bind(py).borrow()),
                metadata.as_any(),
            )
            .unwrap();
            let output = batch.array(py).unwrap();

            assert_eq!(output.bind(py).as_ptr(), identity);
            assert_eq!(
                output
                    .bind(py)
                    .getattr("__array_interface__")
                    .unwrap()
                    .get_item("data")
                    .unwrap()
                    .get_item(0)
                    .unwrap()
                    .extract::<usize>()
                    .unwrap(),
                pointer
            );
            let flags = output.bind(py).getattr("flags").unwrap();
            assert!(!flags.getattr("owndata").unwrap().extract::<bool>().unwrap());
            assert!(
                !flags
                    .getattr("writeable")
                    .unwrap()
                    .extract::<bool>()
                    .unwrap()
            );
            let error = output
                .bind(py)
                .call_method1("setflags", (true,))
                .unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));

            let Err(error) = PyBatch::_from_owned_array(
                py,
                output,
                "numpy".into(),
                Some(token.bind(py).borrow()),
                metadata.as_any(),
            ) else {
                panic!("an ownership token must be one-use");
            };
            assert_eq!(
                error.value(py).to_string(),
                "owned array token was already consumed"
            );
        });
    }

    #[test]
    fn owned_numpy_payload_estimates_its_exact_visible_bytes() {
        Python::initialize();
        Python::attach(|py| {
            let shape = PyTuple::new(py, [3_usize, 4_usize]).unwrap();
            let (object, token) = PyBatch::_new_owned_numpy(py, shape.as_any(), "float64").unwrap();
            let metadata = PyDict::new(py);
            let batch = PyBatch::_from_owned_array(
                py,
                object,
                "numpy".into(),
                Some(token.bind(py).borrow()),
                metadata.as_any(),
            )
            .unwrap();

            assert_eq!(batch.clone_inner().unwrap().estimated_bytes().unwrap(), 96);
        });
    }

    #[test]
    fn numpy_view_payload_estimates_the_visible_window_not_the_base() {
        Python::initialize();
        Python::attach(|py| {
            let numpy = py.import("numpy").unwrap();
            let base = numpy.call_method1("zeros", ((4_usize, 8_usize),)).unwrap();
            let view = base
                .call_method1("__getitem__", (PySlice::new(py, 0, 4, 2),))
                .unwrap();
            assert_eq!(
                view.getattr("nbytes").unwrap().extract::<usize>().unwrap(),
                128
            );
            assert_eq!(
                base.getattr("nbytes").unwrap().extract::<usize>().unwrap(),
                256
            );
            let metadata = PyDict::new(py);
            let batch =
                PyBatch::_from_external(view.unbind(), "numpy".into(), 2, metadata.as_any())
                    .unwrap();

            // The charge is the visible 2x8 float64 window, not the 4x8 base
            // buffer the view keeps alive.
            assert_eq!(batch.clone_inner().unwrap().estimated_bytes().unwrap(), 128);
        });
    }

    #[test]
    fn empty_numpy_payload_estimates_zero_bytes() {
        Python::initialize();
        Python::attach(|py| {
            let numpy = py.import("numpy").unwrap();
            let empty = numpy.call_method1("zeros", ((0_usize, 4_usize),)).unwrap();
            let metadata = PyDict::new(py);
            let batch =
                PyBatch::_from_external(empty.unbind(), "numpy".into(), 0, metadata.as_any())
                    .unwrap();

            assert_eq!(batch.clone_inner().unwrap().estimated_bytes().unwrap(), 0);
        });
    }

    #[test]
    fn payload_without_nbytes_falls_back_to_a_per_element_charge() {
        Python::initialize();
        Python::attach(|py| {
            let object = PyList::new(py, [1, 2]).unwrap().unbind().into_any();
            let metadata = PyDict::new(py);
            let batch =
                PyBatch::_from_external(object, "test".into(), 2, metadata.as_any()).unwrap();

            assert_eq!(
                batch.clone_inner().unwrap().estimated_bytes().unwrap(),
                2 * size_of::<u64>()
            );
        });
    }

    #[test]
    fn unconvertible_nbytes_reports_a_conservative_charge() {
        Python::initialize();
        Python::attach(|py| {
            // `nbytes` exists but exceeds `usize`: the per-element fallback
            // would severely under-report, so the estimate must saturate
            // instead (the ExternalPayload contract never under-reports).
            let class = py
                .eval(
                    c"type('HugeHost', (), {'nbytes': property(lambda self: 2**100)})",
                    None,
                    None,
                )
                .unwrap();
            let object = class.call0().unwrap().unbind().into_any();
            let metadata = PyDict::new(py);
            let batch =
                PyBatch::_from_external(object, "test".into(), 2, metadata.as_any()).unwrap();

            assert_eq!(
                batch.clone_inner().unwrap().estimated_bytes().unwrap(),
                usize::MAX
            );
        });
    }

    #[test]
    fn rehomed_payload_preserves_the_cached_byte_estimate() {
        Python::initialize();
        Python::attach(|py| {
            let numpy = py.import("numpy").unwrap();
            let base = numpy.call_method1("zeros", ((4_usize, 8_usize),)).unwrap();
            let view = base
                .call_method1("__getitem__", (PySlice::new(py, 0, 4, 2),))
                .unwrap();
            let metadata = PyDict::new(py);
            let inner =
                PyBatch::_from_external(view.unbind(), "numpy".into(), 2, metadata.as_any())
                    .unwrap()
                    .clone_inner()
                    .unwrap();

            let rehomed = rehome_python_payload(py, inner).unwrap();

            assert_eq!(rehomed.estimated_bytes().unwrap(), 128);
        });
    }

    #[test]
    fn arrow_schema_and_strip_metadata_avoid_envelope_clones_and_preserve_identity() {
        use std::collections::{BTreeMap, HashMap};

        Python::initialize();
        Python::attach(|py| {
            let (records, _) = table().0.into_inner();
            let plain =
                calc_flow::Batch::table(records.clone(), calc_flow::BatchMetadata::default())
                    .unwrap();
            let py_plain = Py::new(py, PyBatch::from_inner(plain)).unwrap();
            let before = CLONE_REQUESTS.get();
            let schema = py_plain.bind(py).borrow().arrow_schema(py).unwrap();
            assert_eq!(
                schema
                    .getattr("names")
                    .unwrap()
                    .extract::<Vec<String>>()
                    .unwrap(),
                vec!["value"]
            );
            let same = PyBatch::strip_arrow_metadata(py_plain.bind(py).clone())
                .unwrap()
                .unwrap();
            assert!(same.bind(py).is(py_plain.bind(py)));
            assert_eq!(CLONE_REQUESTS.get() - before, 0);

            // Stripping UTF-8 schema/field metadata clears metadata without copying buffers.
            let meta_field = Field::new("value", DataType::Int64, false)
                .with_metadata(HashMap::from([("unit".into(), "ticks".into())]));
            let meta_schema = Arc::new(
                Schema::new(vec![meta_field])
                    .with_metadata(HashMap::from([("source".into(), "quotes".into())])),
            );
            let meta_record =
                RecordBatch::try_new(meta_schema, records[0].columns().to_vec()).unwrap();
            let with_meta = calc_flow::Batch::table(
                vec![meta_record],
                calc_flow::BatchMetadata::new("quotes", 9, BTreeMap::new()).unwrap(),
            )
            .unwrap();
            let py_meta = Py::new(py, PyBatch::from_inner(with_meta)).unwrap();
            let stripped = PyBatch::strip_arrow_metadata(py_meta.bind(py).clone())
                .unwrap()
                .unwrap();
            assert!(!stripped.bind(py).is(py_meta.bind(py)));
            let stripped_schema = stripped.bind(py).borrow().arrow_schema(py).unwrap();
            assert!(stripped_schema.getattr("metadata").unwrap().is_none());
            assert!(
                stripped_schema
                    .call_method1("field", (0,))
                    .unwrap()
                    .getattr("metadata")
                    .unwrap()
                    .is_none()
            );

            // Encoded non-UTF-8 marker requests Python decode-and-strip fallback (`None`).
            let encoded_schema = Arc::new(
                Schema::new(vec![Field::new("value", DataType::Int64, false)]).with_metadata(
                    HashMap::from([("calc-flow:pyarrow-metadata:hex-v1".into(), "1".into())]),
                ),
            );
            let encoded_record =
                RecordBatch::try_new(encoded_schema, records[0].columns().to_vec()).unwrap();
            let encoded =
                calc_flow::Batch::table(vec![encoded_record], calc_flow::BatchMetadata::default())
                    .unwrap();
            let py_encoded = Py::new(py, PyBatch::from_inner(encoded)).unwrap();
            assert!(
                PyBatch::strip_arrow_metadata(py_encoded.bind(py).clone())
                    .unwrap()
                    .is_none()
            );

            // Array batches reject both helpers with TypeError.
            let arr_obj = PyList::new(py, [1, 2]).unwrap().unbind().into_any();
            let arr_batch = Py::new(
                py,
                PyBatch::_from_external(arr_obj, "test".into(), 2, PyDict::new(py).as_any())
                    .unwrap(),
            )
            .unwrap();
            assert!(
                arr_batch
                    .bind(py)
                    .borrow()
                    .arrow_schema(py)
                    .unwrap_err()
                    .is_instance_of::<PyTypeError>(py)
            );
            assert!(
                PyBatch::strip_arrow_metadata(arr_batch.bind(py).clone())
                    .unwrap_err()
                    .is_instance_of::<PyTypeError>(py)
            );
        });
    }
}
