//! Python binding for the caller-driven `StreamSession`.

use std::{collections::BTreeMap, sync::Arc, time::Duration};

use arrow_pyarrow::FromPyArrow;
use datafusion::arrow::record_batch::RecordBatch;
use parking_lot::Mutex;
use pyo3::{
    PyTraverseError, PyVisit,
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    intern,
    prelude::*,
    types::{PyAny, PyDict, PyList, PyTuple},
};

use crate::arrow_compat;

use crate::{batch::PyBatch, pipeline::PyStreamExecutionPlan};

/// The binding lifecycle. A call swaps `Idle` for `Busy` and runs without the
/// state lock or the GIL; `close` during `Busy` wins over the call's result.
#[derive(Debug)]
enum SessionState<S> {
    Idle(S),
    Busy,
    Closed,
    Failed(String),
    Finished,
}

/// How a finished native call leaves the session.
#[derive(Debug)]
enum Completion {
    Open,
    Finished,
    Failed(String),
}

impl<S> SessionState<S> {
    fn begin(&mut self) -> Result<S, String> {
        match std::mem::replace(self, Self::Busy) {
            Self::Idle(session) => Ok(session),
            other => {
                let message = other.unavailable();
                *self = other;
                Err(message)
            }
        }
    }

    /// Stores the next state; returns the session when it must be dropped.
    fn complete(&mut self, session: S, completion: Completion) -> Option<S> {
        if !matches!(self, Self::Busy) {
            return Some(session);
        }
        match completion {
            Completion::Open => {
                *self = Self::Idle(session);
                None
            }
            Completion::Finished => {
                *self = Self::Finished;
                Some(session)
            }
            Completion::Failed(message) => {
                *self = Self::Failed(message);
                Some(session)
            }
        }
    }

    /// Closes idempotently; returns an idle session to drop.
    fn close(&mut self) -> Option<S> {
        match std::mem::replace(self, Self::Closed) {
            Self::Idle(session) => Some(session),
            _ => None,
        }
    }

    fn unavailable(&self) -> String {
        match self {
            Self::Idle(_) => "StreamSession is idle".into(),
            Self::Busy => "StreamSession is busy: another call is running".into(),
            Self::Closed => "StreamSession is closed".into(),
            Self::Failed(message) => {
                format!("StreamSession failed earlier ({message}); create a new session")
            }
            Self::Finished => "StreamSession is finished".into(),
        }
    }
}

/// Owns one call's `Busy` state. A call that unwinds before completing
/// stores `Failed` so a panic cannot leave the session busy forever.
struct CallGuard<'a, S> {
    state: &'a Mutex<SessionState<S>>,
    completed: bool,
}

impl<'a, S> CallGuard<'a, S> {
    fn begin(state: &'a Mutex<SessionState<S>>) -> Result<(Self, S), String> {
        let session = state.lock().begin()?;
        Ok((
            Self {
                state,
                completed: false,
            },
            session,
        ))
    }

    fn complete(mut self, session: S, completion: Completion) -> Option<S> {
        self.completed = true;
        self.state.lock().complete(session, completion)
    }
}

impl<S> Drop for CallGuard<'_, S> {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        let mut state = self.state.lock();
        if matches!(*state, SessionState::Busy) {
            *state = SessionState::Failed("a session call panicked".into());
        }
    }
}

type NativeSession = Box<calc_flow::StreamSession>;
type NativeResult = calc_flow::Result<calc_flow::SessionOutput>;

#[pyclass(name = "_StreamSession", frozen, module = "calc_flow._native")]
pub(crate) struct PyStreamSession {
    state: Mutex<SessionState<NativeSession>>,
    input_ids: Vec<String>,
    output_ids: Vec<String>,
    owner: Mutex<Option<Py<PyAny>>>,
    schemas: arrow_compat::OutputSchemaCache,
}

impl PyStreamSession {
    /// Runs one native call on the caller's thread with the GIL released.
    fn call_native(
        &self,
        py: Python<'_>,
        finishes: bool,
        operation: impl FnOnce(&mut calc_flow::StreamSession) -> NativeResult + Send,
    ) -> PyResult<calc_flow::SessionOutput> {
        let (guard, mut session) =
            CallGuard::begin(&self.state).map_err(PyRuntimeError::new_err)?;
        let (session, result) = py.detach(move || {
            let result = operation(&mut session);
            (session, result)
        });
        self.complete_call(guard, session, result, finishes)
    }

    fn complete_call<T>(
        &self,
        guard: CallGuard<'_, NativeSession>,
        session: NativeSession,
        result: calc_flow::Result<T>,
        finishes: bool,
    ) -> PyResult<T> {
        let failed = session.is_failed();
        let completion = match &result {
            Ok(_) if finishes => Completion::Finished,
            Err(error) if failed => Completion::Failed(error.to_string()),
            _ => Completion::Open,
        };
        let released = guard.complete(session, completion);
        drop(released);
        if failed {
            self.schemas.close();
        }
        result.map_err(|error| session_py_err(error, failed))
    }

    fn call(
        &self,
        py: Python<'_>,
        finishes: bool,
        operation: impl FnOnce(&mut calc_flow::StreamSession) -> NativeResult + Send,
    ) -> PyResult<Py<PyDict>> {
        let output = self.call_native(py, finishes, operation)?;
        self.outputs_to_python(py, &output)
    }

    fn outputs_to_python(
        &self,
        py: Python<'_>,
        output: &calc_flow::SessionOutput,
    ) -> PyResult<Py<PyDict>> {
        let outputs = PyDict::new(py);
        for (name, batches) in output.iter_batches() {
            let records = PyList::empty(py);
            for batch in batches {
                append_batch_to_python_cached(py, &self.schemas, name, batch, &records)?;
            }
            outputs.set_item(name, records)?;
        }
        Ok(outputs.unbind())
    }

    fn single_table_to_python(
        &self,
        py: Python<'_>,
        output_id: &str,
        output: &calc_flow::SessionOutput,
    ) -> PyResult<Option<Py<PyAny>>> {
        let batches = output.batches(output_id);
        if batches.is_empty() {
            return Ok(None);
        }
        let records = PyList::empty(py);
        for batch in batches {
            append_table_records(py, &self.schemas, output_id, batch, &records)?;
        }
        if records.is_empty() {
            return Ok(None);
        }
        let table = arrow_compat::table_from_batches(py)?.call1((records,))?;
        Ok(Some(table.unbind()))
    }
}

#[pymethods]
impl PyStreamSession {
    #[new]
    #[pyo3(signature = (plan, config, watermarks, *, checkpoints=None, restore=false))]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "PyO3 constructor extraction owns its PyRef boundary value"
    )]
    fn new(
        py: Python<'_>,
        plan: PyRef<'_, PyStreamExecutionPlan>,
        config: &Bound<'_, PyDict>,
        watermarks: &Bound<'_, PyDict>,
        checkpoints: Option<PyRef<'_, crate::continuous::PyManagedCheckpointRuntime>>,
        restore: bool,
    ) -> PyResult<Self> {
        let config = crate::continuous::runtime_config(config)?;
        let watermarks = session_watermarks(watermarks)?;
        let (plan, owner) = plan.take()?;
        let checkpoints = take_checkpoint_runtime(checkpoints, restore)?;
        let options = calc_flow::StreamSessionOptions {
            config: Some(config),
            watermarks,
            checkpoints,
            restore,
        };
        let session = py
            .detach(move || calc_flow::StreamSession::with_options(plan, options))
            .map_err(crate::error::to_py_err)?;
        let input_ids = session.input_ids().into_iter().map(str::to_owned).collect();
        let output_ids = session
            .output_ids()
            .into_iter()
            .map(str::to_owned)
            .collect();
        Ok(Self {
            state: Mutex::new(SessionState::Idle(Box::new(session))),
            input_ids,
            output_ids,
            owner: Mutex::new(Some(owner)),
            schemas: arrow_compat::OutputSchemaCache::default(),
        })
    }

    fn checkpoint(&self, py: Python<'_>) -> PyResult<u64> {
        let (guard, mut session) =
            CallGuard::begin(&self.state).map_err(PyRuntimeError::new_err)?;
        let (session, result) = py.detach(move || {
            let result = session.checkpoint();
            (session, result)
        });
        self.complete_call(guard, session, result, false)
            .map(calc_flow::Epoch::as_u64)
    }

    #[pyo3(signature = (input, batch, watermark_micros=None))]
    fn push(
        &self,
        py: Python<'_>,
        input: &str,
        batch: &Bound<'_, PyAny>,
        watermark_micros: Option<i64>,
    ) -> PyResult<Py<PyDict>> {
        let batch = input_batch(batch)?;
        let watermark = watermark_micros.map(calc_flow::EventTime::from_micros);
        self.call(py, false, move |session| {
            session.push(input, batch, watermark)
        })
    }

    #[pyo3(signature = (input, batch, output, watermark_micros=None, input_path=None))]
    fn _push_table(
        &self,
        py: Python<'_>,
        input: &str,
        batch: &Bound<'_, PyAny>,
        output: &str,
        watermark_micros: Option<i64>,
        input_path: Option<&str>,
    ) -> PyResult<Option<Py<PyAny>>> {
        let batch = table_input_batch(batch, input_path.unwrap_or("session.input"))?;
        let watermark = watermark_micros.map(calc_flow::EventTime::from_micros);
        let emitted = self.call_native(py, false, move |session| {
            session.push(input, batch, watermark)
        })?;
        self.single_table_to_python(py, output, &emitted)
    }

    fn _push_array(
        &self,
        py: Python<'_>,
        input: &str,
        values: &Bound<'_, PyAny>,
        output: &str,
        expected_dtype: &str,
        input_path: &str,
    ) -> PyResult<Py<crate::array::PyNativeArray>> {
        let batch = native_array_input_batch(values, expected_dtype, input_path)?;
        let emitted =
            self.call_native(py, false, move |session| session.push(input, batch, None))?;
        single_native_array_to_python(py, output, &emitted)
    }

    fn advance(&self, py: Python<'_>, input: &str, watermark_micros: i64) -> PyResult<Py<PyDict>> {
        let watermark = calc_flow::EventTime::from_micros(watermark_micros);
        self.call(py, false, move |session| session.advance(input, watermark))
    }

    fn _advance_table(
        &self,
        py: Python<'_>,
        input: &str,
        output: &str,
        watermark_micros: i64,
    ) -> PyResult<Option<Py<PyAny>>> {
        let watermark = calc_flow::EventTime::from_micros(watermark_micros);
        let emitted =
            self.call_native(py, false, move |session| session.advance(input, watermark))?;
        self.single_table_to_python(py, output, &emitted)
    }

    fn finish(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let emitted = self.call_native(py, true, calc_flow::StreamSession::finish)?;
        let result = self.outputs_to_python(py, &emitted);
        self.schemas.close();
        result
    }

    fn _finish_table(&self, py: Python<'_>, output: &str) -> PyResult<Option<Py<PyAny>>> {
        let emitted = self.call_native(py, true, calc_flow::StreamSession::finish)?;
        let result = self.single_table_to_python(py, output, &emitted);
        self.schemas.close();
        result
    }

    /// Closes without flushing; idempotent. A running call drops its session.
    fn close(&self) {
        let released = self.state.lock().close();
        drop(released);
        let owner = self.owner.lock().take();
        drop(owner);
        self.schemas.close();
    }

    #[getter]
    fn input_ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.input_ids)
    }

    #[getter]
    fn output_ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.output_ids)
    }

    fn __repr__(&self) -> String {
        let state = match &*self.state.lock() {
            SessionState::Idle(_) => "idle",
            SessionState::Busy => "busy",
            SessionState::Closed => "closed",
            SessionState::Failed(_) => "failed",
            SessionState::Finished => "finished",
        };
        format!("<calc_flow._native._StreamSession state={state}>")
    }

    #[allow(clippy::needless_pass_by_value)]
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(owner) = self.owner.lock().as_ref() {
            visit.call(owner)?;
        }
        self.schemas.traverse(&visit)
    }

    fn __clear__(&self) {
        let owner = self.owner.lock().take();
        drop(owner);
        self.schemas.clear();
    }
}

fn take_checkpoint_runtime(
    checkpoints: Option<PyRef<'_, crate::continuous::PyManagedCheckpointRuntime>>,
    restore: bool,
) -> PyResult<Option<calc_flow::ManagedCheckpointRuntime>> {
    let checkpoints = checkpoints.map(|runtime| runtime.take()).transpose()?;
    if restore && checkpoints.is_none() {
        return Err(PyValueError::new_err(
            "restore requires managed checkpoint storage",
        ));
    }
    Ok(checkpoints)
}

/// Lifecycle and Tokio-context errors raise `RuntimeError` and a rejected
/// input schema raises `ValueError`; the rest keep the ordinary error classes.
fn session_py_err(error: calc_flow::CalcFlowError, failed: bool) -> PyErr {
    match &error {
        calc_flow::CalcFlowError::InvalidArgument { field, message } if field == "session" => {
            PyRuntimeError::new_err(format!("StreamSession: {message}"))
        }
        // Validation compares the input batch before any operator runs.
        calc_flow::CalcFlowError::Compile { message } if !failed => {
            PyValueError::new_err(message.clone())
        }
        _ => crate::error::to_py_err(error),
    }
}

fn parse_expected_array_dtype(dtype: &str) -> PyResult<calc_flow::array::ArrayDType> {
    match dtype {
        "float32" => Ok(calc_flow::array::ArrayDType::Float32),
        "float64" => Ok(calc_flow::array::ArrayDType::Float64),
        _ => Err(PyValueError::new_err(format!(
            "unsupported native array dtype {dtype:?}"
        ))),
    }
}

fn validate_native_vector_descriptor(
    native: &calc_flow::array::NativeArray,
    expected_dtype: calc_flow::array::ArrayDType,
    path: &str,
) -> PyResult<()> {
    if native.dtype() != expected_dtype {
        return Err(PyValueError::new_err(format!(
            "{path}.dtype: native dtype differs from its declaration"
        )));
    }
    if native.shape().len() != 1 {
        return Err(PyValueError::new_err(format!(
            "{path}.shape: native rank differs from its declaration"
        )));
    }
    Ok(())
}

fn native_array_input_batch(
    values: &Bound<'_, PyAny>,
    expected_dtype: &str,
    path: &str,
) -> PyResult<calc_flow::Batch> {
    let expected = parse_expected_array_dtype(expected_dtype)?;
    if let Ok(native) = values.cast::<crate::array::PyNativeArray>() {
        let array = &native.get().inner;
        validate_native_vector_descriptor(array, expected, path)?;
        return calc_flow::Batch::external(
            Arc::new(array.clone()),
            calc_flow::BatchMetadata::default(),
        )
        .map_err(crate::error::to_py_err);
    }
    if let Ok(batch) = values.cast::<PyBatch>() {
        let inner = batch.get().clone_inner()?;
        if inner.kind() != calc_flow::BatchKind::Array {
            return Err(PyTypeError::new_err(format!(
                "{path}.backend: expected a native array payload"
            )));
        }
        let payload = inner.external_payload().map_err(|_| {
            PyTypeError::new_err(format!("{path}.backend: expected a native array payload"))
        })?;
        let Some(array) = payload
            .as_any()
            .downcast_ref::<calc_flow::array::NativeArray>()
        else {
            return Err(PyTypeError::new_err(format!(
                "{path}.backend: expected a native array payload"
            )));
        };
        validate_native_vector_descriptor(array, expected, path)?;
        return Ok(inner);
    }
    Err(PyTypeError::new_err(format!(
        "{path}.backend: expected NativeArray or native array Batch"
    )))
}

fn single_native_array_to_python(
    py: Python<'_>,
    output_id: &str,
    output: &calc_flow::SessionOutput,
) -> PyResult<Py<crate::array::PyNativeArray>> {
    let batches = output.batches(output_id);
    let [batch] = batches else {
        return Err(PyRuntimeError::new_err(format!(
            "session output {output_id:?} emitted {} batches instead of 1",
            batches.len()
        )));
    };
    let payload = batch.external_payload().map_err(|_| {
        PyTypeError::new_err(format!("session output {output_id:?} has no array payload"))
    })?;
    let native = payload
        .as_any()
        .downcast_ref::<calc_flow::array::NativeArray>()
        .ok_or_else(|| {
            PyTypeError::new_err(format!(
                "session output {output_id:?} has a non-native array payload"
            ))
        })?;
    Py::new(py, crate::array::PyNativeArray::from_inner(native.clone()))
}

fn table_input_batch(batch: &Bound<'_, PyAny>, path: &str) -> PyResult<calc_flow::Batch> {
    if let Ok(native) = batch.cast::<PyBatch>() {
        let inner = native.get().clone_inner()?;
        if inner.kind() != calc_flow::BatchKind::Table {
            return Err(PyTypeError::new_err(format!(
                "{path}: expected table input, got array Batch"
            )));
        }
        return Ok(inner);
    }
    if batch.cast::<crate::array::PyNativeArray>().is_ok() || is_numpy_array(batch) {
        return Err(PyTypeError::new_err(format!(
            "{path}: expected table input, got array Batch"
        )));
    }
    calc_flow::Batch::table(arrow_records(batch)?, calc_flow::BatchMetadata::default())
        .map_err(crate::error::to_py_err)
}

fn input_batch(batch: &Bound<'_, PyAny>) -> PyResult<calc_flow::Batch> {
    if let Ok(native) = batch.cast::<PyBatch>() {
        return native.get().clone_inner();
    }
    if let Ok(native) = batch.cast::<crate::array::PyNativeArray>() {
        return calc_flow::Batch::external(
            Arc::new(native.get().inner.clone()),
            calc_flow::BatchMetadata::default(),
        )
        .map_err(crate::error::to_py_err);
    }
    if is_numpy_array(batch) {
        let native = crate::array::numpy_snapshot(batch)?;
        return calc_flow::Batch::external(Arc::new(native), calc_flow::BatchMetadata::default())
            .map_err(crate::error::to_py_err);
    }
    calc_flow::Batch::table(arrow_records(batch)?, calc_flow::BatchMetadata::default())
        .map_err(crate::error::to_py_err)
}

fn is_numpy_array(batch: &Bound<'_, PyAny>) -> bool {
    batch.is_exact_instance_of::<numpy::PyUntypedArray>()
}

/// Imports a record batch or table through the Arrow C data/stream interface.
fn arrow_records(batch: &Bound<'_, PyAny>) -> PyResult<Vec<RecordBatch>> {
    let py = batch.py();
    if batch.hasattr(intern!(py, "__arrow_c_array__"))? {
        return Ok(vec![RecordBatch::from_pyarrow_bound(batch)?]);
    }
    if batch.hasattr(intern!(py, "__arrow_c_stream__"))? || !arrow_compat::supports_capsules(py)? {
        return table_records(batch);
    }
    Err(PyTypeError::new_err(
        "session input must be a Batch or implement the Arrow C data or stream interface",
    ))
}

/// A table's record batches; an empty table keeps its schema in one batch.
fn table_records(table: &Bound<'_, PyAny>) -> PyResult<Vec<RecordBatch>> {
    let (mut records, schema) = arrow_compat::import_table(table)?;
    if records.is_empty() {
        records.push(RecordBatch::new_empty(schema));
    }
    Ok(records)
}

#[cfg(test)]
fn append_batch_to_python(
    py: Python<'_>,
    name: &str,
    batch: &calc_flow::Batch,
    records: &Bound<'_, PyList>,
) -> PyResult<()> {
    append_batch_to_python_cached(
        py,
        &arrow_compat::OutputSchemaCache::default(),
        name,
        batch,
        records,
    )
}

fn append_batch_to_python_cached(
    py: Python<'_>,
    cache: &arrow_compat::OutputSchemaCache,
    name: &str,
    batch: &calc_flow::Batch,
    records: &Bound<'_, PyList>,
) -> PyResult<()> {
    if batch.kind() == calc_flow::BatchKind::Array {
        return append_array_to_python(py, name, batch, records);
    }
    append_table_records(py, cache, name, batch, records)
}

fn append_table_records(
    py: Python<'_>,
    cache: &arrow_compat::OutputSchemaCache,
    name: &str,
    batch: &calc_flow::Batch,
    records: &Bound<'_, PyList>,
) -> PyResult<()> {
    let table = batch.table_payload().map_err(|_| {
        PyTypeError::new_err(format!("session output {name:?} has no table payload"))
    })?;
    arrow_compat::append_record_batches(py, cache, name, table.batches(), records)
}

fn append_array_to_python(
    py: Python<'_>,
    name: &str,
    batch: &calc_flow::Batch,
    records: &Bound<'_, PyList>,
) -> PyResult<()> {
    let payload = batch.external_payload().map_err(|_| {
        PyTypeError::new_err(format!("session output {name:?} has no array payload"))
    })?;
    if let Some(native) = payload
        .as_any()
        .downcast_ref::<calc_flow::array::NativeArray>()
    {
        records.append(
            Py::new(py, crate::array::PyNativeArray::from_inner(native.clone()))?.into_any(),
        )?;
        return Ok(());
    }
    let payload = payload
        .as_any()
        .downcast_ref::<crate::batch::PythonPayload>()
        .ok_or_else(|| {
            PyTypeError::new_err(format!(
                "session output {name:?} has an unknown array payload"
            ))
        })?;
    records.append(payload.object.clone_ref(py))
}

fn session_watermarks(
    watermarks: &Bound<'_, PyDict>,
) -> PyResult<BTreeMap<String, calc_flow::SessionWatermark>> {
    watermarks
        .iter()
        .map(|(name, policy)| {
            let name: String = name.extract()?;
            let policy = policy.cast_into::<PyDict>().map_err(|_| {
                PyTypeError::new_err(format!("session watermark {name:?} must be a dict"))
            })?;
            Ok((name, session_watermark(&policy)?))
        })
        .collect()
}

fn session_watermark(policy: &Bound<'_, PyDict>) -> PyResult<calc_flow::SessionWatermark> {
    let kind: String = policy_item(policy, "kind")?.extract()?;
    match kind.as_str() {
        "explicit" => Ok(calc_flow::SessionWatermark::Explicit),
        "disabled" => Ok(calc_flow::SessionWatermark::Disabled),
        "ordered" => ordered_watermark(policy),
        "bounded_out_of_orderness" => bounded_watermark(policy),
        other => Err(PyValueError::new_err(format!(
            "unsupported session watermark kind {other:?}"
        ))),
    }
}

fn ordered_watermark(policy: &Bound<'_, PyDict>) -> PyResult<calc_flow::SessionWatermark> {
    Ok(calc_flow::SessionWatermark::Ordered {
        event_time_column: policy_item(policy, "event_time_column")?.extract()?,
    })
}

fn bounded_watermark(policy: &Bound<'_, PyDict>) -> PyResult<calc_flow::SessionWatermark> {
    Ok(calc_flow::SessionWatermark::BoundedOutOfOrderness {
        event_time_column: policy_item(policy, "event_time_column")?.extract()?,
        max_out_of_orderness: Duration::from_micros(
            policy_item(policy, "max_out_of_orderness_micros")?.extract()?,
        ),
    })
}

fn policy_item<'py>(policy: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    policy
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("session watermark requires {key:?}")))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyStreamSession>()
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use parking_lot::Mutex;

    use super::{CallGuard, Completion, SessionState};

    fn idle() -> SessionState<&'static str> {
        SessionState::Idle("session")
    }

    #[test]
    fn table_outputs_keep_dictionary_metadata_and_zero_column_row_counts() {
        use arrow_pyarrow::FromPyArrow;
        use datafusion::arrow::record_batch::RecordBatch;
        use pyo3::{
            Python,
            prelude::*,
            types::{PyDict, PyList},
        };

        Python::initialize();
        Python::attach(|py| {
            let locals = PyDict::new(py);
            let setup = cr#"import gc, weakref, pyarrow as pa
indices = pa.array([0, None, 1], type=pa.int8())
dictionary = pa.DictionaryArray.from_arrays(indices, ["a", "b"])
field = pa.field("label", dictionary.type, nullable=True, metadata={b"unit": b"code"})
sequence = pa.field("id", pa.int64(), nullable=False)
schema = pa.schema([field, sequence], metadata={b"owner": b"session"})
rich = pa.RecordBatch.from_arrays([dictionary, pa.array([0, 1, 2])], schema=schema)
original = weakref.ref(rich)
empty_schema = rich.select([]).schema
ordered = pa.DictionaryArray.from_arrays(indices, dictionary.dictionary, ordered=True)
ordered_schema = pa.schema([field.with_type(ordered.type), sequence], metadata=schema.metadata)
pair = [rich, pa.RecordBatch.from_arrays([ordered, rich.column(1)], schema=ordered_schema)]
inputs = [rich, rich.slice(1, 0), rich.select([]), rich.slice(0, 0).select([])]
addresses = [buf.address for buf in dictionary.buffers() if buf is not None]
value_buffers = [b.address for b in dictionary.dictionary.buffers() if b is not None]
"#;
            py.run(setup, Some(&locals), None).unwrap();
            let records = PyList::empty(py);
            let inputs = locals.get_item("inputs").unwrap().unwrap();
            for value in inputs.try_iter().unwrap() {
                let batch = super::input_batch(&value.unwrap()).unwrap();
                super::append_batch_to_python(py, "out", &batch, &records).unwrap();
            }
            drop(inputs);
            let pair = locals
                .get_item("pair")
                .unwrap()
                .unwrap()
                .try_iter()
                .unwrap()
                .map(|value| RecordBatch::from_pyarrow_bound(&value.unwrap()).unwrap())
                .collect();
            let batch = calc_flow::Batch::table(pair, calc_flow::BatchMetadata::default()).unwrap();
            super::append_batch_to_python(py, "out", &batch, &records).unwrap();
            drop(batch);
            locals.set_item("outputs", records).unwrap();
            let check = cr#"del inputs, pair, ordered, rich, dictionary, indices
gc.collect()
assert original() is None, "source RecordBatch still has an owner"
normal, empty, zero_columns, zero_rows, first, second = outputs
assert [row.schema.field(0).type.ordered for row in (first, second)] == [False, True]
assert normal.schema.equals(schema, check_metadata=True)
assert normal.column(0).to_pylist() == ["a", None, "b"]
assert [b.address for b in normal.column(0).buffers() if b is not None] == addresses
assert [b.address for b in normal.column(0).dictionary.buffers() if b is not None] == value_buffers
assert empty.num_rows == 0 and empty.schema.equals(schema, check_metadata=True)
assert zero_columns.num_columns == 0 and zero_columns.num_rows == 3
assert zero_rows.num_columns == 0 and zero_rows.num_rows == 0
assert zero_columns.schema.equals(empty_schema, check_metadata=True)
assert zero_rows.schema.equals(empty_schema, check_metadata=True)
"#;
            py.run(check, Some(&locals), None).unwrap();
        });
    }

    #[test]
    fn test_call_moves_idle_to_busy_and_back() {
        let mut state = idle();
        assert_eq!(state.begin(), Ok("session"));
        assert!(matches!(state, SessionState::Busy));
        assert_eq!(state.complete("session", Completion::Open), None);
        assert!(matches!(state, SessionState::Idle("session")));
    }

    #[test]
    fn test_busy_rejects_concurrent_calls() {
        let mut state = idle();
        state.begin().unwrap();
        assert_eq!(
            state.begin(),
            Err("StreamSession is busy: another call is running".into())
        );
        assert!(matches!(state, SessionState::Busy));
    }

    #[test]
    fn test_finish_and_failure_are_terminal() {
        let mut state = idle();
        state.begin().unwrap();
        assert_eq!(
            state.complete("session", Completion::Finished),
            Some("session")
        );
        assert_eq!(state.begin(), Err("StreamSession is finished".into()));

        let mut state = idle();
        state.begin().unwrap();
        assert_eq!(
            state.complete("session", Completion::Failed("node rolling failed".into())),
            Some("session")
        );
        assert_eq!(
            state.begin(),
            Err("StreamSession failed earlier (node rolling failed); create a new session".into())
        );
    }

    #[test]
    fn test_close_during_busy_drops_the_session_on_completion() {
        let mut state = idle();
        state.begin().unwrap();
        assert_eq!(state.close(), None);
        assert!(matches!(state, SessionState::Closed));
        assert_eq!(state.complete("session", Completion::Open), Some("session"));
        assert!(matches!(state, SessionState::Closed));
        assert_eq!(state.begin(), Err("StreamSession is closed".into()));
    }

    #[test]
    fn test_close_is_idempotent_from_every_state() {
        let mut state = idle();
        assert_eq!(state.close(), Some("session"));
        assert_eq!(state.close(), None);
        assert!(matches!(state, SessionState::Closed));
        for mut state in [
            SessionState::<&str>::Finished,
            SessionState::Failed("error".into()),
        ] {
            assert_eq!(state.close(), None);
            assert!(matches!(state, SessionState::Closed));
        }
    }

    #[test]
    fn test_panic_during_call_stores_failed_instead_of_busy() {
        let state = Mutex::new(idle());
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let (_guard, _session) = CallGuard::begin(&state).unwrap();
            panic!("export failed");
        }));
        assert!(unwound.is_err());
        assert_eq!(
            state.lock().begin(),
            Err(
                "StreamSession failed earlier (a session call panicked); create a new session"
                    .into()
            )
        );
    }

    #[test]
    fn test_completed_or_closed_call_guard_keeps_its_state() {
        let state = Mutex::new(idle());
        let (guard, session) = CallGuard::begin(&state).unwrap();
        assert_eq!(guard.complete(session, Completion::Open), None);
        assert!(matches!(*state.lock(), SessionState::Idle("session")));

        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let (_guard, _session) = CallGuard::begin(&state).unwrap();
            assert_eq!(state.lock().close(), None);
            panic!("export failed after close");
        }));
        assert!(unwound.is_err());
        assert!(matches!(*state.lock(), SessionState::Closed));
    }
}
