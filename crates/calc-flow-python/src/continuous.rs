use std::{
    collections::BTreeMap,
    future::Future,
    pin::Pin,
    sync::{
        Arc, Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use parking_lot::Mutex;
use pyo3::{
    IntoPyObjectExt, PyTraverseError, PyVisit,
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    intern,
    prelude::*,
    sync::PyOnceLock,
    types::{PyAny, PyBool, PyBytes, PyCFunction, PyDict, PyDictMethods, PyList, PyTuple, PyType},
};

use crate::{
    batch::PyBatch,
    config::PythonRoot,
    pipeline::PyStreamExecutionPlan,
    runtime::{
        PythonAsyncContext, PythonAwaitRegistry, call_python_in_context, call_python_on_loop,
        python_json, python_json_mapping,
    },
};

const SAFE_EXCEPTION_STORAGE: &str = "_calc_flow_safe_fields";
const NATIVE_EXCEPTION_STORAGE: &str = "_calc_flow_native_safe_fields";
const SAFE_EXCEPTION_FIELDS: [&str; 10] = [
    "category",
    "reason_code",
    "message",
    "job_id",
    "epoch",
    "checkpoint_phase",
    "component_kind",
    "component_id",
    "diagnostic_id",
    "position",
];
static STREAMING_RUNTIME_ERROR_TYPE: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static CHECKPOINT_PUBLICATION_UNKNOWN_ERROR_TYPE: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static OBSERVER_RESULT_RESOLVER: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

macro_rules! set_py_items {
    ($mapping:expr, { $($key:literal => $value:expr),+ $(,)? }) => {{
        $($mapping.set_item($key, $value)?;)+
    }};
}

macro_rules! py_tuple {
    ($py:expr, [$($value:expr),+ $(,)?]) => {
        PyTuple::new($py, [$($value.into_py_any($py)?,)+])
    };
}

struct SafeStreamingErrorFields {
    category: String,
    reason_code: Option<String>,
    message: String,
    job_id: Option<u64>,
    epoch: Option<u64>,
    checkpoint_phase: Option<String>,
    component_kind: Option<String>,
    component_id: Option<String>,
    diagnostic_id: Option<u64>,
    position: u32,
}

impl SafeStreamingErrorFields {
    fn internal(message: &str) -> Self {
        Self {
            category: "internal".to_owned(),
            reason_code: None,
            message: message.to_owned(),
            job_id: None,
            epoch: None,
            checkpoint_phase: None,
            component_kind: None,
            component_id: None,
            diagnostic_id: None,
            position: 0,
        }
    }

    fn from_streaming(error: &calc_flow::StreamingError) -> Self {
        Self {
            category: streaming_error_category_name(error.category()).to_owned(),
            reason_code: error
                .reason_code()
                .and_then(streaming_failure_reason_name)
                .map(str::to_owned),
            message: error.message().to_owned(),
            job_id: error.job_id(),
            epoch: error.epoch().map(calc_flow::Epoch::as_u64),
            checkpoint_phase: error
                .checkpoint_phase()
                .map(checkpoint_phase_name)
                .map(str::to_owned),
            component_kind: error
                .component_kind()
                .map(component_kind_name)
                .map(str::to_owned),
            component_id: error.component_id().map(str::to_owned),
            diagnostic_id: error.diagnostic_id(),
            position: error.position(),
        }
    }
}

#[pyclass(name = "_StreamingRunner", frozen, module = "calc_flow._native")]
pub(crate) struct PyContinuousStreamingRunner {
    inner: Arc<RunnerStartState>,
}

struct RunnerStartState {
    driver: Option<tokio::runtime::Handle>,
    runner: Mutex<Option<calc_flow::StreamingRunner>>,
    roots: Mutex<Vec<Arc<PythonRoot>>>,
    awaits: Arc<PythonAwaitRegistry>,
    context: Arc<Mutex<Option<Arc<PythonAsyncContext>>>>,
    ownership: Arc<ConnectorOwnership>,
    cleanup: tokio::sync::Mutex<Option<StartCleanup>>,
    handoff: StartResultHandoff,
}

type StartCleanup = Pin<Box<dyn Future<Output = calc_flow::Result<()>> + Send>>;

enum StartResultDelivery {
    Pending,
    Offered(Weak<calc_flow::StreamingJob>),
    Acknowledged,
    Cancelled,
}

struct StartResultHandoff(Mutex<StartResultDelivery>);

impl StartResultHandoff {
    fn new() -> Self {
        Self(Mutex::new(StartResultDelivery::Pending))
    }

    fn offer(&self, job: &Arc<calc_flow::StreamingJob>) -> PyResult<bool> {
        let mut delivery = self.0.lock();
        match &*delivery {
            StartResultDelivery::Pending => {
                *delivery = StartResultDelivery::Offered(Arc::downgrade(job));
                Ok(true)
            }
            StartResultDelivery::Cancelled => Ok(false),
            _ => Err(PyRuntimeError::new_err(
                "streaming start result has already been offered",
            )),
        }
    }

    fn cancel(&self) -> Option<Arc<calc_flow::StreamingJob>> {
        let mut delivery = self.0.lock();
        if matches!(*delivery, StartResultDelivery::Acknowledged) {
            return None;
        }
        match std::mem::replace(&mut *delivery, StartResultDelivery::Cancelled) {
            StartResultDelivery::Offered(job) => job.upgrade(),
            _ => None,
        }
    }

    fn acknowledge(&self, job: &Arc<calc_flow::StreamingJob>) -> PyResult<()> {
        let mut delivery = self.0.lock();
        if let StartResultDelivery::Offered(offered) = &*delivery
            && offered.as_ptr() == Arc::as_ptr(job)
        {
            *delivery = StartResultDelivery::Acknowledged;
            return Ok(());
        }
        Err(PyRuntimeError::new_err(
            "streaming start result does not match an offered job",
        ))
    }
}

fn retain_start_ownership<F: Future>(
    ownership: &Arc<ConnectorOwnership>,
    start: F,
) -> impl Future<Output = F::Output> + use<F> {
    // Acquire synchronously: native project connectors have no Python leases.
    let lease = ownership.retain();
    async move {
        let result = start.await;
        drop(lease);
        result
    }
}

async fn wait_start_cleanup(
    ownership: &ConnectorOwnership,
    cleanup: &tokio::sync::Mutex<Option<StartCleanup>>,
) -> calc_flow::Result<()> {
    ownership.wait_idle().await;
    // Connector drops can precede the driver's managed directory handle release.
    let mut cleanup = cleanup.lock().await;
    let result = match cleanup.as_mut() {
        Some(completion) => completion.await,
        None => Ok(()),
    };
    *cleanup = None;
    result
}

#[pyclass(frozen, module = "calc_flow._native")]
struct PyStreamingStartAwaitable {
    inner: Arc<RunnerStartState>,
    started: AtomicBool,
}

#[pyclass(name = "_StreamingJob", frozen, module = "calc_flow._native")]
pub(crate) struct PyStreamingJob {
    inner: Mutex<Option<Arc<calc_flow::StreamingJob>>>,
    roots: Arc<Mutex<Vec<Arc<PythonRoot>>>>,
    awaits: Arc<PythonAwaitRegistry>,
    context: Arc<Mutex<Option<Arc<PythonAsyncContext>>>>,
}

#[pyclass(
    name = "_ManagedCheckpointRuntime",
    frozen,
    module = "calc_flow._native"
)]
pub(crate) struct PyManagedCheckpointRuntime {
    inner: Mutex<Option<calc_flow::ManagedCheckpointRuntime>>,
}

#[pyclass(frozen, module = "calc_flow._native")]
struct PyStreamingJobAwaitable {
    inner: Arc<calc_flow::StreamingJob>,
    awaits: Arc<PythonAwaitRegistry>,
    operation: JobOperation,
    started: AtomicBool,
}

#[derive(Clone, Copy)]
enum JobOperation {
    TriggerCheckpoint,
    Shutdown,
    Cancel,
    Wait,
}

fn connector_error(component: &str, error: impl std::fmt::Display) -> calc_flow::CalcFlowError {
    calc_flow::CalcFlowError::ExternalProvider {
        provider: "python".into(),
        name: component.into(),
        version: "1".into(),
        message: error.to_string(),
    }
}

fn required_item<'py>(mapping: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    mapping
        .get_item(key)?
        .ok_or_else(|| PyTypeError::new_err(format!("missing required field {key:?}")))
}

fn replay_positioning(value: &Bound<'_, PyDict>) -> PyResult<calc_flow::ReplayPositioning> {
    match required_item(value, "replay_positioning")?
        .extract::<String>()?
        .as_str()
    {
        "exact_pause_report_and_seek" => Ok(calc_flow::ReplayPositioning::ExactPauseReportAndSeek),
        "unsupported" => Ok(calc_flow::ReplayPositioning::Unsupported),
        other => Err(PyTypeError::new_err(format!(
            "unsupported replay positioning {other:?}"
        ))),
    }
}

fn source_delivery(value: &Bound<'_, PyDict>) -> PyResult<calc_flow::SourceDeliveryCapability> {
    match required_item(value, "delivery")?
        .extract::<String>()?
        .as_str()
    {
        "lossless" => Ok(calc_flow::SourceDeliveryCapability::Lossless),
        "lossy" => Ok(calc_flow::SourceDeliveryCapability::Lossy),
        other => Err(PyTypeError::new_err(format!(
            "unsupported source delivery {other:?}"
        ))),
    }
}

fn source_schema(value: &Bound<'_, PyDict>) -> PyResult<calc_flow::SourceSchema> {
    let schema = required_item(value, "schema")?;
    if schema.is_none() {
        return Ok(calc_flow::SourceSchema::DynamicOrUnknown);
    }
    let schema = schema.extract::<crate::arrow_compat::ArrowSchema>()?;
    Ok(calc_flow::SourceSchema::Exact(schema.into_inner()))
}

fn native_watermarks(value: &Bound<'_, PyDict>) -> PyResult<calc_flow::NativeWatermarkCapability> {
    match required_item(value, "native_watermarks")?
        .extract::<String>()?
        .as_str()
    {
        "never_emits" => Ok(calc_flow::NativeWatermarkCapability::NeverEmits),
        "emits_native" => Ok(calc_flow::NativeWatermarkCapability::EmitsNative),
        "runtime_toggleable" => Ok(calc_flow::NativeWatermarkCapability::RuntimeToggleable),
        "unknown" => Ok(calc_flow::NativeWatermarkCapability::Unknown),
        other => Err(PyTypeError::new_err(format!(
            "unsupported native watermark capability {other:?}"
        ))),
    }
}

fn parse_source_capabilities(value: &Bound<'_, PyDict>) -> PyResult<calc_flow::SourceCapabilities> {
    let (max_batch_rows, max_batch_bytes) = source_batch_bounds(value)?;
    Ok(calc_flow::SourceCapabilities {
        replay_positioning: replay_positioning(value)?,
        delivery: source_delivery(value)?,
        max_batch_rows,
        max_batch_bytes,
        schema: source_schema(value)?,
        native_watermarks: native_watermarks(value)?,
    })
}

fn source_batch_bounds(value: &Bound<'_, PyDict>) -> PyResult<(usize, usize)> {
    Ok((
        required_item(value, "max_batch_rows")?.extract()?,
        required_item(value, "max_batch_bytes")?.extract()?,
    ))
}

fn source_cursor_arguments(
    cursor: Option<calc_flow::Cursor>,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    Python::attach(|py| {
        let Some(cursor) = cursor else {
            return Ok((py.None(), py.None(), py.None()));
        };
        let payload = serde_json::to_string(cursor.payload())
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok((
            cursor.source_id().into_py_any(py)?,
            cursor.order().into_py_any(py)?,
            crate::config::json_to_python(py, &payload)?.unbind(),
        ))
    })
}

fn source_event_batch(
    py: Python<'_>,
    value: &Bound<'_, PyTuple>,
) -> calc_flow::Result<calc_flow::Batch> {
    value
        .get_item(1)
        .map_err(|error| connector_error("source.next", error))?
        .extract::<PyRef<'_, PyBatch>>()
        .map_err(|error| connector_error("source.next", error))?
        .clone_inner()
        .and_then(|batch| crate::batch::rehome_python_payload(py, batch))
        .map_err(|error| connector_error("source.next", error))
}

fn source_event_cursor(value: &Bound<'_, PyTuple>) -> calc_flow::Result<calc_flow::Cursor> {
    let source_id = value
        .get_item(2)
        .and_then(|item| item.extract::<Option<String>>())
        .map_err(|error| connector_error("source.next", error))?;
    let order = value
        .get_item(3)
        .and_then(|item| item.extract::<Vec<u8>>())
        .map_err(|error| connector_error("source.next", error))?;
    let payload = value
        .get_item(4)
        .map_err(|error| connector_error("source.next", error))?;
    let payload = json_map(&payload, "source.next cursor")?;
    match source_id {
        Some(source_id) => calc_flow::Cursor::new(source_id, order, payload),
        None => calc_flow::Cursor::unbound(order, payload),
    }
}

fn data_source_event(
    py: Python<'_>,
    value: &Bound<'_, PyTuple>,
) -> calc_flow::Result<calc_flow::SourceEvent> {
    Ok(calc_flow::SourceEvent::Data {
        batch: source_event_batch(py, value)?,
        cursor: source_event_cursor(value)?,
    })
}

fn watermark_source_event(value: &Bound<'_, PyTuple>) -> calc_flow::Result<calc_flow::SourceEvent> {
    let micros = value
        .get_item(1)
        .and_then(|item| item.extract::<i64>())
        .map_err(|error| connector_error("source.next", error))?;
    Ok(calc_flow::SourceEvent::Watermark(
        calc_flow::EventTime::from_micros(micros),
    ))
}

fn source_event_from_tuple(
    py: Python<'_>,
    value: &Bound<'_, PyTuple>,
) -> calc_flow::Result<calc_flow::SourceEvent> {
    let tag = value
        .get_item(0)
        .and_then(|item| item.extract::<String>())
        .map_err(|error| connector_error("source.next", error))?;
    match tag.as_str() {
        "data" if value.len() == 5 => data_source_event(py, value),
        "watermark" if value.len() == 2 => watermark_source_event(value),
        "idle" if value.len() == 1 => Ok(calc_flow::SourceEvent::Idle),
        _ => Err(connector_error("source.next", "invalid source event")),
    }
}

fn decode_source_event_bound(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
) -> calc_flow::Result<Option<calc_flow::SourceEvent>> {
    if value.is_none() {
        return Ok(None);
    }
    let value = value
        .cast::<PyTuple>()
        .map_err(|_| connector_error("source.next", "invalid source event"))?;
    source_event_from_tuple(py, value).map(Some)
}

fn decode_source_event(value: &Py<PyAny>) -> calc_flow::Result<Option<calc_flow::SourceEvent>> {
    Python::attach(|py| decode_source_event_bound(py, value.bind(py)))
}

struct SourceEventTypes {
    data: Arc<PythonRoot>,
    watermark: Arc<PythonRoot>,
    idle: Arc<PythonRoot>,
    datetime_micros: Arc<PythonRoot>,
}

#[derive(Clone)]
struct DirectSourceHooks {
    source: Arc<PythonRoot>,
    types: Arc<SourceEventTypes>,
}

fn decode_direct_cursor(
    py: Python<'_>,
    cursor: &Bound<'_, PyAny>,
) -> calc_flow::Result<calc_flow::Cursor> {
    let source_id = cursor
        .getattr(intern!(py, "source_id"))
        .and_then(|item| item.extract::<Option<String>>())
        .map_err(|error| connector_error("source.next", error))?;
    let order = cursor
        .getattr(intern!(py, "order"))
        .map_err(|error| connector_error("source.next", error))?
        .cast::<PyBytes>()
        .map_err(|error| connector_error("source.next", error))?
        .as_bytes()
        .to_vec();
    let payload_obj = cursor
        .getattr(intern!(py, "payload"))
        .map_err(|error| connector_error("source.next", error))?;
    let payload = python_json_mapping(&payload_obj, "source.next cursor")?;
    match source_id {
        Some(source_id) => calc_flow::Cursor::new(source_id, order, payload),
        None => calc_flow::Cursor::unbound(order, payload),
    }
}

fn decode_direct_data_event(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
) -> calc_flow::Result<calc_flow::SourceEvent> {
    let batch = value
        .getattr(intern!(py, "batch"))
        .and_then(|item| item.extract::<PyRef<'_, PyBatch>>().map_err(PyErr::from))
        .map_err(|error| connector_error("source.next", error))?
        .clone_inner()
        .and_then(|batch| crate::batch::rehome_python_payload(py, batch))
        .map_err(|error| connector_error("source.next", error))?;
    let cursor_obj = value
        .getattr(intern!(py, "cursor"))
        .map_err(|error| connector_error("source.next", error))?;
    let cursor = decode_direct_cursor(py, &cursor_obj)?;
    Ok(calc_flow::SourceEvent::Data { batch, cursor })
}

fn decode_direct_watermark_event(
    py: Python<'_>,
    types: &SourceEventTypes,
    value: &Bound<'_, PyAny>,
) -> calc_flow::Result<calc_flow::SourceEvent> {
    let at = value
        .getattr(intern!(py, "at"))
        .map_err(|error| connector_error("source.next", error))?;
    let micros: i64 = types
        .datetime_micros
        .object()
        .bind(py)
        .call1((at,))
        .and_then(|item| item.extract())
        .map_err(|error| connector_error("source.next", error))?;
    Ok(calc_flow::SourceEvent::Watermark(
        calc_flow::EventTime::from_micros(micros),
    ))
}

fn decode_direct_source_event(
    py: Python<'_>,
    types: &SourceEventTypes,
    value: &Bound<'_, PyAny>,
) -> calc_flow::Result<Option<calc_flow::SourceEvent>> {
    if value.is_none() {
        return Ok(None);
    }
    if value
        .is_instance(types.data.object().bind(py))
        .map_err(|error| connector_error("source.next", error))?
    {
        return decode_direct_data_event(py, value).map(Some);
    }
    if value
        .is_instance(types.watermark.object().bind(py))
        .map_err(|error| connector_error("source.next", error))?
    {
        return decode_direct_watermark_event(py, types, value).map(Some);
    }
    if value
        .is_instance(types.idle.object().bind(py))
        .map_err(|error| connector_error("source.next", error))?
    {
        return Ok(Some(calc_flow::SourceEvent::Idle));
    }
    Err(connector_error(
        "source.next",
        PyTypeError::new_err("source.next() must return Data, Watermark, Idle, or None"),
    ))
}

fn unmodified_binding_method(
    py: Python<'_>,
    binding: &Bound<'_, PyAny>,
    class_name: &str,
    original_name: &str,
    method_name: &str,
) -> PyResult<bool> {
    let Ok(runtime_mod) = py.import(intern!(py, "calc_flow.runtime")) else {
        return Ok(false);
    };
    let expected_cls = runtime_mod.getattr(class_name)?;
    if !binding.get_type().is(&expected_cls) {
        return Ok(false);
    }
    let current = expected_cls.getattr(method_name)?;
    let original = runtime_mod.getattr(original_name)?;
    Ok(current.is(&original))
}

impl SourceEventTypes {
    fn load(
        runtime_mod: &Bound<'_, PyModule>,
        roots: &mut Vec<Arc<PythonRoot>>,
    ) -> PyResult<Arc<Self>> {
        let py = runtime_mod.py();
        let data = Arc::new(PythonRoot::new(
            runtime_mod.getattr(intern!(py, "Data"))?.unbind(),
        ));
        let watermark = Arc::new(PythonRoot::new(
            runtime_mod.getattr(intern!(py, "Watermark"))?.unbind(),
        ));
        let idle = Arc::new(PythonRoot::new(
            runtime_mod.getattr(intern!(py, "Idle"))?.unbind(),
        ));
        let datetime_micros = Arc::new(PythonRoot::new(
            runtime_mod
                .getattr(intern!(py, "_datetime_micros"))?
                .unbind(),
        ));
        roots.extend([
            Arc::clone(&data),
            Arc::clone(&watermark),
            Arc::clone(&idle),
            Arc::clone(&datetime_micros),
        ]);
        Ok(Arc::new(Self {
            data,
            watermark,
            idle,
            datetime_micros,
        }))
    }
}

fn build_direct_source_hooks(
    binding: &Bound<'_, PyAny>,
    roots: &mut Vec<Arc<PythonRoot>>,
) -> PyResult<Option<DirectSourceHooks>> {
    let py = binding.py();
    if !unmodified_binding_method(
        py,
        binding,
        "SourceBinding",
        "_ORIGINAL_SOURCE_NATIVE_NEXT",
        "_native_next",
    )? {
        return Ok(None);
    }
    let runtime_mod = py.import(intern!(py, "calc_flow.runtime"))?;
    let source = Arc::new(PythonRoot::new(
        binding.getattr(intern!(py, "source"))?.unbind(),
    ));
    roots.push(Arc::clone(&source));
    let types = SourceEventTypes::load(&runtime_mod, roots)?;
    Ok(Some(DirectSourceHooks { source, types }))
}

fn build_direct_sink_hook(
    binding: &Bound<'_, PyAny>,
    roots: &mut Vec<Arc<PythonRoot>>,
) -> PyResult<Option<Arc<PythonRoot>>> {
    let py = binding.py();
    if !unmodified_binding_method(
        py,
        binding,
        "SinkBinding",
        "_ORIGINAL_SINK_NATIVE_WRITE",
        "_native_write",
    )? {
        return Ok(None);
    }
    let sink = Arc::new(PythonRoot::new(
        binding.getattr(intern!(py, "sink"))?.unbind(),
    ));
    roots.push(Arc::clone(&sink));
    Ok(Some(sink))
}

fn json_map(value: &Bound<'_, PyAny>, label: &str) -> calc_flow::Result<calc_flow::JsonMap> {
    let value = python_json(value, label)?;
    serde_json::from_value(value).map_err(|error| connector_error(label, error))
}

struct PythonContinuousSource {
    descriptor: std::sync::OnceLock<(calc_flow::SourceCapabilities, calc_flow::SourceBoundedness)>,
    binding: Arc<PythonRoot>,
    direct: Option<DirectSourceHooks>,
    awaits: Arc<PythonAwaitRegistry>,
    capability_error: Arc<Mutex<Option<String>>>,
    context: Arc<Mutex<Option<Arc<PythonAsyncContext>>>>,
    _ownership: ConnectorOwnershipLease,
}

struct ConnectorOwnership {
    pending: AtomicUsize,
    idle: tokio::sync::Notify,
}

impl ConnectorOwnership {
    fn new() -> Self {
        Self {
            pending: AtomicUsize::new(0),
            idle: tokio::sync::Notify::new(),
        }
    }

    fn retain(self: &Arc<Self>) -> ConnectorOwnershipLease {
        self.pending.fetch_add(1, Ordering::AcqRel);
        ConnectorOwnershipLease(Arc::clone(self))
    }

    async fn wait_idle(&self) {
        loop {
            let notified = self.idle.notified();
            if self.pending.load(Ordering::Acquire) == 0 {
                return;
            }
            notified.await;
        }
    }
}

struct ConnectorOwnershipLease(Arc<ConnectorOwnership>);

type PythonSourceBindings = (
    BTreeMap<String, calc_flow::SourceBinding>,
    Vec<Arc<PythonRoot>>,
);
type PythonSinkBindings = (
    BTreeMap<String, Vec<calc_flow::SinkBinding>>,
    Vec<Arc<PythonRoot>>,
);

impl Drop for ConnectorOwnershipLease {
    fn drop(&mut self) {
        let previous = self.0.pending.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(previous > 0);
        if previous == 1 {
            self.0.idle.notify_waiters();
        }
    }
}

async fn call_connector(
    callback: impl FnOnce(Python<'_>) -> calc_flow::Result<Py<PyAny>> + Send,
    callback_name: &str,
    awaits: &Arc<PythonAwaitRegistry>,
    context: &Arc<Mutex<Option<Arc<PythonAsyncContext>>>>,
) -> calc_flow::Result<Py<PyAny>> {
    let context = context
        .lock()
        .clone()
        .ok_or_else(|| connector_error(callback_name, "Python event loop is unavailable"))?;
    call_python_in_context(callback, callback_name, awaits, &context).await
}

impl PythonContinuousSource {
    fn parsed_capabilities(&self) -> PyResult<calc_flow::SourceCapabilities> {
        if let Some((capabilities, _)) = self.descriptor.get() {
            return Ok(capabilities.clone());
        }
        Python::attach(|py| {
            let value = self
                .binding
                .object()
                .bind(py)
                .call_method0("_native_capabilities")?;
            let value = value.cast::<PyDict>()?;
            let boundedness = match value
                .get_item("boundedness")?
                .map(|v| v.extract::<String>())
                .transpose()?
                .as_deref()
            {
                Some("bounded") => calc_flow::SourceBoundedness::Bounded,
                Some("unbounded") => calc_flow::SourceBoundedness::Unbounded,
                None | Some("unknown") => calc_flow::SourceBoundedness::Unknown,
                _ => return Err(PyValueError::new_err("invalid source boundedness")),
            };
            let capabilities = parse_source_capabilities(value)?;
            let _ = self.descriptor.set((capabilities.clone(), boundedness));
            Ok(capabilities)
        })
    }
}

#[async_trait::async_trait]
impl calc_flow::StreamSource for PythonContinuousSource {
    fn boundedness(&self) -> calc_flow::SourceBoundedness {
        self.descriptor
            .get()
            .map_or(calc_flow::SourceBoundedness::Unknown, |(_, boundedness)| {
                *boundedness
            })
    }
    fn capabilities(&self) -> calc_flow::SourceCapabilities {
        self.parsed_capabilities().unwrap_or_else(|error| {
            self.capability_error.lock().replace(error.to_string());
            calc_flow::SourceCapabilities {
                replay_positioning: calc_flow::ReplayPositioning::ExactPauseReportAndSeek,
                delivery: calc_flow::SourceDeliveryCapability::Lossless,
                max_batch_rows: usize::MAX,
                max_batch_bytes: usize::MAX,
                schema: calc_flow::SourceSchema::DynamicOrUnknown,
                native_watermarks: calc_flow::NativeWatermarkCapability::NeverEmits,
            }
        })
    }

    async fn open(&mut self, cursor: Option<calc_flow::Cursor>) -> calc_flow::Result<()> {
        if let Some(error) = self.capability_error.lock().take() {
            return Err(connector_error("source.capabilities", error));
        }
        let (source_id, order, payload) = source_cursor_arguments(cursor)
            .map_err(|error| connector_error("source.open", error))?;
        call_connector(
            |py| {
                self.binding
                    .object()
                    .bind(py)
                    .call_method1("_native_open", (source_id, order, payload))
                    .map(Bound::unbind)
                    .map_err(|error| connector_error("source.open", error))
            },
            "source.open",
            &self.awaits,
            &self.context,
        )
        .await?;
        Ok(())
    }

    async fn next(&mut self) -> calc_flow::Result<Option<calc_flow::SourceEvent>> {
        if let Some(direct) = &self.direct {
            let context = self.context.lock().clone().ok_or_else(|| {
                connector_error("source.next", "Python event loop is unavailable")
            })?;
            let binding = Arc::clone(&self.binding);
            let source = Arc::clone(&direct.source);
            let types = Arc::clone(&direct.types);
            return call_python_on_loop(
                move |py, has_factory| {
                    let result = if has_factory {
                        binding
                            .object()
                            .bind(py)
                            .call_method0(intern!(py, "_native_next"))
                    } else {
                        source.object().bind(py).call_method0(intern!(py, "next"))
                    };
                    result
                        .map(Bound::unbind)
                        .map_err(|error| connector_error("source.next", error))
                },
                move |py, has_factory, outcome| {
                    let value = outcome.map_err(|error| connector_error("source.next", error))?;
                    if has_factory {
                        decode_source_event_bound(py, &value)
                    } else {
                        decode_direct_source_event(py, &types, &value)
                    }
                },
                "source.next",
                &self.awaits,
                &context,
            )
            .await;
        }
        let value = call_connector(
            |py| {
                self.binding
                    .object()
                    .bind(py)
                    .call_method0("_native_next")
                    .map(Bound::unbind)
                    .map_err(|error| connector_error("source.next", error))
            },
            "source.next",
            &self.awaits,
            &self.context,
        )
        .await?;
        decode_source_event(&value)
    }

    async fn close(&mut self) -> calc_flow::Result<()> {
        call_connector(
            |py| {
                self.binding
                    .object()
                    .bind(py)
                    .call_method0("_native_close")
                    .map(Bound::unbind)
                    .map_err(|error| connector_error("source.close", error))
            },
            "source.close",
            &self.awaits,
            &self.context,
        )
        .await?;
        Ok(())
    }
}

struct PythonContinuousSink {
    binding: Arc<PythonRoot>,
    direct_sink: Option<Arc<PythonRoot>>,
    awaits: Arc<PythonAwaitRegistry>,
    context: Arc<Mutex<Option<Arc<PythonAsyncContext>>>>,
    _ownership: ConnectorOwnershipLease,
}

impl PythonContinuousSink {
    async fn call0(&self, method: &str) -> calc_flow::Result<()> {
        call_connector(
            |py| {
                self.binding
                    .object()
                    .bind(py)
                    .call_method0(method)
                    .map(Bound::unbind)
                    .map_err(|error| connector_error(method, error))
            },
            method,
            &self.awaits,
            &self.context,
        )
        .await?;
        Ok(())
    }

    async fn call_args(&self, method: &str, args: Py<PyTuple>) -> calc_flow::Result<Py<PyAny>> {
        call_connector(
            |py| {
                self.binding
                    .object()
                    .bind(py)
                    .call_method1(method, args.bind(py))
                    .map(Bound::unbind)
                    .map_err(|error| connector_error(method, error))
            },
            method,
            &self.awaits,
            &self.context,
        )
        .await
    }

    async fn write_batch(&self, batch: &calc_flow::Batch) -> calc_flow::Result<()> {
        if let Some(direct_sink) = &self.direct_sink {
            let context = self.context.lock().clone().ok_or_else(|| {
                connector_error("_native_write", "Python event loop is unavailable")
            })?;
            let binding = Arc::clone(&self.binding);
            let sink = Arc::clone(direct_sink);
            let owned_batch = batch.clone();
            return call_python_on_loop(
                move |py, has_factory| {
                    let py_batch = PyBatch::from_inner_python(py, owned_batch)
                        .and_then(|batch| Py::new(py, batch))
                        .map_err(|error| connector_error("sink.write", error))?;
                    let result = if has_factory {
                        binding
                            .object()
                            .bind(py)
                            .call_method1(intern!(py, "_native_write"), (py_batch,))
                    } else {
                        sink.object()
                            .bind(py)
                            .call_method1(intern!(py, "write"), (py_batch,))
                    };
                    result
                        .map(Bound::unbind)
                        .map_err(|error| connector_error("_native_write", error))
                },
                |_py, _has_factory, outcome| {
                    outcome
                        .map(|_| ())
                        .map_err(|error| connector_error("_native_write", error))
                },
                "_native_write",
                &self.awaits,
                &context,
            )
            .await;
        }
        call_connector(
            |py| {
                let batch = PyBatch::from_inner_python(py, batch.clone())
                    .and_then(|batch| Py::new(py, batch))
                    .map_err(|error| connector_error("sink.write", error))?;
                self.binding
                    .object()
                    .bind(py)
                    .call_method1("_native_write", (batch,))
                    .map(Bound::unbind)
                    .map_err(|error| connector_error("_native_write", error))
            },
            "_native_write",
            &self.awaits,
            &self.context,
        )
        .await?;
        Ok(())
    }
}

#[async_trait::async_trait]
impl calc_flow::StreamSink for PythonContinuousSink {
    async fn open(&mut self) -> calc_flow::Result<()> {
        self.call0("_native_open").await
    }

    async fn write(&mut self, batch: &calc_flow::Batch) -> calc_flow::Result<()> {
        self.write_batch(batch).await
    }

    async fn close(&mut self) -> calc_flow::Result<()> {
        self.call0("_native_close").await
    }
}

#[async_trait::async_trait]
impl calc_flow::TransactionalStreamSink for PythonContinuousSink {
    async fn open(&mut self) -> calc_flow::Result<()> {
        self.call0("_native_open").await
    }

    async fn begin_epoch(&mut self, epoch: calc_flow::Epoch) -> calc_flow::Result<()> {
        let args = Python::attach(|py| PyTuple::new(py, [epoch.as_u64()]).map(Bound::unbind))
            .map_err(|error| connector_error("sink.begin_epoch", error))?;
        self.call_args("_native_begin_epoch", args).await?;
        Ok(())
    }

    async fn write(&mut self, batch: &calc_flow::Batch) -> calc_flow::Result<()> {
        self.write_batch(batch).await
    }

    async fn pre_commit(
        &mut self,
        epoch: calc_flow::Epoch,
    ) -> calc_flow::Result<calc_flow::JsonMap> {
        let args = Python::attach(|py| PyTuple::new(py, [epoch.as_u64()]).map(Bound::unbind))
            .map_err(|error| connector_error("sink.pre_commit", error))?;
        let value = self.call_args("_native_pre_commit", args).await?;
        Python::attach(|py| json_map(value.bind(py), "sink.pre_commit"))
    }

    async fn commit(
        &mut self,
        epoch: calc_flow::Epoch,
        pre_commit: &calc_flow::JsonMap,
    ) -> calc_flow::Result<()> {
        let args = python_epoch_json_args(epoch, Some(pre_commit), "sink.commit")?;
        self.call_args("_native_commit", args).await?;
        Ok(())
    }

    async fn abort(
        &mut self,
        epoch: calc_flow::Epoch,
        pre_commit: Option<&calc_flow::JsonMap>,
    ) -> calc_flow::Result<()> {
        let args = python_epoch_json_args(epoch, pre_commit, "sink.abort")?;
        self.call_args("_native_abort", args).await?;
        Ok(())
    }

    async fn recover(&mut self, recovery: &calc_flow::SinkRecovery) -> calc_flow::Result<()> {
        let args = Python::attach(|py| -> PyResult<_> {
            let delivery = sink_delivery_to_py(py, recovery.delivery())?;
            let encoded = serde_json::to_string(recovery.pre_commit())
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            let pre_commit = crate::config::json_to_python(py, &encoded)?;
            PyTuple::new(
                py,
                [
                    recovery.epoch().as_u64().into_py_any(py)?,
                    recovery.terminal().into_py_any(py)?,
                    delivery.into_any().unbind(),
                    pre_commit.into_any().unbind(),
                ],
            )
            .map(Bound::unbind)
        })
        .map_err(|error| connector_error("sink.recover", error))?;
        self.call_args("_native_recover", args).await?;
        Ok(())
    }

    async fn close(&mut self) -> calc_flow::Result<()> {
        self.call0("_native_close").await
    }
}

fn python_epoch_json_args(
    epoch: calc_flow::Epoch,
    value: Option<&calc_flow::JsonMap>,
    label: &str,
) -> calc_flow::Result<Py<PyTuple>> {
    Python::attach(|py| {
        let value = match value {
            Some(value) => {
                let encoded = serde_json::to_string(value)
                    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                crate::config::json_to_python(py, &encoded)?.unbind()
            }
            None => py.None(),
        };
        PyTuple::new(py, [epoch.as_u64().into_py_any(py)?, value]).map(Bound::unbind)
    })
    .map_err(|error| connector_error(label, error))
}

impl PyContinuousStreamingRunner {
    #[allow(
        dead_code,
        reason = "unit tests construct already-validated runners without Python binding assembly"
    )]
    pub(crate) fn from_inner(inner: calc_flow::StreamingRunner) -> Self {
        Self {
            inner: Arc::new(RunnerStartState {
                driver: None,
                runner: Mutex::new(Some(inner)),
                roots: Mutex::new(Vec::new()),
                awaits: Arc::new(PythonAwaitRegistry::new()),
                context: Arc::new(Mutex::new(None)),
                ownership: Arc::new(ConnectorOwnership::new()),
                cleanup: tokio::sync::Mutex::new(None),
                handoff: StartResultHandoff::new(),
            }),
        }
    }
}

struct PreflightRunner {
    state: Arc<RunnerStartState>,
    runner: Option<calc_flow::StreamingRunner>,
}

impl PreflightRunner {
    fn acquire(state: Arc<RunnerStartState>) -> PyResult<Self> {
        let runner = state.runner.lock().take().ok_or_else(|| {
            PyRuntimeError::new_err("streaming runner is busy or has already been consumed")
        })?;
        Ok(Self {
            state,
            runner: Some(runner),
        })
    }

    fn runner(&self) -> &calc_flow::StreamingRunner {
        self.runner
            .as_ref()
            .expect("preflight owns the unstarted runner")
    }
}

fn preflight_error(error: calc_flow::CalcFlowError) -> PyErr {
    match error {
        calc_flow::CalcFlowError::Streaming(_) => streaming_py_err(error),
        _ => crate::error::to_py_err(error),
    }
}

fn preflight_fields(
    report: calc_flow::VerifiedCheckpointPreflightReport,
) -> (u8, u64, u64, bool, usize, u64, usize, usize) {
    let identity = report.identity;
    let verification = report.verification;
    (
        1,
        identity.epoch.as_u64(),
        identity.next_epoch.as_u64(),
        identity.runtime_config_changed,
        verification.objects,
        verification.bytes,
        verification.partition_indexes,
        verification.pages,
    )
}

impl Drop for PreflightRunner {
    fn drop(&mut self) {
        *self.state.runner.lock() = self.runner.take();
    }
}

impl PyManagedCheckpointRuntime {
    pub(crate) fn take(&self) -> PyResult<calc_flow::ManagedCheckpointRuntime> {
        self.inner.lock().take().ok_or_else(|| {
            PyRuntimeError::new_err("managed checkpoint runtime has already been consumed")
        })
    }
}

#[pymethods]
impl PyManagedCheckpointRuntime {
    #[new]
    #[pyo3(signature = (directory, /))]
    fn new(directory: &str) -> PyResult<Self> {
        let inner =
            calc_flow::ManagedCheckpointRuntime::new(directory).map_err(crate::error::to_py_err)?;
        Ok(Self {
            inner: Mutex::new(Some(inner)),
        })
    }
}

fn optional_duration(value: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<Duration>> {
    required_item(value, key)?
        .extract::<Option<u64>>()
        .map(|value| value.map(Duration::from_micros))
}

fn bounded_watermark_policy(value: &Bound<'_, PyDict>) -> PyResult<calc_flow::WatermarkPolicy> {
    Ok(calc_flow::WatermarkPolicy::BoundedOutOfOrderness {
        event_time_column: required_item(value, "event_time_column")?.extract()?,
        max_out_of_orderness: Duration::from_micros(
            required_item(value, "max_out_of_orderness_micros")?.extract()?,
        ),
        emit_interval: Duration::from_micros(
            required_item(value, "emit_interval_micros")?.extract()?,
        ),
        idle_timeout: optional_duration(value, "idle_timeout_micros")?,
    })
}

fn source_policy(binding: &Bound<'_, PyAny>) -> PyResult<calc_flow::WatermarkPolicy> {
    let value = binding.call_method0("_native_policy")?;
    let value = value.cast::<PyDict>()?;
    match required_item(value, "kind")?.extract::<String>()?.as_str() {
        "source_provided" => Ok(calc_flow::WatermarkPolicy::SourceProvided),
        "bounded_out_of_orderness" => bounded_watermark_policy(value),
        "disabled" => Ok(calc_flow::WatermarkPolicy::Disabled {
            idle_timeout: optional_duration(value, "idle_timeout_micros")?,
        }),
        kind => Err(PyTypeError::new_err(format!(
            "unsupported watermark policy {kind:?}"
        ))),
    }
}

fn source_attribute_absent(binding: &Bound<'_, PyAny>) -> PyResult<bool> {
    // A descriptor can raise AttributeError; inspect without evaluating it again.
    match binding
        .py()
        .import("inspect")?
        .call_method1("getattr_static", (binding, "source"))
    {
        Ok(_) => Ok(false),
        Err(error) if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(binding.py()) => {
            Ok(true)
        }
        Err(error) => Err(error),
    }
}

fn materialized_source(
    binding: &Bound<'_, PyAny>,
) -> PyResult<Option<crate::arrow_source::ArrowSource>> {
    let source = match binding.getattr("source") {
        Ok(source) => source,
        Err(error)
            if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(binding.py())
                && source_attribute_absent(binding)? =>
        {
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    let Ok(source) = source.extract::<PyRef<'_, crate::arrow_source::PyArrowSource>>() else {
        return Ok(None);
    };
    source.source().map(Some).map_err(crate::error::to_py_err)
}

fn build_sources(
    sources: &Bound<'_, PyDict>,
    awaits: &Arc<PythonAwaitRegistry>,
    context: &Arc<Mutex<Option<Arc<PythonAsyncContext>>>>,
    ownership: &Arc<ConnectorOwnership>,
    snapshot_inputs: &[String],
) -> PyResult<PythonSourceBindings> {
    let mut native = BTreeMap::new();
    let mut roots = Vec::new();
    for (source_id, binding) in sources {
        let source_id = source_id
            .extract::<String>()
            .map_err(|_| PyTypeError::new_err("source binding IDs must be strings"))?;
        let policy = source_policy(&binding)?;
        if let Some(source) = materialized_source(&binding)? {
            if snapshot_inputs.contains(&source_id) {
                return Err(PyValueError::new_err(format!(
                    "source {source_id:?} feeds snapshot_sql or aligned_snapshot_sql; ArrowSource slices relations. Use a source yielding one complete table per data event"
                )));
            }
            native.insert(
                source_id,
                calc_flow::SourceBinding::new(source).with_watermark_policy(policy),
            );
            continue;
        }
        let direct = build_direct_source_hooks(&binding, &mut roots)?;
        let root = Arc::new(PythonRoot::new(binding.unbind()));
        let source = PythonContinuousSource {
            descriptor: std::sync::OnceLock::new(),
            binding: Arc::clone(&root),
            direct,
            awaits: Arc::clone(awaits),
            capability_error: Arc::new(Mutex::new(None)),
            context: Arc::clone(context),
            _ownership: ownership.retain(),
        };
        native.insert(
            source_id,
            calc_flow::SourceBinding::new(source).with_watermark_policy(policy),
        );
        roots.push(root);
    }
    Ok((native, roots))
}

fn sink_descriptor<'py>(binding: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    binding
        .call_method0("_native_descriptor")?
        .cast_into::<PyDict>()
        .map_err(Into::into)
}

fn sink_retention(descriptor: &Bound<'_, PyDict>) -> PyResult<calc_flow::RetentionClass> {
    match required_item(descriptor, "retention")?
        .extract::<String>()?
        .as_str()
    {
        "bounded" => Ok(calc_flow::RetentionClass::Bounded),
        "unbounded" => Ok(calc_flow::RetentionClass::Unbounded),
        value => Err(PyTypeError::new_err(format!(
            "unsupported retention {value:?}"
        ))),
    }
}

fn native_sink_binding(
    kind: &str,
    descriptor: &Bound<'_, PyDict>,
    sink_id: &str,
    sink: PythonContinuousSink,
) -> PyResult<calc_flow::SinkBinding> {
    let binding = match kind {
        "ordinary" => calc_flow::SinkBinding::ordinary(sink_id, sink),
        "transactional" => calc_flow::SinkBinding::transactional(sink_id, sink),
        "epoch_idempotent" => {
            let mechanism = required_item(descriptor, "mechanism")?.extract::<String>()?;
            calc_flow::SinkBinding::epoch_idempotent(
                sink_id,
                sink,
                &mechanism,
                sink_retention(descriptor)?,
            )
        }
        value => {
            return Err(PyTypeError::new_err(format!(
                "unsupported sink delivery {value:?}"
            )));
        }
    };
    binding.map_err(crate::error::to_py_err)
}

fn try_native_arrow_result_sink(
    binding: &Bound<'_, PyAny>,
    kind: &str,
    sink_id: &str,
) -> PyResult<Option<(calc_flow::SinkBinding, Vec<Arc<PythonRoot>>)>> {
    let Ok(sink) = binding.getattr("sink").and_then(|sink| {
        sink.extract::<PyRef<'_, crate::stream_results::PyArrowResultSink>>()
            .map_err(Into::into)
    }) else {
        return Ok(None);
    };
    if kind != "ordinary" {
        return Err(PyTypeError::new_err(
            "native Arrow result sinks support only ordinary delivery",
        ));
    }
    let root = Arc::new(PythonRoot::new(binding.clone().unbind()));
    let native = calc_flow::SinkBinding::ordinary(sink_id, sink.native())
        .map_err(crate::error::to_py_err)?;
    Ok(Some((native, vec![root])))
}

fn build_python_sink(
    binding: Bound<'_, PyAny>,
    kind: &str,
    descriptor: &Bound<'_, PyDict>,
    sink_id: &str,
    awaits: &Arc<PythonAwaitRegistry>,
    context: &Arc<Mutex<Option<Arc<PythonAsyncContext>>>>,
    ownership: &Arc<ConnectorOwnership>,
) -> PyResult<(calc_flow::SinkBinding, Vec<Arc<PythonRoot>>)> {
    let mut extra_roots = Vec::new();
    let direct_sink = build_direct_sink_hook(&binding, &mut extra_roots)?;
    let root = Arc::new(PythonRoot::new(binding.unbind()));
    let sink = PythonContinuousSink {
        binding: Arc::clone(&root),
        direct_sink,
        awaits: Arc::clone(awaits),
        context: Arc::clone(context),
        _ownership: ownership.retain(),
    };
    let native = native_sink_binding(kind, descriptor, sink_id, sink)?;
    extra_roots.push(root);
    Ok((native, extra_roots))
}

fn build_one_sink(
    binding: Bound<'_, PyAny>,
    awaits: &Arc<PythonAwaitRegistry>,
    context: &Arc<Mutex<Option<Arc<PythonAsyncContext>>>>,
    ownership: &Arc<ConnectorOwnership>,
) -> PyResult<(calc_flow::SinkBinding, Vec<Arc<PythonRoot>>)> {
    let descriptor = sink_descriptor(&binding)?;
    let kind = required_item(&descriptor, "kind")?.extract::<String>()?;
    let sink_id = binding.getattr("sink_id")?.extract::<String>()?;
    if let Some(native) = try_native_arrow_result_sink(&binding, &kind, &sink_id)? {
        return Ok(native);
    }
    build_python_sink(
        binding,
        &kind,
        &descriptor,
        &sink_id,
        awaits,
        context,
        ownership,
    )
}

fn build_sinks(
    sinks: &Bound<'_, PyDict>,
    awaits: &Arc<PythonAwaitRegistry>,
    context: &Arc<Mutex<Option<Arc<PythonAsyncContext>>>>,
    ownership: &Arc<ConnectorOwnership>,
) -> PyResult<PythonSinkBindings> {
    let mut native = BTreeMap::new();
    let mut roots = Vec::new();
    for (output_id, bindings) in sinks {
        let output_id = output_id
            .extract::<String>()
            .map_err(|_| PyTypeError::new_err("sink output IDs must be strings"))?;
        let bindings = if let Ok(values) = bindings.cast::<PyList>() {
            values.iter().collect::<Vec<_>>()
        } else if let Ok(values) = bindings.cast::<PyTuple>() {
            values.iter().collect::<Vec<_>>()
        } else {
            return Err(PyTypeError::new_err(format!(
                "sinks[{output_id:?}] must be a list or tuple"
            )));
        };
        let mut output_bindings = Vec::new();
        for binding in bindings {
            let (binding, sink_roots) = build_one_sink(binding, awaits, context, ownership)?;
            output_bindings.push(binding);
            roots.extend(sink_roots);
        }
        native.insert(output_id, output_bindings);
    }
    Ok((native, roots))
}

fn duration_config(config: &Bound<'_, PyDict>, key: &str) -> PyResult<Duration> {
    required_item(config, key)?
        .extract::<u64>()
        .map(Duration::from_micros)
}

fn edge_budget_config(config: &Bound<'_, PyDict>) -> PyResult<calc_flow::EdgeBudget> {
    calc_flow::EdgeBudget::new(
        required_item(config, "edge_max_rows")?.extract()?,
        required_item(config, "edge_max_bytes")?.extract()?,
    )
    .map_err(crate::error::to_py_err)
}

fn checked_static_array_shape(name: &str, shape: &[usize]) -> PyResult<Vec<u64>> {
    shape
        .iter()
        .map(|dimension| {
            u64::try_from(*dimension).map_err(|_| {
                PyValueError::new_err(format!(
                    "static_inputs.{name}.shape: dimension exceeds the u64 range"
                ))
            })
        })
        .collect()
}

fn latch_static_array_values(
    name: &str,
    backend: &str,
    dtype: &str,
    shape: Vec<u64>,
    values: &[Bound<'_, PyAny>],
) -> PyResult<calc_flow::Batch> {
    let latched = match dtype {
        "bool" => calc_flow::Batch::static_array_bool(
            backend,
            shape,
            None,
            values
                .iter()
                .map(PyAnyMethods::extract::<bool>)
                .collect::<PyResult<Vec<_>>>()?,
        ),
        "int8" | "int16" | "int32" | "int64" => calc_flow::Batch::static_array_int(
            backend,
            dtype,
            shape,
            None,
            values
                .iter()
                .map(PyAnyMethods::extract::<i64>)
                .collect::<PyResult<Vec<_>>>()?,
        ),
        "uint8" | "uint16" | "uint32" | "uint64" => calc_flow::Batch::static_array_uint(
            backend,
            dtype,
            shape,
            None,
            values
                .iter()
                .map(PyAnyMethods::extract::<u64>)
                .collect::<PyResult<Vec<_>>>()?,
        ),
        "float32" | "float64" => calc_flow::Batch::static_array_float(
            backend,
            dtype,
            shape,
            None,
            values
                .iter()
                .map(PyAnyMethods::extract::<f64>)
                .collect::<PyResult<Vec<_>>>()?,
        ),
        other => {
            return Err(PyValueError::new_err(format!(
                "static_inputs.{name}.dtype: array dtype {other:?} is outside the digest-v1 set"
            )));
        }
    };
    latched.map_err(|error| PyValueError::new_err(format!("static_inputs.{name}: {error}")))
}

fn static_array_object(name: &str, batch: &calc_flow::Batch) -> PyResult<(String, Py<PyAny>)> {
    let payload = batch.external_payload().map_err(|_| {
        PyTypeError::new_err(format!(
            "static_inputs.{name}: table batches do not carry an array payload"
        ))
    })?;
    let backend = payload.backend().to_owned();
    let object = payload
        .as_any()
        .downcast_ref::<crate::batch::PythonPayload>()
        .map(|payload| Python::attach(|py| payload.object.clone_ref(py)))
        .ok_or_else(|| {
            PyTypeError::new_err(format!(
                "static_inputs.{name}.backend: array static inputs must be latched engine-owned values"
            ))
        })?;
    Ok((backend, object))
}

fn static_array_descriptor(name: &str, array: &Bound<'_, PyAny>) -> PyResult<(String, Vec<u64>)> {
    let dtype = array
        .getattr(intern!(array.py(), "dtype"))?
        .str()?
        .extract()?;
    let shape: Vec<usize> = array.getattr(intern!(array.py(), "shape"))?.extract()?;
    Ok((dtype, checked_static_array_shape(name, &shape)?))
}

fn flattened_static_array_values<'py>(
    array: &Bound<'py, PyAny>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    array
        .call_method0(intern!(array.py(), "ravel"))?
        .call_method0(intern!(array.py(), "tolist"))?
        .extract()
}

fn latch_attached_static_array(
    name: &str,
    backend: &str,
    array: &Bound<'_, PyAny>,
) -> PyResult<calc_flow::Batch> {
    let (dtype, shape) = static_array_descriptor(name, array)?;
    let values = flattened_static_array_values(array)?;
    latch_static_array_values(name, backend, &dtype, shape, &values)
}

/// Latches one Python host array batch into engine-owned storage (SCE-11).
///
/// This is the trusted provider boundary of API note section 7.3: the
/// declared backend, dtype, and shape are extracted from the host array and
/// the logical C-order values are copied out of caller-mutable memory, so
/// the returned batch can never alias it.
fn latch_static_array(name: &str, batch: &calc_flow::Batch) -> PyResult<calc_flow::Batch> {
    let (backend, object) = static_array_object(name, batch)?;
    Python::attach(|py| latch_attached_static_array(name, &backend, object.bind(py)))
}

/// Converts the adapter-supplied static input mapping into engine-owned
/// batches. Tables and native arrays retain their owners; Python arrays are
/// snapshotted out of Python memory at this seam.
fn build_static_inputs(
    static_inputs: &Bound<'_, PyDict>,
) -> PyResult<BTreeMap<String, calc_flow::Batch>> {
    let mut converted = BTreeMap::new();
    for (key, value) in static_inputs {
        let name: String = key.extract()?;
        let batch = value
            .extract::<PyRef<'_, PyBatch>>()
            .map_err(|_| {
                PyTypeError::new_err("static_inputs must be a mapping of calc_flow.Batch values")
            })?
            .clone_inner()?;
        let native_array = batch.external_payload().is_ok_and(|payload| {
            std::any::Any::type_id(payload.as_ref())
                == std::any::TypeId::of::<calc_flow::array::NativeArray>()
        });
        let batch = if batch.kind() == calc_flow::BatchKind::Array && !native_array {
            latch_static_array(&name, &batch)?
        } else {
            batch
        };
        converted.insert(name, batch);
    }
    Ok(converted)
}

pub(crate) fn runtime_config(
    config: &Bound<'_, PyDict>,
) -> PyResult<calc_flow::StreamRuntimeConfig> {
    let checkpointing = match config.get_item("checkpointing")? {
        Some(value) if value.is_instance_of::<PyBool>() => value.extract()?,
        Some(_) => return Err(PyTypeError::new_err("checkpointing must be a bool")),
        None => true,
    };
    let sql_state_budget = legacy_sql_budget_config(config)?;
    let sql_compact_state_budget = compact_state_budget_config(config)?;
    Ok(calc_flow::StreamRuntimeConfig {
        checkpointing,
        checkpoint_interval: duration_config(config, "checkpoint_interval_micros")?,
        checkpoint_timeout: duration_config(config, "checkpoint_timeout_micros")?,
        edge_budget: edge_budget_config(config)?,
        sql_state_budget,
        sql_compact_state_budget,
        sql_snapshot_state_budget: snapshot_state_budget_config(config)?,
        sql_replacement_state_budget: replacement_state_budget_config(config)?,
        retained_epochs: required_item(config, "retained_epochs")?.extract()?,
        checkpoint_inflight_max_bytes: required_item(config, "checkpoint_inflight_max_bytes")?
            .extract()?,
    })
}

fn legacy_sql_budget_config(
    config: &Bound<'_, PyDict>,
) -> PyResult<Option<calc_flow::StateBudget>> {
    let sql_state_max_rows = optional_u64_config(config, "sql_state_max_rows")?;
    let sql_state_max_bytes = optional_u64_config(config, "sql_state_max_bytes")?;
    Ok(match (sql_state_max_rows, sql_state_max_bytes) {
        (None, None) => None,
        (Some(rows), Some(bytes)) => {
            Some(calc_flow::StateBudget::new(rows, bytes).map_err(crate::error::to_py_err)?)
        }
        _ => {
            return Err(PyValueError::new_err(
                "sql_state_max_rows and sql_state_max_bytes must be supplied together",
            ));
        }
    })
}

fn optional_u64_config(config: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<u64>> {
    config
        .get_item(key)?
        .map(|value| value.extract())
        .transpose()
}

fn snapshot_state_budget_config(
    config: &Bound<'_, PyDict>,
) -> PyResult<Option<calc_flow::StateBudget>> {
    match (
        config.get_item("sql_snapshot_state_max_rows")?,
        config.get_item("sql_snapshot_state_max_bytes")?,
    ) {
        (None, None) => Ok(None),
        (Some(rows), Some(bytes)) => {
            if rows.is_instance_of::<PyBool>() || bytes.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err(
                    "sql_snapshot_state limits must be integers",
                ));
            }
            calc_flow::StateBudget::new(rows.extract()?, bytes.extract()?)
                .map(Some)
                .map_err(crate::error::to_py_err)
        }
        _ => Err(PyValueError::new_err(
            "sql_snapshot_state_max_rows and sql_snapshot_state_max_bytes must be supplied together",
        )),
    }
}
fn replacement_state_budget_config(
    config: &Bound<'_, PyDict>,
) -> PyResult<Option<calc_flow::StateBudget>> {
    match (
        config.get_item("sql_replacement_state_max_rows")?,
        config.get_item("sql_replacement_state_max_bytes")?,
    ) {
        (None, None) => Ok(None),
        (Some(rows), Some(bytes)) => {
            if rows.is_instance_of::<PyBool>() || bytes.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err(
                    "sql_replacement_state limits must be integers",
                ));
            }
            calc_flow::StateBudget::new(rows.extract()?, bytes.extract()?)
                .map(Some)
                .map_err(crate::error::to_py_err)
        }
        _ => Err(PyValueError::new_err(
            "sql_replacement_state_max_rows and sql_replacement_state_max_bytes must be supplied together",
        )),
    }
}

fn compact_state_budget_config(
    config: &Bound<'_, PyDict>,
) -> PyResult<Option<calc_flow::StateBudget>> {
    Ok(
        match (
            config.get_item("sql_compact_state_max_groups")?,
            config.get_item("sql_compact_state_max_bytes")?,
        ) {
            (None, None) => None,
            (Some(groups), Some(bytes)) => Some(compact_budget_limits(&groups, &bytes)?),
            _ => {
                return Err(PyValueError::new_err(
                    "sql_compact_state_max_groups and sql_compact_state_max_bytes must be supplied together",
                ));
            }
        },
    )
}

fn compact_budget_limits(
    groups: &Bound<'_, PyAny>,
    bytes: &Bound<'_, PyAny>,
) -> PyResult<calc_flow::StateBudget> {
    if groups.is_instance_of::<PyBool>() || bytes.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "sql_compact_state limits must be integers",
        ));
    }
    calc_flow::StateBudget::new(groups.extract()?, bytes.extract()?)
        .map_err(crate::error::to_py_err)
}

fn runner_start_config(
    plan: &PyStreamExecutionPlan,
    config: &Bound<'_, PyDict>,
    has_storage: bool,
) -> PyResult<calc_flow::StreamRuntimeConfig> {
    let config = runtime_config(config)?;
    if config.checkpointing != has_storage {
        return Err(PyValueError::new_err(
            "checkpointing must match the presence of managed checkpoint storage",
        ));
    }
    plan.with_plan(|plan| plan.validate_sql_budgets(&config))?
        .map_err(crate::error::to_py_err)?;
    Ok(config)
}

type PythonRunnerBindings = (
    BTreeMap<String, calc_flow::SourceBinding>,
    BTreeMap<String, Vec<calc_flow::SinkBinding>>,
    Vec<Arc<PythonRoot>>,
);

fn build_runner_bindings(
    plan: &PyStreamExecutionPlan,
    sources: &Bound<'_, PyDict>,
    sinks: &Bound<'_, PyDict>,
    awaits: &Arc<PythonAwaitRegistry>,
    context: &Arc<Mutex<Option<Arc<PythonAsyncContext>>>>,
    ownership: &Arc<ConnectorOwnership>,
) -> PyResult<PythonRunnerBindings> {
    let snapshot_inputs =
        plan.with_plan(calc_flow::StreamExecutionPlan::snapshot_source_binding_ids)?;
    let (sources, mut roots) =
        build_sources(sources, awaits, context, ownership, &snapshot_inputs)?;
    let (sinks, sink_roots) = build_sinks(sinks, awaits, context, ownership)?;
    roots.extend(sink_roots);
    Ok((sources, sinks, roots))
}

fn native_streaming_runner(
    plan: calc_flow::StreamExecutionPlan,
    sources: BTreeMap<String, calc_flow::SourceBinding>,
    sinks: BTreeMap<String, Vec<calc_flow::SinkBinding>>,
    checkpoints: Option<PyRef<'_, PyManagedCheckpointRuntime>>,
    config: calc_flow::StreamRuntimeConfig,
    static_inputs: &Bound<'_, PyDict>,
    window_key_sharding: bool,
) -> PyResult<calc_flow::StreamingRunner> {
    let checkpoints = checkpoints.map(|value| value.take()).transpose()?;
    let static_inputs = build_static_inputs(static_inputs)?;
    let options = calc_flow::StreamingRunnerOptions {
        config: Some(config),
        checkpoints,
    };
    let runner = calc_flow::StreamingRunner::with_options(plan, sources, sinks, options)
        .and_then(|runner| runner.with_static_inputs(static_inputs))
        .map_err(streaming_py_err)?;
    if window_key_sharding {
        runner.with_window_key_sharding().map_err(streaming_py_err)
    } else {
        Ok(runner)
    }
}

#[pymethods]
impl PyContinuousStreamingRunner {
    #[new]
    #[pyo3(signature = (plan, sources, sinks, checkpoints, config, static_inputs, *, window_key_sharding = false))]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "PyO3 constructor extraction owns its PyRef boundary values"
    )]
    fn new(
        plan: PyRef<'_, PyStreamExecutionPlan>,
        sources: &Bound<'_, PyDict>,
        sinks: &Bound<'_, PyDict>,
        checkpoints: Option<PyRef<'_, PyManagedCheckpointRuntime>>,
        config: &Bound<'_, PyDict>,
        static_inputs: &Bound<'_, PyDict>,
        window_key_sharding: bool,
    ) -> PyResult<Self> {
        #[cfg(feature = "benchmark-internals")]
        let project_overrides = config
            .get_item("benchmark_project_overrides")?
            .is_some_and(|value| value.extract::<bool>().unwrap_or(false));
        let config = runner_start_config(&plan, config, checkpoints.is_some())?;
        let awaits = Arc::new(PythonAwaitRegistry::new());
        let context = Arc::new(Mutex::new(None));
        let ownership = Arc::new(ConnectorOwnership::new());
        let (sources, sinks, mut roots) =
            build_runner_bindings(&plan, sources, sinks, &awaits, &context, &ownership)?;
        let driver = plan.driver.clone();
        let (plan, plan_owner) = plan.take()?;
        #[cfg(feature = "benchmark-internals")]
        let (plan, sources, sinks) =
            benchmark_bindings(plan, sources, sinks, project_overrides, &config)?;
        roots.push(Arc::new(PythonRoot::new(plan_owner)));
        let runner = native_streaming_runner(
            plan,
            sources,
            sinks,
            checkpoints,
            config,
            static_inputs,
            window_key_sharding,
        )?;
        Ok(Self {
            inner: Arc::new(RunnerStartState {
                driver,
                runner: Mutex::new(Some(runner)),
                roots: Mutex::new(roots),
                awaits,
                context,
                ownership,
                cleanup: tokio::sync::Mutex::new(None),
                handoff: StartResultHandoff::new(),
            }),
        })
    }

    fn preflight_checkpoint_async<'py>(
        &self,
        py: Python<'py>,
        root: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let state = Arc::clone(&self.inner);
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let owner = PreflightRunner::acquire(state)?;
            owner
                .runner()
                .preflight_verified_checkpoint(root)
                .await
                .map(preflight_fields)
                .map_err(preflight_error)
        })
    }

    fn validate_operator_state_async<'py>(
        &self,
        py: Python<'py>,
        root: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        use calc_flow::OperatorStateValidation;

        let state = Arc::clone(&self.inner);
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let owner = PreflightRunner::acquire(state)?;
            let report = owner
                .runner()
                .validate_operator_state(root)
                .await
                .map_err(preflight_error)?;
            let operators = report
                .operators
                .into_iter()
                .map(|(id, status)| {
                    let value = match status {
                        OperatorStateValidation::Passed => "passed",
                        OperatorStateValidation::Failed => "failed",
                        OperatorStateValidation::NotCovered => "not_covered",
                    };
                    (id, value)
                })
                .collect::<BTreeMap<_, _>>();
            Ok((preflight_fields(report.checkpoint), operators))
        })
    }

    fn start_async(&self, py: Python<'_>) -> PyResult<Py<PyStreamingStartAwaitable>> {
        self.inner
            .context
            .lock()
            .replace(Arc::new(PythonAsyncContext::capture(py)?));
        Py::new(
            py,
            PyStreamingStartAwaitable {
                inner: Arc::clone(&self.inner),
                started: AtomicBool::new(false),
            },
        )
    }

    fn __repr__(&self) -> String {
        let consumed = self.inner.runner.lock().is_none();
        format!("<calc_flow._native._StreamingRunner consumed={consumed}>")
    }

    #[allow(clippy::needless_pass_by_value)]
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for root in self.inner.roots.lock().iter() {
            visit.call(root.object())?;
        }
        if let Some(context) = self.inner.context.lock().as_ref() {
            context.traverse(&visit)?;
        }
        Ok(())
    }

    fn __clear__(&self) {
        let runner = self.inner.runner.lock().take();
        self.inner.roots.lock().clear();
        if runner.is_some() {
            drop(self.inner.context.lock().take());
        }
        drop(runner);
    }

    fn _release_roots(&self) {
        self.inner.roots.lock().clear();
    }

    fn _wait_start_cleanup_async<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let state = Arc::clone(&self.inner);
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            if let Some(job) = state.handoff.cancel() {
                let _ = job.cancel().await;
            }
            wait_start_cleanup(&state.ownership, &state.cleanup)
                .await
                .map_err(streaming_py_err)
        })
    }

    #[allow(clippy::needless_pass_by_value)]
    fn _ack_start_result(&self, job: PyRef<'_, PyStreamingJob>) -> PyResult<()> {
        self.inner.handoff.acknowledge(&job.job()?)
    }
}

#[cfg(feature = "benchmark-internals")]
fn benchmark_bindings(
    mut plan: calc_flow::StreamExecutionPlan,
    sources: BTreeMap<String, calc_flow::SourceBinding>,
    sinks: BTreeMap<String, Vec<calc_flow::SinkBinding>>,
    overrides: bool,
    config: &calc_flow::StreamRuntimeConfig,
) -> PyResult<BenchmarkBindings> {
    if !overrides {
        return Ok((plan, sources, sinks));
    }
    if config.checkpointing {
        return Err(PyValueError::new_err(
            "connector benchmark overrides require checkpointing disabled",
        ));
    }
    let (sources, sinks) = plan
        .benchmark_project_overrides(sources, sinks)
        .map_err(crate::error::to_py_err)?;
    Ok((plan, sources, sinks))
}

#[cfg(feature = "benchmark-internals")]
type BenchmarkBindings = (
    calc_flow::StreamExecutionPlan,
    BTreeMap<String, calc_flow::SourceBinding>,
    BTreeMap<String, Vec<calc_flow::SinkBinding>>,
);

#[pymethods]
impl PyStreamingStartAwaitable {
    fn __await__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        if self.started.swap(true, Ordering::AcqRel) {
            return Err(PyRuntimeError::new_err(
                "streaming start awaitable has already been awaited",
            ));
        }
        let runner = self.inner.runner.lock().take().ok_or_else(|| {
            PyRuntimeError::new_err("streaming runner has already been consumed by start()")
        })?;
        let state = Arc::clone(&self.inner);
        let observer = observer_result_future(
            py,
            retain_start_ownership(&self.inner.ownership, async move {
                // Construction spawns the lifecycle driver. Its child tasks
                // inherit this executor. Python observers keep their own loop.
                let (start, cleanup) = {
                    let _entered = state.driver.as_ref().map(tokio::runtime::Handle::enter);
                    runner.start_with_cleanup()
                };
                *state.cleanup.lock().await = Some(Box::pin(cleanup));
                let job = Arc::new(start.await.map_err(streaming_py_err)?);
                if !state.handoff.offer(&job)? {
                    let _ = job.cancel().await;
                    return Err(PyRuntimeError::new_err("streaming start was cancelled"));
                }
                let roots = state.roots.lock().clone();
                let awaits = Arc::clone(&state.awaits);
                let context = Arc::clone(&state.context);
                Python::attach(|py| {
                    Py::new(
                        py,
                        PyStreamingJob::from_inner_with_roots(job, roots, awaits, context),
                    )
                })
            }),
        )?;
        resolved_observer_await(py, observer)
    }
}

impl PyStreamingJob {
    fn from_inner_with_roots(
        inner: Arc<calc_flow::StreamingJob>,
        roots: Vec<Arc<PythonRoot>>,
        awaits: Arc<PythonAwaitRegistry>,
        context: Arc<Mutex<Option<Arc<PythonAsyncContext>>>>,
    ) -> Self {
        Self {
            inner: Mutex::new(Some(inner)),
            roots: Arc::new(Mutex::new(roots)),
            awaits,
            context,
        }
    }

    fn job(&self) -> PyResult<Arc<calc_flow::StreamingJob>> {
        self.inner
            .lock()
            .clone()
            .ok_or_else(|| PyRuntimeError::new_err("StreamingJob has been cleared"))
    }
}

#[pymethods]
impl PyStreamingJob {
    #[getter]
    fn id(&self) -> PyResult<u64> {
        self.job().map(|job| job.id())
    }

    fn _enable_callback_profiling(&self) {
        self.awaits.enable_profiling();
    }

    #[cfg(feature = "benchmark-internals")]
    fn _benchmark_start_join_cpu_trace(&self) -> PyResult<()> {
        self.job()?
            .benchmark_start_join_cpu_trace()
            .map_err(streaming_py_err)
    }

    #[cfg(feature = "benchmark-internals")]
    fn _benchmark_mark_join_cpu_trace(&self, label: &str) -> PyResult<()> {
        self.job()?
            .benchmark_mark_join_cpu_trace(label)
            .map_err(streaming_py_err)
    }

    #[cfg(feature = "benchmark-internals")]
    fn _benchmark_take_join_cpu_trace(&self) -> PyResult<String> {
        let trace = self
            .job()?
            .benchmark_take_join_cpu_trace()
            .map_err(streaming_py_err)?;
        serde_json::to_string(&trace).map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    #[cfg(feature = "benchmark-internals")]
    #[pyo3(signature = (allow_barriers=false))]
    fn _benchmark_start_dispatch_trace(&self, allow_barriers: bool) -> PyResult<()> {
        self.job()?
            .benchmark_start_dispatch_trace(allow_barriers)
            .map_err(streaming_py_err)
    }

    #[cfg(feature = "benchmark-internals")]
    fn _benchmark_take_dispatch_trace(&self) -> PyResult<String> {
        let trace = self
            .job()?
            .benchmark_take_dispatch_trace()
            .map_err(streaming_py_err)?;
        let encoded = serde_json::to_string(&trace);
        encoded.map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    #[cfg(feature = "benchmark-internals")]
    fn _benchmark_dispatch_frontier(&self, node_id: &str) -> PyResult<Option<i64>> {
        Ok(self.job()?.benchmark_dispatch_frontier(node_id))
    }

    fn _take_callback_profile(&self) -> PyResult<String> {
        self.awaits
            .take_profile()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    fn status<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let job = self.job()?;
        let status = job_status_to_py(py, &job.status())?;
        let joins = job.stream_join_status();
        let join_values = stream_join_status_to_py(py, &joins)?;
        status.set_item("stream_joins", join_values)?;
        status.set_item(
            "stream_asof_joins",
            stream_asof_status_to_py(py, &job.stream_asof_join_status())?,
        )?;
        status.set_item(
            "rolling_metrics",
            rolling_metrics_to_py(py, &job.rolling_metrics())?,
        )?;
        Ok(status)
    }

    fn trigger_checkpoint_async(&self, py: Python<'_>) -> PyResult<Py<PyStreamingJobAwaitable>> {
        self.operation_awaitable(py, JobOperation::TriggerCheckpoint)
    }

    fn shutdown_async(&self, py: Python<'_>) -> PyResult<Py<PyStreamingJobAwaitable>> {
        self.operation_awaitable(py, JobOperation::Shutdown)
    }

    fn cancel_async(&self, py: Python<'_>) -> PyResult<Py<PyStreamingJobAwaitable>> {
        self.operation_awaitable(py, JobOperation::Cancel)
    }

    fn wait_async(&self, py: Python<'_>) -> PyResult<Py<PyStreamingJobAwaitable>> {
        self.operation_awaitable(py, JobOperation::Wait)
    }

    fn __repr__(&self) -> String {
        self.job().map_or_else(
            |_| "<calc_flow._native._StreamingJob cleared=True>".into(),
            |job| {
                format!(
                    "<calc_flow._native._StreamingJob id={} state={}>",
                    job.id(),
                    job_state_name(job.status().state)
                )
            },
        )
    }

    #[allow(clippy::needless_pass_by_value)]
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for root in self.roots.lock().iter() {
            visit.call(root.object())?;
        }
        if let Some(context) = self.context.lock().as_ref() {
            context.traverse(&visit)?;
        }
        Ok(())
    }

    fn __clear__(&self) {
        drop(self.inner.lock().take());
        self.roots.lock().clear();
    }

    fn _release_roots(&self) {
        self.roots.lock().clear();
        drop(self.context.lock().take());
    }
}

impl PyStreamingJob {
    fn operation_awaitable(
        &self,
        py: Python<'_>,
        operation: JobOperation,
    ) -> PyResult<Py<PyStreamingJobAwaitable>> {
        Py::new(
            py,
            PyStreamingJobAwaitable {
                inner: self.job()?,
                awaits: Arc::clone(&self.awaits),
                operation,
                started: AtomicBool::new(false),
            },
        )
    }
}

#[pymethods]
impl PyStreamingJobAwaitable {
    fn __await__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        if self.started.swap(true, Ordering::AcqRel) {
            return Err(PyRuntimeError::new_err(
                "streaming job awaitable has already been awaited",
            ));
        }
        let job = Arc::clone(&self.inner);
        let awaits = Arc::clone(&self.awaits);
        let observer = match self.operation {
            JobOperation::TriggerCheckpoint => persistent_future(py, async move {
                job.trigger_checkpoint()
                    .await
                    .map(calc_flow::Epoch::as_u64)
                    .map_err(streaming_py_err)
            })?,
            JobOperation::Shutdown => persistent_future(py, async move {
                let outcome = job.shutdown().await;
                awaits.wait_idle().await;
                Python::attach(|py| job_outcome_to_py(py, &outcome).map(Bound::unbind))
            })?,
            JobOperation::Cancel => persistent_future(py, async move {
                let outcome = job.cancel().await;
                awaits.wait_idle().await;
                Python::attach(|py| job_outcome_to_py(py, &outcome).map(Bound::unbind))
            })?,
            JobOperation::Wait => observer_result_future(py, async move {
                let outcome = job.wait().await;
                awaits.wait_idle().await;
                Python::attach(|py| job_outcome_to_py(py, &outcome).map(Bound::unbind))
            })?,
        };
        resolved_observer_await(py, observer)
    }
}

fn resolved_observer_await<'py>(
    py: Python<'py>,
    observer: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let resolver = OBSERVER_RESULT_RESOLVER.get_or_try_init(py, || {
        let namespace = PyDict::new(py);
        // Cancellation tracebacks must release an undelivered job's completed future.
        py.run(
            pyo3::ffi::c_str!(
                "async def resolve_observer_result(observer):\n    try:\n        succeeded, value = await observer\n    finally:\n        observer = None\n    if succeeded:\n        return value\n    try:\n        raise value\n    except BaseException as error:\n        BaseException.__context__.__set__(error, None)\n        raise"
            ),
            Some(&namespace),
            Some(&namespace),
        )?;
        namespace
            .get_item("resolve_observer_result")?
            .ok_or_else(|| {
                PyRuntimeError::new_err(
                    "failed to initialize streaming observer resolver",
                )
            })
            .map(Bound::unbind)
    })?;
    resolver
        .bind(py)
        .call1((observer,))?
        .call_method0("__await__")
}

fn observer_result_future<'py, F, T>(py: Python<'py>, future: F) -> PyResult<Bound<'py, PyAny>>
where
    F: Future<Output = PyResult<T>> + Send + 'static,
    T: for<'a> IntoPyObject<'a> + Send + 'static,
{
    pyo3_async_runtimes::tokio::future_into_py(py, async move {
        let result = future.await;
        Python::attach(|py| match result {
            Ok(value) => py_tuple!(py, [true, value]).map(Bound::unbind),
            Err(error) => py_tuple!(py, [false, error.value(py)]).map(Bound::unbind),
        })
    })
}

fn persistent_future<'py, F, T>(py: Python<'py>, future: F) -> PyResult<Bound<'py, PyAny>>
where
    F: Future<Output = PyResult<T>> + Send + 'static,
    T: for<'a> IntoPyObject<'a> + Send + 'static,
{
    let (sender, receiver) = tokio::sync::oneshot::channel();
    let observer = observer_result_future(py, async move {
        receiver
            .await
            .map_err(|_| internal_streaming_py_err("streaming lifecycle task failed"))?
    })?;
    pyo3_async_runtimes::tokio::get_runtime().spawn(async move {
        let result = future.await;
        let _ = sender.send(result);
    });
    Ok(observer)
}

fn streaming_py_err(error: calc_flow::CalcFlowError) -> PyErr {
    match error {
        calc_flow::CalcFlowError::Streaming(error) => streaming_error_to_py_err(&error),
        _ => internal_streaming_py_err("streaming runtime failed"),
    }
}

fn streaming_error_to_py_err(error: &calc_flow::StreamingError) -> PyErr {
    let fields = SafeStreamingErrorFields::from_streaming(error);
    let checkpoint_publication_unknown =
        error.category() == calc_flow::StreamingErrorCategory::CheckpointPublicationUnknown;
    structured_streaming_py_err(fields, checkpoint_publication_unknown)
}

fn internal_streaming_py_err(message: &str) -> PyErr {
    structured_streaming_py_err(SafeStreamingErrorFields::internal(message), false)
}

fn structured_streaming_py_err(
    fields: SafeStreamingErrorFields,
    checkpoint_publication_unknown: bool,
) -> PyErr {
    let fallback_message = fields.message.clone();
    Python::attach(|py| -> PyResult<PyErr> {
        let exception_type = if checkpoint_publication_unknown {
            checkpoint_publication_unknown_error_type(py)?
        } else {
            streaming_runtime_error_type(py)?
        };
        let exception = PyErr::from_type(exception_type, fallback_message.clone());
        let values = py_tuple!(
            py,
            [
                fields.category,
                fields.reason_code,
                fields.message,
                fields.job_id,
                fields.epoch,
                fields.checkpoint_phase,
                fields.component_kind,
                fields.component_id,
                fields.diagnostic_id,
                fields.position,
            ]
        )?;
        exception
            .value(py)
            .setattr(NATIVE_EXCEPTION_STORAGE, values)?;
        exception.set_cause(py, None);
        Ok(exception)
    })
    .unwrap_or_else(|_| crate::error::CalcFlowError::new_err(fallback_message))
}

fn streaming_runtime_error_type(py: Python<'_>) -> PyResult<Bound<'_, PyType>> {
    STREAMING_RUNTIME_ERROR_TYPE
        .get_or_try_init(py, || {
            let namespace = structured_exception_namespace(py)?;
            create_exception_type(
                py,
                "StreamingRuntimeError",
                &py.get_type::<crate::error::CalcFlowError>(),
                namespace,
            )
        })
        .map(|exception_type| exception_type.bind(py).clone())
}

fn checkpoint_publication_unknown_error_type(py: Python<'_>) -> PyResult<Bound<'_, PyType>> {
    CHECKPOINT_PUBLICATION_UNKNOWN_ERROR_TYPE
        .get_or_try_init(py, || {
            let namespace = PyDict::new(py);
            namespace.set_item("__slots__", PyTuple::empty(py))?;
            create_exception_type(
                py,
                "CheckpointPublicationUnknownError",
                &streaming_runtime_error_type(py)?,
                namespace,
            )
        })
        .map(|exception_type| exception_type.bind(py).clone())
}

fn create_exception_type(
    py: Python<'_>,
    name: &str,
    base: &Bound<'_, PyType>,
    namespace: Bound<'_, PyDict>,
) -> PyResult<Py<PyType>> {
    namespace.set_item("__module__", "calc_flow._native")?;
    let bases = PyTuple::new(py, [base])?;
    py.import("builtins")?
        .getattr("type")?
        .call1((name, bases, namespace))?
        .cast_into::<PyType>()
        .map(Bound::unbind)
        .map_err(Into::into)
}

fn structured_exception_namespace(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let namespace = PyDict::new(py);
    set_exception_storage_slot(py, &namespace)?;
    set_exception_attribute_guards(py, &namespace)?;
    for (index, field) in SAFE_EXCEPTION_FIELDS.into_iter().enumerate() {
        set_exception_field_property(py, &namespace, field, index)?;
    }
    set_exception_storage_property(py, &namespace)?;
    Ok(namespace)
}

fn set_exception_storage_slot(py: Python<'_>, namespace: &Bound<'_, PyDict>) -> PyResult<()> {
    namespace.set_item("__slots__", PyTuple::new(py, [NATIVE_EXCEPTION_STORAGE])?)
}

fn set_exception_attribute_guards(py: Python<'_>, namespace: &Bound<'_, PyDict>) -> PyResult<()> {
    let property = py.import("builtins")?.getattr("property")?;
    namespace.set_item("__setattr__", property.call1((exception_setattr(py)?,))?)?;
    namespace.set_item("__delattr__", property.call1((exception_delattr(py)?,))?)
}

fn set_exception_field_property(
    py: Python<'_>,
    namespace: &Bound<'_, PyDict>,
    field: &str,
    index: usize,
) -> PyResult<()> {
    let getter = exception_field_getter(py, index)?;
    set_exception_property(py, namespace, field, &getter)
}

fn set_exception_storage_property(py: Python<'_>, namespace: &Bound<'_, PyDict>) -> PyResult<()> {
    let getter = exception_storage_getter(py)?;
    set_exception_property(py, namespace, SAFE_EXCEPTION_STORAGE, &getter)
}

fn set_exception_property(
    py: Python<'_>,
    namespace: &Bound<'_, PyDict>,
    name: &str,
    getter: &Bound<'_, PyCFunction>,
) -> PyResult<()> {
    let property = py.import("builtins")?.getattr("property")?;
    namespace.set_item(name, property.call1((getter,))?)
}

fn is_exception_storage_name(name: &Bound<'_, PyAny>) -> PyResult<bool> {
    #[cfg(any(feature = "legacy-python", not(Py_3_13)))]
    {
        Ok(name.extract::<String>()? == NATIVE_EXCEPTION_STORAGE)
    }
    #[cfg(all(not(feature = "legacy-python"), Py_3_13))]
    {
        Ok(name.extract::<&str>()? == NATIVE_EXCEPTION_STORAGE)
    }
}

fn exception_setattr(py: Python<'_>) -> PyResult<Bound<'_, PyCFunction>> {
    PyCFunction::new_closure(py, None, None, move |args, _kwargs| {
        let instance = args.get_item(0)?.unbind();
        PyCFunction::new_closure(args.py(), None, None, move |args, _kwargs| {
            let instance = instance.bind(args.py());
            let name = args.get_item(0)?;
            if is_exception_storage_name(&name)?
                && instance.getattr(NATIVE_EXCEPTION_STORAGE).is_ok()
            {
                return Err(pyo3::exceptions::PyAttributeError::new_err(
                    "native safe exception backing is read-only",
                ));
            }
            let value = args.get_item(1)?;
            args.py()
                .get_type::<pyo3::exceptions::PyBaseException>()
                .getattr("__setattr__")?
                .call1((instance, name, value))
                .map(Bound::unbind)
        })
        .map(Bound::unbind)
    })
}

fn exception_delattr(py: Python<'_>) -> PyResult<Bound<'_, PyCFunction>> {
    PyCFunction::new_closure(py, None, None, move |args, _kwargs| {
        let instance = args.get_item(0)?.unbind();
        PyCFunction::new_closure(args.py(), None, None, move |args, _kwargs| {
            let instance = instance.bind(args.py());
            let name = args.get_item(0)?;
            if is_exception_storage_name(&name)? {
                return Err(pyo3::exceptions::PyAttributeError::new_err(
                    "native safe exception backing is read-only",
                ));
            }
            args.py()
                .get_type::<pyo3::exceptions::PyBaseException>()
                .getattr("__delattr__")?
                .call1((instance, name))
                .map(Bound::unbind)
        })
        .map(Bound::unbind)
    })
}

fn exception_field_getter(py: Python<'_>, index: usize) -> PyResult<Bound<'_, PyCFunction>> {
    PyCFunction::new_closure(py, None, None, move |args, _kwargs| {
        let instance = args.get_item(0)?;
        instance
            .getattr(NATIVE_EXCEPTION_STORAGE)?
            .get_item(index)
            .map(Bound::unbind)
    })
}

fn exception_storage_getter(py: Python<'_>) -> PyResult<Bound<'_, PyCFunction>> {
    PyCFunction::new_closure(py, None, None, move |args, _kwargs| {
        let instance = args.get_item(0)?;
        let values = instance.getattr(NATIVE_EXCEPTION_STORAGE)?;
        let fields = PyDict::new(args.py());
        for (index, field) in SAFE_EXCEPTION_FIELDS.into_iter().enumerate() {
            fields.set_item(field, values.get_item(index)?)?;
        }
        args.py()
            .import("types")?
            .getattr("MappingProxyType")?
            .call1((fields,))
            .map(Bound::unbind)
    })
}

fn job_outcome_to_py<'py>(
    py: Python<'py>,
    outcome: &calc_flow::JobOutcome,
) -> PyResult<Bound<'py, PyDict>> {
    let value = PyDict::new(py);
    value.set_item("state", job_state_name(outcome.state))?;
    value.set_item("cause", terminal_cause_name(outcome.cause))?;
    value.set_item(
        "completed_epoch",
        outcome.completed_epoch.map(calc_flow::Epoch::as_u64),
    )?;
    let errors = outcome
        .errors
        .iter()
        .map(|error| streaming_error_value_to_py(py, error).map(Bound::unbind))
        .collect::<PyResult<Vec<_>>>()?;
    value.set_item("errors", PyTuple::new(py, errors)?)?;
    Ok(value)
}

fn streaming_error_value_to_py<'py>(
    py: Python<'py>,
    error: &calc_flow::StreamingError,
) -> PyResult<Bound<'py, PyDict>> {
    let value = PyDict::new(py);
    set_py_items!(value, {
        "category" => streaming_error_category_name(error.category()),
        "reason_code" => error.reason_code().and_then(streaming_failure_reason_name),
        "message" => error.message(),
        "job_id" => error.job_id(),
        "epoch" => error.epoch().map(calc_flow::Epoch::as_u64),
        "checkpoint_phase" => error.checkpoint_phase().map(checkpoint_phase_name),
        "component_kind" => error.component_kind().map(component_kind_name),
        "component_id" => error.component_id(),
        "diagnostic_id" => error.diagnostic_id(),
        "position" => error.position(),
    });
    Ok(value)
}

fn job_status_to_py<'py>(
    py: Python<'py>,
    status: &calc_flow::JobStatus,
) -> PyResult<Bound<'py, PyDict>> {
    let value = PyDict::new(py);
    set_py_items!(value, {
        "job_id" => status.job_id,
        "state" => job_state_name(status.state),
        "terminal_cause" => status.terminal_cause.map(terminal_cause_name),
        "delivery" => delivery_status_to_py(py, &status.delivery)?,
        "task_count" => status.task_count,
        "task_errors" => status.task_errors,
        "metrics_overflowed" => status.metrics_overflowed,
        "watermark_micros" => status.watermark.map(calc_flow::EventTime::as_micros),
        "edges" => edge_status_to_py(py, &status.edges)?,
        "sources" => source_status_to_py(py, &status.sources)?,
        "operators" => operator_status_to_py(py, &status.operators)?,
        "sinks" => sink_status_to_py(py, &status.sinks)?,
        "checkpoint" => checkpoint_status_to_py(py, &status.checkpoint)?,
    });
    Ok(value)
}

/// Projects the per-node Join status mapping (api note "Payload-free Join
/// status").
fn stream_join_status_to_py<'py>(
    py: Python<'py>,
    statuses: &BTreeMap<String, calc_flow::StreamJoinStatus>,
) -> PyResult<Bound<'py, PyDict>> {
    let values = PyDict::new(py);
    for (node_id, status) in statuses {
        values.set_item(node_id, stream_join_status_value_to_py(py, status)?)?;
    }
    Ok(values)
}

fn rolling_metrics_to_py<'py>(
    py: Python<'py>,
    statuses: &BTreeMap<String, calc_flow::RollingMetrics>,
) -> PyResult<Bound<'py, PyDict>> {
    let values = PyDict::new(py);
    for (node_id, status) in statuses {
        let value = PyDict::new(py);
        set_py_items!(value, {
            "data" => rolling_callback_to_py(py, &status.data)?,
            "watermark" => rolling_callback_to_py(py, &status.watermark)?,
            "end" => rolling_callback_to_py(py, &status.end)?,
            "overflowed" => status.overflowed,
        });
        values.set_item(node_id, value)?;
    }
    Ok(values)
}

fn rolling_callback_to_py<'py>(
    py: Python<'py>,
    status: &calc_flow::RollingCallbackMetrics,
) -> PyResult<Bound<'py, PyDict>> {
    let value = PyDict::new(py);
    set_py_items!(value, {
        "started" => status.started,
        "succeeded" => status.succeeded,
        "failed" => status.failed,
        "cancelled" => status.cancelled,
        "interrupted" => status.interrupted,
        "callback_duration_ns" => status.callback_duration.as_nanos(),
        "input_validation_duration_ns" => status.input_validation_duration.as_nanos(),
        "ordering_proof_duration_ns" => status.ordering_proof_duration.as_nanos(),
        "entity_resolution_duration_ns" => status.entity_resolution_duration.as_nanos(),
        "state_preparation_duration_ns" => status.state_preparation_duration.as_nanos(),
        "numeric_update_duration_ns" => status.numeric_update_duration.as_nanos(),
        "history_maintenance_duration_ns" => status.history_maintenance_duration.as_nanos(),
        "arrow_output_duration_ns" => status.arrow_output_duration.as_nanos(),
        "budget_preparation_duration_ns" => status.budget_preparation_duration.as_nanos(),
        "send_wait_duration_ns" => status.send_wait_duration.as_nanos(),
        "other_duration_ns" => status.other_duration.as_nanos(),
        "input_rows" => status.input_rows,
        "order_proof_rows" => status.order_proof_rows,
        "resolved_rows" => status.resolved_rows,
        "touched_entities" => status.touched_entities,
        "copied_entities" => status.copied_entities,
        "numeric_rows" => status.numeric_rows,
        "numeric_lanes_started" => status.numeric_lanes_started,
        "numeric_parallel_rows" => status.numeric_parallel_rows,
        "history_charge_scalar_rows" => status.history_charge_scalar_rows,
        "history_charge_columnar_chunks" => status.history_charge_columnar_chunks,
        "history_append_rows_prepared" => status.history_append_rows_prepared,
        "history_evict_rows_prepared" => status.history_evict_rows_prepared,
        "numeric_serial_calls" => status.numeric_serial_calls,
        "numeric_general_calls" => status.numeric_general_calls,
        "numeric_parallel_calls" => status.numeric_parallel_calls,
        "parallel_fallback_no_work_client" => status.parallel_fallback_no_work_client,
        "parallel_fallback_small_batch" => status.parallel_fallback_small_batch,
        "parallel_fallback_unsupported_plan" => status.parallel_fallback_unsupported_plan,
        "parallel_fallback_cpu_limit" => status.parallel_fallback_cpu_limit,
        "parallel_fallback_prepared_ineligible" => status.parallel_fallback_prepared_ineligible,
        "parallel_fallback_lane_partition_rejected" => status.parallel_fallback_lane_partition_rejected,
        "parallel_fallback_owner_busy" => status.parallel_fallback_owner_busy,
        "parallel_fallback_owner_already_used" => status.parallel_fallback_owner_already_used,
        "parallel_fallback_generation_exhausted" => status.parallel_fallback_generation_exhausted,
        "parallel_fallback_scratch_unrepresentable" => status.parallel_fallback_scratch_unrepresentable,
        "history_rows_materialized" => status.history_rows_materialized,
        "scalar_value_conversions" => status.scalar_value_conversions,
        "output_rows_prepared" => status.output_rows_prepared,
        "output_chunks_prepared" => status.output_chunks_prepared,
    });
    let serialized = serde_json::to_value(status).map_err(|error| {
        PyRuntimeError::new_err(format!("rolling metrics serialization failed: {error}"))
    })?;
    copy_decay_work_to_py(py, &value, &serialized)?;
    Ok(value)
}

fn copy_decay_work_to_py(
    py: Python<'_>,
    target: &Bound<'_, PyDict>,
    serialized: &serde_json::Value,
) -> PyResult<()> {
    if let Some(work) = serialized.get("_decay_work") {
        target.set_item(
            "_decay_work",
            crate::config::json_to_python(py, &work.to_string())?,
        )?;
    }
    Ok(())
}

fn stream_join_status_value_to_py<'py>(
    py: Python<'py>,
    status: &calc_flow::StreamJoinStatus,
) -> PyResult<Bound<'py, PyDict>> {
    let value = PyDict::new(py);
    set_py_items!(value, {
        "left" => stream_join_side_to_py(py, &status.left)?,
        "right" => stream_join_side_to_py(py, &status.right)?,
        "emitted_match_rows" => status.emitted_match_rows,
        "state_limit_failures" => status.state_limit_failures,
        "match_limit_failures" => status.match_limit_failures,
    });
    Ok(value)
}

fn stream_asof_status_to_py<'py>(
    py: Python<'py>,
    statuses: &BTreeMap<String, calc_flow::StreamAsofJoinStatus>,
) -> PyResult<Bound<'py, PyDict>> {
    let values = PyDict::new(py);
    for (node_id, status) in statuses {
        values.set_item(node_id, stream_asof_status_value_to_py(py, status)?)?;
    }
    Ok(values)
}

fn stream_asof_status_value_to_py<'py>(
    py: Python<'py>,
    status: &calc_flow::StreamAsofJoinStatus,
) -> PyResult<Bound<'py, PyDict>> {
    let value = PyDict::new(py);
    set_py_items!(value, {
        "left" => stream_asof_side_to_py(py, &status.left)?,
        "right" => stream_asof_side_to_py(py, &status.right)?,
        "pending_left_rows" => status.pending_left_rows,
        "retained_right_rows" => status.retained_right_rows,
        "identity_only_rows" => status.identity_only_rows,
        "state_rows" => status.state_rows,
        "state_bytes" => status.state_bytes,
        "emitted_left_rows" => status.emitted_left_rows,
        "matched_rows" => status.matched_rows,
        "unmatched_rows" => status.unmatched_rows,
        "evicted_right_rows" => status.evicted_right_rows,
        "state_limit_failures" => status.state_limit_failures,
        "workspace_limit_failures" => status.workspace_limit_failures,
        "output_limit_failures" => status.output_limit_failures,
        "output_watermark_micros" => status.output_watermark_micros.map(calc_flow::EventTime::as_micros),
    });
    Ok(value)
}

fn stream_asof_side_to_py<'py>(
    py: Python<'py>,
    side: &calc_flow::StreamAsofJoinSideStatus,
) -> PyResult<Bound<'py, PyDict>> {
    let value = PyDict::new(py);
    set_py_items!(value, {
        "accepted_rows" => side.accepted_rows,
        "late_rows" => side.late_rows,
        "duplicate_rows" => side.duplicate_rows,
        "watermark_micros" => side.watermark_micros.map(calc_flow::EventTime::as_micros),
        "idle" => side.idle,
        "ended" => side.ended,
    });
    Ok(value)
}

fn stream_join_side_to_py<'py>(
    py: Python<'py>,
    side: &calc_flow::StreamJoinSideStatus,
) -> PyResult<Bound<'py, PyDict>> {
    let value = PyDict::new(py);
    set_py_items!(value, {
        "retained_rows" => side.retained_rows,
        "retained_bytes" => side.retained_bytes,
        "evicted_rows" => side.evicted_rows,
        "late_rows" => side.late_rows,
        "late_affected_batches" => side.late_affected_batches,
        "max_lateness_micros" => side.max_lateness.map(duration_micros),
        "null_event_time_rows" => side.null_event_time_rows,
        "null_key_rows" => side.null_key_rows,
        "watermark_micros" => side.watermark_micros.map(calc_flow::EventTime::as_micros),
        "idle" => side.idle,
        "ended" => side.ended,
    });
    Ok(value)
}

fn delivery_status_to_py<'py>(
    py: Python<'py>,
    statuses: &BTreeMap<String, calc_flow::OutputDeliveryStatus>,
) -> PyResult<Bound<'py, PyDict>> {
    let values = PyDict::new(py);
    for (output_id, status) in statuses {
        let value = PyDict::new(py);
        value.set_item("requested", delivery_guarantee_name(status.requested))?;
        value.set_item("effective", delivery_guarantee_name(status.effective))?;
        values.set_item(output_id, value)?;
    }
    Ok(values)
}

fn edge_status_to_py<'py>(
    py: Python<'py>,
    statuses: &BTreeMap<String, calc_flow::EdgeStatus>,
) -> PyResult<Bound<'py, PyDict>> {
    let values = PyDict::new(py);
    for (edge_id, status) in statuses {
        let value = PyDict::new(py);
        set_py_items!(value, {
            "current_envelopes" => status.current_envelopes,
            "current_rows" => status.current_rows,
            "current_bytes" => status.current_bytes,
            "high_water_envelopes" => status.high_water_envelopes,
            "high_water_rows" => status.high_water_rows,
            "high_water_bytes" => status.high_water_bytes,
            "blocked_sends" => status.blocked_sends,
            "blocked_duration_micros" => duration_micros(status.blocked_duration),
            "envelope_limit" => status.envelope_limit,
            "row_limit" => status.row_limit,
            "byte_limit" => status.byte_limit,
        });
        values.set_item(edge_id, value)?;
    }
    Ok(values)
}

fn source_status_to_py<'py>(
    py: Python<'py>,
    statuses: &BTreeMap<String, calc_flow::SourceStatus>,
) -> PyResult<Bound<'py, PyDict>> {
    let values = PyDict::new(py);
    for (source_id, status) in statuses {
        let value = PyDict::new(py);
        set_py_items!(value, {
            "replay_positioning" => replay_positioning_name(status.replay_positioning),
            "delivery" => source_delivery_name(status.delivery),
            "max_batch_rows" => status.max_batch_rows,
            "max_batch_bytes" => status.max_batch_bytes,
            "next_sequence" => status.next_sequence,
            "ended" => status.ended,
            "polls" => status.polls,
            "data_batches" => status.data_batches,
            "data_rows" => status.data_rows,
            "data_bytes" => status.data_bytes,
            "fanned_out_batches" => status.fanned_out_batches,
            "fanned_out_rows" => status.fanned_out_rows,
            "fanned_out_bytes" => status.fanned_out_bytes,
            "errors" => status.errors,
        });
        values.set_item(source_id, value)?;
    }
    Ok(values)
}

fn operator_status_to_py<'py>(
    py: Python<'py>,
    statuses: &BTreeMap<String, calc_flow::OperatorStatus>,
) -> PyResult<Bound<'py, PyDict>> {
    let values = PyDict::new(py);
    for (operator_id, status) in statuses {
        let value = PyDict::new(py);
        set_py_items!(value, {
            "input_batches" => status.input_batches,
            "input_rows" => status.input_rows,
            "input_bytes" => status.input_bytes,
            "fanned_out_batches" => status.fanned_out_batches,
            "fanned_out_rows" => status.fanned_out_rows,
            "fanned_out_bytes" => status.fanned_out_bytes,
            "processing_duration_micros" => duration_micros(status.processing_duration),
            "watermark_processing_duration_micros" => duration_micros(status.watermark_processing_duration),
            "errors" => status.errors,
            "ended" => status.ended,
            "late_rows" => status.late_rows,
            "late_affected_batches" => status.late_affected_batches,
            "max_lateness_micros" => status.max_lateness.map(duration_micros),
            "null_event_time_rows" => status.null_event_time_rows,
            "null_event_time_batches" => status.null_event_time_batches,
            "datafusion_runtime_created" => status.datafusion_runtime_created,
        });
        values.set_item(operator_id, value)?;
    }
    Ok(values)
}

fn sink_status_to_py<'py>(
    py: Python<'py>,
    statuses: &BTreeMap<String, calc_flow::SinkStatus>,
) -> PyResult<Bound<'py, PyDict>> {
    let values = PyDict::new(py);
    for (sink_id, status) in statuses {
        let value = PyDict::new(py);
        set_py_items!(value, {
            "output_id" => &status.output_id,
            "effective_delivery" => sink_delivery_to_py(py, &status.effective_delivery)?,
            "delivered_batches" => status.delivered_batches,
            "delivered_rows" => status.delivered_rows,
            "delivered_bytes" => status.delivered_bytes,
            "write_duration_micros" => duration_micros(status.write_duration),
            "errors" => status.errors,
            "ended" => status.ended,
        });
        values.set_item(sink_id, value)?;
    }
    Ok(values)
}

fn checkpoint_status_to_py<'py>(
    py: Python<'py>,
    status: &calc_flow::CheckpointStatus,
) -> PyResult<Bound<'py, PyDict>> {
    let value = PyDict::new(py);
    set_py_items!(value, {
        "current_epoch" => status.current_epoch.map(calc_flow::Epoch::as_u64),
        "phase" => status.phase.map(checkpoint_phase_name),
        "terminal" => status.terminal,
        "source_acks" => status.source_acks,
        "expected_sources" => status.expected_sources,
        "operator_acks" => status.operator_acks,
        "expected_operators" => status.expected_operators,
        "sink_precommit_acks" => status.sink_precommit_acks,
        "expected_sink_precommits" => status.expected_sink_precommits,
        "sink_commit_acks" => status.sink_commit_acks,
        "expected_sink_commits" => status.expected_sink_commits,
        "elapsed_micros" => status.elapsed.map(duration_micros),
        "last_completed_epoch" => status.last_completed_epoch.map(calc_flow::Epoch::as_u64),
        "installed_unknown_epoch" => status.installed_unknown_epoch.map(calc_flow::Epoch::as_u64),
        "failure_category" => status.failure_category.map(streaming_error_category_name),
        "runtime_config_changed" => status.runtime_config_changed,
    });
    Ok(value)
}

fn sink_delivery_to_py<'py>(
    py: Python<'py>,
    delivery: &calc_flow::SinkDelivery,
) -> PyResult<Bound<'py, PyDict>> {
    let value = PyDict::new(py);
    match delivery {
        calc_flow::SinkDelivery::Ordinary => value.set_item("kind", "ordinary")?,
        calc_flow::SinkDelivery::EpochIdempotent {
            mechanism,
            retention,
        } => {
            value.set_item("kind", "epoch_idempotent")?;
            value.set_item("mechanism", mechanism)?;
            value.set_item(
                "retention",
                match retention {
                    calc_flow::RetentionClass::Bounded => "bounded",
                    calc_flow::RetentionClass::Unbounded => "unbounded",
                },
            )?;
        }
        calc_flow::SinkDelivery::Transactional => {
            value.set_item("kind", "transactional")?;
        }
    }
    Ok(value)
}

const fn duration_micros(duration: Duration) -> u128 {
    duration.as_micros()
}

const fn job_state_name(state: calc_flow::JobState) -> &'static str {
    match state {
        calc_flow::JobState::Running => "running",
        calc_flow::JobState::Draining => "draining",
        calc_flow::JobState::Completed => "completed",
        calc_flow::JobState::Cancelled => "cancelled",
        calc_flow::JobState::Failed => "failed",
        calc_flow::JobState::RecoveryRequired => "recovery_required",
    }
}

const fn terminal_cause_name(cause: calc_flow::TerminalCause) -> &'static str {
    match cause {
        calc_flow::TerminalCause::NaturalEnd => "natural_end",
        calc_flow::TerminalCause::GracefulShutdown => "graceful_shutdown",
        calc_flow::TerminalCause::ExplicitCancel => "explicit_cancel",
        calc_flow::TerminalCause::DeadlineExceeded => "deadline_exceeded",
        calc_flow::TerminalCause::Failure => "failure",
    }
}

const fn streaming_error_category_name(
    category: calc_flow::StreamingErrorCategory,
) -> &'static str {
    match category {
        calc_flow::StreamingErrorCategory::Validation => "validation",
        calc_flow::StreamingErrorCategory::Compile => "compile",
        calc_flow::StreamingErrorCategory::Conflict => "conflict",
        calc_flow::StreamingErrorCategory::Cancelled => "cancelled",
        calc_flow::StreamingErrorCategory::CheckpointTimeout => "checkpoint_timeout",
        calc_flow::StreamingErrorCategory::CheckpointMismatch => "checkpoint_mismatch",
        calc_flow::StreamingErrorCategory::CheckpointPublicationUnknown => {
            "checkpoint_publication_unknown"
        }
        calc_flow::StreamingErrorCategory::Io => "io",
        calc_flow::StreamingErrorCategory::Operator => "operator",
        calc_flow::StreamingErrorCategory::Connector => "connector",
        calc_flow::StreamingErrorCategory::TaskPanicked => "task_panicked",
        calc_flow::StreamingErrorCategory::Internal => "internal",
    }
}

const fn streaming_failure_reason_name(
    reason: calc_flow::StreamingFailureReason,
) -> Option<&'static str> {
    match reason {
        calc_flow::StreamingFailureReason::StateBudgetExceeded => Some("state_budget_exceeded"),
        calc_flow::StreamingFailureReason::JoinStateLimitExceeded => {
            Some("join_state_limit_exceeded")
        }
        calc_flow::StreamingFailureReason::JoinMatchLimitExceeded => {
            Some("join_match_limit_exceeded")
        }
        calc_flow::StreamingFailureReason::JoinCounterOverflow => Some("join_counter_overflow"),
        calc_flow::StreamingFailureReason::JoinTimeConversionFailed => {
            Some("join_time_conversion_failed")
        }
        calc_flow::StreamingFailureReason::AsofInvalidInput => Some("asof_invalid_input"),
        calc_flow::StreamingFailureReason::AsofDuplicateIdentity => Some("asof_duplicate_identity"),
        calc_flow::StreamingFailureReason::AsofLateRow => Some("asof_late_row"),
        calc_flow::StreamingFailureReason::AsofStateLimitExceeded => {
            Some("asof_state_limit_exceeded")
        }
        calc_flow::StreamingFailureReason::AsofWorkspaceLimitExceeded => {
            Some("asof_workspace_limit_exceeded")
        }
        calc_flow::StreamingFailureReason::AsofOutputLimitExceeded => {
            Some("asof_output_limit_exceeded")
        }
        calc_flow::StreamingFailureReason::AsofCounterOverflow => Some("asof_counter_overflow"),
        calc_flow::StreamingFailureReason::AsofProtocolError => Some("asof_protocol_error"),
        _ => None,
    }
}

const fn checkpoint_phase_name(phase: calc_flow::CheckpointPhase) -> &'static str {
    match phase {
        calc_flow::CheckpointPhase::Requested => "requested",
        calc_flow::CheckpointPhase::SourcesCut => "sources_cut",
        calc_flow::CheckpointPhase::OperatorsSnapshotted => "operators_snapshotted",
        calc_flow::CheckpointPhase::SinksPrecommitted => "sinks_precommitted",
        calc_flow::CheckpointPhase::ManifestInstalled => "manifest_installed",
        calc_flow::CheckpointPhase::ManifestDurable => "manifest_durable",
        calc_flow::CheckpointPhase::SinksCommitted => "sinks_committed",
        calc_flow::CheckpointPhase::Completed => "completed",
    }
}

const fn component_kind_name(kind: calc_flow::ComponentKind) -> &'static str {
    match kind {
        calc_flow::ComponentKind::Job => "job",
        calc_flow::ComponentKind::Edge => "edge",
        calc_flow::ComponentKind::Source => "source",
        calc_flow::ComponentKind::Operator => "operator",
        calc_flow::ComponentKind::Sink => "sink",
        calc_flow::ComponentKind::Checkpoint => "checkpoint",
    }
}

const fn replay_positioning_name(capability: calc_flow::ReplayPositioning) -> &'static str {
    match capability {
        calc_flow::ReplayPositioning::ExactPauseReportAndSeek => "exact_pause_report_and_seek",
        calc_flow::ReplayPositioning::Unsupported => "unsupported",
    }
}

const fn source_delivery_name(capability: calc_flow::SourceDeliveryCapability) -> &'static str {
    match capability {
        calc_flow::SourceDeliveryCapability::Lossless => "lossless",
        calc_flow::SourceDeliveryCapability::Lossy => "lossy",
    }
}

const fn delivery_guarantee_name(guarantee: calc_flow::DeliveryGuarantee) -> &'static str {
    match guarantee {
        calc_flow::DeliveryGuarantee::BestEffort => "best_effort",
        calc_flow::DeliveryGuarantee::AtLeastOnce => "at_least_once",
        calc_flow::DeliveryGuarantee::ExactlyOnce => "exactly_once",
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    module.add_class::<PyManagedCheckpointRuntime>()?;
    module.add_class::<PyContinuousStreamingRunner>()?;
    module.add_class::<PyStreamingJob>()?;
    let streaming_runtime_error = streaming_runtime_error_type(py)?;
    module.add("StreamingRuntimeError", streaming_runtime_error)?;
    let checkpoint_publication_unknown = checkpoint_publication_unknown_error_type(py)?;
    module.add(
        "CheckpointPublicationUnknownError",
        checkpoint_publication_unknown,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::{
        collections::BTreeMap,
        ffi::CString,
        sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
    };

    use async_trait::async_trait;
    use calc_flow::{
        Batch, BatchKind, CalcFlowError, Cursor, EventTime, ExpressionOperator,
        ManagedCheckpointRuntime, NativeWatermarkCapability, OperatorMetadata, PipelineBuilder,
        Port, ReplayPositioning, Result, SinkBinding, SinkRecovery, SourceBinding,
        SourceCapabilities, SourceDeliveryCapability, SourceEvent, SourceSchema, StreamCollector,
        StreamExecutionPlan, StreamOperator, StreamOperatorContext, StreamOperatorLifecycle,
        StreamRequirements, StreamSink, StreamSource, StreamingRunner, TransactionalStreamSink,
        UdfRegistry,
    };
    use datafusion::arrow::{
        array::Int64Array,
        datatypes::{DataType, Field, Schema},
        record_batch::RecordBatch,
    };
    use pyo3::{
        Bound, Py, Python, pyclass, pymethods,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    use super::{
        PyContinuousStreamingRunner, PyManagedCheckpointRuntime, checked_static_array_shape,
    };
    use crate::{batch::PyBatch, pipeline::PyStreamExecutionPlan};

    #[test]
    fn test_compact_budget_native_pairs_and_parameter_validation() {
        Python::initialize();
        Python::attach(|py| {
            let config = PyDict::new(py);
            assert!(
                super::compact_state_budget_config(&config)
                    .unwrap()
                    .is_none()
            );
            config.set_item("sql_compact_state_max_groups", 8).unwrap();
            assert!(
                super::compact_state_budget_config(&config)
                    .unwrap_err()
                    .to_string()
                    .contains("supplied together")
            );
            config
                .set_item("sql_compact_state_max_bytes", 1 << 20)
                .unwrap();
            let budget = super::compact_state_budget_config(&config)
                .unwrap()
                .unwrap();
            assert_eq!((budget.max_rows(), budget.max_bytes()), (8, 1 << 20));
            config.del_item("sql_compact_state_max_groups").unwrap();
            assert!(super::compact_state_budget_config(&config).is_err());
            for field in [
                "sql_compact_state_max_groups",
                "sql_compact_state_max_bytes",
            ] {
                for value in ["True", "False", "1.5", "'8'", "0", "-1", "9007199254740992"] {
                    config.set_item("sql_compact_state_max_groups", 8).unwrap();
                    config
                        .set_item("sql_compact_state_max_bytes", 1 << 20)
                        .unwrap();
                    config
                        .set_item(
                            field,
                            py.eval(&CString::new(value).unwrap(), None, None).unwrap(),
                        )
                        .unwrap();
                    assert!(
                        super::compact_state_budget_config(&config).is_err(),
                        "{field}={value}"
                    );
                }
            }
        });
    }

    #[test]
    fn test_snapshot_budget_native_pairs_and_parameter_validation() {
        Python::initialize();
        Python::attach(|py| {
            let config = PyDict::new(py);
            assert!(
                super::snapshot_state_budget_config(&config)
                    .unwrap()
                    .is_none()
            );
            config.set_item("sql_snapshot_state_max_rows", 8).unwrap();
            assert!(
                super::snapshot_state_budget_config(&config)
                    .unwrap_err()
                    .to_string()
                    .contains("supplied together")
            );
            config
                .set_item("sql_snapshot_state_max_bytes", 1 << 20)
                .unwrap();
            let budget = super::snapshot_state_budget_config(&config)
                .unwrap()
                .unwrap();
            assert_eq!((budget.max_rows(), budget.max_bytes()), (8, 1 << 20));
            config.del_item("sql_snapshot_state_max_rows").unwrap();
            assert!(super::snapshot_state_budget_config(&config).is_err());
            for field in [
                "sql_snapshot_state_max_rows",
                "sql_snapshot_state_max_bytes",
            ] {
                for value in ["True", "False", "1.5", "'8'", "0", "-1", "9007199254740992"] {
                    config.set_item("sql_snapshot_state_max_rows", 8).unwrap();
                    config
                        .set_item("sql_snapshot_state_max_bytes", 1 << 20)
                        .unwrap();
                    config
                        .set_item(
                            field,
                            py.eval(&CString::new(value).unwrap(), None, None).unwrap(),
                        )
                        .unwrap();
                    assert!(
                        super::snapshot_state_budget_config(&config).is_err(),
                        "{field}={value}"
                    );
                }
            }
        });
    }

    #[test]
    fn benchmark_dispatch_trace_methods_follow_feature_gate() {
        Python::initialize();
        Python::attach(|py| {
            let class = py.get_type::<super::PyStreamingJob>();
            for name in [
                "_benchmark_start_join_cpu_trace",
                "_benchmark_mark_join_cpu_trace",
                "_benchmark_take_join_cpu_trace",
                "_benchmark_start_dispatch_trace",
                "_benchmark_take_dispatch_trace",
                "_benchmark_dispatch_frontier",
            ] {
                assert_eq!(
                    class.hasattr(name).unwrap(),
                    cfg!(feature = "benchmark-internals"),
                    "unexpected visibility for {name}",
                );
            }
            #[cfg(feature = "benchmark-internals")]
            {
                let cleared = Py::new(
                    py,
                    super::PyStreamingJob {
                        inner: parking_lot::Mutex::new(None),
                        roots: Arc::new(parking_lot::Mutex::new(Vec::new())),
                        awaits: Arc::new(crate::runtime::PythonAwaitRegistry::new()),
                        context: Arc::new(parking_lot::Mutex::new(None)),
                    },
                )
                .unwrap();
                let instance = cleared.bind(py);
                for error in [
                    instance
                        .call_method0("_benchmark_start_join_cpu_trace")
                        .unwrap_err(),
                    instance
                        .call_method1("_benchmark_mark_join_cpu_trace", ("ready_timer_start",))
                        .unwrap_err(),
                    instance
                        .call_method0("_benchmark_take_join_cpu_trace")
                        .unwrap_err(),
                    instance
                        .call_method0("_benchmark_start_dispatch_trace")
                        .unwrap_err(),
                    instance
                        .call_method0("_benchmark_take_dispatch_trace")
                        .unwrap_err(),
                    instance
                        .call_method1("_benchmark_dispatch_frontier", ("result",))
                        .unwrap_err(),
                ] {
                    assert!(error.is_instance_of::<pyo3::exceptions::PyRuntimeError>(py));
                    assert!(error.to_string().contains("StreamingJob has been cleared"));
                }
            }
        });
    }

    #[test]
    fn rolling_decay_private_work_mapping_preserves_ordinary_status_keys() {
        Python::initialize();
        Python::attach(|py| {
            let status = calc_flow::RollingCallbackMetrics::default();
            let ordinary = super::rolling_callback_to_py(py, &status).unwrap();
            assert!(!ordinary.contains("_decay_work").unwrap());
            let keys = ordinary.keys().to_string();
            let key_count = ordinary.len();
            super::copy_decay_work_to_py(py, &ordinary, &serde_json::json!({})).unwrap();
            assert_eq!(ordinary.keys().to_string(), keys);
            let work = serde_json::json!({"_decay_work": {
                "transitions": 3, "cache_copied_samples": 2,
                "reference_scan_samples": 6
            }});
            super::copy_decay_work_to_py(py, &ordinary, &work).unwrap();
            assert_eq!(ordinary.len(), key_count + 1);
            let mapped = ordinary.get_item("_decay_work").unwrap().unwrap();
            for (name, expected) in [
                ("transitions", 3_u64),
                ("cache_copied_samples", 2),
                ("reference_scan_samples", 6),
            ] {
                assert_eq!(
                    mapped.get_item(name).unwrap().extract::<u64>().unwrap(),
                    expected
                );
            }
        });
    }

    #[test]
    fn rolling_history_and_route_status_matches_native_integer_fields() {
        Python::initialize();
        Python::attach(|py| {
            let mut status = calc_flow::RollingCallbackMetrics::default();
            for (index, field) in [
                &mut status.history_charge_scalar_rows,
                &mut status.history_charge_columnar_chunks,
                &mut status.history_append_rows_prepared,
                &mut status.history_evict_rows_prepared,
                &mut status.numeric_serial_calls,
                &mut status.numeric_general_calls,
                &mut status.numeric_parallel_calls,
                &mut status.parallel_fallback_no_work_client,
                &mut status.parallel_fallback_small_batch,
                &mut status.parallel_fallback_unsupported_plan,
                &mut status.parallel_fallback_cpu_limit,
                &mut status.parallel_fallback_prepared_ineligible,
                &mut status.parallel_fallback_lane_partition_rejected,
                &mut status.parallel_fallback_owner_busy,
                &mut status.parallel_fallback_owner_already_used,
                &mut status.parallel_fallback_generation_exhausted,
                &mut status.parallel_fallback_scratch_unrepresentable,
            ]
            .into_iter()
            .enumerate()
            {
                *field = u64::MAX - u64::try_from(index).unwrap();
            }
            let expected = serde_json::to_value(&status).unwrap();
            let actual = super::rolling_callback_to_py(py, &status).unwrap();
            for (name, value) in expected.as_object().unwrap() {
                if let Some(expected) = value.as_u64() {
                    assert_eq!(
                        actual
                            .get_item(name)
                            .unwrap()
                            .unwrap()
                            .extract::<u64>()
                            .unwrap(),
                        expected,
                        "{name}"
                    );
                }
            }
        });
    }

    #[test]
    fn rolling_status_preserves_nanoseconds_full_integer_range_and_snapshots() {
        Python::initialize();
        Python::attach(|py| {
            let mut observation = calc_flow::RollingMetrics::default();
            observation.data.input_rows = u64::MAX;
            observation.data.numeric_lanes_started = u64::MAX - 1;
            observation.data.numeric_parallel_rows = u64::MAX - 2;
            observation.data.callback_duration = std::time::Duration::MAX;
            observation.end.callback_duration = std::time::Duration::from_nanos(1);
            observation.overflowed = true;
            let statuses = BTreeMap::from([("rolling".into(), observation)]);
            let values = super::rolling_metrics_to_py(py, &statuses).unwrap();
            let node = values.get_item("rolling").unwrap().unwrap();
            let data = node.get_item("data").unwrap();
            for (field, expected) in [
                ("input_rows", u64::MAX),
                ("numeric_lanes_started", u64::MAX - 1),
                ("numeric_parallel_rows", u64::MAX - 2),
            ] {
                assert_eq!(
                    data.get_item(field).unwrap().extract::<u64>().unwrap(),
                    expected
                );
            }
            assert_eq!(
                data.get_item("callback_duration_ns")
                    .unwrap()
                    .extract::<u128>()
                    .unwrap(),
                std::time::Duration::MAX.as_nanos()
            );
            assert_eq!(
                node.get_item("end")
                    .unwrap()
                    .get_item("callback_duration_ns")
                    .unwrap()
                    .extract::<u64>()
                    .unwrap(),
                1
            );
            assert!(
                node.get_item("overflowed")
                    .unwrap()
                    .extract::<bool>()
                    .unwrap()
            );
            data.set_item("input_rows", 0).unwrap();
            let fresh = super::rolling_metrics_to_py(py, &statuses).unwrap();
            assert_eq!(
                fresh
                    .get_item("rolling")
                    .unwrap()
                    .unwrap()
                    .get_item("data")
                    .unwrap()
                    .get_item("input_rows")
                    .unwrap()
                    .extract::<u64>()
                    .unwrap(),
                u64::MAX
            );
            assert!(
                super::rolling_metrics_to_py(py, &BTreeMap::new())
                    .unwrap()
                    .is_empty()
            );
        });
    }

    #[test]
    fn join_status_preserves_progress_and_native_integer_ranges() {
        Python::initialize();
        Python::attach(|py| {
            for (watermark, idle, ended) in [
                (None, false, false),
                (Some(i64::MIN), true, false),
                (Some(i64::MAX), false, true),
            ] {
                let side = calc_flow::StreamJoinSideStatus {
                    retained_rows: u64::MAX,
                    retained_bytes: 0,
                    evicted_rows: 0,
                    late_rows: 0,
                    late_affected_batches: 0,
                    max_lateness: None,
                    null_event_time_rows: 0,
                    null_key_rows: 0,
                    watermark_micros: watermark.map(EventTime::from_micros),
                    idle,
                    ended,
                };
                let value = super::stream_join_side_to_py(py, &side).unwrap();
                assert_eq!(
                    value
                        .get_item("retained_rows")
                        .unwrap()
                        .unwrap()
                        .extract::<u64>()
                        .unwrap(),
                    u64::MAX
                );
                assert_eq!(
                    value
                        .get_item("watermark_micros")
                        .unwrap()
                        .unwrap()
                        .extract::<Option<i64>>()
                        .unwrap(),
                    watermark
                );
                assert_eq!(
                    value
                        .get_item("idle")
                        .unwrap()
                        .unwrap()
                        .extract::<bool>()
                        .unwrap(),
                    idle
                );
                assert_eq!(
                    value
                        .get_item("ended")
                        .unwrap()
                        .unwrap()
                        .extract::<bool>()
                        .unwrap(),
                    ended
                );
            }
        });
    }

    #[test]
    fn asof_status_preserves_native_integer_ranges() {
        Python::initialize();
        Python::attach(|py| {
            let mut status = calc_flow::StreamAsofJoinStatus::default();
            status.left.accepted_rows = u64::MAX;
            status.left.watermark_micros = Some(EventTime::from_micros(i64::MIN));
            status.right.watermark_micros = Some(EventTime::from_micros(i64::MAX));
            status.right.ended = true;
            let value = super::stream_asof_status_value_to_py(py, &status).unwrap();
            let left = value.get_item("left").unwrap().unwrap();
            let right = value.get_item("right").unwrap().unwrap();
            assert_eq!(
                left.get_item("accepted_rows")
                    .unwrap()
                    .extract::<u64>()
                    .unwrap(),
                u64::MAX
            );
            assert_eq!(
                left.get_item("watermark_micros")
                    .unwrap()
                    .extract::<i64>()
                    .unwrap(),
                i64::MIN
            );
            assert_eq!(
                right
                    .get_item("watermark_micros")
                    .unwrap()
                    .extract::<i64>()
                    .unwrap(),
                i64::MAX
            );
            assert!(right.get_item("ended").unwrap().extract::<bool>().unwrap());
            assert!(
                value
                    .get_item("output_watermark_micros")
                    .unwrap()
                    .unwrap()
                    .is_none()
            );
        });
    }

    struct PendingSource {
        closed: Arc<AtomicBool>,
    }

    #[tokio::test]
    async fn start_cleanup_waits_for_runner_after_connectors_are_idle() {
        use std::{
            future::{Future, poll_fn},
            pin::pin,
            task::Poll,
        };

        let ownership = super::ConnectorOwnership::new();
        let (release, released) = tokio::sync::oneshot::channel();
        let storage_closed = Arc::new(AtomicBool::new(false));
        let closed = Arc::clone(&storage_closed);
        let completion: super::StartCleanup = Box::pin(async move {
            released.await.unwrap();
            closed.store(true, Ordering::Release);
            Ok(())
        });
        let cleanup = tokio::sync::Mutex::new(Some(completion));
        let mut wait = pin!(super::wait_start_cleanup(&ownership, &cleanup));
        poll_fn(|context| {
            assert!(wait.as_mut().poll(context).is_pending());
            Poll::Ready(())
        })
        .await;
        assert!(!storage_closed.load(Ordering::Acquire));
        release.send(()).unwrap();
        wait.await.unwrap();
        assert!(storage_closed.load(Ordering::Acquire));
        super::wait_start_cleanup(&ownership, &cleanup)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn start_cleanup_waits_for_native_registration_before_first_poll() {
        use std::{
            future::{Future, pending, poll_fn},
            task::Poll,
        };

        let ownership = Arc::new(super::ConnectorOwnership::new());
        let cleanup = tokio::sync::Mutex::new(None);
        let (release, released) = tokio::sync::oneshot::channel();
        let mut start = Box::pin(super::retain_start_ownership(&ownership, async {
            let completion: super::StartCleanup = Box::pin(async move {
                released.await.unwrap();
                Ok(())
            });
            *cleanup.lock().await = Some(completion);
            pending::<()>().await;
        }));
        let mut wait = Box::pin(super::wait_start_cleanup(&ownership, &cleanup));

        poll_fn(|context| {
            assert!(wait.as_mut().poll(context).is_pending());
            assert!(start.as_mut().poll(context).is_pending());
            Poll::Ready(())
        })
        .await;
        drop(start);
        poll_fn(|context| {
            assert!(wait.as_mut().poll(context).is_pending());
            Poll::Ready(())
        })
        .await;
        release.send(()).unwrap();
        wait.await.unwrap();
    }

    #[tokio::test]
    async fn unpolled_native_start_drop_releases_registration_ownership() {
        use std::{
            future::{Future, poll_fn},
            task::Poll,
        };

        let ownership = Arc::new(super::ConnectorOwnership::new());
        let cleanup = tokio::sync::Mutex::new(None);
        let start = super::retain_start_ownership(&ownership, async {
            panic!("the cancelled start must remain unpolled");
        });
        let mut wait = Box::pin(super::wait_start_cleanup(&ownership, &cleanup));
        poll_fn(|context| {
            assert!(wait.as_mut().poll(context).is_pending());
            Poll::Ready(())
        })
        .await;
        drop(start);
        wait.await.unwrap();
    }

    #[test]
    fn checked_static_array_shape_preserves_dimensions() {
        assert_eq!(
            checked_static_array_shape("weights", &[2, 3]).unwrap(),
            vec![2_u64, 3_u64]
        );
    }

    #[test]
    fn native_static_bindings_preserve_shared_payload_and_metadata() {
        Python::initialize();
        Python::attach(|py| {
            let array =
                calc_flow::array::NativeArray::from_f64(vec![2.0, 1.0], vec![2, 1], None).unwrap();
            let metadata = calc_flow::BatchMetadata::new(
                "native-static",
                7,
                BTreeMap::from([("tag".into(), serde_json::json!("kept"))]),
            )
            .unwrap();
            let batch = Batch::external(Arc::new(array), metadata.clone()).unwrap();
            let object = Py::new(py, PyBatch::from_inner(batch.clone())).unwrap();
            let inputs = PyDict::new(py);
            inputs.set_item("first.rhs", object.bind(py)).unwrap();
            inputs.set_item("second.rhs", object.bind(py)).unwrap();

            let converted = super::build_static_inputs(&inputs).unwrap();
            for alias in ["first.rhs", "second.rhs"] {
                assert!(Arc::ptr_eq(
                    converted[alias].external_payload().unwrap(),
                    batch.external_payload().unwrap()
                ));
                assert_eq!(converted[alias].metadata(), &metadata);
            }
        });
    }

    #[derive(Debug)]
    struct ForgedNativePayload {
        array: calc_flow::array::NativeArray,
        delegate: bool,
    }

    impl calc_flow::ExternalPayload for ForgedNativePayload {
        fn backend(&self) -> &'static str {
            "native"
        }

        fn len(&self) -> usize {
            self.array.len()
        }

        fn estimated_bytes(&self) -> usize {
            self.array.estimated_bytes()
        }

        fn as_any(&self) -> &dyn std::any::Any {
            if self.delegate { &self.array } else { self }
        }
    }

    #[test]
    fn native_static_bindings_reject_forged_and_delegated_native_payloads() {
        Python::initialize();
        Python::attach(|py| {
            for delegate in [false, true] {
                let payload = ForgedNativePayload {
                    array: calc_flow::array::NativeArray::from_f64(vec![2.0], vec![1], None)
                        .unwrap(),
                    delegate,
                };
                let batch = Batch::external(Arc::new(payload), calc_flow::BatchMetadata::default())
                    .unwrap();
                let inputs = PyDict::new(py);
                inputs
                    .set_item("rhs", Py::new(py, PyBatch::from_inner(batch)).unwrap())
                    .unwrap();

                let error = super::build_static_inputs(&inputs).unwrap_err();
                assert!(error.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
                assert!(error.to_string().contains("static_inputs.rhs.backend"));
            }
        });
    }

    #[test]
    fn native_static_bindings_keep_numpy_snapshot_isolation() {
        Python::initialize();
        Python::attach(|py| {
            let array = py
                .import("numpy")
                .unwrap()
                .call_method1("array", (vec![2.0_f64, 1.0],))
                .unwrap();
            let object = py
                .get_type::<PyBatch>()
                .call_method1("_from_external", (&array, "numpy", 2, PyDict::new(py)))
                .unwrap();
            let inputs = PyDict::new(py);
            inputs.set_item("weights", object).unwrap();
            let converted = super::build_static_inputs(&inputs).unwrap();
            array.call_method1("fill", (99.0,)).unwrap();

            let snapshot = converted["weights"].static_array_snapshot().unwrap();
            assert_eq!(snapshot.backend(), "numpy");
            assert_eq!(snapshot.dtype(), "float64");
            assert_eq!(snapshot.shape(), &[2]);
            assert!(matches!(
                snapshot.values(),
                calc_flow::StaticArrayValues::Float(values) if values == &[2.0, 1.0]
            ));
        });
    }

    struct FailingOpenSource;

    struct OneBatchSource {
        batch: Option<Batch>,
    }

    struct NullPlacementOperator {
        input_ports: [Port; 1],
        output_ports: [Port; 1],
    }

    impl NullPlacementOperator {
        fn boxed() -> Box<dyn StreamOperator> {
            Box::new(Self {
                input_ports: [Port::new("input", BatchKind::Table, true, None).unwrap()],
                output_ports: [Port::new("output", BatchKind::Table, true, None).unwrap()],
            })
        }
    }

    impl OperatorMetadata for NullPlacementOperator {
        fn name(&self) -> &'static str {
            "null_placement"
        }

        fn input_ports(&self) -> &[Port] {
            &self.input_ports
        }

        fn output_ports(&self) -> &[Port] {
            &self.output_ports
        }

        fn configuration(&self) -> calc_flow::JsonMap {
            BTreeMap::new()
        }
    }

    #[async_trait]
    impl StreamOperator for NullPlacementOperator {
        fn lifecycle(&self) -> StreamOperatorLifecycle {
            StreamOperatorLifecycle::Stateless {
                microbatch_invariant: true,
                deterministic: true,
                replay_safe: true,
            }
        }

        async fn process_data(
            &mut self,
            _ingress: &str,
            _batch: Batch,
            _context: &StreamOperatorContext<'_>,
            _output: &mut dyn StreamCollector,
        ) -> Result<()> {
            Err(CalcFlowError::ExternalProvider {
                provider: "false-true-positions-[1,3]".into(),
                name: "index-1-index-3-scalar-424242".into(),
                version: "address-0x31337".into(),
                message: "static_inputs.weights.nulls: Array API placement does not support null elements".into(),
            })
        }

        async fn on_watermark(
            &mut self,
            _watermark: EventTime,
            _context: &StreamOperatorContext<'_>,
            _output: &mut dyn StreamCollector,
        ) -> Result<()> {
            Ok(())
        }

        async fn on_end(
            &mut self,
            _context: &StreamOperatorContext<'_>,
            _output: &mut dyn StreamCollector,
        ) -> Result<()> {
            Ok(())
        }
    }

    struct BlockedOpenSource {
        dropped: Arc<AtomicBool>,
    }

    struct BlockingCloseSource {
        closed: Arc<AtomicBool>,
        probe: Arc<CheckpointProbe>,
    }

    impl Drop for BlockedOpenSource {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::Release);
        }
    }

    #[async_trait]
    impl StreamSource for PendingSource {
        fn capabilities(&self) -> SourceCapabilities {
            SourceCapabilities {
                replay_positioning: ReplayPositioning::ExactPauseReportAndSeek,
                delivery: SourceDeliveryCapability::Lossless,
                max_batch_rows: 1,
                max_batch_bytes: 1024,
                schema: SourceSchema::DynamicOrUnknown,
                native_watermarks: NativeWatermarkCapability::EmitsNative,
            }
        }

        async fn open(&mut self, _cursor: Option<Cursor>) -> Result<()> {
            Ok(())
        }

        async fn next(&mut self) -> Result<Option<SourceEvent>> {
            std::future::pending().await
        }

        async fn close(&mut self) -> Result<()> {
            self.closed.store(true, Ordering::Release);
            Ok(())
        }
    }

    #[async_trait]
    impl StreamSource for FailingOpenSource {
        fn capabilities(&self) -> SourceCapabilities {
            SourceCapabilities {
                replay_positioning: ReplayPositioning::ExactPauseReportAndSeek,
                delivery: SourceDeliveryCapability::Lossless,
                max_batch_rows: 1,
                max_batch_bytes: 1024,
                schema: SourceSchema::DynamicOrUnknown,
                native_watermarks: NativeWatermarkCapability::EmitsNative,
            }
        }

        async fn open(&mut self, _cursor: Option<Cursor>) -> Result<()> {
            Err(CalcFlowError::ExternalProvider {
                provider: "python-private-provider".into(),
                name: "private-source".into(),
                version: "private-version".into(),
                message: "private-connector-payload-redaction-sentinel".into(),
            })
        }

        async fn next(&mut self) -> Result<Option<SourceEvent>> {
            std::future::pending().await
        }

        async fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    #[async_trait]
    impl StreamSource for OneBatchSource {
        fn capabilities(&self) -> SourceCapabilities {
            SourceCapabilities {
                replay_positioning: ReplayPositioning::ExactPauseReportAndSeek,
                delivery: SourceDeliveryCapability::Lossless,
                max_batch_rows: 1,
                max_batch_bytes: 1024,
                schema: SourceSchema::DynamicOrUnknown,
                native_watermarks: NativeWatermarkCapability::EmitsNative,
            }
        }

        async fn open(&mut self, _cursor: Option<Cursor>) -> Result<()> {
            Ok(())
        }

        async fn next(&mut self) -> Result<Option<SourceEvent>> {
            self.batch
                .take()
                .map(|batch| {
                    Cursor::unbound(vec![1], BTreeMap::new())
                        .map(|cursor| SourceEvent::Data { batch, cursor })
                })
                .transpose()
        }

        async fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    #[async_trait]
    impl StreamSource for BlockedOpenSource {
        fn capabilities(&self) -> SourceCapabilities {
            SourceCapabilities {
                replay_positioning: ReplayPositioning::ExactPauseReportAndSeek,
                delivery: SourceDeliveryCapability::Lossless,
                max_batch_rows: 1,
                max_batch_bytes: 1024,
                schema: SourceSchema::DynamicOrUnknown,
                native_watermarks: NativeWatermarkCapability::EmitsNative,
            }
        }

        async fn open(&mut self, _cursor: Option<Cursor>) -> Result<()> {
            std::future::pending().await
        }

        async fn next(&mut self) -> Result<Option<SourceEvent>> {
            std::future::pending().await
        }

        async fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    #[async_trait]
    impl StreamSource for BlockingCloseSource {
        fn capabilities(&self) -> SourceCapabilities {
            SourceCapabilities {
                replay_positioning: ReplayPositioning::ExactPauseReportAndSeek,
                delivery: SourceDeliveryCapability::Lossless,
                max_batch_rows: 1,
                max_batch_bytes: 1024,
                schema: SourceSchema::DynamicOrUnknown,
                native_watermarks: NativeWatermarkCapability::EmitsNative,
            }
        }

        async fn open(&mut self, _cursor: Option<Cursor>) -> Result<()> {
            Ok(())
        }

        async fn next(&mut self) -> Result<Option<SourceEvent>> {
            std::future::pending().await
        }

        async fn close(&mut self) -> Result<()> {
            let released = self.probe.release.notified();
            self.probe.entered.store(true, Ordering::Release);
            released.await;
            self.closed.store(true, Ordering::Release);
            Ok(())
        }
    }

    struct NoopSink;

    struct CheckpointProbe {
        entered: AtomicBool,
        release: tokio::sync::Notify,
        commits: AtomicUsize,
    }

    impl CheckpointProbe {
        fn new() -> Self {
            Self {
                entered: AtomicBool::new(false),
                release: tokio::sync::Notify::new(),
                commits: AtomicUsize::new(0),
            }
        }
    }

    #[pyclass]
    struct PyCheckpointProbe {
        inner: Arc<CheckpointProbe>,
    }

    #[pymethods]
    impl PyCheckpointProbe {
        #[getter]
        fn entered(&self) -> bool {
            self.inner.entered.load(Ordering::Acquire)
        }

        fn fire(&self) {
            self.inner.release.notify_waiters();
        }
    }

    struct BlockingCheckpointSink {
        probe: Arc<CheckpointProbe>,
    }

    #[async_trait]
    impl StreamSink for NoopSink {
        async fn open(&mut self) -> Result<()> {
            Ok(())
        }

        async fn write(&mut self, _batch: &Batch) -> Result<()> {
            Ok(())
        }

        async fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    #[async_trait]
    impl TransactionalStreamSink for BlockingCheckpointSink {
        async fn open(&mut self) -> Result<()> {
            Ok(())
        }

        async fn begin_epoch(&mut self, _epoch: calc_flow::Epoch) -> Result<()> {
            Ok(())
        }

        async fn write(&mut self, _batch: &Batch) -> Result<()> {
            Ok(())
        }

        async fn pre_commit(&mut self, _epoch: calc_flow::Epoch) -> Result<calc_flow::JsonMap> {
            if !self.probe.entered.load(Ordering::Acquire) {
                let released = self.probe.release.notified();
                self.probe.entered.store(true, Ordering::Release);
                released.await;
            }
            Ok(calc_flow::JsonMap::new())
        }

        async fn commit(
            &mut self,
            _epoch: calc_flow::Epoch,
            _pre_commit: &calc_flow::JsonMap,
        ) -> Result<()> {
            self.probe.commits.fetch_add(1, Ordering::AcqRel);
            Ok(())
        }

        async fn abort(
            &mut self,
            _epoch: calc_flow::Epoch,
            _pre_commit: Option<&calc_flow::JsonMap>,
        ) -> Result<()> {
            Ok(())
        }

        async fn recover(&mut self, _recovery: &SinkRecovery) -> Result<()> {
            Ok(())
        }

        async fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    fn test_stream_plan(name: &str) -> StreamExecutionPlan {
        PipelineBuilder::new(name)
            .unwrap()
            .add_node(
                "operator",
                Box::new(
                    ExpressionOperator::new(
                        "operator",
                        "result = value + 1",
                        Vec::new(),
                        None,
                        Vec::new(),
                    )
                    .unwrap(),
                ),
            )
            .unwrap()
            .compile_stream(
                &UdfRegistry::new().snapshot(),
                &StreamRequirements::default(),
            )
            .unwrap()
    }

    fn python_batch() -> PyBatch {
        PyBatch::from_inner(native_batch())
    }

    fn native_batch() -> Batch {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int64,
            false,
        )]));
        let values = Arc::new(Int64Array::from(vec![1_i64]));
        let record = RecordBatch::try_new(schema, vec![values]).unwrap();
        Batch::table(vec![record], calc_flow::BatchMetadata::default()).unwrap()
    }

    fn assert_native_source_variants(py: Python<'_>, locals: &Bound<'_, PyDict>) {
        let policy =
            |name: &str| super::source_policy(&locals.get_item(name).unwrap().unwrap()).unwrap();
        assert!(matches!(
            policy("source_provided"),
            calc_flow::WatermarkPolicy::SourceProvided
        ));
        assert!(matches!(
            policy("bounded"),
            calc_flow::WatermarkPolicy::BoundedOutOfOrderness {
                event_time_column,
                max_out_of_orderness,
                emit_interval,
                idle_timeout: Some(idle_timeout),
            } if event_time_column == "event_time"
                && max_out_of_orderness == std::time::Duration::from_micros(5)
                && emit_interval == std::time::Duration::from_micros(7)
                && idle_timeout == std::time::Duration::from_micros(11)
        ));
        assert!(matches!(
            policy("disabled"),
            calc_flow::WatermarkPolicy::Disabled { idle_timeout: None }
        ));
        assert!(
            super::source_policy(&locals.get_item("invalid_policy").unwrap().unwrap()).is_err()
        );

        let awaits = Arc::new(crate::runtime::PythonAwaitRegistry::new());
        let context = Arc::new(super::Mutex::new(None));
        let ownership = Arc::new(super::ConnectorOwnership::new());
        let python_source = |name: &str| super::PythonContinuousSource {
            descriptor: std::sync::OnceLock::new(),
            binding: Arc::new(crate::config::PythonRoot::new(
                locals.get_item(name).unwrap().unwrap().unbind(),
            )),
            direct: None,
            awaits: Arc::clone(&awaits),
            capability_error: Arc::new(super::Mutex::new(None)),
            context: Arc::clone(&context),
            _ownership: ownership.retain(),
        };
        let capabilities = python_source("good_capabilities")
            .parsed_capabilities()
            .unwrap();
        assert_eq!(
            capabilities.replay_positioning,
            ReplayPositioning::Unsupported
        );
        assert_eq!(capabilities.delivery, SourceDeliveryCapability::Lossy);
        assert_eq!(capabilities.max_batch_rows, 3);
        assert_eq!(capabilities.max_batch_bytes, 5);
        assert_eq!(
            capabilities.native_watermarks,
            NativeWatermarkCapability::RuntimeToggleable
        );
        assert!(
            python_source("invalid_delivery")
                .parsed_capabilities()
                .is_err()
        );
        assert!(
            python_source("invalid_watermarks")
                .parsed_capabilities()
                .is_err()
        );
        let mut invalid_source = python_source("invalid_replay");
        assert_eq!(invalid_source.capabilities().max_batch_rows, usize::MAX);
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let error = py
            .detach(|| runtime.block_on(invalid_source.open(None)))
            .unwrap_err();
        assert!(error.to_string().contains("source.capabilities"));
    }

    fn assert_native_sink_variants(py: Python<'_>, locals: &Bound<'_, PyDict>) {
        let awaits = Arc::new(crate::runtime::PythonAwaitRegistry::new());
        let context = Arc::new(super::Mutex::new(None));
        let ownership = Arc::new(super::ConnectorOwnership::new());
        let sinks = PyDict::new(py);
        sinks
            .set_item(
                "output",
                (
                    locals.get_item("bounded_sink").unwrap().unwrap(),
                    locals.get_item("unbounded_sink").unwrap().unwrap(),
                ),
            )
            .unwrap();
        let (native, roots) = super::build_sinks(&sinks, &awaits, &context, &ownership).unwrap();
        assert_eq!(native["output"].len(), 2);
        assert_eq!(roots.len(), 2);
        drop(native);
        drop(roots);

        assert!(
            super::build_one_sink(
                locals.get_item("invalid_sink").unwrap().unwrap(),
                &awaits,
                &context,
                &ownership,
            )
            .is_err()
        );
        let invalid_shape = PyDict::new(py);
        invalid_shape.set_item("output", 1).unwrap();
        assert!(super::build_sinks(&invalid_shape, &awaits, &context, &ownership).is_err());

        for retention in [
            calc_flow::RetentionClass::Bounded,
            calc_flow::RetentionClass::Unbounded,
        ] {
            let delivery = calc_flow::SinkDelivery::EpochIdempotent {
                mechanism: "key".into(),
                retention,
            };
            let value = super::sink_delivery_to_py(py, &delivery).unwrap();
            assert_eq!(
                value
                    .get_item("kind")
                    .unwrap()
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "epoch_idempotent"
            );
        }
    }

    #[test]
    fn native_binding_descriptors_cover_delivery_and_watermark_variants() {
        Python::initialize();
        Python::attach(|py| {
            let locals = PyDict::new(py);
            py.run(
                pyo3::ffi::c_str!(
                    "class Policy:\n    def __init__(self, value): self.value = value\n    def _native_policy(self): return self.value\nsource_provided = Policy({'kind': 'source_provided'})\nbounded = Policy({'kind': 'bounded_out_of_orderness', 'event_time_column': 'event_time', 'max_out_of_orderness_micros': 5, 'emit_interval_micros': 7, 'idle_timeout_micros': 11})\ndisabled = Policy({'kind': 'disabled', 'idle_timeout_micros': None})\ninvalid_policy = Policy({'kind': 'invalid'})\nclass Capabilities:\n    def __init__(self, **overrides):\n        self.value = {'replay_positioning': 'unsupported', 'delivery': 'lossy', 'max_batch_rows': 3, 'max_batch_bytes': 5, 'schema': None, 'native_watermarks': 'runtime_toggleable'}\n        self.value.update(overrides)\n    def _native_capabilities(self): return self.value\ngood_capabilities = Capabilities()\ninvalid_replay = Capabilities(replay_positioning='invalid')\ninvalid_delivery = Capabilities(delivery='invalid')\ninvalid_watermarks = Capabilities(native_watermarks='invalid')\nclass Sink:\n    def __init__(self, sink_id, descriptor):\n        self.sink_id = sink_id\n        self.descriptor = descriptor\n    def _native_descriptor(self): return self.descriptor\nbounded_sink = Sink('bounded', {'kind': 'epoch_idempotent', 'mechanism': 'key', 'retention': 'bounded'})\nunbounded_sink = Sink('unbounded', {'kind': 'epoch_idempotent', 'mechanism': 'key', 'retention': 'unbounded'})\ninvalid_sink = Sink('invalid', {'kind': 'epoch_idempotent', 'mechanism': 'key', 'retention': 'invalid'})"
                ),
                Some(&locals),
                None,
            )
            .unwrap();
            assert_native_source_variants(py, &locals);
            assert_native_sink_variants(py, &locals);
        });
    }

    #[test]
    fn native_projection_names_cover_job_and_error_variants() {
        assert_eq!(
            [
                calc_flow::JobState::Running,
                calc_flow::JobState::Draining,
                calc_flow::JobState::Completed,
                calc_flow::JobState::Cancelled,
                calc_flow::JobState::Failed,
                calc_flow::JobState::RecoveryRequired,
            ]
            .map(super::job_state_name),
            [
                "running",
                "draining",
                "completed",
                "cancelled",
                "failed",
                "recovery_required",
            ]
        );
        assert_eq!(
            [
                calc_flow::TerminalCause::NaturalEnd,
                calc_flow::TerminalCause::GracefulShutdown,
                calc_flow::TerminalCause::ExplicitCancel,
                calc_flow::TerminalCause::DeadlineExceeded,
                calc_flow::TerminalCause::Failure,
            ]
            .map(super::terminal_cause_name),
            [
                "natural_end",
                "graceful_shutdown",
                "explicit_cancel",
                "deadline_exceeded",
                "failure",
            ]
        );
        assert_eq!(
            [
                calc_flow::StreamingErrorCategory::Validation,
                calc_flow::StreamingErrorCategory::Compile,
                calc_flow::StreamingErrorCategory::Conflict,
                calc_flow::StreamingErrorCategory::Cancelled,
                calc_flow::StreamingErrorCategory::CheckpointTimeout,
                calc_flow::StreamingErrorCategory::CheckpointMismatch,
                calc_flow::StreamingErrorCategory::CheckpointPublicationUnknown,
                calc_flow::StreamingErrorCategory::Io,
                calc_flow::StreamingErrorCategory::Operator,
                calc_flow::StreamingErrorCategory::Connector,
                calc_flow::StreamingErrorCategory::TaskPanicked,
                calc_flow::StreamingErrorCategory::Internal,
            ]
            .map(super::streaming_error_category_name),
            [
                "validation",
                "compile",
                "conflict",
                "cancelled",
                "checkpoint_timeout",
                "checkpoint_mismatch",
                "checkpoint_publication_unknown",
                "io",
                "operator",
                "connector",
                "task_panicked",
                "internal",
            ]
        );
    }

    #[test]
    fn native_projection_names_cover_checkpoint_and_delivery_variants() {
        assert_eq!(
            [
                calc_flow::CheckpointPhase::Requested,
                calc_flow::CheckpointPhase::SourcesCut,
                calc_flow::CheckpointPhase::OperatorsSnapshotted,
                calc_flow::CheckpointPhase::SinksPrecommitted,
                calc_flow::CheckpointPhase::ManifestInstalled,
                calc_flow::CheckpointPhase::ManifestDurable,
                calc_flow::CheckpointPhase::SinksCommitted,
                calc_flow::CheckpointPhase::Completed,
            ]
            .map(super::checkpoint_phase_name),
            [
                "requested",
                "sources_cut",
                "operators_snapshotted",
                "sinks_precommitted",
                "manifest_installed",
                "manifest_durable",
                "sinks_committed",
                "completed",
            ]
        );
        assert_eq!(
            [
                calc_flow::ComponentKind::Job,
                calc_flow::ComponentKind::Edge,
                calc_flow::ComponentKind::Source,
                calc_flow::ComponentKind::Operator,
                calc_flow::ComponentKind::Sink,
                calc_flow::ComponentKind::Checkpoint,
            ]
            .map(super::component_kind_name),
            ["job", "edge", "source", "operator", "sink", "checkpoint"]
        );
        assert_eq!(
            [
                ReplayPositioning::ExactPauseReportAndSeek,
                ReplayPositioning::Unsupported,
            ]
            .map(super::replay_positioning_name),
            ["exact_pause_report_and_seek", "unsupported"]
        );
        assert_eq!(
            [
                SourceDeliveryCapability::Lossless,
                SourceDeliveryCapability::Lossy,
            ]
            .map(super::source_delivery_name),
            ["lossless", "lossy"]
        );
        assert_eq!(
            [
                calc_flow::DeliveryGuarantee::AtLeastOnce,
                calc_flow::DeliveryGuarantee::ExactlyOnce,
            ]
            .map(super::delivery_guarantee_name),
            ["at_least_once", "exactly_once"]
        );
    }

    fn assert_materialized_source_property_error(exception_type: &str) {
        Python::initialize();
        Python::attach(|py| {
            let locals = PyDict::new(py);
            let expected_error = py
                .import("builtins")
                .unwrap()
                .getattr(exception_type)
                .unwrap()
                .call1(("source lookup failed",))
                .unwrap();
            locals.set_item("expected_error", &expected_error).unwrap();
            py.run(
                &CString::new(
                    r"class Descriptor:
    @property
    def source(self):
        self.reads += 1
        raise expected_error
class Binding(Descriptor):
    def __init__(self):
        self.reads = 0
binding = Binding()
",
                )
                .unwrap(),
                Some(&locals),
                Some(&locals),
            )
            .unwrap();
            let binding = locals.get_item("binding").unwrap().unwrap();
            let Err(error) = super::materialized_source(&binding) else {
                panic!("expected the source property error");
            };
            assert!(error.value(py).is(&expected_error));
            assert_eq!(error.value(py).to_string(), "source lookup failed");
            assert_eq!(
                binding
                    .getattr("reads")
                    .unwrap()
                    .extract::<usize>()
                    .unwrap(),
                1
            );
        });
    }

    #[test]
    fn materialized_source_probe_propagates_source_property_errors() {
        assert_materialized_source_property_error("RuntimeError");
    }

    #[test]
    fn materialized_source_probe_propagates_attribute_error_from_descriptor_once() {
        assert_materialized_source_property_error("AttributeError");
    }

    #[test]
    fn native_python_connectors_run_to_completion_and_project_status() {
        Python::initialize();
        let directory = tempfile::tempdir().unwrap();
        Python::attach(|py| {
            let locals = PyDict::new(py);
            locals
                .set_item("batch", Py::new(py, python_batch()).unwrap())
                .unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    "import asyncio\nevents = []\nclass NativeSource:\n    def __init__(self):\n        self.emitted = False\n        self.release = asyncio.Event()\n    def _native_capabilities(self):\n        return {'replay_positioning': 'exact_pause_report_and_seek', 'delivery': 'lossless', 'max_batch_rows': 1, 'max_batch_bytes': 1024, 'schema': None, 'native_watermarks': 'emits_native'}\n    def _native_policy(self): return {'kind': 'source_provided'}\n    async def _native_open(self, source_id, order, payload):\n        assert source_id is order is payload is None\n        events.append('source.open')\n    async def _native_next(self):\n        if self.emitted:\n            await self.release.wait()\n            return None\n        self.emitted = True\n        return ('data', batch, None, b'1', {'offset': 1})\n    async def _native_close(self): events.append('source.close')\nclass NativeSink:\n    sink_id = 'archive'\n    def _native_descriptor(self): return {'kind': 'ordinary'}\n    async def _native_open(self): events.append('sink.open')\n    async def _native_write(self, value): events.append(f'sink.write:{value.num_rows}')\n    async def _native_close(self): events.append('sink.close')\nclass NativeTransactionalSink:\n    sink_id = 'transactional-archive'\n    def _native_descriptor(self): return {'kind': 'transactional'}\n    async def _native_open(self): events.append('transactional.open')\n    async def _native_begin_epoch(self, epoch): events.append(f'transactional.begin:{epoch}')\n    async def _native_write(self, value): events.append(f'transactional.write:{value.num_rows}')\n    async def _native_pre_commit(self, epoch):\n        events.append(f'transactional.pre_commit:{epoch}')\n        return {'epoch': epoch}\n    async def _native_commit(self, epoch, pre_commit):\n        assert pre_commit == {'epoch': epoch}\n        events.append(f'transactional.commit:{epoch}')\n    async def _native_abort(self, epoch, pre_commit): events.append(f'transactional.abort:{epoch}')\n    async def _native_recover(self, epoch, terminal, delivery, pre_commit): events.append(f'transactional.recover:{epoch}')\n    async def _native_close(self): events.append('transactional.close')\nsource = NativeSource()\nsink = NativeSink()\ntransactional_sink = NativeTransactionalSink()"
                ),
                Some(&locals),
                None,
            )
            .unwrap();

            let sources = PyDict::new(py);
            sources
                .set_item("input", locals.get_item("source").unwrap().unwrap())
                .unwrap();
            let sinks = PyDict::new(py);
            sinks
                .set_item(
                    "output",
                    [
                        locals.get_item("sink").unwrap().unwrap(),
                        locals.get_item("transactional_sink").unwrap().unwrap(),
                    ],
                )
                .unwrap();
            let config = PyDict::new(py);
            config
                .set_item("checkpoint_interval_micros", 60_000_000_u64)
                .unwrap();
            config
                .set_item("checkpoint_timeout_micros", 600_000_000_u64)
                .unwrap();
            config.set_item("edge_max_rows", 10_000_u64).unwrap();
            config.set_item("edge_max_bytes", 64_u64 << 20).unwrap();
            config.set_item("retained_epochs", 2_u64).unwrap();
            config
                .set_item("checkpoint_inflight_max_bytes", 1_u64 << 30)
                .unwrap();

            let plan = Py::new(
                py,
                PyStreamExecutionPlan::new(
                    test_stream_plan("python-native-connectors"),
                    py.None(),
                    None,
                ),
            )
            .unwrap();
            let checkpoints = Py::new(
                py,
                PyManagedCheckpointRuntime::new(directory.path().to_str().unwrap()).unwrap(),
            )
            .unwrap();
            let static_inputs = PyDict::new(py);
            let runner = PyContinuousStreamingRunner::new(
                plan.borrow(py),
                &sources,
                &sinks,
                Some(checkpoints.borrow(py)),
                &config,
                &static_inputs,
                false,
            )
            .unwrap();
            locals
                .set_item("runner", Py::new(py, runner).unwrap())
                .unwrap();
            py.run(
                &CString::new(
                    "import asyncio\nasync def exercise():\n    assert 'consumed=false' in repr(runner)\n    job = await runner.start_async()\n    assert job.id > 0\n    while 'transactional.write:1' not in events:\n        await asyncio.sleep(0)\n    epoch = await job.trigger_checkpoint_async()\n    assert epoch >= 1\n    source.release.set()\n    status = job.status()\n    assert status['job_id'] == job.id\n    assert set(status) == {'job_id', 'state', 'terminal_cause', 'delivery', 'task_count', 'task_errors', 'metrics_overflowed', 'watermark_micros', 'edges', 'sources', 'operators', 'sinks', 'checkpoint', 'stream_joins', 'stream_asof_joins', 'rolling_metrics'}\n    assert status['stream_joins'] == {}
    outcome = await job.wait_async()\n    assert outcome['state'] == 'completed', outcome\n    assert outcome['cause'] == 'natural_end'\n    assert outcome['errors'] == ()\n    assert 'state=completed' in repr(job)\nasyncio.run(exercise())\nassert 'source.open' in events\nassert 'sink.open' in events\nassert 'sink.write:1' in events\nassert 'source.close' in events\nassert 'sink.close' in events\nassert any(value.startswith('transactional.begin:') for value in events)\nassert any(value.startswith('transactional.pre_commit:') for value in events)\nassert any(value.startswith('transactional.commit:') for value in events)\nassert 'transactional.close' in events",
                )
                .unwrap(),
                Some(&locals),
                None,
            )
            .unwrap();
        });
    }

    fn pending_runner(managed_root: &std::path::Path, closed: Arc<AtomicBool>) -> StreamingRunner {
        let plan = test_stream_plan("python-owning-job");
        let source_id = plan.source_binding_ids()[0].to_owned();
        let output_id = plan.sink_binding_ids()[0].to_owned();
        StreamingRunner::new(
            plan,
            BTreeMap::from([(source_id, SourceBinding::new(PendingSource { closed }))]),
            BTreeMap::from([(
                output_id,
                vec![SinkBinding::ordinary("sink", NoopSink).unwrap()],
            )]),
            ManagedCheckpointRuntime::new(managed_root).unwrap(),
        )
        .unwrap()
    }

    fn checkpoint_runner(
        managed_root: &std::path::Path,
        closed: Arc<AtomicBool>,
        probe: Arc<CheckpointProbe>,
    ) -> StreamingRunner {
        let plan = test_stream_plan("python-checkpoint-observer");
        let source_id = plan.source_binding_ids()[0].to_owned();
        let output_id = plan.sink_binding_ids()[0].to_owned();
        StreamingRunner::new(
            plan,
            BTreeMap::from([(source_id, SourceBinding::new(PendingSource { closed }))]),
            BTreeMap::from([(
                output_id,
                vec![SinkBinding::transactional("sink", BlockingCheckpointSink { probe }).unwrap()],
            )]),
            ManagedCheckpointRuntime::new(managed_root).unwrap(),
        )
        .unwrap()
    }

    fn failing_runner(managed_root: &std::path::Path) -> StreamingRunner {
        let plan = test_stream_plan("python-safe-error");
        let source_id = plan.source_binding_ids()[0].to_owned();
        let output_id = plan.sink_binding_ids()[0].to_owned();
        StreamingRunner::new(
            plan,
            BTreeMap::from([(source_id, SourceBinding::new(FailingOpenSource))]),
            BTreeMap::from([(
                output_id,
                vec![SinkBinding::ordinary("sink", NoopSink).unwrap()],
            )]),
            ManagedCheckpointRuntime::new(managed_root).unwrap(),
        )
        .unwrap()
    }

    fn null_placement_runner(managed_root: &std::path::Path) -> StreamingRunner {
        let plan = PipelineBuilder::new("python-null-redaction")
            .unwrap()
            .add_node("matrix", NullPlacementOperator::boxed())
            .unwrap()
            .compile_stream(
                &UdfRegistry::new().snapshot(),
                &StreamRequirements::default(),
            )
            .unwrap();
        let source_id = plan.source_binding_ids()[0].to_owned();
        let output_id = plan.sink_binding_ids()[0].to_owned();
        StreamingRunner::new(
            plan,
            BTreeMap::from([(
                source_id,
                SourceBinding::new(OneBatchSource {
                    batch: Some(native_batch()),
                }),
            )]),
            BTreeMap::from([(
                output_id,
                vec![SinkBinding::ordinary("sink", NoopSink).unwrap()],
            )]),
            ManagedCheckpointRuntime::new(managed_root).unwrap(),
        )
        .unwrap()
    }

    fn blocked_start_runner(
        managed_root: &std::path::Path,
        dropped: Arc<AtomicBool>,
    ) -> StreamingRunner {
        let plan = test_stream_plan("python-cancelled-start");
        let source_id = plan.source_binding_ids()[0].to_owned();
        let output_id = plan.sink_binding_ids()[0].to_owned();
        StreamingRunner::new(
            plan,
            BTreeMap::from([(source_id, SourceBinding::new(BlockedOpenSource { dropped }))]),
            BTreeMap::from([(
                output_id,
                vec![SinkBinding::ordinary("sink", NoopSink).unwrap()],
            )]),
            ManagedCheckpointRuntime::new(managed_root).unwrap(),
        )
        .unwrap()
    }

    fn blocking_close_runner(
        managed_root: &std::path::Path,
        closed: Arc<AtomicBool>,
        probe: Arc<CheckpointProbe>,
    ) -> StreamingRunner {
        let plan = test_stream_plan("python-lifecycle-observer");
        let source_id = plan.source_binding_ids()[0].to_owned();
        let output_id = plan.sink_binding_ids()[0].to_owned();
        StreamingRunner::new(
            plan,
            BTreeMap::from([(
                source_id,
                SourceBinding::new(BlockingCloseSource { closed, probe }),
            )]),
            BTreeMap::from([(
                output_id,
                vec![SinkBinding::ordinary("sink", NoopSink).unwrap()],
            )]),
            ManagedCheckpointRuntime::new(managed_root).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn owning_job_outlives_runner_and_waiter_cancellation() {
        Python::initialize();
        let directory = tempfile::tempdir().unwrap();
        let closed = Arc::new(AtomicBool::new(false));
        Python::attach(|py| {
            let locals = PyDict::new(py);
            let runner = Py::new(
                py,
                PyContinuousStreamingRunner::from_inner(pending_runner(
                    directory.path(),
                    Arc::clone(&closed),
                )),
            )
            .unwrap();
            locals.set_item("runner", runner).unwrap();
            py.run(
                &CString::new(
                    "import asyncio, gc\nasync def exercise():\n    owned_runner = runner\n    globals().pop('runner')\n    job = await owned_runner.start_async()\n    del owned_runner\n    gc.collect()\n    first_status = job.status()\n    assert first_status['state'] == 'running'\n    first_status['state'] = 'tampered'\n    assert job.status()['state'] == 'running'\n    waiter = asyncio.ensure_future(job.wait_async())\n    await asyncio.sleep(0)\n    waiter.cancel()\n    try:\n        await waiter\n    except asyncio.CancelledError:\n        pass\n    else:\n        raise AssertionError('cancelled wait observer returned')\n    assert job.status()['state'] == 'running'\n    cancelled = await job.cancel_async()\n    repeated = await job.cancel_async()\n    waited = await job.wait_async()\n    assert cancelled == repeated == waited\n    assert waited['state'] == 'cancelled'\n    assert waited['cause'] == 'explicit_cancel'\nasyncio.run(exercise())",
                )
                .unwrap(),
                Some(&locals),
                None,
            )
            .unwrap();
        });
        assert!(closed.load(Ordering::Acquire));
    }

    #[test]
    fn pending_native_wait_does_not_hold_the_gil() {
        Python::initialize();
        let directory = tempfile::tempdir().unwrap();
        let closed = Arc::new(AtomicBool::new(false));
        Python::attach(|py| {
            let locals = PyDict::new(py);
            let runner = Py::new(
                py,
                PyContinuousStreamingRunner::from_inner(pending_runner(
                    directory.path(),
                    Arc::clone(&closed),
                )),
            )
            .unwrap();
            locals.set_item("runner", runner).unwrap();
            py.run(
                &CString::new(
                    "import asyncio, threading\nasync def exercise():\n    job = await runner.start_async()\n    waiter = asyncio.ensure_future(job.wait_async())\n    await asyncio.sleep(0.05)\n    assert not waiter.done()\n    marker = []\n    worker = threading.Thread(target=lambda: marker.append('ran'))\n    worker.start()\n    worker.join(timeout=1)\n    assert marker == ['ran']\n    assert not worker.is_alive()\n    assert job.status()['state'] == 'running'\n    waiter.cancel()\n    try:\n        await waiter\n    except asyncio.CancelledError:\n        pass\n    else:\n        raise AssertionError('cancelled wait observer returned')\n    assert job.status()['state'] == 'running'\n    await job.cancel_async()\nasyncio.run(exercise())",
                )
                .unwrap(),
                Some(&locals),
                None,
            )
            .unwrap();
        });
        assert!(closed.load(Ordering::Acquire));
    }

    #[test]
    fn unawaited_start_does_not_consume_runner() {
        Python::initialize();
        let directory = tempfile::tempdir().unwrap();
        let closed = Arc::new(AtomicBool::new(false));
        Python::attach(|py| {
            let locals = PyDict::new(py);
            let runner = Py::new(
                py,
                PyContinuousStreamingRunner::from_inner(pending_runner(
                    directory.path(),
                    Arc::clone(&closed),
                )),
            )
            .unwrap();
            locals.set_item("runner", runner).unwrap();
            py.run(
                &CString::new(
                    "import asyncio, gc\nasync def exercise():\n    unstarted = runner.start_async()\n    del unstarted\n    gc.collect()\n    job = await runner.start_async()\n    outcome = await job.cancel_async()\n    assert outcome['state'] == 'cancelled'\nasyncio.run(exercise())",
                )
                .unwrap(),
                Some(&locals),
                None,
            )
            .unwrap();
        });
        assert!(closed.load(Ordering::Acquire));
    }

    #[test]
    fn cancelled_start_reaps_provisional_runtime_and_releases_lease() {
        Python::initialize();
        let directory = tempfile::tempdir().unwrap();
        let dropped = Arc::new(AtomicBool::new(false));
        Python::attach(|py| {
            let locals = PyDict::new(py);
            let runner = Py::new(
                py,
                PyContinuousStreamingRunner::from_inner(blocked_start_runner(
                    directory.path(),
                    Arc::clone(&dropped),
                )),
            )
            .unwrap();
            locals.set_item("runner", runner).unwrap();
            py.run(
                &CString::new(
                    "import asyncio\nasync def exercise():\n    launch = asyncio.ensure_future(runner.start_async())\n    await asyncio.sleep(0.05)\n    assert not launch.done()\n    launch.cancel()\n    try:\n        await launch\n    except asyncio.CancelledError:\n        pass\n    else:\n        raise AssertionError('cancelled start observer returned')\nasyncio.run(exercise())",
                )
                .unwrap(),
                Some(&locals),
                None,
            )
            .unwrap();
        });

        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                while !dropped.load(Ordering::Acquire) {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("cancelled start must drop provisional connector ownership");

            let replacement_closed = Arc::new(AtomicBool::new(false));
            let replacement = pending_runner(directory.path(), Arc::clone(&replacement_closed))
                .start()
                .await
                .expect("cancelled start must release the managed checkpoint lease");
            assert_eq!(
                replacement.cancel().await.state,
                calc_flow::JobState::Cancelled
            );
            assert!(replacement_closed.load(Ordering::Acquire));
        });
    }

    #[test]
    fn dropped_waiter_and_event_loop_release_job_and_checkpoint_lease() {
        Python::initialize();
        let directory = tempfile::tempdir().unwrap();
        let closed = Arc::new(AtomicBool::new(false));
        Python::attach(|py| {
            let locals = PyDict::new(py);
            let runner = Py::new(
                py,
                PyContinuousStreamingRunner::from_inner(pending_runner(
                    directory.path(),
                    Arc::clone(&closed),
                )),
            )
            .unwrap();
            locals.set_item("runner", runner).unwrap();
            py.run(
                &CString::new(
                    "import asyncio, gc\nasync def exercise():\n    owned_runner = runner\n    globals().pop('runner')\n    job = await owned_runner.start_async()\n    del owned_runner\n    wait_awaitable = job.wait_async()\n    native_waiter = asyncio.ensure_future(wait_awaitable)\n    await asyncio.sleep(0.05)\n    assert not native_waiter.done()\n    try:\n        wait_awaitable.__await__()\n    except RuntimeError as error:\n        assert 'already been awaited' in str(error)\n    else:\n        raise AssertionError('native wait observer was not started')\n    del wait_awaitable, native_waiter, job\n    gc.collect()\nasyncio.run(exercise())\ngc.collect()",
                )
                .unwrap(),
                Some(&locals),
                None,
            )
            .unwrap();
        });

        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                while !closed.load(Ordering::Acquire) {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("job GC must settle the source after event-loop close");

            let replacement_closed = Arc::new(AtomicBool::new(false));
            let replacement = pending_runner(directory.path(), Arc::clone(&replacement_closed))
                .start()
                .await
                .expect("the managed checkpoint lease must be reusable after GC");
            let outcome = replacement.cancel().await;
            assert_eq!(outcome.state, calc_flow::JobState::Cancelled);
            assert!(replacement_closed.load(Ordering::Acquire));
        });
    }

    #[test]
    fn checkpoint_awaiter_is_deferred_and_cancellation_detaches_only_observer() {
        Python::initialize();
        let directory = tempfile::tempdir().unwrap();
        let closed = Arc::new(AtomicBool::new(false));
        let probe = Arc::new(CheckpointProbe::new());
        Python::attach(|py| {
            let locals = PyDict::new(py);
            let runner = Py::new(
                py,
                PyContinuousStreamingRunner::from_inner(checkpoint_runner(
                    directory.path(),
                    Arc::clone(&closed),
                    Arc::clone(&probe),
                )),
            )
            .unwrap();
            let python_probe = Py::new(
                py,
                PyCheckpointProbe {
                    inner: Arc::clone(&probe),
                },
            )
            .unwrap();
            locals.set_item("runner", runner).unwrap();
            locals.set_item("probe", python_probe).unwrap();
            py.run(
                &CString::new(
                    "import asyncio, gc\nasync def exercise():\n    job = await runner.start_async()\n    unstarted = job.trigger_checkpoint_async()\n    await asyncio.sleep(0.05)\n    started_without_await = probe.entered\n    if started_without_await:\n        probe.fire()\n    del unstarted\n    gc.collect()\n    assert not started_without_await\n    checkpoint = asyncio.ensure_future(job.trigger_checkpoint_async())\n    while not probe.entered:\n        await asyncio.sleep(0)\n    checkpoint.cancel()\n    try:\n        await checkpoint\n    except asyncio.CancelledError:\n        pass\n    else:\n        raise AssertionError('cancelled checkpoint observer returned')\n    probe.fire()\n    outcome = await job.shutdown_async()\n    assert outcome['state'] == 'completed'\n    assert outcome['completed_epoch'] >= 1\nasyncio.run(exercise())",
                )
                .unwrap(),
                Some(&locals),
                None,
            )
            .unwrap();
        });
        assert!(closed.load(Ordering::Acquire));
        assert!(probe.commits.load(Ordering::Acquire) >= 1);
    }

    #[test]
    fn lifecycle_awaiter_cancellation_preserves_native_convergence() {
        Python::initialize();
        let shutdown_directory = tempfile::tempdir().unwrap();
        let cancel_directory = tempfile::tempdir().unwrap();
        let shutdown_closed = Arc::new(AtomicBool::new(false));
        let cancel_closed = Arc::new(AtomicBool::new(false));
        let shutdown_probe = Arc::new(CheckpointProbe::new());
        let cancel_probe = Arc::new(CheckpointProbe::new());
        Python::attach(|py| {
            let locals = PyDict::new(py);
            let shutdown_runner = Py::new(
                py,
                PyContinuousStreamingRunner::from_inner(blocking_close_runner(
                    shutdown_directory.path(),
                    Arc::clone(&shutdown_closed),
                    Arc::clone(&shutdown_probe),
                )),
            )
            .unwrap();
            let cancel_runner = Py::new(
                py,
                PyContinuousStreamingRunner::from_inner(blocking_close_runner(
                    cancel_directory.path(),
                    Arc::clone(&cancel_closed),
                    Arc::clone(&cancel_probe),
                )),
            )
            .unwrap();
            let python_shutdown_probe = Py::new(
                py,
                PyCheckpointProbe {
                    inner: Arc::clone(&shutdown_probe),
                },
            )
            .unwrap();
            let python_cancel_probe = Py::new(
                py,
                PyCheckpointProbe {
                    inner: Arc::clone(&cancel_probe),
                },
            )
            .unwrap();
            locals.set_item("shutdown_runner", shutdown_runner).unwrap();
            locals.set_item("cancel_runner", cancel_runner).unwrap();
            locals
                .set_item("shutdown_probe", python_shutdown_probe)
                .unwrap();
            locals
                .set_item("cancel_probe", python_cancel_probe)
                .unwrap();
            py.run(
                &CString::new(
                    "import asyncio, gc\nasync def cancel_observer(operation, probe):\n    observer = asyncio.ensure_future(operation())\n    while not probe.entered:\n        await asyncio.sleep(0)\n    observer.cancel()\n    try:\n        await observer\n    except asyncio.CancelledError:\n        pass\n    else:\n        raise AssertionError('cancelled lifecycle observer returned')\n    probe.fire()\n    return await operation()\nasync def exercise():\n    shutdown_job = await shutdown_runner.start_async()\n    unstarted = shutdown_job.shutdown_async()\n    await asyncio.sleep(0.05)\n    assert shutdown_job.status()['state'] == 'running'\n    del unstarted\n    gc.collect()\n    shutdown = await cancel_observer(shutdown_job.shutdown_async, shutdown_probe)\n    assert shutdown['state'] == 'completed'\n    assert shutdown['cause'] == 'graceful_shutdown'\n    cancel_job = await cancel_runner.start_async()\n    cancelled = await cancel_observer(cancel_job.cancel_async, cancel_probe)\n    assert cancelled['state'] == 'cancelled'\n    assert cancelled['cause'] == 'explicit_cancel'\nasyncio.run(exercise())",
                )
                .unwrap(),
                Some(&locals),
                None,
            )
            .unwrap();
        });
        assert!(shutdown_closed.load(Ordering::Acquire));
        assert!(cancel_closed.load(Ordering::Acquire));
    }

    #[test]
    fn start_error_is_frozen_and_contains_only_safe_fields() {
        Python::initialize();
        let directory = tempfile::tempdir().unwrap();
        Python::attach(|py| {
            let locals = PyDict::new(py);
            let module = pyo3::types::PyModule::new(py, "_native").unwrap();
            super::register(&module).unwrap();
            let runner = Py::new(
                py,
                PyContinuousStreamingRunner::from_inner(failing_runner(directory.path())),
            )
            .unwrap();
            locals.set_item("runner", runner).unwrap();
            py.run(
                &CString::new(
                    "import asyncio, traceback\nasync def exercise():\n    try:\n        await runner.start_async()\n    except Exception as error:\n        assert type(error).__name__ == 'StreamingRuntimeError'\n        assert error.category == 'connector'\n        assert error.message == str(error)\n        assert error.job_id is not None\n        assert error.epoch is None\n        assert error.checkpoint_phase is None\n        assert error.component_kind == 'source'\n        assert error.component_id == 'input'\n        assert error.diagnostic_id is None\n        assert error.position == 0\n        assert error.__cause__ is None\n        assert error.__context__ is None\n        rendered = repr(error) + str(error) + ''.join(traceback.format_exception(error)) + repr(vars(error))\n        for sentinel in ('private-connector-payload-redaction-sentinel', 'python-private-provider', 'private-source', 'private-version'):\n            assert sentinel not in rendered\n        try:\n            error.category = 'tampered'\n        except AttributeError:\n            pass\n        else:\n            raise AssertionError('safe exception fields must be read-only')\n        backing = error._calc_flow_safe_fields\n        try:\n            backing['category'] = 'tampered-through-dict'\n        except TypeError:\n            pass\n        else:\n            raise AssertionError('safe exception backing must be immutable')\n        try:\n            error._calc_flow_safe_fields = {'category': 'tampered-through-replacement'}\n        except AttributeError:\n            pass\n        else:\n            raise AssertionError('safe exception backing must not be replaceable')\n        vars(error)['_calc_flow_safe_fields'] = {'category': 'shadowed'}\n        assert error._calc_flow_safe_fields['category'] == 'connector'\n        assert error.category == 'connector'\n        assert error.message == str(error)\n    else:\n        raise AssertionError('start unexpectedly succeeded')\nasyncio.run(exercise())",
                )
                .unwrap(),
                Some(&locals),
                None,
            )
            .unwrap();
        });
    }

    #[tokio::test]
    async fn terminal_null_placement_error_is_redacted_in_rust_and_python() {
        const NULL_MESSAGE: &str =
            "static_inputs.weights.nulls: Array API placement does not support null elements";
        Python::initialize();
        let directory = tempfile::tempdir().unwrap();
        let job = null_placement_runner(directory.path())
            .start()
            .await
            .unwrap();
        let outcome = job.wait().await;

        assert_eq!(
            outcome
                .errors
                .iter()
                .filter(|error| error.message() == NULL_MESSAGE)
                .count(),
            1
        );
        let rendered_rust = format!("{outcome:?}");
        for sentinel in [
            "false-true",
            "positions",
            "[1,3]",
            "index-1",
            "index-3",
            "424242",
            "0x31337",
        ] {
            assert!(
                !rendered_rust.contains(sentinel),
                "Rust outcome leaked sentinel {sentinel:?}"
            );
        }

        Python::attach(|py| {
            let locals = PyDict::new(py);
            locals
                .set_item("outcome", super::job_outcome_to_py(py, &outcome).unwrap())
                .unwrap();
            py.run(
                &CString::new(
                    "messages = tuple(error['message'] for error in outcome['errors'])\nassert messages.count('static_inputs.weights.nulls: Array API placement does not support null elements') == 1\nrendered = repr(outcome)\nfor sentinel in ('false-true', 'positions', '[1,3]', 'index-1', 'index-3', '424242', '0x31337'):\n    assert sentinel not in rendered, sentinel",
                )
                .unwrap(),
                Some(&locals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn start_error_clears_active_exception_context() {
        Python::initialize();
        let directory = tempfile::tempdir().unwrap();
        Python::attach(|py| {
            let locals = PyDict::new(py);
            let runner = Py::new(
                py,
                PyContinuousStreamingRunner::from_inner(failing_runner(directory.path())),
            )
            .unwrap();
            locals.set_item("runner", runner).unwrap();
            py.run(
                &CString::new(
                    "import asyncio, traceback\nACTIVE_CONTEXT_SENTINEL = 'active-exception-sensitive-sentinel'\nasync def exercise():\n    try:\n        raise RuntimeError(ACTIVE_CONTEXT_SENTINEL)\n    except RuntimeError:\n        try:\n            await runner.start_async()\n        except Exception as error:\n            assert type(error).__name__ == 'StreamingRuntimeError'\n            assert error.__cause__ is None\n            assert BaseException.__context__.__get__(error) is None\n            assert error.__context__ is None\n            rendered = ''.join(traceback.format_exception(error))\n            assert ACTIVE_CONTEXT_SENTINEL not in rendered\n        else:\n            raise AssertionError('start unexpectedly succeeded')\nasyncio.run(exercise())",
                )
                .unwrap(),
                Some(&locals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn start_error_native_backing_cannot_be_replaced() {
        Python::initialize();
        let directory = tempfile::tempdir().unwrap();
        Python::attach(|py| {
            let locals = PyDict::new(py);
            let runner = Py::new(
                py,
                PyContinuousStreamingRunner::from_inner(failing_runner(directory.path())),
            )
            .unwrap();
            locals.set_item("runner", runner).unwrap();
            py.run(
                &CString::new(
                    "import asyncio\nasync def exercise():\n    try:\n        await runner.start_async()\n    except Exception as error:\n        original_fields = dict(error._calc_flow_safe_fields)\n        assert error.category == 'connector'\n        try:\n            error._calc_flow_native_safe_fields = ('tampered',) * 9\n        except AttributeError:\n            pass\n        else:\n            raise AssertionError('native safe exception backing must not be replaceable')\n        assert error.category == 'connector'\n        assert dict(error._calc_flow_safe_fields) == original_fields\n        try:\n            del error._calc_flow_native_safe_fields\n        except AttributeError:\n            pass\n        else:\n            raise AssertionError('native safe exception backing must not be deletable')\n        assert error.category == 'connector'\n        assert dict(error._calc_flow_safe_fields) == original_fields\n    else:\n        raise AssertionError('start unexpectedly succeeded')\nasyncio.run(exercise())",
                )
                .unwrap(),
                Some(&locals),
                None,
            )
            .unwrap();
        });
    }
}
