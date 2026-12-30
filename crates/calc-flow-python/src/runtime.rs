use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use parking_lot::Mutex;
use pyo3::{
    PyTraverseError, PyVisit,
    exceptions::PyRuntimeError,
    prelude::*,
    types::{PyAny, PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple},
};

use crate::config::PythonRoot;

mod dispatch;
use dispatch::{DispatchEntry, DispatchState, PythonAwaitDispatcher};
mod profile;
use profile::{CallbackProbe, CallbackProfile, CallbackTrace};

fn provider_error(name: &str, error: impl std::fmt::Display) -> calc_flow::CalcFlowError {
    calc_flow::CalcFlowError::ExternalProvider {
        provider: "python".into(),
        name: name.into(),
        version: "1".into(),
        message: error.to_string(),
    }
}

pub(crate) struct PythonAwaitRegistry {
    pending: AtomicU64,
    idle: tokio::sync::Notify,
    profile: OnceLock<Arc<CallbackProfile>>,
}

pub(crate) struct PythonAsyncTools {
    pub(super) event_loop: Arc<PythonRoot>,
    pub(super) context: Arc<PythonRoot>,
    pub(super) is_awaitable: Arc<PythonRoot>,
    pub(super) coroutine_type: Arc<PythonRoot>,
    pub(super) asyncio_task: Arc<PythonRoot>,
    pub(super) asyncio_ensure_future: Arc<PythonRoot>,
}

fn import_root(py: Python<'_>, module: &str, attr: &str) -> PyResult<Arc<PythonRoot>> {
    Ok(Arc::new(PythonRoot::new(
        py.import(module)?.getattr(attr)?.unbind(),
    )))
}

impl PythonAsyncTools {
    fn capture(py: Python<'_>, event_loop: Py<PyAny>) -> PyResult<Self> {
        let context = py
            .import(pyo3::intern!(py, "contextvars"))?
            .call_method0(pyo3::intern!(py, "copy_context"))?;
        Ok(Self {
            event_loop: Arc::new(PythonRoot::new(event_loop)),
            context: Arc::new(PythonRoot::new(context.unbind())),
            is_awaitable: import_root(py, "inspect", "isawaitable")?,
            coroutine_type: import_root(py, "types", "CoroutineType")?,
            asyncio_task: import_root(py, "asyncio", "Task")?,
            asyncio_ensure_future: import_root(py, "asyncio", "ensure_future")?,
        })
    }

    pub(super) fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(self.event_loop.object())?;
        visit.call(self.context.object())?;
        visit.call(self.is_awaitable.object())?;
        visit.call(self.coroutine_type.object())?;
        visit.call(self.asyncio_task.object())?;
        visit.call(self.asyncio_ensure_future.object())
    }
}

pub(crate) struct PythonAsyncContext {
    tools: Arc<PythonAsyncTools>,
    dispatcher: Arc<PythonRoot>,
    dispatch_state: Arc<DispatchState>,
}

impl PythonAsyncContext {
    pub(crate) fn capture(py: Python<'_>) -> PyResult<Self> {
        let event_loop = py
            .import(pyo3::intern!(py, "asyncio"))?
            .call_method0(pyo3::intern!(py, "get_running_loop"))?;
        Self::capture_for_loop(py, event_loop.unbind())
    }

    pub(super) fn capture_for_loop(py: Python<'_>, event_loop: Py<PyAny>) -> PyResult<Self> {
        let tools = Arc::new(PythonAsyncTools::capture(py, event_loop.clone_ref(py))?);
        let dispatch_state = Arc::new(DispatchState::new());
        let dispatcher = Py::new(
            py,
            PythonAwaitDispatcher::with_shared(
                event_loop,
                Arc::clone(&tools),
                Arc::clone(&dispatch_state),
            ),
        )?;
        Ok(Self {
            tools,
            dispatcher: Arc::new(PythonRoot::new(dispatcher.into_any())),
            dispatch_state,
        })
    }

    pub(crate) fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.tools.traverse(visit)?;
        visit.call(self.dispatcher.object())
    }
}

impl PythonAwaitRegistry {
    pub(crate) fn new() -> Self {
        Self {
            pending: AtomicU64::new(0),
            idle: tokio::sync::Notify::new(),
            profile: OnceLock::new(),
        }
    }

    pub(crate) fn enable_profiling(&self) {
        self.profile
            .get_or_init(|| Arc::new(CallbackProfile::default()));
    }

    pub(crate) fn take_profile(&self) -> serde_json::Result<String> {
        self.profile.get().map_or_else(
            || Ok("{\"records\":[],\"dropped\":0}".into()),
            |profile| profile.take_json(),
        )
    }

    fn retain(self: &Arc<Self>) -> PythonAwaitLease {
        self.pending.fetch_add(1, Ordering::AcqRel);
        PythonAwaitLease {
            registry: Arc::clone(self),
        }
    }

    pub(crate) async fn wait_idle(&self) {
        loop {
            let notified = self.idle.notified();
            if self.pending.load(Ordering::Acquire) == 0 {
                return;
            }
            notified.await;
        }
    }
}

struct PythonAwaitLease {
    registry: Arc<PythonAwaitRegistry>,
}

impl Drop for PythonAwaitLease {
    fn drop(&mut self) {
        let previous = self.registry.pending.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(previous > 0);
        if previous == 1 {
            self.registry.idle.notify_waiters();
        }
    }
}

struct PythonAwaitState {
    native_owner: AtomicBool,
    cancel_requested: AtomicBool,
    event_loop: Arc<PythonRoot>,
    task: Mutex<Option<Arc<PythonRoot>>>,
}

impl PythonAwaitState {
    fn new(event_loop: Py<PyAny>) -> Self {
        Self::new_from_root(Arc::new(PythonRoot::new(event_loop)))
    }

    fn new_from_root(event_loop: Arc<PythonRoot>) -> Self {
        Self {
            native_owner: AtomicBool::new(false),
            cancel_requested: AtomicBool::new(false),
            event_loop,
            task: Mutex::new(None),
        }
    }

    fn register_task(&self, task: Py<PyAny>) {
        let previous = self.task.lock().replace(Arc::new(PythonRoot::new(task)));
        drop(previous);
        if self.cancel_requested.load(Ordering::Acquire) {
            self.schedule_cancel();
        }
    }

    fn clear_task(&self) {
        let task = self.task.lock().take();
        drop(task);
    }

    fn request_cancel(&self) {
        self.cancel_requested.store(true, Ordering::Release);
        self.schedule_cancel();
    }

    fn schedule_cancel(&self) {
        let task = self.task.lock().clone();
        let event_loop = Arc::clone(&self.event_loop);
        let Some(task) = task else {
            return;
        };
        let _ = Python::attach(|py| {
            let cancel = task
                .object()
                .bind(py)
                .getattr(pyo3::intern!(py, "cancel"))?;
            event_loop
                .object()
                .bind(py)
                .call_method1(pyo3::intern!(py, "call_soon_threadsafe"), (cancel,))?;
            Ok::<(), PyErr>(())
        });
    }

    fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        // The Rust cancellation guard owns these shared references until
        // completion or cancellation handoff. Counting them as internal GC
        // edges would let Python reclaim a task still awaited by the runtime.
        if self.native_owner.load(Ordering::Acquire) {
            return Ok(());
        }
        let task = self.task.lock().clone();
        visit.call(self.event_loop.object())?;
        if let Some(task) = task {
            visit.call(task.object())?;
        }
        Ok(())
    }
}

struct PythonAwaitCompletion {
    sender: Mutex<Option<tokio::sync::oneshot::Sender<PyResult<Py<PyAny>>>>>,
    lease: Mutex<Option<PythonAwaitLease>>,
    trace: Option<Arc<CallbackTrace>>,
}

impl PythonAwaitCompletion {
    fn send(&self, result: PyResult<Py<PyAny>>) {
        let sender = self.sender.lock().take();
        let lease = self.lease.lock().take();
        drop(lease);
        if let Some(sender) = sender {
            if let Some(trace) = &self.trace {
                trace.completed();
            }
            let _ = sender.send(result);
        }
    }
}

#[pyclass]
struct PythonAwaitCompleter {
    state: Option<Arc<PythonAwaitState>>,
    completion: Arc<PythonAwaitCompletion>,
}

#[pymethods]
impl PythonAwaitCompleter {
    fn __call__(&mut self, task: &Bound<'_, PyAny>) {
        let result = task
            .call_method0(pyo3::intern!(task.py(), "result"))
            .map(Bound::unbind);
        if let Some(state) = self.state.take() {
            state.clear_task();
        }
        self.completion.send(result);
    }

    #[allow(clippy::needless_pass_by_value)]
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(state) = &self.state {
            state.traverse(&visit)?;
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        let state = self.state.take();
        if let Some(state) = state {
            state.request_cancel();
        }
    }
}

#[pyclass]
struct PythonAwaitScheduler {
    awaitable: Option<Py<PyAny>>,
    is_coroutine: bool,
    context: Option<Py<PyAny>>,
    state: Option<Arc<PythonAwaitState>>,
    completion: Arc<PythonAwaitCompletion>,
}

impl PythonAwaitScheduler {
    /// Called only by the captured Python loop, never on a Tokio worker.
    fn create_task<'py>(
        py: Python<'py>,
        awaitable: Py<PyAny>,
        state: &PythonAwaitState,
        is_coroutine: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let asyncio = py.import(pyo3::intern!(py, "asyncio"))?;
        let event_loop = state.event_loop.object().bind(py);
        if is_coroutine
            && event_loop
                .call_method0(pyo3::intern!(py, "get_task_factory"))?
                .is_none()
        {
            Self::eager_task(&asyncio, awaitable, state)
        } else {
            // Futures, custom awaitables, and configured task factories keep
            // their existing asyncio scheduling policy.
            asyncio
                .getattr(pyo3::intern!(py, "ensure_future"))?
                .call1((awaitable,))
        }
    }

    fn eager_task<'py>(
        asyncio: &Bound<'py, PyModule>,
        awaitable: Py<PyAny>,
        state: &PythonAwaitState,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = asyncio.py();
        let kwargs = PyDict::new(py);
        kwargs.set_item(pyo3::intern!(py, "loop"), state.event_loop.object())?;
        // Task copies the dispatch context instead of re-entering it. A
        // queued cancellation cannot start an unstarted coroutine eagerly.
        #[cfg(any(feature = "legacy-python", not(Py_3_13)))]
        let supports_eager_start = *{
            static SUPPORTS_EAGER_START: OnceLock<bool> = OnceLock::new();
            SUPPORTS_EAGER_START.get_or_init(|| py.version_info() >= (3, 12))
        };
        #[cfg(all(not(feature = "legacy-python"), Py_3_13))]
        let supports_eager_start = true;
        if supports_eager_start {
            kwargs.set_item(
                pyo3::intern!(py, "eager_start"),
                !state.cancel_requested.load(Ordering::Acquire),
            )?;
        }
        asyncio
            .getattr(pyo3::intern!(py, "Task"))?
            .call((awaitable,), Some(&kwargs))
    }

    fn take_request(&mut self) -> PyResult<(Py<PyAny>, Arc<PythonAwaitState>)> {
        let awaitable = self
            .awaitable
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("Python awaitable was already scheduled"))?;
        let state = self
            .state
            .clone()
            .ok_or_else(|| PyRuntimeError::new_err("Python await state was already scheduled"))?;
        Ok((awaitable, state))
    }

    fn finish_if_ready(&mut self, task: &Bound<'_, PyAny>) -> PyResult<bool> {
        let py = task.py();
        if !task.call_method0(pyo3::intern!(py, "done"))?.is_truthy()? {
            return Ok(false);
        }
        let result = task
            .call_method0(pyo3::intern!(py, "result"))
            .map(Bound::unbind);
        self.state.take();
        self.completion.send(result);
        Ok(true)
    }

    fn schedule(&mut self, py: Python<'_>) -> PyResult<()> {
        let (awaitable, state) = self.take_request()?;
        let task = Self::create_task(py, awaitable, &state, self.is_coroutine)?;
        if state.cancel_requested.load(Ordering::Acquire) {
            task.call_method0(pyo3::intern!(py, "cancel"))?;
        }
        if self.finish_if_ready(&task)? {
            return Ok(());
        }
        state.register_task(task.clone().unbind());
        self.install_completer(py, &task, &state)?;
        self.state.take();
        Ok(())
    }

    fn install_completer(
        &self,
        py: Python<'_>,
        task: &Bound<'_, PyAny>,
        state: &Arc<PythonAwaitState>,
    ) -> PyResult<()> {
        let completer = match Py::new(
            py,
            PythonAwaitCompleter {
                state: Some(Arc::clone(state)),
                completion: Arc::clone(&self.completion),
            },
        ) {
            Ok(completer) => completer,
            Err(error) => {
                state.request_cancel();
                return Err(error);
            }
        };
        if let Err(error) = task.call_method1(pyo3::intern!(py, "add_done_callback"), (completer,))
        {
            state.request_cancel();
            return Err(error);
        }
        Ok(())
    }
}

#[pymethods]
impl PythonAwaitScheduler {
    fn __call__(&mut self, py: Python<'_>) {
        if let Some(trace) = &self.completion.trace {
            trace.dispatched();
        }
        let result = self.schedule(py);
        let context = self.context.take();
        drop(context);
        if let Err(error) = result {
            if let Some(state) = self.state.take() {
                state.request_cancel();
            }
            self.completion.send(Err(error));
        }
    }

    #[allow(clippy::needless_pass_by_value)]
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(awaitable) = &self.awaitable {
            visit.call(awaitable)?;
        }
        if let Some(context) = &self.context {
            visit.call(context)?;
        }
        if let Some(state) = &self.state {
            state.traverse(&visit)?;
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        let awaitable = self.awaitable.take();
        let context = self.context.take();
        let state = self.state.take();
        drop(awaitable);
        drop(context);
        if let Some(state) = state {
            state.request_cancel();
        }
    }
}

struct PythonAwaitCancelGuard {
    state: Option<Arc<PythonAwaitState>>,
}

impl PythonAwaitCancelGuard {
    fn new(state: Arc<PythonAwaitState>) -> Self {
        state.native_owner.store(true, Ordering::Release);
        Self { state: Some(state) }
    }

    fn disarm(&mut self) {
        if let Some(state) = self.state.take() {
            state.native_owner.store(false, Ordering::Release);
        }
    }

    fn cancel(&mut self) {
        if let Some(state) = &self.state {
            state.request_cancel();
        }
        self.disarm();
    }
}

impl Drop for PythonAwaitCancelGuard {
    fn drop(&mut self) {
        self.cancel();
    }
}

type PythonAwaitReceiver = tokio::sync::oneshot::Receiver<PyResult<Py<PyAny>>>;

fn is_python_awaitable(
    py: Python<'_>,
    value: &Py<PyAny>,
    tools: &PythonAsyncTools,
) -> PyResult<bool> {
    tools
        .is_awaitable
        .object()
        .bind(py)
        .call1((value.bind(py),))?
        .is_truthy()
}

fn python_async_context(
    py: Python<'_>,
    context: &PythonAsyncContext,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    Ok((
        context.tools.event_loop.object().clone_ref(py),
        context
            .tools
            .context
            .object()
            .bind(py)
            .call_method0(pyo3::intern!(py, "copy"))?
            .unbind(),
    ))
}

fn supports_task_context(py: Python<'_>) -> bool {
    #[cfg(any(feature = "legacy-python", not(Py_3_13)))]
    {
        static SUPPORTS_TASK_CONTEXT: OnceLock<bool> = OnceLock::new();
        *SUPPORTS_TASK_CONTEXT.get_or_init(|| py.version_info() >= (3, 11))
    }
    #[cfg(all(not(feature = "legacy-python"), Py_3_13))]
    {
        let _ = py;
        true
    }
}

fn supports_eager_start(py: Python<'_>) -> bool {
    #[cfg(any(feature = "legacy-python", not(Py_3_13)))]
    {
        static SUPPORTS_EAGER_START: OnceLock<bool> = OnceLock::new();
        *SUPPORTS_EAGER_START.get_or_init(|| py.version_info() >= (3, 12))
    }
    #[cfg(all(not(feature = "legacy-python"), Py_3_13))]
    {
        let _ = py;
        true
    }
}

struct TypedCompletion<T> {
    sender: Mutex<Option<tokio::sync::oneshot::Sender<calc_flow::Result<T>>>>,
    lease: Mutex<Option<PythonAwaitLease>>,
    trace: Option<Arc<CallbackTrace>>,
}

impl<T> TypedCompletion<T> {
    fn send(&self, result: calc_flow::Result<T>) {
        let sender = self.sender.lock().take();
        let lease = self.lease.lock().take();
        drop(lease);
        if let Some(sender) = sender {
            if let Some(trace) = &self.trace {
                trace.completed();
            }
            let _ = sender.send(result);
        }
    }

    fn clear(&self) {
        let sender = self.sender.lock().take();
        let lease = self.lease.lock().take();
        drop(sender);
        drop(lease);
    }
}

type TypedTaskFinisher =
    Box<dyn FnOnce(Python<'_>, &PythonAsyncTools, PyResult<Bound<'_, PyAny>>) + Send>;

#[pyclass]
struct TypedAwaitCompleter {
    state: Option<Arc<PythonAwaitState>>,
    tools: Option<Arc<PythonAsyncTools>>,
    finish: Mutex<Option<TypedTaskFinisher>>,
}

#[pymethods]
impl TypedAwaitCompleter {
    fn __call__(&mut self, task: &Bound<'_, PyAny>) {
        let py = task.py();
        let result = task.call_method0(pyo3::intern!(py, "result"));
        if let Some(state) = self.state.take() {
            state.clear_task();
        }
        let tools = self.tools.take();
        let finish = self.finish.lock().take();
        if let (Some(tools), Some(finish)) = (tools, finish) {
            finish(py, &tools, result);
        }
    }

    #[allow(clippy::needless_pass_by_value)]
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(state) = &self.state {
            state.traverse(&visit)?;
        }
        if let Some(tools) = &self.tools {
            tools.traverse(&visit)?;
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        self.finish.lock().take();
        self.tools.take();
        if let Some(state) = self.state.take() {
            state.request_cancel();
        }
    }
}

fn create_eager_task_in_context<'py>(
    py: Python<'py>,
    awaitable: Py<PyAny>,
    tools: &PythonAsyncTools,
    state: &PythonAwaitState,
    copied_ctx: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let kwargs = PyDict::new(py);
    kwargs.set_item(pyo3::intern!(py, "loop"), tools.event_loop.object())?;
    if supports_eager_start(py) {
        kwargs.set_item(
            pyo3::intern!(py, "eager_start"),
            !state.cancel_requested.load(Ordering::Acquire),
        )?;
    }
    if supports_task_context(py) {
        kwargs.set_item(pyo3::intern!(py, "context"), copied_ctx)?;
        return tools
            .asyncio_task
            .object()
            .bind(py)
            .call((awaitable,), Some(&kwargs));
    }
    copied_ctx.call_method(
        pyo3::intern!(py, "run"),
        (tools.asyncio_task.object(), awaitable),
        Some(&kwargs),
    )
}

fn create_task_in_context<'py>(
    py: Python<'py>,
    awaitable: Py<PyAny>,
    tools: &PythonAsyncTools,
    state: &PythonAwaitState,
    is_coroutine: bool,
    has_task_factory: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let copied_ctx = tools
        .context
        .object()
        .bind(py)
        .call_method0(pyo3::intern!(py, "copy"))?;
    if !is_coroutine || has_task_factory {
        return copied_ctx.call_method1(
            pyo3::intern!(py, "run"),
            (tools.asyncio_ensure_future.object(), awaitable),
        );
    }
    create_eager_task_in_context(py, awaitable, tools, state, &copied_ctx)
}

struct DirectDispatchCall<T, F, D> {
    callback_name: &'static str,
    invoke: F,
    decode: D,
    state: Arc<PythonAwaitState>,
    tools: Arc<PythonAsyncTools>,
    completion: Arc<TypedCompletion<T>>,
}

struct DirectDispatchTail<T, D> {
    callback_name: &'static str,
    decode: D,
    state: Arc<PythonAwaitState>,
    tools: Arc<PythonAsyncTools>,
    completion: Arc<TypedCompletion<T>>,
}

impl<T, D> DirectDispatchTail<T, D>
where
    T: Send + 'static,
    D: FnOnce(Python<'_>, bool, PyResult<Bound<'_, PyAny>>) -> calc_flow::Result<T>
        + Send
        + 'static,
{
    fn install_completer(
        py: Python<'_>,
        task: &Bound<'_, PyAny>,
        state: &Arc<PythonAwaitState>,
        tools: Arc<PythonAsyncTools>,
        completion: Arc<TypedCompletion<T>>,
        has_factory: bool,
        decode: D,
    ) -> PyResult<()> {
        let finish: TypedTaskFinisher = Box::new(move |py, _tools, outcome| {
            completion.send(decode(py, has_factory, outcome));
        });
        let completer = Py::new(
            py,
            TypedAwaitCompleter {
                state: Some(Arc::clone(state)),
                tools: Some(tools),
                finish: Mutex::new(Some(finish)),
            },
        );
        let completer = match completer {
            Ok(completer) => completer,
            Err(error) => {
                state.request_cancel();
                return Err(error);
            }
        };
        if let Err(error) = task.call_method1(pyo3::intern!(py, "add_done_callback"), (completer,))
        {
            state.request_cancel();
            return Err(error);
        }
        Ok(())
    }

    fn dispatch_value(
        self,
        py: Python<'_>,
        tools: &PythonAsyncTools,
        value: Py<PyAny>,
        has_factory: bool,
    ) {
        let is_coroutine = match classify_awaitable(py, &value, tools) {
            Ok(Some(is_coroutine)) => is_coroutine,
            Ok(None) => {
                let decoded = (self.decode)(py, has_factory, Ok(value.into_bound(py)));
                self.completion.send(decoded);
                return;
            }
            Err(error) => {
                self.completion
                    .send(Err(provider_error(self.callback_name, error)));
                return;
            }
        };
        self.drive_task(py, tools, value, is_coroutine, has_factory);
    }

    fn drive_task(
        self,
        py: Python<'_>,
        tools: &PythonAsyncTools,
        value: Py<PyAny>,
        is_coroutine: bool,
        has_factory: bool,
    ) {
        let task = match create_task_in_context(
            py,
            value,
            tools,
            &self.state,
            is_coroutine,
            has_factory,
        ) {
            Ok(task) => task,
            Err(error) => {
                self.state.request_cancel();
                self.completion
                    .send(Err(provider_error(self.callback_name, error)));
                return;
            }
        };
        match finish_or_cancel_task(&task, &self.state) {
            Ok(Some(outcome)) => self
                .completion
                .send((self.decode)(py, has_factory, outcome)),
            Ok(None) => self.attach_completer(py, &task, has_factory),
            Err(error) => {
                self.state.request_cancel();
                self.completion
                    .send(Err(provider_error(self.callback_name, error)));
            }
        }
    }

    fn attach_completer(self, py: Python<'_>, task: &Bound<'_, PyAny>, has_factory: bool) {
        self.state.register_task(task.clone().unbind());
        if let Err(error) = Self::install_completer(
            py,
            task,
            &self.state,
            self.tools,
            Arc::clone(&self.completion),
            has_factory,
            self.decode,
        ) {
            self.completion
                .send(Err(provider_error(self.callback_name, error)));
        }
    }
}

impl<T, F, D> DirectDispatchCall<T, F, D>
where
    T: Send + 'static,
    F: FnOnce(Python<'_>, bool) -> calc_flow::Result<Py<PyAny>> + Send + 'static,
    D: FnOnce(Python<'_>, bool, PyResult<Bound<'_, PyAny>>) -> calc_flow::Result<T>
        + Send
        + 'static,
{
    fn execute(self, py: Python<'_>, tools: &PythonAsyncTools) {
        let Self {
            callback_name,
            invoke,
            decode,
            state,
            tools: owned_tools,
            completion,
        } = self;
        let has_factory = match has_task_factory(py, tools) {
            Ok(flag) => flag,
            Err(error) => {
                completion.send(Err(provider_error(callback_name, error)));
                return;
            }
        };
        let value = match invoke(py, has_factory) {
            Ok(value) => value,
            Err(error) => {
                completion.send(Err(error));
                return;
            }
        };
        DirectDispatchTail {
            callback_name,
            decode,
            state,
            tools: owned_tools,
            completion,
        }
        .dispatch_value(py, tools, value, has_factory);
    }
}

fn has_task_factory(py: Python<'_>, tools: &PythonAsyncTools) -> PyResult<bool> {
    Ok(!tools
        .event_loop
        .object()
        .bind(py)
        .call_method0(pyo3::intern!(py, "get_task_factory"))?
        .is_none())
}

fn classify_awaitable(
    py: Python<'_>,
    value: &Py<PyAny>,
    tools: &PythonAsyncTools,
) -> PyResult<Option<bool>> {
    if value
        .bind(py)
        .get_type()
        .is(tools.coroutine_type.object().bind(py))
    {
        return Ok(Some(true));
    }
    if is_python_awaitable(py, value, tools)? {
        return Ok(Some(false));
    }
    Ok(None)
}

fn finish_or_cancel_task<'py>(
    task: &Bound<'py, PyAny>,
    state: &PythonAwaitState,
) -> PyResult<Option<PyResult<Bound<'py, PyAny>>>> {
    let py = task.py();
    if state.cancel_requested.load(Ordering::Acquire) {
        task.call_method0(pyo3::intern!(py, "cancel"))?;
    }
    if task.call_method0(pyo3::intern!(py, "done"))?.is_truthy()? {
        return Ok(Some(task.call_method0(pyo3::intern!(py, "result"))));
    }
    Ok(None)
}

impl<T, F, D> DispatchEntry for DirectDispatchCall<T, F, D>
where
    T: Send + 'static,
    F: FnOnce(Python<'_>, bool) -> calc_flow::Result<Py<PyAny>> + Send + 'static,
    D: FnOnce(Python<'_>, bool, PyResult<Bound<'_, PyAny>>) -> calc_flow::Result<T>
        + Send
        + 'static,
{
    fn run(self: Box<Self>, py: Python<'_>, tools: &PythonAsyncTools) {
        if let Some(trace) = &self.completion.trace {
            trace.dispatched();
        }
        if self.state.cancel_requested.load(Ordering::Acquire) {
            self.completion.clear();
            return;
        }
        (*self).execute(py, tools);
    }

    fn fail(self: Box<Self>, _py: Python<'_>, error: PyErr) {
        self.state.request_cancel();
        self.completion
            .send(Err(provider_error(self.callback_name, error)));
    }

    fn clear(self: Box<Self>) {
        self.state.request_cancel();
        self.completion.clear();
    }

    fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.state.traverse(visit)?;
        self.tools.traverse(visit)
    }
}

/// Submits a Python async call onto the event loop without acquiring the GIL
/// on the caller thread while the dispatcher is already scheduled, and decodes
/// the resolved value directly on the Python thread.
pub(crate) async fn call_python_on_loop<T, F, D>(
    invoke: F,
    decode: D,
    callback_name: &'static str,
    awaits: &Arc<PythonAwaitRegistry>,
    context: &PythonAsyncContext,
) -> calc_flow::Result<T>
where
    T: Send + 'static,
    F: FnOnce(Python<'_>, bool) -> calc_flow::Result<Py<PyAny>> + Send + 'static,
    D: FnOnce(Python<'_>, bool, PyResult<Bound<'_, PyAny>>) -> calc_flow::Result<T>
        + Send
        + 'static,
{
    let mut probe = CallbackProbe::new(awaits.profile.get(), callback_name);
    let state = Arc::new(PythonAwaitState::new_from_root(Arc::clone(
        &context.tools.event_loop,
    )));
    let (sender, receiver) = tokio::sync::oneshot::channel();
    let completion = Arc::new(TypedCompletion {
        sender: Mutex::new(Some(sender)),
        lease: Mutex::new(Some(awaits.retain())),
        trace: probe.trace.clone(),
    });
    if let Some(trace) = &probe.trace {
        trace.attached();
        trace.queued();
    }
    let mut cancellation = PythonAwaitCancelGuard::new(Arc::clone(&state));
    let entry = DirectDispatchCall {
        callback_name,
        invoke,
        decode,
        state,
        tools: Arc::clone(&context.tools),
        completion,
    };
    if let Err(error) = DispatchState::submit_entry(context, Box::new(entry)) {
        cancellation.disarm();
        probe.finish("failed");
        return Err(provider_error(callback_name, error));
    }
    let result = if let Ok(result) = receiver.await {
        cancellation.disarm();
        result
    } else {
        cancellation.cancel();
        Err(provider_error(
            callback_name,
            "Python awaitable completion channel closed unexpectedly",
        ))
    };
    probe.finish(if result.is_ok() {
        "completed"
    } else {
        "failed"
    });
    result
}

fn schedule_python_await(
    py: Python<'_>,
    value: Py<PyAny>,
    awaits: &Arc<PythonAwaitRegistry>,
    context: &PythonAsyncContext,
    trace: Option<&Arc<CallbackTrace>>,
    is_coroutine: bool,
) -> PyResult<(PythonAwaitReceiver, PythonAwaitCancelGuard)> {
    let (event_loop, python_context) = python_async_context(py, context)?;
    let state = Arc::new(PythonAwaitState::new(event_loop.clone_ref(py)));
    let (sender, receiver) = tokio::sync::oneshot::channel();
    let completion = Arc::new(PythonAwaitCompletion {
        sender: Mutex::new(Some(sender)),
        lease: Mutex::new(Some(awaits.retain())),
        trace: trace.cloned(),
    });
    let scheduler = Py::new(
        py,
        PythonAwaitScheduler {
            awaitable: Some(value),
            is_coroutine,
            context: Some(python_context.clone_ref(py)),
            state: Some(Arc::clone(&state)),
            completion,
        },
    )?;
    if let Some(trace) = trace {
        trace.queued();
    }
    let cancellation = PythonAwaitCancelGuard::new(state);
    PythonAwaitDispatcher::submit(
        context
            .dispatcher
            .object()
            .bind(py)
            .cast::<PythonAwaitDispatcher>()?,
        scheduler,
    )?;
    Ok((receiver, cancellation))
}

async fn await_python_result(
    receiver: PythonAwaitReceiver,
    cancellation: &mut PythonAwaitCancelGuard,
) -> PyResult<Py<PyAny>> {
    if let Ok(result) = receiver.await {
        return result;
    }
    cancellation.cancel();
    Err(PyRuntimeError::new_err(
        "Python awaitable completion channel closed unexpectedly",
    ))
}

enum PreparedPythonCall {
    Ready(Py<PyAny>),
    Pending(PythonAwaitReceiver, PythonAwaitCancelGuard),
}

pub(crate) async fn call_python_in_context(
    callback: impl FnOnce(Python<'_>) -> calc_flow::Result<Py<PyAny>> + Send,
    callback_name: &str,
    awaits: &Arc<PythonAwaitRegistry>,
    context: &PythonAsyncContext,
) -> calc_flow::Result<Py<PyAny>> {
    let mut probe = CallbackProbe::new(awaits.profile.get(), callback_name);
    let prepared = Python::attach(|py| {
        if let Some(trace) = &probe.trace {
            trace.attached();
        }
        let value = callback(py)?;
        // Native coroutine objects have an immutable exact type. Classify once
        // at the bridge and retain the result through dispatch; other awaitables
        // keep inspect/asyncio's existing policy.
        let is_coroutine = value.bind(py).get_type().is(context
            .tools
            .coroutine_type
            .object()
            .bind(py));
        if !is_coroutine
            && !is_python_awaitable(py, &value, &context.tools)
                .map_err(|error| provider_error(callback_name, error))?
        {
            return Ok(PreparedPythonCall::Ready(value));
        }
        let (receiver, cancellation) = schedule_python_await(
            py,
            value,
            awaits,
            context,
            probe.trace.as_ref(),
            is_coroutine,
        )
        .map_err(|error| provider_error(callback_name, error))?;
        Ok(PreparedPythonCall::Pending(receiver, cancellation))
    });
    finish_python_call(prepared, &mut probe, callback_name).await
}

async fn finish_python_call(
    prepared: calc_flow::Result<PreparedPythonCall>,
    probe: &mut CallbackProbe,
    callback_name: &str,
) -> calc_flow::Result<Py<PyAny>> {
    match prepared {
        Ok(PreparedPythonCall::Ready(value)) => {
            probe.finish("ready");
            Ok(value)
        }
        Ok(PreparedPythonCall::Pending(receiver, mut cancellation)) => {
            let result = await_python_result(receiver, &mut cancellation).await;
            cancellation.disarm();
            probe.finish(if result.is_ok() {
                "completed"
            } else {
                "failed"
            });
            result.map_err(|error| provider_error(callback_name, error))
        }
        Err(error) => {
            probe.finish("failed");
            Err(error)
        }
    }
}

fn direct_json_sequence<'py>(
    items: impl IntoIterator<Item = Bound<'py, PyAny>>,
    depth: usize,
) -> PyResult<Option<serde_json::Value>> {
    let mut values = Vec::new();
    for item in items {
        let Some(value) = direct_python_json(&item, depth)? else {
            return Ok(None);
        };
        values.push(value);
    }
    Ok(Some(serde_json::Value::Array(values)))
}

fn direct_json_dict<'py>(
    items: impl IntoIterator<Item = (Bound<'py, PyAny>, Bound<'py, PyAny>)>,
    depth: usize,
) -> PyResult<Option<serde_json::Value>> {
    let mut values = serde_json::Map::new();
    for (key, value) in items {
        let Ok(key) = key.extract::<String>() else {
            return Ok(None);
        };
        let Some(value) = direct_python_json(&value, depth)? else {
            return Ok(None);
        };
        if values.insert(key, value).is_some() {
            return Ok(None);
        }
    }
    Ok(Some(serde_json::Value::Object(values)))
}

fn direct_json_int(value: &Bound<'_, PyAny>) -> Option<serde_json::Value> {
    if let Ok(value) = value.extract::<i64>() {
        return Some(serde_json::Value::Number(value.into()));
    }
    value
        .extract::<u64>()
        .ok()
        .map(|value| serde_json::Value::Number(value.into()))
}

fn direct_json_float_or_string(value: &Bound<'_, PyAny>) -> PyResult<Option<serde_json::Value>> {
    if value.is_instance_of::<PyFloat>() {
        return Ok(
            serde_json::Number::from_f64(value.extract::<f64>()?).map(serde_json::Value::Number)
        );
    }
    if value.is_instance_of::<PyString>() {
        return Ok(Some(serde_json::Value::String(value.extract::<String>()?)));
    }
    Ok(None)
}

fn direct_json_scalar(value: &Bound<'_, PyAny>) -> PyResult<Option<serde_json::Value>> {
    if value.is_none() {
        return Ok(Some(serde_json::Value::Null));
    }
    if value.is_instance_of::<PyBool>() {
        return Ok(Some(serde_json::Value::Bool(value.extract::<bool>()?)));
    }
    if value.is_instance_of::<PyInt>() {
        return Ok(direct_json_int(value));
    }
    direct_json_float_or_string(value)
}

fn direct_json_container(
    value: &Bound<'_, PyAny>,
    depth: usize,
) -> PyResult<Option<serde_json::Value>> {
    if value.is_instance_of::<PyList>() {
        return direct_json_sequence(value.cast::<PyList>()?.iter(), depth + 1);
    }
    if value.is_instance_of::<PyTuple>() {
        return direct_json_sequence(value.cast::<PyTuple>()?.iter(), depth + 1);
    }
    if value.is_instance_of::<PyDict>() {
        return direct_json_dict(value.cast::<PyDict>()?.iter(), depth + 1);
    }
    Ok(None)
}

fn direct_python_json(
    value: &Bound<'_, PyAny>,
    depth: usize,
) -> PyResult<Option<serde_json::Value>> {
    if depth > calc_flow::MAX_JSON_DEPTH {
        return Ok(None);
    }
    if let Some(value) = direct_json_scalar(value)? {
        return Ok(Some(value));
    }
    direct_json_container(value, depth)
}

fn insert_direct_json_entry(
    map: &mut calc_flow::JsonMap,
    key: &Bound<'_, PyAny>,
    item: &Bound<'_, PyAny>,
    depth: usize,
) -> PyResult<bool> {
    let Ok(name) = key.extract::<String>() else {
        return Ok(false);
    };
    let Some(item) = direct_python_json(item, depth)? else {
        return Ok(false);
    };
    Ok(map.insert(name, item).is_none())
}

fn direct_json_pydict(
    dict: &Bound<'_, PyDict>,
    depth: usize,
) -> PyResult<Option<calc_flow::JsonMap>> {
    let mut map = calc_flow::JsonMap::new();
    for (key, item) in dict.iter() {
        if !insert_direct_json_entry(&mut map, &key, &item, depth)? {
            return Ok(None);
        }
    }
    Ok(Some(map))
}

fn direct_json_iterable_mapping(
    value: &Bound<'_, PyAny>,
    depth: usize,
) -> PyResult<Option<calc_flow::JsonMap>> {
    let Ok(iter) = value.try_iter() else {
        return Ok(None);
    };
    let mut map = calc_flow::JsonMap::new();
    for key in iter {
        let key = key?;
        let item = value.get_item(&key)?;
        if !insert_direct_json_entry(&mut map, &key, &item, depth)? {
            return Ok(None);
        }
    }
    Ok(Some(map))
}

pub(crate) fn python_json_mapping(
    value: &Bound<'_, PyAny>,
    label: &str,
) -> calc_flow::Result<calc_flow::JsonMap> {
    let direct = if value.is_instance_of::<PyDict>() {
        value
            .cast::<PyDict>()
            .ok()
            .and_then(|dict| direct_json_pydict(dict, 1).ok().flatten())
    } else {
        direct_json_iterable_mapping(value, 1).ok().flatten()
    };
    if let Some(map) = direct {
        return Ok(map);
    }
    let fallback = python_json(value, label)?;
    serde_json::from_value(fallback).map_err(|error| provider_error(label, error))
}

pub(crate) fn python_json(
    value: &Bound<'_, PyAny>,
    label: &str,
) -> calc_flow::Result<serde_json::Value> {
    match direct_python_json(value, 0) {
        Ok(Some(value)) => Ok(value),
        Ok(None) | Err(_) => python_json_fallback(value, label),
    }
}

fn python_json_fallback(
    value: &Bound<'_, PyAny>,
    label: &str,
) -> calc_flow::Result<serde_json::Value> {
    let py = value.py();
    let kwargs = PyDict::new(py);
    kwargs
        .set_item(pyo3::intern!(py, "allow_nan"), false)
        .map_err(|error| provider_error(label, error))?;
    kwargs
        .set_item(pyo3::intern!(py, "sort_keys"), true)
        .map_err(|error| provider_error(label, error))?;
    let encoded: String = py
        .import(pyo3::intern!(py, "json"))
        .and_then(|module| module.getattr(pyo3::intern!(py, "dumps")))
        .and_then(|dumps| dumps.call((value,), Some(&kwargs)))
        .and_then(|encoded| encoded.extract())
        .map_err(|error| provider_error(label, error))?;
    let parsed = serde_json::from_str(&encoded).map_err(|error| provider_error(label, error))?;
    calc_flow::canonical_json(&parsed).map_err(|error| provider_error(label, error))?;
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use pyo3::types::PyDict;

    use super::*;

    #[test]
    fn callback_profile_keeps_ready_and_failed_outcomes_distinct() {
        Python::initialize();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let profile = Arc::new(CallbackProfile::default());
        let value = Python::attach(|py| PyDict::new(py).into_any().unbind());
        let calls = [
            Ok(PreparedPythonCall::Ready(value)),
            Err(provider_error("preparation", "call failed")),
            {
                let (sender, receiver) = tokio::sync::oneshot::channel();
                sender
                    .send(Err(PyRuntimeError::new_err("await failed")))
                    .unwrap();
                Ok(PreparedPythonCall::Pending(
                    receiver,
                    PythonAwaitCancelGuard { state: None },
                ))
            },
        ];
        for (index, prepared) in calls.into_iter().enumerate() {
            let mut probe = CallbackProbe::new(Some(&profile), "test");
            let result = runtime.block_on(finish_python_call(prepared, &mut probe, "test"));
            assert_eq!(result.is_ok(), index == 0);
            if index == 1 {
                assert!(
                    matches!(result, Err(calc_flow::CalcFlowError::ExternalProvider { name, .. }) if name == "preparation")
                );
            }
        }
        let result: serde_json::Value =
            serde_json::from_str(&profile.take_json().unwrap()).unwrap();
        let outcomes = result["records"]
            .as_array()
            .unwrap()
            .iter()
            .map(|record| record["outcome"].as_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(outcomes, vec!["ready", "failed", "failed"]);
    }

    #[pyfunction]
    fn make_test_scheduler(
        py: Python<'_>,
        awaitable: Py<PyAny>,
        event_loop: Py<PyAny>,
    ) -> PyResult<Py<PythonAwaitScheduler>> {
        let is_coroutine = py
            .import("inspect")?
            .call_method1("iscoroutine", (&awaitable,))?
            .is_truthy()?;
        let context = py
            .import("contextvars")?
            .call_method0("copy_context")?
            .unbind();
        Py::new(
            py,
            PythonAwaitScheduler {
                awaitable: Some(awaitable),
                is_coroutine,
                context: Some(context),
                state: Some(Arc::new(PythonAwaitState::new(event_loop))),
                completion: completion(),
            },
        )
    }

    #[test]
    fn ready_coroutine_finishes_in_the_bridge_dispatch_turn() {
        Python::initialize();
        Python::attach(|py| {
            let locals = PyDict::new(py);
            locals
                .set_item(
                    "make_scheduler",
                    wrap_pyfunction!(make_test_scheduler, py).unwrap(),
                )
                .unwrap();
            py.run(
                cr#"
import asyncio
events = []
async def ready():
    events.append("ready")
    return 42
async def exercise():
    loop = asyncio.get_running_loop()
    loop.call_soon(make_scheduler(ready(), loop))
    await asyncio.sleep(0)
    assert events == ["ready"], events
asyncio.run(exercise())
"#,
                Some(&locals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn completed_future_is_delivered_without_an_extra_loop_turn() {
        Python::initialize();
        Python::attach(|py| {
            let event_loop = py
                .import("asyncio")
                .unwrap()
                .call_method0("new_event_loop")
                .unwrap();
            let future = event_loop.call_method0("create_future").unwrap();
            future.call_method1("set_result", (42,)).unwrap();
            let (sender, mut receiver) = tokio::sync::oneshot::channel();
            let mut scheduler = PythonAwaitScheduler {
                awaitable: Some(future.unbind()),
                is_coroutine: false,
                context: None,
                state: Some(Arc::new(PythonAwaitState::new(event_loop.clone().unbind()))),
                completion: Arc::new(PythonAwaitCompletion {
                    sender: Mutex::new(Some(sender)),
                    lease: Mutex::new(None),
                    trace: None,
                }),
            };
            scheduler.schedule(py).unwrap();
            let result = receiver.try_recv();
            event_loop.call_method0("close").unwrap();
            assert_eq!(
                result.unwrap().unwrap().bind(py).extract::<i64>().unwrap(),
                42
            );
        });
    }

    #[test]
    fn configured_task_factory_keeps_its_scheduling_policy() {
        Python::initialize();
        Python::attach(|py| {
            let locals = PyDict::new(py);
            locals
                .set_item(
                    "make_scheduler",
                    wrap_pyfunction!(make_test_scheduler, py).unwrap(),
                )
                .unwrap();
            py.run(
                cr#"
import asyncio
events = []
calls = []
async def ready():
    events.append("ready")
def factory(loop, coro, **kwargs):
    calls.append("factory")
    return asyncio.Task(coro, loop=loop, **kwargs)
async def exercise():
    loop = asyncio.get_running_loop()
    loop.set_task_factory(factory)
    try:
        make_scheduler(ready(), loop)()
        assert calls == ["factory"], calls
        assert events == [], events
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert events == ["ready"], events
    finally:
        loop.set_task_factory(None)
asyncio.run(exercise())
"#,
                Some(&locals),
                None,
            )
            .unwrap();
        });
    }

    #[pyfunction]
    fn make_cancelled_scheduler(
        py: Python<'_>,
        awaitable: Py<PyAny>,
        event_loop: Py<PyAny>,
    ) -> PyResult<Py<PythonAwaitScheduler>> {
        let scheduler = make_test_scheduler(py, awaitable, event_loop)?;
        scheduler
            .borrow(py)
            .state
            .as_ref()
            .unwrap()
            .request_cancel();
        Ok(scheduler)
    }

    #[test]
    fn custom_awaitables_keep_asyncio_suspension_and_task_factory_behavior() {
        Python::initialize();
        Python::attach(|py| {
            let locals = PyDict::new(py);
            locals
                .set_item(
                    "make_scheduler",
                    wrap_pyfunction!(make_test_scheduler, py).unwrap(),
                )
                .unwrap();
            py.run(
                cr#"
import asyncio
events = []
calls = []
class CustomAwaitable:
    def __init__(self, gate):
        self.gate = gate
    def __await__(self):
        events.append("started")
        yield from self.gate.__await__()
        events.append("finished")
        return 11
def factory(loop, coro, **kwargs):
    calls.append("factory")
    return asyncio.Task(coro, loop=loop, **kwargs)
async def exercise():
    loop = asyncio.get_running_loop()
    gate = loop.create_future()
    loop.set_task_factory(factory)
    try:
        make_scheduler(CustomAwaitable(gate), loop)()
        assert calls == ["factory"], calls
        assert events == [], events
        await asyncio.sleep(0)
        assert events == ["started"], events
        gate.set_result(None)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert events == ["started", "finished"], events
    finally:
        loop.set_task_factory(None)
asyncio.run(exercise())
"#,
                Some(&locals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn queued_cancellation_never_starts_the_coroutine() {
        Python::initialize();
        Python::attach(|py| {
            let locals = PyDict::new(py);
            locals
                .set_item(
                    "make_scheduler",
                    wrap_pyfunction!(make_cancelled_scheduler, py).unwrap(),
                )
                .unwrap();
            py.run(
                cr#"
import asyncio
events = []
async def ready():
    events.append("must not start")
def factory(loop, coro, **kwargs):
    return asyncio.Task(coro, loop=loop, **kwargs)
async def exercise():
    loop = asyncio.get_running_loop()
    for policy in (None, factory):
        loop.set_task_factory(policy)
        make_scheduler(ready(), loop)()
        for _ in range(3):
            await asyncio.sleep(0)
        assert events == [], events
    loop.set_task_factory(None)
asyncio.run(exercise())
"#,
                Some(&locals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn completed_future_errors_keep_the_original_python_exception() {
        Python::initialize();
        Python::attach(|py| {
            let event_loop = py
                .import("asyncio")
                .unwrap()
                .call_method0("new_event_loop")
                .unwrap();
            let future = event_loop.call_method0("create_future").unwrap();
            let error = pyo3::exceptions::PyValueError::new_err("callback failed");
            future
                .call_method1("set_exception", (error.value(py),))
                .unwrap();
            let (sender, mut receiver) = tokio::sync::oneshot::channel();
            let mut scheduler = PythonAwaitScheduler {
                awaitable: Some(future.unbind()),
                is_coroutine: false,
                context: None,
                state: Some(Arc::new(PythonAwaitState::new(event_loop.clone().unbind()))),
                completion: Arc::new(PythonAwaitCompletion {
                    sender: Mutex::new(Some(sender)),
                    lease: Mutex::new(None),
                    trace: None,
                }),
            };
            scheduler.schedule(py).unwrap();
            let actual = receiver.try_recv().unwrap().unwrap_err();
            assert!(actual.value(py).is(error.value(py)));
            event_loop.call_method0("close").unwrap();
        });
    }

    fn completion() -> Arc<PythonAwaitCompletion> {
        let (sender, _receiver) = tokio::sync::oneshot::channel();
        Arc::new(PythonAwaitCompletion {
            sender: Mutex::new(Some(sender)),
            lease: Mutex::new(None),
            trace: None,
        })
    }

    #[pyfunction]
    fn submit_test_callbacks(callback: &Bound<'_, PyAny>, count: usize) -> PyResult<()> {
        let py = callback.py();
        let context = Arc::new(PythonAsyncContext::capture(py)?);
        let awaits = Arc::new(PythonAwaitRegistry::new());
        for _ in 0..count {
            let value = callback.call0()?.unbind();
            let is_coroutine = value.bind(py).get_type().is(context
                .tools
                .coroutine_type
                .object()
                .bind(py));
            let (_receiver, mut cancellation) =
                schedule_python_await(py, value, &awaits, &context, None, is_coroutine)?;
            cancellation.disarm();
        }
        Ok(())
    }

    #[test]
    fn ready_dispatches_share_one_wakeup_and_yield_between_bounded_groups() {
        Python::initialize();
        Python::attach(|py| {
            let locals = PyDict::new(py);
            locals
                .set_item(
                    "submit",
                    wrap_pyfunction!(submit_test_callbacks, py).unwrap(),
                )
                .unwrap();
            py.run(
                cr#"
import asyncio
events = []
wakeups = []
async def ready():
    events.append("ready")
async def exercise():
    loop = asyncio.get_running_loop()
    original = loop.call_soon_threadsafe
    def counted(*args, **kwargs):
        wakeups.append(1)
        return original(*args, **kwargs)
    loop.call_soon_threadsafe = counted
    try:
        submit(ready, 129)
        assert len(wakeups) == 1, len(wakeups)
        await asyncio.sleep(0)
        assert len(events) == 64, len(events)
        await asyncio.sleep(0)
        assert len(events) == 128, len(events)
        await asyncio.sleep(0)
        assert len(events) == 129, len(events)
    finally:
        loop.call_soon_threadsafe = original
asyncio.run(exercise())
"#,
                Some(&locals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn dispatch_keeps_independent_contexts_across_suspension_and_gc() {
        Python::initialize();
        Python::attach(|py| {
            let locals = PyDict::new(py);
            locals
                .set_item(
                    "submit",
                    wrap_pyfunction!(submit_test_callbacks, py).unwrap(),
                )
                .unwrap();
            py.run(
                cr#"
import asyncio
import contextvars
import gc
value = contextvars.ContextVar("value", default="unset")
events = []
async def exercise():
    gate = asyncio.Event()
    async def ready():
        assert value.get() == "captured", value.get()
        value.set("private")
        await gate.wait()
        events.append(value.get())
    value.set("captured")
    submit(ready, 3)
    value.set("caller")
    await asyncio.sleep(0)
    gc.collect()
    gate.set()
    for _ in range(3):
        await asyncio.sleep(0)
    assert events == ["private"] * 3, events
    assert value.get() == "caller", value.get()
asyncio.run(exercise())
"#,
                Some(&locals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn native_guard_keeps_task_rooted_after_receiver_drop() {
        Python::initialize();
        Python::attach(|py| {
            let locals = PyDict::new(py);
            let task = PyDict::new(py).into_any().unbind();
            let state = Arc::new(PythonAwaitState::new(py.None()));
            state.register_task(task.clone_ref(py));
            let mut guard = PythonAwaitCancelGuard::new(Arc::clone(&state));
            let completer = Py::new(
                py,
                PythonAwaitCompleter {
                    state: Some(state),
                    // Drop the receiver before the Rust cancellation guard.
                    completion: completion(),
                },
            )
            .unwrap();
            locals.set_item("completer", completer).unwrap();
            locals.set_item("task", task).unwrap();
            py.run(
                c"import gc\nassert all(o is not task for o in gc.get_referents(completer))",
                Some(&locals),
                None,
            )
            .unwrap();
            guard.cancel();
            py.run(
                c"assert any(o is task for o in gc.get_referents(completer))",
                Some(&locals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn gc_referents_keep_pending_await_resources_reachable() {
        Python::initialize();
        Python::attach(|py| {
            let event_loop = PyDict::new(py).into_any().unbind();
            let task = PyDict::new(py).into_any().unbind();
            let awaitable = PyDict::new(py).into_any().unbind();
            let context = PyDict::new(py).into_any().unbind();
            let state = Arc::new(PythonAwaitState::new(event_loop.clone_ref(py)));
            state.register_task(task.clone_ref(py));
            let scheduler = Py::new(
                py,
                PythonAwaitScheduler {
                    awaitable: Some(awaitable.clone_ref(py)),
                    is_coroutine: false,
                    context: Some(context.clone_ref(py)),
                    state: Some(Arc::clone(&state)),
                    completion: completion(),
                },
            )
            .unwrap();
            let completer = Py::new(
                py,
                PythonAwaitCompleter {
                    state: Some(state),
                    completion: completion(),
                },
            )
            .unwrap();
            let locals = PyDict::new(py);
            locals.set_item("scheduler", scheduler).unwrap();
            locals.set_item("completer", completer).unwrap();
            locals.set_item("event_loop", event_loop).unwrap();
            locals.set_item("task", task).unwrap();
            locals.set_item("awaitable", awaitable).unwrap();
            locals.set_item("context", context).unwrap();
            py.run(
                c"import gc\ngc.collect()\nscheduler_referents = gc.get_referents(scheduler)\nassert any(value is awaitable for value in scheduler_referents)\nassert any(value is context for value in scheduler_referents)\nassert any(value is event_loop for value in scheduler_referents)\nassert any(value is task for value in scheduler_referents)\ncompleter_referents = gc.get_referents(completer)\nassert any(value is event_loop for value in completer_referents)\nassert any(value is task for value in completer_referents)",
                Some(&locals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn closed_completion_channel_cancels_the_await_and_reports_the_error() {
        Python::initialize();
        let state = Python::attach(|py| Arc::new(PythonAwaitState::new(py.None())));
        let (sender, receiver) = tokio::sync::oneshot::channel();
        drop(sender);
        let mut cancellation = PythonAwaitCancelGuard::new(Arc::clone(&state));
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let error = runtime
            .block_on(await_python_result(receiver, &mut cancellation))
            .unwrap_err();

        assert!(state.cancel_requested.load(Ordering::Acquire));
        assert!(cancellation.state.is_none());
        Python::attach(|py| {
            assert!(error.is_instance_of::<PyRuntimeError>(py));
            assert_eq!(
                error.value(py).str().unwrap().extract::<String>().unwrap(),
                "Python awaitable completion channel closed unexpectedly"
            );
        });
    }

    #[test]
    fn python_json_preserves_nested_values() {
        Python::initialize();
        Python::attach(|py| {
            let value = py
                .eval(c"{'text': 'x', 'items': [1, True, None, 2.5]}", None, None)
                .unwrap();
            assert_eq!(
                python_json(&value, "test").unwrap(),
                serde_json::json!({"text": "x", "items": [1, true, null, 2.5]})
            );
        });
    }

    #[test]
    fn python_json_rejects_nonfinite_floats() {
        Python::initialize();
        Python::attach(|py| {
            let value = py.eval(c"float('nan')", None, None).unwrap();
            assert!(python_json(&value, "test").is_err());
        });
    }

    #[test]
    fn python_json_uses_strict_fallback_for_nonstring_keys() {
        Python::initialize();
        Python::attach(|py| {
            let value = py.eval(c"{1: {'items': [2]}}", None, None).unwrap();
            assert_eq!(
                python_json(&value, "test").unwrap(),
                serde_json::json!({"1": {"items": [2]}})
            );
        });
    }

    #[test]
    fn provider_error_preserves_callback_identity_and_message() {
        let error = provider_error("load_prices", "callback failed");

        assert!(matches!(
            error,
            calc_flow::CalcFlowError::ExternalProvider {
                provider,
                name,
                version,
                message,
            } if provider == "python"
                && name == "load_prices"
                && version == "1"
                && message == "callback failed"
        ));
    }
}
