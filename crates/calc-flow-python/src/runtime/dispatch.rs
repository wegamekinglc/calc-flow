//! One reusable loop wakeup for a job's concurrently ready Python callbacks.
//!
//! The managed runtime bounds outstanding calls by its source/operator/sink
//! tasks. This queue does not prefetch source events or bypass edge backpressure.

use std::{collections::VecDeque, sync::Arc};

use parking_lot::Mutex;
use pyo3::{PyTraverseError, PyVisit, exceptions::PyRuntimeError, prelude::*};

use super::{PythonAsyncContext, PythonAsyncTools, PythonAwaitScheduler};

const DISPATCH_BUDGET: usize = 64;

pub(super) trait DispatchEntry: Send {
    fn run(self: Box<Self>, py: Python<'_>, tools: &PythonAsyncTools);
    fn fail(self: Box<Self>, py: Python<'_>, error: PyErr);
    fn clear(self: Box<Self>);
    fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError>;
}

enum DispatchItem {
    Legacy(Py<PythonAwaitScheduler>),
    Entry(Box<dyn DispatchEntry>),
}

impl DispatchItem {
    fn fail(self, py: Python<'_>, error: PyErr) {
        match self {
            Self::Legacy(scheduler) => {
                let mut scheduler = scheduler.borrow_mut(py);
                scheduler.completion.send(Err(error));
                scheduler.__clear__();
            }
            Self::Entry(entry) => entry.fail(py, error),
        }
    }

    fn clear(self) {
        match self {
            Self::Legacy(scheduler) => drop(scheduler),
            Self::Entry(entry) => entry.clear(),
        }
    }

    fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        match self {
            Self::Legacy(scheduler) => visit.call(scheduler),
            Self::Entry(entry) => entry.traverse(visit),
        }
    }
}

#[derive(Default)]
struct DispatchQueue {
    pending: VecDeque<DispatchItem>,
    scheduled: bool,
    cleared: bool,
}

#[derive(Default)]
pub(super) struct DispatchState {
    queue: Mutex<DispatchQueue>,
}

impl DispatchState {
    pub(super) fn new() -> Self {
        Self::default()
    }

    fn enqueue(&self, item: DispatchItem) -> Result<bool, DispatchItem> {
        let mut queue = self.queue.lock();
        if queue.cleared {
            return Err(item);
        }
        queue.pending.push_back(item);
        if queue.scheduled {
            return Ok(false);
        }
        queue.scheduled = true;
        Ok(true)
    }

    pub(super) fn submit_entry(
        context: &PythonAsyncContext,
        entry: Box<dyn DispatchEntry>,
    ) -> PyResult<()> {
        let needs_wakeup = match context.dispatch_state.enqueue(DispatchItem::Entry(entry)) {
            Ok(needs_wakeup) => needs_wakeup,
            Err(item) => {
                item.clear();
                return Err(PyRuntimeError::new_err(
                    "Python await dispatcher was cleared",
                ));
            }
        };
        if !needs_wakeup {
            return Ok(());
        }
        Python::attach(|py| {
            let dispatcher = context.dispatcher.object().bind(py);
            let event_loop = context.tools.event_loop.object().bind(py);
            if let Err(error) =
                event_loop.call_method1(pyo3::intern!(py, "call_soon_threadsafe"), (dispatcher,))
            {
                context.dispatch_state.fail_pending(py, &error);
                return Err(error);
            }
            Ok(())
        })
    }

    fn fail_pending(&self, py: Python<'_>, error: &PyErr) {
        let pending = {
            let mut queue = self.queue.lock();
            queue.scheduled = false;
            std::mem::take(&mut queue.pending)
        };
        for item in pending {
            item.fail(py, error.clone_ref(py));
        }
    }

    fn clear_pending(&self) {
        let pending = {
            let mut queue = self.queue.lock();
            queue.scheduled = false;
            queue.cleared = true;
            std::mem::take(&mut queue.pending)
        };
        for item in pending {
            item.clear();
        }
    }
}

#[pyclass]
pub(super) struct PythonAwaitDispatcher {
    event_loop: Option<Py<PyAny>>,
    tools: Option<Arc<PythonAsyncTools>>,
    state: Arc<DispatchState>,
}

impl PythonAwaitDispatcher {
    #[cfg(test)]
    pub(super) fn new(event_loop: Py<PyAny>) -> Self {
        Self {
            event_loop: Some(event_loop),
            tools: None,
            state: Arc::new(DispatchState::new()),
        }
    }

    pub(super) fn with_shared(
        event_loop: Py<PyAny>,
        tools: Arc<PythonAsyncTools>,
        state: Arc<DispatchState>,
    ) -> Self {
        Self {
            event_loop: Some(event_loop),
            tools: Some(tools),
            state,
        }
    }

    pub(super) fn submit(
        dispatcher: &Bound<'_, Self>,
        scheduler: Py<PythonAwaitScheduler>,
    ) -> PyResult<()> {
        let owner = dispatcher.borrow();
        let py = dispatcher.py();
        let event_loop = owner.event_loop(py)?;
        let needs_wakeup = match owner.state.enqueue(DispatchItem::Legacy(scheduler)) {
            Ok(needs_wakeup) => needs_wakeup,
            Err(item) => {
                item.clear();
                return Err(PyRuntimeError::new_err(
                    "Python await dispatcher was cleared",
                ));
            }
        };
        if !needs_wakeup {
            return Ok(());
        }
        if let Err(error) =
            event_loop.call_method1(pyo3::intern!(py, "call_soon_threadsafe"), (dispatcher,))
        {
            owner.state.fail_pending(py, &error);
            return Err(error);
        }
        Ok(())
    }

    fn event_loop<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.event_loop
            .as_ref()
            .map(|event_loop| event_loop.bind(py).clone())
            .ok_or_else(|| PyRuntimeError::new_err("Python await dispatcher was cleared"))
    }
}

fn dispatch_legacy(py: Python<'_>, scheduler: &Py<PythonAwaitScheduler>) {
    let context = scheduler
        .borrow(py)
        .context
        .as_ref()
        .map(|context| context.clone_ref(py));
    let result = if let Some(context) = context {
        context
            .bind(py)
            .call_method1(pyo3::intern!(py, "run"), (scheduler,))
    } else {
        scheduler.bind(py).call0()
    };
    if let Err(error) = result {
        let mut scheduler = scheduler.borrow_mut(py);
        scheduler.completion.send(Err(error));
        scheduler.__clear__();
    }
}

fn dispatch_item(py: Python<'_>, tools: Option<&PythonAsyncTools>, item: DispatchItem) {
    match item {
        DispatchItem::Legacy(scheduler) => dispatch_legacy(py, &scheduler),
        DispatchItem::Entry(entry) => {
            if let Some(tools) = tools {
                entry.run(py, tools);
            } else {
                entry.fail(
                    py,
                    PyRuntimeError::new_err("Python await dispatcher was cleared"),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, atomic::Ordering};

    use pyo3::types::PyDict;

    use super::*;
    use crate::runtime::{
        PythonAwaitCompletion, PythonAwaitReceiver, PythonAwaitRegistry, PythonAwaitState,
    };

    fn fixture(py: Python<'_>) -> Bound<'_, PyDict> {
        let locals = PyDict::new(py);
        py.run(
            cr#"
import asyncio
class LoopProxy:
    def __init__(self):
        self.error = RuntimeError("dispatch unavailable")
        self.fail_submit = False
        self.fail_continue = False
        self.callback = None
    def call_soon_threadsafe(self, callback):
        if self.fail_submit:
            raise self.error
        self.callback = callback
    def call_soon(self, callback):
        if self.fail_continue:
            raise self.error
        self.callback = callback
class BrokenContext:
    def run(self, callback):
        raise RuntimeError("context unavailable")
event_loop = asyncio.new_event_loop()
proxy = LoopProxy()
"#,
            Some(&locals),
            None,
        )
        .unwrap();
        locals
    }

    fn ready_scheduler(
        py: Python<'_>,
        event_loop: &Bound<'_, PyAny>,
        registry: &Arc<PythonAwaitRegistry>,
    ) -> (Py<PythonAwaitScheduler>, PythonAwaitReceiver) {
        let future = event_loop.call_method0("create_future").unwrap();
        future.call_method1("set_result", (7,)).unwrap();
        let (sender, receiver) = tokio::sync::oneshot::channel();
        let scheduler = Py::new(
            py,
            PythonAwaitScheduler {
                awaitable: Some(future.unbind()),
                is_coroutine: false,
                context: None,
                state: Some(Arc::new(PythonAwaitState::new(event_loop.clone().unbind()))),
                completion: Arc::new(PythonAwaitCompletion {
                    sender: Mutex::new(Some(sender)),
                    lease: Mutex::new(Some(registry.retain())),
                    trace: None,
                }),
            },
        )
        .unwrap();
        (scheduler, receiver)
    }

    #[test]
    fn failed_initial_wakeup_releases_pending_calls_and_can_be_retried() {
        Python::initialize();
        Python::attach(|py| {
            let locals = fixture(py);
            let event_loop = locals.get_item("event_loop").unwrap().unwrap();
            let proxy = locals.get_item("proxy").unwrap().unwrap();
            proxy.setattr("fail_submit", true).unwrap();
            let dispatcher =
                Bound::new(py, PythonAwaitDispatcher::new(proxy.clone().unbind())).unwrap();
            let registry = Arc::new(PythonAwaitRegistry::new());
            let (scheduler, mut receiver) = ready_scheduler(py, &event_loop, &registry);
            let error = PythonAwaitDispatcher::submit(&dispatcher, scheduler).unwrap_err();
            assert!(error.value(py).is(proxy.getattr("error").unwrap()));
            let delivered = receiver.try_recv().unwrap().unwrap_err();
            assert!(delivered.value(py).is(error.value(py)));
            assert_eq!(registry.pending.load(Ordering::Acquire), 0);
            proxy.setattr("fail_submit", false).unwrap();
            let (scheduler, mut receiver) = ready_scheduler(py, &event_loop, &registry);
            PythonAwaitDispatcher::submit(&dispatcher, scheduler).unwrap();
            dispatcher.call0().unwrap();
            assert_eq!(
                receiver
                    .try_recv()
                    .unwrap()
                    .unwrap()
                    .extract::<u64>(py)
                    .unwrap(),
                7
            );
            assert_eq!(registry.pending.load(Ordering::Acquire), 0);
            proxy.setattr("callback", py.None()).unwrap();
            event_loop.call_method0("close").unwrap();
        });
    }

    #[test]
    fn failed_continuation_preserves_completed_results_and_fails_only_pending_calls() {
        Python::initialize();
        Python::attach(|py| {
            let locals = fixture(py);
            let event_loop = locals.get_item("event_loop").unwrap().unwrap();
            let proxy = locals.get_item("proxy").unwrap().unwrap();
            proxy.setattr("fail_continue", true).unwrap();
            let dispatcher =
                Bound::new(py, PythonAwaitDispatcher::new(proxy.clone().unbind())).unwrap();
            let registry = Arc::new(PythonAwaitRegistry::new());
            let mut receivers = Vec::new();
            for _ in 0..=DISPATCH_BUDGET {
                let (scheduler, receiver) = ready_scheduler(py, &event_loop, &registry);
                PythonAwaitDispatcher::submit(&dispatcher, scheduler).unwrap();
                receivers.push(receiver);
            }
            let error = dispatcher.call0().unwrap_err();
            assert!(error.value(py).is(proxy.getattr("error").unwrap()));
            for receiver in &mut receivers[..DISPATCH_BUDGET] {
                assert_eq!(
                    receiver
                        .try_recv()
                        .unwrap()
                        .unwrap()
                        .extract::<u64>(py)
                        .unwrap(),
                    7
                );
            }
            let failed = receivers[DISPATCH_BUDGET].try_recv().unwrap().unwrap_err();
            assert!(failed.value(py).is(error.value(py)));
            assert_eq!(registry.pending.load(Ordering::Acquire), 0);
            assert!(!dispatcher.borrow().state.queue.lock().scheduled);
            proxy.setattr("callback", py.None()).unwrap();
            event_loop.call_method0("close").unwrap();
        });
    }

    #[test]
    fn context_failure_completes_the_request_and_releases_its_lease() {
        Python::initialize();
        Python::attach(|py| {
            let locals = fixture(py);
            let event_loop = locals.get_item("event_loop").unwrap().unwrap();
            let proxy = locals.get_item("proxy").unwrap().unwrap();
            let dispatcher =
                Bound::new(py, PythonAwaitDispatcher::new(proxy.clone().unbind())).unwrap();
            let registry = Arc::new(PythonAwaitRegistry::new());
            let (scheduler, mut receiver) = ready_scheduler(py, &event_loop, &registry);
            scheduler.borrow_mut(py).context = Some(
                locals
                    .get_item("BrokenContext")
                    .unwrap()
                    .unwrap()
                    .call0()
                    .unwrap()
                    .unbind(),
            );
            PythonAwaitDispatcher::submit(&dispatcher, scheduler).unwrap();
            dispatcher.call0().unwrap();
            let error = receiver.try_recv().unwrap().unwrap_err();
            assert_eq!(
                error.value(py).str().unwrap().extract::<String>().unwrap(),
                "context unavailable"
            );
            assert_eq!(registry.pending.load(Ordering::Acquire), 0);
            proxy.setattr("callback", py.None()).unwrap();
            event_loop.call_method0("close").unwrap();
        });
    }

    #[test]
    fn clearing_dispatcher_releases_pending_requests_and_rejects_later_submissions() {
        Python::initialize();
        Python::attach(|py| {
            let locals = fixture(py);
            let event_loop = locals.get_item("event_loop").unwrap().unwrap();
            let proxy = locals.get_item("proxy").unwrap().unwrap();
            let dispatcher =
                Bound::new(py, PythonAwaitDispatcher::new(proxy.clone().unbind())).unwrap();
            let registry = Arc::new(PythonAwaitRegistry::new());
            let (scheduler, mut receiver) = ready_scheduler(py, &event_loop, &registry);
            PythonAwaitDispatcher::submit(&dispatcher, scheduler).unwrap();
            dispatcher.borrow_mut().__clear__();
            assert_eq!(registry.pending.load(Ordering::Acquire), 0);
            assert!(matches!(
                receiver.try_recv(),
                Err(tokio::sync::oneshot::error::TryRecvError::Closed)
            ));
            let (scheduler, mut receiver) = ready_scheduler(py, &event_loop, &registry);
            let error = PythonAwaitDispatcher::submit(&dispatcher, scheduler).unwrap_err();
            assert!(error.to_string().contains("dispatcher was cleared"));
            assert_eq!(registry.pending.load(Ordering::Acquire), 0);
            assert!(matches!(
                receiver.try_recv(),
                Err(tokio::sync::oneshot::error::TryRecvError::Closed)
            ));
            proxy.setattr("callback", py.None()).unwrap();
            event_loop.call_method0("close").unwrap();
        });
    }

    struct CounterEntry {
        hits: Arc<std::sync::atomic::AtomicUsize>,
        failed: Arc<std::sync::atomic::AtomicUsize>,
        cleared: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl DispatchEntry for CounterEntry {
        fn run(self: Box<Self>, _py: Python<'_>, _tools: &PythonAsyncTools) {
            self.hits.fetch_add(1, Ordering::AcqRel);
        }

        fn fail(self: Box<Self>, _py: Python<'_>, _error: PyErr) {
            self.failed.fetch_add(1, Ordering::AcqRel);
        }

        fn clear(self: Box<Self>) {
            self.cleared.fetch_add(1, Ordering::AcqRel);
        }

        fn traverse(&self, _visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
            Ok(())
        }
    }

    #[test]
    fn pure_rust_entries_batch_without_extra_wakeups_and_clear_cleanly() {
        Python::initialize();
        Python::attach(|py| {
            let locals = fixture(py);
            let event_loop = locals.get_item("event_loop").unwrap().unwrap();
            let proxy = locals.get_item("proxy").unwrap().unwrap();
            let context = PythonAsyncContext::capture_for_loop(py, proxy.clone().unbind()).unwrap();
            let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let failed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let cleared = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            for _ in 0..3 {
                DispatchState::submit_entry(
                    &context,
                    Box::new(CounterEntry {
                        hits: Arc::clone(&hits),
                        failed: Arc::clone(&failed),
                        cleared: Arc::clone(&cleared),
                    }),
                )
                .unwrap();
            }
            assert!(context.dispatch_state.queue.lock().scheduled);
            context.dispatcher.object().bind(py).call0().unwrap();
            assert_eq!(hits.load(Ordering::Acquire), 3);
            assert!(!context.dispatch_state.queue.lock().scheduled);

            DispatchState::submit_entry(
                &context,
                Box::new(CounterEntry {
                    hits: Arc::clone(&hits),
                    failed: Arc::clone(&failed),
                    cleared: Arc::clone(&cleared),
                }),
            )
            .unwrap();
            context
                .dispatcher
                .object()
                .bind(py)
                .cast::<PythonAwaitDispatcher>()
                .unwrap()
                .borrow_mut()
                .__clear__();
            assert_eq!(cleared.load(Ordering::Acquire), 1);
            let err = DispatchState::submit_entry(
                &context,
                Box::new(CounterEntry {
                    hits: Arc::clone(&hits),
                    failed: Arc::clone(&failed),
                    cleared: Arc::clone(&cleared),
                }),
            )
            .unwrap_err();
            assert!(err.to_string().contains("dispatcher was cleared"));
            assert_eq!(cleared.load(Ordering::Acquire), 2);
            proxy.setattr("callback", py.None()).unwrap();
            event_loop.call_method0("close").unwrap();
        });
    }
}

#[pymethods]
impl PythonAwaitDispatcher {
    fn __call__(dispatcher: &Bound<'_, Self>) -> PyResult<()> {
        let py = dispatcher.py();
        let (state, tools) = {
            let owner = dispatcher.borrow();
            (Arc::clone(&owner.state), owner.tools.clone())
        };
        // No queue lock is held while Python user code or finalizers can run.
        for _ in 0..DISPATCH_BUDGET {
            let item = state.queue.lock().pending.pop_front();
            let Some(item) = item else {
                break;
            };
            dispatch_item(py, tools.as_deref(), item);
        }
        {
            let mut queue = state.queue.lock();
            if queue.pending.is_empty() {
                queue.scheduled = false;
                return Ok(());
            }
        }
        // Yield after a bounded group so unrelated loop tasks remain runnable.
        let event_loop = dispatcher.borrow().event_loop(py);
        if let Err(error) = event_loop.and_then(|event_loop| {
            event_loop.call_method1(pyo3::intern!(py, "call_soon"), (dispatcher,))
        }) {
            state.fail_pending(py, &error);
            return Err(error);
        }
        Ok(())
    }

    #[allow(clippy::needless_pass_by_value)]
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(event_loop) = &self.event_loop {
            visit.call(event_loop)?;
        }
        if let Some(tools) = &self.tools {
            tools.traverse(&visit)?;
        }
        for item in &self.state.queue.lock().pending {
            item.traverse(&visit)?;
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        // Drop Python references after releasing the queue lock.
        self.state.clear_pending();
        self.tools.take();
        self.event_loop.take();
    }
}
