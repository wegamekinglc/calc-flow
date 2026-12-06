use std::sync::Arc;

use calc_flow::{Batch, CalcFlowError, Result, StreamSink};
use parking_lot::Mutex;
use pyo3::{PyTraverseError, PyVisit, exceptions::PyRuntimeError, prelude::*};
use tokio::sync::mpsc;

use crate::{arrow_compat, batch::PyBatch};

type Output = (String, Batch);

struct NativeResultQueue {
    sender: Mutex<Option<mpsc::Sender<Output>>>,
    receiver: tokio::sync::Mutex<mpsc::Receiver<Output>>,
    schemas: arrow_compat::OutputSchemaCache,
}

impl NativeResultQueue {
    fn sender(&self) -> PyResult<mpsc::Sender<Output>> {
        self.sender
            .lock()
            .clone()
            .ok_or_else(|| PyRuntimeError::new_err("native stream result queue is closed"))
    }

    fn export_table_output(&self, py: Python<'_>, output: Output) -> PyResult<(String, Py<PyAny>)> {
        let (name, batch) = output;
        let table = batch.table_payload().map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err("array batches do not contain a PyArrow table")
        })?;
        let py_table = arrow_compat::export_table_with_cache(
            py,
            &self.schemas,
            &name,
            table.schema(),
            table.batches(),
        )?;
        Ok((name, py_table.unbind()))
    }
}

#[pyclass(name = "_ArrowResultQueue", frozen, module = "calc_flow._native")]
pub(crate) struct PyArrowResultQueue {
    inner: Arc<NativeResultQueue>,
}

fn python_output(py: Python<'_>, output: Output) -> PyResult<(String, Py<PyBatch>)> {
    let (name, batch) = output;
    Ok((name, Py::new(py, PyBatch::from_inner(batch))?))
}

#[pymethods]
impl PyArrowResultQueue {
    #[new]
    fn new(capacity: usize) -> PyResult<Self> {
        if capacity == 0 {
            return Err(PyRuntimeError::new_err(
                "native stream result queue capacity must be positive",
            ));
        }
        let (sender, receiver) = mpsc::channel(capacity);
        Ok(Self {
            inner: Arc::new(NativeResultQueue {
                sender: Mutex::new(Some(sender)),
                receiver: tokio::sync::Mutex::new(receiver),
                schemas: arrow_compat::OutputSchemaCache::default(),
            }),
        })
    }

    fn seal(&self) {
        self.inner.sender.lock().take();
    }

    fn try_next(&self, py: Python<'_>) -> PyResult<Option<(String, Py<PyBatch>)>> {
        let received = {
            let mut receiver = self.inner.receiver.try_lock().map_err(|_| {
                PyRuntimeError::new_err("native stream result read is already pending")
            })?;
            receiver.try_recv()
        };
        match received {
            Ok(output) => python_output(py, output).map(Some),
            Err(mpsc::error::TryRecvError::Empty | mpsc::error::TryRecvError::Disconnected) => {
                Ok(None)
            }
        }
    }

    fn try_next_table(&self, py: Python<'_>) -> PyResult<Option<(String, Py<PyAny>)>> {
        let received = {
            let mut receiver = self.inner.receiver.try_lock().map_err(|_| {
                PyRuntimeError::new_err("native stream result read is already pending")
            })?;
            receiver.try_recv()
        };
        match received {
            Ok(output) => self.inner.export_table_output(py, output).map(Some),
            Err(mpsc::error::TryRecvError::Empty | mpsc::error::TryRecvError::Disconnected) => {
                Ok(None)
            }
        }
    }

    fn export_table(&self, py: Python<'_>, name: &str, batch: &PyBatch) -> PyResult<Py<PyAny>> {
        let inner = batch.clone_inner()?;
        let (_, table) = self
            .inner
            .export_table_output(py, (name.to_owned(), inner))?;
        Ok(table)
    }

    fn next_async<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let queue = Arc::clone(&self.inner);
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let output = queue.receiver.lock().await.recv().await;
            Python::attach(|py| output.map(|output| python_output(py, output)).transpose())
        })
    }

    fn close_async<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        // Releasing a cached schema can run a Python finalizer on this thread.
        self.inner.schemas.close();
        let queue = Arc::clone(&self.inner);
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            queue.sender.lock().take();
            {
                let mut receiver = queue.receiver.lock().await;
                receiver.close();
                while receiver.try_recv().is_ok() {}
            }
            Ok::<(), PyErr>(())
        })
    }

    #[allow(clippy::needless_pass_by_value)]
    fn __traverse__(&self, visit: PyVisit<'_>) -> std::result::Result<(), PyTraverseError> {
        self.inner.schemas.traverse(&visit)
    }

    fn __clear__(&self) {
        self.inner.schemas.clear();
    }
}

#[derive(Clone)]
pub(crate) struct ArrowResultSink {
    name: String,
    sender: mpsc::Sender<Output>,
}

#[pyclass(name = "_ArrowResultSink", frozen, module = "calc_flow._native")]
pub(crate) struct PyArrowResultSink {
    inner: ArrowResultSink,
}

impl PyArrowResultSink {
    pub(crate) fn native(&self) -> ArrowResultSink {
        self.inner.clone()
    }
}

#[pymethods]
impl PyArrowResultSink {
    #[new]
    fn new(queue: &PyArrowResultQueue, name: String) -> PyResult<Self> {
        Ok(Self {
            inner: ArrowResultSink {
                name,
                sender: queue.inner.sender()?,
            },
        })
    }
}

#[async_trait::async_trait]
impl StreamSink for ArrowResultSink {
    async fn open(&mut self) -> Result<()> {
        Ok(())
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        self.sender
            .send((self.name.clone(), batch.clone()))
            .await
            .map_err(|_| CalcFlowError::Internal {
                message: "native stream result queue is closed".into(),
            })
    }

    async fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyArrowResultQueue>()?;
    module.add_class::<PyArrowResultSink>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use calc_flow::BatchMetadata;
    use datafusion::arrow::{
        array::Int64Array,
        datatypes::{DataType, Field, Schema},
        record_batch::RecordBatch,
    };

    use super::*;

    fn batch() -> Batch {
        Batch::table(
            vec![
                RecordBatch::try_new(
                    Arc::new(Schema::new(vec![Field::new(
                        "value",
                        DataType::Int64,
                        false,
                    )])),
                    vec![Arc::new(Int64Array::from(vec![1, 2]))],
                )
                .unwrap(),
            ],
            BatchMetadata::default(),
        )
        .unwrap()
    }

    #[tokio::test]
    async fn bounded_result_sink_preserves_order_and_applies_backpressure() {
        let (sender, mut receiver) = mpsc::channel(1);
        let mut sink = ArrowResultSink {
            name: "result".into(),
            sender,
        };
        sink.write(&batch()).await.unwrap();
        let mut blocked = sink.clone();
        let writing = tokio::spawn(async move { blocked.write(&batch()).await });
        tokio::task::yield_now().await;
        assert!(!writing.is_finished());

        let (name, first) = receiver.recv().await.unwrap();
        assert_eq!(name, "result");
        assert_eq!(first.num_rows(), 2);
        writing.await.unwrap().unwrap();
        let (name, second) = receiver.recv().await.unwrap();
        assert_eq!(name, "result");
        assert_eq!(second.num_rows(), 2);
    }

    #[test]
    fn result_queue_try_next_table_reuses_schema_and_clears_on_clear() {
        Python::initialize();
        Python::attach(|py| {
            let queue = PyArrowResultQueue::new(4).unwrap();
            let sender = queue.inner.sender().unwrap();
            sender.try_send(("out".into(), batch())).unwrap();
            sender.try_send(("out".into(), batch())).unwrap();

            let (name1, table1) = queue.try_next_table(py).unwrap().unwrap();
            let (name2, table2) = queue.try_next_table(py).unwrap().unwrap();
            assert_eq!(name1, "out");
            assert_eq!(name2, "out");
            let rows1: usize = table1
                .bind(py)
                .getattr("num_rows")
                .unwrap()
                .extract()
                .unwrap();
            let rows2: usize = table2
                .bind(py)
                .getattr("num_rows")
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!((rows1, rows2), (2, 2));
            let same_schema: bool = table1
                .bind(py)
                .getattr("schema")
                .unwrap()
                .call_method1("equals", (table2.bind(py).getattr("schema").unwrap(),))
                .unwrap()
                .extract()
                .unwrap();
            assert!(same_schema);
            assert!(queue.try_next_table(py).unwrap().is_none());

            // Non-table array batch raises TypeError on table export.
            let native =
                calc_flow::array::NativeArray::from_f64(vec![1.0, 2.0], vec![2], None).unwrap();
            let array_batch = Batch::external(Arc::new(native), BatchMetadata::default()).unwrap();
            sender.try_send(("arr".into(), array_batch)).unwrap();
            let err = queue.try_next_table(py).unwrap_err();
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));

            queue.__clear__();
        });
    }
}
