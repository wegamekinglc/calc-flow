//! `PyO3` entry points for a compiled finite connector project.

use std::sync::Arc;

use calc_flow::BatchConnectorPlan;
use pyo3::{exceptions::PyTypeError, prelude::*};

use crate::{
    batch::PyBatch,
    config::json_to_python,
    error::to_py_err,
    execution_options::{PyExecutionCancellation, PyExecutionOptions},
};

#[pyclass(name = "_BatchConnectorPlan", module = "calc_flow._native")]
pub(crate) struct PyBatchConnectorPlan(Arc<BatchConnectorPlan>);

impl PyBatchConnectorPlan {
    pub(crate) fn new(plan: BatchConnectorPlan) -> Self {
        Self(Arc::new(plan))
    }
}

#[pymethods]
impl PyBatchConnectorPlan {
    #[getter]
    fn fingerprint(&self) -> &str {
        self.0.fingerprint()
    }

    #[getter]
    fn output(&self) -> &str {
        self.0.output()
    }

    #[pyo3(signature = (*, options = None))]
    fn collect<'py>(
        &self,
        py: Python<'py>,
        options: Option<PyRef<'py, PyExecutionOptions>>,
    ) -> PyResult<(Bound<'py, PyAny>, Py<PyExecutionCancellation>)> {
        let plan = Arc::clone(&self.0);
        let options = options.map_or_else(calc_flow::ExecutionOptions::default, |value| {
            value.to_core()
        });
        let cancellation = Py::new(
            py,
            PyExecutionCancellation::new(options.cancellation.clone()),
        )?;
        let future = pyo3_async_runtimes::tokio::future_into_py(py, async move {
            plan.collect(options)
                .await
                .map(PyBatch::from_inner)
                .map_err(to_py_err)
        })?;
        Ok((future, cancellation))
    }

    #[pyo3(signature = (operation_id, *, options = None))]
    fn write<'py>(
        &self,
        py: Python<'py>,
        operation_id: String,
        options: Option<PyRef<'py, PyExecutionOptions>>,
    ) -> PyResult<(Bound<'py, PyAny>, Py<PyExecutionCancellation>)> {
        let plan = Arc::clone(&self.0);
        let options = options.map_or_else(calc_flow::ExecutionOptions::default, |value| {
            value.to_core()
        });
        let cancellation = Py::new(
            py,
            PyExecutionCancellation::new(options.cancellation.clone()),
        )?;
        let future = pyo3_async_runtimes::tokio::future_into_py(py, async move {
            to_python_receipt(
                &plan
                    .write(&operation_id, options)
                    .await
                    .map_err(to_py_err)?,
            )
        })?;
        Ok((future, cancellation))
    }

    fn verify<'py>(&self, py: Python<'py>, operation_id: String) -> PyResult<Bound<'py, PyAny>> {
        let plan = Arc::clone(&self.0);
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            to_python_receipt(&plan.verify(&operation_id).await.map_err(to_py_err)?)
        })
    }
}

fn to_python_receipt(receipt: &calc_flow::FiniteWriteReceipt) -> PyResult<Py<PyAny>> {
    let encoded =
        serde_json::to_string(receipt).map_err(|error| PyTypeError::new_err(error.to_string()))?;
    Python::attach(|py| json_to_python(py, &encoded).map(Bound::unbind))
}
