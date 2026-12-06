use calc_flow::array::ta::Supertrend;
use pyo3::{prelude::*, types::PyType};

use super::{execution_limits, run_with_signals};
use crate::array::PyNativeArray;

#[pyclass(frozen, name = "_PreparedSupertrend", module = "calc_flow._native")]
struct PyPreparedSupertrend {
    plan: Supertrend,
    result_type: Py<PyType>,
}

#[pymethods]
impl PyPreparedSupertrend {
    #[getter]
    fn lookback(&self) -> usize {
        self.plan.lookback()
    }

    #[pyo3(signature = (high, low, close, /))]
    fn __call__(
        &self,
        py: Python<'_>,
        high: &PyNativeArray,
        low: &PyNativeArray,
        close: &PyNativeArray,
    ) -> PyResult<Py<PyAny>> {
        let result = run_with_signals(py, || self.plan.run(&high.inner, &low.inner, &close.inner))?;
        self.result_type
            .bind(py)
            .call1((
                PyNativeArray::from_inner(result.supertrend),
                PyNativeArray::from_inner(result.trend),
            ))
            .map(Bound::unbind)
    }
}

#[pyfunction]
fn _prepare_ta_supertrend(
    time_period: i32,
    multiplier: f64,
    execution: (usize, usize),
    result_type: Py<PyType>,
) -> PyResult<PyPreparedSupertrend> {
    let plan = Supertrend::new(time_period, multiplier, execution_limits(execution))
        .map_err(crate::error::to_py_err)?;
    Ok(PyPreparedSupertrend { plan, result_type })
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPreparedSupertrend>()?;
    module.add_function(wrap_pyfunction!(_prepare_ta_supertrend, module)?)
}
