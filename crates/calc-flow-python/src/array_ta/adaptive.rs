use calc_flow::array::ta::{Mavp, StochRsi};
use pyo3::{prelude::*, types::PyType};

use super::{PyNativeArray, execution_limits, run_with_signals};

#[pyclass(frozen, name = "_PreparedMavp", module = "calc_flow._native")]
struct PyPreparedMavp(Mavp);

#[pymethods]
impl PyPreparedMavp {
    #[getter]
    fn lookback(&self) -> usize {
        self.0.lookback()
    }

    #[pyo3(signature = (values, periods, /))]
    fn __call__(
        &self,
        py: Python<'_>,
        values: &PyNativeArray,
        periods: &PyNativeArray,
    ) -> PyResult<PyNativeArray> {
        run_with_signals(py, || self.0.run(&values.inner, &periods.inner))
            .map(PyNativeArray::from_inner)
    }
}

#[pyclass(frozen, name = "_PreparedStochRsi", module = "calc_flow._native")]
struct PyPreparedStochRsi {
    plan: StochRsi,
    result_type: Py<PyType>,
}

#[pymethods]
impl PyPreparedStochRsi {
    #[getter]
    fn lookback(&self) -> usize {
        self.plan.lookback()
    }

    #[pyo3(signature = (values, /))]
    fn __call__(&self, py: Python<'_>, values: &PyNativeArray) -> PyResult<Py<PyAny>> {
        let result = run_with_signals(py, || self.plan.run(&values.inner))?;
        self.result_type
            .bind(py)
            .call1((
                PyNativeArray::from_inner(result.fast_k),
                PyNativeArray::from_inner(result.fast_d),
            ))
            .map(Bound::unbind)
    }
}

#[pyfunction]
fn _prepare_ta_mavp(
    min_period: i32,
    max_period: i32,
    execution: (usize, usize),
) -> PyResult<PyPreparedMavp> {
    Mavp::new(min_period, max_period, execution_limits(execution))
        .map(PyPreparedMavp)
        .map_err(crate::error::to_py_err)
}

#[pyfunction]
fn _prepare_ta_stochrsi(
    time_period: i32,
    fast_k_period: i32,
    fast_d_period: i32,
    execution: (usize, usize),
    result_type: Py<PyType>,
) -> PyResult<PyPreparedStochRsi> {
    let plan = StochRsi::new(
        time_period,
        fast_k_period,
        fast_d_period,
        execution_limits(execution),
    )
    .map_err(crate::error::to_py_err)?;
    Ok(PyPreparedStochRsi { plan, result_type })
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPreparedMavp>()?;
    module.add_class::<PyPreparedStochRsi>()?;
    module.add_function(wrap_pyfunction!(_prepare_ta_mavp, module)?)?;
    module.add_function(wrap_pyfunction!(_prepare_ta_stochrsi, module)?)
}
