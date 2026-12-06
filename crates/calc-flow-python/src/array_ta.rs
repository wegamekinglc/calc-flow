mod adaptive;

use calc_flow::array::{
    ArrayExecutionOptions,
    ta::{Bbands, Bop, Sma},
};
use pyo3::{prelude::*, types::PyType};

use crate::array::PyNativeArray;

mod integer;
mod supertrend;

pub(crate) fn execution_limits(execution: (usize, usize)) -> ArrayExecutionOptions {
    ArrayExecutionOptions::default()
        .with_max_elements(execution.0)
        .with_max_allocation_bytes(execution.1)
}

pub(crate) fn run_with_signals<R: Send>(
    py: Python<'_>,
    operation: impl FnOnce() -> calc_flow::Result<R> + Send,
) -> PyResult<R> {
    py.check_signals()?;
    let result = py.detach(operation);
    py.check_signals()?;
    result.map_err(crate::error::to_py_err)
}

#[pyclass(frozen, name = "_PreparedBop", module = "calc_flow._native")]
struct PyPreparedBop(Bop);

#[pymethods]
impl PyPreparedBop {
    #[classattr]
    #[pyo3(name = "lookback")]
    const LOOKBACK: usize = 0;

    #[pyo3(signature = (open, high, low, close, /))]
    fn __call__(
        &self,
        py: Python<'_>,
        open: &PyNativeArray,
        high: &PyNativeArray,
        low: &PyNativeArray,
        close: &PyNativeArray,
    ) -> PyResult<PyNativeArray> {
        run_with_signals(py, || {
            self.0
                .run(&open.inner, &high.inner, &low.inner, &close.inner)
        })
        .map(PyNativeArray::from_inner)
    }
}

#[pyclass(frozen, name = "_PreparedSma", module = "calc_flow._native")]
struct PyPreparedSma(Sma);

#[pymethods]
impl PyPreparedSma {
    #[getter]
    fn lookback(&self) -> usize {
        self.0.lookback()
    }

    #[pyo3(signature = (values, /))]
    fn __call__(&self, py: Python<'_>, values: &PyNativeArray) -> PyResult<PyNativeArray> {
        run_with_signals(py, || self.0.run(&values.inner)).map(PyNativeArray::from_inner)
    }
}

#[pyclass(frozen, name = "_PreparedBbands", module = "calc_flow._native")]
struct PyPreparedBbands {
    plan: Bbands,
    result_type: Py<PyType>,
}

#[pymethods]
impl PyPreparedBbands {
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
                PyNativeArray::from_inner(result.real_upper_band),
                PyNativeArray::from_inner(result.real_middle_band),
                PyNativeArray::from_inner(result.real_lower_band),
            ))
            .map(Bound::unbind)
    }
}

#[pyfunction]
fn _prepare_ta_bop(execution: (usize, usize)) -> PyPreparedBop {
    PyPreparedBop(Bop::new(execution_limits(execution)))
}

#[pyfunction]
fn _prepare_ta_sma(time_period: i32, execution: (usize, usize)) -> PyResult<PyPreparedSma> {
    Sma::new(time_period, execution_limits(execution))
        .map(PyPreparedSma)
        .map_err(crate::error::to_py_err)
}

#[pyfunction]
fn _prepare_ta_bbands(
    time_period: i32,
    nb_dev_up: f64,
    nb_dev_dn: f64,
    execution: (usize, usize),
    result_type: Py<PyType>,
) -> PyResult<PyPreparedBbands> {
    let plan = Bbands::new(
        time_period,
        nb_dev_up,
        nb_dev_dn,
        execution_limits(execution),
    )
    .map_err(crate::error::to_py_err)?;
    Ok(PyPreparedBbands { plan, result_type })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    adaptive::register(module)?;
    module.add_class::<PyPreparedBop>()?;
    module.add_class::<PyPreparedSma>()?;
    module.add_class::<PyPreparedBbands>()?;
    register_preparation_functions(module)?;
    integer::register(module)?;
    supertrend::register(module)
}

fn register_preparation_functions(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_prepare_ta_bop, module)?)?;
    module.add_function(wrap_pyfunction!(_prepare_ta_sma, module)?)?;
    module.add_function(wrap_pyfunction!(_prepare_ta_bbands, module)?)
}
