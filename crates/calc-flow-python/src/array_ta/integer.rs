use calc_flow::array::ta::{CdlEngulfing, MinMaxIndex};
use pyo3::{prelude::*, types::PyType};

use super::{execution_limits, run_with_signals};
use crate::array::PyNativeArray;

#[pyclass(frozen, name = "_PreparedMinMaxIndex", module = "calc_flow._native")]
struct PyPreparedMinMaxIndex {
    plan: MinMaxIndex,
    result_type: Py<PyType>,
}

#[pymethods]
impl PyPreparedMinMaxIndex {
    #[getter]
    fn lookback(&self) -> usize {
        self.plan.lookback()
    }

    #[pyo3(signature = (values, /))]
    fn __call__(&self, py: Python<'_>, values: &PyNativeArray) -> PyResult<Py<PyAny>> {
        let indices = run_with_signals(py, || self.plan.run(&values.inner))?;
        self.result_type
            .bind(py)
            .call1((
                PyNativeArray::from_inner(indices.min_idx),
                PyNativeArray::from_inner(indices.max_idx),
            ))
            .map(Bound::unbind)
    }
}

#[pyclass(frozen, name = "_PreparedCdlEngulfing", module = "calc_flow._native")]
struct PyPreparedCdlEngulfing(CdlEngulfing);

#[pymethods]
impl PyPreparedCdlEngulfing {
    #[getter]
    fn lookback(&self) -> usize {
        self.0.lookback()
    }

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

#[pyfunction]
fn _prepare_ta_minmaxindex(
    time_period: i32,
    execution: (usize, usize),
    result_type: Py<PyType>,
) -> PyResult<PyPreparedMinMaxIndex> {
    let plan = MinMaxIndex::new(time_period, execution_limits(execution))
        .map_err(crate::error::to_py_err)?;
    Ok(PyPreparedMinMaxIndex { plan, result_type })
}

#[pyfunction]
fn _prepare_ta_cdlengulfing(execution: (usize, usize)) -> PyResult<PyPreparedCdlEngulfing> {
    CdlEngulfing::new(execution_limits(execution))
        .map(PyPreparedCdlEngulfing)
        .map_err(crate::error::to_py_err)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPreparedMinMaxIndex>()?;
    module.add_class::<PyPreparedCdlEngulfing>()?;
    module.add_function(wrap_pyfunction!(_prepare_ta_minmaxindex, module)?)?;
    module.add_function(wrap_pyfunction!(_prepare_ta_cdlengulfing, module)?)
}
