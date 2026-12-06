use calc_flow::array::prepared::PreparedPlan;
use pyo3::{
    exceptions::{PyKeyError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyMapping, PyString},
};

use crate::{
    array::PyNativeArray,
    array_ta::{execution_limits, run_with_signals},
};

/// A reusable finite graph over immutable native arrays.
#[pyclass(frozen, name = "PreparedArrayGraph", module = "calc_flow._native")]
struct PyPreparedArrayGraph {
    plan: PreparedPlan,
    inputs: Vec<Py<PyString>>,
    outputs: Vec<Py<PyString>>,
}

#[pymethods]
impl PyPreparedArrayGraph {
    /// Borrow one `NativeArray` per declared input and return named native outputs.
    #[pyo3(signature = (bindings, /))]
    fn run<'py>(
        &self,
        py: Python<'py>,
        bindings: &Bound<'py, PyMapping>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let dictionary = bindings.cast::<PyDict>().ok();
        let owners = self
            .inputs
            .iter()
            .map(|name| bind_input(bindings, dictionary, name.bind(py)))
            .collect::<PyResult<Vec<_>>>()?;
        let input_count = match dictionary {
            Some(dict) => dict.len(),
            None => bindings.len()?,
        };
        if input_count != owners.len() {
            return Err(PyValueError::new_err("inputs: unexpected input name"));
        }
        let values = owners
            .iter()
            .map(|owner| &owner.get().inner)
            .collect::<Vec<_>>();
        let outputs = run_with_signals(py, || self.plan.run(&values))?;
        let named = PyDict::new(py);
        for (name, value) in self.outputs.iter().zip(outputs) {
            named.set_item(name.bind(py), PyNativeArray::from_inner(value))?;
        }
        Ok(named)
    }
}

fn bind_input<'py>(
    bindings: &Bound<'py, PyMapping>,
    dictionary: Option<&Bound<'py, PyDict>>,
    name: &Bound<'py, PyString>,
) -> PyResult<Bound<'py, PyNativeArray>> {
    let missing = || PyValueError::new_err(format!("inputs.{name}: missing array input"));
    let value = match dictionary {
        Some(dict) => dict.get_item(name)?.ok_or_else(missing)?,
        None => bindings.get_item(name).map_err(|error| {
            if error.is_instance_of::<PyKeyError>(bindings.py()) {
                missing()
            } else {
                error
            }
        })?,
    };
    value
        .cast_into::<PyNativeArray>()
        .map_err(|_| PyTypeError::new_err(format!("inputs.{name}: expected a NativeArray")))
}

#[pyfunction]
fn _prepare_array_graph(
    py: Python<'_>,
    document: &str,
    output_names: Vec<Py<PyString>>,
    execution: (usize, usize),
) -> PyResult<PyPreparedArrayGraph> {
    let plan = run_with_signals(py, || {
        PreparedPlan::from_json(document, execution_limits(execution))
    })?;
    if output_names.len() != plan.output_count() {
        return Err(PyValueError::new_err(
            "outputs: expected one name per graph output",
        ));
    }
    let inputs = plan
        .input_names()
        .map(|name| PyString::new(py, name).unbind())
        .collect();
    Ok(PyPreparedArrayGraph {
        plan,
        inputs,
        outputs: output_names,
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPreparedArrayGraph>()?;
    module.add_function(wrap_pyfunction!(_prepare_array_graph, module)?)
}

#[cfg(test)]
mod tests {
    use calc_flow::array::NativeArray;

    use super::*;

    #[test]
    fn run_prepared_graph_borrows_native_inputs_and_maps_errors() {
        Python::initialize();
        Python::attach(|py| {
            let module = PyModule::new(py, "_native").unwrap();
            crate::error::register(&module).unwrap();
            register(&module).unwrap();
            let prepare = module.getattr("_prepare_array_graph").unwrap();
            let document = r#"{
                "inputs":[{"name":"values","dtype":"float64","shape":[2]}],
                "nodes":[],
                "outputs":[{"node":0,"port":0},{"node":0,"port":0}]
            }"#;
            let limits = (10, 1024);
            let plan = prepare
                .call1((document, vec!["first", "alias"], limits))
                .unwrap();
            let names_error = prepare
                .call1((document, vec!["first"], limits))
                .unwrap_err();
            assert!(names_error.is_instance_of::<PyValueError>(py));
            let bindings = PyDict::new(py);
            let missing = plan.call_method1("run", (&bindings,)).unwrap_err();
            assert!(
                missing
                    .to_string()
                    .contains("inputs.values: missing array input")
            );

            bindings.set_item("values", "not an array").unwrap();
            let dtype = plan.call_method1("run", (&bindings,)).unwrap_err();
            assert!(dtype.is_instance_of::<PyTypeError>(py));
            let wrong_shape = NativeArray::from_f64(vec![1.0], vec![1], None).unwrap();
            bindings
                .set_item("values", PyNativeArray::from_inner(wrong_shape))
                .unwrap();
            let shape = plan.call_method1("run", (&bindings,)).unwrap_err();
            assert!(shape.to_string().contains("inputs.values.shape"));

            let owner = NativeArray::from_f64(vec![1.0, 2.0], vec![2], None).unwrap();
            let values = owner.to_arrow_data().buffers()[0].as_ptr();
            bindings
                .set_item("values", PyNativeArray::from_inner(owner))
                .unwrap();
            bindings.set_item("unwanted", true).unwrap();
            let extra = plan.call_method1("run", (&bindings,)).unwrap_err();
            assert!(extra.to_string().contains("unexpected input name"));
            bindings.del_item("unwanted").unwrap();
            let result = plan.call_method1("run", (&bindings,)).unwrap();
            let result = result.cast::<PyDict>().unwrap();
            assert_eq!(result.len(), 2);
            for name in ["first", "alias"] {
                let output = result.get_item(name).unwrap().unwrap();
                let output = output.cast::<PyNativeArray>().unwrap();
                assert_eq!(
                    output.get().inner.to_arrow_data().buffers()[0].as_ptr(),
                    values
                );
            }
        });
    }
}
