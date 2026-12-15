//! Python bindings for Calc Flow's Rust-native v3 engine.

mod array;
mod array_graph;
mod array_indicators;
mod array_ta;
mod arrow_compat;
mod arrow_source;
mod batch;
mod batch_connector;
mod config;
mod connector;
mod continuous;
#[cfg(feature = "connector-kafka")]
mod decoder;
mod error;
mod execution_options;
mod pipeline;
mod provider;
mod runtime;
mod session;
mod store;
mod stream_results;
mod udf;

use pyo3::prelude::*;

#[pyfunction]
fn version() -> &'static str {
    calc_flow::VERSION
}

#[pymodule(gil_used = true)]
#[pyo3(name = "_native")]
fn calc_flow_python(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(version, module)?)?;
    register_types(module)?;
    register_runtime(module)
}

fn register_types(module: &Bound<'_, PyModule>) -> PyResult<()> {
    error::register(module)?;
    array::register(module)?;
    array_graph::register(module)?;
    array_indicators::register(module)?;
    array_ta::register(module)?;
    batch::register(module)?;
    module.add_class::<arrow_source::PyArrowSource>()?;
    module.add_function(wrap_pyfunction!(arrow_source::_ordered_event_time, module)?)?;
    execution_options::register(module)?;
    config::register(module)?;
    connector::register(module)
}

fn register_runtime(module: &Bound<'_, PyModule>) -> PyResult<()> {
    continuous::register(module)?;
    pipeline::register(module)?;
    module.add_class::<batch_connector::PyBatchConnectorPlan>()?;
    session::register(module)?;
    store::register(module)?;
    stream_results::register(module)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use pyo3::types::PyType;

    use super::*;

    // The Rust test executable runs before a Python wheel is installed.
    // Register this build once and check the real adapter used by each test.
    pub(crate) fn load_source_module(py: Python<'_>, name: &str) {
        static SOURCE: pyo3::sync::PyOnceLock<std::path::PathBuf> = pyo3::sync::PyOnceLock::new();
        let source = SOURCE.get_or_init(py, || {
            let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../python")
                .canonicalize()
                .unwrap();
            let sys = py.import("sys").unwrap();
            sys.getattr("path")
                .unwrap()
                .call_method1("insert", (0, source.to_str().unwrap()))
                .unwrap();
            let native = PyModule::new(py, "calc_flow._native").unwrap();
            calc_flow_python(&native).unwrap();
            sys.getattr("modules")
                .unwrap()
                .set_item("calc_flow._native", native)
                .unwrap();
            source
        });
        let module = py.import(name).unwrap();
        let loaded: String = module.getattr("__file__").unwrap().extract().unwrap();
        assert_eq!(
            std::fs::canonicalize(loaded).unwrap(),
            source.join(format!("{}.py", name.replace('.', "/")))
        );
    }

    #[test]
    fn initializes_the_native_module_surface() {
        Python::initialize();
        Python::attach(|py| {
            let module = PyModule::new(py, "_native").unwrap();
            calc_flow_python(&module).unwrap();

            let reported_version: String = module
                .getattr("version")
                .unwrap()
                .call0()
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(reported_version, calc_flow::VERSION);

            for name in [
                "CalcFlowError",
                "ConfigError",
                "CompileError",
                "ExecutionError",
                "ProviderError",
                "CheckpointError",
                "CancelledError",
                "Batch",
                "Runtime",
                "ExecutionPlan",
                "RunResult",
            ] {
                let exception = module.getattr(name).unwrap();
                assert!(exception.is_instance_of::<PyType>());
                assert_eq!(
                    exception
                        .getattr("__module__")
                        .unwrap()
                        .extract::<String>()
                        .unwrap(),
                    "calc_flow._native"
                );
            }
        });
    }

    #[test]
    fn registers_the_continuous_owning_job_bridge() {
        Python::initialize();
        Python::attach(|py| {
            let module = PyModule::new(py, "_native").unwrap();
            calc_flow_python(&module).unwrap();

            for name in [
                "_StreamingRunner",
                "_StreamingJob",
                "StreamingRuntimeError",
                "CheckpointPublicationUnknownError",
            ] {
                assert!(module.getattr(name).is_ok(), "missing native {name}");
            }
            for name in [
                "_ContinuousStreamingRunner",
                "_FileCheckpointStore",
                "_MicroBatchRunner",
            ] {
                assert!(module.getattr(name).is_err(), "unexpected native {name}");
            }
        });
    }
}
