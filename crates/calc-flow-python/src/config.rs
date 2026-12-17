use std::{collections::BTreeMap, sync::Arc};

use parking_lot::RwLock;
use pyo3::{
    Borrowed, PyTraverseError, PyVisit,
    exceptions::{PyRuntimeError, PyTypeError},
    prelude::*,
    types::{PyAny, PyBool, PyList, PyMapping},
};

use crate::pipeline::{PyExecutionPlan, PyStreamExecutionPlan};
use crate::{arrow_compat::ArrowSchema, batch_connector::PyBatchConnectorPlan};

enum CompiledBatchProject {
    Graph(Arc<calc_flow::BatchExecutionPlan>),
    Connectors(PyBatchConnectorPlan),
}

const CLEARED_RUNTIME_MESSAGE: &str = "Runtime has been cleared by garbage collection";

#[derive(Clone, Copy)]
struct ExactBool(bool);

fn stream_requirements(
    delivery: BTreeMap<String, String>,
) -> PyResult<calc_flow::StreamRequirements> {
    let delivery = delivery
        .into_iter()
        .map(|(output, guarantee)| {
            let guarantee = match guarantee.as_str() {
                "best_effort" => calc_flow::DeliveryGuarantee::BestEffort,
                "at_least_once" => calc_flow::DeliveryGuarantee::AtLeastOnce,
                "exactly_once" => calc_flow::DeliveryGuarantee::ExactlyOnce,
                _ => {
                    return Err(PyTypeError::new_err(format!(
                        "delivery requirement for {output:?} must be 'best_effort', 'at_least_once', or 'exactly_once'"
                    )));
                }
            };
            Ok((output, guarantee))
        })
        .collect::<PyResult<BTreeMap<_, _>>>()?;
    Ok(calc_flow::StreamRequirements { delivery })
}

impl<'a, 'py> FromPyObject<'a, 'py> for ExactBool {
    type Error = PyErr;

    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if !value.is_exact_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err(
                "accepts_context must be an exact bool",
            ));
        }
        value.extract::<bool>().map(Self)
    }
}

/// The single Python reference shared by an opaque Rust implementation and GC.
///
/// Provider factories and UDF closures must retain this same `Arc` instead of
/// cloning the contained `Py`. That keeps the number of references reported by
/// `__traverse__` equal to the number actually owned by the native object.
pub(crate) struct PythonRoot {
    object: Py<PyAny>,
}

impl PythonRoot {
    #[allow(
        dead_code,
        reason = "Tasks 18 and 19 construct shared roots before registering Python callbacks"
    )]
    pub(crate) const fn new(object: Py<PyAny>) -> Self {
        Self { object }
    }

    pub(crate) const fn object(&self) -> &Py<PyAny> {
        &self.object
    }
}

pub(crate) fn deduplicate_python_roots(
    roots: impl IntoIterator<Item = Arc<PythonRoot>>,
) -> Vec<Arc<PythonRoot>> {
    roots.into_iter().fold(Vec::new(), |mut unique, root| {
        if !unique.iter().any(|existing| Arc::ptr_eq(existing, &root)) {
            unique.push(root);
        }
        unique
    })
}

fn mapping_port_contract(name: &str, kind: &str) -> PyResult<crate::provider::PortContract> {
    let kind = match kind {
        "table" => calc_flow::BatchKind::Table,
        "array" => calc_flow::BatchKind::Array,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "mapping provider port kind must be 'table' or 'array'",
            ));
        }
    };
    Ok(crate::provider::PortContract::new(name, kind))
}

struct RuntimeState {
    providers: Arc<calc_flow::ProviderRegistry>,
    connectors: calc_flow::ConnectorRegistrySnapshot,
    udfs: Arc<RwLock<calc_flow::UdfRegistry>>,
    #[cfg(feature = "connector-kafka")]
    kafka_decoders: calc_flow_connectors::KafkaDecoderRegistry,
    tokio: Arc<tokio::runtime::Runtime>,
    roots: Vec<Arc<PythonRoot>>,
    udf_catalog: BTreeMap<(String, String, String), UdfCatalogMetadata>,
}

#[derive(Clone)]
pub(crate) struct UdfCatalogMetadata {
    pub(crate) provider: String,
    pub(crate) name: String,
    pub(crate) version: String,
    pub(crate) input_types: Vec<String>,
    pub(crate) return_type: String,
    pub(crate) volatility: String,
}

struct RuntimeSnapshot {
    providers: Arc<calc_flow::ProviderRegistry>,
    connectors: calc_flow::ConnectorRegistrySnapshot,
    udfs: calc_flow::UdfRegistrySnapshot,
    tokio: Arc<tokio::runtime::Runtime>,
}

#[pyclass(name = "Runtime", frozen, module = "calc_flow._native")]
pub(crate) struct PyRuntime {
    stream_driver: Option<tokio::runtime::Handle>,
    state: RwLock<Option<RuntimeState>>,
}

impl PyRuntime {
    fn from_tokio(tokio: Arc<tokio::runtime::Runtime>) -> Self {
        let mut connector_registry = calc_flow::ConnectorRegistry::new();
        #[cfg(feature = "connector-kafka")]
        let kafka_decoders = calc_flow_connectors::KafkaDecoderRegistry::default();
        crate::connector::register_builtin_connectors(
            &mut connector_registry,
            #[cfg(feature = "connector-kafka")]
            &kafka_decoders,
        )
        .expect("built-in connector registration is internally consistent");
        Self {
            stream_driver: None,
            state: RwLock::new(Some(RuntimeState {
                providers: Arc::new(calc_flow::ProviderRegistry::default()),
                connectors: connector_registry.snapshot(),
                udfs: Arc::new(RwLock::new(calc_flow::UdfRegistry::new())),
                #[cfg(feature = "connector-kafka")]
                kafka_decoders,
                tokio,
                roots: Vec::new(),
                udf_catalog: BTreeMap::new(),
            })),
        }
    }

    fn snapshot(&self) -> PyResult<RuntimeSnapshot> {
        let state = self.state.read();
        let state = state
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err(CLEARED_RUNTIME_MESSAGE))?;
        let udfs = state.udfs.read().snapshot();
        Ok(RuntimeSnapshot {
            providers: Arc::clone(&state.providers),
            connectors: state.connectors.clone(),
            udfs,
            tokio: Arc::clone(&state.tokio),
        })
    }

    #[allow(
        dead_code,
        reason = "Task 18 registers Python-hosted provider factories through this GC-safe seam"
    )]
    /// Registers a factory that retains the same `root` allocation.
    pub(crate) fn register_provider_factory(
        &self,
        provider: &str,
        name: &str,
        version: &str,
        factory: &Arc<dyn calc_flow::BatchOperatorFactory>,
        root: Arc<PythonRoot>,
    ) -> PyResult<()> {
        let providers = {
            let state = self.state.read();
            let state = state
                .as_ref()
                .ok_or_else(|| PyRuntimeError::new_err(CLEARED_RUNTIME_MESSAGE))?;
            Arc::clone(&state.providers)
        };
        providers
            .register_batch(provider, name, version, Arc::clone(factory))
            .map_err(crate::error::to_py_err)?;
        let mut state = self.state.write();
        let state = state
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err(CLEARED_RUNTIME_MESSAGE))?;
        if !state
            .roots
            .iter()
            .any(|existing| Arc::ptr_eq(existing, &root))
        {
            state.roots.push(root);
        }
        Ok(())
    }

    /// Registers a trusted stateless stream factory and retains its callback.
    pub(crate) fn register_stream_provider_factory(
        &self,
        provider: &str,
        name: &str,
        version: &str,
        factory: &Arc<dyn calc_flow::StreamOperatorFactory>,
        root: Arc<PythonRoot>,
    ) -> PyResult<()> {
        let providers = {
            let state = self.state.read();
            let state = state
                .as_ref()
                .ok_or_else(|| PyRuntimeError::new_err(CLEARED_RUNTIME_MESSAGE))?;
            Arc::clone(&state.providers)
        };
        providers
            .register_stream(provider, name, version, Arc::clone(factory))
            .map_err(crate::error::to_py_err)?;
        let mut state = self.state.write();
        let state = state
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err(CLEARED_RUNTIME_MESSAGE))?;
        if !state
            .roots
            .iter()
            .any(|existing| Arc::ptr_eq(existing, &root))
        {
            state.roots.push(root);
        }
        Ok(())
    }

    #[allow(
        dead_code,
        reason = "Task 19 registers Python scalar UDFs through this GC-safe seam"
    )]
    /// Registers a UDF whose implementation retains the same `root` allocation.
    pub(crate) fn register_datafusion_udf(
        &self,
        reference: calc_flow::UdfReference,
        udf: &Arc<datafusion::logical_expr::ScalarUDF>,
        argument_count: usize,
        root: Arc<PythonRoot>,
    ) -> PyResult<()> {
        let udfs = {
            let state = self.state.read();
            let state = state
                .as_ref()
                .ok_or_else(|| PyRuntimeError::new_err(CLEARED_RUNTIME_MESSAGE))?;
            Arc::clone(&state.udfs)
        };
        let registration = {
            let mut registry = udfs.write();
            registry.register_datafusion(reference, Arc::clone(udf), argument_count)
        };
        registration.map_err(crate::error::to_py_err)?;
        let mut state = self.state.write();
        let state = state
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err(CLEARED_RUNTIME_MESSAGE))?;
        if !state
            .roots
            .iter()
            .any(|existing| Arc::ptr_eq(existing, &root))
        {
            state.roots.push(root);
        }
        Ok(())
    }

    fn record_udf_metadata(&self, metadata: UdfCatalogMetadata) -> PyResult<()> {
        let mut state = self.state.write();
        let state = state
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err(CLEARED_RUNTIME_MESSAGE))?;
        state.udf_catalog.insert(
            (
                metadata.provider.clone(),
                metadata.name.clone(),
                metadata.version.clone(),
            ),
            metadata,
        );
        Ok(())
    }

    #[allow(
        dead_code,
        reason = "Task 19 reads the data-only UDF catalog through this guarded snapshot"
    )]
    pub(crate) fn udf_snapshot(&self) -> PyResult<calc_flow::UdfRegistrySnapshot> {
        let state = self.state.read();
        let state = state
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err(CLEARED_RUNTIME_MESSAGE))?;
        Ok(state.udfs.read().snapshot())
    }

    #[allow(
        dead_code,
        reason = "Task 20 reuses the runtime for store and runner blocking facades"
    )]
    pub(crate) fn clone_tokio(&self) -> PyResult<Arc<tokio::runtime::Runtime>> {
        let state = self.state.read();
        state
            .as_ref()
            .map(|state| Arc::clone(&state.tokio))
            .ok_or_else(|| PyRuntimeError::new_err(CLEARED_RUNTIME_MESSAGE))
    }
}

#[pymethods]
impl PyRuntime {
    #[new]
    fn new() -> PyResult<Self> {
        let tokio = tokio::runtime::Runtime::new()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(Self::from_tokio(Arc::new(tokio)))
    }

    #[staticmethod]
    fn _single_worker(py: Python<'_>) -> PyResult<Self> {
        // Keep the executor alive for asynchronous teardown even when the last
        // Python job is abandoned. Only opted-in plans use this worker.
        static WORKER: pyo3::sync::PyOnceLock<Arc<tokio::runtime::Runtime>> =
            pyo3::sync::PyOnceLock::new();
        let tokio = WORKER.get_or_try_init(py, || {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(1)
                .thread_name("cf-stream")
                .enable_all()
                .build()
                .map(Arc::new)
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))
        })?;
        let mut runtime = Self::from_tokio(Arc::clone(tokio));
        runtime.stream_driver = Some(tokio.handle().clone());
        Ok(runtime)
    }

    fn _worker_threads(&self) -> PyResult<usize> {
        Ok(self.clone_tokio()?.metrics().num_workers())
    }

    #[pyo3(name = "_register_native_array")]
    fn register_native_array(&self) -> PyResult<()> {
        let guard = self.state.read();
        let state = guard
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err(CLEARED_RUNTIME_MESSAGE))?;
        calc_flow::array::register_native(&state.providers).map_err(crate::error::to_py_err)
    }

    #[pyo3(name = "register_provider")]
    #[pyo3(
        signature = (provider, name, version, callback, *, accepts_context = ExactBool(false)),
        text_signature = "($self, provider, name, version, callback, *, accepts_context=False)"
    )]
    fn register_python_provider(
        &self,
        py: Python<'_>,
        provider: &str,
        name: &str,
        version: &str,
        callback: Py<PyAny>,
        accepts_context: ExactBool,
    ) -> PyResult<()> {
        if !callback.bind(py).is_callable() {
            return Err(PyTypeError::new_err("provider callback must be callable"));
        }
        let root = Arc::new(PythonRoot::new(callback));
        let factory: Arc<dyn calc_flow::BatchOperatorFactory> =
            Arc::new(crate::provider::PythonOperatorFactory::new_with_context(
                Arc::clone(&root),
                provider,
                name,
                version,
                accepts_context.0,
            ));
        self.register_provider_factory(provider, name, version, &factory, root)
    }

    #[pyo3(
        signature = (provider, name, version, callback, *, microbatch_invariant, deterministic, replay_safe),
        text_signature = "($self, provider, name, version, callback, *, microbatch_invariant, deterministic, replay_safe)"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the private binding carries the complete stateless stream proof"
    )]
    fn _register_stateless_stream_provider(
        &self,
        py: Python<'_>,
        provider: &str,
        name: &str,
        version: &str,
        callback: Py<PyAny>,
        microbatch_invariant: bool,
        deterministic: bool,
        replay_safe: bool,
    ) -> PyResult<()> {
        if !callback.bind(py).is_callable() {
            return Err(PyTypeError::new_err("provider callback must be callable"));
        }
        if !microbatch_invariant {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "stateless stream providers must be micro-batch invariant",
            ));
        }
        let root = Arc::new(PythonRoot::new(callback));
        let factory: Arc<dyn calc_flow::StreamOperatorFactory> = Arc::new(
            crate::provider::PythonOperatorFactory::new_stateless_stream(
                Arc::clone(&root),
                provider,
                name,
                version,
                deterministic,
                replay_safe,
            ),
        );
        self.register_stream_provider_factory(provider, name, version, &factory, root)
    }

    #[pyo3(
        signature = (provider, name, version, callback, *, input_ports, output_ports, microbatch_invariant, deterministic, replay_safe),
        text_signature = "($self, provider, name, version, callback, *, input_ports, output_ports, microbatch_invariant, deterministic, replay_safe)"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the private binding carries the mapping contract and stream proof"
    )]
    fn _register_stateless_stream_mapping_provider(
        &self,
        py: Python<'_>,
        provider: &str,
        name: &str,
        version: &str,
        callback: Py<PyAny>,
        input_ports: Vec<(String, String)>,
        output_ports: Vec<(String, String)>,
        microbatch_invariant: bool,
        deterministic: bool,
        replay_safe: bool,
    ) -> PyResult<()> {
        if !callback.bind(py).is_callable() {
            return Err(PyTypeError::new_err("provider callback must be callable"));
        }
        if !microbatch_invariant {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "stateless stream providers must be micro-batch invariant",
            ));
        }
        let inputs = input_ports
            .into_iter()
            .map(|(port, kind)| mapping_port_contract(&port, &kind))
            .collect::<PyResult<Vec<_>>>()?;
        let outputs = output_ports
            .into_iter()
            .map(|(port, kind)| mapping_port_contract(&port, &kind))
            .collect::<PyResult<Vec<_>>>()?;
        let root = Arc::new(PythonRoot::new(callback));
        let factory: Arc<dyn calc_flow::StreamOperatorFactory> = Arc::new(
            crate::provider::PythonOperatorFactory::new_stateless_stream_mapping(
                Arc::clone(&root),
                provider,
                name,
                version,
                inputs,
                outputs,
                deterministic,
                replay_safe,
            ),
        );
        self.register_stream_provider_factory(provider, name, version, &factory, root)
    }

    #[pyo3(
        signature = (provider, name, version, callback, *, input_ports, output_ports, accepts_context = ExactBool(false)),
        text_signature = "($self, provider, name, version, callback, *, input_ports, output_ports, accepts_context=False)"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the private binding preserves the explicit mapping provider contract"
    )]
    fn _register_mapping_provider(
        &self,
        py: Python<'_>,
        provider: &str,
        name: &str,
        version: &str,
        callback: Py<PyAny>,
        input_ports: Vec<(String, String)>,
        output_ports: Vec<(String, String)>,
        accepts_context: ExactBool,
    ) -> PyResult<()> {
        if !callback.bind(py).is_callable() {
            return Err(PyTypeError::new_err("provider callback must be callable"));
        }
        let inputs = input_ports
            .into_iter()
            .map(|(port, kind)| mapping_port_contract(&port, &kind))
            .collect::<PyResult<Vec<_>>>()?;
        let outputs = output_ports
            .into_iter()
            .map(|(port, kind)| mapping_port_contract(&port, &kind))
            .collect::<PyResult<Vec<_>>>()?;
        let root = Arc::new(PythonRoot::new(callback));
        let factory: Arc<dyn calc_flow::BatchOperatorFactory> = Arc::new(
            crate::provider::PythonOperatorFactory::new_mapping_with_context(
                Arc::clone(&root),
                provider,
                name,
                version,
                inputs,
                outputs,
                accepts_context.0,
            ),
        );
        self.register_provider_factory(provider, name, version, &factory, root)
    }

    #[pyo3(signature = (*, provider, name, version, input_types, return_type, volatility, function))]
    #[allow(
        clippy::too_many_arguments,
        reason = "the public binding preserves the explicit keyword-only UDF contract"
    )]
    fn register_scalar_udf(
        &self,
        py: Python<'_>,
        provider: &str,
        name: &str,
        version: &str,
        input_types: Vec<String>,
        return_type: String,
        volatility: String,
        function: Py<PyAny>,
    ) -> PyResult<()> {
        let prepared = crate::udf::prepare_python_scalar_udf(
            py,
            provider,
            name,
            version,
            input_types,
            return_type,
            volatility,
            function,
        )?;
        self.register_datafusion_udf(
            prepared.reference,
            &prepared.udf,
            prepared.metadata.input_types.len(),
            prepared.root,
        )?;
        self.record_udf_metadata(prepared.metadata)
    }

    /// Registers one trusted Python payload decoder for custom Kafka
    /// sources, selected by the `decoder` option identity.
    #[cfg(feature = "connector-kafka")]
    #[pyo3(signature = (*, name, version, function))]
    fn register_kafka_decoder(
        &self,
        py: Python<'_>,
        name: &str,
        version: &str,
        function: Py<PyAny>,
    ) -> PyResult<()> {
        let (decoder, root) = crate::decoder::PythonKafkaDecoder::new(py, name, version, function)?;
        let decoders = {
            let state = self.state.read();
            let state = state
                .as_ref()
                .ok_or_else(|| PyRuntimeError::new_err(CLEARED_RUNTIME_MESSAGE))?;
            state.kafka_decoders.clone()
        };
        decoders
            .register(Arc::new(decoder))
            .map_err(crate::error::to_py_err)?;
        let mut state = self.state.write();
        let state = state
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err(CLEARED_RUNTIME_MESSAGE))?;
        if !state
            .roots
            .iter()
            .any(|existing| Arc::ptr_eq(existing, &root))
        {
            state.roots.push(root);
        }
        Ok(())
    }

    fn catalog<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let entries = {
            let state = self.state.read();
            let state = state
                .as_ref()
                .ok_or_else(|| PyRuntimeError::new_err(CLEARED_RUNTIME_MESSAGE))?;
            state.udf_catalog.values().cloned().collect::<Vec<_>>()
        };
        let value = serde_json::Value::Array(
            entries
                .into_iter()
                .map(|entry| {
                    serde_json::json!({
                        "provider": entry.provider,
                        "name": entry.name,
                        "version": entry.version,
                        "kind": "data_fusion_scalar",
                        "signature": {
                            "input_types": entry.input_types,
                            "return_type": entry.return_type,
                        },
                        "volatility": entry.volatility,
                    })
                })
                .collect(),
        );
        let encoded = calc_flow::canonical_json(&value).map_err(crate::error::to_py_err)?;
        json_to_python(py, &encoded)
    }

    fn validation_report<'py>(
        &self,
        py: Python<'py>,
        project_json: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let runtime = self.snapshot()?;
        let project = calc_flow::import_project_json(project_json.as_bytes())
            .map_err(crate::error::to_py_err)?;
        let report = match &project.runtime {
            calc_flow::RuntimeSpec::Batch(_)
                if !project.sources.is_empty() || !project.sinks.is_empty() =>
            {
                py.detach(|| {
                    calc_flow::validate_batch_connector_project(
                        &project,
                        &runtime.providers,
                        &runtime.udfs,
                        &runtime.connectors,
                    )
                })
            }
            calc_flow::RuntimeSpec::Batch(_) => {
                calc_flow::validate_project(&project, &runtime.providers, &runtime.udfs)
            }
            calc_flow::RuntimeSpec::Stream(_) => {
                match calc_flow::compile_stream_project(
                    &project,
                    &runtime.providers,
                    &runtime.udfs,
                    &runtime.connectors,
                    &calc_flow::StreamRequirements::default(),
                ) {
                    Ok(plan) => calc_flow::ValidationReport {
                        valid: true,
                        issues: Vec::new(),
                        fingerprint: Some(plan.fingerprint().to_owned()),
                    },
                    Err(error) => {
                        let path = match &error {
                            calc_flow::CalcFlowError::InvalidArgument { field, .. } => {
                                field.clone()
                            }
                            _ => "project".into(),
                        };
                        calc_flow::ValidationReport {
                            valid: false,
                            issues: vec![calc_flow::ValidationIssue {
                                path,
                                code: "stream_compile".into(),
                                message: error.to_string(),
                            }],
                            fingerprint: None,
                        }
                    }
                }
            }
        };
        let value = serde_json::to_value(report).map_err(|error| {
            crate::error::to_py_err(calc_flow::CalcFlowError::Format {
                message: error.to_string(),
            })
        })?;
        let encoded = calc_flow::canonical_json(&value).map_err(crate::error::to_py_err)?;
        json_to_python(py, &encoded)
    }

    /// Compile a strict project-v3 graph, including rolling cumulative summaries.
    fn compile_project(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        project_json: &str,
    ) -> PyResult<PyExecutionPlan> {
        let runtime = slf.snapshot()?;
        let plan = py
            .detach(|| {
                let project = calc_flow::import_project_json(project_json.as_bytes())?;
                calc_flow::compile_project(&project, &runtime.providers, &runtime.udfs)
            })
            .map_err(crate::error::to_py_err)?;
        let owner = slf.into_pyobject(py)?.into_any().unbind();
        Ok(PyExecutionPlan::new_with_owner(
            Arc::new(plan),
            runtime.tokio,
            owner,
        ))
    }

    fn compile_batch_project(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        project_json: &str,
    ) -> PyResult<Py<PyAny>> {
        let runtime = slf.snapshot()?;
        let compiled = py
            .detach(|| {
                let project = calc_flow::import_project_json(project_json.as_bytes())?;
                if project.sources.is_empty() && project.sinks.is_empty() {
                    calc_flow::compile_project(&project, &runtime.providers, &runtime.udfs)
                        .map(|plan| CompiledBatchProject::Graph(Arc::new(plan)))
                } else {
                    calc_flow::compile_batch_connector_project(
                        &project,
                        &runtime.providers,
                        &runtime.udfs,
                        &runtime.connectors,
                    )
                    .map(|plan| CompiledBatchProject::Connectors(PyBatchConnectorPlan::new(plan)))
                }
            })
            .map_err(crate::error::to_py_err)?;
        match compiled {
            CompiledBatchProject::Graph(plan) => {
                let owner = slf.into_pyobject(py)?.into_any().unbind();
                Py::new(
                    py,
                    PyExecutionPlan::new_with_owner(plan, runtime.tokio, owner),
                )
                .map(Py::into_any)
            }
            CompiledBatchProject::Connectors(plan) => Py::new(py, plan).map(Py::into_any),
        }
    }

    fn compile_batch_connector_project(
        &self,
        py: Python<'_>,
        project_json: &str,
    ) -> PyResult<PyBatchConnectorPlan> {
        let runtime = self.snapshot()?;
        py.detach(|| {
            let project = calc_flow::import_project_json(project_json.as_bytes())?;
            calc_flow::compile_batch_connector_project(
                &project,
                &runtime.providers,
                &runtime.udfs,
                &runtime.connectors,
            )
            .map(PyBatchConnectorPlan::new)
        })
        .map_err(crate::error::to_py_err)
    }

    fn compile_stream_project(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        project_json: &str,
        delivery: BTreeMap<String, String>,
    ) -> PyResult<PyStreamExecutionPlan> {
        let runtime = slf.snapshot()?;
        let project = py
            .detach(|| calc_flow::import_project_json(project_json.as_bytes()))
            .map_err(crate::error::to_py_err)?;
        let requirements = stream_requirements(delivery)?;
        let plan = py
            .detach(|| {
                calc_flow::compile_stream_project(
                    &project,
                    &runtime.providers,
                    &runtime.udfs,
                    &runtime.connectors,
                    &requirements,
                )
            })
            .map_err(crate::error::to_py_err)?;
        let driver = slf.stream_driver.clone();
        let owner = slf.into_pyobject(py)?.into_any().unbind();
        Ok(PyStreamExecutionPlan::new(plan, owner, driver))
    }

    fn _compile_stream_connector_results(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        project_json: &str,
    ) -> PyResult<PyStreamExecutionPlan> {
        let runtime = slf.snapshot()?;
        let plan = py
            .detach(|| {
                let project = calc_flow::import_project_json(project_json.as_bytes())?;
                calc_flow::compile_stream_connector_results(
                    &project,
                    &runtime.providers,
                    &runtime.udfs,
                    &runtime.connectors,
                )
            })
            .map_err(crate::error::to_py_err)?;
        let driver = slf.stream_driver.clone();
        let owner = slf.into_pyobject(py)?.into_any().unbind();
        Ok(PyStreamExecutionPlan::new(plan, owner, driver))
    }

    fn _compile_stream_graph_project(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        project_json: &str,
        delivery: BTreeMap<String, String>,
    ) -> PyResult<PyStreamExecutionPlan> {
        let runtime = slf.snapshot()?;
        let project = py
            .detach(|| calc_flow::import_project_json(project_json.as_bytes()))
            .map_err(crate::error::to_py_err)?;
        let requirements = stream_requirements(delivery)?;
        let plan = py
            .detach(|| {
                calc_flow::compile_stream_project_graph(
                    &project,
                    &runtime.providers,
                    &runtime.udfs,
                    &requirements,
                )
            })
            .map_err(crate::error::to_py_err)?;
        let driver = slf.stream_driver.clone();
        let owner = slf.into_pyobject(py)?.into_any().unbind();
        Ok(PyStreamExecutionPlan::new(plan, owner, driver))
    }

    #[pyo3(name = "_infer_expression_schema", signature = (select, filter, input_schema))]
    fn infer_expression_schema<'py>(
        &self,
        py: Python<'py>,
        select: Vec<String>,
        filter: Option<String>,
        input_schema: ArrowSchema,
    ) -> PyResult<Bound<'py, PyAny>> {
        let runtime = self.snapshot()?;
        let expression = calc_flow::ExpressionOperator::new("schema", "", select, filter, vec![])
            .map_err(crate::error::to_py_err)?;
        let schema = input_schema.into_inner();
        let schema = py
            .detach(|| {
                runtime
                    .tokio
                    .block_on(expression.infer_stream_schema(schema))
            })
            .map_err(crate::error::to_py_err)?;
        ArrowSchema(schema).into_pyarrow(py)
    }

    fn _analyze_query_graph(&self, py: Python<'_>, declaration: &str) -> PyResult<String> {
        let _snapshot = self.snapshot()?;
        py.detach(|| calc_flow::analyze_query_graph_json(declaration))
            .map_err(crate::error::to_py_err)
    }

    fn _plan_union_all(
        &self,
        py: Python<'_>,
        query: &str,
        schemas: &Bound<'_, PyMapping>,
    ) -> PyResult<String> {
        let runtime = self.snapshot()?;
        let schemas = schemas
            .items()?
            .extract::<Vec<(String, ArrowSchema)>>()?
            .into_iter()
            .map(|(alias, schema)| (alias, schema.into_inner()))
            .collect();
        let plan = py
            .detach(|| {
                runtime
                    .tokio
                    .block_on(calc_flow::sql::plan_union_all(query, &schemas))
            })
            .map_err(crate::error::to_py_err)?;
        serde_json::to_string(&plan).map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    #[pyo3(signature = (query, schemas, aggregate_output=None))]
    fn _infer_sql_schema<'py>(
        &self,
        py: Python<'py>,
        query: &str,
        schemas: &Bound<'py, PyMapping>,
        aggregate_output: Option<&str>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let runtime = self.snapshot()?;
        let schemas = schemas
            .items()?
            .extract::<Vec<(String, ArrowSchema)>>()?
            .into_iter()
            .map(|(alias, schema)| (alias, schema.into_inner()))
            .collect::<BTreeMap<_, _>>();
        let operator = sql_schema_operator(query, &schemas, aggregate_output)?;
        let schema = py
            .detach(|| runtime.tokio.block_on(operator.infer_schema(&schemas)))
            .map_err(crate::error::to_py_err)?;
        ArrowSchema(schema).into_pyarrow(py)
    }

    #[allow(
        clippy::needless_pass_by_value,
        reason = "PyO3's garbage-collector protocol requires PyVisit by value"
    )]
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        let state = self.state.read();
        let Some(state) = state.as_ref() else {
            return Ok(());
        };
        for root in &state.roots {
            visit.call(root.object())?;
        }
        Ok(())
    }

    fn __clear__(&self) {
        let state = self.state.write().take();
        drop(state);
    }
}

fn sql_schema_operator(
    query: &str,
    schemas: &BTreeMap<String, datafusion::arrow::datatypes::SchemaRef>,
    aggregate_output: Option<&str>,
) -> PyResult<calc_flow::SqlOperator> {
    let mut operator =
        calc_flow::SqlOperator::new("schema", query, schemas.keys().cloned().collect(), vec![])
            .map_err(crate::error::to_py_err)?;
    configure_sql_aggregate_output(&mut operator, aggregate_output)?;
    Ok(operator)
}

fn configure_sql_aggregate_output(
    operator: &mut calc_flow::SqlOperator,
    aggregate_output: Option<&str>,
) -> PyResult<()> {
    if let Some(mode) = aggregate_output {
        let mode = sql_aggregate_output_mode(mode)?;
        operator
            .set_aggregate_output_mode(mode)
            .map_err(crate::error::to_py_err)?;
    }
    Ok(())
}

fn sql_aggregate_output_mode(mode: &str) -> PyResult<calc_flow::SqlAggregateOutputMode> {
    Ok(match mode {
        "snapshot" => calc_flow::SqlAggregateOutputMode::Snapshot,
        "changelog" => calc_flow::SqlAggregateOutputMode::Changelog,
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unsupported aggregate output mode {other:?}"
            )));
        }
    })
}

#[pyfunction]
pub(crate) fn project_json_schema() -> PyResult<String> {
    let schema = calc_flow::project_json_schema().map_err(crate::error::to_py_err)?;
    calc_flow::canonical_json(&schema).map_err(crate::error::to_py_err)
}

#[pyfunction]
pub(crate) fn validate_project_json(project_json: &str) -> PyResult<String> {
    let project =
        calc_flow::import_project_json(project_json.as_bytes()).map_err(crate::error::to_py_err)?;
    let value = serde_json::to_value(project).map_err(|error| {
        crate::error::to_py_err(calc_flow::CalcFlowError::Format {
            message: error.to_string(),
        })
    })?;
    calc_flow::canonical_json(&value).map_err(crate::error::to_py_err)
}

pub(crate) fn json_to_python<'py>(py: Python<'py>, encoded: &str) -> PyResult<Bound<'py, PyAny>> {
    py.import(pyo3::intern!(py, "json"))?
        .getattr(pyo3::intern!(py, "loads"))?
        .call1((encoded,))
}

#[pyfunction]
fn _native_array_capability(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    let descriptor = calc_flow::array::NativeArrayFactory::capability_descriptor();
    let value = serde_json::Value::Object(descriptor.into_iter().collect());
    let encoded = calc_flow::canonical_json(&value).map_err(crate::error::to_py_err)?;
    json_to_python(py, &encoded)
}

#[pyfunction]
fn _infer_native_array_program(program_json: &str) -> PyResult<String> {
    if program_json.len() > 65_536 {
        return Err(crate::error::to_py_err(
            calc_flow::CalcFlowError::InvalidArgument {
                field: "program_json".into(),
                message: "native array program exceeds 64 KiB".into(),
            },
        ));
    }
    let program: calc_flow::JsonMap = serde_json::from_str(program_json).map_err(|error| {
        crate::error::to_py_err(calc_flow::CalcFlowError::InvalidArgument {
            field: "program_json".into(),
            message: error.to_string(),
        })
    })?;
    let inferred = calc_flow::array::NativeArrayFactory::infer_program(&program)
        .map_err(crate::error::to_py_err)?;
    let value = serde_json::Value::Object(inferred.into_iter().collect());
    calc_flow::canonical_json(&value).map_err(crate::error::to_py_err)
}

#[pyfunction]
fn _native_array_capabilities(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    let descriptors = [
        calc_flow::array::NativeArrayFactory::capability_descriptor(),
        calc_flow::array::NativeArraySequenceFactory::capability_descriptor(),
        calc_flow::array::NativeTableArrayFactory::capability_descriptor(),
    ];
    let value = serde_json::Value::Array(
        descriptors
            .into_iter()
            .map(|descriptor| serde_json::Value::Object(descriptor.into_iter().collect()))
            .collect(),
    );
    let encoded = calc_flow::canonical_json(&value).map_err(crate::error::to_py_err)?;
    json_to_python(py, &encoded)
}

#[pyfunction]
pub(crate) fn _union_all_queries(query: &str, aliases: &Bound<'_, PyList>) -> PyResult<String> {
    let aliases = aliases.extract::<Vec<String>>()?;
    let arms =
        calc_flow::sql::union_all_queries(query, &aliases).map_err(crate::error::to_py_err)?;
    serde_json::to_string(&arms).map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

#[pyfunction]
fn _inner_join_query(query: &str, aliases: &Bound<'_, PyList>) -> PyResult<String> {
    let aliases = aliases.extract::<Vec<String>>()?;
    let description = match calc_flow::sql::inner_join_query(query, &aliases) {
        Ok(plan) => {
            serde_json::to_value(plan).map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        }
        Err(calc_flow::CalcFlowError::InvalidArgument { field, message }) => {
            let (code, message) = message
                .split_once(": ")
                .unwrap_or(("invalid_literal", &message));
            serde_json::json!({"error": {"path": field, "code": code, "message": message}})
        }
        Err(error) => return Err(crate::error::to_py_err(error)),
    };
    serde_json::to_string(&description).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
fn _asof_join_query(query: &str, aliases: &Bound<'_, PyList>) -> PyResult<String> {
    let aliases = aliases.extract::<Vec<String>>()?;
    let description = match calc_flow::sql::asof_join_query(query, &aliases) {
        Ok(plan) => {
            serde_json::to_value(plan).map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        }
        Err(calc_flow::CalcFlowError::InvalidArgument { field, message }) => {
            let (code, message) = message
                .split_once(": ")
                .unwrap_or(("invalid_literal", &message));
            serde_json::json!({"error": {"path": field, "code": code, "message": message}})
        }
        Err(error) => return Err(crate::error::to_py_err(error)),
    };
    serde_json::to_string(&description).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
fn _over_query(query: &str, aliases: &Bound<'_, PyList>) -> PyResult<String> {
    let aliases = aliases.extract::<Vec<String>>()?;
    let description = match calc_flow::sql::over_query(query, &aliases) {
        Ok(plan) => {
            serde_json::to_value(plan).map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        }
        Err(calc_flow::CalcFlowError::InvalidArgument { field, message }) => {
            let (code, message) = message
                .split_once(": ")
                .unwrap_or(("invalid_literal", &message));
            serde_json::json!({"error":{"path":if field.starts_with("sort") {format!("sql.{field}")} else {field},"code":code,"message":message}})
        }
        Err(error) => return Err(crate::error::to_py_err(error)),
    };
    serde_json::to_string(&description).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
fn _over_schema<'py>(
    py: Python<'py>,
    spec: &str,
    expressions: &str,
    schema: ArrowSchema,
) -> PyResult<Bound<'py, PyAny>> {
    use calc_flow::OperatorMetadata;
    let spec = serde_json::from_str(spec)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("over.spec: {e}")))?;
    let expressions = serde_json::from_str(expressions)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("over.expressions: {e}")))?;
    let operator =
        calc_flow::BoundedOrderOperator::new_over("schema", schema.into_inner(), expressions, spec)
            .map_err(|error| over_schema_error(py, error))?;
    ArrowSchema(
        operator.output_ports()[0]
            .schema()
            .expect("analytic exact schema")
            .clone(),
    )
    .into_pyarrow(py)
}

fn over_schema_error(py: Python<'_>, error: calc_flow::CalcFlowError) -> PyErr {
    let details = match &error {
        calc_flow::CalcFlowError::InvalidArgument { field, message } => Some((
            field.clone(),
            message
                .split_once(": ")
                .map_or("invalid_literal", |(code, _)| code)
                .to_owned(),
        )),
        calc_flow::CalcFlowError::OperatorReason {
            reason_code: calc_flow::StreamingFailureReason::StateBudgetExceeded,
            ..
        } => Some((
            "over.spec.state_budget".into(),
            "state_budget_exceeded".into(),
        )),
        _ => None,
    };
    let exception = crate::error::to_py_err(error);
    if let Some((path, code)) = details {
        let value = exception.value(py);
        if let Err(error) = value
            .setattr("_calc_flow_over_path", path)
            .and_then(|()| value.setattr("_calc_flow_over_code", code))
        {
            return error;
        }
    }
    exception
}

#[pyfunction]
fn _order_query(query: &str, aliases: &Bound<'_, PyList>) -> PyResult<String> {
    let aliases = aliases.extract::<Vec<String>>()?;
    let description = match calc_flow::sql::order_query(query, &aliases) {
        Ok(plan) => {
            serde_json::to_value(plan).map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        }
        Err(calc_flow::CalcFlowError::InvalidArgument { field, message }) => {
            let (code, message) = message
                .split_once(": ")
                .unwrap_or(("invalid_literal", &message));
            serde_json::json!({"error":{"path":if field.starts_with("sort") {format!("sql.{field}")} else {field},"code":code,"message":message}})
        }
        Err(error) => return Err(crate::error::to_py_err(error)),
    };
    serde_json::to_string(&description).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature=(spec, by, fetch, schema))]
fn _order_schema<'py>(
    py: Python<'py>,
    spec: &str,
    by: &str,
    fetch: Option<u64>,
    schema: ArrowSchema,
) -> PyResult<Bound<'py, PyAny>> {
    use calc_flow::OperatorMetadata;
    let spec = serde_json::from_str(spec)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("sort.spec: {e}")))?;
    let by = serde_json::from_str(by)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("sort.by: {e}")))?;
    let operator =
        calc_flow::BoundedOrderOperator::new("schema", schema.into_inner(), by, fetch, spec)
            .map_err(|error| order_schema_error(py, error))?;
    ArrowSchema(
        operator.output_ports()[0]
            .schema()
            .expect("ordering exact schema")
            .clone(),
    )
    .into_pyarrow(py)
}

fn order_schema_error(py: Python<'_>, error: calc_flow::CalcFlowError) -> PyErr {
    let details = match &error {
        calc_flow::CalcFlowError::InvalidArgument { field, message } => Some((
            field.clone(),
            message
                .split_once(": ")
                .map_or("invalid_literal", |(code, _)| code)
                .to_owned(),
        )),
        calc_flow::CalcFlowError::OperatorReason {
            reason_code: calc_flow::StreamingFailureReason::StateBudgetExceeded,
            ..
        } => Some((
            "sort.spec.state_budget".into(),
            "state_budget_exceeded".into(),
        )),
        _ => None,
    };
    let exception = crate::error::to_py_err(error);
    if let Some((path, code)) = details {
        let value = exception.value(py);
        if let Err(error) = value
            .setattr("_calc_flow_order_path", path)
            .and_then(|()| value.setattr("_calc_flow_order_code", code))
        {
            return error;
        }
    }
    exception
}

#[pyfunction]
fn _distinct_query(query: &str, aliases: &Bound<'_, PyList>) -> PyResult<String> {
    let aliases = aliases.extract::<Vec<String>>()?;
    let description = match calc_flow::sql::distinct_query(query, &aliases) {
        Ok(plan) => {
            serde_json::to_value(plan).map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        }
        Err(calc_flow::CalcFlowError::InvalidArgument { field, message }) => {
            let (code, message) = message
                .split_once(": ")
                .unwrap_or(("invalid_literal", &message));
            serde_json::json!({"error":{"path":if field.starts_with("distinct") {format!("sql.{field}")} else {field},"code":code,"message":message}})
        }
        Err(error) => return Err(crate::error::to_py_err(error)),
    };
    serde_json::to_string(&description).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
fn _distinct_schema<'py>(
    py: Python<'py>,
    spec: &str,
    columns: Vec<String>,
    schema: ArrowSchema,
) -> PyResult<Bound<'py, PyAny>> {
    use calc_flow::OperatorMetadata;
    let spec = serde_json::from_str(spec)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("distinct.spec: {e}")))?;
    let operator = calc_flow::DistinctOperator::new("schema", schema.into_inner(), columns, spec)
        .map_err(|error| distinct_schema_error(py, error))?;
    ArrowSchema(
        operator.output_ports()[0]
            .schema()
            .expect("distinct exact schema")
            .clone(),
    )
    .into_pyarrow(py)
}

fn distinct_schema_error(py: Python<'_>, error: calc_flow::CalcFlowError) -> PyErr {
    let details = match &error {
        calc_flow::CalcFlowError::InvalidArgument { field, message } => Some((
            field.clone(),
            message
                .split_once(": ")
                .map_or("invalid_literal", |(code, _)| code)
                .to_owned(),
        )),
        calc_flow::CalcFlowError::OperatorReason {
            reason_code: calc_flow::StreamingFailureReason::StateBudgetExceeded,
            ..
        } => Some((
            "distinct.spec.state_budget".into(),
            "state_budget_exceeded".into(),
        )),
        _ => None,
    };
    let exception = crate::error::to_py_err(error);
    if let Some((path, code)) = details {
        let value = exception.value(py);
        if let Err(error) = value
            .setattr("_calc_flow_distinct_path", path)
            .and_then(|()| value.setattr("_calc_flow_distinct_code", code))
        {
            return error;
        }
    }
    exception
}

#[pyfunction]
fn _event_window_query(query: &str, aliases: &Bound<'_, PyList>) -> PyResult<String> {
    let aliases = aliases.extract::<Vec<String>>()?;
    let description = match calc_flow::sql::event_window_query(query, &aliases) {
        Ok(plan) => {
            serde_json::to_value(plan).map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        }
        Err(calc_flow::CalcFlowError::InvalidArgument { field, message }) => {
            let (code, message) = message
                .split_once(": ")
                .unwrap_or(("invalid_literal", &message));
            let path = if field.starts_with("window") {
                format!("sql.{field}")
            } else {
                field
            };
            serde_json::json!({"error": {"path": path, "code": code, "message": message}})
        }
        Err(error) => return Err(crate::error::to_py_err(error)),
    };
    serde_json::to_string(&description).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
fn _sql_passthrough_columns(query: &str, alias: &str) -> PyResult<String> {
    let columns =
        calc_flow::sql::sql_passthrough_columns(query, alias).map_err(crate::error::to_py_err)?;
    serde_json::to_string(&columns).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
fn _event_window_schema<'py>(
    py: Python<'py>,
    spec: &str,
    schema: ArrowSchema,
) -> PyResult<Bound<'py, PyAny>> {
    use calc_flow::OperatorMetadata;
    let spec = serde_json::from_str(spec)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("window.spec: {e}")))?;
    let operator = calc_flow::WindowAggregateOperator::new("schema", schema.into_inner(), spec)
        .map_err(crate::error::to_py_err)?;
    ArrowSchema(
        operator.output_ports()[0]
            .schema()
            .expect("window exact output")
            .clone(),
    )
    .into_pyarrow(py)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRuntime>()?;
    register_query_planners(module)?;
    register_array_queries(module)?;
    Ok(())
}

fn register_query_planners(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_over_query, module)?)?;
    module.add_function(wrap_pyfunction!(_over_schema, module)?)?;
    module.add_function(wrap_pyfunction!(_order_query, module)?)?;
    module.add_function(wrap_pyfunction!(_order_schema, module)?)?;
    module.add_function(wrap_pyfunction!(_distinct_query, module)?)?;
    module.add_function(wrap_pyfunction!(_distinct_schema, module)?)?;
    module.add_function(wrap_pyfunction!(_union_all_queries, module)?)?;
    register_join_planners(module)?;
    module.add_function(wrap_pyfunction!(_event_window_query, module)?)?;
    module.add_function(wrap_pyfunction!(_sql_passthrough_columns, module)?)?;
    module.add_function(wrap_pyfunction!(_event_window_schema, module)?)?;
    module.add_function(wrap_pyfunction!(project_json_schema, module)?)?;
    module.add_function(wrap_pyfunction!(validate_project_json, module)?)?;
    Ok(())
}

fn register_join_planners(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_inner_join_query, module)?)?;
    module.add_function(wrap_pyfunction!(_asof_join_query, module)?)?;
    Ok(())
}

fn register_array_queries(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_native_array_capability, module)?)?;
    module.add_function(wrap_pyfunction!(_infer_native_array_program, module)?)?;
    module.add_function(wrap_pyfunction!(_native_array_capabilities, module)?)?;
    Ok(())
}

#[cfg(all(test, feature = "connector-kafka"))]
#[path = "config/kafka_tests.rs"]
mod kafka_tests;

#[cfg(test)]
mod tests {
    #[test]
    fn test_distinct_owned_history_releases_foreign_parent_before_eof() {
        use calc_flow::{
            CancellationToken, DistinctOperator, DistinctSpec, EdgeCollector, OperatorMetadata,
            StateBudget, StreamJobContext, StreamOperator, StreamOperatorContext,
        };
        Python::initialize();
        Python::attach(|py| {
            let locals = PyDict::new(py);
            py.run(c"import gc\nimport pyarrow as pa\npool=pa.default_memory_pool()\nbefore=pool.bytes_allocated()\nowner=pa.array(range(1048576), type=pa.int64())\nsliced=owner.slice(1,1)\ntable=pa.table({'x':sliced})\nassert table.get_total_buffer_size()==8388608",Some(&locals),Some(&locals)).unwrap();
            let (records, schema) = {
                let table = locals.get_item("table").unwrap().unwrap();
                crate::arrow_compat::import_table(&table).unwrap()
            };
            let raw =
                calc_flow::Batch::table(records, calc_flow::BatchMetadata::default()).unwrap();
            let mut op = DistinctOperator::new(
                "owned",
                schema,
                vec!["x".into()],
                DistinctSpec::bounded_source(StateBudget::new(1, 8 << 20).unwrap()),
            )
            .unwrap();
            let job = StreamJobContext::new(
                1,
                "foreign",
                calc_flow::JsonMap::new(),
                None,
                CancellationToken::new(),
            );
            let context = StreamOperatorContext::new(&job, "owned", None);
            let mut collector = EdgeCollector::new(op.output_ports().to_vec());
            py.run(
                c"owner=sliced=table=None\ngc.collect()",
                Some(&locals),
                Some(&locals),
            )
            .unwrap();
            let before: usize = locals
                .get_item("before")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            let pool = locals.get_item("pool").unwrap().unwrap();
            assert!(
                pool.call_method0("bytes_allocated")
                    .unwrap()
                    .extract::<usize>()
                    .unwrap()
                    >= before + 8_388_608
            );
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime
                .block_on(op.process_data("input", raw, &context, &mut collector))
                .unwrap();
            py.run(c"gc.collect()", Some(&locals), Some(&locals))
                .unwrap();
            assert_eq!(
                pool.call_method0("bytes_allocated")
                    .unwrap()
                    .extract::<usize>()
                    .unwrap(),
                before,
                "H must retain independent buffers while the foreign parent is already released"
            );
            assert!(collector.drain("output").is_empty());
            runtime
                .block_on(op.on_end(&context, &mut collector))
                .unwrap();
            let result = collector.drain("output");
            assert_eq!(result.len(), 1);
            let batch = result[0].as_data().unwrap();
            let values = batch.table_payload().unwrap().batches()[0]
                .column(0)
                .as_any()
                .downcast_ref::<datafusion::arrow::array::Int64Array>()
                .unwrap();
            assert_eq!(values.iter().collect::<Vec<_>>(), vec![Some(1)]);
        });
    }
    #[test]
    fn test_distinct_query_bridge_exports_v2_policy() {
        Python::initialize();
        Python::attach(|py| {
            let aliases = PyList::new(py, ["a"]).unwrap();
            let module = PyModule::new(py, "distinct_bridge").unwrap();
            register_query_planners(&module).unwrap();
            let result = module
                .getattr("_distinct_query")
                .unwrap()
                .call1((
                    "SELECT DISTINCT x FROM CF_DISTINCT_BOUNDED('a', 2, 8388608)",
                    aliases,
                ))
                .unwrap()
                .extract::<String>()
                .unwrap();
            let value: serde_json::Value = serde_json::from_str(&result).unwrap();
            assert_eq!(value["spec"]["ingress_policy"], "copy_visible_v2");
            assert_eq!(value["columns"], serde_json::json!(["x"]));
        });
    }
    use std::sync::Arc;

    use datafusion::{
        common::ScalarValue,
        logical_expr::{ColumnarValue, Volatility, create_udf},
    };
    use pyo3::types::PyDict;

    use super::*;

    struct RootedFactory {
        _callback: Arc<PythonRoot>,
    }

    impl calc_flow::BatchOperatorFactory for RootedFactory {
        fn create(
            &self,
            _spec: &calc_flow::ExternalOperatorSpec,
            _inputs: Vec<calc_flow::Port>,
            _outputs: Vec<calc_flow::Port>,
        ) -> calc_flow::Result<Box<dyn calc_flow::BatchOperator>> {
            unreachable!("the GC ownership test never compiles this provider")
        }
    }

    fn rooted_udf(name: &str, root: Arc<PythonRoot>) -> Arc<datafusion::logical_expr::ScalarUDF> {
        Arc::new(create_udf(
            name,
            vec![],
            datafusion::arrow::datatypes::DataType::Int64,
            Volatility::Immutable,
            Arc::new(move |_: &[ColumnarValue]| {
                let _keep_hidden_callback_alive = &root;
                Ok(ColumnarValue::Scalar(ScalarValue::Int64(Some(1))))
            }),
        ))
    }

    const PROJECT: &str = r#"{
        "format_version": 3,
        "id": "demo",
        "name": "Demo",
        "runtime": {"mode": "batch", "options": {}},
        "graph": {
            "name": "demo",
            "nodes": [{
                "id": "calc",
                "operator": {"kind": "expression", "expression": "b = a + 1"}
            }]
        },
        "data_sources": [{
            "id": "source_1", "input": "input", "format": "inline_json", "data": []
        }]
    }"#;

    #[test]
    fn runtime_infers_expression_schema_and_preserves_error_categories() {
        Python::initialize();
        Python::attach(|py| {
            let runtime = PyRuntime::new().unwrap();
            let input = || {
                ArrowSchema(Arc::new(datafusion::arrow::datatypes::Schema::new(vec![
                    datafusion::arrow::datatypes::Field::new(
                        "x",
                        datafusion::arrow::datatypes::DataType::Float64,
                        true,
                    ),
                ])))
            };
            let output = runtime
                .infer_expression_schema(
                    py,
                    vec!["(x > 0) AND false AS flag".into()],
                    None,
                    input(),
                )
                .unwrap()
                .extract::<ArrowSchema>()
                .unwrap()
                .into_inner();
            assert_eq!(output.field(0).name(), "flag");
            assert!(!output.field(0).is_nullable());
            let error = runtime
                .infer_expression_schema(py, vec!["missing".into()], None, input())
                .unwrap_err();
            assert!(error.is_instance_of::<crate::error::ExecutionError>(py));
            let error = runtime
                .infer_expression_schema(py, vec![], None, input())
                .unwrap_err();
            assert!(error.is_instance_of::<crate::error::ConfigError>(py));
            runtime.__clear__();
            let error = runtime
                .infer_expression_schema(py, vec!["x".into()], None, input())
                .unwrap_err();
            assert!(error.is_instance_of::<PyRuntimeError>(py));
        });
    }

    #[test]
    fn runtime_compiles_strict_projects_and_helpers_are_canonical() {
        Python::initialize();
        Python::attach(|py| {
            let runtime = Py::new(py, PyRuntime::new().unwrap()).unwrap();
            let plan = runtime
                .bind(py)
                .call_method1("compile_project", (PROJECT,))
                .unwrap();
            let plan = plan.extract::<PyRef<'_, PyExecutionPlan>>().unwrap();
            let owned = PyExecutionPlan::owned(plan, py).unwrap();
            assert_eq!(owned.inner().name(), "demo");
            assert!(Arc::strong_count(owned.tokio()) >= 2);
            assert!(runtime.borrow(py).clone_tokio().is_ok());
            assert!(
                runtime
                    .borrow(py)
                    .udf_snapshot()
                    .unwrap()
                    .catalog()
                    .is_empty()
            );
            assert!(
                runtime
                    .bind(py)
                    .call_method1("compile_project", ("not JSON",))
                    .is_err()
            );

            let canonical = validate_project_json(PROJECT).unwrap();
            let value: serde_json::Value = serde_json::from_str(&canonical).unwrap();
            assert_eq!(value["description"], "");
            assert_eq!(value["runtime"]["options"]["timeout_seconds"], 30);
            assert_eq!(canonical, calc_flow::canonical_json(&value).unwrap());

            let schema: serde_json::Value =
                serde_json::from_str(&project_json_schema().unwrap()).unwrap();
            assert_eq!(schema["title"], "Calc Flow Project V3");
            assert_eq!(schema["properties"]["format_version"]["const"], 3);
        });
    }

    #[test]
    fn json_conversion_returns_independent_python_values() {
        Python::initialize();
        Python::attach(|py| {
            let first = json_to_python(py, r#"{"nested":{"value":1}}"#).unwrap();
            first
                .cast::<PyDict>()
                .unwrap()
                .get_item("nested")
                .unwrap()
                .unwrap()
                .cast::<PyDict>()
                .unwrap()
                .set_item("value", 2)
                .unwrap();
            let second = json_to_python(py, r#"{"nested":{"value":1}}"#).unwrap();
            let value: usize = second
                .cast::<PyDict>()
                .unwrap()
                .get_item("nested")
                .unwrap()
                .unwrap()
                .cast::<PyDict>()
                .unwrap()
                .get_item("value")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(value, 1);
        });
    }

    #[test]
    fn cleared_runtime_rejects_public_and_extension_access() {
        Python::initialize();
        Python::attach(|py| {
            let runtime = Py::new(py, PyRuntime::new().unwrap()).unwrap();
            runtime.borrow(py).__clear__();

            let compile = runtime
                .bind(py)
                .call_method1("compile_project", (PROJECT,))
                .unwrap_err();
            assert_eq!(compile.value(py).to_string(), CLEARED_RUNTIME_MESSAGE);
            let Err(tokio_error) = runtime.borrow(py).clone_tokio() else {
                panic!("a cleared runtime must not expose its Tokio runtime");
            };
            let Err(udf_error) = runtime.borrow(py).udf_snapshot() else {
                panic!("a cleared runtime must not expose its UDF registry");
            };
            for error in [tokio_error, udf_error] {
                assert_eq!(error.value(py).to_string(), CLEARED_RUNTIME_MESSAGE);
            }
            runtime.borrow(py).__clear__();
        });
    }

    #[test]
    fn native_array_registration_preserves_roots_and_rejects_cleared_state() {
        Python::initialize();
        Python::attach(|py| {
            let runtime = PyRuntime::new().unwrap();
            let providers = Arc::clone(&runtime.state.read().as_ref().unwrap().providers);
            runtime.register_native_array().unwrap();
            let factory = providers
                .resolve_batch("native", "array_expr", "1")
                .unwrap();
            let error = runtime.register_native_array().unwrap_err();
            assert!(
                error
                    .value(py)
                    .to_string()
                    .contains("duplicate provider/name/version")
            );
            assert!(Arc::ptr_eq(
                &factory,
                &providers
                    .resolve_batch("native", "array_expr", "1")
                    .unwrap()
            ));
            assert!(
                providers
                    .resolve_stream("native", "array_expr", "1")
                    .is_err()
            );
            assert!(runtime.state.read().as_ref().unwrap().roots.is_empty());

            let cleared = PyRuntime::new().unwrap();
            let providers = Arc::clone(&cleared.state.read().as_ref().unwrap().providers);
            cleared.__clear__();
            let error = cleared.register_native_array().unwrap_err();
            assert_eq!(error.value(py).to_string(), CLEARED_RUNTIME_MESSAGE);
            assert!(
                providers
                    .resolve_batch("native", "array_expr", "1")
                    .is_err()
            );
        });
    }

    #[test]
    fn runtime_gc_collects_cycles_hidden_in_provider_and_udf_registries() {
        Python::initialize();
        Python::attach(|py| {
            let weakref = py.import("weakref").unwrap().getattr("ref").unwrap();
            let tokio = Arc::new(tokio::runtime::Runtime::new().unwrap());
            let mut references = Vec::new();

            for _ in 0..1_000 {
                let runtime = Py::new(py, PyRuntime::from_tokio(Arc::clone(&tokio))).unwrap();
                let provider = py
                    .eval(pyo3::ffi::c_str!("type('Holder', (), {})()"), None, None)
                    .unwrap();
                let udf = py
                    .eval(pyo3::ffi::c_str!("type('Holder', (), {})()"), None, None)
                    .unwrap();

                let provider_root = Arc::new(PythonRoot::new(provider.clone().unbind()));
                let factory: Arc<dyn calc_flow::BatchOperatorFactory> = Arc::new(RootedFactory {
                    _callback: Arc::clone(&provider_root),
                });
                runtime
                    .borrow(py)
                    .register_provider_factory("python", "array", "1", &factory, provider_root)
                    .unwrap();

                let udf_root = Arc::new(PythonRoot::new(udf.clone().unbind()));
                let native = rooted_udf("rooted", Arc::clone(&udf_root));
                runtime
                    .borrow(py)
                    .register_datafusion_udf(
                        calc_flow::UdfReference::new(
                            "python",
                            "rooted",
                            "1",
                            calc_flow::UdfKind::DataFusionScalar,
                        )
                        .unwrap(),
                        &native,
                        0,
                        udf_root,
                    )
                    .unwrap();

                provider.setattr("owner", runtime.bind(py)).unwrap();
                udf.setattr("owner", runtime.bind(py)).unwrap();
                references.push(weakref.call1((&provider,)).unwrap().unbind());
                references.push(weakref.call1((&udf,)).unwrap().unbind());
            }

            py.import("gc")
                .unwrap()
                .getattr("collect")
                .unwrap()
                .call0()
                .unwrap();
            let alive = references
                .iter()
                .filter(|reference| !reference.call0(py).unwrap().is_none(py))
                .count();
            assert_eq!(alive, 0);
        });
    }

    #[test]
    fn runtime_reports_each_shared_python_root_once() {
        Python::initialize();
        Python::attach(|py| {
            let runtime = PyRuntime::new().unwrap();
            let root = Arc::new(PythonRoot::new(py.None()));
            let factory: Arc<dyn calc_flow::BatchOperatorFactory> = Arc::new(RootedFactory {
                _callback: Arc::clone(&root),
            });
            runtime
                .register_provider_factory("python", "array", "1", &factory, Arc::clone(&root))
                .unwrap();
            let native = rooted_udf("rooted", Arc::clone(&root));
            runtime
                .register_datafusion_udf(
                    calc_flow::UdfReference::new(
                        "python",
                        "rooted",
                        "1",
                        calc_flow::UdfKind::DataFusionScalar,
                    )
                    .unwrap(),
                    &native,
                    0,
                    root,
                )
                .unwrap();

            let state = runtime.state.read();
            assert_eq!(state.as_ref().unwrap().roots.len(), 1);
        });
    }

    #[test]
    fn rejected_registrations_drop_reentrant_callbacks_after_unlocking() {
        Python::initialize();
        Python::attach(|py| {
            let runtime = Py::new(py, PyRuntime::new().unwrap()).unwrap();
            let inert_provider = Arc::new(PythonRoot::new(py.None()));
            let inert_factory: Arc<dyn calc_flow::BatchOperatorFactory> = Arc::new(RootedFactory {
                _callback: Arc::clone(&inert_provider),
            });
            runtime
                .borrow(py)
                .register_provider_factory("python", "array", "1", &inert_factory, inert_provider)
                .unwrap();
            let inert_udf = Arc::new(PythonRoot::new(py.None()));
            let inert_native = rooted_udf("rooted", Arc::clone(&inert_udf));
            runtime
                .borrow(py)
                .register_datafusion_udf(
                    calc_flow::UdfReference::new(
                        "python",
                        "rooted",
                        "1",
                        calc_flow::UdfKind::DataFusionScalar,
                    )
                    .unwrap(),
                    &inert_native,
                    0,
                    inert_udf,
                )
                .unwrap();

            let locals = PyDict::new(py);
            locals.set_item("runtime", runtime.bind(py)).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    "events = []\nclass Callback:\n    def __init__(self, owner):\n        self.owner = owner\n    def __del__(self):\n        try:\n            self.owner.compile_project('not JSON')\n        except Exception:\n            events.append('reentered')"
                ),
                Some(&locals),
                None,
            )
            .unwrap();
            let callback_type = locals.get_item("Callback").unwrap().unwrap();

            let provider_callback = callback_type.call1((runtime.bind(py),)).unwrap();
            let provider_root = Arc::new(PythonRoot::new(provider_callback.unbind()));
            let rejected_factory: Arc<dyn calc_flow::BatchOperatorFactory> =
                Arc::new(RootedFactory {
                    _callback: Arc::clone(&provider_root),
                });
            assert!(
                runtime
                    .borrow(py)
                    .register_provider_factory(
                        "python",
                        "array",
                        "1",
                        &rejected_factory,
                        provider_root,
                    )
                    .is_err()
            );
            drop(rejected_factory);

            let udf_callback = callback_type.call1((runtime.bind(py),)).unwrap();
            let udf_root = Arc::new(PythonRoot::new(udf_callback.unbind()));
            let rejected_udf = rooted_udf("rooted", Arc::clone(&udf_root));
            assert!(
                runtime
                    .borrow(py)
                    .register_datafusion_udf(
                        calc_flow::UdfReference::new(
                            "python",
                            "rooted",
                            "1",
                            calc_flow::UdfKind::DataFusionScalar,
                        )
                        .unwrap(),
                        &rejected_udf,
                        0,
                        udf_root,
                    )
                    .is_err()
            );
            drop(rejected_udf);

            let events = locals
                .get_item("events")
                .unwrap()
                .unwrap()
                .extract::<Vec<String>>()
                .unwrap();
            assert_eq!(events, ["reentered", "reentered"]);
        });
    }

    #[test]
    fn duplicate_python_udf_registration_leaves_roots_and_catalog_unchanged() {
        Python::initialize();
        Python::attach(|py| {
            let runtime = PyRuntime::new().unwrap();
            let callback = || {
                py.eval(pyo3::ffi::c_str!("lambda value: value"), None, None)
                    .unwrap()
                    .unbind()
            };
            runtime
                .register_scalar_udf(
                    py,
                    "python",
                    "identity",
                    "1",
                    vec!["int64".into()],
                    "int64".into(),
                    "immutable".into(),
                    callback(),
                )
                .unwrap();
            let before = {
                let state = runtime.state.read();
                let state = state.as_ref().unwrap();
                (state.roots.len(), state.udf_catalog.len())
            };
            assert!(
                runtime
                    .register_scalar_udf(
                        py,
                        "python",
                        "identity",
                        "1",
                        vec!["int64".into()],
                        "int64".into(),
                        "immutable".into(),
                        callback(),
                    )
                    .is_err()
            );
            let state = runtime.state.read();
            let state = state.as_ref().unwrap();
            assert_eq!((state.roots.len(), state.udf_catalog.len()), before);
        });
    }

    #[test]
    fn public_catalog_and_validation_report_are_sorted_redacted_and_defensive() {
        Python::initialize();
        Python::attach(|py| {
            let runtime = PyRuntime::new().unwrap();
            let callback = py
                .eval(pyo3::ffi::c_str!("lambda value: value"), None, None)
                .unwrap()
                .unbind();
            runtime
                .register_scalar_udf(
                    py,
                    "python",
                    "identity",
                    "1",
                    vec!["int64".into()],
                    "int64".into(),
                    "stable".into(),
                    callback,
                )
                .unwrap();

            let catalog = runtime.catalog(py).unwrap();
            let encoded: String = py
                .import("json")
                .unwrap()
                .getattr("dumps")
                .unwrap()
                .call1((catalog,))
                .unwrap()
                .extract()
                .unwrap();
            assert!(encoded.contains("identity"));
            assert!(encoded.contains("stable"));
            assert!(!encoded.contains("function"));

            let report = runtime.validation_report(py, PROJECT).unwrap();
            let valid: bool = report
                .cast::<PyDict>()
                .unwrap()
                .get_item("valid")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            assert!(valid);
            assert!(runtime.validation_report(py, "not JSON").is_err());
        });
    }
}
