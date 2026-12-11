//! Project-v3 connector preflight acceptance tests.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use calc_flow::{
    Batch, ConnectorCapabilities, ConnectorDescriptor, ConnectorFactories, ConnectorIdentity,
    ConnectorKind, ConnectorRegistry, ConnectorSinkFactory, ConnectorSourceFactory,
    DeliveryCapability, DeliveryGuarantee, ManagedCheckpointRuntime, NativeWatermarkCapability,
    ProjectSpec, ProviderRegistry, ReplayCapability, ReplayPositioning, Result, SecretResolver,
    SinkBinding, SourceCapabilities, SourceDeliveryCapability, SourceEvent, SourceSchema,
    StreamExecutionPlan, StreamRequirements, StreamSink, StreamSource, StreamingRunner,
    TransactionSupport, UdfRegistry, WatermarkSupport, compile_stream_connector_results,
    compile_stream_project, compile_stream_project_graph,
};

struct TestSource;

#[async_trait]
impl StreamSource for TestSource {
    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            replay_positioning: ReplayPositioning::ExactPauseReportAndSeek,
            delivery: SourceDeliveryCapability::Lossless,
            max_batch_rows: 16,
            max_batch_bytes: 4_096,
            schema: SourceSchema::DynamicOrUnknown,
            native_watermarks: NativeWatermarkCapability::NeverEmits,
        }
    }

    async fn open(&mut self, _cursor: Option<calc_flow::Cursor>) -> Result<()> {
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        Ok(None)
    }

    async fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

struct CountingSourceFactory {
    descriptor: ConnectorDescriptor,
    opens: Arc<AtomicUsize>,
}

#[async_trait]
impl ConnectorSourceFactory for CountingSourceFactory {
    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.descriptor
    }

    async fn open(
        &self,
        _options: &BTreeMap<String, serde_json::Value>,
        _secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSource>> {
        self.opens.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(TestSource))
    }
}

fn source_descriptor() -> ConnectorDescriptor {
    ConnectorDescriptor {
        identity: ConnectorIdentity::new("test", "source", "1").unwrap(),
        kind: ConnectorKind::Source,
        capabilities: ConnectorCapabilities {
            delivery: DeliveryCapability::AtLeastOnce,
            replay: ReplayCapability::ReplayableExact,
            watermark: WatermarkSupport::GeneratedOnly,
            transaction: TransactionSupport::None,
            snapshot: true,
            polling: false,
            cdc: false,
            lookup: false,
        },
        formats: Vec::new(),
        config_schema: BTreeMap::new(),
        secret_slots: BTreeSet::from(["url".to_string()]),
        required_secret_slots: BTreeSet::from(["url".to_string()]),
    }
}

struct TestSink;

#[async_trait]
impl StreamSink for TestSink {
    async fn open(&mut self) -> Result<()> {
        Ok(())
    }

    async fn write(&mut self, _batch: &Batch) -> Result<()> {
        Ok(())
    }

    async fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

struct CountingSinkFactory {
    descriptor: ConnectorDescriptor,
    opens: Arc<AtomicUsize>,
}

#[async_trait]
impl ConnectorSinkFactory for CountingSinkFactory {
    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.descriptor
    }

    async fn open(
        &self,
        _options: &BTreeMap<String, serde_json::Value>,
        _secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSink>> {
        self.opens.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(TestSink))
    }
}

fn sink_descriptor() -> ConnectorDescriptor {
    ConnectorDescriptor {
        identity: ConnectorIdentity::new("test", "sink", "1").unwrap(),
        kind: ConnectorKind::Sink,
        capabilities: ConnectorCapabilities {
            delivery: DeliveryCapability::AtLeastOnce,
            replay: ReplayCapability::Unreplayable,
            watermark: WatermarkSupport::GeneratedOnly,
            transaction: TransactionSupport::None,
            snapshot: false,
            polling: false,
            cdc: false,
            lookup: false,
        },
        formats: Vec::new(),
        config_schema: BTreeMap::new(),
        secret_slots: BTreeSet::new(),
        required_secret_slots: BTreeSet::new(),
    }
}

fn stream_project(include_secret: bool) -> ProjectSpec {
    let secrets = include_secret
        .then(|| serde_json::json!({"url": {"resolver": "environment", "key": "UNUSED_TEST_URL"}}));
    serde_json::from_value(serde_json::json!({
        "format_version": 3,
        "id": "connector-project",
        "name": "Connector project",
        "runtime": {"mode": "stream", "options": {}},
        "graph": {
            "name": "connector-project",
            "nodes": [{
                "id": "calc",
                "operator": {"kind": "expression", "expression": "b = a + 1"}
            }]
        },
        "sources": [{
            "binding": "input",
            "connector": {"provider": "test", "name": "source", "version": "1"},
            "secrets": secrets.unwrap_or_else(|| serde_json::json!({})),
            "watermark": {"policy": "disabled"}
        }],
        "sinks": [{
            "binding": "output",
            "connector": {"provider": "test", "name": "sink", "version": "1"},
            "delivery": "at_least_once"
        }]
    }))
    .unwrap()
}

fn exactly_once_project() -> ProjectSpec {
    let mut value = serde_json::to_value(stream_project(true)).unwrap();
    value["sinks"][0]["delivery"] = serde_json::json!("exactly_once");
    serde_json::from_value(value).unwrap()
}

#[test]
fn stream_compile_validates_required_secret_slots_without_opening_factory() {
    let opens = Arc::new(AtomicUsize::new(0));
    let descriptor = source_descriptor();
    let mut connectors = ConnectorRegistry::new();
    connectors
        .register_connector(
            descriptor.clone(),
            ConnectorFactories::source_only(Arc::new(CountingSourceFactory {
                descriptor,
                opens: Arc::clone(&opens),
            })),
        )
        .unwrap();

    let error = compile_stream_project(
        &stream_project(false),
        &ProviderRegistry::default(),
        &UdfRegistry::new().snapshot(),
        &connectors.snapshot(),
        &StreamRequirements::default(),
    )
    .expect_err("missing required connector secret must fail preflight");

    assert!(
        error.to_string().contains("sources[0].secrets.url"),
        "{error}"
    );
    assert_eq!(opens.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn compiled_project_owns_deferred_connector_bindings_until_runner_start() {
    let source_opens = Arc::new(AtomicUsize::new(0));
    let sink_opens = Arc::new(AtomicUsize::new(0));
    let source_descriptor = source_descriptor();
    let sink_descriptor = sink_descriptor();
    let mut connectors = ConnectorRegistry::new();
    connectors
        .register_connector(
            source_descriptor.clone(),
            ConnectorFactories::source_only(Arc::new(CountingSourceFactory {
                descriptor: source_descriptor,
                opens: Arc::clone(&source_opens),
            })),
        )
        .unwrap();
    connectors
        .register_connector(
            sink_descriptor.clone(),
            ConnectorFactories::sink_only(Arc::new(CountingSinkFactory {
                descriptor: sink_descriptor,
                opens: Arc::clone(&sink_opens),
            })),
        )
        .unwrap();

    let plan = compile_stream_project(
        &stream_project(true),
        &ProviderRegistry::default(),
        &UdfRegistry::new().snapshot(),
        &connectors.snapshot(),
        &StreamRequirements::default(),
    )
    .unwrap();
    assert!(plan.has_project_bindings());
    assert_eq!(source_opens.load(Ordering::SeqCst), 0);
    assert_eq!(sink_opens.load(Ordering::SeqCst), 0);

    let directory = tempfile::tempdir().unwrap();
    let runner = StreamingRunner::new(
        plan,
        BTreeMap::new(),
        BTreeMap::new(),
        ManagedCheckpointRuntime::new(directory.path()).unwrap(),
    )
    .unwrap();
    assert_eq!(source_opens.load(Ordering::SeqCst), 0);
    assert_eq!(sink_opens.load(Ordering::SeqCst), 0);

    let job = runner.start().await.unwrap();
    let _outcome = job.wait().await;
    assert_eq!(source_opens.load(Ordering::SeqCst), 1);
    assert_eq!(sink_opens.load(Ordering::SeqCst), 1);
}

#[test]
fn exactly_once_preflight_lists_every_incapable_connector_path_without_opening() {
    let source_opens = Arc::new(AtomicUsize::new(0));
    let sink_opens = Arc::new(AtomicUsize::new(0));
    let mut source_descriptor = source_descriptor();
    source_descriptor.capabilities.replay = ReplayCapability::Unreplayable;
    source_descriptor.capabilities.delivery = DeliveryCapability::BestEffort;
    let sink_descriptor = sink_descriptor();
    let mut connectors = ConnectorRegistry::new();
    connectors
        .register_connector(
            source_descriptor.clone(),
            ConnectorFactories::source_only(Arc::new(CountingSourceFactory {
                descriptor: source_descriptor,
                opens: Arc::clone(&source_opens),
            })),
        )
        .unwrap();
    connectors
        .register_connector(
            sink_descriptor.clone(),
            ConnectorFactories::sink_only(Arc::new(CountingSinkFactory {
                descriptor: sink_descriptor,
                opens: Arc::clone(&sink_opens),
            })),
        )
        .unwrap();
    let requirements = StreamRequirements {
        delivery: BTreeMap::from([("output".into(), DeliveryGuarantee::ExactlyOnce)]),
    };

    let error = compile_stream_project(
        &exactly_once_project(),
        &ProviderRegistry::default(),
        &UdfRegistry::new().snapshot(),
        &connectors.snapshot(),
        &requirements,
    )
    .expect_err("incapable connector path must fail exactly-once preflight");
    let message = error.to_string();
    assert!(
        message.contains("sources[0]") && message.contains("replay"),
        "{message}"
    );
    assert!(
        message.contains("sinks[0]") && message.contains("transaction"),
        "{message}"
    );
    assert_eq!(source_opens.load(Ordering::SeqCst), 0);
    assert_eq!(sink_opens.load(Ordering::SeqCst), 0);
}

fn compile_test_registry() -> ConnectorRegistry {
    let source_descriptor = source_descriptor();
    let sink_descriptor = sink_descriptor();
    let mut connectors = ConnectorRegistry::new();
    connectors
        .register_connector(
            source_descriptor.clone(),
            ConnectorFactories::source_only(Arc::new(CountingSourceFactory {
                descriptor: source_descriptor,
                opens: Arc::new(AtomicUsize::new(0)),
            })),
        )
        .unwrap();
    connectors
        .register_connector(
            sink_descriptor.clone(),
            ConnectorFactories::sink_only(Arc::new(CountingSinkFactory {
                descriptor: sink_descriptor,
                opens: Arc::new(AtomicUsize::new(0)),
            })),
        )
        .unwrap();
    connectors
}

#[test]
fn stream_connector_results_preserve_project_binding_ownership() {
    let connectors = compile_test_registry().snapshot();
    let providers = ProviderRegistry::default();
    let udfs = UdfRegistry::new().snapshot();
    let project = stream_project(true);
    let host_sinks = || {
        BTreeMap::from([(
            "output".into(),
            vec![SinkBinding::ordinary("results", TestSink).unwrap()],
        )])
    };

    assert!(compile_stream_connector_results(&project, &providers, &udfs, &connectors).is_err());
    let managed = compile_stream_project(
        &project,
        &providers,
        &udfs,
        &connectors,
        &StreamRequirements::default(),
    )
    .unwrap();
    assert!(StreamingRunner::without_checkpoints(managed, BTreeMap::new(), host_sinks()).is_err());

    let mut source_only = project;
    source_only.sinks.clear();
    assert!(
        compile_stream_project(
            &source_only,
            &providers,
            &udfs,
            &connectors,
            &StreamRequirements::default(),
        )
        .is_err()
    );
    let results =
        compile_stream_connector_results(&source_only, &providers, &udfs, &connectors).unwrap();
    assert!(StreamingRunner::without_checkpoints(results, BTreeMap::new(), host_sinks()).is_ok());
}

#[test]
fn project_v3_compiles_builtin_window_and_union_nodes() {
    let connectors = compile_test_registry();
    let mut window = serde_json::to_value(stream_project(true)).unwrap();
    window["graph"]["nodes"][0]["operator"] = serde_json::json!({
        "kind": "window",
        "spec": {
            "event_time_column": "event_time",
            "group_by": ["account"],
            "geometry": {"kind": "tumbling", "size_micros": 60_000_000},
            "aggregates": [
                {"function": "sum", "column": "amount", "output": "total"}
            ]
        }
    });
    window["graph"]["nodes"][0]["input_ports"] = serde_json::json!([{
        "name": "input",
        "kind": "table",
        "required": true,
        "schema": [
            {"name": "event_time", "data_type": "timestamp[us]", "nullable": false},
            {"name": "account", "data_type": "string", "nullable": false},
            {"name": "amount", "data_type": "int64", "nullable": false}
        ]
    }]);
    let window: ProjectSpec = serde_json::from_value(window).expect("window project parses");
    compile_stream_project(
        &window,
        &ProviderRegistry::default(),
        &UdfRegistry::new().snapshot(),
        &connectors.snapshot(),
        &StreamRequirements::default(),
    )
    .expect("window project compiles");

    let mut union = serde_json::to_value(stream_project(true)).unwrap();
    union["graph"]["nodes"][0]["operator"] = serde_json::json!({"kind": "union"});
    union["graph"]["nodes"][0]["input_ports"] = serde_json::json!([
        {"name": "left", "kind": "table", "required": true},
        {"name": "right", "kind": "table", "required": true}
    ]);
    union["sources"][0]["binding"] = serde_json::json!("left");
    let mut right = union["sources"][0].clone();
    right["binding"] = serde_json::json!("right");
    union["sources"].as_array_mut().unwrap().push(right);
    let union: ProjectSpec = serde_json::from_value(union).expect("union project parses");
    compile_stream_project(
        &union,
        &ProviderRegistry::default(),
        &UdfRegistry::new().snapshot(),
        &connectors.snapshot(),
        &StreamRequirements::default(),
    )
    .expect("union project compiles");
}

#[test]
fn project_v3_compiles_window_in_batch_runtime_with_complete_source_coverage() {
    let value = serde_json::json!({
        "format_version": 3,
        "id": "batch-window",
        "name": "Batch window",
        "runtime": {"mode": "batch", "options": {}},
        "graph": {
            "name": "batch-window",
            "nodes": [{
                "id": "window",
                "operator": {
                    "kind": "window",
                    "spec": {
                        "event_time_column": "event_time",
                        "group_by": [],
                        "geometry": {"kind": "tumbling", "size_micros": 1_000_000},
                        "aggregates": [
                            {"function": "count", "column": "value", "output": "count"}
                        ]
                    }
                },
                "input_ports": [{
                    "name": "input",
                    "kind": "table",
                    "schema": [
                        {"name": "event_time", "data_type": "timestamp[us]", "nullable": false},
                        {"name": "value", "data_type": "int64", "nullable": false}
                    ]
                }]
            }]
        },
        "data_sources": [{
            "id": "events",
            "input": "input",
            "format": "json",
            "data": []
        }]
    });
    let mut project: ProjectSpec = serde_json::from_value(value).expect("document parses");
    let providers = ProviderRegistry::default();
    let udfs = UdfRegistry::new().snapshot();
    let report = calc_flow::validate_project(&project, &providers, &udfs);
    assert!(report.valid, "{:?}", report.issues);
    assert!(report.issues.is_empty());
    let plan = calc_flow::compile_project(&project, &providers, &udfs)
        .expect("finite window project compiles");
    assert_eq!(
        plan.external_inputs()
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        vec!["input"]
    );

    project.data_sources.clear();
    let report = calc_flow::validate_project(
        &project,
        &ProviderRegistry::default(),
        &UdfRegistry::new().snapshot(),
    );
    assert!(!report.valid);
    assert_eq!(
        report
            .issues
            .iter()
            .map(|issue| issue.code.as_str())
            .collect::<Vec<_>>(),
        vec!["source_input_mismatch"]
    );
}

mod static_input_declarations {
    use super::*;
    use datafusion::arrow::{
        array::{DictionaryArray, Int8Array, StringArray},
        datatypes::{DataType, Field, Schema},
        record_batch::RecordBatch,
    };

    fn static_project_with_port_kind(
        static_inputs: serde_json::Value,
        port_kind: &str,
    ) -> ProjectSpec {
        let mut value = serde_json::to_value(stream_project(true)).unwrap();
        value["graph"]["nodes"] = serde_json::json!([{
            "id": "merge",
            "operator": {"kind": "union"},
            "input_ports": [
                {"name": "main", "kind": port_kind},
                {"name": "weights", "kind": port_kind}
            ]
        }]);
        value["sources"][0]["binding"] = serde_json::json!("main");
        if static_inputs.is_null() {
            value.as_object_mut().unwrap().remove("static_inputs");
        } else {
            value["static_inputs"] = static_inputs;
        }
        serde_json::from_value(value).unwrap()
    }

    fn static_project(static_inputs: serde_json::Value) -> ProjectSpec {
        static_project_with_port_kind(static_inputs, "table")
    }

    fn registered_connectors_with_opens(
        source_opens: Arc<AtomicUsize>,
        sink_opens: Arc<AtomicUsize>,
    ) -> calc_flow::ConnectorRegistrySnapshot {
        let mut connectors = ConnectorRegistry::new();
        let source = source_descriptor();
        connectors
            .register_connector(
                source.clone(),
                ConnectorFactories::source_only(Arc::new(CountingSourceFactory {
                    descriptor: source,
                    opens: source_opens,
                })),
            )
            .unwrap();
        let sink = sink_descriptor();
        connectors
            .register_connector(
                sink.clone(),
                ConnectorFactories::sink_only(Arc::new(CountingSinkFactory {
                    descriptor: sink,
                    opens: sink_opens,
                })),
            )
            .unwrap();
        connectors.snapshot()
    }

    fn registered_connectors() -> calc_flow::ConnectorRegistrySnapshot {
        registered_connectors_with_opens(
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
        )
    }

    fn table_declaration() -> serde_json::Value {
        serde_json::json!([{
            "kind": "table",
            "name": "weights",
            "mutability": "static",
            "schema": [{"name": "factor", "data_type": "float64", "nullable": false}]
        }])
    }

    fn array_declaration() -> serde_json::Value {
        serde_json::json!([{
            "kind": "array",
            "name": "weights",
            "mutability": "static",
            "backend": "numpy",
            "dtype": "float32",
            "shape": [1]
        }])
    }

    fn dictionary_declaration(ordered: bool) -> serde_json::Value {
        serde_json::json!([{
            "kind": "table",
            "name": "weights",
            "mutability": "static",
            "schema": [{
                "name": "color",
                "data_type": format!(
                    "dictionary<index=int8;value=string;ordered={ordered}>"
                ),
                "nullable": true
            }]
        }])
    }

    fn dictionary_table(ordered: bool) -> Batch {
        let dictionary = DictionaryArray::new(
            Int8Array::from(vec![Some(0_i8), None, Some(1_i8), Some(0_i8)]),
            Arc::new(StringArray::from(vec!["red", "blue"])),
        );
        let field = Field::new(
            "color",
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
            true,
        )
        .with_dict_is_ordered(ordered);
        Batch::table(
            vec![
                RecordBatch::try_new(
                    Arc::new(Schema::new(vec![field])),
                    vec![Arc::new(dictionary)],
                )
                .unwrap(),
            ],
            calc_flow::BatchMetadata::default(),
        )
        .unwrap()
    }

    fn compile(project: &ProjectSpec) -> Result<StreamExecutionPlan> {
        compile_stream_project(
            project,
            &ProviderRegistry::default(),
            &UdfRegistry::new().snapshot(),
            &registered_connectors(),
            &StreamRequirements::default(),
        )
    }

    fn compile_graph(project: &ProjectSpec) -> Result<StreamExecutionPlan> {
        let mut project = project.clone();
        project.sources.clear();
        project.sinks.clear();
        compile_stream_project_graph(
            &project,
            &ProviderRegistry::default(),
            &UdfRegistry::new().snapshot(),
            &StreamRequirements::default(),
        )
    }

    #[test]
    fn static_declarations_attach_to_the_plan_and_leave_source_bindings_alone() {
        let plan = compile(&static_project(table_declaration())).unwrap();
        assert_eq!(plan.static_input_ids(), vec!["weights"]);
        assert_eq!(plan.source_binding_ids(), vec!["main"]);
        assert_eq!(
            plan.static_inputs()["weights"].name(),
            "weights",
            "the map is keyed by the declared name"
        );
    }

    fn assert_kind_mismatch(project: &ProjectSpec, expected_message: &str) {
        for error in [
            compile(project).unwrap_err(),
            compile_graph(project).unwrap_err(),
        ] {
            let message = error.to_string();
            assert!(
                message.contains("static_inputs[0].kind [incompatible_batch_kind]"),
                "{message}"
            );
            assert!(message.contains(expected_message), "{message}");
        }
    }

    #[test]
    fn static_array_declaration_rejects_a_table_input_port_in_both_compile_paths() {
        assert_kind_mismatch(
            &static_project(array_declaration()),
            "array static input \"weights\" requires an array port, found table",
        );
    }

    #[test]
    fn static_table_declaration_rejects_an_array_input_port_in_both_compile_paths() {
        assert_kind_mismatch(
            &static_project_with_port_kind(table_declaration(), "array"),
            "table static input \"weights\" requires a table port, found array",
        );
    }

    #[test]
    fn static_array_declaration_accepts_an_array_input_port_in_both_compile_paths() {
        let project = static_project_with_port_kind(array_declaration(), "array");
        compile(&project).unwrap();
        compile_graph(&project).unwrap();
    }

    #[test]
    fn static_declarations_participate_in_the_semantic_fingerprint() {
        let float64_project = static_project(table_declaration());
        let mut int64_declaration = table_declaration();
        int64_declaration[0]["schema"][0]["data_type"] = serde_json::json!("int64");
        let int64_project = static_project(int64_declaration);

        let float64 = compile(&float64_project).unwrap();
        let int64 = compile(&int64_project).unwrap();
        assert_ne!(
            float64.fingerprint(),
            int64.fingerprint(),
            "connector-backed declarations must change the plan fingerprint"
        );

        let float64 = compile_graph(&float64_project).unwrap();
        let int64 = compile_graph(&int64_project).unwrap();
        assert_ne!(
            float64.fingerprint(),
            int64.fingerprint(),
            "graph-only declarations must change the plan fingerprint"
        );
    }

    #[test]
    fn static_declarations_reject_unknown_source_conflicting_and_duplicate_names() {
        let unknown = compile(&static_project(serde_json::json!([{
            "kind": "array", "name": "nope", "mutability": "static",
            "backend": "numpy", "dtype": "float32", "shape": [1]
        }])))
        .unwrap_err();
        assert!(unknown.to_string().contains("unknown_binding"), "{unknown}");

        let conflict = compile(&static_project(serde_json::json!([{
            "kind": "array", "name": "main", "mutability": "static",
            "backend": "numpy", "dtype": "float32", "shape": [1]
        }])))
        .unwrap_err();
        assert!(
            conflict.to_string().contains("source_binding_conflict"),
            "{conflict}"
        );

        let duplicate = compile(&static_project_with_port_kind(
            serde_json::json!([
                {"kind": "array", "name": "weights", "mutability": "static",
                 "backend": "numpy", "dtype": "float32", "shape": [1]},
                {"kind": "array", "name": "weights", "mutability": "static",
                 "backend": "numpy", "dtype": "float32", "shape": [1]}
            ]),
            "array",
        ))
        .unwrap_err();
        assert!(
            duplicate.to_string().contains("duplicate_name"),
            "{duplicate}"
        );
    }

    #[test]
    fn static_declarations_reject_unsupported_array_dtypes() {
        let error = compile(&static_project(serde_json::json!([{
            "kind": "array", "name": "weights", "mutability": "static",
            "backend": "numpy", "dtype": "complex128", "shape": [1]
        }])))
        .unwrap_err();
        assert!(error.to_string().contains("unsupported_dtype"), "{error}");
    }

    #[test]
    fn static_declarations_are_strict_about_unknown_fields() {
        let mut document = serde_json::to_value(static_project(serde_json::json!([]))).unwrap();
        document["static_inputs"] = serde_json::json!([{
            "kind": "array", "name": "weights", "mutability": "static",
            "backend": "numpy", "dtype": "float32", "shape": [1], "payload": {}
        }]);
        assert!(serde_json::from_value::<ProjectSpec>(document).is_err());
    }

    #[test]
    fn dictionary_declarations_reject_aliases_and_nested_values_at_the_frozen_path() {
        for spelling in [
            "dictionary<int8,string,false>",
            "dictionary<index=int8;value=dictionary<index=int8;value=string;ordered=false>;ordered=false>",
        ] {
            let declaration = serde_json::json!([{
                "kind": "table",
                "name": "weights",
                "mutability": "static",
                "schema": [{"name": "color", "data_type": spelling, "nullable": true}]
            }]);
            let error = compile(&static_project(declaration)).unwrap_err();
            let message = error.to_string();
            assert!(
                message.contains("static_inputs[0].schema[0].data_type [unsupported_arrow_type]"),
                "{message}"
            );
        }
    }

    #[tokio::test]
    async fn canonical_dictionary_declaration_passes_compiled_runner_preflight() {
        let source_opens = Arc::new(AtomicUsize::new(0));
        let sink_opens = Arc::new(AtomicUsize::new(0));
        let connectors =
            registered_connectors_with_opens(Arc::clone(&source_opens), Arc::clone(&sink_opens));
        let plan = compile_stream_project(
            &static_project(dictionary_declaration(false)),
            &ProviderRegistry::default(),
            &UdfRegistry::new().snapshot(),
            &connectors,
            &StreamRequirements::default(),
        )
        .unwrap();
        let directory = tempfile::tempdir().unwrap();
        let job = StreamingRunner::new(
            plan,
            BTreeMap::new(),
            BTreeMap::new(),
            ManagedCheckpointRuntime::new(directory.path()).unwrap(),
        )
        .unwrap()
        .with_static_inputs(BTreeMap::from([(
            "weights".into(),
            dictionary_table(false),
        )]))
        .unwrap()
        .start()
        .await
        .unwrap();

        let _outcome = job.wait().await;
        assert_eq!(source_opens.load(Ordering::SeqCst), 1);
        assert_eq!(sink_opens.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn dictionary_ordered_mismatch_fails_before_connectors_open() {
        let source_opens = Arc::new(AtomicUsize::new(0));
        let sink_opens = Arc::new(AtomicUsize::new(0));
        let connectors =
            registered_connectors_with_opens(Arc::clone(&source_opens), Arc::clone(&sink_opens));
        let plan = compile_stream_project(
            &static_project(dictionary_declaration(true)),
            &ProviderRegistry::default(),
            &UdfRegistry::new().snapshot(),
            &connectors,
            &StreamRequirements::default(),
        )
        .unwrap();
        let directory = tempfile::tempdir().unwrap();
        let error = StreamingRunner::new(
            plan,
            BTreeMap::new(),
            BTreeMap::new(),
            ManagedCheckpointRuntime::new(directory.path()).unwrap(),
        )
        .unwrap()
        .with_static_inputs(BTreeMap::from([(
            "weights".into(),
            dictionary_table(false),
        )]))
        .unwrap()
        .start()
        .await
        .unwrap_err();

        assert!(
            error
                .to_string()
                .contains("static_inputs.weights.schema[0].data_type"),
            "{error}"
        );
        assert_eq!(source_opens.load(Ordering::SeqCst), 0);
        assert_eq!(sink_opens.load(Ordering::SeqCst), 0);
    }
}

fn late_connector_project(kind: &str) -> ProjectSpec {
    let mut value = serde_json::to_value(stream_project(true)).unwrap();
    let input = serde_json::json!({"name": "input", "kind": "table", "required": true, "schema": [
        {"name": "ts", "data_type": "timestamp[us, UTC]", "nullable": false},
        {"name": "key", "data_type": "string", "nullable": false},
        {"name": "seq", "data_type": "uint64", "nullable": false},
        {"name": "x", "data_type": "float64", "nullable": true}
    ]});
    let mut spec = serde_json::json!({
        "configuration_version": 1, "state_layout_version": 1, "event_time": "ts", "sequence_by": ["seq"],
        "partition_by": ["key"], "allowed_lateness_micros": 0,
        "late_policy": {"kind": "side_output", "metrics_version": 1, "schema_version": 1},
        "value_policy": "stateful_numeric_v1",
        "outputs": [{"kind": "lag", "primitive_version": 1, "input": "x", "output": "lag", "periods": 1}]
    });
    if kind == "cross_section" {
        spec["entity_by"] = serde_json::json!(["key"]);
        spec["grouping"] = serde_json::json!({"kind": "exact_time"});
        spec["value_policy"] = serde_json::json!("nan_exclude_preserve_v1");
        spec["outputs"] = serde_json::json!([{"kind": "rank", "primitive_version": 1, "input": "x", "output": "rank", "direction": "ascending", "tie_method": "average", "null_placement": "exclude", "min_samples": 1}]);
    }
    value["graph"]["nodes"] = serde_json::json!([{"id": "calc", "operator": {"kind": kind, "spec": spec}, "input_ports": [input]}]);
    let mut late = value["sinks"][0].clone();
    late["binding"] = serde_json::json!("late");
    value["sinks"].as_array_mut().unwrap().push(late);
    serde_json::from_value(value).unwrap()
}

#[test]
fn test_side_output_connector_projects_require_complete_sink_coverage() {
    let connectors = compile_test_registry().snapshot();
    let providers = ProviderRegistry::default();
    let udfs = UdfRegistry::new().snapshot();
    for kind in ["rolling", "cross_section"] {
        let project = late_connector_project(kind);
        let plan = compile_stream_project(
            &project,
            &providers,
            &udfs,
            &connectors,
            &StreamRequirements::default(),
        )
        .unwrap();
        assert!(plan.has_project_bindings());
        assert_eq!(plan.sink_binding_ids(), ["late", "output"]);
        for missing in ["late", "output"] {
            let mut invalid = project.clone();
            invalid.sinks.retain(|sink| sink.binding != missing);
            let error = compile_stream_project(
                &invalid,
                &providers,
                &udfs,
                &connectors,
                &StreamRequirements::default(),
            )
            .unwrap_err()
            .to_string();
            assert!(
                error.contains("sinks")
                    && error.contains("sink_output_mismatch")
                    && error.contains(missing),
                "{error}"
            );
        }
        let directory = tempfile::tempdir().unwrap();
        let result = StreamingRunner::new(
            plan,
            BTreeMap::new(),
            BTreeMap::new(),
            ManagedCheckpointRuntime::new(directory.path()).unwrap(),
        );
        assert!(
            result.is_ok(),
            "validated dual bindings must create a runner"
        );
    }
}

#[test]
fn test_side_output_connector_projects_propagate_late_origin() {
    let connectors = compile_test_registry().snapshot();
    for kind in ["rolling", "cross_section"] {
        for projection in ["direct", "expression", "sql"] {
            let mut value = serde_json::to_value(late_connector_project(kind)).unwrap();
            let normal_schema = value["graph"]["nodes"][0]["input_ports"][0]["schema"].clone();
            let mut late_schema = normal_schema.as_array().unwrap().clone();
            for (name, data_type) in [
                ("node", "string"),
                ("input_port", "string"),
                ("event_time_micros", "int64"),
                ("closing_time_micros", "int64"),
                ("watermark_micros", "int64"),
                ("reason", "string"),
                ("source", "string"),
                ("sequence", "uint64"),
                ("row_index", "uint64"),
            ] {
                late_schema.push(serde_json::json!({"name": format!("_cf_late_{name}"), "data_type": data_type, "nullable": false}));
            }
            let late_schema = serde_json::json!(late_schema);
            let mut source = ("calc", "late");
            let mut edges = Vec::new();
            if projection != "direct" {
                let (operator, ingress) = if projection == "expression" {
                    (
                        serde_json::json!({"kind": "expression", "select": ["ts", "key", "seq", "x"]}),
                        "input",
                    )
                } else {
                    (
                        serde_json::json!({"kind": "sql", "query": "SELECT ts, key, seq, x FROM events", "aliases": ["events"]}),
                        "events",
                    )
                };
                value["graph"]["nodes"].as_array_mut().unwrap().push(serde_json::json!({"id": "project", "operator": operator,
                    "input_ports": [{"name": ingress, "kind": "table", "required": true, "schema": late_schema}],
                    "output_ports": [{"name": "output", "kind": "table", "required": true, "schema": normal_schema}]
                }));
                edges.push(serde_json::json!({"source_node": "calc", "source_port": "late", "target_node": "project", "target_port": ingress}));
                source = ("project", "output");
            }
            let merge_schema = if projection == "direct" {
                &late_schema
            } else {
                &normal_schema
            };
            value["graph"]["nodes"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!({
                    "id": "merge", "operator": {"kind": "union"}, "input_ports": [
                        {"name": "left", "kind": "table", "required": true, "schema": merge_schema},
                        {"name": "right", "kind": "table", "required": true, "schema": merge_schema}
                    ]
                }));
            edges.push(serde_json::json!({"source_node": source.0, "source_port": source.1, "target_node": "merge", "target_port": "left"}));
            value["graph"]["edges"] = serde_json::json!(edges);
            let project: ProjectSpec = serde_json::from_value(value).unwrap();
            let error = compile_stream_project(
                &project,
                &ProviderRegistry::default(),
                &UdfRegistry::new().snapshot(),
                &connectors,
                &StreamRequirements::default(),
            )
            .unwrap_err()
            .to_string();
            assert!(
                error.contains("temporal_output_unavailable") && error.contains("calc.late"),
                "{kind}/{projection}: {error}"
            );
        }
    }
}

#[test]
fn batch_connector_rejects_inline_data_for_the_same_input() {
    let mut value = serde_json::to_value(stream_project(true)).unwrap();
    value["runtime"] = serde_json::json!({"mode": "batch", "options": {}});
    value["sources"][0]["watermark"] = serde_json::Value::Null;
    value["sources"][0]["schema"] = serde_json::json!([
        {"name": "a", "data_type": "int64", "nullable": false}
    ]);
    value["sinks"] = serde_json::json!([]);
    value["data_sources"] = serde_json::json!([{
        "id": "inline",
        "input": "input",
        "format": "inline_json",
        "data": [{"a": 1}]
    }]);
    let project: ProjectSpec = serde_json::from_value(value).unwrap();
    let report = calc_flow::validate_project(
        &project,
        &ProviderRegistry::default(),
        &UdfRegistry::new().snapshot(),
    );

    assert!(!report.valid);
    assert_eq!(report.issues.len(), 1);
    assert_eq!(report.issues[0].path, "sources[0].binding");
    assert_eq!(report.issues[0].code, "duplicate_input");
}

fn finite_project() -> ProjectSpec {
    let mut value = serde_json::to_value(stream_project(true)).unwrap();
    value["runtime"] = serde_json::json!({"mode": "batch", "options": {}});
    value["graph"]["nodes"][0]["operator"] = serde_json::json!({
        "kind": "expression", "select": ["a"], "filter": "a > 1"
    });
    value["graph"]["nodes"][0]["input_ports"] = serde_json::json!([{
        "name": "input",
        "kind": "table",
        "required": true,
        "schema": [{"name": "a", "data_type": "int64", "nullable": false}]
    }]);
    value["sources"][0]["watermark"] = serde_json::Value::Null;
    value["sources"][0]["schema"] = serde_json::json!([
        {"name": "a", "data_type": "int64", "nullable": false}
    ]);
    value["sinks"] = serde_json::json!([]);
    serde_json::from_value(value).unwrap()
}

#[async_trait]
impl calc_flow::FiniteSourceFactory for CountingSourceFactory {
    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.descriptor
    }

    fn validate(&self, _binding: &calc_flow::ProjectSourceBinding) -> Result<()> {
        Ok(())
    }

    async fn open(
        &self,
        _binding: &calc_flow::ProjectSourceBinding,
        _secrets: &dyn SecretResolver,
    ) -> Result<calc_flow::OpenedFiniteSource> {
        use datafusion::{
            arrow::{
                array::Int64Array,
                datatypes::{DataType, Field, Schema},
                record_batch::RecordBatch,
            },
            datasource::MemTable,
        };

        self.opens.fetch_add(1, Ordering::SeqCst);
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![1, 2]))],
        )
        .unwrap();
        Ok(calc_flow::OpenedFiniteSource {
            provider: Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()),
            snapshot: None,
        })
    }
}

#[tokio::test]
async fn batch_connector_compilation_is_offline_and_each_run_opens_its_own_source() {
    let project = finite_project();
    let providers = ProviderRegistry::default();
    let udfs = UdfRegistry::new().snapshot();
    let opens = Arc::new(AtomicUsize::new(0));
    let descriptor = source_descriptor();
    let identity = descriptor.identity.clone();
    let factory = Arc::new(CountingSourceFactory {
        descriptor: descriptor.clone(),
        opens: Arc::clone(&opens),
    });
    let mut connectors = ConnectorRegistry::new();
    connectors
        .register_connector(descriptor, ConnectorFactories::source_only(factory.clone()))
        .unwrap();
    let before_finite_registration = connectors.snapshot();
    let report = calc_flow::validate_batch_connector_project(
        &project,
        &providers,
        &udfs,
        &before_finite_registration,
    );
    assert!(!report.valid);
    assert_eq!(report.issues[0].path, "sources[0].connector");
    connectors.register_finite_source(factory.clone()).unwrap();
    assert!(connectors.register_finite_source(factory).is_err());
    assert!(
        before_finite_registration
            .resolve_finite_source(&identity)
            .is_err()
    );

    let snapshot = connectors.snapshot();
    assert_eq!(snapshot.finite_identities(), [identity]);
    let report =
        calc_flow::validate_batch_connector_project(&project, &providers, &udfs, &snapshot);
    assert!(report.valid, "{:?}", report.issues);
    assert!(calc_flow::compile_project(&project, &providers, &udfs).is_err());
    let plan =
        calc_flow::compile_batch_connector_project(&project, &providers, &udfs, &snapshot).unwrap();
    let reloaded = calc_flow::import_project_json(
        calc_flow::export_project_json(&project).unwrap().as_bytes(),
    )
    .unwrap();
    let reloaded_plan =
        calc_flow::compile_batch_connector_project(&reloaded, &providers, &udfs, &snapshot)
            .unwrap();
    assert_eq!(report.fingerprint.as_deref(), Some(plan.fingerprint()));
    assert_eq!(reloaded_plan.fingerprint(), plan.fingerprint());
    assert_eq!(opens.load(Ordering::SeqCst), 0);

    for _ in 0..2 {
        let output = plan
            .collect(calc_flow::ExecutionOptions::default())
            .await
            .unwrap();
        assert_eq!(output.num_rows(), 1);
    }
    assert_eq!(opens.load(Ordering::SeqCst), 2);
}

#[test]
fn batch_connector_reports_path_for_schema_mismatches_and_stream_options() {
    let mut project = finite_project();
    let providers = ProviderRegistry::default();
    let udfs = UdfRegistry::new().snapshot();
    let registry = ConnectorRegistry::new().snapshot();
    project.sources[0].schema[0].nullable = true;
    let report =
        calc_flow::validate_batch_connector_project(&project, &providers, &udfs, &registry);
    assert!(!report.valid);
    assert_eq!(report.issues[0].path, "sources[0].schema");
    assert_eq!(report.issues[0].code, "schema_mismatch");

    project.sources[0].watermark = Some(calc_flow::ProjectWatermarkPolicy::Disabled);
    project.sinks = stream_project(true).sinks;
    let report =
        calc_flow::validate_batch_connector_project(&project, &providers, &udfs, &registry);
    assert!(!report.valid);
    assert_eq!(
        report
            .issues
            .iter()
            .map(|issue| issue.path.as_str())
            .collect::<Vec<_>>(),
        ["sources[0].watermark", "sinks[0].delivery"],
    );
}
