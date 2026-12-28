//! Integration tests for the M6.3 Kafka connector: offline configuration
//! and cursor contracts, plus broker-backed tests gated behind
//! `CALC_FLOW_CONNECTOR_CONTAINERS=1`.

#![cfg(feature = "kafka")]

#[path = "kafka_history/cases.rs"]
mod finite_history;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use calc_flow::{
    Batch, CalcFlowError, CompiledProjectSource, ConnectorCapabilities, ConnectorDescriptor,
    ConnectorFactories, ConnectorRegistry, ConnectorSinkFactory, ConnectorSourceFactory, Cursor,
    EnvironmentSecretResolver, JobState, JsonMap, ManagedCheckpointRuntime, ProjectSourceBinding,
    ProjectSpec, ProviderRegistry, SecretResolver, SourceEvent, StreamExecutionPlan,
    StreamRequirements, StreamRuntimeConfig, StreamSink, StreamSource, StreamingJob,
    StreamingRunner, TransactionSupport, TransactionalStreamSink as _, UdfRegistry,
    compile_stream_project,
};
use calc_flow_connectors::kafka::{
    KafkaFormat, KafkaOffsetReset, KafkaSinkConfig, KafkaSourceConfig, KafkaSourceFactory,
    register_kafka_connectors, transactional_id,
};
use serde_json::{Value, json};
use tokio::sync::mpsc;

fn source_options() -> BTreeMap<String, Value> {
    BTreeMap::from([
        ("bootstrap_servers".to_string(), json!("localhost:9092")),
        ("topic".to_string(), json!("orders")),
        ("partitions".to_string(), json!([2, 0, 2, 1])),
        ("format".to_string(), json!("json")),
    ])
}

fn sink_options() -> BTreeMap<String, Value> {
    BTreeMap::from([
        ("bootstrap_servers".to_string(), json!("localhost:9092")),
        ("topic".to_string(), json!("totals")),
        ("ledger_topic".to_string(), json!("calc-flow-test-ledger")),
        ("pipeline".to_string(), json!("orders")),
        ("output".to_string(), json!("totals")),
        ("format".to_string(), json!("json")),
    ])
}

fn containers_enabled() -> bool {
    std::env::var("CALC_FLOW_CONNECTOR_CONTAINERS").is_ok_and(|value| value == "1")
}

fn bootstrap() -> String {
    std::env::var("CALC_FLOW_KAFKA_BOOTSTRAP").unwrap_or_else(|_| "localhost:9092".into())
}

#[test]
fn source_config_parses_and_normalizes_partitions() {
    let config = KafkaSourceConfig::from_options(&source_options()).expect("parses");
    assert_eq!(config.partitions, vec![0, 1, 2], "sorted and deduplicated");
    assert_eq!(config.auto_offset_reset, KafkaOffsetReset::Earliest);
    assert!(matches!(config.format, KafkaFormat::Json));

    let error = KafkaSourceConfig::from_options(&BTreeMap::from([(
        "bootstrap_servers".to_string(),
        json!("localhost:9092"),
    )]))
    .expect_err("topic required");
    assert!(error.to_string().contains("topic"), "{error}");

    let mut bad_format = source_options();
    bad_format.insert("format".to_string(), json!("avro"));
    let error = KafkaSourceConfig::from_options(&bad_format).expect_err("avro rejected");
    assert!(error.to_string().contains("format"), "{error}");

    let mut bad_reset = source_options();
    bad_reset.insert("auto_offset_reset".to_string(), json!("middle"));
    let error = KafkaSourceConfig::from_options(&bad_reset).expect_err("reset vocabulary");
    assert!(error.to_string().contains("auto_offset_reset"), "{error}");

    let mut empty_partitions = source_options();
    empty_partitions.insert("partitions".to_string(), json!([]));
    let error =
        KafkaSourceConfig::from_options(&empty_partitions).expect_err("empty assignment rejected");
    assert!(error.to_string().contains("partition"), "{error}");
}

fn ready_batch_project() -> Value {
    let schema = json!([{"name": "a", "data_type": "int64", "nullable": false}]);
    json!({
        "format_version": 3,
        "id": "kafka-ready",
        "name": "kafka-ready",
        "runtime": {"mode": "stream", "options": {}},
        "graph": {
            "name": "kafka-ready",
            "nodes": [{
                "id": "calc",
                "operator": {"kind": "expression", "select": ["a"]},
                "input_ports": [{"name": "input", "kind": "table", "schema": schema}],
            }]
        },
        "sources": [{
            "binding": "input",
            "connector": {"provider": "calc-flow-connectors", "name": "kafka", "version": "2.0.0"},
            "schema": schema,
            "watermark": {"policy": "disabled"},
            "options": {
                "bootstrap_servers": "localhost:1",
                "topic": "orders",
                "partitions": [0],
                "format": "json",
                "schema": schema,
                "max_messages_per_batch": 4,
            }
        }],
        "sinks": [{
            "binding": "output",
            "connector": {"provider": "calc-flow-connectors", "name": "kafka", "version": "2.0.0"},
            "delivery": "at_least_once",
            "options": sink_options()
        }]
    })
}

fn compile_ready_batch_project(
    project: Value,
    registry: &ConnectorRegistry,
) -> calc_flow::Result<StreamExecutionPlan> {
    let project: ProjectSpec = serde_json::from_value(project).unwrap();
    compile_stream_project(
        &project,
        &ProviderRegistry::default(),
        &UdfRegistry::new().snapshot(),
        &registry.snapshot(),
        &StreamRequirements::default(),
    )
}

fn avro_ready_project() -> Value {
    let mut project = ready_batch_project();
    let options = project["sources"][0]["options"].as_object_mut().unwrap();
    options.remove("max_messages_per_batch");
    options.insert("format".into(), json!("avro"));
    options.insert(
        "schema_registry".into(),
        json!({"url": "http://127.0.0.1:1", "record_name": "events.Order"}),
    );
    project
}

#[test]
fn kafka_avro_project_preflights_exact_reader_and_registry() {
    let mut registry = ConnectorRegistry::new();
    register_kafka_connectors(&mut registry).unwrap();
    let compile = |project| compile_ready_batch_project(project, &registry);
    let mut project = avro_ready_project();
    compile(project.clone()).expect("Avro preflights without contacting either service");
    let mut batching = project.clone();
    batching["sources"][0]["options"]["max_messages_per_batch"] = json!(2);
    batching["sources"][0]["options"]["decode_concurrency"] = json!(4);
    compile(batching.clone()).expect("Avro ready batching preflights with disabled watermarks");
    batching["sources"][0]["options"]["auto_offset_reset"] = json!("latest");
    let error = compile(batching).unwrap_err().to_string();
    assert!(
        error.contains("requires auto_offset_reset to be earliest"),
        "{error}"
    );
    project["sources"][0]["options"]["schema"][0]["data_type"] = json!("int32");
    let error = compile(project).unwrap_err().to_string();
    assert!(
        error.contains("must match the source binding schema"),
        "{error}"
    );
}

#[test]
fn kafka_avro_source_rejects_a_second_format_selector_before_open() {
    let mut registry = ConnectorRegistry::new();
    calc_flow_connectors::register_format_codecs(&mut registry).unwrap();
    register_kafka_connectors(&mut registry).unwrap();
    for name in ["json", "protobuf"] {
        let mut project = avro_ready_project();
        project["sources"][0]["format"] = json!({"name": name, "version": "1"});
        let error = compile_ready_batch_project(project, &registry)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("Avro source must omit the binding format"),
            "{error}"
        );
    }
}

fn registry_bearer_slot() -> Value {
    json!({"schema_registry_bearer_token": {
        "resolver": "environment", "key": "CF_TEST_SCHEMA_REGISTRY_TOKEN"
    }})
}

#[test]
fn kafka_avro_secret_is_rejected_on_json_source_before_open() {
    let mut registry = ConnectorRegistry::new();
    register_kafka_connectors(&mut registry).unwrap();
    let mut project = ready_batch_project();
    project["sources"][0]["secrets"] = registry_bearer_slot();
    let error = compile_ready_batch_project(project, &registry)
        .unwrap_err()
        .to_string();
    assert!(error.contains("only allowed on Avro sources"), "{error}");

    let mut avro = avro_ready_project();
    avro["sources"][0]["options"]["schema_registry"]["url"] =
        json!("https://registry.example.test");
    avro["sources"][0]["options"]["schema_registry"]["authentication"] = json!("bearer");
    avro["sources"][0]["secrets"] = registry_bearer_slot();
    compile_ready_batch_project(avro, &registry).expect("authenticated Avro source preflights");
}

#[test]
fn kafka_avro_secret_is_rejected_on_kafka_sink_before_open() {
    let mut registry = ConnectorRegistry::new();
    register_kafka_connectors(&mut registry).unwrap();
    let mut project = avro_ready_project();
    project["sinks"][0]["secrets"] = registry_bearer_slot();
    let error = compile_ready_batch_project(project, &registry)
        .unwrap_err()
        .to_string();
    assert!(error.contains("unknown_secret_slot"), "{error}");
    assert!(error.contains("schema_registry_bearer_token"), "{error}");
}

#[test]
fn kafka_ready_batch_project_preflight() {
    let mut registry = ConnectorRegistry::new();
    register_kafka_connectors(&mut registry).unwrap();
    let compile = |project| compile_ready_batch_project(project, &registry);
    let project = ready_batch_project();
    compile(project.clone()).expect("exact row-local project opts in without a broker");
    let mut multipartition = project.clone();
    multipartition["sources"][0]["options"]["partitions"] = json!([1, 0]);
    compile(multipartition.clone()).expect("multiple fixed partitions can opt in");
    multipartition["sinks"][0]["delivery"] = json!("exactly_once");
    let error = compile(multipartition).unwrap_err().to_string();
    assert!(error.contains("at-least-once"), "{error}");

    for (path, value, detail) in [
        ("/sources/0/watermark", Value::Null, "disabled watermarks"),
        (
            "/sources/0/watermark",
            json!({"policy": "source_provided"}),
            "disabled watermarks",
        ),
        (
            "/graph/nodes/0/operator",
            json!({"kind": "sql", "query": "SELECT a FROM input", "aliases": ["input"]}),
            "row-local append",
        ),
        ("/sources/0/options/schema", json!([]), "exact schema"),
        (
            "/sources/0/options/schema",
            json!([{"name": "a", "data_type": "int32", "nullable": false}]),
            "source binding schema",
        ),
        ("/sources/0/options/partitions", json!([]), "one partition"),
        (
            "/sources/0/options/partitions",
            json!([-1]),
            "non-negative partition",
        ),
        (
            "/sources/0/options/max_messages_per_batch",
            json!(0),
            "1 through 1024",
        ),
        (
            "/sources/0/options/max_messages_per_batch",
            json!(1025),
            "1 through 1024",
        ),
        (
            "/sources/0/options/max_messages_per_batch",
            json!("4"),
            "max_messages_per_batch",
        ),
    ] {
        let mut invalid = project.clone();
        *invalid.pointer_mut(path).unwrap() = value;
        let error = compile(invalid).expect_err("unsafe options fail during project compilation");
        assert!(error.to_string().contains(detail), "{path}: {error}");
    }

    let mut missing_binding_schema = project.clone();
    missing_binding_schema["sources"][0]
        .as_object_mut()
        .unwrap()
        .remove("schema");
    let error = compile(missing_binding_schema).expect_err("batching requires a binding schema");
    assert!(
        error.to_string().contains("source binding schema"),
        "{error}"
    );

    let mut latest = project.clone();
    latest["sources"][0]["options"]["auto_offset_reset"] = json!("latest");
    let error = compile(latest).expect_err("batching requires earliest offsets");
    assert!(error.to_string().contains("earliest"), "{error}");

    let mut implicit_partition = project.clone();
    implicit_partition["sources"][0]["options"]
        .as_object_mut()
        .unwrap()
        .remove("partitions");
    let error = compile(implicit_partition).expect_err("batching requires an explicit assignment");
    assert!(error.to_string().contains("explicitly assigned"), "{error}");

    for limit in [Some(json!(1)), None] {
        let mut ordinary = project.clone();
        ordinary["sources"][0]["watermark"] = Value::Null;
        let options = ordinary["sources"][0]["options"].as_object_mut().unwrap();
        options.remove("schema");
        options.insert("partitions".into(), json!([0, 1]));
        options.insert("auto_offset_reset".into(), json!("latest"));
        if let Some(limit) = limit {
            options.insert("max_messages_per_batch".into(), limit);
        } else {
            options.remove("max_messages_per_batch");
        }
        compile(ordinary).expect("single-message polling retains existing admission");
    }
}

#[tokio::test]
async fn kafka_ready_batching_requires_project_preflight() {
    let binding: ProjectSourceBinding =
        serde_json::from_value(ready_batch_project()["sources"][0].clone()).unwrap();
    let error = KafkaSourceConfig::from_options(&binding.options).unwrap_err();
    assert!(error.to_string().contains("compiled project"), "{error}");

    let factory = KafkaSourceFactory::new();
    let result = factory
        .open(&binding.options, &EnvironmentSecretResolver)
        .await;
    let error = result.err().expect("generic factory open must fail");
    assert!(error.to_string().contains("compiled project"), "{error}");

    factory.validate_project_source(&binding, true).unwrap();
    let result = factory
        .open_project_source(&binding, &EnvironmentSecretResolver)
        .await;
    let error = result.err().expect("raw project source open must fail");
    assert!(error.to_string().contains("compiled project"), "{error}");

    let mut sink = sink_options();
    sink.insert("max_messages_per_batch".into(), json!(1));
    let error = KafkaSinkConfig::from_options(&sink).unwrap_err();
    assert!(error.to_string().contains("Kafka sources only"), "{error}");
}

#[test]
fn fixed_kafka_schema_matches_the_project_binding_before_open() {
    use calc_flow::{
        ConnectorRegistry, ProjectSpec, ProviderRegistry, StreamRequirements, UdfRegistry,
        compile_stream_project,
    };
    use calc_flow_connectors::kafka::register_kafka_connectors;

    let schema = json!([{"name": "id", "data_type": "int64", "nullable": false}]);
    let connector =
        json!({"provider": "calc-flow-connectors", "name": "kafka", "version": "2.0.0"});
    let mut project = json!({
        "format_version": 3,
        "id": "kafka-fixed",
        "name": "kafka-fixed",
        "runtime": {"mode": "stream", "options": {}},
        "graph": {
            "name": "kafka-fixed",
            "nodes": [{
                "id": "calc",
                "operator": {"kind": "expression", "select": ["id"]},
                "input_ports": [{"name": "input", "kind": "table", "schema": schema}],
            }]
        },
        "sources": [{
            "binding": "input",
            "connector": connector,
            "schema": schema,
            "options": {
                "bootstrap_servers": "localhost:1",
                "topic": "orders",
                "format": "json",
                "schema": schema,
                "fixed_json_schema": true,
            }
        }],
        "sinks": [{
            "binding": "output",
            "connector": connector,
            "delivery": "at_least_once",
            "options": sink_options()
        }]
    });
    let mut registry = ConnectorRegistry::new();
    register_kafka_connectors(&mut registry).unwrap();
    let compile = |value| {
        let project: ProjectSpec = serde_json::from_value(value).unwrap();
        compile_stream_project(
            &project,
            &ProviderRegistry::default(),
            &UdfRegistry::new().snapshot(),
            &registry.snapshot(),
            &StreamRequirements::default(),
        )
    };
    compile(project.clone()).expect("matching schema compiles offline");
    project["sources"][0]["options"]["schema"][0]["data_type"] = json!("string");
    let error = compile(project).expect_err("mismatched decoder schema fails at compilation");
    assert!(
        error
            .to_string()
            .contains("must match the source binding schema"),
        "{error}"
    );
}

#[test]
fn protobuf_config_validates_its_companions_offline() {
    let mut source = source_options();
    source.insert("format".to_string(), json!("protobuf"));
    source.insert(
        "schema".to_string(),
        json!([{"name": "id", "data_type": "int64", "nullable": false}]),
    );
    let error = KafkaSourceConfig::from_options(&source)
        .expect_err("protobuf without a descriptor set fails");
    assert!(error.to_string().contains("descriptor_set"), "{error}");

    source.insert("descriptor_set".to_string(), json!("orders.pb"));
    let error = KafkaSourceConfig::from_options(&source)
        .expect_err("protobuf without a message name fails");
    assert!(error.to_string().contains("message"), "{error}");

    source.insert("message".to_string(), json!("events.Order"));
    let config = KafkaSourceConfig::from_options(&source).expect("protobuf source parses");
    assert!(matches!(config.format, KafkaFormat::Protobuf));
    assert_eq!(config.descriptor_set.as_deref(), Some("orders.pb"));
    assert_eq!(config.message.as_deref(), Some("events.Order"));

    source.remove("schema");
    let error = KafkaSourceConfig::from_options(&source)
        .expect_err("protobuf without an explicit schema fails");
    assert!(error.to_string().contains("schema"), "{error}");

    let mut sink = sink_options();
    sink.insert("format".to_string(), json!("protobuf"));
    let error = KafkaSinkConfig::from_options(&sink).expect_err("sinks cannot encode protobuf");
    assert!(error.to_string().contains("format"), "{error}");
}

#[test]
fn custom_format_validates_its_decoder_offline() {
    let mut source = source_options();
    source.insert("format".to_string(), json!("custom"));
    source.insert(
        "schema".to_string(),
        json!([{"name": "id", "data_type": "int64", "nullable": false}]),
    );
    let error = KafkaSourceConfig::from_options(&source)
        .expect_err("custom without a decoder identity fails");
    assert!(error.to_string().contains("decoder"), "{error}");

    source.insert(
        "decoder".to_string(),
        json!({"name": "orders-json", "version": "1"}),
    );
    let config = KafkaSourceConfig::from_options(&source).expect("custom source parses");
    assert!(matches!(config.format, KafkaFormat::Custom));
    let decoder = config.decoder.expect("decoder identity parsed");
    assert_eq!(decoder.name.as_ref(), "orders-json");
    assert_eq!(decoder.version.as_ref(), "1");

    let mut misplaced = source.clone();
    misplaced.insert("descriptor_set".to_string(), json!("orders.pb"));
    let error = KafkaSourceConfig::from_options(&misplaced)
        .expect_err("protobuf companions are format-scoped");
    assert!(error.to_string().contains("protobuf"), "{error}");

    let mut json_with_decoder = source_options();
    json_with_decoder.insert(
        "decoder".to_string(),
        json!({"name": "orders-json", "version": "1"}),
    );
    let error = KafkaSourceConfig::from_options(&json_with_decoder)
        .expect_err("the decoder option is custom-only");
    assert!(error.to_string().contains("custom"), "{error}");

    let mut sink = sink_options();
    sink.insert("format".to_string(), json!("custom"));
    let error = KafkaSinkConfig::from_options(&sink).expect_err("sinks cannot encode custom");
    assert!(error.to_string().contains("format"), "{error}");
}

#[test]
fn sink_config_derives_transactional_identity() {
    let config = KafkaSinkConfig::from_options(&sink_options()).expect("parses");
    assert_eq!(
        config.transactional_id,
        transactional_id("orders", "totals")
    );

    let mut injected = sink_options();
    injected.insert("transactional_id".into(), json!("caller-controlled"));
    let error = KafkaSinkConfig::from_options(&injected)
        .expect_err("caller-provided transactional IDs fail closed");
    assert!(error.to_string().contains("derived"), "{error}");
}

#[test]
fn transactional_ids_are_stable_and_secret_free() {
    let first = transactional_id("orders", "totals");
    let second = transactional_id("orders", "totals");
    let other = transactional_id("billing", "totals");
    assert_eq!(first, second, "stable for one identity");
    assert_ne!(first, other, "distinct per identity");
    assert!(first.starts_with("calc-flow-"), "{first}");
    assert!(
        !first.contains(':') && !first.contains('@') && !first.contains('/'),
        "the id is safe for Kafka transactional IDs: {first}"
    );
}

#[tokio::test]
async fn unreachable_broker_surfaces_as_idleness() {
    let mut options = source_options();
    options.insert("bootstrap_servers".to_string(), json!("localhost:1"));
    let config = KafkaSourceConfig::from_options(&options).expect("parses");
    let mut source =
        calc_flow_connectors::kafka::KafkaSource::new(config).expect("consumer constructs lazily");
    source
        .open(None)
        .await
        .expect("open does not require a broker");
    // The unreachable broker must surface as Idle (outage resilience),
    // never as data and never as a job-fatal poll error.
    match source.next().await.expect("poll stays healthy") {
        Some(SourceEvent::Idle) => {}
        _ => panic!("an unreachable broker reports idleness"),
    }
}

#[test]
#[ignore = "broker-backed; set CALC_FLOW_CONNECTOR_CONTAINERS=1 with a Kafka/Redpanda service"]
#[allow(
    clippy::too_many_lines,
    reason = "one gated broker flow verifies commit, recovery, and foreign-target rejection"
)]
fn kafka_roundtrip_and_transactional_exactly_once() {
    use rdkafka::admin::{NewTopic, TopicReplication};
    use rdkafka::consumer::{BaseConsumer, Consumer};

    if !containers_enabled() {
        return;
    }

    let bootstrap_servers = bootstrap();
    let run = tempfile::tempdir().expect("unique test run");
    let suffix = run.path().file_name().unwrap().to_str().unwrap();
    let topic = format!("calc-flow-kafka-recovery-{suffix}");
    let ledger_topic = format!("{topic}-ledger");
    let options = BTreeMap::from([
        (
            "bootstrap_servers".to_string(),
            json!(bootstrap_servers.clone()),
        ),
        ("topic".to_string(), json!(topic)),
        ("partitions".to_string(), json!([0])),
        ("format".to_string(), json!("json")),
    ]);
    let config = KafkaSourceConfig::from_options(&options).expect("parses");
    let sink_config = KafkaSinkConfig::from_options(&BTreeMap::from([
        ("bootstrap_servers".to_string(), json!(bootstrap_servers)),
        ("topic".to_string(), json!(topic)),
        ("ledger_topic".to_string(), json!(ledger_topic)),
        ("pipeline".to_string(), json!(topic)),
        ("output".to_string(), json!("records")),
        ("format".to_string(), json!("json")),
    ]))
    .expect("parses");

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");

    rt.block_on(async move {
        provision_topics(
            &bootstrap_servers,
            &[
                NewTopic::new(&topic, 1, TopicReplication::Fixed(1)),
                NewTopic::new(&ledger_topic, 1, TopicReplication::Fixed(1))
                    .set("cleanup.policy", "compact"),
            ],
        )
        .await;

        let batch = sample_batch();
        let mut sink =
            calc_flow_connectors::kafka::TransactionalKafkaSink::new(sink_config.clone())
                .expect("transactional producer is constructed");
        sink.open().await.expect("initializes and opens");
        sink.begin_epoch(calc_flow::Epoch::INITIAL)
            .await
            .expect("begins");
        sink.write(&batch).await.expect("writes");
        let evidence = sink
            .pre_commit(calc_flow::Epoch::INITIAL)
            .await
            .expect("pre");
        let segments = sink
            .pre_commit_segments(calc_flow::Epoch::INITIAL)
            .await
            .expect("prepared records");
        let foreign_segments = segments.clone();
        let mut foreign_evidence = evidence.clone();
        foreign_evidence.insert("topic".into(), json!("another-target"));
        sink.commit(calc_flow::Epoch::INITIAL, &evidence)
            .await
            .expect("commits");
        sink.close().await.expect("first producer closes");

        let mut recovery_sink =
            calc_flow_connectors::kafka::TransactionalKafkaSink::new(sink_config.clone())
                .expect("new producer is constructed");
        recovery_sink
            .open()
            .await
            .expect("recovery sink fences and opens");
        recovery_sink
            .recover(
                &calc_flow::SinkRecovery::from_parts(
                    calc_flow::Epoch::INITIAL,
                    false,
                    calc_flow::SinkDelivery::EpochIdempotent {
                        mechanism: "kafka-ledger".into(),
                        retention: calc_flow::RetentionClass::Unbounded,
                    },
                    evidence.clone(),
                )
                .with_segments(segments),
            )
            .await
            .expect("committed marker suppresses replay after lost ack");

        recovery_sink
            .recover(&calc_flow::SinkRecovery::from_parts(
                calc_flow::Epoch::INITIAL,
                false,
                calc_flow::SinkDelivery::EpochIdempotent {
                    mechanism: "kafka-ledger".into(),
                    retention: calc_flow::RetentionClass::Unbounded,
                },
                evidence,
            ))
            .await
            .expect("legacy manifest without a segment matches the committed ledger");
        let mut source = calc_flow_connectors::kafka::KafkaSource::new(config.clone())
            .expect("source constructs");
        source.open(None).await.expect("assigns earliest offsets");
        let mut seen = 0;
        for _ in 0..64 {
            if let Some(SourceEvent::Data { batch, cursor }) = source.next().await.expect("polls") {
                seen += batch.num_rows();
                let offsets = cursor.payload().get("offsets").expect("offset map");
                assert!(offsets.is_object(), "cursor carries partition offsets");
                if seen >= 2 {
                    break;
                }
            }
        }
        assert_eq!(seen, 2, "recovery did not duplicate committed rows");

        let next = calc_flow::Epoch::new(2).unwrap();
        recovery_sink.begin_epoch(next).await.unwrap();
        recovery_sink.write(&batch).await.unwrap();
        let prepared = recovery_sink.pre_commit(next).await.unwrap();
        let segments = recovery_sink.pre_commit_segments(next).await.unwrap();
        // Drop the producer after capturing the durable recovery inputs and
        // before any Kafka commit. The replacement fences the old transaction.
        drop(recovery_sink);
        let mut replacement =
            calc_flow_connectors::kafka::TransactionalKafkaSink::new(sink_config.clone()).unwrap();
        replacement.open().await.unwrap();
        let missing = replacement
            .recover(&calc_flow::SinkRecovery::from_parts(
                next,
                false,
                calc_flow::SinkDelivery::EpochIdempotent {
                    mechanism: "kafka-ledger".into(),
                    retention: calc_flow::RetentionClass::Unbounded,
                },
                prepared.clone(),
            ))
            .await
            .unwrap_err();
        assert!(
            missing
                .to_string()
                .contains("prepared Kafka record segment is missing")
        );
        replacement
            .recover(
                &calc_flow::SinkRecovery::from_parts(
                    next,
                    false,
                    calc_flow::SinkDelivery::EpochIdempotent {
                        mechanism: "kafka-ledger".into(),
                        retention: calc_flow::RetentionClass::Unbounded,
                    },
                    prepared,
                )
                .with_segments(segments),
            )
            .await
            .expect("replays prepared records from the uncommitted epoch");
        replacement.close().await.unwrap();

        let mut foreign_config = sink_config;
        foreign_config.topic = "another-target".into();
        let mut foreign_sink =
            calc_flow_connectors::kafka::TransactionalKafkaSink::new(foreign_config)
                .expect("foreign target producer initializes");
        foreign_sink
            .open()
            .await
            .expect("foreign target ledger opens");
        let error = foreign_sink
            .recover(
                &calc_flow::SinkRecovery::from_parts(
                    calc_flow::Epoch::INITIAL,
                    false,
                    calc_flow::SinkDelivery::EpochIdempotent {
                        mechanism: "kafka-ledger".into(),
                        retention: calc_flow::RetentionClass::Unbounded,
                    },
                    foreign_evidence,
                )
                .with_segments(foreign_segments),
            )
            .await
            .expect_err("another target cannot reuse a committed ledger marker");
        assert!(error.to_string().contains("target topic"), "{error}");
        foreign_sink.close().await.expect("foreign producer closes");

        let reader: BaseConsumer = rdkafka::ClientConfig::new()
            .set("bootstrap.servers", config.bootstrap_servers)
            .set("group.id", &topic)
            .set("enable.auto.commit", "false")
            .set("isolation.level", "read_committed")
            .create()
            .unwrap();
        let mut assignment = rdkafka::TopicPartitionList::new();
        assignment
            .add_partition_offset(&topic, 0, rdkafka::Offset::Beginning)
            .unwrap();
        reader.assign(&assignment).unwrap();
        for _ in 0..2 {
            reader
                .poll(Duration::from_secs(10))
                .expect("committed record is visible")
                .expect("reads Kafka record");
        }
        assert!(
            reader.poll(Duration::from_millis(500)).is_none(),
            "the aborted epoch and repeated recovery must not add committed records"
        );
    });
}

async fn provision_ledger(bootstrap_servers: &str, topic: &str) {
    use rdkafka::admin::{NewTopic, TopicReplication};

    let ledger =
        NewTopic::new(topic, 1, TopicReplication::Fixed(1)).set("cleanup.policy", "compact");
    provision_topics(bootstrap_servers, &[ledger]).await;
}

async fn provision_topics(bootstrap_servers: &str, topics: &[rdkafka::admin::NewTopic<'_>]) {
    use rdkafka::admin::{AdminClient, AdminOptions};
    use rdkafka::client::DefaultClientContext;

    let admin: AdminClient<DefaultClientContext> = rdkafka::config::ClientConfig::new()
        .set("bootstrap.servers", bootstrap_servers)
        .create()
        .expect("admin client");
    for result in admin
        .create_topics(topics, &AdminOptions::new())
        .await
        .expect("topic creation request")
    {
        result.expect("test topic is created");
    }
}

async fn ready_batch_producer(
    bootstrap_servers: &str,
    topic: &str,
) -> rdkafka::producer::FutureProducer {
    use rdkafka::admin::{AdminClient, AdminOptions, NewTopic, TopicReplication};
    use rdkafka::client::DefaultClientContext;
    use rdkafka::config::ClientConfig;

    let mut client = ClientConfig::new();
    client
        .set("bootstrap.servers", bootstrap_servers)
        .set("delivery.timeout.ms", "10000")
        .set("linger.ms", "100");
    let admin: AdminClient<DefaultClientContext> = client.create().unwrap();
    admin
        .create_topics(
            &[NewTopic::new(topic, 1, TopicReplication::Fixed(1))],
            &AdminOptions::new(),
        )
        .await
        .unwrap()[0]
        .as_ref()
        .unwrap();
    client.create().unwrap()
}

async fn produce_ready_records(
    producer: &rdkafka::producer::FutureProducer,
    topic: &str,
    first_offset: i64,
    payloads: &[&str],
) {
    use rdkafka::producer::FutureRecord;

    let deliveries: Vec<_> = payloads
        .iter()
        .map(|&payload| {
            let record = FutureRecord::<(), _>::to(topic)
                .partition(0)
                .payload(payload);
            producer.send_result(record).unwrap()
        })
        .collect();
    for (offset, delivery) in (first_offset..).zip(deliveries) {
        let delivery = tokio::time::timeout(Duration::from_secs(5), delivery)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(delivery.offset, offset);
    }
}

fn fixed_ready_batch_project(brokers: &str, topic: &str) -> Value {
    // Omitting the nullable field from the payload exercises fixed decoding.
    let schema = json!([
        {"name": "a", "data_type": "int64", "nullable": false},
        {"name": "flag", "data_type": "bool", "nullable": true}
    ]);
    let mut project = ready_batch_project();
    project["runtime"]["options"]["max_batch_rows"] = json!(3);
    project["sinks"][0]["delivery"] = json!("best_effort");
    project["graph"]["nodes"][0]["input_ports"][0]["schema"] = schema.clone();
    project["sources"][0]["schema"] = schema.clone();
    let options = &mut project["sources"][0]["options"];
    options["schema"] = schema;
    options["fixed_json_schema"] = json!(true);
    options["bootstrap_servers"] = json!(brokers);
    options["topic"] = json!(topic);
    options["max_batch_rows"] = json!(8);
    project
}

#[derive(Default)]
struct CapturingKafkaFactory {
    kafka: KafkaSourceFactory,
    captured: Mutex<Option<calc_flow::Result<Box<dyn StreamSource>>>>,
}

#[async_trait]
impl ConnectorSourceFactory for CapturingKafkaFactory {
    fn descriptor(&self) -> &ConnectorDescriptor {
        self.kafka.descriptor()
    }

    fn capabilities(&self, options: &JsonMap) -> calc_flow::Result<ConnectorCapabilities> {
        self.kafka.capabilities(options)
    }

    fn validate_project_source(
        &self,
        binding: &ProjectSourceBinding,
        may_coalesce: bool,
    ) -> calc_flow::Result<()> {
        self.kafka.validate_project_source(binding, may_coalesce)
    }

    async fn open(
        &self,
        options: &JsonMap,
        secrets: &dyn SecretResolver,
    ) -> calc_flow::Result<Box<dyn StreamSource>> {
        self.kafka.open(options, secrets).await
    }

    async fn open_compiled_project_source(
        &self,
        project: CompiledProjectSource<'_>,
        secrets: &dyn SecretResolver,
    ) -> calc_flow::Result<Box<dyn StreamSource>> {
        let result = self
            .kafka
            .open_compiled_project_source(project, secrets)
            .await;
        *self.captured.lock().unwrap() = Some(result);
        // Stop startup at the handoff so the test can drive Kafka's cursor directly.
        Err(CalcFlowError::Internal {
            message: "Kafka source handed off to the test".into(),
        })
    }
}

struct KafkaTestSinkFactory {
    descriptor: ConnectorDescriptor,
    batches: Option<mpsc::UnboundedSender<Batch>>,
}

struct KafkaTestSink(Option<mpsc::UnboundedSender<Batch>>);

#[async_trait]
impl ConnectorSinkFactory for KafkaTestSinkFactory {
    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.descriptor
    }

    async fn open(
        &self,
        _: &JsonMap,
        _: &dyn SecretResolver,
    ) -> calc_flow::Result<Box<dyn StreamSink>> {
        Ok(Box::new(KafkaTestSink(self.batches.clone())))
    }
}

#[async_trait]
impl StreamSink for KafkaTestSink {
    async fn open(&mut self) -> calc_flow::Result<()> {
        Ok(())
    }

    async fn write(&mut self, batch: &Batch) -> calc_flow::Result<()> {
        if let Some(batches) = &self.0 {
            batches
                .send(batch.clone())
                .expect("test observes sink output");
        }
        Ok(())
    }

    async fn close(&mut self) -> calc_flow::Result<()> {
        Ok(())
    }
}

fn kafka_project_registry(
    source: Arc<dyn ConnectorSourceFactory>,
    batches: Option<mpsc::UnboundedSender<Batch>>,
) -> ConnectorRegistry {
    let descriptor = source.descriptor().clone();
    let mut sink_descriptor = descriptor.clone();
    sink_descriptor.capabilities.transaction = TransactionSupport::None;
    let mut registry = ConnectorRegistry::new();
    registry
        .register_connector(
            descriptor,
            ConnectorFactories::both(
                source,
                Arc::new(KafkaTestSinkFactory {
                    descriptor: sink_descriptor,
                    batches,
                }),
            ),
        )
        .unwrap();
    registry
}

async fn capture_compiled_kafka_source(project: Value) -> Box<dyn StreamSource> {
    let factory = Arc::new(CapturingKafkaFactory::default());
    let registry = kafka_project_registry(factory.clone(), None);
    let plan = compile_ready_batch_project(project, &registry).unwrap();
    let error = StreamingRunner::without_checkpoints(plan, BTreeMap::new(), BTreeMap::new())
        .unwrap()
        .start()
        .await
        .expect_err("startup stops when the factory hands off the Kafka source");
    factory
        .captured
        .lock()
        .unwrap()
        .take()
        .unwrap_or_else(|| panic!("compiled Kafka source was not captured: {error}"))
        .expect("Kafka opens a compiled source")
}

async fn next_kafka_data(source: &mut dyn StreamSource) -> calc_flow::Result<(Batch, Cursor)> {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            match source.next().await? {
                Some(SourceEvent::Idle) => {}
                Some(SourceEvent::Data { batch, cursor }) => return Ok((batch, cursor)),
                other => panic!("unexpected Kafka event: {other:?}"),
            }
        }
    })
    .await
    .expect("Kafka fixture has ready records")
}

#[tokio::test]
async fn kafka_ordinary_rejects_an_expired_single_partition_cursor() {
    let cluster = rdkafka::mocking::MockCluster::new(1).unwrap();
    let topic = "ordinary-invalid-offset";
    cluster.create_topic(topic, 1, 1).unwrap();
    for policy in ["earliest", "latest"] {
        let mut options = source_options();
        options.insert(
            "bootstrap_servers".into(),
            json!(cluster.bootstrap_servers()),
        );
        options.insert("topic".into(), json!(topic));
        options.insert("partitions".into(), json!([0]));
        options.insert("auto_offset_reset".into(), json!(policy));
        let config = KafkaSourceConfig::from_options(&options).unwrap();
        let mut source = calc_flow_connectors::kafka::KafkaSource::new(config).unwrap();
        let stale = Cursor::unbound(
            1_u64.to_be_bytes().to_vec(),
            BTreeMap::from([
                ("offsets".into(), json!({"0": 50})),
                ("sequence".into(), json!(1)),
            ]),
        )
        .unwrap();
        source.open(Some(stale)).await.unwrap();
        let error = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                match source.next().await {
                    Err(error) => break error,
                    Ok(Some(SourceEvent::Idle)) => {}
                    result => panic!("unexpected delivery after a stale cursor: {result:?}"),
                }
            }
        })
        .await
        .unwrap_or_else(|_| panic!("{policy} must reject the stale restored cursor"));
        assert!(
            error.to_string().to_lowercase().contains("offset"),
            "{error}"
        );
        source.close().await.unwrap();
    }
}

#[tokio::test]
async fn kafka_ordinary_retries_an_initial_offset_lookup_timeout() {
    use rdkafka::config::ClientConfig;
    use rdkafka::mocking::MockCluster;
    use rdkafka::producer::{FutureProducer, FutureRecord};

    let cluster = MockCluster::new(1).unwrap();
    let topic = "ordinary-slow-offsets";
    cluster.create_topic(topic, 2, 1).unwrap();
    let brokers = cluster.bootstrap_servers();
    let producer: FutureProducer = ClientConfig::new()
        .set("bootstrap.servers", &brokers)
        .create()
        .unwrap();
    producer
        .send(
            FutureRecord::<(), _>::to(topic)
                .partition(0)
                .payload(r#"{"a":10}"#),
            Duration::from_secs(5),
        )
        .await
        .unwrap();

    cluster
        .broker_round_trip_time(1, Duration::from_secs(6))
        .unwrap();
    let mut project = fixed_ready_batch_project(&brokers, topic);
    let options = &mut project["sources"][0]["options"];
    options["partitions"] = json!([0, 1]);
    options["max_messages_per_batch"] = json!(1);
    let mut source = capture_compiled_kafka_source(project).await;
    source.open(None).await.unwrap();

    let delayed = tokio::time::Instant::now() + Duration::from_millis(5_750);
    while tokio::time::Instant::now() < delayed {
        assert!(matches!(source.next().await, Ok(Some(SourceEvent::Idle))));
    }
    cluster.broker_round_trip_time(1, Duration::ZERO).unwrap();
    let (_, cursor) = next_kafka_data(source.as_mut()).await.unwrap();
    assert_eq!(cursor.payload()["offsets"], json!({"0": 1, "1": 0}));
    source.close().await.unwrap();
}

#[tokio::test]
async fn kafka_ordinary_preserves_idle_assigned_partition() {
    use rdkafka::config::ClientConfig;
    use rdkafka::mocking::MockCluster;
    use rdkafka::producer::{FutureProducer, FutureRecord};

    let cluster = MockCluster::new(1).unwrap();
    let topic = "multi-ordinary";
    cluster.create_topic(topic, 2, 1).unwrap();
    let brokers = cluster.bootstrap_servers();
    let producer: FutureProducer = ClientConfig::new()
        .set("bootstrap.servers", &brokers)
        .set("delivery.timeout.ms", "5000")
        .create()
        .unwrap();
    let produce = |partition, payload| {
        producer.send(
            FutureRecord::<(), _>::to(topic)
                .partition(partition)
                .payload(payload),
            Duration::from_secs(5),
        )
    };
    let mut project = fixed_ready_batch_project(&brokers, topic);
    let options = &mut project["sources"][0]["options"];
    options["partitions"] = json!([0, 1]);
    options["max_messages_per_batch"] = json!(1);

    let mut source = capture_compiled_kafka_source(project.clone()).await;
    source.open(None).await.unwrap();
    produce(0, r#"{"a":10}"#).await.unwrap();
    let (batch, cut) = next_kafka_data(source.as_mut()).await.unwrap();
    assert_eq!(batch.metadata().attributes()["partition"], 0);
    assert_eq!(batch.metadata().attributes()["offset"], 0);
    assert_eq!(cut.payload()["offsets"], json!({"0": 1, "1": 0}));
    source.close().await.unwrap();
    drop(source);

    produce(1, r#"{"a":20}"#).await.unwrap();
    let mut restored = capture_compiled_kafka_source(project).await;
    restored.open(Some(cut)).await.unwrap();
    let (batch, cursor) = next_kafka_data(restored.as_mut()).await.unwrap();
    assert_eq!(batch.metadata().attributes()["partition"], 1);
    assert_eq!(batch.metadata().attributes()["offset"], 0);
    assert_eq!(cursor.payload()["offsets"], json!({"0": 1, "1": 1}));
    assert_eq!(cursor.payload()["sequence"], 2);
    restored.close().await.unwrap();
}

#[tokio::test]
async fn kafka_ready_batch_restores_idle_partition_after_cancelled_poll() {
    use rdkafka::config::ClientConfig;
    use rdkafka::mocking::MockCluster;
    use rdkafka::producer::{FutureProducer, FutureRecord};

    let cluster = MockCluster::new(1).unwrap();
    let topic = "multi-ready";
    cluster.create_topic(topic, 2, 1).unwrap();
    let brokers = cluster.bootstrap_servers();
    let producer: FutureProducer = ClientConfig::new()
        .set("bootstrap.servers", &brokers)
        .create()
        .unwrap();
    let produce = |partition, payload| {
        producer.send(
            FutureRecord::<(), _>::to(topic)
                .partition(partition)
                .payload(payload),
            Duration::from_secs(5),
        )
    };
    let mut project = fixed_ready_batch_project(&brokers, topic);
    project["sources"][0]["options"]["partitions"] = json!([0, 1]);
    let mut source = capture_compiled_kafka_source(project.clone()).await;
    source.open(None).await.unwrap();
    produce(0, r#"{"a":10}"#).await.unwrap();
    let (_, cut) = next_kafka_data(source.as_mut()).await.unwrap();
    assert_eq!(cut.payload()["offsets"], json!({"0": 1, "1": 0}));
    assert!(
        tokio::time::timeout(Duration::from_millis(20), source.next())
            .await
            .is_err()
    );
    drop(source);

    produce(1, r#"{"a":20}"#).await.unwrap();
    let mut source = capture_compiled_kafka_source(project).await;
    source.open(Some(cut)).await.unwrap();
    let (batch, cursor) = next_kafka_data(source.as_mut()).await.unwrap();
    assert_eq!(
        batch.metadata().attributes()["messages"],
        json!([[1, 0, 1]])
    );
    assert_eq!(cursor.payload()["offsets"], json!({"0": 1, "1": 1}));
    assert_eq!(cursor.payload()["sequence"], 2);
    produce(0, "private poison payload").await.unwrap();
    for _ in 0..2 {
        let error = next_kafka_data(source.as_mut())
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("partition 0 offset 1"), "{error}");
        assert!(!error.contains("private poison payload"), "{error}");
        source.open(Some(cursor.clone())).await.unwrap();
    }

    let outside_log = Cursor::unbound(
        2_u64.to_be_bytes().to_vec(),
        BTreeMap::from([
            ("offsets".into(), json!({"0": 1, "1": 9999})),
            ("sequence".into(), json!(2)),
        ]),
    )
    .unwrap();
    let error = source
        .open(Some(outside_log))
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("partition 1 offset 9999"), "{error}");
}

#[tokio::test]
#[ignore = "broker-backed; set CALC_FLOW_CONNECTOR_CONTAINERS=1 with a Kafka/Redpanda service"]
async fn kafka_ready_batch_replays_after_cap_and_poison() {
    if !containers_enabled() {
        return;
    }
    let topic = tempfile::Builder::new()
        .prefix("calc-flow-kafka-ready-")
        .tempdir()
        .unwrap();
    let topic_name = topic.path().file_name().unwrap().to_str().unwrap();
    let brokers = bootstrap();
    let producer = ready_batch_producer(&brokers, topic_name).await;
    assert_ready_batch_replay(&producer, &brokers, topic_name).await;
}

#[tokio::test]
async fn kafka_mock_ready_batch_replays_after_row_and_byte_caps() {
    let (_cluster, brokers, producer) = mock_ready_batch_producer("ready-bounds");
    assert_ready_batch_replay(&producer, &brokers, "ready-bounds").await;
}

async fn assert_ready_batch_replay(
    producer: &rdkafka::producer::FutureProducer,
    brokers: &str,
    topic_name: &str,
) {
    produce_ready_records(
        producer,
        topic_name,
        0,
        &[
            "{\"a\":0}\n{\"a\":1}",
            "{\"a\":2}\n{\"a\":3}",
            r#"{"a":4}"#,
            "private poison payload",
            r#"{"a":5}"#,
        ],
    )
    .await;
    let mut project = fixed_ready_batch_project(brokers, topic_name);
    let binding: ProjectSourceBinding =
        serde_json::from_value(project["sources"][0].clone()).unwrap();
    assert_ordinary_metadata(&KafkaSourceFactory::new(), &binding, topic_name).await;

    let mut source = capture_compiled_kafka_source(project.clone()).await;
    source.open(None).await.unwrap();
    let (batch, cut) = next_kafka_data(source.as_mut()).await.unwrap();
    assert_eq!(
        batch.metadata().attributes()["messages"],
        json!([[0, 0, 2]])
    );
    assert_eq!(batch.num_rows(), 2);
    assert_eq!(cut.payload()["offsets"], json!({"0": 1}));
    let byte_limit = batch.estimated_bytes().unwrap();

    let (group, group_cursor) = next_kafka_data(source.as_mut()).await.unwrap();
    assert_eq!(group.num_rows(), 3);
    assert_eq!(
        group.metadata().attributes()["messages"],
        json!([[0, 1, 2], [0, 2, 1]])
    );
    assert_eq!(group_cursor.payload()["offsets"], json!({"0": 3}));
    assert!(group.estimated_bytes().unwrap() > byte_limit);
    drop(source);

    // Loosen the row bound and replay the same records with a byte budget
    // that fits each record but splits the previously observed group.
    project["runtime"]["options"]["max_batch_rows"] = json!(8);
    project["runtime"]["options"]["max_batch_bytes"] = json!(byte_limit);
    let mut source = capture_compiled_kafka_source(project).await;
    source.open(Some(cut)).await.unwrap();
    let (first, first_cursor) = next_kafka_data(source.as_mut()).await.unwrap();
    assert_eq!(
        first.metadata().attributes()["messages"],
        json!([[0, 1, 2]])
    );
    assert_eq!(first.num_rows(), 2);
    assert!(first.estimated_bytes().unwrap() <= byte_limit);
    assert_eq!(first_cursor.payload()["offsets"], json!({"0": 2}));
    let (second, cursor) = next_kafka_data(source.as_mut()).await.unwrap();
    assert_eq!(
        second.metadata().attributes()["messages"],
        json!([[0, 2, 1]])
    );
    assert_eq!(second.num_rows(), 1);
    assert!(second.estimated_bytes().unwrap() <= byte_limit);
    assert_eq!(cursor, group_cursor);
    for _ in 0..2 {
        assert_ready_batch_poison(source.as_mut()).await;
    }
    source.open(Some(cursor)).await.unwrap();
    assert_ready_batch_poison(source.as_mut()).await;

    let outside_log = Cursor::unbound(
        3_u64.to_be_bytes().to_vec(),
        BTreeMap::from([
            ("offsets".into(), json!({"0": 9999})),
            ("sequence".into(), json!(3)),
        ]),
    )
    .unwrap();
    source.open(Some(outside_log)).await.unwrap();
    let error = next_kafka_data(source.as_mut())
        .await
        .unwrap_err()
        .to_string();
    assert!(error.to_lowercase().contains("offset"), "{error}");
}

async fn start_checkpointed_kafka_project(
    project: &Value,
    root: &Path,
    batches: mpsc::UnboundedSender<Batch>,
) -> StreamingJob {
    let registry = kafka_project_registry(Arc::new(KafkaSourceFactory::new()), Some(batches));
    let plan = compile_ready_batch_project(project.clone(), &registry).unwrap();
    StreamingRunner::new(
        plan,
        BTreeMap::new(),
        BTreeMap::new(),
        ManagedCheckpointRuntime::new(root).unwrap(),
    )
    .unwrap()
    .with_runtime_config(StreamRuntimeConfig {
        checkpoint_interval: Duration::from_hours(1),
        ..StreamRuntimeConfig::default()
    })
    .unwrap()
    .start()
    .await
    .unwrap()
}

async fn assert_sink_rows(batches: &mut mpsc::UnboundedReceiver<Batch>, expected: &[i64]) {
    use arrow::array::Int64Array;

    let mut rows = Vec::new();
    while rows.len() < expected.len() {
        let batch = batches
            .recv()
            .await
            .expect("runner delivers the expected rows");
        for record in batch.table_payload().unwrap().batches() {
            let column = record
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            rows.extend_from_slice(column.values());
        }
    }
    assert_eq!(rows, expected);
}

async fn assert_checkpoint_cursor(root: &Path, epoch: calc_flow::Epoch, next_offset: i64) {
    let path = root
        .join("manifests/lineage/manifests")
        .join(format!("epoch-{}.json", epoch.as_u64()));
    let manifest: Value = serde_json::from_slice(&tokio::fs::read(path).await.unwrap()).unwrap();
    let cursor = &manifest["sources"]["input"]["cursor"]["payload"];
    assert_eq!(cursor["offsets"], json!({"0": next_offset}));
    assert_eq!(cursor["sequence"], json!(next_offset));
}

#[tokio::test]
#[ignore = "broker-backed; set CALC_FLOW_CONNECTOR_CONTAINERS=1 with a Kafka/Redpanda service"]
async fn kafka_ready_batch_fixed_schema_restores_runner_checkpoint() {
    if !containers_enabled() {
        return;
    }
    let root = tempfile::Builder::new()
        .prefix("calc-flow-kafka-checkpoint-")
        .tempdir()
        .unwrap();
    let topic = root.path().file_name().unwrap().to_str().unwrap();
    let brokers = bootstrap();
    let producer = ready_batch_producer(&brokers, topic).await;
    assert_ready_batch_checkpoint(&producer, &brokers, topic, root.path()).await;
}

fn mock_ready_batch_producer(
    topic: &str,
) -> (
    rdkafka::mocking::MockCluster<'static, rdkafka::producer::DefaultProducerContext>,
    String,
    rdkafka::producer::FutureProducer,
) {
    let cluster = rdkafka::mocking::MockCluster::new(1).unwrap();
    cluster.create_topic(topic, 1, 1).unwrap();
    let brokers = cluster.bootstrap_servers();
    let producer = rdkafka::config::ClientConfig::new()
        .set("bootstrap.servers", &brokers)
        .set("linger.ms", "100")
        .create()
        .unwrap();
    (cluster, brokers, producer)
}

#[tokio::test]
async fn kafka_fixed_json_builds_one_record_batch_per_ready_group() {
    use arrow::array::{BooleanArray, Int64Array};

    let topic = "scalar-ready";
    let (_cluster, brokers, producer) = mock_ready_batch_producer(topic);
    let mut project = fixed_ready_batch_project(&brokers, topic);
    project["runtime"]["options"]["max_batch_rows"] = json!(8);
    project["sources"][0]["options"]["max_messages_per_batch"] = json!(2);
    produce_ready_records(
        &producer,
        topic,
        0,
        &["{\"a\":0}\n{\"a\":1}", r#"{"a":2,"flag":true}"#],
    )
    .await;

    let mut source = capture_compiled_kafka_source(project).await;
    source.open(None).await.unwrap();
    let (batch, cursor) = next_kafka_data(source.as_mut()).await.unwrap();
    assert_eq!(
        batch.metadata().attributes()["messages"],
        json!([[0, 0, 2], [0, 1, 1]])
    );
    let batches = batch.table_payload().unwrap().batches();
    assert_eq!(batches.len(), 1);
    let integers = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let flags = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap();
    assert_eq!(integers.values().as_ref(), [0, 1, 2]);
    assert_eq!(flags.iter().collect::<Vec<_>>(), [None, None, Some(true)]);
    assert_eq!(cursor.payload()["offsets"], json!({"0": 2}));
    assert_eq!(cursor.payload()["sequence"], 2);
}

#[tokio::test]
async fn kafka_fixed_json_emits_only_the_prefix_before_an_invalid_message() {
    for (topic, poison) in [
        ("invalid-syntax", r#"{"a":4,"flag":false,}"#),
        ("invalid-column", "{\"a\":4}\n{\"a\":5,\"flag\":\"bad\"}"),
        ("empty-message", ""),
    ] {
        let (_cluster, brokers, producer) = mock_ready_batch_producer(topic);
        let project = fixed_ready_batch_project(&brokers, topic);
        produce_ready_records(&producer, topic, 0, &[r#"{"a":3}"#, poison, r#"{"a":6}"#]).await;

        let mut source = capture_compiled_kafka_source(project).await;
        source.open(None).await.unwrap();
        let (prefix, cursor) = next_kafka_data(source.as_mut()).await.unwrap();
        assert_eq!(prefix.num_rows(), 1);
        assert_eq!(
            prefix.metadata().attributes()["messages"],
            json!([[0, 0, 1]])
        );
        assert_eq!(cursor.payload()["offsets"], json!({"0": 1}));
        assert_eq!(cursor.payload()["sequence"], 1);
        for _ in 0..2 {
            let error = next_kafka_data(source.as_mut())
                .await
                .unwrap_err()
                .to_string();
            assert!(error.contains("partition 0 offset 1"), "{error}");
            source.open(Some(cursor.clone())).await.unwrap();
        }
    }
}

#[tokio::test]
async fn kafka_mock_ready_batch_fixed_schema_restores_runner_checkpoint() {
    let topic = "ready-checkpoint";
    let (_cluster, brokers, producer) = mock_ready_batch_producer(topic);
    let root = tempfile::tempdir().unwrap();
    assert_ready_batch_checkpoint(&producer, &brokers, topic, root.path()).await;
}

async fn assert_ready_batch_checkpoint(
    producer: &rdkafka::producer::FutureProducer,
    brokers: &str,
    topic: &str,
    root: &Path,
) {
    tokio::time::timeout(Duration::from_secs(30), async {
        let mut project = fixed_ready_batch_project(brokers, topic);
        project["runtime"]["options"]["max_batch_rows"] = json!(8);
        let (send, mut batches) = mpsc::unbounded_channel();

        produce_ready_records(
            producer,
            topic,
            0,
            &["{\"a\":0}\n{\"a\":1}", "{\"a\":2}\n{\"a\":3}"],
        )
        .await;
        let first = start_checkpointed_kafka_project(&project, root, send.clone()).await;
        assert_sink_rows(&mut batches, &[0, 1, 2, 3]).await;
        let epoch = first.trigger_checkpoint().await.unwrap();
        let outcome = first.cancel().await;
        assert_eq!(outcome.state, JobState::Cancelled);
        assert!(outcome.errors.is_empty(), "{outcome:?}");
        assert_eq!(outcome.completed_epoch, Some(epoch));
        assert_checkpoint_cursor(root, epoch, 2).await;

        produce_ready_records(producer, topic, 2, &[r#"{"a":4}"#, "{\"a\":5}\n{\"a\":6}"]).await;
        let restored = start_checkpointed_kafka_project(&project, root, send).await;
        assert_eq!(
            restored.status().checkpoint.last_completed_epoch,
            Some(epoch)
        );
        assert_sink_rows(&mut batches, &[4, 5, 6]).await;
        let resumed_epoch = restored.trigger_checkpoint().await.unwrap();
        assert!(resumed_epoch > epoch);
        assert_checkpoint_cursor(root, resumed_epoch, 4).await;

        produce_ready_records(
            producer,
            topic,
            4,
            &["private poison payload", r#"{"a":7}"#],
        )
        .await;
        let outcome = restored.wait().await;
        assert_eq!(outcome.state, JobState::Failed);
        assert!(!outcome.errors.is_empty());
        assert_eq!(outcome.completed_epoch, Some(resumed_epoch));
        assert_checkpoint_cursor(root, resumed_epoch, 4).await;
        assert!(batches.try_recv().is_err(), "no rows cross the bad record");
    })
    .await
    .expect("Kafka checkpoint scenario must settle");
}

async fn assert_ordinary_metadata(
    factory: &KafkaSourceFactory,
    binding: &ProjectSourceBinding,
    topic: &str,
) {
    let mut options = binding.options.clone();
    options.remove("max_messages_per_batch");
    let mut source = factory
        .open(&options, &EnvironmentSecretResolver)
        .await
        .unwrap();
    source.open(None).await.unwrap();
    let (batch, cursor) = next_kafka_data(source.as_mut()).await.unwrap();
    assert_eq!(batch.num_rows(), 2);
    assert_eq!(
        batch.metadata().attributes(),
        &BTreeMap::from([
            ("topic".into(), json!(topic)),
            ("partition".into(), json!(0)),
            ("offset".into(), json!(0)),
        ])
    );
    assert_eq!(cursor.payload()["offsets"], json!({"0": 1}));
}

async fn assert_ready_batch_poison(source: &mut dyn StreamSource) {
    let error = next_kafka_data(source).await.unwrap_err().to_string();
    assert!(error.contains("partition 0 offset 3"), "{error}");
    assert!(!error.contains("private poison payload"), "{error}");
}

fn sample_batch() -> Batch {
    use datafusion::arrow::array::Int64Array;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use std::sync::Arc as StdArc;
    let schema = StdArc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
    let array = Int64Array::from(vec![1, 2]);
    let record = RecordBatch::try_new(schema, vec![StdArc::new(array)]).expect("record batch");
    Batch::table(
        vec![record],
        calc_flow::BatchMetadata::new("test", 1, BTreeMap::new()).unwrap(),
    )
    .unwrap()
}

#[tokio::test]
async fn offline_source_reports_idle_and_replays_cursors() {
    let mut options = source_options();
    options.insert("bootstrap_servers".to_string(), json!("127.0.0.1:1"));
    let config = KafkaSourceConfig::from_options(&options).expect("parses");
    let mut source =
        calc_flow_connectors::kafka::KafkaSource::new(config).expect("offline construction");

    // A broker-less poll must surface Idle, not an error and not data.
    for _ in 0..3 {
        match source.next().await.expect("poll stays healthy") {
            Some(SourceEvent::Idle) => {}
            Some(SourceEvent::Data { .. }) => panic!("no broker can deliver data"),
            Some(SourceEvent::Watermark(_)) => panic!("kafka never emits watermarks"),
            None => panic!("a kafka source never ends"),
        }
    }

    // Cursor replay re-assigns partitions at the carried offsets without
    // contacting a broker.
    let offsets: serde_json::Map<String, Value> = [
        ("0".to_string(), Value::from(7_i64)),
        ("1".to_string(), Value::from(3_i64)),
        ("2".to_string(), Value::from(9_i64)),
    ]
    .into_iter()
    .collect();
    let cursor = Cursor::unbound(
        7_u64.to_be_bytes().to_vec(),
        BTreeMap::from([
            ("offsets".to_string(), Value::Object(offsets)),
            ("sequence".to_string(), Value::from(7_u64)),
        ]),
    )
    .expect("cursor");
    source.open(Some(cursor)).await.expect("replay assignment");

    let malformed = Cursor::unbound(
        8_u64.to_be_bytes().to_vec(),
        BTreeMap::from([
            ("offsets".to_string(), json!({"0": 8, "1": 4})),
            ("sequence".to_string(), Value::from(8_u64)),
        ]),
    )
    .expect("cursor shape");
    let error = source
        .open(Some(malformed))
        .await
        .expect_err("partial partition cursors fail closed");
    assert!(error.to_string().contains("partition set"), "{error}");
    source.close().await.expect("closes");
}

#[test]
fn ordinary_sink_constructs_offline() {
    let config = KafkaSinkConfig::from_options(&sink_options()).expect("parses");
    let mut options = sink_options();
    options.insert("format".to_string(), json!("csv"));
    let csv_config = KafkaSinkConfig::from_options(&options).expect("csv parses");
    assert!(matches!(csv_config.format, KafkaFormat::Csv));

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    rt.block_on(async move {
        let mut sink = calc_flow_connectors::kafka::OrdinaryKafkaSink::new(config)
            .expect("idempotent producer constructs offline");
        sink.open().await.expect("opens");
    });
}

#[test]
fn malformed_options_fail_closed() {
    let mut bad_partitions = source_options();
    bad_partitions.insert("partitions".to_string(), json!(["a"]));
    let error = KafkaSourceConfig::from_options(&bad_partitions).expect_err("string entries");
    assert!(error.to_string().contains("partitions"), "{error}");

    let mut non_array = source_options();
    non_array.insert("partitions".to_string(), json!(3));
    let error = KafkaSourceConfig::from_options(&non_array).expect_err("non-array partitions");
    assert!(error.to_string().contains("partitions"), "{error}");

    let mut bad_schema = source_options();
    bad_schema.insert("schema".to_string(), json!("nope"));
    let error = KafkaSourceConfig::from_options(&bad_schema).expect_err("schema shape");
    assert!(error.to_string().contains("schema"), "{error}");

    let mut bad_bound = source_options();
    bad_bound.insert("max_batch_rows".to_string(), json!("many"));
    let error = KafkaSourceConfig::from_options(&bad_bound).expect_err("bound type");
    assert!(error.to_string().contains("max_batch_rows"), "{error}");

    let mut missing_servers = sink_options();
    missing_servers.remove("bootstrap_servers");
    let error = KafkaSinkConfig::from_options(&missing_servers).expect_err("servers required");
    assert!(error.to_string().contains("bootstrap_servers"), "{error}");
}

#[tokio::test]
async fn factories_register_and_resolve_offline() {
    use calc_flow_connectors::register_kafka_connectors;

    let mut registry = ConnectorRegistry::new();
    register_kafka_connectors(&mut registry).expect("registers");
    let snapshot = registry.snapshot();
    let identity = calc_flow::ConnectorIdentity::new(
        "calc-flow-connectors",
        "kafka",
        calc_flow_connectors::KAFKA_CONNECTOR_VERSION,
    )
    .expect("identity");
    let source = snapshot.resolve_source(&identity).expect("source resolves");
    let sink = snapshot.resolve_sink(&identity).expect("sink resolves");
    assert!(!source.descriptor().capabilities.snapshot);
    assert_eq!(
        sink.descriptor().capabilities.transaction,
        TransactionSupport::LedgerIdempotent
    );
    let protobuf = calc_flow::FormatIdentity::new("protobuf", "1").expect("protobuf identity");
    assert!(
        snapshot.format_identities().contains(&protobuf),
        "the protobuf codec registers globally"
    );
    assert!(
        source.descriptor().formats.contains(&protobuf),
        "the kafka descriptor advertises protobuf"
    );
    let custom = calc_flow::FormatIdentity::new("custom", "1").expect("custom identity");
    assert!(
        source.descriptor().formats.contains(&custom),
        "the kafka descriptor advertises custom decoders"
    );

    // Duplicate registration conflicts atomically.
    let error = register_kafka_connectors(&mut registry).expect_err("slot occupied");
    assert!(matches!(error, CalcFlowError::Conflict { .. }), "{error}");

    // The source factory validates options without a broker.
    let outcome = source
        .open(
            &BTreeMap::from([("format".to_string(), json!("avro"))]),
            &NoSecrets,
        )
        .await;
    assert!(outcome.is_err(), "unknown formats are rejected offline");

    // The ordinary sink factory constructs its producer offline.
    let options = BTreeMap::from([
        ("bootstrap_servers".to_string(), json!(bootstrap())),
        ("topic".to_string(), json!("calc-flow-it")),
        (
            "ledger_topic".to_string(),
            json!("calc-flow-offline-ledger"),
        ),
        ("pipeline".to_string(), json!("offline")),
        ("output".to_string(), json!("records")),
        ("format".to_string(), json!("json")),
    ]);
    let sink_result = sink.open(&options, &NoSecrets).await;
    assert!(sink_result.is_ok(), "ordinary producer constructs offline");
}

struct NoSecrets;

impl SecretResolver for NoSecrets {
    fn has_reference(&self, _reference: &calc_flow::SecretReference) -> Option<bool> {
        Some(false)
    }

    fn resolve(
        &self,
        reference: &calc_flow::SecretReference,
    ) -> calc_flow::Result<calc_flow::SecretHandle> {
        Err(CalcFlowError::NotFound {
            resource: "secret".into(),
            key: reference.key.clone(),
        })
    }
}

#[test]
fn transactional_sink_recovery_validates_identity_evidence() {
    use calc_flow_connectors::kafka::validate_recovery_evidence;

    let matching = BTreeMap::from([("transactional_id".to_string(), json!("calc-flow-test"))]);
    validate_recovery_evidence("calc-flow-test", &matching)
        .expect("matching identity evidence recovers");

    let mismatch = BTreeMap::from([("transactional_id".to_string(), json!("other-owner"))]);
    let error = validate_recovery_evidence("calc-flow-test", &mismatch)
        .expect_err("a foreign transactional ID fails closed");
    assert!(error.to_string().contains("other-owner"), "{error}");

    let missing = BTreeMap::new();
    let error = validate_recovery_evidence("calc-flow-test", &missing)
        .expect_err("missing identity evidence fails closed");
    assert!(error.to_string().contains("transactional ID"), "{error}");
}

#[tokio::test]
#[ignore = "requires a real Kafka broker and CALC_FLOW_CONNECTOR_CONTAINERS=1"]
async fn kafka_epoch_distinguishes_staging_bounds_from_broker_ack_errors() {
    use arrow::array::Int64Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use calc_flow::Epoch;
    use calc_flow_connectors::kafka::TransactionalKafkaSink;
    use rdkafka::admin::{AdminClient, AdminOptions, NewTopic, TopicReplication};
    use rdkafka::client::DefaultClientContext;

    if !containers_enabled() {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let name = root.path().file_name().unwrap().to_str().unwrap();
    let topic = format!("bounds-{name}");
    let ledger = format!("bounds-ledger-{name}");
    let limited = format!("bounds-ack-{name}");
    provision_ledger(&bootstrap(), &ledger).await;
    let admin: AdminClient<DefaultClientContext> = rdkafka::ClientConfig::new()
        .set("bootstrap.servers", bootstrap())
        .create()
        .unwrap();
    for result in admin
        .create_topics(
            &[
                NewTopic::new(&topic, 1, TopicReplication::Fixed(1)),
                NewTopic::new(&limited, 1, TopicReplication::Fixed(1))
                    .set("max.message.bytes", "1024"),
            ],
            &AdminOptions::new(),
        )
        .await
        .unwrap()
    {
        result.unwrap();
    }
    let batch = Batch::table(
        vec![
            RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)])),
                vec![Arc::new(Int64Array::from(vec![123_456_789; 1024]))],
            )
            .unwrap(),
        ],
        calc_flow::BatchMetadata::default(),
    )
    .unwrap();

    for (case, config_topic) in [("row", &topic), ("byte", &topic), ("ACK", &limited)] {
        let mut options = sink_options();
        options.insert("bootstrap_servers".into(), json!(bootstrap()));
        options.insert("topic".into(), json!(config_topic));
        options.insert("ledger_topic".into(), json!(ledger));
        options.insert("pipeline".into(), json!(format!("bounds-{case}-{name}")));
        if case == "byte" {
            options.insert("max_epoch_bytes".into(), json!(1024));
        }
        let mut sink =
            TransactionalKafkaSink::new(KafkaSinkConfig::from_options(&options).unwrap()).unwrap();
        sink.open().await.unwrap();
        sink.begin_epoch(Epoch::INITIAL).await.unwrap();
        let error = observe_epoch_failure(case, &mut sink, &batch).await;
        println!("{case}: {error}");
        let expected = match case {
            "row" => "epoch row limit exceeded: 1000448 > 1000000",
            "byte" => "epoch byte limit exceeded",
            _ => "Kafka delivery ACK failed",
        };
        assert!(error.to_string().contains(expected), "{error}");
        sink.abort(Epoch::INITIAL, None).await.unwrap();
    }
}

async fn observe_epoch_failure(
    case: &str,
    sink: &mut calc_flow_connectors::kafka::TransactionalKafkaSink,
    batch: &Batch,
) -> CalcFlowError {
    use calc_flow::Epoch;

    match case {
        "row" => {
            for _ in 0..(1_000_000 / 1024) {
                sink.write(batch).await.unwrap();
            }
            sink.write(batch).await.unwrap_err()
        }
        "byte" => sink.write(batch).await.unwrap_err(),
        _ => {
            sink.write(batch)
                .await
                .expect("native queue accepted the record");
            let error = sink.pre_commit(Epoch::INITIAL).await.unwrap_err();
            assert_eq!(
                error.to_string(),
                sink.pre_commit(Epoch::INITIAL)
                    .await
                    .unwrap_err()
                    .to_string()
            );
            error
        }
    }
}

#[path = "kafka_connector/avro_source_tests.rs"]
mod avro_source_tests;
