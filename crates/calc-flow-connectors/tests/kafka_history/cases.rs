//! Finite Kafka connector entry-point and live snapshot checks.

use calc_flow::{
    BatchConnectorPlan, ConnectorRegistry, ProjectSpec, ProviderRegistry, UdfRegistry,
    compile_batch_connector_project,
};
use calc_flow_connectors::{register_format_codecs, register_kafka_connectors};
use serde_json::{Value, json};

fn project(bootstrap: &str, topic: &str, starts: &Value) -> Value {
    let schema = json!([
        {"name": "id", "data_type": "int64", "nullable": false},
        {"name": "label", "data_type": "string", "nullable": false}
    ]);
    json!({
        "format_version": 3,
        "id": "kafka-history",
        "name": "kafka-history",
        "runtime": {"mode": "batch", "options": {}},
        "graph": {
            "name": "kafka-history",
            "nodes": [{
                "id": "project",
                "operator": {"kind": "expression", "select": ["id"]},
                "input_ports": [{"name": "input", "kind": "table", "schema": schema}],
                "output_ports": [{"name": "output", "kind": "table", "schema": [
                    {"name": "id", "data_type": "int64", "nullable": false}
                ]}],
            }],
        },
        "sources": [{
            "binding": "input",
            "connector": {"provider": "calc-flow-connectors", "name": "kafka", "version": "2.0.0"},
            "format": {"name": "json", "version": "1"},
            "schema": schema,
            "options": {"bootstrap_servers": bootstrap, "topic": topic, "start_offsets": starts}
        }],
    })
}

fn registry() -> ConnectorRegistry {
    let mut registry = ConnectorRegistry::new();
    register_format_codecs(&mut registry).unwrap();
    register_kafka_connectors(&mut registry).unwrap();
    registry
}

fn compile(document: Value) -> calc_flow::Result<BatchConnectorPlan> {
    let document: ProjectSpec = serde_json::from_value(document).unwrap();
    compile_batch_connector_project(
        &document,
        &ProviderRegistry::default(),
        &UdfRegistry::new().snapshot(),
        &registry().snapshot(),
    )
}

#[test]
fn finite_kafka_project_validates_explicit_offsets_without_a_broker() {
    compile(project("127.0.0.1:1", "unopened", &json!({"2": 5, "0": 0}))).unwrap();
    for starts in [
        json!({}),
        json!({"0": -1}),
        json!({"-1": 0}),
        json!({"00": 0}),
    ] {
        let error = compile(project("127.0.0.1:1", "unopened", &starts)).unwrap_err();
        assert!(error.to_string().contains("start_offsets"), "{error}");
    }
}

mod live {
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use arrow::array::Int64Array;
    use arrow::record_batch::RecordBatch;
    use calc_flow::{
        ConnectorIdentity, EnvironmentSecretResolver, ExecutionOptions, OpenedFiniteSource,
    };
    use datafusion::prelude::SessionContext;
    use rdkafka::admin::{AdminClient, AdminOptions, NewTopic, TopicReplication};
    use rdkafka::client::DefaultClientContext;
    use rdkafka::consumer::{BaseConsumer, Consumer};
    use rdkafka::producer::{FutureProducer, FutureRecord, Producer};
    use rdkafka::{ClientConfig, Offset, TopicPartitionList};

    use super::*;

    const LIMIT: Duration = Duration::from_secs(10);

    struct Fixture {
        bootstrap: String,
        topic: String,
        admin: AdminClient<DefaultClientContext>,
        producer: FutureProducer,
    }

    impl Fixture {
        async fn create(cleanup: &str) -> Self {
            let bootstrap = crate::bootstrap();
            let mut config = ClientConfig::new();
            config.set("bootstrap.servers", &bootstrap);
            let suffix = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let topic = format!("calc-flow-history-{suffix}");
            let admin: AdminClient<DefaultClientContext> = config.create().unwrap();
            let declaration =
                NewTopic::new(&topic, 2, TopicReplication::Fixed(1)).set("cleanup.policy", cleanup);
            admin
                .create_topics(
                    [&declaration],
                    &AdminOptions::new().request_timeout(Some(LIMIT)),
                )
                .await
                .unwrap()
                .into_iter()
                .next()
                .unwrap()
                .unwrap();
            let producer = config.create().unwrap();
            Self {
                bootstrap,
                topic,
                admin,
                producer,
            }
        }

        fn document(&self, starts: &Value) -> Value {
            project(&self.bootstrap, &self.topic, starts)
        }

        fn transactional_producer(&self) -> FutureProducer {
            let producer: FutureProducer = ClientConfig::new()
                .set("bootstrap.servers", &self.bootstrap)
                .set("transactional.id", format!("{}-open", self.topic))
                .create()
                .unwrap();
            producer.init_transactions(LIMIT).unwrap();
            producer
        }

        fn watermark(&self, isolation: &str, partition: i32) -> (i64, i64) {
            let consumer: BaseConsumer = ClientConfig::new()
                .set("bootstrap.servers", &self.bootstrap)
                .set("isolation.level", isolation)
                .create()
                .unwrap();
            consumer
                .fetch_watermarks(&self.topic, partition, LIMIT)
                .unwrap()
        }

        async fn wait_for_stable_cut(&self, partition: i32, expected: (i64, i64)) {
            let deadline = tokio::time::Instant::now() + LIMIT;
            loop {
                let actual = self.watermark("read_committed", partition);
                if actual == expected {
                    return;
                }
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "expected stable cut {expected:?}, got {actual:?}"
                );
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        }

        async fn send(
            &self,
            producer: &FutureProducer,
            partition: i32,
            expected_offset: i64,
            payload: &str,
        ) {
            let delivered = producer
                .send(
                    FutureRecord::<(), str>::to(&self.topic)
                        .partition(partition)
                        .payload(payload),
                    LIMIT,
                )
                .await
                .unwrap();
            assert_eq!(delivered.offset, expected_offset);
        }

        async fn expire(&self, cutoff: i64) {
            let mut offsets = TopicPartitionList::new();
            offsets
                .add_partition_offset(&self.topic, 0, Offset::Offset(cutoff))
                .unwrap();
            let result = self
                .admin
                .delete_records(&offsets, &AdminOptions::new().request_timeout(Some(LIMIT)))
                .await
                .unwrap();
            let partition = result.find_partition(&self.topic, 0).unwrap();
            assert!(partition.error().is_ok());
            assert_eq!(partition.offset(), Offset::Offset(cutoff));
        }

        async fn close(self) {
            self.admin
                .delete_topics(
                    &[&self.topic],
                    &AdminOptions::new().request_timeout(Some(LIMIT)),
                )
                .await
                .unwrap()
                .into_iter()
                .next()
                .unwrap()
                .unwrap();
        }
    }

    async fn opened(fixture: &Fixture) -> OpenedFiniteSource {
        let spec: ProjectSpec =
            serde_json::from_value(fixture.document(&json!({"0": 0, "1": 0}))).unwrap();
        let identity = ConnectorIdentity::new("calc-flow-connectors", "kafka", "2.0.0").unwrap();
        registry()
            .snapshot()
            .resolve_finite_source(&identity)
            .unwrap()
            .open(&spec.sources[0], &EnvironmentSecretResolver)
            .await
            .unwrap()
    }

    fn ids(batches: &[RecordBatch]) -> Vec<i64> {
        batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
            })
            .copied()
            .collect()
    }

    #[tokio::test]
    #[ignore = "requires a Kafka broker (CALC_FLOW_CONNECTOR_CONTAINERS=1)"]
    async fn finite_history_uses_the_stable_cut_and_finishes_after_aborted_holes() {
        assert!(crate::containers_enabled());
        let fixture = Fixture::create("delete").await;
        fixture
            .send(&fixture.producer, 0, 0, r#"{"id":1,"label":"committed"}"#)
            .await;
        let transactional = fixture.transactional_producer();
        transactional.begin_transaction().unwrap();
        fixture
            .send(&transactional, 0, 1, r#"{"id":2,"label":"aborted"}"#)
            .await;
        assert_eq!(fixture.watermark("read_committed", 0), (0, 1));
        assert_eq!(fixture.watermark("read_uncommitted", 0), (0, 2));
        assert_eq!(fixture.watermark("read_committed", 1), (0, 0));
        let plan = compile(fixture.document(&json!({"0": 0, "1": 0}))).unwrap();
        let batch = plan.collect(ExecutionOptions::default()).await.unwrap();
        assert_eq!(ids(batch.table_payload().unwrap().batches()), [1]);
        transactional.abort_transaction(LIMIT).unwrap();
        fixture.wait_for_stable_cut(0, (0, 3)).await;
        let batch = plan.collect(ExecutionOptions::default()).await.unwrap();
        assert_eq!(ids(batch.table_payload().unwrap().batches()), [1]);
        fixture.close().await;
    }

    #[tokio::test]
    #[ignore = "requires a Kafka broker (CALC_FLOW_CONNECTOR_CONTAINERS=1)"]
    async fn finite_history_ignores_records_at_and_after_the_opened_cut() {
        assert!(crate::containers_enabled());
        let fixture = Fixture::create("delete").await;
        fixture
            .send(&fixture.producer, 0, 0, r#"{"id":1,"label":"original"}"#)
            .await;
        let source = opened(&fixture).await;
        // Malformed messages must stay outside both the frozen nonempty and empty ranges.
        fixture.send(&fixture.producer, 0, 1, "after cut").await;
        fixture
            .send(&fixture.producer, 1, 0, "after empty cut")
            .await;
        let context = SessionContext::new();
        let batches = context
            .read_table(source.provider)
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(ids(&batches), [1]);
        fixture.close().await;
    }

    #[tokio::test]
    #[ignore = "requires a Kafka broker (CALC_FLOW_CONNECTOR_CONTAINERS=1)"]
    async fn finite_history_fails_when_retention_invalidates_the_frozen_range() {
        assert!(crate::containers_enabled());
        let fixture = Fixture::create("delete").await;
        fixture
            .send(&fixture.producer, 0, 0, r#"{"id":1,"label":"expired"}"#)
            .await;
        let source = opened(&fixture).await;
        fixture.expire(1).await;
        let context = SessionContext::new();
        let error = context
            .read_table(source.provider)
            .unwrap()
            .collect()
            .await
            .unwrap_err();
        assert!(error.to_string().contains("no longer retained"), "{error}");
        let plan = compile(fixture.document(&json!({"0": 0}))).unwrap();
        let error = plan.collect(ExecutionOptions::default()).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("outside retained committed range"),
            "{error}"
        );
        fixture.close().await;
    }

    #[tokio::test]
    #[ignore = "requires a Kafka broker (CALC_FLOW_CONNECTOR_CONTAINERS=1)"]
    async fn finite_history_rejects_out_of_budget_payload_before_decoding() {
        assert!(crate::containers_enabled());
        let fixture = Fixture::create("delete").await;
        fixture
            .send(&fixture.producer, 0, 0, r#"{"id":1,"label":"larger"}"#)
            .await;
        let mut project = fixture.document(&json!({"0": 0}));
        project["sources"][0]["options"]["max_batch_bytes"] = json!(8);
        let plan = compile(project).unwrap();
        let error = plan.collect(ExecutionOptions::default()).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Kafka value exceeds max_batch_bytes"),
            "{error}"
        );
        fixture.close().await;
    }

    #[tokio::test]
    #[ignore = "requires a Kafka broker (CALC_FLOW_CONNECTOR_CONTAINERS=1)"]
    async fn finite_history_rejects_compacted_topics_before_reading() {
        assert!(crate::containers_enabled());
        let fixture = Fixture::create("delete,compact").await;
        let plan = compile(fixture.document(&json!({"0": 0}))).unwrap();
        let error = plan.collect(ExecutionOptions::default()).await.unwrap_err();
        assert!(
            error.to_string().contains("cleanup.policy=delete"),
            "{error}"
        );
        fixture.close().await;
    }
}
