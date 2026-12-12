#![cfg(feature = "jetstream")]

use std::{collections::BTreeMap, time::Duration};

use async_nats::jetstream::{
    consumer::{self, AckPolicy, DeliverPolicy, PullConsumer},
    stream,
};
use calc_flow::{ConnectorIdentity, ConnectorRegistry, EnvironmentSecretResolver, SourceEvent};
use calc_flow_connectors::register_jetstream_connectors;
use serde_json::json;

fn registry() -> ConnectorRegistry {
    let mut registry = ConnectorRegistry::new();
    register_jetstream_connectors(&mut registry).unwrap();
    registry
}

#[test]
fn jetstream_registers_only_a_source() {
    let registry = registry();
    let snapshot = registry.snapshot();
    let identity = ConnectorIdentity::new("calc-flow-connectors", "jetstream", "1.0.0").unwrap();
    assert!(snapshot.resolve_source(&identity).is_ok());
    assert!(snapshot.resolve_sink(&identity).is_err());
}

#[tokio::test]
async fn acknowledgement_follows_the_durable_cursor() {
    let Ok(url) = std::env::var("CALC_FLOW_JETSTREAM_TEST_URL") else {
        return;
    };
    let client = async_nats::connect(&url).await.unwrap();
    let context = async_nats::jetstream::new(client);
    let stream_name = format!("CALCFLOW_{}", std::process::id());
    let subject = format!("calcflow.connector.{}", std::process::id());
    let stream = context
        .create_stream(stream::Config {
            name: stream_name.clone(),
            subjects: vec![subject.clone()],
            max_message_size: 4096,
            ..Default::default()
        })
        .await
        .unwrap();
    let consumer: PullConsumer = stream
        .create_consumer(consumer::pull::Config {
            durable_name: Some("calcflow".into()),
            deliver_policy: DeliverPolicy::All,
            ack_policy: AckPolicy::Explicit,
            ack_wait: Duration::from_millis(400),
            max_ack_pending: 1,
            max_deliver: -1,
            ..Default::default()
        })
        .await
        .unwrap();
    for row in 1..=2 {
        context
            .publish(subject.clone(), format!(r#"{{"id":{row}}}"#).into())
            .await
            .unwrap()
            .await
            .unwrap();
    }

    let registry = registry();
    let snapshot = registry.snapshot();
    let identity = ConnectorIdentity::new("calc-flow-connectors", "jetstream", "1.0.0").unwrap();
    let factory = snapshot.resolve_source(&identity).unwrap();
    let options = BTreeMap::from([
        ("server".into(), json!(url)),
        ("stream".into(), json!(stream_name)),
        ("consumer".into(), json!("calcflow")),
        (
            "schema".into(),
            json!([{"name":"id","data_type":"int64","nullable":false}]),
        ),
    ]);
    let mut source = factory
        .open(&options, &EnvironmentSecretResolver)
        .await
        .unwrap();
    source.open(None).await.unwrap();
    let first = next_cursor(source.as_mut()).await;
    let mut observer = consumer;
    assert_eq!(observer.info().await.unwrap().ack_floor.stream_sequence, 0);
    source
        .durable_cursor_acknowledger()
        .unwrap()
        .acknowledge(&first)
        .await
        .unwrap();
    assert_eq!(observer.info().await.unwrap().ack_floor.stream_sequence, 1);
    let second = next_cursor(source.as_mut()).await;
    source.close().await.unwrap();
    assert_eq!(observer.info().await.unwrap().ack_floor.stream_sequence, 1);

    let mut restored = factory
        .open(&options, &EnvironmentSecretResolver)
        .await
        .unwrap();
    restored.open(Some(first.clone())).await.unwrap();
    assert_eq!(
        next_cursor(restored.as_mut()).await.payload(),
        second.payload()
    );
    restored.close().await.unwrap();
    let mut recovered = factory
        .open(&options, &EnvironmentSecretResolver)
        .await
        .unwrap();
    recovered.recover_terminal_ack(&second).await.unwrap();
    assert_eq!(observer.info().await.unwrap().ack_floor.stream_sequence, 2);
    recovered.recover_terminal_ack(&second).await.unwrap();
    recovered.open(Some(second)).await.unwrap();
    assert_eq!(observer.info().await.unwrap().ack_floor.stream_sequence, 2);
    recovered.close().await.unwrap();
    let error = recovered
        .open(Some(first))
        .await
        .expect_err("broker ACK floor covers newer data");
    assert!(error.to_string().contains("ACK floor is ahead"), "{error}");
    context.delete_stream(&stream_name).await.unwrap();
}

async fn next_cursor(source: &mut dyn calc_flow::StreamSource) -> calc_flow::Cursor {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match source.next().await.unwrap() {
                Some(SourceEvent::Data { cursor, .. }) => return cursor,
                Some(SourceEvent::Idle) => {}
                event => panic!("unexpected JetStream event: {event:?}"),
            }
        }
    })
    .await
    .expect("JetStream delivered within the test timeout")
}

mod managed {
    use std::{collections::BTreeSet, sync::Arc};

    use arrow::array::Int64Array;
    use async_trait::async_trait;
    use calc_flow::{
        Batch, ConnectorCapabilities, ConnectorDescriptor, ConnectorFactories, ConnectorKind,
        ConnectorSinkFactory, DeliveryCapability, ManagedCheckpointRuntime, ProviderRegistry,
        ReplayCapability, Result, SecretResolver, SinkBinding, SourceBinding, StreamRequirements,
        StreamSink, StreamingRunner, TransactionSupport, UdfRegistry, WatermarkSupport,
        compile_stream_project, compile_stream_project_graph,
    };
    use tokio::sync::mpsc;

    use super::*;

    struct Rows(mpsc::Sender<Vec<i64>>);

    #[async_trait]
    impl StreamSink for Rows {
        async fn open(&mut self) -> Result<()> {
            Ok(())
        }

        async fn write(&mut self, batch: &Batch) -> Result<()> {
            let rows = batch
                .table_payload()?
                .batches()
                .iter()
                .flat_map(|record| {
                    record
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .values()
                        .iter()
                        .copied()
                })
                .collect();
            self.0.send(rows).await.unwrap();
            Ok(())
        }

        async fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    struct SinkFactory {
        sink: mpsc::Sender<Vec<i64>>,
        descriptor: ConnectorDescriptor,
    }

    impl SinkFactory {
        fn new(sink: mpsc::Sender<Vec<i64>>) -> Self {
            Self {
                sink,
                descriptor: ConnectorDescriptor {
                    identity: ConnectorIdentity::new("test", "rows", "1").unwrap(),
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
                    formats: vec![],
                    config_schema: BTreeMap::new(),
                    secret_slots: BTreeSet::new(),
                    required_secret_slots: BTreeSet::new(),
                },
            }
        }
    }

    #[async_trait]
    impl ConnectorSinkFactory for SinkFactory {
        fn descriptor(&self) -> &ConnectorDescriptor {
            &self.descriptor
        }

        async fn open(
            &self,
            _: &calc_flow::JsonMap,
            _: &dyn SecretResolver,
        ) -> Result<Box<dyn StreamSink>> {
            Ok(Box::new(Rows(self.sink.clone())))
        }
    }

    fn declaration() -> serde_json::Value {
        let schema = json!([{"name":"id","data_type":"int64","nullable":false}]);
        json!({
            "format_version": 3,
            "id": "jetstream-checkpoint",
            "name": "jetstream-checkpoint",
            "runtime": {"mode":"stream","options":{}},
            "graph": {
                "name":"jetstream-checkpoint",
                "nodes":[{"id":"project","operator":{"kind":"expression","select":["id"]},
                    "input_ports":[{"name":"input","kind":"table","schema":schema}],
                    "output_ports":[{"name":"output","kind":"table","schema":schema}]}]
            }
        })
    }

    fn bound_plan(
        url: &str,
        stream: &str,
        sink: mpsc::Sender<Vec<i64>>,
    ) -> Result<calc_flow::StreamExecutionPlan> {
        let mut registry = registry();
        let factory = Arc::new(SinkFactory::new(sink));
        registry.register_connector(
            factory.descriptor().clone(),
            ConnectorFactories::sink_only(factory),
        )?;
        let mut document = declaration();
        document["sources"] = json!([{
            "binding":"input",
            "connector":{"provider":"calc-flow-connectors","name":"jetstream","version":"1.0.0"},
            "schema":[{"name":"id","data_type":"int64","nullable":false}],
            "watermark":{"policy":"disabled"},
            "options":{"server":url,"stream":stream,"consumer":"calcflow"},
        }]);
        document["sinks"] = json!([{
            "binding":"output","connector":{"provider":"test","name":"rows","version":"1"},
            "delivery":"at_least_once",
        }]);
        compile_stream_project(
            &serde_json::from_value(document).unwrap(),
            &ProviderRegistry::default(),
            &UdfRegistry::new().snapshot(),
            &registry.snapshot(),
            &StreamRequirements::default(),
        )
    }

    fn direct_source() -> SourceBinding {
        let source = calc_flow_connectors::jetstream_source(
            &BTreeMap::from([
                ("server".into(), json!("nats://127.0.0.1:1")),
                ("stream".into(), json!("TEST")),
                ("consumer".into(), json!("calcflow")),
                (
                    "schema".into(),
                    json!([{"name":"id","data_type":"int64","nullable":false}]),
                ),
            ]),
            &EnvironmentSecretResolver,
        )
        .unwrap();
        SourceBinding::new(source)
    }

    #[tokio::test]
    async fn jetstream_runner_rejects_unmanaged_direct_and_project_bindings_before_io() {
        let (sink, _rows) = mpsc::channel(2);
        let direct_plan = compile_stream_project_graph(
            &serde_json::from_value(declaration()).unwrap(),
            &ProviderRegistry::default(),
            &UdfRegistry::new().snapshot(),
            &StreamRequirements::default(),
        )
        .unwrap();
        let direct = StreamingRunner::without_checkpoints(
            direct_plan,
            BTreeMap::from([("input".into(), direct_source())]),
            BTreeMap::from([(
                "output".into(),
                vec![SinkBinding::ordinary("rows", Rows(sink.clone())).unwrap()],
            )]),
        );
        let direct_error = direct
            .err()
            .expect("direct JetStream requires managed storage");
        assert!(
            direct_error
                .to_string()
                .contains("source requires managed checkpoints"),
            "{direct_error}"
        );
        let project_plan = bound_plan("nats://127.0.0.1:1", "TEST", sink).unwrap();
        let project =
            StreamingRunner::without_checkpoints(project_plan, BTreeMap::new(), BTreeMap::new());
        let project_error = project
            .err()
            .expect("compiled JetStream requires managed storage");
        assert!(
            project_error
                .to_string()
                .contains("source requires managed checkpoints"),
            "{project_error}"
        );
    }

    async fn prepared(url: &str, name: &str) -> (async_nats::jetstream::Context, PullConsumer) {
        let context = async_nats::jetstream::new(async_nats::connect(url).await.unwrap());
        let subject = format!("jetstream.source.fixture.{name}");
        let stream = context
            .create_stream(stream::Config {
                name: name.into(),
                subjects: vec![subject.clone()],
                max_message_size: 4096,
                ..Default::default()
            })
            .await
            .unwrap();
        let consumer = stream
            .create_consumer(consumer::pull::Config {
                durable_name: Some("calcflow".into()),
                deliver_policy: DeliverPolicy::All,
                ack_policy: AckPolicy::Explicit,
                ack_wait: Duration::from_millis(500),
                max_ack_pending: 1,
                max_deliver: -1,
                ..Default::default()
            })
            .await
            .unwrap();
        for row in [1, 2] {
            context
                .publish(subject.clone(), format!(r#"{{"id":{row}}}"#).into())
                .await
                .unwrap()
                .await
                .unwrap();
        }
        (context, consumer)
    }

    async fn received(receiver: &mut mpsc::Receiver<Vec<i64>>) -> Vec<i64> {
        tokio::time::timeout(Duration::from_secs(5), receiver.recv())
            .await
            .expect("delivery completed before timeout")
            .unwrap()
    }

    async fn managed_job(
        url: &str,
        name: &str,
        sink: mpsc::Sender<Vec<i64>>,
        path: &std::path::Path,
    ) -> calc_flow::StreamingJob {
        StreamingRunner::new(
            bound_plan(url, name, sink).unwrap(),
            BTreeMap::new(),
            BTreeMap::new(),
            ManagedCheckpointRuntime::new(path).unwrap(),
        )
        .unwrap()
        .start()
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn compiled_project_acks_checkpoints_and_replays_the_unacknowledged_message() {
        let Ok(url) = std::env::var("CALC_FLOW_JETSTREAM_TEST_URL") else {
            return;
        };
        let name = format!("CF_MANAGED_{}", std::process::id());
        let (context, mut observer) = prepared(&url, &name).await;
        let directory = tempfile::tempdir().unwrap();
        let (sink, mut rows) = mpsc::channel(2);
        let job = managed_job(&url, &name, sink.clone(), directory.path()).await;
        assert_eq!(received(&mut rows).await, [1]);
        assert_eq!(observer.info().await.unwrap().ack_floor.stream_sequence, 0);
        job.trigger_checkpoint().await.unwrap();
        assert_eq!(observer.info().await.unwrap().ack_floor.stream_sequence, 1);
        assert_eq!(received(&mut rows).await, [2]);
        let _outcome = job.cancel().await;
        assert_eq!(observer.info().await.unwrap().ack_floor.stream_sequence, 1);
        let job = managed_job(&url, &name, sink.clone(), directory.path()).await;
        assert_eq!(received(&mut rows).await, [2]);
        let outcome = job.shutdown().await;
        assert_eq!(outcome.state, calc_flow::JobState::Completed, "{outcome:?}");
        assert_eq!(observer.info().await.unwrap().ack_floor.stream_sequence, 2);
        let terminal = managed_job(&url, &name, sink, directory.path()).await;
        assert_eq!(terminal.wait().await.state, calc_flow::JobState::Completed);
        assert!(rows.try_recv().is_err());
        context.delete_stream(&name).await.unwrap();
    }
}

#[tokio::test]
async fn jetstream_rejects_a_deleted_tail_sequence_even_with_older_rows_retained() {
    let Ok(url) = std::env::var("CALC_FLOW_JETSTREAM_TEST_URL") else {
        return;
    };
    let context = async_nats::jetstream::new(async_nats::connect(&url).await.unwrap());
    let name = format!("CF_DELETE_{}", std::process::id());
    let subject = format!("cf.delete.{name}");
    let stream = context
        .create_stream(stream::Config {
            name: name.clone(),
            subjects: vec![subject.clone()],
            max_message_size: 4096,
            ..Default::default()
        })
        .await
        .unwrap();
    stream
        .create_consumer(consumer::pull::Config {
            durable_name: Some("calcflow".into()),
            ack_policy: AckPolicy::Explicit,
            deliver_policy: DeliverPolicy::All,
            max_ack_pending: 1,
            max_deliver: -1,
            ack_wait: Duration::from_millis(500),
            ..Default::default()
        })
        .await
        .unwrap();
    for row in 1..=2 {
        context
            .publish(subject.clone(), format!(r#"{{"id":{row}}}"#).into())
            .await
            .unwrap()
            .await
            .unwrap();
    }
    let options = BTreeMap::from([
        ("server".into(), json!(url)),
        ("stream".into(), json!(name)),
        ("consumer".into(), json!("calcflow")),
        (
            "schema".into(),
            json!([{"name":"id","data_type":"int64","nullable":false}]),
        ),
    ]);
    let mut source: Box<dyn calc_flow::StreamSource> = Box::new(
        calc_flow_connectors::jetstream_source(&options, &EnvironmentSecretResolver).unwrap(),
    );
    source.open(None).await.unwrap();
    let first = next_cursor(source.as_mut()).await;
    source
        .durable_cursor_acknowledger()
        .unwrap()
        .acknowledge(&first)
        .await
        .unwrap();
    stream.delete_message(2).await.unwrap();
    let result = source.next().await;
    source.close().await.unwrap();
    context.delete_stream(&name).await.unwrap();
    let error = result.expect_err("a missing retained tail must fail");
    assert!(
        error.to_string().contains("expected JetStream sequence"),
        "{error}"
    );
}

#[test]
fn jetstream_rejects_inline_credentials_and_plaintext_token_binding() {
    struct TokenSlot;

    impl calc_flow::SecretResolver for TokenSlot {
        fn has_reference(&self, _: &calc_flow::SecretReference) -> Option<bool> {
            Some(true)
        }

        fn resolve(
            &self,
            _: &calc_flow::SecretReference,
        ) -> calc_flow::Result<calc_flow::SecretHandle> {
            panic!("a plaintext endpoint must be rejected before resolving the token");
        }
    }

    let mut options = BTreeMap::from([
        ("server".into(), json!("nats://fixture@127.0.0.1:1")),
        ("stream".into(), json!("TEST")),
        ("consumer".into(), json!("calcflow")),
        (
            "schema".into(),
            json!([{"name":"id","data_type":"int64","nullable":false}]),
        ),
    ]);
    let inline = calc_flow_connectors::jetstream_source(&options, &EnvironmentSecretResolver)
        .err()
        .expect("inline credentials must fail");
    assert!(inline.to_string().contains("without inline credentials"));
    options.insert("server".into(), json!("nats://127.0.0.1:1"));
    let plaintext = calc_flow_connectors::jetstream_source(&options, &TokenSlot)
        .err()
        .expect("plaintext tokens must fail");
    assert!(plaintext.to_string().contains("requires TLS"));
}

#[tokio::test]
async fn jetstream_validates_broker_pull_limits_before_admission() {
    use calc_flow::StreamSource;

    let Ok(url) = std::env::var("CALC_FLOW_JETSTREAM_TEST_URL") else {
        return;
    };
    let context = async_nats::jetstream::new(async_nats::connect(&url).await.unwrap());
    let name = format!("CF_PULL_LIMITS_{}", std::process::id());
    let stream = context
        .create_stream(stream::Config {
            name: name.clone(),
            subjects: vec![format!("cf.pull.{name}")],
            max_message_size: 4096,
            ..Default::default()
        })
        .await
        .unwrap();
    let supported_bytes = (256 << 10) + 4096;
    let supported_expires = Duration::from_secs(5);
    let mut admitted_incompatible_limits = Vec::new();
    for (durable, bytes, expires, expected_error) in [
        (
            "short_bytes",
            supported_bytes - 1,
            supported_expires,
            Some("max_bytes"),
        ),
        (
            "short_expires",
            supported_bytes,
            Duration::from_millis(4999),
            Some("max_expires"),
        ),
        ("exact_limits", supported_bytes, supported_expires, None),
    ] {
        stream
            .create_consumer(consumer::pull::Config {
                durable_name: Some(durable.into()),
                ack_policy: AckPolicy::Explicit,
                deliver_policy: DeliverPolicy::All,
                max_ack_pending: 1,
                max_deliver: -1,
                ack_wait: Duration::from_millis(500),
                max_bytes: bytes,
                max_expires: expires,
                ..Default::default()
            })
            .await
            .unwrap();
        let mut source = calc_flow_connectors::jetstream_source(
            &BTreeMap::from([
                ("server".into(), json!(url)),
                ("stream".into(), json!(name)),
                ("consumer".into(), json!(durable)),
                (
                    "schema".into(),
                    json!([{"name":"id","data_type":"int64","nullable":false}]),
                ),
            ]),
            &EnvironmentSecretResolver,
        )
        .unwrap();
        let opened = source.open(None).await;
        if let Some(field) = expected_error {
            if let Err(error) = opened {
                assert!(error.to_string().contains(field), "{error}");
                continue;
            }
            admitted_incompatible_limits.push(field);
        } else {
            opened.unwrap();
            assert!(matches!(
                source.next().await.unwrap(),
                Some(SourceEvent::Idle)
            ));
        }
        source.close().await.unwrap();
    }
    context.delete_stream(&name).await.unwrap();
    assert!(
        admitted_incompatible_limits.is_empty(),
        "open admitted incompatible pull limits: {admitted_incompatible_limits:?}"
    );
}
