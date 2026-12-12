//! Measures Kafka ready-message batching through one native stream job.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use arrow::array::Int64Array;
use async_trait::async_trait;
use calc_flow::{
    Batch, CalcFlowError, ConnectorCapabilities, ConnectorDescriptor, ConnectorFactories,
    ConnectorIdentity, ConnectorKind, ConnectorRegistry, ConnectorSinkFactory, DeliveryCapability,
    DeliveryGuarantee, JsonMap, ManagedCheckpointRuntime, ProjectSpec, ProviderRegistry,
    ReplayCapability, Result, SecretResolver, StreamRequirements, StreamSink, StreamingJob,
    StreamingRunner, TransactionSupport, UdfRegistry, WatermarkSupport, compile_stream_project,
};
use calc_flow_connectors::{register_format_codecs, register_kafka_connectors};
use serde_json::json;
use tokio::io::AsyncWriteExt;

type BenchResult<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const ROWS_PER_PARTITION: u64 = 1024;

struct OutputFactory {
    descriptor: ConnectorDescriptor,
    output: PathBuf,
}

impl OutputFactory {
    fn new(output: PathBuf) -> Result<Self> {
        Ok(Self {
            descriptor: ConnectorDescriptor {
                identity: ConnectorIdentity::new("calc-flow-benchmark", "output", "1.0.0")?,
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
            },
            output,
        })
    }
}

#[async_trait]
impl ConnectorSinkFactory for OutputFactory {
    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.descriptor
    }

    fn validate(&self, _options: &JsonMap) -> Result<()> {
        Ok(())
    }

    async fn open(
        &self,
        _options: &JsonMap,
        _secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSink>> {
        Ok(Box::new(Output {
            path: self.output.clone(),
            file: None,
        }))
    }
}

struct Output {
    path: PathBuf,
    file: Option<tokio::fs::File>,
}

fn io_error(error: impl std::fmt::Display) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: "benchmark output".into(),
        message: error.to_string(),
    }
}

#[async_trait]
impl StreamSink for Output {
    async fn open(&mut self) -> Result<()> {
        self.file = Some(
            tokio::fs::File::create(&self.path)
                .await
                .map_err(io_error)?,
        );
        Ok(())
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| io_error("output not open"))?;
        let text = encode_rows(batch)?;
        file.write_all(text.as_bytes()).await.map_err(io_error)?;
        file.flush().await.map_err(io_error)
    }

    async fn close(&mut self) -> Result<()> {
        if let Some(file) = &mut self.file {
            file.flush().await.map_err(io_error)?;
        }
        Ok(())
    }
}

fn encode_rows(batch: &Batch) -> Result<String> {
    let mut text = String::new();
    for record in batch.table_payload()?.batches() {
        let partition = record
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| io_error("expected int64 partition"))?;
        let index = record
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| io_error("expected int64 index"))?;
        for (partition, index) in partition.values().iter().zip(index.values()) {
            writeln!(text, "{partition},{index}").map_err(io_error)?;
        }
    }
    Ok(text)
}

fn project(
    root: &Path,
    broker: &str,
    topic: &str,
    messages: usize,
    partition_count: u64,
    registry_url: Option<&str>,
) -> BenchResult<ProjectSpec> {
    let partitions: Vec<_> = (0..partition_count).collect();
    let schema = json!([
        {"name": "partition_id", "data_type": "int64", "nullable": false},
        {"name": "record_id", "data_type": "int64", "nullable": false}
    ]);
    let mut document = json!({
        "format_version": 3,
        "id": "kafka-ready-benchmark",
        "name": "kafka-ready-benchmark",
        "runtime": {"mode": "stream", "options": {}},
        "graph": {
            "name": "kafka-ready-benchmark",
            "nodes": [{
                "id": "pass",
                "operator": {"kind": "expression", "select": ["partition_id", "record_id"]},
                "input_ports": [{"name": "input", "kind": "table", "schema": schema}]
            }]
        },
        "sources": [{
            "binding": "input",
            "connector": {"provider": "calc-flow-connectors", "name": "kafka", "version": "2.0.0"},
            "format": {"name": "json", "version": "1"},
            "watermark": {"policy": "disabled"},
            "options": {
                "bootstrap_servers": broker, "topic": topic, "partitions": partitions,
                "auto_offset_reset": "earliest", "format": "json",
                "fixed_json_schema": true, "schema": schema,
                "max_messages_per_batch": messages, "max_batch_rows": 128
            },
            "schema": schema
        }],
        "sinks": [{
            "binding": "output",
            "connector": {"provider": "calc-flow-benchmark", "name": "output", "version": "1.0.0"},
            "options": {},
            "delivery": "at_least_once"
        }],
        "state": {"root": root.join("state"), "retention": 2}
    });
    if let Some(url) = registry_url {
        let source = document["sources"][0]
            .as_object_mut()
            .ok_or("source missing")?;
        source.remove("format");
        let options = source
            .get_mut("options")
            .and_then(serde_json::Value::as_object_mut)
            .ok_or("source options missing")?;
        options.remove("fixed_json_schema");
        options.insert("format".into(), json!("avro"));
        options.insert(
            "schema_registry".into(),
            json!({"url": url, "record_name": "benchmark.Event"}),
        );
    }
    Ok(serde_json::from_value(document)?)
}

fn benchmark_registry(root: &Path) -> Result<ConnectorRegistry> {
    let mut registry = ConnectorRegistry::new();
    register_format_codecs(&mut registry)?;
    register_kafka_connectors(&mut registry)?;
    let output = OutputFactory::new(root.join("rows.csv"))?;
    registry.register_connector(
        output.descriptor().clone(),
        ConnectorFactories::sink_only(Arc::new(output)),
    )?;
    Ok(registry)
}

fn compile(
    root: &Path,
    broker: &str,
    topic: &str,
    messages: usize,
    partition_count: u64,
    registry_url: Option<&str>,
) -> BenchResult<StreamingRunner> {
    let registry = benchmark_registry(root)?;
    let document = project(root, broker, topic, messages, partition_count, registry_url)?;
    let plan = compile_stream_project(
        &document,
        &ProviderRegistry::default(),
        &UdfRegistry::default().snapshot(),
        &registry.snapshot(),
        &StreamRequirements::default(),
    )?;
    let checkpoints = ManagedCheckpointRuntime::new(root.join("state"))?;
    Ok(StreamingRunner::new(
        plan,
        BTreeMap::new(),
        BTreeMap::new(),
        checkpoints,
    )?)
}

async fn observe(job: &StreamingJob, expected_rows: u64) -> BenchResult<()> {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let status = job.status();
        if status
            .sinks
            .values()
            .any(|sink| sink.delivered_rows >= expected_rows)
        {
            return Ok(());
        }
        if status.state != calc_flow::JobState::Running || Instant::now() >= deadline {
            return Err(
                format!("job stopped before delivering the Kafka fixture: {status:?}").into(),
            );
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

async fn measure(runner: StreamingRunner, expected_rows: u64) -> BenchResult<()> {
    let started = Instant::now();
    let job = runner.start().await?;
    let observed = observe(&job, expected_rows).await;
    let outcome = job.shutdown().await;
    if let Err(error) = observed {
        return Err(format!("{error}; terminal outcome: {outcome:?}").into());
    }
    let status = job.status();
    if outcome.state != calc_flow::JobState::Completed
        || status.delivery.values().next().map(|value| value.effective)
            != Some(DeliveryGuarantee::AtLeastOnce)
    {
        return Err(format!("expected at-least-once completion, got {outcome:?}").into());
    }
    let sink = status
        .sinks
        .values()
        .next()
        .ok_or("missing sink delivery statistics")?;
    println!(
        "{}",
        json!({
            "rows": sink.delivered_rows,
            "batches": sink.delivered_batches,
            "elapsed_seconds": started.elapsed().as_secs_f64(),
            "delivery": "at_least_once"
        })
    );
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> BenchResult<()> {
    let arguments = std::env::args().skip(1).collect::<Vec<_>>(); // nosemgrep
    let [broker, topic, root, arm, rest @ ..] = arguments.as_slice() else {
        return Err(
            "usage: kafka_ready_benchmark BROKER TOPIC ROOT baseline|candidate|ordinary|single|avro [REGISTRY]"
                .into(),
        );
    };
    let (messages, partitions, registry) = match (arm.as_str(), rest) {
        ("avro", [url]) => (1, 1, Some(url.as_str())),
        ("single", []) => (1, 1, None),
        ("ordinary", []) => (1, 2, None),
        ("baseline", []) => (2, 2, None),
        ("candidate", []) => (32, 2, None),
        _ => return Err("expected baseline, candidate, ordinary, single, or avro REGISTRY".into()),
    };
    measure(
        compile(
            Path::new(root),
            broker,
            topic,
            messages,
            partitions,
            registry,
        )?,
        ROWS_PER_PARTITION * partitions,
    )
    .await
}
