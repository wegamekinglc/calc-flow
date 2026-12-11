//! Exercises the native `MySQL` CDC source through the managed stream runner.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use arrow::ipc::writer::FileWriter;
use async_trait::async_trait;
use calc_flow::{
    Batch, CalcFlowError, ConnectorCapabilities, ConnectorDescriptor, ConnectorFactories,
    ConnectorIdentity, ConnectorKind, ConnectorRegistry, ConnectorSinkFactory, DeliveryCapability,
    Epoch, JobState, JsonMap, ManagedCheckpointRuntime, ProjectSpec, ProviderRegistry,
    ReplayCapability, SecretResolver, StreamRequirements, StreamSink, StreamingJob,
    StreamingRunner, TransactionSupport, UdfRegistry, WatermarkSupport, compile_stream_project,
};
use calc_flow_connectors::register_mysql_cdc_connector;
use serde_json::{Value, json};
use tokio::sync::mpsc;

type BenchmarkResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;
const SNAPSHOT_ROWS: usize = 512;
const CDC_ROWS: usize = 4;
const RECEIVER_CAPACITY: usize = 8;

struct ObserverFactory {
    descriptor: ConnectorDescriptor,
    sender: mpsc::Sender<Batch>,
}

struct Observer(mpsc::Sender<Batch>);

#[async_trait]
impl ConnectorSinkFactory for ObserverFactory {
    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.descriptor
    }

    async fn open(
        &self,
        _: &JsonMap,
        _: &dyn SecretResolver,
    ) -> calc_flow::Result<Box<dyn StreamSink>> {
        Ok(Box::new(Observer(self.sender.clone())))
    }
}

#[async_trait]
impl StreamSink for Observer {
    async fn open(&mut self) -> calc_flow::Result<()> {
        Ok(())
    }

    async fn write(&mut self, batch: &Batch) -> calc_flow::Result<()> {
        self.0
            .send(batch.clone())
            .await
            .map_err(|_| CalcFlowError::Internal {
                message: "benchmark observation channel closed".into(),
            })
    }

    async fn close(&mut self) -> calc_flow::Result<()> {
        Ok(())
    }
}

fn registry(sender: mpsc::Sender<Batch>) -> calc_flow::Result<ConnectorRegistry> {
    let descriptor = ConnectorDescriptor {
        identity: ConnectorIdentity::new("benchmark", "arrow-observer", "1.0.0")?,
        kind: ConnectorKind::Sink,
        capabilities: ConnectorCapabilities {
            delivery: DeliveryCapability::BestEffort,
            replay: ReplayCapability::Unreplayable,
            watermark: WatermarkSupport::GeneratedOnly,
            transaction: TransactionSupport::None,
            snapshot: false,
            polling: false,
            cdc: false,
            lookup: false,
        },
        formats: vec![],
        config_schema: JsonMap::new(),
        secret_slots: BTreeSet::new(),
        required_secret_slots: BTreeSet::new(),
    };
    let mut registry = ConnectorRegistry::new();
    register_mysql_cdc_connector(&mut registry)?;
    registry.register_connector(
        descriptor.clone(),
        ConnectorFactories::sink_only(Arc::new(ObserverFactory { descriptor, sender })),
    )?;
    Ok(registry)
}

fn project(ca_path: &Path) -> serde_json::Result<ProjectSpec> {
    let schema = json!([
        {"name":"op", "data_type":"string", "nullable":false},
        {"name":"before_id", "data_type":"uint64", "nullable":true},
        {"name":"before_value", "data_type":"string", "nullable":true},
        {"name":"after_id", "data_type":"uint64", "nullable":true},
        {"name":"after_value", "data_type":"string", "nullable":true}
    ]);
    serde_json::from_value(json!({
        "format_version": 3,
        "id": "mysql-cdc-benchmark",
        "name": "mysql-cdc-benchmark",
        "runtime": {
            "mode": "stream",
            "options": {
                "max_batch_rows": SNAPSHOT_ROWS,
                "max_batch_bytes": 262_144,
                "checkpoint_interval_ms": 3_600_000
            }
        },
        "graph": {
            "name": "mysql-cdc-benchmark",
            "nodes": [{
                "id": "select",
                "operator": {
                    "kind": "expression",
                    "select": ["op", "before_id", "before_value", "after_id", "after_value"]
                },
                "input_ports": [{"name": "input", "kind": "table", "schema": schema}]
            }]
        },
        "sources": [{
            "binding": "input",
            "connector": {"provider": "calc-flow-connectors", "name": "mysql-cdc", "version": "1.0.0"},
            "schema": schema,
            "watermark": {"policy": "disabled"},
            "secrets": {
                "url": {"resolver": "environment", "key": "CALC_FLOW_MYSQL_CDC_BENCH_URL"},
                "tls_ca": {"resolver": "file", "key": ca_path}
            },
            "options": {
                "table": "calc_flow_managed_cdc_bench",
                "primary_key": "id",
                "value_column": "body",
                "replication_server_id": 7346,
                "max_batch_rows": SNAPSHOT_ROWS,
                "max_batch_bytes": 262_144,
                "timeout_seconds": 10
            }
        }],
        "sinks": [{
            "binding": "output",
            "connector": {"provider": "benchmark", "name": "arrow-observer", "version": "1.0.0"},
            "delivery": "best_effort"
        }]
    }))
}

async fn start(
    project: &ProjectSpec,
    root: &Path,
) -> BenchmarkResult<(StreamingJob, mpsc::Receiver<Batch>)> {
    let (sender, receiver) = mpsc::channel(RECEIVER_CAPACITY);
    let registry = registry(sender)?;
    let plan = compile_stream_project(
        project,
        &ProviderRegistry::default(),
        &UdfRegistry::new().snapshot(),
        &registry.snapshot(),
        &StreamRequirements::default(),
    )?;
    let job = StreamingRunner::new(
        plan,
        BTreeMap::new(),
        BTreeMap::new(),
        ManagedCheckpointRuntime::new(root.join("state"))?,
    )?
    .start()
    .await?;
    Ok((job, receiver))
}

async fn next_batch(
    job: &StreamingJob,
    batches: &mut mpsc::Receiver<Batch>,
) -> BenchmarkResult<Batch> {
    tokio::select! {
        batch = batches.recv() => batch.ok_or_else(|| "benchmark observer closed".into()),
        outcome = job.wait() => Err(format!("benchmark job ended before drain: {outcome:?}").into())
    }
}

struct Drain {
    first_seconds: f64,
    drain_seconds: f64,
}

async fn drain(
    job: &StreamingJob,
    batches: &mut mpsc::Receiver<Batch>,
    path: &Path,
    expected: usize,
    started: Instant,
) -> BenchmarkResult<Drain> {
    let first = next_batch(job, batches).await?;
    let first_seconds = started.elapsed().as_secs_f64();
    let schema = first.table_payload()?.schema();
    let mut writer = FileWriter::try_new(File::create_new(path)?, schema.as_ref())?;
    let rows = write_batch(&mut writer, &first)?;
    collect_remaining(job, batches, &mut writer, rows, expected).await?;
    writer.finish()?;
    Ok(Drain {
        first_seconds,
        drain_seconds: started.elapsed().as_secs_f64(),
    })
}

async fn collect_remaining(
    job: &StreamingJob,
    batches: &mut mpsc::Receiver<Batch>,
    writer: &mut FileWriter<File>,
    mut rows: usize,
    expected: usize,
) -> BenchmarkResult<()> {
    while rows < expected {
        rows += write_batch(writer, &next_batch(job, batches).await?)?;
    }
    if rows != expected {
        return Err("benchmark received extra rows".into());
    }
    Ok(())
}

fn write_batch(writer: &mut FileWriter<File>, batch: &Batch) -> BenchmarkResult<usize> {
    let table = batch.table_payload()?;
    for record in table.batches() {
        writer.write(record)?;
    }
    Ok(batch.num_rows())
}

async fn checkpoint(
    job: &StreamingJob,
    batches: &mut mpsc::Receiver<Batch>,
) -> BenchmarkResult<Epoch> {
    let epoch = job.trigger_checkpoint().await?;
    let outcome = job.cancel().await;
    if outcome.state != JobState::Cancelled
        || !outcome.errors.is_empty()
        || outcome.completed_epoch != Some(epoch)
    {
        return Err(format!("benchmark checkpoint did not settle: {outcome:?}").into());
    }
    if batches.try_recv().is_ok() {
        return Err("benchmark received rows beyond the measured cut".into());
    }
    Ok(epoch)
}

async fn signal_snapshot(root: &Path, epoch: Epoch) -> BenchmarkResult<()> {
    let writing = root.join("snapshot.tmp");
    let ready = root.join("snapshot.json");
    tokio::fs::write(&writing, json!({"epoch": epoch.as_u64()}).to_string()).await?;
    tokio::fs::rename(writing, ready).await?;
    Ok(())
}

async fn wait_for_commit(root: &Path) -> BenchmarkResult<()> {
    let ready = root.join("writer-committed");
    tokio::time::timeout(Duration::from_secs(15), async {
        while !ready.exists() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await?;
    Ok(())
}

async fn initial(project: &ProjectSpec, root: &Path) -> BenchmarkResult<(Epoch, Drain, f64)> {
    let started = Instant::now();
    let (job, mut batches) = start(project, root).await?;
    let measured = drain(
        &job,
        &mut batches,
        &root.join("snapshot.arrow"),
        SNAPSHOT_ROWS,
        started,
    )
    .await?;
    let epoch = checkpoint(&job, &mut batches).await?;
    Ok((epoch, measured, started.elapsed().as_secs_f64()))
}

async fn restored(project: &ProjectSpec, root: &Path, previous: Epoch) -> BenchmarkResult<Value> {
    let started = Instant::now();
    let (job, mut batches) = start(project, root).await?;
    if job.status().checkpoint.last_completed_epoch != Some(previous) {
        return Err("benchmark runner did not restore the recorded epoch".into());
    }
    let measured = drain(
        &job,
        &mut batches,
        &root.join("changes.arrow"),
        CDC_ROWS,
        started,
    )
    .await?;
    let epoch = checkpoint(&job, &mut batches).await?;
    if epoch <= previous {
        return Err("benchmark resumed checkpoint did not advance".into());
    }
    Ok(json!({
        "epoch": epoch.as_u64(),
        "first_seconds": measured.first_seconds,
        "drain_seconds": measured.drain_seconds,
        "checkpoint_seconds": started.elapsed().as_secs_f64()
    }))
}

async fn run(root: &Path) -> BenchmarkResult<()> {
    let ca = std::env::var_os("CALC_FLOW_MYSQL_CDC_BENCH_TLS_CA")
        .map(PathBuf::from)
        .ok_or("missing benchmark TLS CA filename")?;
    let project = project(&ca)?;
    let (epoch, snapshot, checkpoint_seconds) = initial(&project, root).await?;
    signal_snapshot(root, epoch).await?;
    wait_for_commit(root).await?;
    let changes = restored(&project, root, epoch).await?;
    println!(
        "{}",
        json!({
            "snapshot": {
                "epoch": epoch.as_u64(),
                "first_seconds": snapshot.first_seconds,
                "drain_seconds": snapshot.drain_seconds,
                "checkpoint_seconds": checkpoint_seconds
            },
            "restore_and_cdc": changes
        })
    );
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> BenchmarkResult<()> {
    // The observer supplies only a fresh result directory on the command line.
    let root = std::env::args_os() // nosemgrep: args
        .nth(1)
        .map(PathBuf::from)
        .ok_or("missing MySQL CDC benchmark output directory")?;
    run(&root).await
}
