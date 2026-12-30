//! Publishes a fixed S3 Parquet epoch from input or saved transaction evidence.

use std::{path::Path, sync::Arc};

use arrow::array::{ArrayRef, BinaryArray, Int64Array};
use arrow::record_batch::RecordBatch;
use calc_flow::{
    Batch, BatchMetadata, ConnectorIdentity, ConnectorRegistry, EnvironmentSecretResolver, Epoch,
    JsonMap, ProjectSinkBinding, SecretHandle, SecretReference, SecretResolver, SinkDelivery,
    SinkRecovery, TransactionalStreamSink,
};
use calc_flow_connectors::register_file_connectors;

type BenchResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

const BATCHES: i64 = 8;
const ROWS_PER_BATCH: i64 = 1024;

struct Secrets(ProjectSinkBinding);

impl SecretResolver for Secrets {
    fn has_reference(&self, slot: &SecretReference) -> Option<bool> {
        Some(self.0.secrets.contains_key(&slot.key))
    }

    fn resolve(&self, slot: &SecretReference) -> calc_flow::Result<SecretHandle> {
        let reference =
            self.0
                .secrets
                .get(&slot.key)
                .ok_or_else(|| calc_flow::CalcFlowError::NotFound {
                    resource: "benchmark S3 credential slot".into(),
                    key: slot.key.clone(),
                })?;
        EnvironmentSecretResolver.resolve(reference)
    }
}

async fn sink(path: &Path) -> BenchResult<Box<dyn TransactionalStreamSink>> {
    let binding = serde_json::from_slice::<ProjectSinkBinding>(&std::fs::read(path)?)?;
    let factory = factory()?;
    let mut sink = factory
        .open_transactional(&binding.options, &Secrets(binding.clone()))
        .await?
        .ok_or("missing S3 transactional sink")?;
    sink.open().await?;
    Ok(sink)
}

fn factory() -> BenchResult<Arc<dyn calc_flow::ConnectorSinkFactory>> {
    let mut registry = ConnectorRegistry::new();
    register_file_connectors(&mut registry)?;
    let identity = ConnectorIdentity::new("calc-flow-connectors", "s3", "1.0.0")?;
    Ok(registry.snapshot().resolve_sink(&identity)?)
}

fn batch(index: i64) -> BenchResult<Batch> {
    let start = index * ROWS_PER_BATCH;
    let prices = (start..start + ROWS_PER_BATCH).map(|id| id * 3 + 17);
    let record = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int64Array::from_iter_values(start..start + ROWS_PER_BATCH)) as _,
        ),
        ("price", Arc::new(Int64Array::from_iter_values(prices)) as _),
    ])?;
    let metadata = BatchMetadata::new("bench", u64::try_from(index)? + 1, JsonMap::new())?;
    Ok(Batch::table(vec![record], metadata)?)
}

async fn stage(sink: &mut dyn TransactionalStreamSink) -> BenchResult<JsonMap> {
    sink.begin_epoch(Epoch::INITIAL).await?;
    for index in 0..BATCHES {
        sink.write(&batch(index)?).await?;
    }
    Ok(sink.pre_commit(Epoch::INITIAL).await?)
}

async fn prepare(sink: &mut dyn TransactionalStreamSink, evidence: &Path) -> BenchResult<()> {
    let prepared = stage(sink).await?;
    std::fs::write(evidence, serde_json::to_vec(&prepared)?)?;
    Ok(())
}

async fn rebuild(sink: &mut dyn TransactionalStreamSink, evidence: JsonMap) -> BenchResult<()> {
    if stage(sink).await? != evidence {
        return Err("rebuilding the epoch did not reproduce its prepared evidence".into());
    }
    Ok(sink.commit(Epoch::INITIAL, &evidence).await?)
}

async fn recover(sink: &mut dyn TransactionalStreamSink, evidence: JsonMap) -> BenchResult<()> {
    let recovery =
        SinkRecovery::from_parts(Epoch::INITIAL, false, SinkDelivery::Transactional, evidence);
    Ok(sink.recover(&recovery).await?)
}

async fn publish(
    arm: &str,
    sink: &mut dyn TransactionalStreamSink,
    evidence: &Path,
) -> BenchResult<()> {
    let evidence = serde_json::from_slice::<JsonMap>(&std::fs::read(evidence)?)?;
    match arm {
        "rebuild" => rebuild(sink, evidence).await,
        "recover" => recover(sink, evidence).await,
        _ => Err("expected prepare, rebuild, or recover".into()),
    }
}

fn incompressible_mb(seed: u64) -> Vec<u8> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(1024 * 1024);
    for _ in 0..(1024 * 1024 / 8) {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        out.extend_from_slice(&(z ^ (z >> 31)).to_le_bytes());
    }
    out
}

fn large_batch() -> BenchResult<Batch> {
    let buffers = (0..6_u64).map(incompressible_mb).collect::<Vec<_>>();
    let payload = BinaryArray::from_iter_values(buffers.iter().map(Vec::as_slice));
    let record = RecordBatch::try_from_iter([("payload", Arc::new(payload) as ArrayRef)])?;
    let metadata = BatchMetadata::new("bench", 1, JsonMap::new())?;
    Ok(Batch::table(vec![record], metadata)?)
}

async fn publish_large(sink: &mut dyn TransactionalStreamSink, evidence: &Path) -> BenchResult<()> {
    sink.begin_epoch(Epoch::INITIAL).await?;
    sink.write(&large_batch()?).await?;
    let state = sink.pre_commit(Epoch::INITIAL).await?;
    std::fs::write(evidence, serde_json::to_vec(&state)?)?;
    sink.commit(Epoch::INITIAL, &state).await?;
    Ok(())
}

async fn write_large_and_close(
    sink: &mut dyn TransactionalStreamSink,
    evidence: &Path,
) -> BenchResult<()> {
    let outcome = publish_large(sink, evidence).await;
    let closed = sink.close().await;
    outcome?;
    Ok(closed?)
}

async fn publish_large_and_signal(
    sink: &mut dyn TransactionalStreamSink,
    evidence: &Path,
    ready: &Path,
) -> BenchResult<()> {
    write_large_and_close(sink, evidence).await?;
    std::fs::write(ready, b"committed\n")?;
    Ok(())
}

async fn wait_for_marker(path: &Path) -> BenchResult<()> {
    use std::time::Duration;

    tokio::time::timeout(Duration::from_secs(5), async {
        while !path.is_file() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await?;
    Ok(())
}

async fn drop_write_and_wait(
    sink: &mut dyn TransactionalStreamSink,
    ready: &Path,
) -> BenchResult<()> {
    sink.begin_epoch(Epoch::INITIAL).await?;
    let batch = large_batch()?;
    let mut write = Box::pin(sink.write(&batch));
    let held = ready.with_file_name("hold-part");
    tokio::select! {
        result = &mut write => {
            result?;
            return Err("write settled before the response was released".into());
        }
        result = wait_for_marker(&held) => result?,
    }
    drop(write);
    std::fs::write(ready, b"dropped\n")?;
    wait_for_marker(&ready.with_file_name("cleanup")).await?;
    sink.close().await.map_err(Into::into)
}

async fn run(arm: &str, project: &Path, evidence: &Path, ready: &Path) -> BenchResult<()> {
    let mut sink = sink(project).await?;
    if arm == "drop-write" {
        return drop_write_and_wait(sink.as_mut(), ready).await;
    }
    if arm == "publish-large" {
        return publish_large_and_signal(sink.as_mut(), evidence, ready).await;
    }
    if arm == "prepare" {
        prepare(sink.as_mut(), evidence).await?;
    } else {
        publish(arm, sink.as_mut(), evidence).await?;
        std::fs::write(ready, b"committed\n")?;
    }
    sink.close().await.map_err(Into::into)
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> BenchResult<()> {
    // These arguments select the benchmark arm, fixture, and evidence paths.
    let arguments = std::env::args().skip(1).collect::<Vec<_>>(); // nosemgrep: args
    let [arm, project, evidence, ready] = arguments.as_slice() else {
        return Err("usage: s3_manifest_sink_benchmark <prepare|rebuild|recover|publish-large|drop-write> <binding> <evidence> <ready>".into());
    };
    run(arm, project.as_ref(), evidence.as_ref(), ready.as_ref()).await
}
