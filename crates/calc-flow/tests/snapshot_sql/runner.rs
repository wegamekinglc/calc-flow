use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use calc_flow::{
    Batch, Cursor, EdgeBudget, JobState, JsonMap, ManagedCheckpointRuntime,
    NativeWatermarkCapability, OperatorStateValidation, PipelineBuilder, ReplayPositioning, Result,
    SinkBinding, SourceBinding, SourceCapabilities, SourceDeliveryCapability, SourceEvent,
    SourceSchema, StateBudget, StreamRequirements, StreamRuntimeConfig, StreamSink, StreamSource,
    StreamingRunner, UdfRegistrySnapshot, canonical_json,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::{Notify, mpsc};

use super::support::*;

struct Source {
    events: mpsc::UnboundedReceiver<SourceEvent>,
    ended: Arc<Notify>,
    opened: Arc<AtomicUsize>,
}

#[async_trait::async_trait]
impl StreamSource for Source {
    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            replay_positioning: ReplayPositioning::ExactPauseReportAndSeek,
            delivery: SourceDeliveryCapability::Lossless,
            max_batch_rows: 10,
            max_batch_bytes: 1 << 20,
            schema: SourceSchema::DynamicOrUnknown,
            native_watermarks: NativeWatermarkCapability::NeverEmits,
        }
    }
    async fn open(&mut self, _cursor: Option<Cursor>) -> Result<()> {
        self.opened.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        let event = self.events.recv().await;
        if event.is_none() {
            self.ended.notify_one();
        }
        Ok(event)
    }
    async fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

struct Sink(mpsc::UnboundedSender<Batch>);
#[async_trait::async_trait]
impl StreamSink for Sink {
    async fn open(&mut self) -> Result<()> {
        Ok(())
    }
    async fn write(&mut self, batch: &Batch) -> Result<()> {
        self.0.send(batch.clone()).unwrap();
        Ok(())
    }
    async fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

fn source() -> (mpsc::UnboundedSender<SourceEvent>, Source) {
    let (tx, events) = mpsc::unbounded_channel();
    (
        tx,
        Source {
            events,
            ended: Arc::new(Notify::new()),
            opened: Arc::new(AtomicUsize::new(0)),
        },
    )
}

fn data(values: &[i64], sequence: u64) -> SourceEvent {
    SourceEvent::Data {
        batch: batch(&[values]),
        cursor: Cursor::unbound(sequence.to_be_bytes().to_vec(), JsonMap::new()).unwrap(),
    }
}

async fn runner(
    root: &Path,
    p: Source,
    q: Source,
    sink: mpsc::UnboundedSender<Batch>,
    edge: EdgeBudget,
) -> StreamingRunner {
    let plan = PipelineBuilder::new("snapshot-recovery")
        .unwrap()
        .add_node("valuation", operator(QUERY).await)
        .unwrap()
        .compile_stream(
            &UdfRegistrySnapshot::default(),
            &StreamRequirements::default(),
        )
        .unwrap();
    StreamingRunner::new(
        plan,
        BTreeMap::from([
            (
                "p".into(),
                SourceBinding::new(p).with_watermark_policy(calc_flow::WatermarkPolicy::Disabled {
                    idle_timeout: None,
                }),
            ),
            (
                "q".into(),
                SourceBinding::new(q).with_watermark_policy(calc_flow::WatermarkPolicy::Disabled {
                    idle_timeout: None,
                }),
            ),
        ]),
        BTreeMap::from([(
            "output".into(),
            vec![SinkBinding::ordinary("sink", Sink(sink)).unwrap()],
        )]),
        ManagedCheckpointRuntime::new(root).unwrap(),
    )
    .unwrap()
    .with_runtime_config(StreamRuntimeConfig {
        edge_budget: edge,
        ..StreamRuntimeConfig::default()
    })
    .unwrap()
}

fn assert_batch(actual: &Batch, expected: &Batch) {
    use datafusion::arrow::compute::concat_batches;
    let a = actual.table_payload().unwrap();
    let e = expected.table_payload().unwrap();
    assert_eq!(
        concat_batches(a.schema(), a.batches()).unwrap(),
        concat_batches(e.schema(), e.batches()).unwrap()
    );
}

#[tokio::test]
async fn test_managed_eof_updates_repeated_checkpoints_live_and_terminal_restore() {
    tokio::time::timeout(Duration::from_secs(20), async {
        let directory = tempfile::tempdir().unwrap();
        let (p_tx, p) = source();
        let ended = p.ended.clone();
        let (q_tx, q) = source();
        let (sink, mut output) = mpsc::unbounded_channel();
        p_tx.send(data(&[1, 2], 1)).unwrap();
        drop(p_tx);
        q_tx.send(data(&[1], 1)).unwrap();
        let first = runner(directory.path(), p, q, sink, EdgeBudget::default())
            .await
            .start()
            .await
            .unwrap();
        assert_batch(
            &output.recv().await.unwrap(),
            &oracle(QUERY, batch(&[&[1, 2]]), batch(&[&[1]])).await,
        );
        ended.notified().await;
        q_tx.send(SourceEvent::Idle).unwrap();
        q_tx.send(data(&[2], 2)).unwrap();
        assert_batch(
            &output.recv().await.unwrap(),
            &oracle(QUERY, batch(&[&[1, 2]]), batch(&[&[2]])).await,
        );
        let epoch = first.trigger_checkpoint().await.unwrap();
        assert_eq!(
            first.trigger_checkpoint().await.unwrap(),
            epoch.next().unwrap()
        );
        first.cancel().await;
        drop(q_tx);

        let (p_tx, p) = source();
        drop(p_tx);
        let p_opened = p.opened.clone();
        let (q_tx, q) = source();
        q_tx.send(data(&[1, 1], 3)).unwrap();
        drop(q_tx);
        let (sink, mut output) = mpsc::unbounded_channel();
        let resumed = runner(directory.path(), p, q, sink, EdgeBudget::default()).await;
        let report = resumed
            .validate_operator_state(directory.path())
            .await
            .unwrap();
        assert_eq!(
            report.operators["valuation"],
            OperatorStateValidation::Passed
        );
        let second = resumed.start().await.unwrap();
        assert_batch(
            &output.recv().await.unwrap(),
            &oracle(QUERY, batch(&[&[1, 2]]), batch(&[&[1, 1]])).await,
        );
        assert_eq!(second.wait().await.state, JobState::Completed);
        assert_eq!(
            p_opened.load(Ordering::SeqCst),
            0,
            "ended input must not reopen"
        );

        let (p_tx, p) = source();
        drop(p_tx);
        let (q_tx, q) = source();
        drop(q_tx);
        let p_opened = p.opened.clone();
        let q_opened = q.opened.clone();
        let (sink, mut output) = mpsc::unbounded_channel();
        let terminal = runner(directory.path(), p, q, sink, EdgeBudget::default())
            .await
            .start()
            .await
            .unwrap();
        assert_eq!(terminal.wait().await.state, JobState::Completed);
        assert_eq!(
            p_opened.load(Ordering::SeqCst) + q_opened.load(Ordering::SeqCst),
            0
        );
        assert!(
            output.try_recv().is_err(),
            "terminal restore does not replay output"
        );
    })
    .await
    .expect("snapshot managed recovery timed out");
}

#[tokio::test]
async fn test_native_oversized_input_fails_without_partial_snapshot_output() {
    let directory = tempfile::tempdir().unwrap();
    let (p_tx, p) = source();
    let (q_tx, q) = source();
    p_tx.send(data(&[1, 2], 1)).unwrap();
    drop(p_tx);
    q_tx.send(data(&[1], 1)).unwrap();
    drop(q_tx);
    let (sink, mut output) = mpsc::unbounded_channel();
    let result = runner(
        directory.path(),
        p,
        q,
        sink,
        EdgeBudget::new(1, 1 << 20).unwrap(),
    )
    .await
    .start()
    .await;
    assert!(
        result.is_err(),
        "source capability exceeds the entire-message edge budget"
    );
    assert!(output.try_recv().is_err());
}

async fn partial_runner(root: &Path) -> StreamingRunner {
    let (tx, p) = source();
    tx.send(data(&[1, 2], 1)).unwrap();
    let (_, q) = source();
    runner(
        root,
        p,
        q,
        mpsc::unbounded_channel().0,
        EdgeBudget::default(),
    )
    .await
}

#[tokio::test]
async fn test_offline_validation_respects_target_budgets_before_real_restore() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let job = partial_runner(root).await.start().await.unwrap();
    assert_eq!(job.wait().await.state, JobState::Completed);

    for budget in [
        StateBudget::new(1, 1 << 20).unwrap(),
        StateBudget::new(10, 1).unwrap(),
    ] {
        let target = partial_runner(root)
            .await
            .with_runtime_config(StreamRuntimeConfig {
                sql_snapshot_state_budget: Some(budget),
                ..StreamRuntimeConfig::default()
            })
            .unwrap();
        let report = target.validate_operator_state(root).await.unwrap();
        assert!(report.checkpoint.identity.runtime_config_changed);
        assert_eq!(
            report.operators["valuation"],
            OperatorStateValidation::Failed
        );
        assert!(target.start().await.is_err());
    }

    let target = partial_runner(root).await;
    let report = target.validate_operator_state(root).await.unwrap();
    assert_eq!(
        report.operators["valuation"],
        OperatorStateValidation::Passed
    );
    assert_eq!(
        target.start().await.unwrap().wait().await.state,
        JobState::Completed
    );
}

fn digest(value: &Value) -> String {
    hex::encode(Sha256::digest(canonical_json(value).unwrap()))
}

fn write_manifest(path: &Path, mut manifest: Value) -> String {
    manifest
        .as_object_mut()
        .unwrap()
        .remove("manifest_fingerprint");
    manifest["manifest_fingerprint"] = json!(digest(&manifest));
    let bytes = canonical_json(&manifest).unwrap();
    fs::write(path, &bytes).unwrap();
    bytes
}

#[tokio::test]
async fn test_offline_validation_rejects_active_ingress_after_all_sources_ended() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let job = partial_runner(root).await.start().await.unwrap();
    assert_eq!(job.wait().await.state, JobState::Completed);
    let path = root.join("manifests/lineage/manifests/epoch-1.json");
    let mut manifest: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert!(
        manifest["sources"]
            .as_object()
            .unwrap()
            .values()
            .all(|s| s["ended"] == true)
    );
    let state = &mut manifest["operators"]["valuation"]["progress"]["p"]["state"];
    assert_eq!(state, "ended");
    *state = json!("active");
    let bytes = write_manifest(&path, manifest);

    let target = partial_runner(root).await;
    target.preflight_verified_checkpoint(root).await.unwrap();
    let offline = target.validate_operator_state(root).await;
    assert_eq!(fs::read_to_string(&path).unwrap(), bytes);
    let error = target
        .start()
        .await
        .expect_err("startup must reject the inconsistent manifest");
    assert!(matches!(&error, calc_flow::CalcFlowError::Streaming(inner)
        if inner.category() == calc_flow::StreamingErrorCategory::CheckpointMismatch));
    assert!(
        matches!(&offline, Err(calc_flow::CalcFlowError::CheckpointMismatch { message })
            if message.contains("source and operator end states disagree")),
        "offline: {offline:?}, startup: {error:?}"
    );
}

#[tokio::test]
async fn test_offline_validation_detects_incompatible_checksummed_layout() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let job = partial_runner(root).await.start().await.unwrap();
    assert_eq!(job.wait().await.state, JobState::Completed);
    let path = root.join("manifests/lineage/manifests/epoch-1.json");
    let manifest: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    for key in ["__calc_flow_operator_state_version", "snapshot_sql_layout"] {
        let mut edited = manifest.clone();
        let entry = &mut edited["operators"]["valuation"];
        let metadata = &mut entry["inline_metadata"];
        assert!(metadata[key].is_u64());
        metadata[key] = json!(99);
        entry["state_fingerprint"] = json!(digest(metadata));
        let bytes = write_manifest(&path, edited);

        let target = partial_runner(root).await;
        let verified = target.preflight_verified_checkpoint(root).await.unwrap();
        let result = target.validate_operator_state(root).await;
        if key == "snapshot_sql_layout" {
            let report = result.unwrap();
            assert_eq!(report.checkpoint, verified);
            assert_eq!(
                report.operators["valuation"],
                OperatorStateValidation::Failed
            );
        } else {
            assert!(matches!(
                result,
                Err(calc_flow::CalcFlowError::CheckpointMismatch { .. })
            ));
        }
        assert_eq!(fs::read_to_string(&path).unwrap(), bytes);
        assert!(
            target.start().await.is_err(),
            "real restore accepted {key}=99"
        );
    }
}
