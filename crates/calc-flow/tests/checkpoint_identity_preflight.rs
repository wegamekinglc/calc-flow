use std::{collections::BTreeMap, fs, path::Path, sync::Arc, time::Duration};

use async_trait::async_trait;
use calc_flow::{
    Batch, BatchMetadata, CalcFlowError, Cursor, Epoch, ManagedCheckpointRuntime,
    NativeWatermarkCapability, ProjectSpec, ProviderRegistry, ReplayPositioning, Result,
    SinkBinding, SourceBinding, SourceBoundedness, SourceCapabilities, SourceDeliveryCapability,
    SourceEvent, SourceHistorySpec, SourceSchema, StreamRequirements, StreamRuntimeConfig,
    StreamSink, StreamSource, StreamingRunner, UdfRegistry, WatermarkPolicy, canonical_json,
    compile_stream_project_graph,
};
use datafusion::arrow::{
    array::Int64Array,
    datatypes::{DataType, Field, Schema},
    record_batch::RecordBatch,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

struct TestConnector {
    allow_callbacks: bool,
}

impl TestConnector {
    fn check_callback(&self) {
        assert!(
            self.allow_callbacks,
            "identity preflight called a connector"
        );
    }
}

#[async_trait]
impl StreamSource for TestConnector {
    fn boundedness(&self) -> SourceBoundedness {
        self.check_callback();
        SourceBoundedness::Unknown
    }

    fn capabilities(&self) -> SourceCapabilities {
        self.check_callback();
        SourceCapabilities {
            replay_positioning: ReplayPositioning::ExactPauseReportAndSeek,
            delivery: SourceDeliveryCapability::Lossless,
            max_batch_rows: 1,
            max_batch_bytes: 1024,
            schema: SourceSchema::DynamicOrUnknown,
            native_watermarks: NativeWatermarkCapability::NeverEmits,
        }
    }

    fn history_spec(&self) -> Option<SourceHistorySpec> {
        self.check_callback();
        None
    }

    async fn open(&mut self, _cursor: Option<Cursor>) -> Result<()> {
        self.check_callback();
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        self.check_callback();
        Ok(None)
    }

    async fn close(&mut self) -> Result<()> {
        self.check_callback();
        Ok(())
    }
}

#[async_trait]
impl StreamSink for TestConnector {
    async fn open(&mut self) -> Result<()> {
        self.check_callback();
        Ok(())
    }

    async fn write(&mut self, _batch: &Batch) -> Result<()> {
        self.check_callback();
        Ok(())
    }

    async fn close(&mut self) -> Result<()> {
        self.check_callback();
        Ok(())
    }
}

fn runner(root: &Path, sink_id: &str, allow_callbacks: bool) -> StreamingRunner {
    let project: ProjectSpec = serde_json::from_value(json!({
        "format_version": 3,
        "id": "identity-preflight",
        "name": "Identity preflight",
        "runtime": {"mode": "stream", "options": {}},
        "graph": {
            "name": "identity-preflight",
            "nodes": [{
                "id": "merge",
                "operator": {"kind": "union"},
                "input_ports": [
                    {"name": "input", "kind": "table"},
                    {"name": "weights", "kind": "table"}
                ]
            }]
        },
        "static_inputs": [{
            "name": "weights",
            "kind": "table",
            "mutability": "static",
            "schema": [{"name": "factor", "data_type": "int64", "nullable": false}]
        }]
    }))
    .unwrap();
    let plan = compile_stream_project_graph(
        &project,
        &ProviderRegistry::default(),
        &UdfRegistry::new().snapshot(),
        &StreamRequirements::default(),
    )
    .unwrap();
    let source = SourceBinding::new(TestConnector { allow_callbacks })
        .with_watermark_policy(WatermarkPolicy::Disabled { idle_timeout: None });
    let sink = SinkBinding::ordinary(sink_id, TestConnector { allow_callbacks }).unwrap();
    StreamingRunner::new(
        plan,
        BTreeMap::from([("input".into(), source)]),
        BTreeMap::from([("output".into(), vec![sink])]),
        ManagedCheckpointRuntime::new(root).unwrap(),
    )
    .unwrap()
    .with_static_inputs(static_weights(1))
    .unwrap()
}

fn static_weights(factor: i64) -> BTreeMap<String, Batch> {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "factor",
        DataType::Int64,
        false,
    )]));
    let rows =
        RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(vec![factor]))]).unwrap();
    let batch = Batch::table(vec![rows], BatchMetadata::default()).unwrap();
    BTreeMap::from([("weights".into(), batch)])
}

const MANIFESTS: &str = "manifests/lineage/manifests";

async fn capture_manifest(root: &Path) -> Vec<u8> {
    let job = runner(root, "archive", true).start().await.unwrap();
    let outcome = tokio::time::timeout(Duration::from_secs(10), job.wait())
        .await
        .unwrap();
    assert_eq!(outcome.completed_epoch, Some(Epoch::INITIAL), "{outcome:?}");
    fs::read(root.join(MANIFESTS).join("epoch-1.json")).unwrap()
}

fn rewrite_manifest(mut manifest: Value, epoch: u64) -> String {
    manifest["epoch"] = json!(epoch);
    manifest
        .as_object_mut()
        .unwrap()
        .remove("manifest_fingerprint");
    let fingerprint = Sha256::digest(canonical_json(&manifest).unwrap());
    manifest["manifest_fingerprint"] = json!(hex::encode(fingerprint));
    canonical_json(&manifest).unwrap()
}

#[tokio::test]
async fn checks_manifest_only_root_without_calling_connectors_or_leaving_files() {
    fn require_send<F: Send>(future: F) -> F {
        future
    }

    let dir = tempfile::tempdir().unwrap();
    let manifest = capture_manifest(&dir.path().join("source")).await;
    let offline = dir.path().join("offline");
    let manifests = offline.join(MANIFESTS);
    fs::create_dir_all(&manifests).unwrap();
    let path = manifests.join("epoch-1.json");
    fs::write(&path, &manifest).unwrap();
    let configured = dir.path().join("target");
    let target = runner(&configured, "archive", false);

    let report = require_send(target.preflight_checkpoint(&offline))
        .await
        .unwrap();
    assert_eq!(report.epoch, Epoch::INITIAL);
    assert_eq!(report.next_epoch, Epoch::INITIAL.next().unwrap());
    assert!(!report.runtime_config_changed);

    let validation = require_send(target.validate_operator_state(&offline))
        .await
        .unwrap();
    assert_eq!(validation.checkpoint.identity, report);
    assert_eq!(
        validation.operators,
        BTreeMap::from([(
            "merge".into(),
            calc_flow::OperatorStateValidation::NotCovered
        )])
    );

    let tuned = target
        .with_runtime_config(StreamRuntimeConfig {
            checkpoint_interval: Duration::from_secs(30),
            ..StreamRuntimeConfig::default()
        })
        .unwrap();
    let report = tuned.preflight_checkpoint(&offline).await.unwrap();
    assert!(report.runtime_config_changed);
    assert!(!configured.exists());
    assert_eq!(fs::read_dir(&offline).unwrap().count(), 1);
    assert_eq!(fs::read_dir(offline.join("manifests")).unwrap().count(), 1);
    assert_eq!(fs::read_dir(manifests).unwrap().count(), 1);
    assert_eq!(fs::read(path).unwrap(), manifest);
}

#[tokio::test]
async fn rejects_a_different_sink_binding_id() {
    let dir = tempfile::tempdir().unwrap();
    capture_manifest(dir.path()).await;
    let target = runner(dir.path(), "private-other-sink", false);

    let error = target.preflight_checkpoint(dir.path()).await.unwrap_err();

    assert!(matches!(error, CalcFlowError::CheckpointMismatch { .. }));
    assert!(!error.to_string().contains("private-other-sink"));
    assert!(matches!(
        target.validate_operator_state(dir.path()).await,
        Err(CalcFlowError::CheckpointMismatch { .. })
    ));
}

#[tokio::test]
async fn rejects_changed_static_inputs_without_reporting_their_digests() {
    let dir = tempfile::tempdir().unwrap();
    let saved = capture_manifest(dir.path()).await;
    let saved: Value = serde_json::from_slice(&saved).unwrap();
    let digest = saved["static_inputs"]["weights"]["sha256"]
        .as_str()
        .unwrap();
    let target = runner(dir.path(), "archive", false)
        .with_static_inputs(static_weights(2))
        .unwrap();

    let error = target.preflight_checkpoint(dir.path()).await.unwrap_err();

    assert!(matches!(error, CalcFlowError::CheckpointMismatch { .. }));
    assert!(!error.to_string().contains(digest));
}

#[tokio::test]
async fn rejects_an_incompatible_retained_epoch_even_when_the_latest_matches() {
    let dir = tempfile::tempdir().unwrap();
    let bytes = capture_manifest(dir.path()).await;
    let mut checkpoint: Value = serde_json::from_slice(&bytes).unwrap();
    let manifests = dir.path().join(MANIFESTS);
    fs::write(
        manifests.join("epoch-2.json"),
        rewrite_manifest(checkpoint.clone(), 2),
    )
    .unwrap();
    let target = runner(dir.path(), "archive", false);
    let report = target.preflight_checkpoint(dir.path()).await.unwrap();
    assert_eq!(report.epoch.as_u64(), 2);

    checkpoint["pipeline_name"] = json!("private-other-pipeline");
    fs::write(
        manifests.join("epoch-1.json"),
        rewrite_manifest(checkpoint, 1),
    )
    .unwrap();

    let error = target.preflight_checkpoint(dir.path()).await.unwrap_err();
    let CalcFlowError::CheckpointMismatch { message } = error else {
        panic!("unexpected error: {error}");
    };
    assert!(message.contains("epoch 1"));
    assert!(!message.contains("private-other-pipeline"));
}

#[tokio::test]
async fn rejects_a_legacy_root_without_reading_its_payload() {
    let dir = tempfile::tempdir().unwrap();
    let manifests = dir.path().join("manifests");
    fs::create_dir(&manifests).unwrap();
    fs::write(manifests.join("manifest-0001.json"), "private-legacy-data").unwrap();

    let target = runner(dir.path(), "archive", false);
    let error = target.preflight_checkpoint(dir.path()).await.unwrap_err();

    assert!(matches!(
        error,
        CalcFlowError::UnsupportedVersion {
            expected: 4,
            found: 3
        }
    ));
}
