use super::*;
use calc_flow::{OperatorStateValidation, StreamRuntimeConfig};
use tokio::fs;

fn means(budget: StateBudget) -> StreamExecutionPlan {
    let mean = |size, output| {
        json!({
            "kind": "mean", "primitive_version": 1, "input": "price",
            "frame": {"kind": "rows", "size": size}, "min_periods": size,
            "output": output,
        })
    };
    let spec = serde_json::from_value(json!({
        "configuration_version": 1, "state_layout_version": 1,
        "partition_by": ["entity"], "event_time": "ts", "sequence_by": ["seq"],
        "outputs": [mean(2, "short"), mean(3, "long")],
        "allowed_lateness_micros": 0, "late_policy": {"kind": "error", "scope": "envelope"},
        "value_policy": "stateful_numeric_v1",
    }))
    .unwrap();
    let mut operator = RollingOperator::new("features", schema(), spec).unwrap();
    operator.set_state_budget(budget).unwrap();
    PipelineBuilder::new("paged-means")
        .unwrap()
        .add_node("features", operator)
        .unwrap()
        .compile_stream(
            &UdfRegistry::new().snapshot(),
            &StreamRequirements::default(),
        )
        .unwrap()
}

async fn checkpoint(root: &Path) {
    let (runner, send, mut received) =
        connect_plan(root, &Probe::default(), means(StateBudget::default()));
    let job = runner.start().await.unwrap();
    send.send(()).unwrap();
    assert_eq!(
        values(&receive(&mut received).await, "short"),
        [None, Some(1.5)]
    );
    assert_eq!(job.trigger_checkpoint().await.unwrap(), Epoch::INITIAL);
    assert_eq!(job.cancel().await.state, JobState::Cancelled);
}

fn assert_unopened(probe: &Probe) {
    assert_eq!(probe.sources.load(Ordering::SeqCst), 0);
    assert_eq!(probe.sinks.load(Ordering::SeqCst), 0);
    assert_eq!(probe.writes.load(Ordering::SeqCst), 0);
}

async fn assert_rejected(root: &Path, target: StreamingRunner, probe: &Probe) {
    let report = target.validate_operator_state(root).await.unwrap();
    assert_eq!(
        report.operators["features"],
        OperatorStateValidation::Failed
    );
    assert_unopened(probe);
    assert!(target.start().await.is_err());
}

#[tokio::test]
async fn test_validation_matches_multi_page_restart() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    checkpoint(root).await;
    let probe = Probe::default();
    let (target, send, mut received) = connect_plan(root, &probe, means(StateBudget::default()));
    let report = target.validate_operator_state(root).await.unwrap();
    assert_eq!(report.checkpoint.identity.epoch, Epoch::INITIAL);
    assert!(report.checkpoint.verification.pages >= 2);
    assert_eq!(
        report.operators["features"],
        OperatorStateValidation::Passed
    );
    assert_unopened(&probe);

    let job = target.start().await.unwrap();
    assert_eq!(*probe.cursors.lock().unwrap(), [vec![1]]);
    send.send(()).unwrap();
    let suffix = receive(&mut received).await;
    assert_eq!(values(&suffix, "short"), [Some(1.5), Some(2.0)]);
    assert_eq!(values(&suffix, "long"), [Some(4.0 / 3.0), Some(2.0)]);
    drop(send);
    assert_eq!(job.wait().await.state, JobState::Completed);
}

#[tokio::test]
async fn test_validation_respects_inflight_and_retained_state_limits() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    checkpoint(root).await;
    let probe = Probe::default();
    for (budget, inflight) in [
        (StateBudget::default(), 1),
        (StateBudget::new(1, 1 << 20).unwrap(), 1 << 20),
    ] {
        let (target, _send, _received) = connect_plan(root, &probe, means(budget));
        let target = target
            .with_runtime_config(StreamRuntimeConfig {
                checkpoint_inflight_max_bytes: inflight,
                ..StreamRuntimeConfig::default()
            })
            .unwrap();
        assert_rejected(root, target, &probe).await;
    }
}

const HEADER_BYTES: usize = b"CFST4\0".len() + 1 + size_of::<u64>();

async fn read_index(root: &Path, handle: &serde_json::Value) -> (Vec<u8>, serde_json::Value) {
    let path = root
        .join("manifests")
        .join(handle["relative_path"].as_str().unwrap());
    let bytes = fs::read(path).await.unwrap();
    let index = serde_json::from_slice(&bytes[HEADER_BYTES..]).unwrap();
    (bytes, index)
}

#[tokio::test]
async fn test_corrupt_page_fails_verification_even_with_no_room_to_decode() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    checkpoint(root).await;
    let probe = Probe::default();
    let (target, _send, _received) = connect_plan(root, &probe, means(StateBudget::default()));
    let target = target
        .with_runtime_config(StreamRuntimeConfig {
            checkpoint_inflight_max_bytes: 1,
            ..StreamRuntimeConfig::default()
        })
        .unwrap();
    let (_, saved) = manifest(root).await;
    let handle = &saved["operators"]["features"]["partitions"][0]["root"];
    let (_, index) = read_index(root, handle).await;
    let page = root.join("manifests").join(
        index["pages"][1]["handle"]["relative_path"]
            .as_str()
            .unwrap(),
    );
    let mut bytes = fs::read(&page).await.unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(page, bytes).await.unwrap();
    let error = target.validate_operator_state(root).await.unwrap_err();
    assert!(error.to_string().contains("checksum differs"), "{error}");
    assert_unopened(&probe);
}

#[tokio::test]
async fn test_verified_incompatible_layout_fails_validation_and_startup() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    checkpoint(root).await;
    let (path, mut saved) = manifest(root).await;
    let entry = &mut saved["operators"]["features"];
    let handle = &mut entry["partitions"][0]["root"];
    let relative = handle["relative_path"].as_str().unwrap();
    let (mut bytes, mut index) = read_index(root, handle).await;
    // Keep the v4 header and body length intact. Re-sign the index, metadata
    // and manifest so only the Rolling decoder can detect the layout change.
    let body = &mut bytes[HEADER_BYTES..];
    let metadata = &mut index["rolling"]["metadata"];
    assert_eq!(metadata["state_layout_version"], 7);
    metadata["state_layout_version"] = json!(9);
    let fingerprint = Sha256::digest(calc_flow::canonical_json(metadata).unwrap());
    body.copy_from_slice(calc_flow::canonical_json(&index).unwrap().as_bytes());
    let digest = hex::encode(Sha256::digest(&bytes));
    let updated = relative.replace(handle["sha256"].as_str().unwrap(), &digest);
    fs::write(root.join("manifests").join(&updated), bytes)
        .await
        .unwrap();
    handle["relative_path"] = json!(updated);
    handle["sha256"] = json!(digest);
    entry["state_fingerprint"] = json!(hex::encode(fingerprint));
    write_signed_manifest(path, saved).await;

    let probe = Probe::default();
    let (target, _send, _received) = connect_plan(root, &probe, means(StateBudget::default()));
    assert_rejected(root, target, &probe).await;
}

#[tokio::test]
async fn test_unexpected_output_frontier_fails_validation_and_startup() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    checkpoint(root).await;
    let (path, mut saved) = manifest(root).await;
    saved["operators"]["features"]["output_frontier"] = json!(1);
    write_signed_manifest(path, saved).await;
    let probe = Probe::default();
    let (target, _send, _received) = connect_plan(root, &probe, means(StateBudget::default()));
    assert_rejected(root, target, &probe).await;
}

#[tokio::test]
async fn test_opaque_rolling_is_not_covered() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    complete(root, &Probe::default(), true).await;
    let probe = Probe::default();
    let (target, _send, _received) = connect(root, &probe);
    let report = target.validate_operator_state(root).await.unwrap();
    assert_eq!(
        report.operators["features"],
        OperatorStateValidation::NotCovered
    );
    assert_unopened(&probe);
}
