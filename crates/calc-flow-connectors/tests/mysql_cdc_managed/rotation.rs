use super::*;
use calc_flow::{
    CalcFlowError, ConnectorIdentity, Cursor, SecretHandle, SecretReference, SecretResolver,
    SourceEvent,
};

fn following(output: &Path) -> ProjectSpec {
    let mut spec = project(RESTORE_TABLE, output);
    spec.sources[0]
        .options
        .insert("follow_rotation".into(), json!(true));
    spec
}

async fn rotate(writer: &mut Conn) -> Cut {
    writer
        .query_drop("CALL calcflow.rotate_cdc_binlog()")
        .await
        .unwrap();
    observed_cut(writer).await
}

fn assert_checkpoint(state: &Path, epoch: Epoch, cut: &Cut, sequence: u64) {
    let bytes = std::fs::read(checkpoint_file(state, epoch)).unwrap();
    assert_eq!(&checkpoint_cut(&bytes, RESTORE_TABLE), cut);
    let manifest: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        manifest["sources"]["input"]["cursor"]["payload"]["sequence"],
        sequence
    );
}

async fn wait_for_heartbeats(job: &StreamingJob) {
    let polls = job.status().sources["input"].polls;
    loop {
        let status = job.status();
        assert!(status.terminal_cause.is_none(), "{status:?}");
        let input = &status.sources["input"];
        assert_eq!(input.data_batches, 0);
        if input.polls >= polls + 2 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test]
#[ignore = "requires a dedicated TLS MySQL 8.4 server and CALC_FLOW_CONNECTOR_CONTAINERS=1"]
async fn test_managed_mysql_cdc_follows_rotation_between_transactions() {
    let _guard = SERVICE_GATE.lock().await;
    tokio::time::timeout(TEST_LIMIT, recover_across_rotation())
        .await
        .unwrap();
}

async fn recover_across_rotation() {
    let mut writer = writer().await;
    let initial = initial_rows(&mut writer).await;
    let root = tempfile::tempdir().unwrap();
    let state = root.path().join("state");
    let output = root.path().join("output");
    let spec = following(&output);
    let snapshot = start(&spec, &state).await;
    wait_for_rows(&snapshot, 2).await;
    let first = snapshot.trigger_checkpoint().await.unwrap();
    cancel_at(&snapshot, first).await;
    assert_checkpoint(&state, first, &initial, 1);
    assert_eq!(changes(&epoch_dir(&output, first)), snapshot_rows());
    let changed = runner(&project(RESTORE_TABLE, &output), &state);
    assert!(matches!(
        changed.preflight_checkpoint(&state).await,
        Err(CalcFlowError::CheckpointMismatch { .. })
    ));

    // Restart before rotation. Two consecutive files without a commit must
    // leave the old cursor intact even while the first transaction is open.
    let idle = start(&spec, &state).await;
    rotate(&mut writer).await;
    let rotated = rotate(&mut writer).await;
    assert_eq!(initial.uuid, rotated.uuid);
    assert_ne!(initial.file, rotated.file);
    begin_transaction(&mut writer, FIRST_TRANSACTION).await;
    wait_for_heartbeats(&idle).await;
    let prior = idle.trigger_checkpoint().await.unwrap();
    cancel_at(&idle, prior).await;
    assert_checkpoint(&state, prior, &initial, 1);
    assert!(changes(&epoch_dir(&output, prior)).is_empty());

    // Reopen from the old file before COMMIT and cancel after delivery.
    let live = start(&spec, &state).await;
    wait_for_heartbeats(&live).await;
    writer.query_drop("COMMIT").await.unwrap();
    let committed = observed_cut(&mut writer).await;
    assert_eq!(committed.file, rotated.file);
    wait_for_rows(&live, 3).await;
    cancel_at(&live, prior).await;
    assert!(!checkpoint_file(&state, prior.next().unwrap()).exists());
    assert!(!epoch_dir(&output, prior.next().unwrap()).exists());

    let replay = start(&spec, &state).await;
    wait_for_rows(&replay, 3).await;
    let saved = replay.trigger_checkpoint().await.unwrap();
    cancel_at(&replay, saved).await;
    assert_checkpoint(&state, saved, &committed, 2);
    assert_eq!(changes(&epoch_dir(&output, saved)), first_changes());

    let next = second_transaction(&mut writer).await;
    let resumed = start(&spec, &state).await;
    wait_for_rows(&resumed, 3).await;
    let last = resumed.trigger_checkpoint().await.unwrap();
    cancel_at(&resumed, last).await;
    assert_checkpoint(&state, last, &next, 3);
    assert_eq!(changes(&epoch_dir(&output, last)), second_changes());
    drop_table(&mut writer, RESTORE_TABLE).await;
}

#[tokio::test]
#[ignore = "requires a dedicated TLS MySQL 8.4 server and CALC_FLOW_CONNECTOR_CONTAINERS=1"]
async fn test_managed_mysql_cdc_stops_at_rotation_by_default() {
    let _guard = SERVICE_GATE.lock().await;
    tokio::time::timeout(TEST_LIMIT, async {
        let mut writer = writer().await;
        let initial = initial_rows(&mut writer).await;
        let root = tempfile::tempdir().unwrap();
        let state = root.path().join("state");
        let output = root.path().join("output");
        let job = start(&project(RESTORE_TABLE, &output), &state).await;
        wait_for_rows(&job, 2).await;
        let first = job.trigger_checkpoint().await.unwrap();
        rotate(&mut writer).await;
        assert_source_failure(&job, first).await;
        assert_checkpoint(&state, first, &initial, 1);
        assert!(!checkpoint_file(&state, first.next().unwrap()).exists());
        assert!(matches!(
            runner(&following(&output), &state)
                .preflight_checkpoint(&state)
                .await,
            Err(CalcFlowError::CheckpointMismatch { .. })
        ));
        drop_table(&mut writer, RESTORE_TABLE).await;
    })
    .await
    .unwrap();
}

struct FixtureSecrets;

impl SecretResolver for FixtureSecrets {
    fn resolve(&self, reference: &SecretReference) -> calc_flow::Result<SecretHandle> {
        let key = match reference.key.as_str() {
            "url" => TEST_URL,
            "tls_ca" => TEST_CA,
            _ => panic!("unexpected secret slot"),
        };
        Ok(SecretHandle::from_bytes(
            std::env::var(key).unwrap().as_bytes(),
        ))
    }
}

#[tokio::test]
#[ignore = "requires a dedicated TLS MySQL 8.4 server and CALC_FLOW_CONNECTOR_CONTAINERS=1"]
async fn test_mysql_cdc_never_skips_a_missing_file_or_changed_server() {
    let _guard = SERVICE_GATE.lock().await;
    tokio::time::timeout(TEST_LIMIT, reject_invalid_cuts())
        .await
        .unwrap();
}

async fn reject_invalid_cuts() {
    let mut writer = writer().await;
    initial_rows(&mut writer).await;
    let root = tempfile::tempdir().unwrap();
    let mut registry = ConnectorRegistry::new();
    register_mysql_cdc_connector(&mut registry).unwrap();
    let identity = ConnectorIdentity::new("calc-flow-connectors", "mysql-cdc", "1.0.0").unwrap();
    let factory = registry.snapshot().resolve_source(&identity).unwrap();
    let options = &following(root.path()).sources[0].options;
    let mut source = factory.open(options, &FixtureSecrets).await.unwrap();
    source.open(None).await.unwrap();
    let Some(SourceEvent::Data { cursor, .. }) = source.next().await.unwrap() else {
        panic!("expected an initial snapshot");
    };
    source.close().await.unwrap();
    rotate(&mut writer).await;
    for (field, value) in [
        ("file", "missing.000001"),
        ("server_uuid", "00000000-0000-0000-0000-000000000001"),
    ] {
        let mut payload = cursor.payload().clone();
        payload.insert(field.into(), json!(value));
        let invalid = Cursor::unbound(cursor.order().to_vec(), payload).unwrap();
        assert!(source.open(Some(invalid)).await.is_err(), "{field}");
        assert!(source.next().await.is_err());
    }
    source.open(Some(cursor)).await.unwrap();
    assert!(matches!(
        source.next().await.unwrap(),
        Some(SourceEvent::Idle)
    ));
    source.close().await.unwrap();
    drop_table(&mut writer, RESTORE_TABLE).await;
}
