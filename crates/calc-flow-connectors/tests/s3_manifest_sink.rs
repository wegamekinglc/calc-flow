#![cfg(feature = "s3")]

use std::sync::Arc;

use arrow::array::Int64Array;
use arrow::record_batch::RecordBatch;
use calc_flow::{
    Batch, BatchMetadata, ConnectorIdentity, ConnectorRegistry, EnvironmentSecretResolver, Epoch,
    JsonMap, SecretHandle, SecretReference, SecretResolver, SecretResolverKind, SinkDelivery,
    SinkRecovery, TransactionalStreamSink,
};
use calc_flow_connectors::register_file_connectors;
use serde_json::{Value, json};

fn fixture() -> Option<Value> {
    let path = std::env::var("CALC_FLOW_S3_TEST_FIXTURE").ok()?;
    let bytes = std::fs::read(path).expect("read versioned bucket fixture");
    Some(serde_json::from_slice(&bytes).expect("decode versioned bucket fixture"))
}

struct Secrets;
impl SecretResolver for Secrets {
    fn resolve(&self, reference: &SecretReference) -> calc_flow::Result<SecretHandle> {
        let key = match reference.key.as_str() {
            "access_key_id" => "S3_TEST_ACCESS_KEY_ID",
            "secret_access_key" => "S3_TEST_SECRET_ACCESS_KEY",
            _ => unreachable!("unexpected fixture credential slot"),
        };
        EnvironmentSecretResolver
            .resolve(&SecretReference::new(SecretResolverKind::Environment, key)?)
    }
}

fn options(fixture: &Value, prefix: &str) -> JsonMap {
    serde_json::from_value(json!({
        "bucket":fixture["bucket"],
        "endpoint":fixture["endpoint"],
        "prefix":prefix,
        "lineage":"s3-manifest-test",
    }))
    .unwrap()
}

async fn sink(options: &JsonMap) -> Box<dyn TransactionalStreamSink> {
    let mut registry = ConnectorRegistry::new();
    register_file_connectors(&mut registry).unwrap();
    let identity = ConnectorIdentity::new("calc-flow-connectors", "s3", "1.0.0").unwrap();
    let factory = registry.snapshot().resolve_sink(&identity).unwrap();
    let mut sink = factory
        .open_transactional(options, &Secrets)
        .await
        .unwrap()
        .unwrap();
    sink.open().await.unwrap();
    sink
}

fn batch(values: Vec<i64>) -> Batch {
    let record =
        RecordBatch::try_from_iter([("id", Arc::new(Int64Array::from(values)) as _)]).unwrap();
    Batch::table(
        vec![record],
        BatchMetadata::new("input", 1, JsonMap::new()).unwrap(),
    )
    .unwrap()
}

async fn prepare(sink: &mut dyn TransactionalStreamSink, numbers: Vec<i64>) -> JsonMap {
    sink.begin_epoch(Epoch::INITIAL).await.unwrap();
    sink.write(&batch(numbers)).await.unwrap();
    sink.pre_commit(Epoch::INITIAL).await.unwrap()
}

fn fresh_prefix() -> (tempfile::TempDir, String) {
    let directory = tempfile::tempdir().unwrap();
    let name = directory.path().file_name().unwrap().to_string_lossy();
    let prefix = format!("sink-tests/{name}");
    (directory, prefix)
}

#[tokio::test]
async fn test_concurrent_epoch_publishers_cannot_replace_each_other() {
    let Some(fixture) = fixture() else {
        return;
    };
    let (_temp, prefix) = fresh_prefix();
    let options = options(&fixture, &prefix);
    let mut first = sink(&options).await;
    let mut second = sink(&options).await;
    let first_evidence = prepare(first.as_mut(), vec![1, 2]).await;
    let second_evidence = prepare(second.as_mut(), vec![3, 4]).await;
    let (a, b) = tokio::join!(
        first.commit(Epoch::INITIAL, &first_evidence),
        second.commit(Epoch::INITIAL, &second_evidence),
    );
    assert_eq!(
        usize::from(a.is_ok()) + usize::from(b.is_ok()),
        1,
        "{a:?}, {b:?}"
    );
    let error = a.err().or_else(|| b.err()).unwrap();
    assert!(error.to_string().contains("manifest"), "{error}");
    first.close().await.unwrap();
    second.close().await.unwrap();
}

#[tokio::test]
async fn test_fresh_sink_recovers_an_already_visible_manifest() {
    let Some(fixture) = fixture() else {
        return;
    };
    let (_temp, prefix) = fresh_prefix();
    let options = options(&fixture, &prefix);
    let mut initial = sink(&options).await;
    let evidence = prepare(initial.as_mut(), vec![5, 6]).await;
    initial.commit(Epoch::INITIAL, &evidence).await.unwrap();
    initial.close().await.unwrap();
    drop(initial);

    let recovery =
        SinkRecovery::from_parts(Epoch::INITIAL, false, SinkDelivery::Transactional, evidence);
    let mut resumed = sink(&options).await;
    resumed.recover(&recovery).await.unwrap();
    resumed.close().await.unwrap();
}

#[tokio::test]
async fn test_abort_retains_parts_for_bounded_reconciliation() {
    let Some(fixture) = fixture() else {
        return;
    };
    let (_temp, prefix) = fresh_prefix();
    let options = options(&fixture, &prefix);
    let mut initial = sink(&options).await;
    let evidence = prepare(initial.as_mut(), vec![7, 8]).await;
    initial
        .abort(Epoch::INITIAL, Some(&evidence))
        .await
        .unwrap();
    initial.close().await.unwrap();

    let recovery =
        SinkRecovery::from_parts(Epoch::INITIAL, false, SinkDelivery::Transactional, evidence);
    let mut resumed = sink(&options).await;
    resumed.recover(&recovery).await.unwrap();
    resumed.close().await.unwrap();
}

#[tokio::test]
async fn test_recovery_checks_lineage_and_the_stored_part_row_count() {
    let Some(fixture) = fixture() else {
        return;
    };
    let (_temp, prefix) = fresh_prefix();
    let options = options(&fixture, &prefix);
    let mut initial = sink(&options).await;
    let evidence = prepare(initial.as_mut(), vec![11, 12]).await;
    initial.close().await.unwrap();

    let mut resumed = sink(&options).await;
    let mut foreign = evidence.clone();
    foreign.insert("lineage".into(), json!("a-different-lineage"));
    let foreign =
        SinkRecovery::from_parts(Epoch::INITIAL, false, SinkDelivery::Transactional, foreign);
    let error = resumed.recover(&foreign).await.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("different target, lineage, or epoch")
    );

    let mut forged = evidence;
    forged.insert("rows".into(), json!(3));
    forged.get_mut("parts").unwrap()[0]["rows"] = json!(3);
    let forged =
        SinkRecovery::from_parts(Epoch::INITIAL, false, SinkDelivery::Transactional, forged);
    let error = resumed.recover(&forged).await.unwrap_err();
    assert!(error.to_string().contains("row count differs"));
    resumed.close().await.unwrap();
}
