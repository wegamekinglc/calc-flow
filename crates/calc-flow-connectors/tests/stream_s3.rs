#![cfg(feature = "s3")]

use std::path::Path;

use arrow::array::Int64Array;
use calc_flow::{
    ConnectorIdentity, ConnectorRegistry, EnvironmentSecretResolver, ProjectSourceBinding,
    ReplayPositioning, SecretHandle, SecretReference, SecretResolver, SecretResolverKind,
    SourceBoundedness, SourceDeliveryCapability, SourceEvent, StreamSource,
};
use calc_flow_connectors::register_file_connectors;
use serde_json::{Value, json};

#[path = "stream_s3/managed.rs"]
mod managed;

fn fixture() -> Option<Value> {
    let path = std::env::var("CALC_FLOW_S3_TEST_FIXTURE").ok()?;
    let bytes = std::fs::read(Path::new(&path)).expect("read live versioned S3 fixture");
    Some(serde_json::from_slice(&bytes).expect("decode S3 fixture"))
}

struct FixtureSecrets;

impl SecretResolver for FixtureSecrets {
    fn resolve(&self, reference: &SecretReference) -> calc_flow::Result<SecretHandle> {
        let key = match reference.key.as_str() {
            "access_key_id" => "S3_TEST_ACCESS_KEY_ID",
            "secret_access_key" => "S3_TEST_SECRET_ACCESS_KEY",
            _ => unreachable!("unexpected fixture secret slot"),
        };
        EnvironmentSecretResolver
            .resolve(&SecretReference::new(SecretResolverKind::Environment, key)?)
    }
}

fn binding(fixture: &Value, version: &str) -> ProjectSourceBinding {
    serde_json::from_value(json!({
        "binding": "input",
        "connector": {"provider": "calc-flow-connectors", "name": "s3", "version": "1.0.0"},
        "format": {"name": "parquet", "version": "1"},
        "options": {
            "endpoint": fixture["endpoint"],
            "bucket": fixture["bucket"],
            "key": fixture["key"],
            "version_id": fixture[version],
            "max_batch_rows": 2,
            "max_batch_bytes": 65536,
        },
        "schema": [
            {"name": "id", "data_type": "int64", "nullable": false},
            {"name": "payload", "data_type": "string", "nullable": false},
        ],
        "watermark": {"policy": "disabled"},
    }))
    .unwrap()
}

async fn source(binding: &ProjectSourceBinding) -> Box<dyn StreamSource> {
    let mut registry = ConnectorRegistry::new();
    register_file_connectors(&mut registry).unwrap();
    let identity = ConnectorIdentity::new("calc-flow-connectors", "s3", "1.0.0").unwrap();
    let factory = registry.snapshot().resolve_source(&identity).unwrap();
    factory
        .open_project_source(binding, &FixtureSecrets)
        .await
        .unwrap()
}

fn ids(batch: &calc_flow::Batch) -> Vec<i64> {
    batch
        .table_payload()
        .unwrap()
        .batches()
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .iter()
                .copied()
        })
        .collect()
}

#[tokio::test]
async fn test_stream_reopens_the_pinned_version_after_a_mid_group_cut() {
    let Some(fixture) = fixture() else {
        return;
    };
    let binding = binding(&fixture, "version_id");
    let mut initial = source(&binding).await;
    let capabilities = initial.capabilities();
    assert_eq!(initial.boundedness(), SourceBoundedness::Bounded);
    assert_eq!(capabilities.delivery, SourceDeliveryCapability::Lossless);
    assert_eq!(
        capabilities.replay_positioning,
        ReplayPositioning::ExactPauseReportAndSeek
    );
    initial.open(None).await.unwrap();
    let Some(SourceEvent::Data { batch, cursor }) = initial.next().await.unwrap() else {
        panic!("missing first pinned batch");
    };
    assert_eq!(ids(&batch), vec![0, 1]);
    assert_eq!(cursor.payload()["row_group"], 0);
    assert_eq!(cursor.payload()["row_in_group"], 2);
    initial.close().await.unwrap();
    drop(initial);

    let mut resumed = source(&binding).await;
    resumed.open(Some(cursor)).await.unwrap();
    let mut suffix = Vec::new();
    while let Some(SourceEvent::Data { batch, .. }) = resumed.next().await.unwrap() {
        suffix.extend(ids(&batch));
    }
    resumed.close().await.unwrap();
    assert_eq!(suffix, [2, 3, 4, 5, 6, 7]);
}

#[tokio::test]
async fn test_stream_fails_if_the_pinned_version_was_removed() {
    let Some(fixture) = fixture() else {
        return;
    };
    let mut source = source(&binding(&fixture, "removed_version_id")).await;
    let error = source.open(None).await.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("requested S3 object version does not exist"),
        "{error}"
    );
    source.close().await.unwrap();
}

#[tokio::test]
async fn test_s3_stream_rejects_a_cursor_from_another_version() {
    let Some(fixture) = fixture() else {
        return;
    };
    let mut initial = source(&binding(&fixture, "version_id")).await;
    initial.open(None).await.unwrap();
    let Some(SourceEvent::Data { cursor, .. }) = initial.next().await.unwrap() else {
        panic!("missing checkpointable S3 batch");
    };
    initial.close().await.unwrap();

    let mut latest = source(&binding(&fixture, "latest_version_id")).await;
    let error = latest.open(Some(cursor)).await.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("belongs to a different object version"),
        "{error}"
    );
    latest.close().await.unwrap();
}

#[test]
fn test_s3_proves_only_valid_single_version_parquet_bindings_without_io() {
    let mut registry = ConnectorRegistry::new();
    register_file_connectors(&mut registry).unwrap();
    let identity = ConnectorIdentity::new("calc-flow-connectors", "s3", "1.0.0").unwrap();
    let factory = registry.snapshot().resolve_source(&identity).unwrap();
    let valid = binding(
        &json!({
            "bucket":"pinned-test",
            "key":"input.parquet",
            "version_id":"v1",
            "endpoint":"http://127.0.0.1:1"
        }),
        "version_id",
    );
    assert_eq!(
        factory.project_source_boundedness(&valid).unwrap(),
        SourceBoundedness::Bounded
    );
    for (key, value) in [
        ("version_id", json!("null")),
        ("version_id", json!("")),
        ("version_id", json!(null)),
        ("prefix", json!("folder/")),
        ("key", json!("")),
        ("keys", json!(["one", "two"])),
        ("bounded", json!(true)),
    ] {
        let mut invalid = valid.clone();
        invalid.options.insert(key.into(), value);
        assert!(
            factory.project_source_boundedness(&invalid).is_err(),
            "{key}"
        );
    }
    let mut missing = valid.clone();
    missing.options.remove("version_id");
    assert!(factory.project_source_boundedness(&missing).is_err());
    let mut invalid = valid;
    invalid.format = None;
    assert!(factory.project_source_boundedness(&invalid).is_err());
}
