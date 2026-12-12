#![cfg(feature = "s3")]

use std::path::Path;

use arrow::array::Int64Array;
use calc_flow::{
    BatchConnectorPlan, ConnectorRegistry, ExecutionOptions, ProjectSpec, ProviderRegistry,
    UdfRegistry, compile_batch_connector_project,
};
use calc_flow_connectors::register_file_connectors;
use serde_json::{Value, json};

fn fixture() -> Option<Value> {
    let path = std::env::var("CALC_FLOW_S3_TEST_FIXTURE").ok()?;
    let bytes = std::fs::read(Path::new(&path)).expect("read live versioned S3 fixture");
    Some(serde_json::from_slice(&bytes).expect("decode S3 fixture"))
}

fn source(options: &Value) -> Value {
    json!({
        "binding": "input",
        "connector": {"provider": "calc-flow-connectors", "name": "s3", "version": "1.0.0"},
        "format": {"name": "parquet", "version": "1"},
        "options": options,
        "secrets": {
            "access_key_id": {"resolver": "environment", "key": "S3_TEST_ACCESS_KEY_ID"},
            "secret_access_key": {"resolver": "environment", "key": "S3_TEST_SECRET_ACCESS_KEY"},
        },
        "schema": [
            {"name": "id", "data_type": "int64", "nullable": false},
            {"name": "payload", "data_type": "string", "nullable": false},
        ],
    })
}

fn compile(source: &Value) -> calc_flow::Result<BatchConnectorPlan> {
    let project: ProjectSpec = serde_json::from_value(json!({
        "format_version": 3,
        "id": "finite-s3-test",
        "name": "finite-s3-test",
        "runtime": {"mode": "batch", "options": {"max_rows": 16}},
        "graph": {
            "name": "finite-s3-test",
            "nodes": [{
                "id": "selected",
                "operator": {"kind": "expression", "select": ["id"]},
            }],
        },
        "sources": [source],
    }))
    .unwrap();
    let mut registry = ConnectorRegistry::new();
    register_file_connectors(&mut registry).unwrap();
    compile_batch_connector_project(
        &project,
        &ProviderRegistry::default(),
        &UdfRegistry::default().snapshot(),
        &registry.snapshot(),
    )
}

fn options(fixture: &Value, version: &str) -> Value {
    json!({
        "endpoint": fixture["endpoint"],
        "bucket": fixture["bucket"],
        "key": fixture["key"],
        "version_id": fixture[version],
        "max_batch_rows": 2,
    })
}

#[tokio::test]
async fn test_reads_original_s3_version_after_overwrite() {
    let Some(fixture) = fixture() else {
        return;
    };
    let mut options = options(&fixture, "version_id");
    options["max_batch_bytes"] = json!(1024);
    let plan = compile(&source(&options)).unwrap();
    let output = plan.collect(ExecutionOptions::default()).await.unwrap();
    let ids = output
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
        .collect::<Vec<_>>();
    assert_eq!(ids, (0..8).collect::<Vec<_>>());
}

#[tokio::test]
async fn test_removed_s3_version_fails_instead_of_reading_latest() {
    let Some(fixture) = fixture() else {
        return;
    };
    let plan = compile(&source(&options(&fixture, "removed_version_id"))).unwrap();
    let error = plan.collect(ExecutionOptions::default()).await.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("requested S3 object version does not exist"),
        "{error}"
    );
}

#[test]
fn test_s3_requires_a_non_null_version_and_an_origin_endpoint() {
    let good =
        json!({"bucket": "example-bucket", "key": "data.parquet", "version_id": "immutable"});
    let mut empty = good.clone();
    empty.as_object_mut().unwrap().remove("version_id");
    assert!(
        compile(&source(&empty))
            .unwrap_err()
            .to_string()
            .contains("version_id")
    );
    let mut null = good.clone();
    null["version_id"] = json!("null");
    assert!(
        compile(&source(&null))
            .unwrap_err()
            .to_string()
            .contains("immutable S3 version")
    );
    let mut foreign_http = good;
    foreign_http["endpoint"] = json!("http://example.test");
    assert!(
        compile(&source(&foreign_http))
            .unwrap_err()
            .to_string()
            .contains("HTTPS origin")
    );
}

#[tokio::test]
async fn test_live_s3_rejects_nullability_mismatch_before_decoding() {
    let Some(fixture) = fixture() else {
        return;
    };
    let mut source = source(&options(&fixture, "version_id"));
    source["schema"][0]["nullable"] = json!(true);
    let plan = compile(&source).unwrap();
    let error = plan.collect(ExecutionOptions::default()).await.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("stored S3 Parquet schema differs")
    );
}
