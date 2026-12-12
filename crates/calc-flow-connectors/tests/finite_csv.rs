#![cfg(feature = "file")]

use std::path::Path;

use arrow::array::{Array, Int64Array, LargeStringArray, StringArray};
use calc_flow::{
    BatchConnectorPlan, ConnectorIdentity, ConnectorRegistry, EnvironmentSecretResolver,
    ExecutionOptions, ProjectSourceBinding, ProjectSpec, ProviderRegistry, UdfRegistry,
    compile_batch_connector_project,
};
use calc_flow_connectors::{FILE_CONNECTOR_VERSION, register_file_connectors};
use datafusion::execution::context::SessionContext;
use serde_json::{Value, json};
use tempfile::TempDir;

fn source(path: &Path) -> Value {
    json!({
        "binding": "input",
        "connector": {
            "provider": "calc-flow-connectors",
            "name": "file",
            "version": FILE_CONNECTOR_VERSION,
        },
        "format": {"name": "csv", "version": "1"},
        "options": {"path": path},
        "schema": [
            {"name": "id", "data_type": "int64", "nullable": false},
            {"name": "description", "data_type": "string", "nullable": false},
        ],
    })
}

fn compile(
    source: &Value,
    columns: &[&str],
    target: Option<&Path>,
) -> calc_flow::Result<BatchConnectorPlan> {
    let mut options = serde_json::Map::new();
    options.insert("max_rows".to_string(), json!(2000));
    let mut project = json!({
        "format_version": 3,
        "id": "csv-test",
        "name": "csv-test",
        "runtime": {"mode": "batch", "options": options},
        "graph": {
            "name": "csv-test",
            "nodes": [{
                "id": "selected",
                "operator": {"kind": "expression", "select": columns},
            }],
        },
        "sources": [source],
    });
    if let Some(target) = target {
        project["sinks"] = json!([{
            "binding": "output",
            "connector": source["connector"],
            "format": {"name": "parquet", "version": "1"},
            "options": {"path": target},
            "delivery": "best_effort",
        }]);
    }
    let project: ProjectSpec = serde_json::from_value(project).unwrap();
    let mut registry = ConnectorRegistry::new();
    register_file_connectors(&mut registry).unwrap();
    compile_batch_connector_project(
        &project,
        &ProviderRegistry::default(),
        &UdfRegistry::default().snapshot(),
        &registry.snapshot(),
    )
}

#[tokio::test]
async fn scans_file_order_and_preserves_multiline_records_with_small_batches() {
    let root = TempDir::new().unwrap();
    let text = format!("{}\ntext with \"quotes\",", "a".repeat(9000));
    std::fs::write(
        root.path().join("b.csv"),
        format!(
            "id,description\r\n2,\"{}\"\r\n3,last",
            text.replace('"', "\"\"")
        ),
    )
    .unwrap();
    std::fs::write(root.path().join("a.csv"), "id,description\n1,first\n").unwrap();
    std::fs::write(root.path().join("empty.csv"), "").unwrap();

    let mut binding = source(root.path());
    binding["options"]["max_batch_rows"] = json!(1);
    binding["options"]["max_batch_bytes"] = json!(16_384);
    let plan = compile(&binding, &["description", "id"], None).unwrap();
    let batch = plan.collect(ExecutionOptions::default()).await.unwrap();
    let rows = batch
        .table_payload()
        .unwrap()
        .batches()
        .iter()
        .flat_map(|batch| {
            let strings = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            let ids = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            strings.iter().zip(ids.iter())
        })
        .collect::<Vec<_>>();
    assert_eq!(
        rows,
        vec![
            (Some("first"), Some(1)),
            (Some(text.as_str()), Some(2)),
            (Some("last"), Some(3)),
        ]
    );
}

#[tokio::test]
async fn preserves_large_string_columns_and_their_declared_nullability() {
    let root = TempDir::new().unwrap();
    let path = root.path().join("input.csv");
    std::fs::write(&path, "id,description\n1,text\n2,\n").unwrap();
    let mut binding = source(&path);
    binding["schema"][1]["data_type"] = json!("large_string");
    binding["schema"][1]["nullable"] = json!(true);
    let plan = compile(&binding, &["description"], None).unwrap();
    let output = plan.collect(ExecutionOptions::default()).await.unwrap();
    let batch = &output.table_payload().unwrap().batches()[0];
    assert!(batch.schema().field(0).is_nullable());
    let descriptions = batch
        .column(0)
        .as_any()
        .downcast_ref::<LargeStringArray>()
        .unwrap();
    assert_eq!(
        descriptions.iter().collect::<Vec<_>>(),
        vec![Some("text"), None]
    );
}

#[tokio::test]
async fn rejects_an_oversized_unselected_record_and_validates_header_order() {
    let root = TempDir::new().unwrap();
    let path = root.path().join("input.csv");
    let mut binding = source(&path);
    binding["options"]["max_batch_bytes"] = json!(4096);
    std::fs::write(&path, format!("id,description\n1,{}", "a".repeat(9000))).unwrap();
    let plan = compile(&binding, &["id"], None).unwrap();
    let error = plan.collect(ExecutionOptions::default()).await.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("CSV record exceeds max_batch_bytes"),
        "{error}"
    );

    std::fs::write(&path, "description,id\n1,label\n").unwrap();
    let plan = compile(&source(&path), &["id"], None).unwrap();
    let error = plan.collect(ExecutionOptions::default()).await.unwrap_err();
    assert!(error.to_string().contains("CSV header"), "{error}");
}

#[tokio::test]
async fn rejects_replaced_input_after_opening_and_verifies_after_source_disappears() {
    let root = TempDir::new().unwrap();
    let path = root.path().join("input.csv");
    let output = root.path().join("output.parquet");
    std::fs::write(&path, "id,description\n1,first\n2,second").unwrap();
    let plan = compile(&source(&path), &["id"], Some(&output)).unwrap();
    let receipt = plan
        .write("csv-publication", ExecutionOptions::default())
        .await
        .unwrap();
    assert_eq!(receipt.rows, 2);

    let mut registry = ConnectorRegistry::new();
    register_file_connectors(&mut registry).unwrap();
    let identity =
        ConnectorIdentity::new("calc-flow-connectors", "file", FILE_CONNECTOR_VERSION).unwrap();
    let factory = registry
        .snapshot()
        .resolve_finite_source(&identity)
        .unwrap();
    let binding: ProjectSourceBinding = serde_json::from_value(source(&path)).unwrap();
    let opened = factory
        .open(&binding, &EnvironmentSecretResolver)
        .await
        .unwrap();
    std::fs::write(&path, "id,description\n300,replaced\n").unwrap();
    let context = SessionContext::new();
    let error = context
        .read_table(opened.provider)
        .unwrap()
        .collect()
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("file input changed during the run"),
        "{error}"
    );

    std::fs::remove_file(path).unwrap();
    assert_eq!(plan.verify("csv-publication").await.unwrap(), receipt);
}
