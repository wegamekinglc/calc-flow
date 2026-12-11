use std::future::poll_fn;
use std::time::Duration;

use arrow::array::{Float64Array, UInt64Array};
use calc_flow::{
    BatchConnectorPlan, ConnectorRegistrySnapshot, ExecutionOptions, ProjectSourceBinding,
    ProjectSpec, ProviderRegistry, UdfRegistry, compile_batch_connector_project,
};
use datafusion::execution::context::SessionContext;
use serde_json::Value;

use super::*;

fn identity() -> ConnectorIdentity {
    ConnectorIdentity::new("calc-flow-connectors", "mysql", "1.0.0").unwrap()
}

fn registry() -> ConnectorRegistrySnapshot {
    let mut registry = ConnectorRegistry::new();
    register_mysql_connectors(&mut registry).unwrap();
    registry.snapshot()
}

fn binding(table: &str) -> Value {
    json!({
        "binding": "input",
        "connector": {"provider": "calc-flow-connectors", "name": "mysql", "version": "1.0.0"},
        "options": {"table": table, "tls": false, "max_batch_rows": 1},
        "secrets": {"url": {"resolver": "environment", "key": "CALC_FLOW_MYSQL_TEST_URL"}},
        "schema": [
            {"name": "id", "data_type": "uint64", "nullable": false},
            {"name": "price", "data_type": "float64", "nullable": true},
            {"name": "memo", "data_type": "string", "nullable": false},
        ],
    })
}

fn compile(source: &Value, registry: &ConnectorRegistrySnapshot) -> BatchConnectorPlan {
    let project: ProjectSpec = serde_json::from_value(json!({
        "format_version": 3,
        "id": "mysql-finite-test",
        "name": "mysql-finite-test",
        "runtime": {"mode": "batch", "options": {"max_rows": 30}},
        "graph": {
            "name": "mysql-finite-test",
            "nodes": [{
                "id": "selected",
                "operator": {"kind": "expression", "select": ["price", "id"]},
            }],
        },
        "sources": [source],
    }))
    .unwrap();
    compile_batch_connector_project(
        &project,
        &ProviderRegistry::default(),
        &UdfRegistry::default().snapshot(),
        registry,
    )
    .unwrap()
}

#[test]
fn mysql_registry_exposes_native_finite_source() {
    let registry = registry();
    registry.resolve_source(&identity()).unwrap();
    registry.resolve_finite_source(&identity()).unwrap();
}

#[tokio::test]
#[ignore = "requires MySQL 8.4 and CALC_FLOW_CONNECTOR_CONTAINERS=1"]
async fn batch_mysql_snapshot_preserves_the_open_view_and_exact_projection() {
    let url = test_url();
    let mut writer = admin(&url).await;
    let table = "calcflow_mysql_finite_snapshot";
    writer
        .query_drop(format!("DROP TABLE IF EXISTS {table}"))
        .await
        .unwrap();
    writer.query_drop(format!("CREATE TABLE {table} (id BIGINT UNSIGNED NOT NULL, price DOUBLE NULL, memo VARCHAR(256) NOT NULL) ENGINE=InnoDB")).await.unwrap();
    writer
        .query_drop(format!(
            "INSERT INTO {table} VALUES (9007199254740993, NULL, 'first')"
        ))
        .await
        .unwrap();

    let registry = registry();
    let spec = binding(table);
    let plan = compile(&spec, &registry);
    let mut wrong = spec.clone();
    wrong["schema"][1]["nullable"] = json!(false);
    let error = compile(&wrong, &registry)
        .collect(ExecutionOptions::default())
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("schema differs from the declared Arrow projection")
    );
    let binding: ProjectSourceBinding = serde_json::from_value(spec).unwrap();
    let source = registry.resolve_finite_source(&identity()).unwrap();
    let old = source.open(&binding, &url).await.unwrap();
    writer
        .query_drop(format!(
            "INSERT INTO {table} VALUES (18446744073709551615, 12.5, 'racer')"
        ))
        .await
        .unwrap();

    let context = SessionContext::new();
    let observed = context
        .read_table(old.provider)
        .unwrap()
        .select_columns(&["price", "id"])
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(observed.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    assert_eq!(
        observed[0]
            .column(0)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .iter()
            .next(),
        Some(None)
    );
    assert_eq!(
        observed[0]
            .column(1)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap()
            .value(0),
        9_007_199_254_740_993
    );

    let fresh = plan.collect(ExecutionOptions::default()).await.unwrap();
    assert_eq!(
        fresh
            .table_payload()
            .unwrap()
            .batches()
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        2
    );
    writer
        .query_drop(format!("DROP TABLE {table}"))
        .await
        .unwrap();
}

#[tokio::test]
#[ignore = "requires MySQL 8.4 and CALC_FLOW_CONNECTOR_CONTAINERS=1"]
async fn batch_mysql_cancelled_scan_releases_its_table_metadata_lock() {
    let url = test_url();
    let mut writer = admin(&url).await;
    let table = "calcflow_mysql_finite_cancel";
    writer
        .query_drop(format!("DROP TABLE IF EXISTS {table}"))
        .await
        .unwrap();
    writer.query_drop(format!("CREATE TABLE {table} (id BIGINT UNSIGNED NOT NULL, price DOUBLE NULL, memo VARCHAR(256) NOT NULL) ENGINE=InnoDB")).await.unwrap();
    writer
        .query_drop(format!(
            "INSERT INTO {table} WITH RECURSIVE fixture(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM fixture WHERE n < 512) SELECT n, n, 'row' FROM fixture"
        ))
        .await
        .unwrap();

    let registry = registry();
    let binding = serde_json::from_value(binding(table)).unwrap();
    let source = registry.resolve_finite_source(&identity()).unwrap();
    let opened = source.open(&binding, &url).await.unwrap();
    let context = SessionContext::new();
    let mut rows = context
        .read_table(opened.provider)
        .unwrap()
        .execute_stream()
        .await
        .unwrap();
    assert_eq!(
        poll_fn(|context| rows.as_mut().poll_next(context))
            .await
            .unwrap()
            .unwrap()
            .num_rows(),
        1
    );
    let mut ddl =
        tokio::spawn(async move { writer.query_drop(format!("DROP TABLE {table}")).await });
    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut ddl)
            .await
            .is_err()
    );
    drop(rows);
    drop(context);
    tokio::time::timeout(Duration::from_secs(6), ddl)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}

#[tokio::test]
#[ignore = "requires MySQL 8.4 and CALC_FLOW_CONNECTOR_CONTAINERS=1"]
async fn batch_mysql_bounds_wire_packets_and_retained_rows_with_projected_columns() {
    let url = test_url();
    let mut writer = admin(&url).await;
    let table = "calcflow_mysql_finite_bytes";
    writer
        .query_drop(format!("DROP TABLE IF EXISTS {table}"))
        .await
        .unwrap();
    writer.query_drop(format!("CREATE TABLE {table} (id BIGINT UNSIGNED NOT NULL, price DOUBLE NULL, memo MEDIUMTEXT NOT NULL) ENGINE=InnoDB")).await.unwrap();
    writer
        .query_drop(format!(
            "INSERT INTO {table} VALUES (1, NULL, REPEAT('x', 65536))"
        ))
        .await
        .unwrap();

    let mut spec = binding(table);
    spec["options"]["max_batch_bytes"] = json!(4096);
    let binding = serde_json::from_value(spec).unwrap();
    let registry = registry();
    let source = registry.resolve_finite_source(&identity()).unwrap();
    let opened = source.open(&binding, &url).await.unwrap();
    let context = SessionContext::new();
    let ids = context
        .read_table(opened.provider)
        .unwrap()
        .select_columns(&["id"])
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(ids[0].num_rows(), 1);

    let full = source.open(&binding, &url).await.unwrap();
    let error = context
        .read_table(full.provider)
        .unwrap()
        .collect()
        .await
        .unwrap_err();
    assert!(error.to_string().contains("MySQL transport"), "{error}");
    writer
        .query_drop(format!("UPDATE {table} SET memo = REPEAT('x', 4001)"))
        .await
        .unwrap();
    let full = source.open(&binding, &url).await.unwrap();
    let error = context
        .read_table(full.provider)
        .unwrap()
        .collect()
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("MySQL row exceeds max_batch_bytes"),
        "{error}"
    );
    writer
        .query_drop(format!("DROP TABLE {table}"))
        .await
        .unwrap();
}
