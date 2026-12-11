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

#[test]
fn occupied_finite_mysql_slot_leaves_both_stream_slots_free() {
    let identity = identity();
    let factory = registry().resolve_finite_source(&identity).unwrap();
    let mut occupied = ConnectorRegistry::new();
    occupied
        .register_finite_source(Arc::clone(&factory))
        .unwrap();

    let error = register_mysql_connectors(&mut occupied).unwrap_err();
    assert!(matches!(error, calc_flow::CalcFlowError::Conflict { .. }));
    let snapshot = occupied.snapshot();
    assert!(snapshot.resolve_source(&identity).is_err());
    assert!(snapshot.resolve_sink(&identity).is_err());
    assert!(Arc::ptr_eq(
        &snapshot.resolve_finite_source(&identity).unwrap(),
        &factory
    ));
}

async fn wait_for_metadata_lock(conn: &mut Conn, statement: &str) {
    tokio::time::timeout(Duration::from_secs(6), async {
        loop {
            let waiting: Option<u64> = conn.exec_first(
                "SELECT COUNT(*) FROM information_schema.PROCESSLIST WHERE STATE = 'Waiting for table metadata lock' AND INFO = ?",
                (statement,),
            ).await.unwrap();
            if waiting == Some(1) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }).await.expect("statement waiting for a metadata lock");
}

async fn create_snapshot_fixture(conn: &mut Conn, create: &str, drop: &str) {
    conn.query_drop(drop).await.unwrap();
    conn.query_drop(create).await.unwrap();
}

#[tokio::test]
#[ignore = "requires MySQL 8.4 and CALC_FLOW_CONNECTOR_CONTAINERS=1"]
async fn batch_mysql_waits_for_table_copy_before_anchoring_the_snapshot() {
    let url = test_url();
    let mut blocker = admin(&url).await;
    let mut ddl = admin(&url).await;
    let mut observer = admin(&url).await;
    let copy = "ALTER TABLE calcflow_mysql_finite_copy ENGINE=InnoDB, ALGORITHM=COPY";
    create_snapshot_fixture(
        &mut blocker,
        "CREATE TABLE calcflow_mysql_finite_copy (id BIGINT UNSIGNED NOT NULL, price DOUBLE NULL, memo VARCHAR(128) NOT NULL) ENGINE=InnoDB",
        "DROP TABLE IF EXISTS calcflow_mysql_finite_copy",
    ).await;
    blocker
        .query_drop("INSERT INTO calcflow_mysql_finite_copy VALUES (21, 2.5, 'before-copy')")
        .await
        .unwrap();
    blocker
        .query_drop("START TRANSACTION READ ONLY")
        .await
        .unwrap();
    blocker
        .query_drop("SELECT id FROM calcflow_mysql_finite_copy LIMIT 1")
        .await
        .unwrap();

    let table_copy = tokio::spawn(async move { ddl.query_drop(copy).await });
    wait_for_metadata_lock(&mut observer, copy).await;

    let registry = registry();
    let factory = registry.resolve_finite_source(&identity()).unwrap();
    let binding = serde_json::from_value(binding("calcflow_mysql_finite_copy")).unwrap();
    let snapshot = tokio::spawn(async move { factory.open(&binding, &url).await });
    wait_for_metadata_lock(
        &mut observer,
        "SELECT 1 FROM `calcflow_mysql_finite_copy` LIMIT 0",
    )
    .await;
    blocker.query_drop("ROLLBACK").await.unwrap();
    table_copy.await.unwrap().unwrap();

    let opened = snapshot.await.unwrap().unwrap();
    let context = SessionContext::new();
    let result = context
        .read_table(opened.provider)
        .unwrap()
        .select_columns(&["id"])
        .unwrap()
        .collect()
        .await;
    observer
        .query_drop("DROP TABLE calcflow_mysql_finite_copy")
        .await
        .unwrap();
    let records = result.unwrap();
    assert_eq!(records.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    assert_eq!(
        records[0]
            .column(0)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap()
            .value(0),
        21
    );
}

#[tokio::test]
#[ignore = "requires MySQL 8.4 and CALC_FLOW_CONNECTOR_CONTAINERS=1"]
async fn batch_mysql_open_locks_the_table_and_anchors_even_an_empty_snapshot() {
    let url = test_url();
    let mut writer = admin(&url).await;
    let mut observer = admin(&url).await;
    create_snapshot_fixture(
        &mut writer,
        "CREATE TABLE calcflow_mysql_finite_open (id BIGINT UNSIGNED NOT NULL, price DOUBLE NULL, memo VARCHAR(128) NOT NULL) ENGINE=InnoDB",
        "DROP TABLE IF EXISTS calcflow_mysql_finite_open",
    ).await;
    let registry = registry();
    let factory = registry.resolve_finite_source(&identity()).unwrap();
    let binding = serde_json::from_value(binding("calcflow_mysql_finite_open")).unwrap();
    let opened = factory.open(&binding, &url).await.unwrap();

    writer
        .query_drop(
            "INSERT INTO calcflow_mysql_finite_open VALUES (1, NULL, 'committed-after-open')",
        )
        .await
        .unwrap();
    let drop_table = "DROP TABLE calcflow_mysql_finite_open";
    let ddl = tokio::spawn(async move { writer.query_drop(drop_table).await });
    wait_for_metadata_lock(&mut observer, drop_table).await;

    let context = SessionContext::new();
    let records = context
        .read_table(opened.provider)
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(records.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
    tokio::time::timeout(Duration::from_secs(6), ddl)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}
