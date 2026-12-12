//! Container-backed gap-free `PostgreSQL` exported-snapshot to `pgoutput` test.

#![cfg(feature = "postgresql")]

use std::collections::BTreeMap;
use std::time::Duration;

use arrow::array::StringArray;
use calc_flow::{ConnectorSourceFactory as _, SourceEvent};
use calc_flow_connectors::postgresql::PostgresSourceFactory;
use serde_json::{Value, json};

struct TestUrl;

impl calc_flow::SecretResolver for TestUrl {
    fn resolve(
        &self,
        _reference: &calc_flow::SecretReference,
    ) -> calc_flow::Result<calc_flow::SecretHandle> {
        Ok(calc_flow::SecretHandle::from_bytes(
            connection_url().as_bytes(),
        ))
    }
}

struct TestUrlWithOtherSchema;

impl calc_flow::SecretResolver for TestUrlWithOtherSchema {
    fn resolve(
        &self,
        _reference: &calc_flow::SecretReference,
    ) -> calc_flow::Result<calc_flow::SecretHandle> {
        let url = connection_url();
        let separator = if url.contains('?') { '&' } else { '?' };
        Ok(calc_flow::SecretHandle::from_bytes(
            format!("{url}{separator}options=-csearch_path%3Dpublic%2Ccalc_flow_cdc_other")
                .as_bytes(),
        ))
    }
}

fn connection_url() -> String {
    std::env::var("CALC_FLOW_PG_TEST_URL").unwrap_or_else(|_| {
        "postgresql://postgres:postgres@localhost:5432/postgres?sslmode=disable".into()
    })
}

fn containers_enabled() -> bool {
    std::env::var("CALC_FLOW_CONNECTOR_CONTAINERS").as_deref() == Ok("1")
}

fn cdc_options() -> BTreeMap<String, Value> {
    BTreeMap::from([
        ("table".into(), json!("cdc_orders")),
        ("mode".into(), json!("logical_cdc")),
        ("slot".into(), json!("calc_flow_cdc_orders")),
        ("publication".into(), json!("calc_flow_cdc_publication")),
        ("slot_policy".into(), json!("recreate_with_snapshot")),
        ("require_before".into(), json!(true)),
        ("max_batch_rows".into(), json!(2)),
        (
            "columns".into(),
            json!([
                {"name": "id", "data_type": "int64", "nullable": false},
                {"name": "label", "data_type": "string", "nullable": false}
            ]),
        ),
    ])
}

async fn prepare_cdc_snapshot(client: &tokio_postgres::Client) {
    client
        .batch_execute(
            "DROP PUBLICATION IF EXISTS calc_flow_cdc_publication; \
             DROP SCHEMA IF EXISTS calc_flow_cdc_other CASCADE; \
             DROP TABLE IF EXISTS cdc_orders; \
             CREATE SCHEMA calc_flow_cdc_other; \
             CREATE TABLE calc_flow_cdc_other.cdc_orders (id TEXT NOT NULL, label BIGINT); \
             CREATE TABLE cdc_orders (id BIGINT PRIMARY KEY, label TEXT NOT NULL); \
             ALTER TABLE cdc_orders REPLICA IDENTITY FULL; \
             INSERT INTO cdc_orders VALUES (1, 'one'), (2, 'two'), (3, 'three'); \
             CREATE PUBLICATION calc_flow_cdc_publication FOR TABLE cdc_orders;",
        )
        .await
        .expect("prepares CDC relation and publication");
}

async fn cleanup_cdc_snapshot(client: &tokio_postgres::Client) {
    client
        .batch_execute(
            "SELECT pg_drop_replication_slot('calc_flow_cdc_orders') \
             WHERE EXISTS (SELECT 1 FROM pg_replication_slots \
                           WHERE slot_name = 'calc_flow_cdc_orders'); \
             DROP PUBLICATION calc_flow_cdc_publication; \
             DROP TABLE cdc_orders; \
             DROP SCHEMA calc_flow_cdc_other CASCADE;",
        )
        .await
        .expect("cleans CDC artifacts");
    assert!(
        client
            .query_opt(
                "SELECT slot_name FROM pg_replication_slots WHERE slot_name = $1",
                &[&"calc_flow_cdc_orders"],
            )
            .await
            .expect("checks CDC slot cleanup")
            .is_none(),
        "CDC cleanup retained its replication slot"
    );
}

#[tokio::test]
#[ignore = "container-backed; PostgreSQL must use wal_level=logical"]
async fn exported_snapshot_hands_off_to_pgoutput_without_a_gap() {
    if !containers_enabled() {
        return;
    }
    let (client, connection) = tokio_postgres::connect(&connection_url(), tokio_postgres::NoTls)
        .await
        .expect("connects to PostgreSQL");
    let connection = tokio::spawn(connection);
    prepare_cdc_snapshot(&client).await;

    let factory = PostgresSourceFactory::new();
    let mut source = factory
        .open(&cdc_options(), &TestUrlWithOtherSchema)
        .await
        .expect("factory opens the CDC source");
    source
        .open(None)
        .await
        .expect("exports and imports snapshot");

    let first = next_data(&mut *source).await;
    assert_eq!(first.num_rows(), 2);
    assert_eq!(first.metadata().attributes()["snapshot"], Value::Bool(true));

    client
        .execute(
            "INSERT INTO cdc_orders VALUES \
             (4, 'four'), (5, 'five'), (6, 'six'), (7, 'seven'), (8, 'eight')",
            &[],
        )
        .await
        .expect("commits one multi-row transaction after the exported snapshot");

    let second = next_data(&mut *source).await;
    assert_eq!(second.num_rows(), 1, "snapshot excludes the later insert");
    assert_eq!(
        second.metadata().attributes()["snapshot"],
        Value::Bool(true)
    );

    let first_cdc = next_data(&mut *source).await;
    let second_cdc = next_data(&mut *source).await;
    let final_cdc = next_data(&mut *source).await;
    assert_eq!(first_cdc.num_rows(), 2);
    assert_eq!(second_cdc.num_rows(), 2);
    assert_eq!(final_cdc.num_rows(), 1);
    assert_eq!(
        first_cdc.metadata().attributes()["transaction_complete"],
        Value::Bool(false)
    );
    assert_eq!(
        final_cdc.metadata().attributes()["transaction_complete"],
        Value::Bool(true)
    );
    let record = &first_cdc.table_payload().unwrap().batches()[0];
    calc_flow::EventTime::import_timestamp(
        0,
        record
            .schema()
            .field_with_name("commit_time")
            .unwrap()
            .data_type(),
        "commit_time",
    )
    .expect("CDC commit time is valid event time");
    let operations = record
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("operation is Utf8");
    assert_eq!(operations.value(0), "insert");
    assert!(!first_cdc.metadata().attributes().contains_key("snapshot"));

    source.close().await.expect("joins the replication worker");
    wait_for_inactive_slot(&client, "calc_flow_cdc_orders").await;
    cleanup_cdc_snapshot(&client).await;
    drop(client);
    connection
        .await
        .expect("connection task joins")
        .expect("connection closes");
}

#[tokio::test]
#[ignore = "container-backed; PostgreSQL must use wal_level=logical"]
async fn cdc_preflight_rejects_a_same_named_table_from_another_schema() {
    if !containers_enabled() {
        return;
    }
    let (client, connection) = tokio_postgres::connect(&connection_url(), tokio_postgres::NoTls)
        .await
        .expect("connects to PostgreSQL");
    let connection = tokio::spawn(connection);
    client
        .batch_execute(
            "SELECT pg_drop_replication_slot('calc_flow_cdc_identity') \
             WHERE EXISTS (SELECT 1 FROM pg_replication_slots \
                           WHERE slot_name = 'calc_flow_cdc_identity' AND NOT active);\
             DROP PUBLICATION IF EXISTS calc_flow_cdc_identity_publication;\
             DROP SCHEMA IF EXISTS calc_flow_cdc_other CASCADE;\
             DROP TABLE IF EXISTS cdc_identity_target;\
             CREATE SCHEMA calc_flow_cdc_other;\
             CREATE TABLE cdc_identity_target (id BIGINT PRIMARY KEY, label TEXT NOT NULL);\
             ALTER TABLE cdc_identity_target REPLICA IDENTITY FULL;\
             CREATE TABLE calc_flow_cdc_other.cdc_identity_target (\
                 id BIGINT PRIMARY KEY, label TEXT NOT NULL);\
             ALTER TABLE calc_flow_cdc_other.cdc_identity_target REPLICA IDENTITY FULL;\
             CREATE PUBLICATION calc_flow_cdc_identity_publication \
               FOR TABLE calc_flow_cdc_other.cdc_identity_target;",
        )
        .await
        .expect("prepares a publication for only the decoy relation");
    let mut options = cdc_options();
    options.insert("table".into(), json!("cdc_identity_target"));
    options.insert("slot".into(), json!("calc_flow_cdc_identity"));
    options.insert(
        "publication".into(),
        json!("calc_flow_cdc_identity_publication"),
    );
    let factory = PostgresSourceFactory::new();
    let mut source = factory
        .open(&options, &TestUrlWithOtherSchema)
        .await
        .expect("factory opens the configured source");
    let error = source
        .open(None)
        .await
        .expect_err("publication membership must match the resolved relation");
    assert!(error.to_string().contains("publication"), "{error}");
    assert!(
        client
            .query_opt(
                "SELECT slot_name FROM pg_replication_slots WHERE slot_name = $1",
                &[&"calc_flow_cdc_identity"],
            )
            .await
            .expect("checks preflight has no lifecycle side effects")
            .is_none(),
        "rejected relation created a replication slot"
    );
    source.close().await.expect("closes rejected source");
    client
        .batch_execute(
            "DROP PUBLICATION calc_flow_cdc_identity_publication;\
             DROP TABLE cdc_identity_target;\
             DROP SCHEMA calc_flow_cdc_other CASCADE;",
        )
        .await
        .expect("cleans relation identity fixtures");
    drop(client);
    connection
        .await
        .expect("connection task joins")
        .expect("connection closes");
}

#[tokio::test]
#[ignore = "container-backed; PostgreSQL must use wal_level=logical"]
async fn snapshot_import_failure_removes_newly_created_replication_slot() {
    if !containers_enabled() {
        return;
    }
    let (client, connection) = tokio_postgres::connect(&connection_url(), tokio_postgres::NoTls)
        .await
        .expect("connects to PostgreSQL");
    let connection = tokio::spawn(connection);
    client
        .batch_execute(
            "DROP PUBLICATION IF EXISTS calc_flow_cdc_bootstrap_failure_publication; \
             DROP TABLE IF EXISTS cdc_bootstrap_failure; \
             CREATE TABLE cdc_bootstrap_failure (id BIGINT PRIMARY KEY, label TEXT NOT NULL); \
             ALTER TABLE cdc_bootstrap_failure REPLICA IDENTITY FULL; \
             CREATE PUBLICATION calc_flow_cdc_bootstrap_failure_publication \
               FOR TABLE cdc_bootstrap_failure;",
        )
        .await
        .expect("prepares CDC relation and publication");
    let mut options = cdc_options();
    options.insert("table".into(), json!("cdc_bootstrap_failure"));
    options.insert("slot".into(), json!("calc_flow_cdc_bootstrap_failure"));
    options.insert(
        "publication".into(),
        json!("calc_flow_cdc_bootstrap_failure_publication"),
    );
    options.insert(
        "columns".into(),
        json!([
            {"name": "id", "data_type": "int64", "nullable": false},
            {"name": "label", "data_type": "int64", "nullable": false}
        ]),
    );
    let factory = PostgresSourceFactory::new();
    let mut source = factory
        .open(&options, &TestUrl)
        .await
        .expect("factory accepts a frozen schema before opening the slot");
    let error = source
        .open(None)
        .await
        .expect_err("frozen schema differs from the database after slot creation");
    assert!(
        error
            .to_string()
            .contains("database column \"label\" differs from the frozen schema"),
        "unexpected bootstrap failure: {error}"
    );
    let slot = client
        .query_opt(
            "SELECT slot_name FROM pg_replication_slots WHERE slot_name = $1",
            &[&"calc_flow_cdc_bootstrap_failure"],
        )
        .await
        .expect("queries replication slots");
    assert!(
        slot.is_none(),
        "failed bootstrap retained its replication slot"
    );
    source
        .close()
        .await
        .expect("closes failed bootstrap source");
    client
        .batch_execute(
            "DROP PUBLICATION calc_flow_cdc_bootstrap_failure_publication; \
             DROP TABLE cdc_bootstrap_failure;",
        )
        .await
        .expect("cleans CDC artifacts");
    drop(client);
    connection
        .await
        .expect("connection task joins")
        .expect("connection closes");
}

#[tokio::test]
#[ignore = "container-backed; PostgreSQL must use wal_level=logical"]
async fn snapshot_bootstrap_preserves_an_existing_slot() {
    if !containers_enabled() {
        return;
    }
    let (client, connection) = tokio_postgres::connect(&connection_url(), tokio_postgres::NoTls)
        .await
        .expect("connects to PostgreSQL");
    let connection = tokio::spawn(connection);
    client
        .batch_execute(
            "DROP PUBLICATION IF EXISTS calc_flow_cdc_existing_publication; \
             DROP TABLE IF EXISTS cdc_existing_slot; \
             CREATE TABLE cdc_existing_slot (id BIGINT PRIMARY KEY, label TEXT NOT NULL); \
             ALTER TABLE cdc_existing_slot REPLICA IDENTITY FULL; \
             CREATE PUBLICATION calc_flow_cdc_existing_publication FOR TABLE cdc_existing_slot;",
        )
        .await
        .expect("prepares CDC relation and publication");
    client
        .query_one(
            "SELECT slot_name FROM pg_create_logical_replication_slot($1, 'pgoutput')",
            &[&"calc_flow_cdc_existing_slot"],
        )
        .await
        .expect("creates a slot owned by another source");
    let mut options = cdc_options();
    options.insert("table".into(), json!("cdc_existing_slot"));
    options.insert("slot".into(), json!("calc_flow_cdc_existing_slot"));
    options.insert(
        "publication".into(),
        json!("calc_flow_cdc_existing_publication"),
    );
    options.insert("slot_policy".into(), json!("create_with_snapshot"));
    let factory = PostgresSourceFactory::new();
    let mut source = factory
        .open(&options, &TestUrl)
        .await
        .expect("factory accepts the source configuration");
    let error = source
        .open(None)
        .await
        .expect_err("create_with_snapshot must reject an existing slot");
    assert!(
        error.to_string().contains("does not already exist"),
        "unexpected bootstrap failure: {error}"
    );
    assert!(
        client
            .query_opt(
                "SELECT slot_name FROM pg_replication_slots WHERE slot_name = $1",
                &[&"calc_flow_cdc_existing_slot"],
            )
            .await
            .expect("queries replication slots")
            .is_some(),
        "bootstrap removed a slot it did not create"
    );
    source
        .close()
        .await
        .expect("closes failed bootstrap source");
    client
        .batch_execute(
            "SELECT pg_drop_replication_slot('calc_flow_cdc_existing_slot'); \
             DROP PUBLICATION calc_flow_cdc_existing_publication; \
             DROP TABLE cdc_existing_slot;",
        )
        .await
        .expect("cleans CDC artifacts");
    drop(client);
    connection
        .await
        .expect("connection task joins")
        .expect("connection closes");
}

async fn wait_for_inactive_slot(client: &tokio_postgres::Client, slot: &str) {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let row = client
                .query_opt(
                    "SELECT active FROM pg_replication_slots WHERE slot_name = $1",
                    &[&slot],
                )
                .await
                .expect("queries the closed CDC source's replication slot");
            if row.is_none_or(|row| !row.get::<_, bool>(0)) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("closed CDC replication slot becomes inactive within five seconds");
}

async fn next_data(source: &mut dyn calc_flow::StreamSource) -> calc_flow::Batch {
    let event = tokio::time::timeout(Duration::from_secs(15), source.next())
        .await
        .expect("source event does not time out")
        .expect("source read succeeds")
        .expect("continuous CDC source does not end");
    match event {
        SourceEvent::Data { batch, .. } => batch,
        SourceEvent::Idle | SourceEvent::Watermark(_) => {
            panic!("expected one data event")
        }
    }
}

#[cfg(feature = "file")]
mod project {
    use super::*;
    use calc_flow::{
        ConnectorRegistry, ManagedCheckpointRuntime, ProviderRegistry, StreamRequirements,
        StreamingRunner, UdfRegistry, compile_stream_project,
    };
    use std::path::Path;

    async fn start(root: &Path) -> calc_flow::StreamingJob {
        let mut registry = ConnectorRegistry::new();
        calc_flow_connectors::register_file_connectors(&mut registry).unwrap();
        calc_flow_connectors::register_postgresql_connectors(&mut registry).unwrap();
        let mut options = cdc_options();
        options.insert("slot_policy".into(), json!("create_with_snapshot"));
        let document = json!({
            "format_version":3,"id":"cdc-cut","name":"cdc-cut",
            "runtime":{"mode":"stream","options":{}},
            "graph":{"name":"cdc-cut","nodes":[
                {"id":"project","operator":{"kind":"expression","select":["operation"]}}
            ]},
            "sources":[{"binding":"input","watermark":{"policy":"disabled"},
                "connector":{"provider":"calc-flow-connectors","name":"postgresql","version":"2.0.0"},
                "options":options,
                "secrets":{"url":{"resolver":"environment","key":"CALC_FLOW_PG_TEST_URL"}}}],
            "sinks":[{"binding":"output",
                "connector":{"provider":"calc-flow-connectors","name":"file","version":"2.0.0"},
                "format":{"name":"parquet","version":"1"},"delivery":"exactly_once",
                "options":{"path":root,"output":"out"}}],
        });
        let plan = compile_stream_project(
            &serde_json::from_value(document).unwrap(),
            &ProviderRegistry::default(),
            &UdfRegistry::new().snapshot(),
            &registry.snapshot(),
            &StreamRequirements::default(),
        )
        .unwrap();
        StreamingRunner::new(
            plan,
            BTreeMap::new(),
            BTreeMap::new(),
            ManagedCheckpointRuntime::new(root.join("state")).unwrap(),
        )
        .unwrap()
        .start()
        .await
        .unwrap()
    }

    async fn checkpoint_and_cancel(root: &Path, job: calc_flow::StreamingJob, epoch: u64) -> u64 {
        let path = root.join("out");
        let first = path.join(format!(".staging/epoch={epoch}/part-0000.parquet"));
        tokio::time::timeout(Duration::from_secs(20), async {
            while !first.exists() {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
            job.trigger_checkpoint().await.unwrap();
        })
        .await
        .unwrap();
        let _outcome = job.cancel().await;
        let manifest = std::fs::read(path.join(format!("epoch={epoch}/manifest.json"))).unwrap();
        serde_json::from_slice::<Value>(&manifest).unwrap()["rows"]
            .as_u64()
            .unwrap()
    }

    #[tokio::test]
    #[ignore = "container-backed; PostgreSQL must use wal_level=logical"]
    async fn project_checkpoints_only_complete_snapshots_and_transactions() {
        if !containers_enabled() {
            return;
        }
        let (client, connection) =
            tokio_postgres::connect(&connection_url(), tokio_postgres::NoTls)
                .await
                .unwrap();
        let driver = tokio::spawn(connection);
        prepare_cdc_snapshot(&client).await;
        client
            .batch_execute(
                "INSERT INTO cdc_orders SELECT i,'snapshot' FROM generate_series(4,300) i",
            )
            .await
            .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let rows = checkpoint_and_cancel(root, start(root).await, 1).await;
        assert_eq!(rows, 300);
        client
            .batch_execute("INSERT INTO cdc_orders SELECT i,'live' FROM generate_series(301,600) i")
            .await
            .unwrap();
        let rows = checkpoint_and_cancel(root, start(root).await, 2).await;
        assert_eq!(rows, 300);
        cleanup_cdc_snapshot(&client).await;
        drop(client);
        driver.await.unwrap().unwrap();
    }
    #[tokio::test]
    #[ignore = "container-backed; PostgreSQL must use wal_level=logical"]
    async fn project_empty_snapshot_resumes_and_acknowledges_shutdown() {
        if !containers_enabled() {
            return;
        }
        let (client, connection) =
            tokio_postgres::connect(&connection_url(), tokio_postgres::NoTls)
                .await
                .unwrap();
        let driver = tokio::spawn(connection);
        prepare_cdc_snapshot(&client).await;
        client
            .batch_execute("DELETE FROM cdc_orders")
            .await
            .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let job = start(root).await;
        tokio::time::timeout(Duration::from_secs(20), job.trigger_checkpoint())
            .await
            .unwrap()
            .unwrap();
        let _outcome = job.cancel().await;
        wait_for_inactive_slot(&client, "calc_flow_cdc_orders").await;
        client
            .batch_execute("INSERT INTO cdc_orders VALUES (1,'live')")
            .await
            .unwrap();
        let job = start(root).await;
        tokio::time::timeout(Duration::from_secs(20), async {
            while !root.join("out/.staging/epoch=2/part-0000.parquet").exists() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            let outcome = job.shutdown().await;
            assert_eq!(outcome.state, calc_flow::JobState::Completed, "{outcome:?}");
        })
        .await
        .unwrap();
        let manifest = std::fs::read(root.join("out/epoch=2/manifest.json")).unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&manifest).unwrap()["rows"],
            1
        );
        cleanup_cdc_snapshot(&client).await;
        drop(client);
        driver.await.unwrap().unwrap();
    }
}
