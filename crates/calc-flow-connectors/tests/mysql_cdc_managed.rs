//! Real managed project recovery against a disposable `MySQL` 8.4 TLS server.

#![cfg(all(feature = "mysql-cdc", feature = "file"))]

#[path = "mysql_cdc_managed/rotation.rs"]
mod rotation;

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Duration,
};

use arrow::{
    array::{Array, StringArray, UInt64Array},
    datatypes::{DataType, Field, Schema},
    record_batch::RecordBatch,
};
use calc_flow::{
    ComponentKind, ConnectorRegistry, Epoch, JobState, ManagedCheckpointRuntime, ProjectSpec,
    ProviderRegistry, StreamRequirements, StreamRuntimeConfig, StreamingErrorCategory,
    StreamingJob, StreamingRunner, UdfRegistrySnapshot, compile_stream_project,
};
use calc_flow_connectors::{
    FILE_CONNECTOR_VERSION, register_file_connectors, register_mysql_cdc_connector,
};
use mysql_async::{Conn, Opts, OptsBuilder, SslOpts, prelude::Queryable};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{Value, json};

const RESTORE_TABLE: &str = "cdc_managed_orders";
const EMPTY_TABLE: &str = "cdc_managed_empty";
const OUTPUT: &str = "changes";
const TEST_URL: &str = "CALC_FLOW_MYSQL_CDC_TEST_URL";
const TEST_CA: &str = "CALC_FLOW_MYSQL_CDC_TEST_CA_PEM";
const WRITER_URL: &str = "CALC_FLOW_MYSQL_CDC_WRITER_URL";
const COLUMNS: [&str; 5] = ["op", "before_id", "before_value", "after_id", "after_value"];
const NATIVE_PATH: &str = "manifests/lineage/manifests";
const TEST_LIMIT: Duration = Duration::from_secs(30);
static SERVICE_GATE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn source_schema() -> Value {
    json!([
        {"name": COLUMNS[0], "data_type": "string", "nullable": false},
        {"name": COLUMNS[1], "data_type": "uint64", "nullable": true},
        {"name": COLUMNS[2], "data_type": "string", "nullable": true},
        {"name": COLUMNS[3], "data_type": "uint64", "nullable": true},
        {"name": COLUMNS[4], "data_type": "string", "nullable": true}
    ])
}

fn project(table: &str, output_root: &Path) -> ProjectSpec {
    serde_json::from_value(json!({
        "format_version": 3, "id": "mysql-cdc-managed", "name": "mysql-cdc-managed",
        "runtime": {"mode": "stream", "options": {}},
        "graph": {
            "name": "mysql-cdc-managed",
            "nodes": [{"id": "copy", "operator": {"kind": "expression", "select": COLUMNS}}]
        },
        "sources": [{
            "binding": "input",
            "connector": {"provider": "calc-flow-connectors", "name": "mysql-cdc", "version": "1.0.0"},
            "options": {
                "table": table, "primary_key": "id", "value_column": "body",
                "replication_server_id": 44_555, "max_batch_rows": 16, "max_batch_bytes": 262_144
            },
            "schema": source_schema(),
            "watermark": {"policy": "disabled"},
            "secrets": {
                "url": {"resolver": "environment", "key": TEST_URL},
                "tls_ca": {"resolver": "environment", "key": TEST_CA}
            }
        }],
        "sinks": [{
            "binding": "output", "delivery": "exactly_once",
            "connector": {
                "provider": "calc-flow-connectors", "name": "file", "version": FILE_CONNECTOR_VERSION
            },
            "format": {"name": "parquet", "version": "1"},
            "options": {"path": output_root, "output": OUTPUT}
        }]
    }))
    .unwrap()
}

fn runner(project: &ProjectSpec, state: &Path) -> StreamingRunner {
    let mut registry = ConnectorRegistry::new();
    register_mysql_cdc_connector(&mut registry).unwrap();
    register_file_connectors(&mut registry).unwrap();
    let plan = compile_stream_project(
        project,
        &ProviderRegistry::default(),
        &UdfRegistrySnapshot::default(),
        &registry.snapshot(),
        &StreamRequirements::default(),
    )
    .unwrap();
    StreamingRunner::new(
        plan,
        BTreeMap::new(),
        BTreeMap::new(),
        ManagedCheckpointRuntime::new(state).unwrap(),
    )
    .unwrap()
    .with_runtime_config(StreamRuntimeConfig {
        checkpoint_interval: Duration::from_hours(1),
        ..StreamRuntimeConfig::default()
    })
    .unwrap()
}

async fn start(project: &ProjectSpec, state: &Path) -> StreamingJob {
    runner(project, state).start().await.unwrap()
}

async fn writer() -> Conn {
    assert_eq!(
        std::env::var("CALC_FLOW_CONNECTOR_CONTAINERS").as_deref(),
        Ok("1")
    );
    let _ = rustls::crypto::ring::default_provider().install_default();
    let url = std::env::var(WRITER_URL).expect("MySQL CDC writer fixture URL");
    let ca = std::env::var(TEST_CA).expect("MySQL CDC fixture CA");
    let tls = SslOpts::default()
        .with_root_certs(vec![ca.into_bytes().into()])
        .with_disable_built_in_roots(true);
    let opts = OptsBuilder::from_opts(Opts::from_url(&url).unwrap())
        .prefer_socket(false)
        .ssl_opts(tls);
    let mut writer = Conn::new(opts).await.expect("verified fixture writer");
    let settings: (u8, String, String) = writer
        .query_first("SELECT @@SESSION.binlog_transaction_compression, @@SESSION.binlog_row_image, @@GLOBAL.binlog_row_metadata")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(settings, (1, "FULL".into(), "FULL".into()));
    writer
}

async fn create_table(writer: &mut Conn, table: &str) {
    drop_table(writer, table).await;
    writer.query_drop(format!(
        "CREATE TABLE {table} (id BIGINT UNSIGNED PRIMARY KEY,          body TEXT CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NOT NULL) ENGINE=InnoDB"
    )).await.unwrap();
}

async fn drop_table(writer: &mut Conn, table: &str) {
    writer
        .query_drop(format!("DROP TABLE IF EXISTS {table}"))
        .await
        .unwrap();
}

#[derive(Debug, PartialEq, Eq)]
struct Cut {
    file: String,
    offset: u64,
    uuid: String,
}

async fn observed_cut(writer: &mut Conn) -> Cut {
    let uuid = writer
        .query_first("SELECT @@GLOBAL.server_uuid")
        .await
        .unwrap()
        .unwrap();
    let (file, offset, _, _, _): (String, u64, String, String, String) = writer
        .query_first("SHOW BINARY LOG STATUS")
        .await
        .unwrap()
        .unwrap();
    Cut { file, offset, uuid }
}

fn checkpoint_file(state: &Path, epoch: Epoch) -> PathBuf {
    state
        .join(NATIVE_PATH)
        .join(format!("epoch-{}.json", epoch.as_u64()))
}

fn checkpoint_cut(bytes: &[u8], table: &str) -> Cut {
    let manifest: Value = serde_json::from_slice(bytes).unwrap();
    let payload = &manifest["sources"]["input"]["cursor"]["payload"];
    assert_eq!(payload["version"], 1);
    assert_eq!(payload["table"], table);
    assert_eq!(payload["primary_key"], "id");
    assert_eq!(payload["value_column"], "body");
    assert!(payload["sequence"].as_u64().unwrap() > 0);
    Cut {
        file: payload["file"].as_str().unwrap().into(),
        offset: payload["offset"].as_u64().unwrap(),
        uuid: payload["server_uuid"].as_str().unwrap().into(),
    }
}

fn epoch_dir(output_root: &Path, epoch: Epoch) -> PathBuf {
    output_root
        .join(OUTPUT)
        .join(format!("epoch={}", epoch.as_u64()))
}

#[derive(Debug, Eq, PartialEq)]
struct Change {
    op: String,
    before: Option<(u64, String)>,
    after: Option<(u64, String)>,
}

fn change(op: &str, before: Option<(u64, &str)>, after: Option<(u64, &str)>) -> Change {
    let image = |(id, value): (u64, &str)| (id, value.to_owned());
    Change {
        op: op.into(),
        before: before.map(image),
        after: after.map(image),
    }
}

fn changes(dir: &Path) -> Vec<Change> {
    let mut parts = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|suffix| suffix == "parquet"))
        .collect::<Vec<_>>();
    parts.sort();
    parts.iter().flat_map(|part| read_part(part)).collect()
}

fn read_part(path: &Path) -> Vec<Change> {
    let reader = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(path).unwrap())
        .unwrap()
        .build()
        .unwrap();
    reader.flat_map(|batch| rows(&batch.unwrap())).collect()
}

fn rows(batch: &RecordBatch) -> Vec<Change> {
    let schema = Schema::new(vec![
        Field::new(COLUMNS[0], DataType::Utf8, false),
        Field::new(COLUMNS[1], DataType::UInt64, true),
        Field::new(COLUMNS[2], DataType::Utf8, true),
        Field::new(COLUMNS[3], DataType::UInt64, true),
        Field::new(COLUMNS[4], DataType::Utf8, true),
    ]);
    assert_eq!(batch.schema().fields(), schema.fields());
    let ops = batch
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    (0..batch.num_rows())
        .map(|row| {
            change(
                ops.value(row),
                image_at(batch, row, 1),
                image_at(batch, row, 3),
            )
        })
        .collect()
}

fn image_at(batch: &RecordBatch, row: usize, start: usize) -> Option<(u64, &str)> {
    let ids = batch
        .column(start)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    let values = batch
        .column(start + 1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(ids.is_null(row), values.is_null(row));
    ids.is_valid(row)
        .then(|| (ids.value(row), values.value(row)))
}

async fn wait_for_rows(job: &StreamingJob, expected: u64) {
    loop {
        let status = job.status();
        assert!(status.terminal_cause.is_none(), "{status:?}");
        let rows = status
            .sinks
            .values()
            .map(|sink| sink.delivered_rows)
            .sum::<u64>();
        if rows >= expected {
            assert_eq!(rows, expected);
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

async fn wait_for_empty_snapshot(job: &StreamingJob) {
    loop {
        let status = job.status();
        assert!(status.terminal_cause.is_none(), "{status:?}");
        let input = &status.sources["input"];
        if input.data_batches > 0 {
            assert_eq!(input.data_rows, 0);
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

async fn cancel_at(job: &StreamingJob, epoch: Epoch) {
    let outcome = job.cancel().await;
    assert_eq!(outcome.state, JobState::Cancelled, "{outcome:?}");
    assert_eq!(outcome.completed_epoch, Some(epoch));
    assert!(outcome.errors.is_empty(), "{outcome:?}");
}

async fn initial_rows(writer: &mut Conn) -> Cut {
    create_table(writer, RESTORE_TABLE).await;
    writer
        .query_drop("INSERT INTO cdc_managed_orders VALUES (1,'初始'), (2,'remove')")
        .await
        .unwrap();
    observed_cut(writer).await
}

async fn begin_transaction(writer: &mut Conn, changes: &[&str]) {
    writer.query_drop("START TRANSACTION").await.unwrap();
    for &sql in changes {
        writer.query_drop(sql).await.unwrap();
    }
}

async fn transaction(writer: &mut Conn, changes: &[&str]) -> Cut {
    begin_transaction(writer, changes).await;
    writer.query_drop("COMMIT").await.unwrap();
    observed_cut(writer).await
}

const FIRST_TRANSACTION: &[&str] = &[
    "INSERT INTO cdc_managed_orders VALUES (3,'insert-one')",
    "UPDATE cdc_managed_orders SET body='updated' WHERE id=1",
    "DELETE FROM cdc_managed_orders WHERE id=2",
];

async fn second_transaction(writer: &mut Conn) -> Cut {
    transaction(
        writer,
        &[
            "INSERT INTO cdc_managed_orders VALUES (4,'insert-two')",
            "UPDATE cdc_managed_orders SET id=5, body='moved' WHERE id=1",
            "DELETE FROM cdc_managed_orders WHERE id=3",
        ],
    )
    .await
}

fn snapshot_rows() -> [Change; 2] {
    [
        change("snapshot", None, Some((1, "初始"))),
        change("snapshot", None, Some((2, "remove"))),
    ]
}

fn first_changes() -> [Change; 3] {
    [
        change("insert", None, Some((3, "insert-one"))),
        change("update", Some((1, "初始")), Some((1, "updated"))),
        change("delete", Some((2, "remove")), None),
    ]
}

fn second_changes() -> [Change; 3] {
    [
        change("insert", None, Some((4, "insert-two"))),
        change("update", Some((1, "updated")), Some((5, "moved"))),
        change("delete", Some((3, "insert-one")), None),
    ]
}

#[tokio::test]
#[ignore = "requires a dedicated TLS MySQL 8.4 server and CALC_FLOW_CONNECTOR_CONTAINERS=1"]
async fn test_managed_mysql_cdc_recovers_after_a_delivered_but_uncommitted_transaction() {
    let _guard = SERVICE_GATE.lock().await;
    tokio::time::timeout(TEST_LIMIT, recover_changes())
        .await
        .unwrap();
}

async fn recover_changes() {
    let mut writer = writer().await;
    let initial_cut = initial_rows(&mut writer).await;
    let root = tempfile::tempdir().unwrap();
    let state = root.path().join("state");
    let output = root.path().join("output");
    let project = project(RESTORE_TABLE, &output);
    let (epoch, manifest) =
        committed_prefix(&project, &state, &output, &mut writer, initial_cut).await;
    let final_cut = second_transaction(&mut writer).await;
    let restored = start(&project, &state).await;
    assert_eq!(
        restored.status().checkpoint.last_completed_epoch,
        Some(epoch)
    );
    wait_for_rows(&restored, 6).await;
    let resumed = restored.trigger_checkpoint().await.unwrap();
    assert_eq!(resumed, epoch.next().unwrap());
    cancel_at(&restored, resumed).await;
    assert_recovered_output(&state, &output, epoch, resumed, &manifest, &final_cut);
    let live: Vec<(u64, String)> = writer
        .query("SELECT id,body FROM cdc_managed_orders ORDER BY id")
        .await
        .unwrap();
    assert_eq!(live, [(4, "insert-two".into()), (5, "moved".into())]);
    drop_table(&mut writer, RESTORE_TABLE).await;
}

async fn committed_prefix(
    project: &ProjectSpec,
    state: &Path,
    output: &Path,
    writer: &mut Conn,
    initial_cut: Cut,
) -> (Epoch, Vec<u8>) {
    let first = start(project, state).await;
    wait_for_rows(&first, 2).await;
    let epoch = first.trigger_checkpoint().await.unwrap();
    let checkpoint = checkpoint_file(state, epoch);
    let bytes = std::fs::read(&checkpoint).unwrap();
    assert_eq!(checkpoint_cut(&bytes, RESTORE_TABLE), initial_cut);
    assert_eq!(changes(&epoch_dir(output, epoch)), snapshot_rows());
    transaction(writer, FIRST_TRANSACTION).await;
    wait_for_rows(&first, 5).await;
    let next = epoch.next().unwrap();
    let staging = output
        .join(OUTPUT)
        .join(".staging")
        .join(format!("epoch={}", next.as_u64()));
    assert_eq!(changes(&staging), first_changes());
    cancel_at(&first, epoch).await;
    assert_eq!(std::fs::read(checkpoint).unwrap(), bytes);
    assert!(!checkpoint_file(state, next).exists());
    assert!(!epoch_dir(output, next).exists());
    (epoch, bytes)
}

fn assert_recovered_output(
    state: &Path,
    output: &Path,
    previous: Epoch,
    resumed: Epoch,
    manifest: &[u8],
    final_cut: &Cut,
) {
    assert_eq!(
        std::fs::read(checkpoint_file(state, previous)).unwrap(),
        manifest
    );
    let bytes = std::fs::read(checkpoint_file(state, resumed)).unwrap();
    assert_eq!(&checkpoint_cut(&bytes, RESTORE_TABLE), final_cut);
    assert_eq!(changes(&epoch_dir(output, previous)), snapshot_rows());
    assert_eq!(
        changes(&epoch_dir(output, resumed)),
        first_changes()
            .into_iter()
            .chain(second_changes())
            .collect::<Vec<_>>()
    );
}

#[tokio::test]
#[ignore = "requires a dedicated TLS MySQL 8.4 server and CALC_FLOW_CONNECTOR_CONTAINERS=1"]
async fn test_managed_mysql_cdc_empty_snapshot_starts_with_the_first_live_insert() {
    let _guard = SERVICE_GATE.lock().await;
    tokio::time::timeout(TEST_LIMIT, empty_snapshot())
        .await
        .unwrap();
}

async fn empty_snapshot() {
    let mut writer = writer().await;
    create_table(&mut writer, EMPTY_TABLE).await;
    let root = tempfile::tempdir().unwrap();
    let state = root.path().join("state");
    let output = root.path().join("output");
    let initial = observed_cut(&mut writer).await;
    let project = project(EMPTY_TABLE, &output);
    let job = start(&project, &state).await;
    wait_for_empty_snapshot(&job).await;
    let empty = job.trigger_checkpoint().await.unwrap();
    cancel_at(&job, empty).await;
    let saved = std::fs::read(checkpoint_file(&state, empty)).unwrap();
    assert_eq!(checkpoint_cut(&saved, EMPTY_TABLE), initial);
    assert!(changes(&epoch_dir(&output, empty)).is_empty());

    let cut = transaction(
        &mut writer,
        &["INSERT INTO cdc_managed_empty VALUES (1,'first-live')"],
    )
    .await;
    let restored = start(&project, &state).await;
    wait_for_rows(&restored, 1).await;
    let epoch = restored.trigger_checkpoint().await.unwrap();
    cancel_at(&restored, epoch).await;
    assert_eq!(epoch, empty.next().unwrap());
    let saved = std::fs::read(checkpoint_file(&state, epoch)).unwrap();
    assert_eq!(checkpoint_cut(&saved, EMPTY_TABLE), cut);
    assert_eq!(
        changes(&epoch_dir(&output, epoch)),
        [change("insert", None, Some((1, "first-live")))]
    );
    drop_table(&mut writer, EMPTY_TABLE).await;
}

#[tokio::test]
#[ignore = "requires a dedicated TLS MySQL 8.4 server and CALC_FLOW_CONNECTOR_CONTAINERS=1"]
async fn test_managed_mysql_cdc_rejects_table_drop_without_publishing_an_epoch() {
    let _guard = SERVICE_GATE.lock().await;
    tokio::time::timeout(TEST_LIMIT, reject_table_drop())
        .await
        .unwrap();
}

async fn reject_table_drop() {
    let mut writer = writer().await;
    let initial_cut = initial_rows(&mut writer).await;
    let root = tempfile::tempdir().unwrap();
    let state = root.path().join("state");
    let output = root.path().join("output");
    let job = start(&project(RESTORE_TABLE, &output), &state).await;
    wait_for_rows(&job, 2).await;
    let epoch = job.trigger_checkpoint().await.unwrap();
    let checkpoint = checkpoint_file(&state, epoch);
    let saved = std::fs::read(&checkpoint).unwrap();
    assert_eq!(checkpoint_cut(&saved, RESTORE_TABLE), initial_cut);
    assert_eq!(changes(&epoch_dir(&output, epoch)), snapshot_rows());

    writer
        .query_drop("DROP TABLE cdc_managed_orders")
        .await
        .unwrap();
    let after_ddl = observed_cut(&mut writer).await;
    assert_eq!(after_ddl.file, initial_cut.file);
    assert!(after_ddl.offset > initial_cut.offset);

    assert_source_failure(&job, epoch).await;
    let next = epoch.next().unwrap();
    assert_eq!(std::fs::read(checkpoint).unwrap(), saved);
    assert!(!checkpoint_file(&state, next).exists());
    assert_eq!(changes(&epoch_dir(&output, epoch)), snapshot_rows());
    assert!(!epoch_dir(&output, next).exists());
}

async fn assert_source_failure(job: &StreamingJob, epoch: Epoch) {
    let outcome = job.wait().await;
    assert_eq!(outcome.state, JobState::Failed, "{outcome:?}");
    assert_eq!(outcome.completed_epoch, Some(epoch));
    assert!(
        outcome.errors.iter().any(|error| {
            error.category() == StreamingErrorCategory::Connector
                && error.component_kind() == Some(ComponentKind::Source)
                && error.component_id() == Some("input")
        }),
        "{outcome:?}"
    );
}
