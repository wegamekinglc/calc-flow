//! Live probes for the `MySQL` initial snapshot boundary.

#![cfg(feature = "mysql")]

use arrow::array::Int64Array;
use calc_flow::{ProjectSourceBinding, Result, SecretHandle, SecretReference, SecretResolver};
use calc_flow_connectors::mysql::snapshot_cut::MySqlSnapshotCut;
use mysql_async::{Conn, prelude::Queryable};
use serde_json::json;

struct Url(String);

impl SecretResolver for Url {
    fn resolve(&self, reference: &SecretReference) -> Result<SecretHandle> {
        assert_eq!(reference.key, "url");
        Ok(SecretHandle::from_bytes(self.0.as_bytes()))
    }
}

fn url() -> Url {
    assert_eq!(
        std::env::var("CALC_FLOW_CONNECTOR_CONTAINERS").as_deref(),
        Ok("1")
    );
    Url(std::env::var("CALC_FLOW_MYSQL_TEST_URL").expect("MySQL snapshot test URL"))
}

async fn connect(url: &Url) -> Conn {
    Conn::new(mysql_async::Opts::from_url(&url.0).unwrap())
        .await
        .unwrap()
}

fn binding(table: &str, kind: &str) -> ProjectSourceBinding {
    serde_json::from_value(json!({
        "binding": "input",
        "connector": {"provider": "calc-flow-connectors", "name": "mysql", "version": "1.0.0"},
        "options": {"table": table, "tls": false, "max_batch_rows": 2, "max_batch_bytes": 4096, "timeout_seconds": 5},
        "schema": [
            {"name": "id", "data_type": "int64", "nullable": false},
            {"name": "amount", "data_type": kind, "nullable": false}
        ]
    }))
    .unwrap()
}

#[tokio::test]
#[ignore = "requires MySQL 8.4 with FLUSH_TABLES and REPLICATION CLIENT"]
async fn test_captures_a_binlog_position_and_exact_innodb_read_view() {
    let url = url();
    let mut writer = connect(&url).await;
    writer
        .query_drop("DROP TABLE IF EXISTS snapshot_cut_rows")
        .await
        .unwrap();
    writer.query_drop("CREATE TABLE snapshot_cut_rows (id BIGINT PRIMARY KEY, amount BIGINT NOT NULL) ENGINE=InnoDB").await.unwrap();
    writer
        .query_drop("INSERT INTO snapshot_cut_rows VALUES (3, 30), (1, 10), (2, 20)")
        .await
        .unwrap();
    let (uuid,): (String,) = writer
        .query_first("SELECT @@GLOBAL.server_uuid")
        .await
        .unwrap()
        .unwrap();
    let (file, position, _, _, _): (String, u64, String, String, String) = writer
        .query_first("SHOW BINARY LOG STATUS")
        .await
        .unwrap()
        .unwrap();

    let cut = MySqlSnapshotCut::open(&binding("snapshot_cut_rows", "int64"), &url)
        .await
        .unwrap();
    assert_eq!(cut.position().server_uuid(), uuid);
    assert_eq!(cut.position().file(), file);
    assert_eq!(cut.position().offset(), position);
    assert_eq!(cut.primary_key(), ["id"]);
    writer.query_drop("START TRANSACTION").await.unwrap();
    writer
        .query_drop("UPDATE snapshot_cut_rows SET amount = 222 WHERE id = 2")
        .await
        .unwrap();
    writer
        .query_drop("DELETE FROM snapshot_cut_rows WHERE id = 1")
        .await
        .unwrap();
    writer
        .query_drop("INSERT INTO snapshot_cut_rows VALUES (4, 40)")
        .await
        .unwrap();
    writer.query_drop("COMMIT").await.unwrap();

    let mut rows = Vec::new();
    let mut scan = cut.into_scan();
    while let Some(record) = scan.next_batch().await.unwrap() {
        assert!(record.num_rows() <= 2);
        let id = record
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let amount = record
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        rows.extend(
            id.values()
                .iter()
                .copied()
                .zip(amount.values().iter().copied()),
        );
    }
    let current: Vec<(i64, i64)> = writer
        .query("SELECT * FROM snapshot_cut_rows ORDER BY id")
        .await
        .unwrap();
    writer
        .query_drop("DROP TABLE snapshot_cut_rows")
        .await
        .unwrap();
    assert_eq!(rows, [(1, 10), (2, 20), (3, 30)]);
    assert_eq!(current, [(2, 222), (3, 30), (4, 40)]);
}

#[tokio::test]
#[ignore = "requires MySQL 8.4 with FLUSH_TABLES and REPLICATION CLIENT"]
async fn test_unsuitable_table_releases_global_lock_on_error() {
    let url = url();
    let mut inspector = connect(&url).await;
    inspector
        .query_drop("DROP TABLE IF EXISTS snapshot_cut_error")
        .await
        .unwrap();
    inspector.query_drop("CREATE TABLE snapshot_cut_error (id BIGINT NOT NULL, amount BIGINT NOT NULL) ENGINE=InnoDB").await.unwrap();
    let rejected = MySqlSnapshotCut::open(&binding("snapshot_cut_error", "int64"), &url).await;
    assert!(
        rejected
            .err()
            .expect("expected missing primary key")
            .to_string()
            .contains("primary key")
    );
    tokio::time::timeout(
        std::time::Duration::from_secs(2),
        inspector.query_drop("ALTER TABLE snapshot_cut_error ADD PRIMARY KEY (id)"),
    )
    .await
    .unwrap()
    .unwrap();
    let mismatch = MySqlSnapshotCut::open(&binding("snapshot_cut_error", "uint64"), &url).await;
    assert!(
        mismatch
            .err()
            .expect("expected exact schema rejection")
            .to_string()
            .contains("schema")
    );
    inspector
        .query_drop("DROP TABLE snapshot_cut_error")
        .await
        .unwrap();
}

#[tokio::test]
#[ignore = "requires MySQL 8.4 with FLUSH_TABLES and REPLICATION CLIENT"]
async fn test_read_view_holds_table_metadata_until_dropped() {
    let url = url();
    let mut inspector = connect(&url).await;
    inspector
        .query_drop("DROP TABLE IF EXISTS snapshot_cut_metadata")
        .await
        .unwrap();
    inspector.query_drop("CREATE TABLE snapshot_cut_metadata (id BIGINT PRIMARY KEY, amount BIGINT NOT NULL) ENGINE=InnoDB").await.unwrap();
    inspector
        .query_drop("SET SESSION lock_wait_timeout = 1")
        .await
        .unwrap();

    let cut = MySqlSnapshotCut::open(&binding("snapshot_cut_metadata", "int64"), &url)
        .await
        .unwrap();
    let ddl = "ALTER TABLE snapshot_cut_metadata DROP PRIMARY KEY, ADD PRIMARY KEY (amount)";
    let blocked = inspector.query_drop(ddl).await;
    assert!(matches!(blocked, Err(mysql_async::Error::Server(error)) if error.code == 1205));
    drop(cut);
    inspector.query_drop(ddl).await.unwrap();
    inspector
        .query_drop("DROP TABLE snapshot_cut_metadata")
        .await
        .unwrap();
}

#[tokio::test]
#[ignore = "requires MySQL 8.4 with FLUSH_TABLES and REPLICATION CLIENT"]
async fn test_aborting_blocked_cut_releases_the_lock_session() {
    let url = url();
    let mut blocker = connect(&url).await;
    blocker
        .query_drop("DROP TABLE IF EXISTS snapshot_cut_cancel")
        .await
        .unwrap();
    blocker.query_drop("CREATE TABLE snapshot_cut_cancel (id BIGINT PRIMARY KEY, amount BIGINT NOT NULL) ENGINE=InnoDB").await.unwrap();
    blocker
        .query_drop("LOCK TABLES snapshot_cut_cancel WRITE")
        .await
        .unwrap();

    let mut inspector = connect(&url).await;
    let cut_binding = binding("snapshot_cut_cancel", "int64");
    let opening = tokio::spawn(async move { MySqlSnapshotCut::open(&cut_binding, &url).await });
    let id = observed_lock_connection(&mut inspector).await;
    opening.abort();
    assert!(opening.await.err().expect("aborted opening").is_cancelled());
    blocker.query_drop("UNLOCK TABLES").await.unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        let remaining = "SELECT COUNT(*) FROM information_schema.PROCESSLIST WHERE ID = ?";
        while inspector
            .exec_first::<u64, _, _>(remaining, (id,))
            .await
            .unwrap()
            != Some(0)
        {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        inspector
            .query_drop("INSERT INTO snapshot_cut_cancel VALUES (1, 1)")
            .await
            .unwrap();
        inspector
            .query_drop("DROP TABLE snapshot_cut_cancel")
            .await
            .unwrap();
    })
    .await
    .unwrap();
}

async fn observed_lock_connection(inspector: &mut Conn) -> u64 {
    let pending =
        "SELECT ID FROM information_schema.PROCESSLIST WHERE INFO = 'FLUSH TABLES WITH READ LOCK'";
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        loop {
            if let Some(id) = inspector.query_first::<u64, _>(pending).await.unwrap() {
                return id;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap()
}
