//! Standalone initial snapshot cut for one `MySQL` 8.4 `InnoDB` table.

use std::{future::poll_fn, time::Duration};

use arrow::{datatypes::SchemaRef, record_batch::RecordBatch};
use calc_flow::{ConnectorIdentity, ProjectSourceBinding, Result, SecretResolver};
use datafusion::physical_plan::SendableRecordBatchStream;
use mysql_async::{Conn, Row, SslOpts, prelude::Queryable};

use super::{
    batch::{SnapshotConnection, ordered_snapshot_stream, select_columns},
    config::{BatchConfig, identifier},
    connect_using_ssl, database, endpoint, fail, identity, require_innodb,
    source::load_schema,
    start_snapshot,
};

const MAX_LOCK_SECONDS: u64 = 5;
const INITIAL_BINLOG_OFFSET: u64 = 4;

/// Exact source identity and next binary log position captured at the snapshot cut.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MySqlSnapshotPosition {
    server_uuid: String,
    file: String,
    offset: u64,
}

impl MySqlSnapshotPosition {
    /// Stable identity of the `MySQL` instance owning this binary log.
    pub fn server_uuid(&self) -> &str {
        &self.server_uuid
    }

    /// Binary log file name as published by the server.
    pub fn file(&self) -> &str {
        &self.file
    }

    /// Byte offset at which a subsequent decoder starts.
    pub fn offset(&self) -> u64 {
        self.offset
    }
}

/// Owns the read view and table metadata lock established at a binlog cut.
///
/// This proof is exposed to trusted native callers. Its position describes
/// the cut but cannot reopen the read view. Consume the cut to scan its rows,
/// or close it to release the view and the table's metadata lock.
pub struct MySqlSnapshotCut {
    position: MySqlSnapshotPosition,
    snapshot: SnapshotConnection,
    primary_key: Vec<String>,
    schema: SchemaRef,
    query: String,
    config: BatchConfig,
}

impl MySqlSnapshotCut {
    /// Captures a read-only snapshot and its exact file position.
    ///
    /// Both sessions use the binding's URL secret. The account requires SELECT
    /// on the target table and `FLUSH_TABLES` or `RELOAD` and `REPLICATION CLIENT`
    /// on the server. The binding declares the exact projected Arrow schema
    /// and normal finite `MySQL` row and byte budgets.
    ///
    /// # Errors
    /// Fails if the binding, server, table, schema, binary log, or its position
    /// falls outside the admitted contract, or if a lock or I/O times out.
    pub async fn open(
        binding: &ProjectSourceBinding,
        secrets: &dyn SecretResolver,
    ) -> Result<Self> {
        let config = validate_binding(binding)?;
        let url = endpoint(secrets)?;
        let ssl = config.connection.tls.then(SslOpts::default);
        Self::open_config(config, &url, ssl).await
    }

    pub(super) async fn open_config(
        config: BatchConfig,
        url: &str,
        ssl: Option<SslOpts>,
    ) -> Result<Self> {
        let mut snapshot = connect_bounded(&config, url, ssl.clone()).await?;
        let mut lock = connect_bounded(&config, url, ssl).await?;
        let limit = cut_limit(&config);
        let capture = tokio::time::timeout(limit, capture(&mut snapshot, &mut lock, &config))
            .await
            .map_err(|_| fail("open", "MySQL snapshot cut timed out"))??;
        lock.disconnect().await?;
        Ok(Self {
            position: capture.position,
            snapshot,
            primary_key: capture.primary_key,
            schema: capture.schema,
            query: capture.query,
            config,
        })
    }

    #[cfg(feature = "mysql-cdc")]
    pub(super) async fn verify_cdc_layout(
        &mut self,
        primary_key: &str,
        value_column: &str,
    ) -> Result<()> {
        check_cdc_layout(
            self.snapshot.conn(),
            &self.config,
            &self.primary_key,
            primary_key,
            value_column,
        )
        .await
    }

    /// Revalidate the server and relation at an existing cut. A fresh global
    /// read lock is necessary only to pair a new read view with a log offset.
    #[cfg(feature = "mysql-cdc")]
    pub(super) async fn validate_resume(
        config: &BatchConfig,
        url: &str,
        ssl: SslOpts,
        expected_uuid: &str,
        primary_key: &str,
        value_column: &str,
    ) -> Result<()> {
        let mut session = connect_bounded(config, url, Some(ssl)).await?;
        let conn = session.conn();
        let limit = cut_limit(config);
        let uuid = server_uuid(conn, limit).await?;
        if uuid != expected_uuid {
            return Err(fail(
                "open",
                "the saved position belongs to a different MySQL instance",
            ));
        }
        let status = database("open", limit, conn.query_first("SHOW BINARY LOG STATUS")).await?;
        position_from_status(uuid, status)?;
        let (_, keys, _) = anchor(conn, config, limit).await?;
        check_cdc_layout(conn, config, &keys, primary_key, value_column).await?;
        session.disconnect().await
    }

    /// Returns the binary log position captured while writers were frozen.
    pub fn position(&self) -> &MySqlSnapshotPosition {
        &self.position
    }

    /// Names of the validated primary-key columns in index order.
    pub fn primary_key(&self) -> &[String] {
        &self.primary_key
    }

    /// Exact ordered Arrow projection validated while holding the cut.
    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// Reads one bounded, primary-key-ordered scan in the same snapshot.
    pub fn into_scan(self) -> MySqlSnapshotScan {
        MySqlSnapshotScan(ordered_snapshot_stream(
            self.snapshot,
            &self.config,
            self.schema,
            self.query,
        ))
    }

    /// Releases the unconsumed snapshot and its table metadata lock.
    ///
    /// # Errors
    /// Returns a connector error if rollback or disconnect fails.
    pub async fn close(self) -> Result<()> {
        self.snapshot.finish(self.config.connection.timeout).await
    }
}

/// A single bounded scan of the captured table read view.
///
/// Exhausting or dropping this handle releases the snapshot. Retain the
/// handle across calls to preserve its primary-key order.
pub struct MySqlSnapshotScan(SendableRecordBatchStream);

impl MySqlSnapshotScan {
    /// Returns an Arrow record batch, or no batch after cleanup.
    ///
    /// # Errors
    /// Returns a connector error on I/O, decoding, or budget failure.
    pub async fn next_batch(&mut self) -> Result<Option<RecordBatch>> {
        poll_fn(|context| self.0.as_mut().poll_next(context))
            .await
            .transpose()
            .map_err(|error| {
                if let datafusion::common::DataFusionError::External(error) = error {
                    return error.downcast::<calc_flow::CalcFlowError>().map_or_else(
                        |_| fail("read", "MySQL snapshot scan failed"),
                        |error| *error,
                    );
                }
                fail("read", "MySQL snapshot scan failed")
            })
    }
}

fn validate_binding(binding: &ProjectSourceBinding) -> Result<BatchConfig> {
    let requested = &binding.connector;
    let requested =
        ConnectorIdentity::new(&requested.provider, &requested.name, &requested.version)?;
    if requested != identity() {
        return Err(fail(
            "open",
            "snapshot cut requires the MySQL connector identity",
        ));
    }
    BatchConfig::parse(binding)
}

struct Capture {
    position: MySqlSnapshotPosition,
    primary_key: Vec<String>,
    schema: SchemaRef,
    query: String,
}

#[cfg(feature = "mysql-cdc")]
type PhysicalColumn = (String, String, String, Option<String>, String);

#[cfg(feature = "mysql-cdc")]
async fn check_cdc_layout(
    conn: &mut Conn,
    config: &BatchConfig,
    actual_key: &[String],
    primary_key: &str,
    value_column: &str,
) -> Result<()> {
    if actual_key != [primary_key] {
        return Err(fail(
            "schema",
            "CDC requires the declared single-column primary key",
        ));
    }
    let columns: Vec<PhysicalColumn> = database(
            "schema",
            config.connection.timeout,
            conn.exec(
                "SELECT COLUMN_NAME, COLUMN_TYPE, IS_NULLABLE, COLLATION_NAME, EXTRA \
                 FROM information_schema.COLUMNS WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = ? \
                 ORDER BY ORDINAL_POSITION LIMIT 3",
                (&config.connection.table,),
            ),
        )
        .await?;
    if !exact_cdc_columns(&columns, primary_key, value_column) {
        return Err(fail(
            "schema",
            "CDC requires exactly the visible unsigned BIGINT primary key followed by NOT NULL utf8mb4_0900_ai_ci TEXT",
        ));
    }
    Ok(())
}

#[cfg(feature = "mysql-cdc")]
fn exact_cdc_columns(columns: &[PhysicalColumn], primary_key: &str, value_column: &str) -> bool {
    let [primary, value] = columns else {
        return false;
    };
    let valid = |column: &PhysicalColumn, name: &str, type_name: &str, collation: Option<&str>| {
        column.0 == name
            && column.1 == type_name
            && column.2 == "NO"
            && column.3.as_deref() == collation
            && (column.4.is_empty() || (name == primary_key && column.4 == "auto_increment"))
    };
    valid(primary, primary_key, "bigint unsigned", None)
        && valid(value, value_column, "text", Some("utf8mb4_0900_ai_ci"))
}

async fn connect_bounded(
    config: &BatchConfig,
    url: &str,
    ssl: Option<SslOpts>,
) -> Result<SnapshotConnection> {
    let mut conn = SnapshotConnection::new(
        connect_using_ssl(url, &config.connection, config.bytes, ssl).await?,
    );
    let version = conn.conn().server_version();
    if (version.0, version.1) != (8, 4) {
        return Err(fail("open", "snapshot cut requires MySQL 8.4"));
    }
    database(
        "open",
        config.connection.timeout,
        conn.conn().exec_drop(
            "SET SESSION lock_wait_timeout = ?",
            (cut_limit(config).as_secs(),),
        ),
    )
    .await?;
    Ok(conn)
}

fn cut_limit(config: &BatchConfig) -> Duration {
    config
        .connection
        .timeout
        .min(Duration::from_secs(MAX_LOCK_SECONDS))
}

async fn capture(
    snapshot: &mut SnapshotConnection,
    lock: &mut SnapshotConnection,
    config: &BatchConfig,
) -> Result<Capture> {
    let limit = cut_limit(config);
    acquire(lock.conn(), limit).await?;
    let position = capture_position(lock.conn(), snapshot.conn(), limit).await?;
    let (schema, primary_key, query) = anchor(snapshot.conn(), config, limit).await?;
    database("open", limit, lock.conn().query_drop("UNLOCK TABLES")).await?;
    Ok(Capture {
        position,
        primary_key,
        schema,
        query,
    })
}

async fn acquire(conn: &mut Conn, limit: Duration) -> Result<()> {
    database(
        "open",
        limit,
        conn.query_drop("FLUSH TABLES WITH READ LOCK"),
    )
    .await
}

async fn server_uuid(lock: &mut Conn, limit: Duration) -> Result<String> {
    let details = database::<Option<(String, u8, String)>>(
        "open",
        limit,
        lock.query_first("SELECT @@GLOBAL.server_uuid, @@GLOBAL.log_bin, @@GLOBAL.binlog_format"),
    )
    .await?;
    configured_server(details)
}

async fn capture_position(
    lock: &mut Conn,
    snapshot: &mut Conn,
    limit: Duration,
) -> Result<MySqlSnapshotPosition> {
    let server_uuid = server_uuid(lock, limit).await?;
    let observed_uuid: Option<String> = database(
        "open",
        limit,
        snapshot.query_first("SELECT @@GLOBAL.server_uuid"),
    )
    .await?;
    if observed_uuid.as_deref() != Some(&server_uuid) {
        return Err(fail(
            "open",
            "snapshot and lock sessions reached different MySQL servers",
        ));
    }
    let status = database("open", limit, lock.query_first("SHOW BINARY LOG STATUS")).await?;
    position_from_status(server_uuid, status)
}

fn configured_server(details: Option<(String, u8, String)>) -> Result<String> {
    match details {
        Some((uuid, 1, format)) if format == "ROW" && valid_server_uuid(&uuid) => Ok(uuid),
        _ => Err(fail(
            "open",
            "snapshot cut requires a server UUID and ROW binary logging",
        )),
    }
}

fn valid_server_uuid(uuid: &str) -> bool {
    let mut parts = uuid.split('-');
    [8, 4, 4, 4, 12].into_iter().all(|length| {
        parts.next().is_some_and(|part| {
            part.len() == length && part.bytes().all(|byte| byte.is_ascii_hexdigit())
        })
    }) && parts.next().is_none()
}

fn position_from_status(server_uuid: String, status: Option<Row>) -> Result<MySqlSnapshotPosition> {
    let row = status.ok_or_else(|| fail("open", "MySQL binary log status is unavailable"))?;
    require_unfiltered(&row)?;
    let file = field::<String>(&row, "File")?;
    let offset = field::<u64>(&row, "Position")?;
    if !valid_file(&file) || offset < INITIAL_BINLOG_OFFSET {
        return Err(fail(
            "open",
            "snapshot cut requires a valid binlog file position",
        ));
    }
    Ok(MySqlSnapshotPosition {
        server_uuid,
        file,
        offset,
    })
}

fn require_unfiltered(row: &Row) -> Result<()> {
    let included = field::<String>(row, "Binlog_Do_DB")?;
    let excluded = field::<String>(row, "Binlog_Ignore_DB")?;
    if included.is_empty() && excluded.is_empty() {
        Ok(())
    } else {
        Err(fail(
            "open",
            "snapshot cut requires an unfiltered binary log",
        ))
    }
}

fn field<T: mysql_async::prelude::FromValue>(row: &Row, name: &str) -> Result<T> {
    row.get_opt::<T, _>(name)
        .and_then(std::result::Result::ok)
        .ok_or_else(|| fail("open", "MySQL returned incomplete binary log status"))
}

fn valid_file(file: &str) -> bool {
    let Some((name, sequence)) = file.rsplit_once('.') else {
        return false;
    };
    !name.is_empty()
        && file.len() <= 255
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
        && !sequence.is_empty()
        && sequence.bytes().all(|byte| byte.is_ascii_digit())
}

async fn anchor(
    conn: &mut Conn,
    config: &BatchConfig,
    limit: Duration,
) -> Result<(SchemaRef, Vec<String>, String)> {
    let table = identifier(&config.connection.table)?;
    start_snapshot(conn, limit).await?;
    // Resolve the table while frozen and hold its metadata lock until rollback.
    database(
        "schema",
        limit,
        conn.query_drop(format!("SELECT 1 FROM {table} LIMIT 0")),
    )
    .await?;
    require_innodb(conn, &config.connection.table, limit).await?;
    let schema = load_schema(conn, &config.connection, &config.columns).await?;
    let primary_key = load_primary_key(conn, config, limit).await?;
    let query = ordered_query(&table, &schema, &primary_key)?;
    Ok((schema, primary_key, query))
}

fn ordered_query(table: &str, schema: &SchemaRef, primary_key: &[String]) -> Result<String> {
    let ordering = primary_key
        .iter()
        .map(|name| identifier(name))
        .collect::<Result<Vec<_>>>()?;
    let select = select_columns(table, schema)?;
    Ok(format!("{select} ORDER BY {}", ordering.join(", ")))
}

async fn load_primary_key(
    conn: &mut Conn,
    config: &BatchConfig,
    limit: Duration,
) -> Result<Vec<String>> {
    let key: Vec<(Option<String>, Option<u64>)> = database(
        "schema",
        limit,
        conn.exec(
            "SELECT COLUMN_NAME, SUB_PART FROM information_schema.STATISTICS WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = ? AND INDEX_NAME = 'PRIMARY' ORDER BY SEQ_IN_INDEX",
            (&config.connection.table,),
        ),
    )
    .await?;
    if key.is_empty() {
        return Err(fail("schema", "snapshot cut requires a primary key"));
    }
    key.into_iter()
        .map(|(column, prefix)| match (column, prefix) {
            (Some(name), None) => Ok(name),
            _ => Err(fail(
                "schema",
                "snapshot cut requires full primary-key columns",
            )),
        })
        .collect()
}

#[cfg(all(test, feature = "mysql-cdc"))]
mod layout_tests {
    #[test]
    fn admits_auto_increment_only_on_the_unsigned_primary_key() {
        let mut columns = [
            (
                "id".into(),
                "bigint unsigned".into(),
                "NO".into(),
                None,
                "auto_increment".into(),
            ),
            (
                "body".into(),
                "text".into(),
                "NO".into(),
                Some("utf8mb4_0900_ai_ci".into()),
                String::new(),
            ),
        ];
        assert!(super::exact_cdc_columns(&columns, "id", "body"));
        columns[1].4 = "VIRTUAL GENERATED".into();
        assert!(!super::exact_cdc_columns(&columns, "id", "body"));
    }
}
