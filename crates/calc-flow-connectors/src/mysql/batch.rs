//! Finite `MySQL` scans inside one read-only `InnoDB` snapshot.

use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use arrow::datatypes::SchemaRef;
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use async_trait::async_trait;
use calc_flow::{
    ConnectorDescriptor, ConnectorKind, DeliveryCapability, FiniteSourceFactory,
    OpenedFiniteSource, ProjectSourceBinding, Result, SecretResolver, TransactionSupport,
};
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::DataFusionError;
use datafusion::execution::TaskContext;
use datafusion::logical_expr::{Expr, TableType};
use datafusion::physical_plan::stream::RecordBatchReceiverStreamBuilder;
use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
use datafusion::physical_plan::{ExecutionPlan, SendableRecordBatchStream};
use mysql_async::{Conn, Row, prelude::Queryable};
use tokio::runtime::Handle;
use tokio::sync::mpsc::Sender;

use super::config::{BatchConfig, identifier};
use super::source::{load_schema, row_bytes};
use super::{connect, database, descriptor, endpoint, fail, require_innodb, types};

const CLOSE_TIMEOUT: Duration = Duration::from_secs(2);

type BatchSender = Sender<datafusion::common::Result<RecordBatch>>;

pub(super) struct MySqlBatchSourceFactory(ConnectorDescriptor);

impl MySqlBatchSourceFactory {
    pub(super) fn new() -> Self {
        let mut descriptor = descriptor();
        descriptor.kind = ConnectorKind::Source;
        descriptor.capabilities.delivery = DeliveryCapability::BestEffort;
        descriptor.capabilities.polling = false;
        descriptor.capabilities.transaction = TransactionSupport::None;
        descriptor.config_schema.retain(|key, _| {
            matches!(
                key.as_str(),
                "table" | "tls" | "timeout_seconds" | "max_batch_rows" | "max_batch_bytes"
            )
        });
        Self(descriptor)
    }
}

#[async_trait]
impl FiniteSourceFactory for MySqlBatchSourceFactory {
    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.0
    }

    fn validate(&self, binding: &ProjectSourceBinding) -> Result<()> {
        BatchConfig::parse(binding).map(drop)
    }

    async fn open(
        &self,
        binding: &ProjectSourceBinding,
        secrets: &dyn SecretResolver,
    ) -> Result<OpenedFiniteSource> {
        let config = BatchConfig::parse(binding)?;
        let url = endpoint(secrets)?;
        let table = SnapshotTable::open(config, &url).await?;
        Ok(OpenedFiniteSource {
            provider: Arc::new(table),
            snapshot: None,
        })
    }
}

pub(super) struct SnapshotConnection {
    conn: Option<Conn>,
    runtime: Handle,
}

impl SnapshotConnection {
    pub(super) fn new(conn: Conn) -> Self {
        Self {
            conn: Some(conn),
            runtime: Handle::current(),
        }
    }

    pub(super) fn conn(&mut self) -> &mut Conn {
        self.conn.as_mut().expect("open snapshot connection")
    }

    pub(super) async fn finish(mut self, timeout: Duration) -> Result<()> {
        database("close", timeout, self.conn().query_drop("ROLLBACK")).await?;
        self.disconnect().await
    }

    pub(super) async fn disconnect(mut self) -> Result<()> {
        let conn = self.conn.take().expect("open snapshot connection");
        database("close", CLOSE_TIMEOUT, conn.disconnect()).await
    }
}

impl fmt::Debug for SnapshotConnection {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SnapshotConnection")
            .finish_non_exhaustive()
    }
}

impl Drop for SnapshotConnection {
    fn drop(&mut self) {
        if let Some(conn) = self.conn.take() {
            // MySQL's ordinary Conn drop drains pending rows before disconnecting.
            // Owning disconnect under a timeout gives cancellation a bounded close.
            self.runtime.spawn(async move {
                let _ = tokio::time::timeout(CLOSE_TIMEOUT, conn.disconnect()).await;
            });
        }
    }
}

#[derive(Debug)]
struct SnapshotTable {
    connection: Arc<Mutex<Option<SnapshotConnection>>>,
    schema: SchemaRef,
    table: String,
    timeout: Duration,
    batch_rows: usize,
    batch_bytes: u64,
}

impl SnapshotTable {
    async fn open(config: BatchConfig, url: &str) -> Result<Self> {
        let connection = &config.connection;
        let mut snapshot = SnapshotConnection::new(connect(url, connection, config.bytes).await?);
        let table = identifier(&connection.table)?;
        let schema = anchor_snapshot(snapshot.conn(), &config, &table).await?;
        Ok(Self {
            connection: Arc::new(Mutex::new(Some(snapshot))),
            schema,
            table,
            timeout: connection.timeout,
            batch_rows: config.rows,
            batch_bytes: config.bytes,
        })
    }
}

async fn anchor_snapshot(conn: &mut Conn, config: &BatchConfig, table: &str) -> Result<SchemaRef> {
    let connection = &config.connection;
    let timeout = connection.timeout;
    database(
        "open",
        timeout,
        conn.query_drop("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ"),
    )
    .await?;
    database(
        "open",
        timeout,
        conn.query_drop("START TRANSACTION READ ONLY"),
    )
    .await?;
    // Resolve the table and keep its metadata lock before opening the read view.
    database(
        "schema",
        timeout,
        conn.query_drop(format!("SELECT 1 FROM {table} LIMIT 0")),
    )
    .await?;
    require_innodb(conn, &connection.table, timeout).await?;
    let schema = load_schema(conn, connection, &config.columns).await?;
    // A consistent table read anchors the view before returning the provider.
    database(
        "open",
        timeout,
        conn.query_drop(format!("SELECT 1 FROM {table} LIMIT 1")),
    )
    .await?;
    Ok(schema)
}

#[async_trait]
impl TableProvider for SnapshotTable {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    async fn scan(
        &self,
        _state: &dyn Session,
        projection: Option<&[usize]>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
        let schema = projection
            .map(|indices| self.schema.project(indices).map(Arc::new))
            .transpose()?
            .unwrap_or_else(|| self.schema());
        let query = select_columns(&self.table, &schema).map_err(external)?;
        let partition = SnapshotPartition {
            connection: Arc::clone(&self.connection),
            schema: Arc::clone(&schema),
            query,
            timeout: self.timeout,
            batch_rows: self.batch_rows,
            batch_bytes: self.batch_bytes,
        };
        Ok(Arc::new(StreamingTableExec::try_new(
            schema,
            vec![Arc::new(partition)],
            None,
            [],
            false,
            None,
        )?))
    }
}

pub(super) fn select_columns(table: &str, schema: &SchemaRef) -> Result<String> {
    let columns = schema
        .fields()
        .iter()
        .map(|field| identifier(field.name()))
        .collect::<Result<Vec<_>>>()?;
    let selection = if columns.is_empty() {
        "1".into()
    } else {
        columns.join(", ")
    };
    Ok(format!("SELECT {selection} FROM {table}"))
}

fn external(error: calc_flow::CalcFlowError) -> DataFusionError {
    DataFusionError::External(Box::new(error))
}

#[derive(Clone, Debug)]
struct SnapshotPartition {
    connection: Arc<Mutex<Option<SnapshotConnection>>>,
    schema: SchemaRef,
    query: String,
    timeout: Duration,
    batch_rows: usize,
    batch_bytes: u64,
}

impl PartitionStream for SnapshotPartition {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _context: Arc<TaskContext>) -> SendableRecordBatchStream {
        self.clone().stream()
    }
}

pub(super) fn ordered_snapshot_stream(
    snapshot: SnapshotConnection,
    config: &BatchConfig,
    schema: SchemaRef,
    query: String,
) -> SendableRecordBatchStream {
    SnapshotPartition {
        connection: Arc::new(Mutex::new(Some(snapshot))),
        schema,
        query,
        timeout: config.connection.timeout,
        batch_rows: config.rows,
        batch_bytes: config.bytes,
    }
    .stream()
}

impl SnapshotPartition {
    fn stream(self) -> SendableRecordBatchStream {
        let mut builder = RecordBatchReceiverStreamBuilder::new(Arc::clone(&self.schema), 1);
        let sender = builder.tx();
        builder.spawn(async move { self.run(&sender).await.map_err(external) });
        builder.build()
    }

    async fn run(&self, sender: &BatchSender) -> Result<()> {
        let mut connection = self
            .connection
            .lock()
            .map_err(|_| fail("read", "MySQL snapshot connection was poisoned"))?
            .take()
            .ok_or_else(|| fail("read", "MySQL snapshot has already been scanned"))?;
        tokio::select! {
            biased;
            () = sender.closed() => return Ok(()),
            result = self.read_batches(connection.conn(), sender) => result?,
        }
        if sender.is_closed() {
            return Ok(());
        }
        connection.finish(self.timeout).await
    }

    async fn read_batches(&self, conn: &mut Conn, sender: &BatchSender) -> Result<()> {
        let mut result = database("read", self.timeout, conn.exec_iter(&self.query, ())).await?;
        let mut batch = RowBatch::new(self);
        while let Some(row) = database("read", self.timeout, result.next()).await? {
            if !batch.push(row, sender).await? {
                return Ok(());
            }
        }
        database("read", self.timeout, result.drop_result()).await?;
        batch.flush(sender).await.map(drop)
    }
}

struct RowBatch<'a> {
    scan: &'a SnapshotPartition,
    rows: Vec<Row>,
    bytes: u64,
}

impl<'a> RowBatch<'a> {
    fn new(scan: &'a SnapshotPartition) -> Self {
        Self {
            scan,
            rows: Vec::new(),
            bytes: 0,
        }
    }

    async fn push(&mut self, row: Row, sender: &BatchSender) -> Result<bool> {
        let bytes = row_bytes(&row);
        if bytes > self.scan.batch_bytes {
            return Err(fail("read", "MySQL row exceeds max_batch_bytes"));
        }
        if self.is_full(bytes) && !self.flush(sender).await? {
            return Ok(false);
        }
        self.bytes += bytes;
        self.rows.push(row);
        Ok(true)
    }

    fn is_full(&self, next_bytes: u64) -> bool {
        self.rows.len() == self.scan.batch_rows || next_bytes > self.scan.batch_bytes - self.bytes
    }

    async fn flush(&mut self, sender: &BatchSender) -> Result<bool> {
        if self.rows.is_empty() {
            return Ok(true);
        }
        let batch = decode(&self.rows, &self.scan.schema)?;
        if batch.get_array_memory_size() as u64 > self.scan.batch_bytes {
            return Err(fail("read", "decoded MySQL batch exceeds max_batch_bytes"));
        }
        self.rows.clear();
        self.bytes = 0;
        Ok(sender.send(Ok(batch)).await.is_ok())
    }
}

fn decode(rows: &[Row], schema: &SchemaRef) -> Result<RecordBatch> {
    if schema.fields().is_empty() {
        let options = RecordBatchOptions::new().with_row_count(Some(rows.len()));
        return RecordBatch::try_new_with_options(Arc::clone(schema), Vec::new(), &options)
            .map_err(|_| fail("decode", "invalid MySQL empty projection"));
    }
    types::record(rows, Arc::clone(schema))
}
