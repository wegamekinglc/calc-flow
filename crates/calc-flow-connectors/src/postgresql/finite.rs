//! A bounded, repeatable-read `PostgreSQL` cursor owned by a finite plan run.

use std::sync::{Arc, Mutex};

use arrow::datatypes::SchemaRef;
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use async_trait::async_trait;
use calc_flow::{
    CalcFlowError, ConnectorDescriptor, ConnectorKind, FiniteSourceFactory, OpenedFiniteSource,
    ProjectSourceBinding, Result, SecretResolver,
};
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::{DataFusionError, Result as FusionResult};
use datafusion::execution::TaskContext;
use datafusion::logical_expr::{Expr, TableType};
use datafusion::physical_plan::stream::RecordBatchReceiverStreamBuilder;
use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
use datafusion::physical_plan::{ExecutionPlan, SendableRecordBatchStream};
use futures_util::TryStreamExt;
use tokio::sync::mpsc;
use tokio_postgres::{Client, Row, Statement};

use crate::arrow_schema::schema_from_spec;
use crate::database_types::{PgColumn, arrow_schema, pg_identifiers, record_batch};
use crate::options::u64_option;

use super::{
    ConnectionDriver, connect_postgres, fail, fetch_columns, parse_source_endpoint,
    postgresql_connector_descriptor, resolve_connection_url,
};

const OPTIONS: &[&str] = &["table", "mode", "max_batch_rows", "max_batch_bytes"];

#[derive(Debug)]
struct ScanOptions {
    table: String,
    rows: u64,
    bytes: u64,
}

impl ScanOptions {
    fn parse(binding: &ProjectSourceBinding) -> Result<Self> {
        validate_source(binding)?;
        Ok(Self {
            table: parse_source_endpoint(&binding.options)?,
            rows: bound(binding, "max_batch_rows", 8192, 65_536)?,
            bytes: bound(binding, "max_batch_bytes", 8 << 20, 256 << 20)?,
        })
    }
}

fn invalid(field: &str, message: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: field.into(),
        message: message.into(),
    }
}

fn validate_source(binding: &ProjectSourceBinding) -> Result<()> {
    if binding.format.is_some() {
        return Err(invalid(
            "format",
            "native PostgreSQL snapshots do not use a payload format",
        ));
    }
    if binding
        .options
        .keys()
        .any(|name| !OPTIONS.contains(&name.as_str()))
    {
        return Err(invalid(
            "options",
            "unexpected finite PostgreSQL snapshot option",
        ));
    }
    if binding
        .options
        .get("mode")
        .is_some_and(|value| value.as_str() != Some("snapshot"))
    {
        return Err(invalid("mode", "finite PostgreSQL uses snapshot mode"));
    }
    if binding.schema.is_empty() {
        return Err(invalid(
            "schema",
            "finite PostgreSQL requires a declared source schema",
        ));
    }
    pg_identifiers(&binding.schema)?;
    schema_from_spec(&binding.schema).map(drop)
}

fn bound(binding: &ProjectSourceBinding, key: &str, default: u64, max: u64) -> Result<u64> {
    let value = u64_option(&binding.options, key)?.unwrap_or(default);
    if (1..=max).contains(&value) {
        return Ok(value);
    }
    Err(invalid(key, &format!("expected 1 through {max}")))
}

pub(super) struct SnapshotFactory(ConnectorDescriptor);

impl SnapshotFactory {
    pub(super) fn new() -> Self {
        let mut descriptor = postgresql_connector_descriptor();
        descriptor.kind = ConnectorKind::Source;
        descriptor
            .config_schema
            .retain(|name, _| OPTIONS.contains(&name.as_str()));
        Self(descriptor)
    }
}

#[async_trait]
impl FiniteSourceFactory for SnapshotFactory {
    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.0
    }

    fn validate(&self, binding: &ProjectSourceBinding) -> Result<()> {
        ScanOptions::parse(binding).map(drop)
    }

    async fn open(
        &self,
        binding: &ProjectSourceBinding,
        secrets: &dyn SecretResolver,
    ) -> Result<OpenedFiniteSource> {
        let options = ScanOptions::parse(binding)?;
        let schema = schema_from_spec(&binding.schema)?;
        let url = resolve_connection_url(secrets, "url")?;
        let snapshot = Snapshot::open(&url, &options, &schema).await?;
        Ok(OpenedFiniteSource {
            provider: Arc::new(SnapshotTable {
                options,
                schema,
                columns: snapshot.columns.clone(),
                snapshot: Arc::new(Mutex::new(Some(snapshot))),
            }),
            snapshot: None,
        })
    }
}

struct Snapshot {
    client: Client,
    driver: ConnectionDriver,
    columns: Vec<PgColumn>,
}

impl Drop for Snapshot {
    fn drop(&mut self) {
        // Dropping the receiver or plan closes the connection even during a FETCH.
        self.driver.abort();
    }
}

impl Snapshot {
    async fn open(url: &str, options: &ScanOptions, schema: &SchemaRef) -> Result<Self> {
        let (client, driver) = connect_postgres(url).await?;
        let mut snapshot = Self {
            client,
            driver,
            columns: Vec::new(),
        };
        snapshot
            .client
            .batch_execute("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .await
            .map_err(|error| fail("open", &error.to_string()))?;
        let table = quote_identifier(&options.table);
        // The catalog snapshot and cursor must refer to the same locked relation.
        let lock = format!("LOCK TABLE {table} IN ACCESS SHARE MODE");
        snapshot
            .client
            .batch_execute(&lock)
            .await
            .map_err(|error| fail("open", &error.to_string()))?;
        snapshot.columns = declared_columns(&snapshot.client, &table, schema).await?;
        Ok(snapshot)
    }

    async fn run(
        self,
        partition: PgPartition,
        sender: mpsc::Sender<FusionResult<RecordBatch>>,
    ) -> Result<()> {
        let selected = column_selection(&partition.columns);
        let statement = format!(
            "DECLARE calc_flow_batch_scan NO SCROLL CURSOR FOR SELECT {selected} FROM {}",
            quote_identifier(&partition.table)
        );
        self.client
            .batch_execute(&statement)
            .await
            .map_err(|error| fail("read", &error.to_string()))?;
        let result = self.fetch(&partition, &sender).await;
        let ended = self.client.batch_execute("ROLLBACK").await;
        result?;
        ended.map_err(|error| fail("close", &error.to_string()))
    }

    async fn fetch(
        &self,
        partition: &PgPartition,
        sender: &mpsc::Sender<FusionResult<RecordBatch>>,
    ) -> Result<()> {
        let sql = format!("FETCH FORWARD {} FROM calc_flow_batch_scan", partition.rows);
        let statement = self
            .client
            .prepare(&sql)
            .await
            .map_err(|error| fail("read", &error.to_string()))?;
        while !sender.is_closed() {
            let rows = self.fetch_rows(&statement, partition.bytes).await?;
            if rows.is_empty() {
                return Ok(());
            }
            let batch = partition.decode(&rows)?;
            if sender.send(Ok(batch)).await.is_err() {
                return Ok(());
            }
        }
        Ok(())
    }

    async fn fetch_rows(&self, statement: &Statement, byte_limit: u64) -> Result<Vec<Row>> {
        let rows = self
            .client
            .query_raw(statement, std::iter::empty::<&str>())
            .await
            .map_err(|error| fail("read", &error.to_string()))?;
        let mut rows = std::pin::pin!(rows);
        let mut values = Vec::new();
        let mut bytes = 0u64;
        while let Some(row) = rows
            .as_mut()
            .try_next()
            .await
            .map_err(|error| fail("read", &error.to_string()))?
        {
            let received = u64::try_from(row.raw_size_bytes()).unwrap_or(u64::MAX);
            bytes = bytes.saturating_add(received);
            if bytes > byte_limit {
                return Err(fail("read", "PostgreSQL wire rows exceed max_batch_bytes"));
            }
            values.push(row);
        }
        Ok(values)
    }
}

fn column_selection(columns: &[PgColumn]) -> String {
    if columns.is_empty() {
        return "1".into();
    }
    columns
        .iter()
        .map(|column| quote_identifier(&column.name))
        .collect::<Vec<_>>()
        .join(", ")
}

fn quote_identifier(name: &str) -> String {
    // Names have already passed the connector's lowercase identifier admission.
    format!("\"{name}\"")
}

async fn declared_columns(
    client: &Client,
    table: &str,
    schema: &SchemaRef,
) -> Result<Vec<PgColumn>> {
    let catalog = fetch_columns(client, table)
        .await
        .map_err(|error| fail("open", &error.to_string()))?;
    let columns = schema
        .fields()
        .iter()
        .map(|field| {
            catalog
                .iter()
                .find(|column| &column.name == field.name())
                .cloned()
                .ok_or_else(|| {
                    fail(
                        "open",
                        &format!("projection column {:?} is missing", field.name()),
                    )
                })
        })
        .collect::<Result<Vec<_>>>()?;
    if arrow_schema(&columns)? != *schema {
        return Err(fail(
            "open",
            "table schema differs from the declared Arrow projection",
        ));
    }
    Ok(columns)
}

type OwnedSnapshot = Arc<Mutex<Option<Snapshot>>>;

#[derive(Debug)]
struct SnapshotTable {
    options: ScanOptions,
    schema: SchemaRef,
    columns: Vec<PgColumn>,
    snapshot: OwnedSnapshot,
}

impl std::fmt::Debug for Snapshot {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PostgresSnapshot")
            .finish_non_exhaustive()
    }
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
    ) -> FusionResult<Arc<dyn ExecutionPlan>> {
        let (schema, columns) = self.project(projection)?;
        let partition = PgPartition {
            schema: Arc::clone(&schema),
            snapshot: Arc::clone(&self.snapshot),
            table: self.options.table.clone(),
            rows: self.options.rows,
            bytes: self.options.bytes,
            columns,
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

impl SnapshotTable {
    fn project(&self, projection: Option<&[usize]>) -> FusionResult<(SchemaRef, Vec<PgColumn>)> {
        let Some(indices) = projection else {
            return Ok((self.schema(), self.columns.clone()));
        };
        let schema = Arc::new(self.schema.project(indices)?);
        let columns = indices
            .iter()
            .map(|&index| self.columns[index].clone())
            .collect();
        Ok((schema, columns))
    }
}

#[derive(Clone, Debug)]
struct PgPartition {
    schema: SchemaRef,
    snapshot: OwnedSnapshot,
    table: String,
    rows: u64,
    bytes: u64,
    columns: Vec<PgColumn>,
}

impl PartitionStream for PgPartition {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _context: Arc<TaskContext>) -> SendableRecordBatchStream {
        let mut stream = RecordBatchReceiverStreamBuilder::new(Arc::clone(&self.schema), 1);
        let sender = stream.tx();
        let partition = self.clone();
        stream.spawn(async move {
            let snapshot = partition.take_snapshot()?;
            snapshot
                .run(partition, sender)
                .await
                .map_err(|error| DataFusionError::External(Box::new(error)))
        });
        stream.build()
    }
}

impl PgPartition {
    fn take_snapshot(&self) -> FusionResult<Snapshot> {
        self.snapshot
            .lock()
            .map_err(|_| {
                DataFusionError::Execution("PostgreSQL snapshot state is unavailable".into())
            })?
            .take()
            .ok_or_else(|| {
                DataFusionError::Execution("PostgreSQL snapshot can execute only once".into())
            })
    }

    fn decode(&self, rows: &[Row]) -> Result<RecordBatch> {
        let batch = if self.columns.is_empty() {
            RecordBatch::try_new_with_options(
                Arc::clone(&self.schema),
                vec![],
                &RecordBatchOptions::new().with_row_count(Some(rows.len())),
            )
            .map_err(|error| fail("read", &error.to_string()))?
        } else {
            record_batch(&self.columns, rows)?
        };
        if u64::try_from(batch.get_array_memory_size()).unwrap_or(u64::MAX) > self.bytes {
            return Err(fail("read", "PostgreSQL batch exceeds max_batch_bytes"));
        }
        Ok(batch)
    }
}
