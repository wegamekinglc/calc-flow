use super::{
    config::{SinkConfig, SinkMode, identifier},
    connect, database, fail, require_innodb, types,
};
use arrow::{
    datatypes::{Schema, SchemaRef},
    ipc::{reader::StreamReader, writer::StreamWriter},
    record_batch::RecordBatch,
};
use async_trait::async_trait;
use calc_flow::{Batch, Epoch, JsonMap, Result, SinkRecovery, StreamSink, TransactionalStreamSink};
use mysql_async::{Conn, Transaction, TxOpts, Value, prelude::Queryable};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    io::Cursor as IoCursor,
    sync::Arc,
};

pub(super) const LEDGER: &str = "calc_flow_mysql_epoch_ledger";
const SEGMENT: &str = "prepared-arrow";

/// Bytes the Arrow IPC stream end-of-stream marker appends at `finish`.
const EOS_BYTES: u64 = 8;

pub(super) struct MySqlSink {
    config: SinkConfig,
    url: Option<String>,
    conn: Option<Conn>,
    active: Option<Epoch>,
    records: Vec<RecordBatch>,
    schema: Option<SchemaRef>,
    schema_hash: Option<String>,
    rows: u64,
    memory: u64,
    encoder: Option<StreamWriter<Vec<u8>>>,
    insert: Option<InsertSql>,
    prepared: Option<Vec<u8>>,
    prepared_sha256: Option<String>,
}

impl MySqlSink {
    pub fn new(config: SinkConfig, url: String) -> Self {
        Self {
            config,
            url: Some(url),
            conn: None,
            active: None,
            records: Vec::new(),
            schema: None,
            schema_hash: None,
            rows: 0,
            memory: 0,
            encoder: None,
            insert: None,
            prepared: None,
            prepared_sha256: None,
        }
    }

    async fn open_connection(&mut self) -> Result<()> {
        let url = self
            .url
            .take()
            .ok_or_else(|| fail("open", "sink already opened"))?;
        let mut conn = connect(&url, &self.config.connection, self.config.bytes).await?;
        require_innodb(
            &mut conn,
            &self.config.connection.table,
            self.config.connection.timeout,
        )
        .await?;
        if self.config.mode == SinkMode::Transactional {
            self.prepare_ledger(&mut conn).await?;
        }
        self.conn = Some(conn);
        Ok(())
    }

    async fn prepare_ledger(&self, conn: &mut Conn) -> Result<()> {
        database("open", self.config.connection.timeout, conn.query_drop(format!(
            "CREATE TABLE IF NOT EXISTS {LEDGER} (identity_hash BINARY(32) NOT NULL, epoch BIGINT UNSIGNED NOT NULL, payload_hash BINARY(32) NOT NULL, rows_written BIGINT UNSIGNED NOT NULL, PRIMARY KEY (identity_hash, epoch)) ENGINE=InnoDB"
        ))).await?;
        require_innodb(conn, LEDGER, self.config.connection.timeout).await?;
        let columns: Vec<(String, String, String)> = database("open", self.config.connection.timeout, conn.exec(
            "SELECT COLUMN_NAME, COLUMN_TYPE, IS_NULLABLE FROM information_schema.COLUMNS WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = ? ORDER BY ORDINAL_POSITION", (LEDGER,)
        )).await?;
        validate_ledger_columns(&columns)?;
        let keys: Vec<String> = database("open", self.config.connection.timeout, conn.exec(
            "SELECT COLUMN_NAME FROM information_schema.STATISTICS WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = ? AND INDEX_NAME = 'PRIMARY' ORDER BY SEQ_IN_INDEX", (LEDGER,)
        )).await?;
        if keys != ["identity_hash", "epoch"] {
            return Err(fail("open", "epoch ledger primary key is incompatible"));
        }
        Ok(())
    }

    fn stage(&mut self, batch: &Batch) -> Result<()> {
        if self.prepared.is_some() {
            return Err(fail("write", "epoch is already prepared"));
        }
        let payload = batch
            .table_payload()
            .map_err(|_| fail("write", "MySQL sink requires table batches"))?;
        let schema = payload.schema();
        let insert = self.check_staging_schema(schema)?;
        let (rows, memory) = self.staged_totals(batch.num_rows() as u64, payload.batches())?;
        payload.batches().iter().try_for_each(validate_record)?;
        // Only transactional epochs publish a prepared Arrow segment. Ordinary
        // append/upsert writes use the staged record batches directly and would
        // otherwise encode the whole payload for bytes no caller ever reads.
        if self.config.mode == SinkMode::Transactional {
            self.append_encoded(schema, payload.batches())?;
        }
        self.records.extend(payload.batches().iter().cloned());
        self.schema.get_or_insert_with(|| Arc::clone(schema));
        self.rows = rows;
        self.memory = memory;
        self.insert = insert.or_else(|| self.insert.take());
        Ok(())
    }

    fn check_staging_schema(&self, schema: &SchemaRef) -> Result<Option<InsertSql>> {
        if let Some(current) = self.schema.as_ref() {
            if !Arc::ptr_eq(current, schema) && current != schema {
                return Err(fail("write", "Arrow schema changed within epoch"));
            }
            return Ok(None);
        }
        InsertSql::parse(&self.config, schema.as_ref()).map(Some)
    }

    fn append_encoded(&mut self, schema: &SchemaRef, records: &[RecordBatch]) -> Result<()> {
        let initialized_here = self.encoder.is_none();
        if initialized_here {
            let writer = StreamWriter::try_new(Vec::new(), schema.as_ref())
                .map_err(|_| fail("write", "cannot encode Arrow schema"))?;
            if writer.get_ref().len() as u64 + EOS_BYTES > self.config.bytes {
                return Err(fail("write", "encoded epoch exceeds max_epoch_bytes"));
            }
            self.encoder = Some(writer);
        }
        let limit = self.config.bytes;
        let writer = self.encoder.as_mut().expect("encoder initialized");
        let before = writer.get_ref().len();
        let result = records.iter().try_for_each(|record| {
            writer
                .write(record)
                .map_err(|_| fail("write", "cannot encode Arrow record"))?;
            if writer.get_ref().len() as u64 + EOS_BYTES > limit {
                return Err(fail("write", "encoded epoch exceeds max_epoch_bytes"));
            }
            Ok(())
        });
        if result.is_err() {
            if initialized_here {
                // Roll back the encoder created by this call: keeping it would
                // pin the rejected schema for a later stage() that schema
                // validation would otherwise accept with a different schema.
                self.encoder = None;
            } else {
                writer.get_mut().truncate(before);
            }
        }
        result
    }

    fn finish_encoded(&mut self) -> Result<Vec<u8>> {
        let Some(writer) = self.encoder.as_mut() else {
            return encode(&[], &Schema::empty(), self.config.bytes);
        };
        if writer.get_ref().len() as u64 + EOS_BYTES > self.config.bytes {
            return Err(fail("pre_commit", "encoded epoch exceeds max_epoch_bytes"));
        }
        writer
            .finish()
            .map_err(|_| fail("pre_commit", "cannot finish Arrow segment"))?;
        let writer = self.encoder.take().expect("encoder initialized");
        let bytes = writer
            .into_inner()
            .map_err(|_| fail("pre_commit", "cannot finish Arrow segment"))?;
        if bytes.len() as u64 > self.config.bytes {
            return Err(fail("pre_commit", "encoded epoch exceeds max_epoch_bytes"));
        }
        Ok(bytes)
    }

    fn staged_totals(&self, added_rows: u64, records: &[RecordBatch]) -> Result<(u64, u64)> {
        let rows = self
            .rows
            .checked_add(added_rows)
            .ok_or_else(|| fail("write", "epoch row overflow"))?;
        let memory = self
            .memory
            .checked_add(
                records
                    .iter()
                    .map(|record| record.get_array_memory_size() as u64)
                    .sum::<u64>(),
            )
            .ok_or_else(|| fail("write", "epoch byte overflow"))?;
        if rows > self.config.rows || memory > self.config.bytes {
            return Err(fail("write", "epoch exceeds configured bounds"));
        }
        Ok((rows, memory))
    }

    fn reset(&mut self) {
        self.active = None;
        self.records.clear();
        self.schema = None;
        self.schema_hash = None;
        self.rows = 0;
        self.memory = 0;
        self.encoder = None;
        self.insert = None;
        self.prepared = None;
        self.prepared_sha256 = None;
    }

    fn current_schema_hash(&mut self) -> String {
        if let Some(digest) = &self.schema_hash {
            return digest.clone();
        }
        let digest = match self.schema.as_deref() {
            Some(schema) => schema_hash(schema),
            None => schema_hash(&Schema::empty()),
        };
        self.schema_hash = Some(digest.clone());
        digest
    }

    fn evidence_with_hashes(
        &self,
        epoch: Epoch,
        bytes_len: usize,
        segment_sha256: &str,
        schema_digest: &str,
    ) -> JsonMap {
        JsonMap::from([
            ("pipeline".into(), json!(self.config.pipeline)),
            ("output".into(), json!(self.config.output)),
            ("target".into(), json!(self.config.connection.table)),
            ("epoch".into(), json!(epoch.as_u64())),
            ("rows".into(), json!(self.rows)),
            ("segment_id".into(), json!(SEGMENT)),
            ("segment_bytes".into(), json!(bytes_len)),
            ("segment_sha256".into(), json!(segment_sha256)),
            ("schema_hash".into(), json!(schema_digest)),
        ])
    }

    #[cfg(test)]
    fn evidence(&self, epoch: Epoch, bytes: &[u8]) -> JsonMap {
        let schema = self
            .schema
            .clone()
            .unwrap_or_else(|| Arc::new(Schema::empty()));
        let seg_sha = crate::evidence::sha256_hex(bytes);
        let sch_sha = schema_hash(&schema);
        self.evidence_with_hashes(epoch, bytes.len(), &seg_sha, &sch_sha)
    }

    fn validate_active_commit(&mut self, epoch: Epoch, evidence: &JsonMap) -> Result<String> {
        let prepared_len = self
            .prepared
            .as_ref()
            .ok_or_else(|| fail("commit", "epoch has not been prepared"))?
            .len();
        let expected_sha = self
            .prepared_sha256
            .clone()
            .ok_or_else(|| fail("commit", "epoch has not been prepared"))?;
        let expected_schema = self.current_schema_hash();
        self.check_active_commit_evidence(
            epoch,
            evidence,
            prepared_len,
            &expected_sha,
            &expected_schema,
        )?;
        Ok(expected_sha)
    }

    fn check_active_commit_evidence(
        &self,
        epoch: Epoch,
        evidence: &JsonMap,
        prepared_len: usize,
        expected_sha: &str,
        expected_schema: &str,
    ) -> Result<()> {
        let protocol = |error: String| fail("commit", &error);
        crate::evidence::check_identity(
            evidence,
            &self.config.pipeline,
            &self.config.output,
            &self.config.connection.table,
        )
        .map_err(protocol)?;
        crate::evidence::check_epoch(evidence, epoch).map_err(protocol)?;
        crate::evidence::check_segment_id(evidence, SEGMENT).map_err(protocol)?;
        crate::evidence::check_schema_hash(evidence).map_err(protocol)?;
        check_mysql_cached_hashes(
            evidence,
            prepared_len as u64,
            expected_sha,
            expected_schema,
            self.config.bytes,
        )?;
        crate::evidence::check_rows(evidence, self.rows).map_err(protocol)
    }

    fn validate_prepared(
        &self,
        operation: &str,
        epoch: Epoch,
        evidence: &JsonMap,
        bytes: &[u8],
    ) -> Result<(Vec<RecordBatch>, Option<InsertSql>)> {
        self.decode_prepared(epoch, evidence, bytes)
            .map_err(|error| in_operation(operation, error))
    }

    fn decode_prepared(
        &self,
        epoch: Epoch,
        evidence: &JsonMap,
        bytes: &[u8],
    ) -> Result<(Vec<RecordBatch>, Option<InsertSql>)> {
        self.check_evidence(epoch, evidence, bytes)?;
        let (schema, records, rows) = self.read_prepared(evidence, bytes)?;
        crate::evidence::check_rows(evidence, rows).map_err(|error| fail("commit", &error))?;
        let insert = if schema.fields().is_empty() {
            None
        } else {
            Some(InsertSql::parse(&self.config, &schema)?)
        };
        Ok((records, insert))
    }

    fn check_evidence(&self, epoch: Epoch, evidence: &JsonMap, bytes: &[u8]) -> Result<()> {
        let protocol = |error: String| fail("commit", &error);
        crate::evidence::check_identity(
            evidence,
            &self.config.pipeline,
            &self.config.output,
            &self.config.connection.table,
        )
        .map_err(protocol)?;
        crate::evidence::check_epoch(evidence, epoch).map_err(protocol)?;
        crate::evidence::check_segment_id(evidence, SEGMENT).map_err(protocol)?;
        crate::evidence::check_schema_hash(evidence).map_err(protocol)?;
        crate::evidence::check_segment(evidence, bytes).map_err(protocol)?;
        if bytes.len() as u64 > self.config.bytes {
            return Err(fail("recover", "prepared bytes exceed max_epoch_bytes"));
        }
        Ok(())
    }

    fn read_prepared(
        &self,
        evidence: &JsonMap,
        bytes: &[u8],
    ) -> Result<(SchemaRef, Vec<RecordBatch>, u64)> {
        let reader = StreamReader::try_new(IoCursor::new(bytes), None)
            .map_err(|_| fail("recover", "invalid Arrow state segment"))?;
        let schema = reader.schema();
        if evidence.get("schema_hash") != Some(&json!(schema_hash(&schema))) {
            return Err(fail("recover", "prepared schema hash mismatch"));
        }
        let mut records = Vec::new();
        let mut rows = 0_u64;
        let mut memory = 0_u64;
        for record in reader {
            let record = record.map_err(|_| fail("recover", "invalid Arrow state record"))?;
            (rows, memory) = self.prepared_totals(&record, rows, memory)?;
            validate_record(&record)?;
            records.push(record);
        }
        Ok((schema, records, rows))
    }

    fn prepared_totals(&self, record: &RecordBatch, rows: u64, memory: u64) -> Result<(u64, u64)> {
        let rows = rows
            .checked_add(record.num_rows() as u64)
            .ok_or_else(|| fail("recover", "row count overflow"))?;
        let memory = memory
            .checked_add(record.get_array_memory_size() as u64)
            .ok_or_else(|| fail("recover", "byte count overflow"))?;
        if rows > self.config.rows || memory > self.config.bytes {
            return Err(fail("recover", "prepared rows exceed epoch bounds"));
        }
        Ok((rows, memory))
    }

    async fn commit_records(
        &mut self,
        records: &[RecordBatch],
        epoch: Option<Epoch>,
        payload_hash: Option<&str>,
        insert: Option<&InsertSql>,
    ) -> Result<()> {
        let mut conn = self
            .conn
            .take()
            .ok_or_else(|| fail("commit", "sink is not open"))?;
        let timeout = self.config.connection.timeout;
        let mut tx = database("commit", timeout, conn.start_transaction(TxOpts::default())).await?;
        if self
            .should_write(&mut tx, epoch, payload_hash, records)
            .await?
        {
            self.write_records(&mut tx, insert, records).await?;
        }
        database("commit", timeout, tx.commit()).await?;
        self.conn = Some(conn);
        Ok(())
    }

    async fn should_write(
        &self,
        tx: &mut Transaction<'_>,
        epoch: Option<Epoch>,
        payload_hash: Option<&str>,
        records: &[RecordBatch],
    ) -> Result<bool> {
        match (epoch, payload_hash) {
            (Some(epoch), Some(hash)) => self.claim_epoch(tx, epoch, hash, records).await,
            _ => Ok(true),
        }
    }

    async fn claim_epoch(
        &self,
        tx: &mut Transaction<'_>,
        epoch: Epoch,
        hash: &str,
        records: &[RecordBatch],
    ) -> Result<bool> {
        let identity = crate::evidence::sha256_hex(
            serde_json::to_string(&(
                &self.config.pipeline,
                &self.config.output,
                &self.config.connection.table,
            ))
            .expect("string tuple serializes")
            .as_bytes(),
        );
        let rows = records
            .iter()
            .map(|record| record.num_rows() as u64)
            .sum::<u64>();
        let timeout = self.config.connection.timeout;
        let existing: Option<(Vec<u8>, u64)> = database("commit", timeout, tx.exec_first(
            format!("SELECT payload_hash, rows_written FROM {LEDGER} WHERE identity_hash = UNHEX(?) AND epoch = ? FOR UPDATE"), (&identity, epoch.as_u64())
        )).await?;
        if let Some((recorded_hash, recorded_rows)) = existing {
            if hex::encode(recorded_hash) != hash || recorded_rows != rows {
                return Err(fail(
                    "commit",
                    "epoch ledger conflicts with prepared content",
                ));
            }
            return Ok(false);
        }
        database("commit", timeout, tx.exec_drop(format!("INSERT INTO {LEDGER} (identity_hash, epoch, payload_hash, rows_written) VALUES (UNHEX(?), ?, UNHEX(?), ?)"), (&identity, epoch.as_u64(), hash, rows))).await?;
        Ok(true)
    }

    async fn write_records(
        &self,
        tx: &mut Transaction<'_>,
        insert: Option<&InsertSql>,
        records: &[RecordBatch],
    ) -> Result<()> {
        for record in records {
            let mut start = 0;
            while start < record.num_rows() {
                let chunk = prepare_insert(
                    &self.config,
                    insert.ok_or_else(|| fail("write", "missing validated insert statement"))?,
                    record,
                    start,
                )?;
                database(
                    "write",
                    self.config.connection.timeout,
                    tx.exec_drop(&chunk.sql, chunk.values),
                )
                .await?;
                start = chunk.end;
            }
        }
        Ok(())
    }

    async fn close_connection(&mut self) -> Result<()> {
        self.reset();
        self.url = None;
        if let Some(conn) = self.conn.take() {
            database("close", self.config.connection.timeout, conn.disconnect()).await?;
        }
        Ok(())
    }
}

fn in_operation(operation: &str, error: calc_flow::CalcFlowError) -> calc_flow::CalcFlowError {
    match error {
        calc_flow::CalcFlowError::Connector(mut error) => {
            error.operation =
                calc_flow::ConnectorOperation::new(operation).expect("static operation");
            calc_flow::CalcFlowError::Connector(error)
        }
        other => other,
    }
}

fn validate_ledger_columns(columns: &[(String, String, String)]) -> Result<()> {
    let expected = [
        ("identity_hash", "binary(32)"),
        ("epoch", "bigint unsigned"),
        ("payload_hash", "binary(32)"),
        ("rows_written", "bigint unsigned"),
    ];
    if columns.len() != expected.len()
        || columns.iter().zip(expected).any(
            |((name, kind, nullable), (expected_name, expected_type))| {
                name != expected_name || kind != expected_type || nullable != "NO"
            },
        )
    {
        return Err(fail("open", "epoch ledger schema is incompatible"));
    }
    Ok(())
}

struct InsertChunk {
    sql: String,
    values: Vec<Value>,
    end: usize,
}

struct InsertBuffer {
    values: Vec<Value>,
    bytes: u64,
}

impl InsertBuffer {
    fn push_record_row(&mut self, record: &RecordBatch, row: usize, limit: u64) -> Result<bool> {
        let saved_len = self.values.len();
        let mut added = 4_u64;
        for array in record.columns() {
            let value = types::cell(array, row)?;
            added = added.saturating_add(value.bin_len().saturating_add(6));
            self.values.push(value);
        }
        let bytes = self.bytes.saturating_add(added);
        if bytes > limit {
            self.values.truncate(saved_len);
            return Ok(false);
        }
        self.bytes = bytes;
        Ok(true)
    }
}

fn insert_row_limit(columns: usize) -> Result<usize> {
    let parameter_limit = usize::from(u16::MAX);
    if columns == 0 || columns > parameter_limit {
        return Err(fail(
            "write",
            "column count exceeds MySQL statement parameter bounds",
        ));
    }
    Ok((parameter_limit / columns).min(1000))
}

#[cfg(test)]
fn row_values(record: &RecordBatch, row: usize) -> Result<Vec<Value>> {
    record
        .columns()
        .iter()
        .map(|array| types::cell(array, row))
        .collect()
}

fn prepare_insert(
    config: &SinkConfig,
    insert: &InsertSql,
    record: &RecordBatch,
    start: usize,
) -> Result<InsertChunk> {
    let rows_limit = insert_row_limit(record.num_columns())?;
    let max_end = record.num_rows().min(start.saturating_add(rows_limit));
    let mut buffer = InsertBuffer {
        values: Vec::with_capacity((max_end - start).saturating_mul(record.num_columns())),
        bytes: insert.statement_base_bytes(),
    };
    for row in start..max_end {
        if !buffer.push_record_row(record, row, config.bytes)? {
            break;
        }
    }
    let rows = buffer.values.len() / record.num_columns();
    if rows == 0 {
        return Err(fail("write", "row exceeds MySQL statement byte bounds"));
    }
    Ok(InsertChunk {
        sql: insert.statement(rows),
        values: buffer.values,
        end: start + rows,
    })
}

#[derive(Clone)]
struct InsertSql {
    prefix: String,
    suffix: String,
    row_placeholders: String,
}

impl InsertSql {
    fn parse(config: &SinkConfig, schema: &Schema) -> Result<Self> {
        if schema.fields().is_empty() {
            return Err(fail("write", "empty column list"));
        }
        let mut unique = BTreeSet::new();
        let names = schema
            .fields()
            .iter()
            .map(|field| {
                types::validate_type(field.data_type())?;
                if !unique.insert(field.name().to_ascii_lowercase()) {
                    return Err(fail("write", "duplicate column names"));
                }
                identifier(field.name())
            })
            .collect::<Result<Vec<_>>>()?;
        let suffix = if config.mode == SinkMode::Upsert {
            upsert_clause(&config.connection.table, &names)
        } else {
            String::new()
        };
        let row_placeholders = build_row_placeholders(names.len());
        Ok(Self {
            prefix: format!(
                "INSERT INTO {} ({}) VALUES ",
                identifier(&config.connection.table)?,
                names.join(", ")
            ),
            suffix,
            row_placeholders,
        })
    }

    fn statement_base_bytes(&self) -> u64 {
        (self.prefix.len() + self.row_placeholders.len() + self.suffix.len()) as u64 + 64
    }

    fn statement(&self, rows: usize) -> String {
        let extra = rows.saturating_sub(1).saturating_mul(2);
        let cap = self.prefix.len()
            + rows.saturating_mul(self.row_placeholders.len())
            + extra
            + self.suffix.len();
        let mut sql = String::with_capacity(cap);
        sql.push_str(&self.prefix);
        for index in 0..rows {
            if index > 0 {
                sql.push_str(", ");
            }
            sql.push_str(&self.row_placeholders);
        }
        sql.push_str(&self.suffix);
        sql
    }
}

fn build_row_placeholders(columns: usize) -> String {
    let mut out = String::with_capacity(columns.saturating_mul(3) + 2);
    out.push('(');
    for index in 0..columns {
        if index > 0 {
            out.push_str(", ");
        }
        out.push('?');
    }
    out.push(')');
    out
}

fn check_mysql_cached_hashes(
    evidence: &JsonMap,
    prepared_len: u64,
    expected_sha: &str,
    expected_schema: &str,
    max_bytes: u64,
) -> Result<()> {
    if prepared_len > max_bytes {
        return Err(fail("commit", "prepared bytes exceed max_epoch_bytes"));
    }
    if evidence
        .get("schema_hash")
        .and_then(serde_json::Value::as_str)
        != Some(expected_schema)
    {
        return Err(fail("commit", "prepared schema hash mismatch"));
    }
    let bytes = evidence
        .get("segment_bytes")
        .and_then(serde_json::Value::as_u64);
    let sha = evidence
        .get("segment_sha256")
        .and_then(serde_json::Value::as_str);
    if bytes != Some(prepared_len) || sha != Some(expected_sha) {
        return Err(fail("commit", "prepared segment digest mismatch"));
    }
    Ok(())
}

fn upsert_clause(table: &str, columns: &[String]) -> String {
    // MySQL requires a new-row alias that differs from the target table.
    let alias = if table.eq_ignore_ascii_case("incoming") {
        "calc_flow_inserted"
    } else {
        "incoming"
    };
    let assignments = columns
        .iter()
        .map(|name| format!("{name} = {alias}.{name}"))
        .collect::<Vec<_>>()
        .join(", ");
    format!(" AS {alias} ON DUPLICATE KEY UPDATE {assignments}")
}

fn validate_record(record: &RecordBatch) -> Result<()> {
    for array in record.columns() {
        types::validate_column(array)?;
    }
    Ok(())
}

fn schema_hash(schema: &Schema) -> String {
    // Arrow metadata uses randomly seeded hash maps. Hash sorted metadata so
    // reconstructing the exact persisted schema cannot change its identity.
    let fields = schema
        .fields()
        .iter()
        .map(|field| {
            (
                field.name(),
                format!("{:?}", field.data_type()),
                field.is_nullable(),
                field.metadata().iter().collect::<BTreeMap<_, _>>(),
            )
        })
        .collect::<Vec<_>>();
    let metadata = schema.metadata().iter().collect::<BTreeMap<_, _>>();
    let bytes = serde_json::to_vec(&(fields, metadata)).expect("data-only schema serializes");
    crate::evidence::sha256_hex(&bytes)
}

fn encode(records: &[RecordBatch], schema: &Schema, limit: u64) -> Result<Vec<u8>> {
    let mut writer = StreamWriter::try_new(Vec::new(), schema)
        .map_err(|_| fail("pre_commit", "cannot encode Arrow schema"))?;
    for record in records {
        writer
            .write(record)
            .map_err(|_| fail("pre_commit", "cannot encode Arrow record"))?;
        if writer.get_ref().len() as u64 > limit {
            return Err(fail("pre_commit", "encoded epoch exceeds max_epoch_bytes"));
        }
    }
    writer
        .finish()
        .map_err(|_| fail("pre_commit", "cannot finish Arrow segment"))?;
    let bytes = writer
        .into_inner()
        .map_err(|_| fail("pre_commit", "cannot finish Arrow segment"))?;
    if bytes.len() as u64 > limit {
        return Err(fail("pre_commit", "encoded epoch exceeds max_epoch_bytes"));
    }
    Ok(bytes)
}

#[async_trait]
impl StreamSink for MySqlSink {
    async fn open(&mut self) -> Result<()> {
        self.open_connection().await
    }
    async fn write(&mut self, batch: &Batch) -> Result<()> {
        self.stage(batch)?;
        let records = std::mem::take(&mut self.records);
        let insert = self.insert.take();
        let result = self
            .commit_records(&records, None, None, insert.as_ref())
            .await;
        self.reset();
        result
    }
    async fn close(&mut self) -> Result<()> {
        self.close_connection().await
    }
}

#[async_trait]
impl TransactionalStreamSink for MySqlSink {
    async fn open(&mut self) -> Result<()> {
        self.open_connection().await
    }
    async fn begin_epoch(&mut self, epoch: Epoch) -> Result<()> {
        if self.conn.is_none() || self.active.is_some() {
            return Err(fail(
                "begin_epoch",
                "sink must be open with no active epoch",
            ));
        }
        self.active = Some(epoch);
        Ok(())
    }
    async fn write(&mut self, batch: &Batch) -> Result<()> {
        if self.active.is_none() {
            return Err(fail("write", "write requires an active epoch"));
        }
        self.stage(batch)
    }
    async fn pre_commit(&mut self, epoch: Epoch) -> Result<JsonMap> {
        if self.active != Some(epoch) {
            return Err(fail("pre_commit", "inactive epoch"));
        }
        if self.prepared.is_none() {
            let bytes = self.finish_encoded()?;
            self.prepared_sha256 = Some(crate::evidence::sha256_hex(&bytes));
            self.prepared = Some(bytes);
        }
        let len = self.prepared.as_ref().expect("prepared").len();
        let seg_sha = self.prepared_sha256.clone().expect("prepared sha");
        let sch_sha = self.current_schema_hash();
        Ok(self.evidence_with_hashes(epoch, len, &seg_sha, &sch_sha))
    }
    async fn pre_commit_segments(&mut self, epoch: Epoch) -> Result<BTreeMap<String, Vec<u8>>> {
        self.pre_commit(epoch).await?;
        Ok(BTreeMap::from([(
            SEGMENT.into(),
            self.prepared.clone().expect("prepared"),
        )]))
    }
    async fn commit(&mut self, epoch: Epoch, evidence: &JsonMap) -> Result<()> {
        if self.active != Some(epoch) {
            return Err(fail("commit", "inactive epoch"));
        }
        let payload_hash = self.validate_active_commit(epoch, evidence)?;
        let records = std::mem::take(&mut self.records);
        let insert = self.insert.take();
        let result = self
            .commit_records(&records, Some(epoch), Some(&payload_hash), insert.as_ref())
            .await
            .map_err(|error| in_operation("commit", error));
        if result.is_err() {
            self.records = records;
            self.insert = insert;
            return result;
        }
        self.reset();
        Ok(())
    }
    async fn abort(&mut self, epoch: Epoch, _evidence: Option<&JsonMap>) -> Result<()> {
        if self.active.is_some_and(|active| active != epoch) {
            return Err(fail("abort", "inactive epoch"));
        }
        self.reset();
        Ok(())
    }
    async fn recover(&mut self, recovery: &SinkRecovery) -> Result<()> {
        if self.active.is_some() {
            return Err(fail("recover", "cannot recover during an active epoch"));
        }
        let bytes = recovery
            .segments()
            .get(SEGMENT)
            .ok_or_else(|| fail("recover", "missing prepared Arrow segment"))?;
        let (records, insert) =
            self.validate_prepared("recover", recovery.epoch(), recovery.pre_commit(), bytes)?;
        let payload_hash = crate::evidence::sha256_hex(bytes);
        self.commit_records(
            &records,
            Some(recovery.epoch()),
            Some(&payload_hash),
            insert.as_ref(),
        )
        .await
        .map_err(|error| in_operation("recover", error))
    }
    async fn close(&mut self) -> Result<()> {
        self.close_connection().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::{
        array::Int64Array,
        datatypes::{DataType, Field},
    };

    fn sink_with_mode(mode: &str) -> MySqlSink {
        MySqlSink::new(
            SinkConfig::parse(&JsonMap::from([
                ("table".into(), json!("orders")),
                ("mode".into(), json!(mode)),
                ("pipeline".into(), json!("p")),
                ("output".into(), json!("o")),
            ]))
            .unwrap(),
            String::new(),
        )
    }

    fn sink() -> MySqlSink {
        sink_with_mode("transactional")
    }

    #[test]
    fn append_staging_does_not_encode_an_unused_prepared_segment() {
        let mut sink = sink_with_mode("append");
        sink.active = Some(Epoch::INITIAL);
        sink.stage(&batch("value", vec![1, 2])).unwrap();
        assert!(sink.encoder.is_none());
        assert_eq!(sink.rows, 2);
        assert_eq!(sink.records.len(), 1);
        assert!(sink.prepared.is_none());
    }

    fn batch(name: &str, values: Vec<i64>) -> Batch {
        let schema = Arc::new(Schema::new(vec![Field::new(name, DataType::Int64, false)]));
        Batch::table(
            vec![RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(values))]).unwrap()],
            calc_flow::BatchMetadata::default(),
        )
        .unwrap()
    }

    #[tokio::test]
    async fn staging_rejects_invalid_values_before_preparing_without_changing_epoch() {
        use arrow::array::{
            ArrayRef, Date32Array, Float32Array, Float64Array, TimestampMicrosecondArray,
        };

        let arrays: Vec<ArrayRef> = vec![
            Arc::new(Float32Array::from(vec![1.0, f32::NAN])),
            Arc::new(Float32Array::from(vec![1.0, f32::INFINITY])),
            Arc::new(Float32Array::from(vec![1.0, f32::NEG_INFINITY])),
            Arc::new(Float64Array::from(vec![1.0, f64::NAN])),
            Arc::new(Float64Array::from(vec![1.0, f64::INFINITY])),
            Arc::new(Float64Array::from(vec![1.0, f64::NEG_INFINITY])),
            Arc::new(Date32Array::from(vec![0, i32::MAX])),
            Arc::new(Date32Array::from(vec![0, -354_651])),
            Arc::new(TimestampMicrosecondArray::from(vec![0, i64::MAX])),
            Arc::new(TimestampMicrosecondArray::from(vec![
                0,
                253_402_300_800_000_000,
            ])),
        ];
        for array in arrays {
            let record = RecordBatch::try_from_iter([("value", array)]).unwrap();
            let valid = Batch::table(
                vec![record.slice(0, 1)],
                calc_flow::BatchMetadata::default(),
            )
            .unwrap();
            let invalid = Batch::table(vec![record], calc_flow::BatchMetadata::default()).unwrap();
            let mut sink = sink();
            sink.active = Some(Epoch::INITIAL);
            sink.stage(&valid).unwrap();
            let encoded = sink.encoder.as_ref().unwrap().get_ref().clone();
            let memory = sink.memory;

            let error = sink.stage(&invalid).unwrap_err();
            assert!(matches!(error, calc_flow::CalcFlowError::Connector(_)));
            assert_eq!(sink.rows, 1);
            assert_eq!(sink.memory, memory);
            assert_eq!(sink.records, valid.table_payload().unwrap().batches());
            assert_eq!(sink.encoder.as_ref().unwrap().get_ref(), &encoded);
            assert!(sink.prepared.is_none());

            sink.stage(&valid).unwrap();
            let evidence = sink.pre_commit(Epoch::INITIAL).await.unwrap();
            let (records, _) = sink
                .validate_prepared(
                    "recover",
                    Epoch::INITIAL,
                    &evidence,
                    sink.prepared.as_ref().unwrap(),
                )
                .unwrap();
            assert_eq!(records.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
        }
    }

    #[test]
    fn validation_borrows_text_and_binary_payloads_without_allocating() {
        use arrow::array::{ArrayRef, BinaryArray, StringArray};

        let text = "payload".repeat(8192);
        let bytes = vec![0xff; 65_536];
        let record = RecordBatch::try_from_iter([
            (
                "text",
                Arc::new(StringArray::from(vec![Some(text.as_str()), None, Some("")])) as ArrayRef,
            ),
            (
                "binary",
                Arc::new(BinaryArray::from(vec![
                    Some(bytes.as_slice()),
                    None,
                    Some(&[]),
                ])) as ArrayRef,
            ),
        ])
        .unwrap();

        let empty = record.slice(0, 0);
        let allocations = allocation_counter::measure(|| {
            validate_record(&record).unwrap();
            validate_record(&empty).unwrap();
        });
        assert_eq!(allocations.bytes_total, 0, "{allocations:?}");
        assert_eq!(
            row_values(&record, 0).unwrap(),
            vec![Value::Bytes(text.into_bytes()), Value::Bytes(bytes)]
        );
        assert_eq!(row_values(&record, 1).unwrap(), vec![Value::NULL; 2]);
        assert_eq!(
            row_values(&record, 2).unwrap(),
            vec![Value::Bytes(vec![]); 2]
        );
    }

    #[tokio::test]
    async fn prepared_nonfinite_values_are_rejected_before_recovery_io() {
        let record = RecordBatch::try_from_iter([(
            "value",
            Arc::new(arrow::array::Float64Array::from(vec![1.0, f64::NAN]))
                as arrow::array::ArrayRef,
        )])
        .unwrap();
        let mut sink = sink();
        sink.schema = Some(record.schema());
        sink.rows = 2;
        let bytes = encode(&[record], sink.schema.as_ref().unwrap(), sink.config.bytes).unwrap();
        let recovery = SinkRecovery::from_parts(
            Epoch::INITIAL,
            false,
            calc_flow::SinkDelivery::Transactional,
            sink.evidence(Epoch::INITIAL, &bytes),
        )
        .with_segments(BTreeMap::from([(SEGMENT.into(), bytes)]));

        let calc_flow::CalcFlowError::Connector(error) = sink.recover(&recovery).await.unwrap_err()
        else {
            panic!("expected connector validation failure");
        };
        assert_eq!(error.operation.as_str(), "recover");
        assert_eq!(error.detail, "MySQL cannot store non-finite floats");
    }

    #[tokio::test]
    async fn staged_segment_matches_one_shot_encoding() {
        let mut sink = sink();
        sink.active = Some(Epoch::INITIAL);
        sink.stage(&batch("id", vec![1, 2])).unwrap();
        sink.stage(&batch("id", vec![3])).unwrap();
        sink.stage(&batch("id", vec![])).unwrap();
        sink.pre_commit(Epoch::INITIAL).await.unwrap();
        let expected = encode(
            &sink.records,
            sink.schema.as_deref().unwrap(),
            sink.config.bytes,
        )
        .unwrap();
        assert_eq!(sink.prepared.as_deref(), Some(expected.as_slice()));
    }

    #[tokio::test]
    async fn over_limit_appends_reject_without_changing_epoch_state() {
        let mut sink = sink();
        sink.active = Some(Epoch::INITIAL);
        sink.stage(&batch("id", vec![1, 2, 3])).unwrap();
        let encoded = encode(
            &sink.records,
            sink.schema.as_deref().unwrap(),
            sink.config.bytes,
        )
        .unwrap();
        sink.config.bytes = encoded.len() as u64;
        let buffered = sink.encoder.as_ref().unwrap().get_ref().len();
        assert!(sink.stage(&batch("id", vec![4])).is_err());
        assert_eq!(sink.encoder.as_ref().unwrap().get_ref().len(), buffered);
        assert_eq!(sink.rows, 3);
        assert_eq!(sink.records.len(), 1);
        sink.pre_commit(Epoch::INITIAL).await.unwrap();
        assert_eq!(sink.prepared.as_deref(), Some(encoded.as_slice()));
    }

    #[tokio::test]
    async fn rejected_first_append_leaves_the_sink_fully_pristine() {
        let mut sink = sink();
        sink.active = Some(Epoch::INITIAL);
        let header = StreamWriter::try_new(
            Vec::<u8>::new(),
            &Schema::new(vec![Field::new("rejected", DataType::Int64, false)]),
        )
        .unwrap()
        .get_ref()
        .len() as u64;
        sink.config.bytes = header + EOS_BYTES;
        assert!(sink.stage(&batch("rejected", vec![1])).is_err());
        assert!(sink.encoder.is_none());
        assert!(sink.schema.is_none());
        assert!(sink.records.is_empty());
        assert!(sink.insert.is_none());
        assert!(sink.prepared.is_none());
        assert_eq!(sink.rows, 0);
        assert_eq!(sink.memory, 0);
        sink.config.bytes = 64 * 1024 * 1024;
        sink.stage(&batch("id", vec![1, 2])).unwrap();
        sink.pre_commit(Epoch::INITIAL).await.unwrap();
        assert_eq!(
            sink.schema.as_deref().unwrap(),
            &Schema::new(vec![Field::new("id", DataType::Int64, false)])
        );
        let expected = encode(
            &sink.records,
            sink.schema.as_deref().unwrap(),
            sink.config.bytes,
        )
        .unwrap();
        assert_eq!(sink.prepared.as_deref(), Some(expected.as_slice()));
    }

    #[tokio::test]
    async fn prepared_validation_errors_report_the_calling_operation() {
        let mut sink = sink();
        sink.active = Some(Epoch::INITIAL);
        sink.stage(&batch("id", vec![1])).unwrap();
        let evidence = sink.pre_commit(Epoch::INITIAL).await.unwrap();
        let segments = sink.pre_commit_segments(Epoch::INITIAL).await.unwrap();
        crate::evidence::assert_recovery_contract(&evidence, "target", |candidate| {
            sink.validate_prepared(
                "recover",
                Epoch::INITIAL,
                candidate,
                sink.prepared.as_ref().unwrap(),
            )
            .is_ok()
        });
        let mut bad_schema = evidence.clone();
        bad_schema.insert("schema_hash".into(), json!("0".repeat(64)));
        let error = sink.commit(Epoch::INITIAL, &bad_schema).await.unwrap_err();
        let calc_flow::CalcFlowError::Connector(error) = error else {
            panic!("connector error expected")
        };
        assert_eq!(error.operation.to_string(), "commit");
        sink.abort(Epoch::INITIAL, None).await.unwrap();
        let mut bad_checksum = evidence;
        bad_checksum.insert("segment_sha256".into(), json!("0".repeat(64)));
        let recovery = SinkRecovery::from_parts(
            Epoch::INITIAL,
            false,
            calc_flow::SinkDelivery::Transactional,
            bad_checksum,
        )
        .with_segments(segments);
        let error = sink.recover(&recovery).await.unwrap_err();
        let calc_flow::CalcFlowError::Connector(error) = error else {
            panic!("connector error expected")
        };
        assert_eq!(error.operation.to_string(), "recover");
    }

    #[test]
    fn insert_chunks_preserve_values_and_bound_statement_rows() {
        let input = batch("id", (0..1005).collect());
        let record = &input.table_payload().unwrap().batches()[0];
        let config = sink().config;
        let insert = InsertSql::parse(&config, record.schema().as_ref()).unwrap();
        let first = prepare_insert(&config, &insert, record, 0).unwrap();
        assert_eq!(first.end, 1000);
        assert_eq!(first.sql.matches('?').count(), 1000);
        assert_eq!(first.values, (0..1000).map(Value::Int).collect::<Vec<_>>());
        let last = prepare_insert(&config, &insert, record, first.end).unwrap();
        assert_eq!(last.end, 1005);
        assert_eq!(
            last.values,
            (1000..1005).map(Value::Int).collect::<Vec<_>>()
        );
    }

    #[test]
    fn insert_chunks_respect_binary_packet_and_parameter_limits() {
        let mut config = sink().config;
        config.bytes = 1024;
        let record = RecordBatch::try_from_iter([(
            "payload",
            Arc::new(arrow::array::StringArray::from(vec!["x".repeat(200); 20]))
                as arrow::array::ArrayRef,
        )])
        .unwrap();
        let insert = InsertSql::parse(&config, record.schema().as_ref()).unwrap();
        let chunk = prepare_insert(&config, &insert, &record, 0).unwrap();
        assert!(chunk.end > 0 && chunk.end < record.num_rows());
        let encoded = chunk
            .values
            .iter()
            .map(|value| value.bin_len() + 3)
            .sum::<u64>();
        assert!(chunk.sql.len() as u64 + encoded + 64 <= config.bytes);
        let oversized = RecordBatch::try_from_iter([(
            "payload",
            Arc::new(arrow::array::StringArray::from(vec!["x".repeat(2048)]))
                as arrow::array::ArrayRef,
        )])
        .unwrap();
        let insert = InsertSql::parse(&config, oversized.schema().as_ref()).unwrap();
        assert!(prepare_insert(&config, &insert, &oversized, 0).is_err());
        config.bytes = 64 * 1024 * 1024;
        let columns = (0..100).map(|i| {
            (
                format!("c{i}"),
                Arc::new(Int64Array::from_iter_values(0..1000)) as arrow::array::ArrayRef,
            )
        });
        let wide = RecordBatch::try_from_iter(columns).unwrap();
        let insert = InsertSql::parse(&config, wide.schema().as_ref()).unwrap();
        let chunk = prepare_insert(&config, &insert, &wide, 0).unwrap();
        assert_eq!(chunk.end, 655);
        assert_eq!(chunk.values.len(), 65_500);
        assert_eq!(chunk.sql.matches('?').count(), chunk.values.len());
    }

    #[test]
    fn insert_statement_parts_match_the_previous_full_rebuilds() {
        let schema = Schema::new(vec![Field::new("id", DataType::Int64, false)]);
        let append = InsertSql::parse(&sink().config, &schema).unwrap();
        assert_eq!(
            append.statement(2),
            "INSERT INTO `orders` (`id`) VALUES (?), (?)"
        );
        let upsert = SinkConfig::parse(&JsonMap::from([
            ("table".into(), json!("incoming")),
            ("mode".into(), json!("upsert")),
        ]))
        .unwrap();
        let insert = InsertSql::parse(&upsert, &schema).unwrap();
        assert_eq!(
            insert.statement(1),
            "INSERT INTO `incoming` (`id`) VALUES (?) AS calc_flow_inserted ON DUPLICATE KEY UPDATE `id` = calc_flow_inserted.`id`"
        );
        let empty = Schema::empty();
        assert!(InsertSql::parse(&sink().config, &empty).is_err());
        let duplicate = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("ID", DataType::Int64, true),
        ]);
        assert!(InsertSql::parse(&sink().config, &duplicate).is_err());
    }

    #[test]
    fn rejected_batches_do_not_partially_change_the_epoch() {
        let mut sink = sink();
        sink.config.rows = 2;
        sink.stage(&batch("id", vec![1])).unwrap();
        assert!(sink.stage(&batch("id", vec![2, 3])).is_err());
        assert!(sink.stage(&batch("other", vec![2])).is_err());
        assert_eq!(sink.rows, 1);
        sink.stage(&batch("id", vec![2])).unwrap();
        assert_eq!(sink.rows, 2);
        sink.config.bytes = 1;
        assert!(sink.stage(&batch("id", vec![])).is_err());
        assert!(encode(&sink.records, sink.schema.as_ref().unwrap(), 1).is_err());
    }

    #[test]
    fn prepared_schema_hash_survives_metadata_reordering() {
        let metadata = (0..20)
            .map(|index| (format!("key-{index}"), format!("value-{index}")))
            .collect::<BTreeMap<_, _>>();
        let field = Field::new("id", DataType::Int64, false).with_metadata(metadata);
        let schema = Arc::new(
            Schema::new(vec![field]).with_metadata(
                (0..20)
                    .map(|index| (format!("schema-{index}"), index.to_string()))
                    .collect::<BTreeMap<_, _>>(),
            ),
        );
        let batch = Batch::table(
            vec![RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(vec![1]))]).unwrap()],
            calc_flow::BatchMetadata::default(),
        )
        .unwrap();
        let mut sink = sink();
        sink.stage(&batch).unwrap();
        let bytes = encode(
            &sink.records,
            sink.schema.as_ref().unwrap(),
            sink.config.bytes,
        )
        .unwrap();
        let evidence = sink.evidence(Epoch::INITIAL, &bytes);
        assert_eq!(
            sink.validate_prepared("recover", Epoch::INITIAL, &evidence, &bytes)
                .unwrap()
                .0,
            sink.records
        );
    }

    #[test]
    fn unsupported_null_and_empty_arrays_are_rejected_before_staging() {
        for array in [
            Arc::new(arrow::array::NullArray::new(1)) as arrow::array::ArrayRef,
            Arc::new(arrow::array::LargeStringArray::from(Vec::<&str>::new())),
        ] {
            let schema = Arc::new(Schema::new(vec![Field::new(
                "id",
                array.data_type().clone(),
                true,
            )]));
            let batch = Batch::table(
                vec![RecordBatch::try_new(schema, vec![array]).unwrap()],
                calc_flow::BatchMetadata::default(),
            )
            .unwrap();
            assert!(sink().stage(&batch).is_err());
        }
    }

    #[tokio::test]
    async fn empty_epoch_and_prepared_segments_are_validated_before_io() {
        let mut sink = sink();
        sink.active = Some(Epoch::INITIAL);
        let evidence = sink.pre_commit(Epoch::INITIAL).await.unwrap();
        let bytes = sink.prepared.clone().unwrap();
        assert!(
            sink.validate_prepared("recover", Epoch::INITIAL, &evidence, &bytes)
                .unwrap()
                .0
                .is_empty()
        );
        assert!(sink.stage(&batch("id", vec![1])).is_err());
        assert!(sink.abort(Epoch::new(2).unwrap(), None).await.is_err());
        sink.abort(Epoch::INITIAL, None).await.unwrap();
        assert!(sink.pre_commit_segments(Epoch::INITIAL).await.is_err());
        let recovery = SinkRecovery::from_parts(
            Epoch::INITIAL,
            false,
            calc_flow::SinkDelivery::Transactional,
            evidence.clone(),
        );
        assert!(sink.recover(&recovery).await.is_err());
        let mut malformed = evidence;
        let bytes = b"not Arrow";
        malformed.insert("segment_bytes".into(), json!(bytes.len()));
        malformed.insert(
            "segment_sha256".into(),
            json!(crate::evidence::sha256_hex(bytes)),
        );
        assert!(
            sink.validate_prepared("recover", Epoch::INITIAL, &malformed, bytes)
                .is_err()
        );
    }

    #[tokio::test]
    async fn column_validation_handles_nullable_boundaries_and_active_commit_checks() {
        use arrow::array::{
            ArrayRef, Date32Array, Float32Array, Float64Array, TimestampMicrosecondArray,
        };

        let valid_nullable: Vec<ArrayRef> = vec![
            Arc::new(Float32Array::from(vec![Some(1.0), None])),
            Arc::new(Float64Array::from(vec![None, Some(-2.5)])),
            Arc::new(Date32Array::from(vec![
                None,
                Some(-354_285),
                Some(2_932_896),
            ])),
            Arc::new(TimestampMicrosecondArray::from(vec![
                None,
                Some(-30_610_224_000_000_000),
                Some(253_402_300_799_999_999),
            ])),
        ];
        for array in valid_nullable {
            types::validate_column(&array).unwrap();
        }
        let invalid_nullable: Vec<ArrayRef> = vec![
            Arc::new(Float32Array::from(vec![None, Some(f32::NAN)])),
            Arc::new(Float64Array::from(vec![None, Some(f64::NEG_INFINITY)])),
            Arc::new(Date32Array::from(vec![None, Some(-354_286)])),
            Arc::new(Date32Array::from(vec![None, Some(2_932_897)])),
            Arc::new(TimestampMicrosecondArray::from(vec![
                None,
                Some(-30_610_224_000_000_001),
            ])),
            Arc::new(TimestampMicrosecondArray::from(vec![
                None,
                Some(253_402_300_800_000_000),
            ])),
        ];
        for array in invalid_nullable {
            assert!(types::validate_column(&array).is_err());
        }

        let mut sink = sink();
        sink.active = Some(Epoch::INITIAL);
        sink.stage(&batch("id", vec![1, 2])).unwrap();
        let evidence = sink.pre_commit(Epoch::INITIAL).await.unwrap();
        assert_eq!(
            sink.validate_active_commit(Epoch::INITIAL, &evidence)
                .unwrap(),
            evidence["segment_sha256"].as_str().unwrap()
        );
        let mut bad_sha = evidence.clone();
        bad_sha.insert("segment_sha256".into(), json!("0".repeat(64)));
        assert!(
            sink.validate_active_commit(Epoch::INITIAL, &bad_sha)
                .is_err()
        );
        sink.config.bytes = 1;
        assert!(
            sink.validate_active_commit(Epoch::INITIAL, &evidence)
                .is_err()
        );
    }
}
