//! Commit-ordered `PostgreSQL` `pgoutput` source.

use std::collections::{BTreeMap, VecDeque};
use std::str::FromStr as _;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use arrow::array::{
    ArrayRef, BinaryBuilder, BooleanArray, Date32Array, FixedSizeBinaryBuilder, Float32Array,
    Float64Array, Int16Array, Int32Array, Int64Array, StringArray, StringBuilder, StructArray,
    TimestampMicrosecondArray, UInt32Array, UInt64Array, new_null_array,
};
use arrow::buffer::NullBuffer;
use arrow::datatypes::{DataType, Field, Fields, Schema, TimeUnit};
use arrow::record_batch::RecordBatch;
use async_trait::async_trait;
use calc_flow::{
    Batch, BatchMetadata, CalcFlowError, Cursor, DurableCursorAcknowledger, Result,
    SourceCapabilities, SourceCheckpointGate, SourceDeliveryCapability, SourceEvent, SourceSchema,
    StreamSource,
};
use pgwire_replication::auth::scram::ScramClient;
use pgwire_replication::error::PgWireError;
use pgwire_replication::protocol::framing::{
    read_backend_message, write_password_message, write_query, write_startup_message,
};
use pgwire_replication::protocol::messages::{parse_auth_request, parse_error_response};
use pgwire_replication::tls::rustls::{MaybeTlsStream, maybe_upgrade_to_tls};
use pgwire_replication::{Lsn, ReplicationClient, ReplicationConfig, ReplicationEvent, TlsConfig};
use serde_json::Value;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpStream;
#[cfg(unix)]
use tokio::net::UnixStream;
use tokio::sync::{Notify, watch};
use tokio_postgres::config::Host;
use tokio_postgres::types::Type as PgType;
use tokio_postgres::{Client, Row};

use crate::database_types::{
    PgColumn, arrow_data_type, epoch_days, parse_timestamp_text, parse_timestamptz_text,
    record_batch,
};
use crate::postgresql::{
    ConnectionDriver, PgSlotPolicy, PgSourceMode, PostgresSourceConfig, settle_connection,
};

const POSTGRES_EPOCH_UNIX_MICROS: i64 = 946_684_800_000_000;
const POSTGRES_EPOCH_UNIX_DAYS: i32 = 10_957;
const MIN_BINARY_PROTOCOL_VERSION: i32 = 140_000;
const SNAPSHOT_OPERATION: &str = "snapshot";

#[cfg(test)]
#[path = "postgresql_tls_tests.rs"]
mod tls_tests;

fn cdc_error(operation: &str, detail: impl Into<String>) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: format!("postgresql.logical_cdc.{operation}"),
        message: detail.into(),
    }
}

/// One standard `pgoutput` source over an existing durable slot.
pub(crate) struct PostgresCdcSource {
    capabilities: SourceCapabilities,
    config: PostgresSourceConfig,
    endpoint_url: String,
    binary_protocol: bool,
    client: Option<ReplicationClient>,
    relation_id: Option<u32>,
    relations: BTreeMap<u32, Arc<Relation>>,
    transaction: Option<Transaction>,
    pending_events: VecDeque<SourceEvent>,
    open_gate_on_next_poll: bool,
    sequence: u64,
    last_commit_lsn: u64,
    durable_lsn_tx: watch::Sender<u64>,
    durable_lsn_rx: watch::Receiver<u64>,
    ack: Arc<CdcAcknowledger>,
    checkpoint_gate: Arc<CdcCheckpointGate>,
    snapshot_client: Option<Client>,
    snapshot_driver: Option<ConnectionDriver>,
    snapshot_columns: Vec<SnapshotColumn>,
    snapshot_offset: u64,
    snapshot_pending: Vec<Row>,
    snapshot_lsn: Option<u64>,
    snapshot_time_unix_micros: i64,
}

impl PostgresCdcSource {
    pub(crate) fn new(config: PostgresSourceConfig, endpoint_url: String) -> Result<Self> {
        if config.mode != PgSourceMode::LogicalCdc {
            return Err(cdc_error(
                "open",
                "the dedicated source requires logical_cdc mode",
            ));
        }
        let (durable_lsn_tx, durable_lsn_rx) = watch::channel(0_u64);
        let capabilities = SourceCapabilities {
            replay_positioning: calc_flow::ReplayPositioning::ExactPauseReportAndSeek,
            delivery: SourceDeliveryCapability::Lossless,
            max_batch_rows: usize::try_from(config.max_batch_rows).unwrap_or(usize::MAX),
            max_batch_bytes: usize::try_from(config.max_batch_bytes).unwrap_or(usize::MAX),
            schema: SourceSchema::Exact(configured_cdc_schema(&config)?),
            native_watermarks: calc_flow::NativeWatermarkCapability::NeverEmits,
        };
        let ack = Arc::new(CdcAcknowledger {
            slot: config.slot.clone().expect("logical CDC validates a slot"),
            last_acknowledged: Mutex::new(0),
            durable_lsn_tx: durable_lsn_tx.clone(),
        });
        let checkpoint_gate = Arc::new(CdcCheckpointGate::new(matches!(
            config.slot_policy,
            Some(PgSlotPolicy::RequireExisting)
        )));
        let binary_protocol = config.binary_protocol.unwrap_or(false);
        Ok(Self {
            capabilities,
            config,
            endpoint_url,
            binary_protocol,
            client: None,
            relation_id: None,
            relations: BTreeMap::new(),
            transaction: None,
            pending_events: VecDeque::new(),
            open_gate_on_next_poll: false,
            sequence: 0,
            last_commit_lsn: 0,
            durable_lsn_tx,
            durable_lsn_rx,
            ack,
            checkpoint_gate,
            snapshot_client: None,
            snapshot_driver: None,
            snapshot_columns: Vec::new(),
            snapshot_offset: 0,
            snapshot_pending: Vec::new(),
            snapshot_lsn: None,
            snapshot_time_unix_micros: 0,
        })
    }

    // Snapshot bootstrap owns a multi-resource transaction whose cleanup paths
    // must remain visible beside slot and exported-snapshot acquisition.
    // #lizard forgives
    async fn bootstrap_snapshot(&mut self, replace_existing: bool) -> Result<()> {
        self.preflight_relation().await?;
        if replace_existing {
            self.drop_inactive_slot().await?;
        }
        self.ensure_slot_absent().await?;
        let snapshot_time_unix_micros = unix_time_micros()?;
        let replication = replication_config(&self.endpoint_url, &self.config, 0, false)?;
        let export = match create_exported_slot(&replication).await {
            Ok(export) => export,
            Err(failure) if failure.cleanup_needed => {
                return self.cleanup_failed_snapshot(failure.error).await;
            }
            Err(failure) => return Err(failure.error),
        };
        let (client, driver) = match crate::postgresql::connect_postgres(&self.endpoint_url).await {
            Ok(connection) => connection,
            Err(error) => {
                drop(export.stream);
                return self.cleanup_failed_snapshot(error).await;
            }
        };
        let import = async {
            client
                .batch_execute("BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                .await
                .map_err(|error| {
                    cdc_error("snapshot", safe_replication_error(&error.to_string()))
                })?;
            client
                .batch_execute(&format!(
                    "SET TRANSACTION SNAPSHOT {}",
                    pg_literal(&export.snapshot_name)
                ))
                .await
                .map_err(|error| {
                    cdc_error("snapshot", safe_replication_error(&error.to_string()))
                })?;
            let columns = load_snapshot_columns(&client, &self.config).await?;
            let selection = columns
                .iter()
                .map(|column| column.pg.name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            client
                .batch_execute(&format!(
                    "DECLARE calc_flow_cdc_snapshot NO SCROLL CURSOR FOR SELECT {selection} FROM {}",
                    self.config.table
                ))
                .await
                .map_err(|error| {
                    cdc_error("snapshot", safe_replication_error(&error.to_string()))
                })?;
            Ok(columns)
        }
        .await;
        // The imported transaction now owns the snapshot. Keeping the raw
        // replication connection any longer would unnecessarily hold server
        // resources and prevent the slot from becoming streamable.
        drop(export.stream);
        match import {
            Ok(columns) => {
                self.snapshot_columns = columns;
                self.snapshot_client = Some(client);
                self.snapshot_driver = Some(driver);
                self.snapshot_offset = 0;
                self.snapshot_pending.clear();
                self.snapshot_lsn = Some(export.consistent_lsn);
                self.snapshot_time_unix_micros = snapshot_time_unix_micros;
                self.last_commit_lsn = export.consistent_lsn;
                Ok(())
            }
            Err(error) => {
                drop(client);
                if !driver.is_finished() {
                    driver.abort();
                }
                let _ = driver.await;
                self.cleanup_failed_snapshot(error).await
            }
        }
    }

    async fn cleanup_failed_snapshot(&self, bootstrap_error: CalcFlowError) -> Result<()> {
        match self.drop_inactive_slot().await {
            Ok(()) => Err(bootstrap_error),
            Err(cleanup_error) => Err(cdc_error(
                "slot_bootstrap",
                format!(
                    "{bootstrap_error}; newly created replication slot cleanup failed: \
                     {cleanup_error}; remove the slot manually before retrying"
                ),
            )),
        }
    }

    async fn preflight_relation(&mut self) -> Result<()> {
        let (client, driver) = crate::postgresql::connect_postgres(&self.endpoint_url).await?;
        let result = validate_cdc_relation(&client, &self.config).await;
        drop(client);
        if !driver.is_finished() {
            driver.abort();
        }
        let _ = driver.await;
        self.relation_id = Some(result?);
        Ok(())
    }

    async fn ensure_slot_absent(&self) -> Result<()> {
        let (client, driver) = crate::postgresql::connect_postgres(&self.endpoint_url).await?;
        let result = client
            .query_opt(
                "SELECT 1 FROM pg_replication_slots WHERE slot_name = $1",
                &[&self.slot()],
            )
            .await
            .map(|row| row.is_none())
            .map_err(|error| cdc_error("slot_policy", safe_replication_error(&error.to_string())));
        drop(client);
        if !driver.is_finished() {
            driver.abort();
        }
        let _ = driver.await;
        if result? {
            Ok(())
        } else {
            Err(cdc_error(
                "slot_policy",
                "snapshot bootstrap requires a replication slot that does not already exist",
            ))
        }
    }

    async fn drop_inactive_slot(&self) -> Result<()> {
        let (client, driver) = crate::postgresql::connect_postgres(&self.endpoint_url).await?;
        let result = async {
            let active = client
                .query_opt(
                    "SELECT active FROM pg_replication_slots WHERE slot_name = $1",
                    &[&self.slot()],
                )
                .await
                .map_err(|error| {
                    cdc_error("slot_policy", safe_replication_error(&error.to_string()))
                })?;
            if active.as_ref().is_some_and(|row| row.get::<_, bool>(0)) {
                return Err(cdc_error(
                    "slot_policy",
                    "recreate_with_snapshot refuses to drop an active slot",
                ));
            }
            if active.is_some() {
                client
                    .query_one("SELECT pg_drop_replication_slot($1)", &[&self.slot()])
                    .await
                    .map_err(|error| {
                        cdc_error("slot_policy", safe_replication_error(&error.to_string()))
                    })?;
            }
            Ok(())
        }
        .await;
        drop(client);
        if !driver.is_finished() {
            driver.abort();
        }
        let _ = driver.await;
        result
    }

    // Snapshot pagination validates and advances one atomic source cursor; its
    // terminal and empty-page branches are part of the same protocol step.
    // #lizard forgives
    async fn next_snapshot_batch(&mut self) -> Result<Option<SourceEvent>> {
        let client = self
            .snapshot_client
            .as_ref()
            .ok_or_else(|| cdc_error("snapshot", "snapshot client is not open"))?;
        let limit = usize::try_from(self.config.max_batch_rows).unwrap_or(usize::MAX);
        let fetch = limit
            .saturating_add(1)
            .saturating_sub(self.snapshot_pending.len());
        let fetched = client
            .query(
                &format!("FETCH FORWARD {fetch} FROM calc_flow_cdc_snapshot"),
                &[],
            )
            .await
            .map_err(|error| cdc_error("snapshot", safe_replication_error(&error.to_string())))?;
        let complete = fetched.len() < fetch;
        let mut rows = std::mem::take(&mut self.snapshot_pending);
        rows.extend(fetched);
        // Even an empty relation needs one cursor carrying the snapshot LSN.
        if rows.is_empty() && self.sequence != 0 {
            self.finish_snapshot().await?;
            return Ok(None);
        }
        if rows.len() > limit {
            self.snapshot_pending = rows.split_off(limit);
        }
        self.snapshot_offset = self
            .snapshot_offset
            .checked_add(u64::try_from(rows.len()).unwrap_or(u64::MAX))
            .ok_or_else(|| cdc_error("snapshot", "snapshot offset exhausted"))?;
        let lsn = self
            .snapshot_lsn
            .ok_or_else(|| cdc_error("snapshot", "snapshot consistent LSN is missing"))?;
        let record = snapshot_record_batch(
            &self.config.table,
            &self.snapshot_columns,
            &rows,
            lsn,
            self.snapshot_time_unix_micros,
        )?;
        self.sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| cdc_error("sequence", "source sequence exhausted"))?;
        let batch = Batch::table(
            vec![record],
            BatchMetadata::new(
                "postgresql-cdc",
                self.sequence,
                BTreeMap::from([
                    ("slot".into(), Value::String(self.slot().to_string())),
                    ("snapshot".into(), Value::Bool(true)),
                    ("consistent_lsn".into(), Value::from(lsn)),
                ]),
            )?,
        )?;
        if u64::try_from(batch.estimated_bytes()?).unwrap_or(u64::MAX) > self.config.max_batch_bytes
        {
            return Err(cdc_error(
                "snapshot",
                "decoded snapshot batch exceeds max_batch_bytes",
            ));
        }
        let cursor = cdc_cursor(self.slot(), lsn, self.snapshot_offset, complete, complete)?;
        Ok(Some(SourceEvent::Data { batch, cursor }))
    }

    async fn finish_snapshot(&mut self) -> Result<()> {
        self.snapshot_pending.clear();
        if let Some(client) = self.snapshot_client.as_ref() {
            client.batch_execute("COMMIT").await.map_err(|error| {
                cdc_error("snapshot", safe_replication_error(&error.to_string()))
            })?;
        }
        settle_connection(&mut self.snapshot_client, &mut self.snapshot_driver).await?;
        let lsn = self
            .snapshot_lsn
            .take()
            .ok_or_else(|| cdc_error("snapshot", "snapshot consistent LSN is missing"))?;
        self.connect(lsn).await?;
        self.checkpoint_gate.open();
        Ok(())
    }

    async fn connect(&mut self, start_lsn: u64) -> Result<()> {
        self.preflight_slot(start_lsn).await?;
        let config = replication_config(
            &self.endpoint_url,
            &self.config,
            start_lsn,
            self.binary_protocol,
        )?;
        let client = ReplicationClient::connect(config)
            .await
            .map_err(|error| cdc_error("open", safe_replication_error(&error.to_string())))?;
        self.client = Some(client);
        self.last_commit_lsn = start_lsn;
        let _ = self.durable_lsn_tx.send_if_modified(|current| {
            if *current < start_lsn {
                *current = start_lsn;
                true
            } else {
                false
            }
        });
        Ok(())
    }

    // Slot preflight keeps the complete server-side compatibility matrix at the
    // I/O boundary so no replication task starts from an ambiguous state.
    // #lizard forgives
    async fn preflight_slot(&mut self, start_lsn: u64) -> Result<()> {
        let (client, driver) = crate::postgresql::connect_postgres(&self.endpoint_url).await?;
        let result = async {
            let row = client
                .query_opt(
                    "SELECT plugin::text, slot_type, database::text, active, \
                     COALESCE(wal_status::text, ''), \
                     COALESCE(confirmed_flush_lsn::text, '0/0'), \
                     COALESCE(restart_lsn::text, '0/0'), \
                     current_setting('server_version_num')::int \
                     FROM pg_replication_slots \
                     WHERE slot_name = $1 AND database = current_database()",
                    &[&self.slot()],
                )
                .await
                .map_err(|error| {
                    cdc_error("preflight", safe_replication_error(&error.to_string()))
                })?
                .ok_or_else(|| cdc_error("preflight", "replication slot does not exist"))?;
            let plugin: String = row.get(0);
            let slot_type: String = row.get(1);
            let database: Option<String> = row.get(2);
            let active: bool = row.get(3);
            let wal_status: String = row.get(4);
            let confirmed = Lsn::parse(row.get::<_, String>(5).as_str())
                .map_err(|_| cdc_error("preflight", "slot confirmed_flush_lsn is invalid"))?
                .as_u64();
            let restart = Lsn::parse(row.get::<_, String>(6).as_str())
                .map_err(|_| cdc_error("preflight", "slot restart_lsn is invalid"))?
                .as_u64();
            let server_version: i32 = row.get(7);
            if plugin != "pgoutput" || slot_type != "logical" || database.is_none() {
                return Err(cdc_error(
                    "preflight",
                    "slot is not a database-bound logical pgoutput slot",
                ));
            }
            if active {
                return Err(cdc_error("preflight", "replication slot is already active"));
            }
            if wal_status == "lost" {
                return Err(cdc_error(
                    "preflight",
                    "replication slot has lost required WAL",
                ));
            }
            if start_lsn != 0 && confirmed > start_lsn {
                return Err(cdc_error(
                    "preflight",
                    "slot confirmed_flush_lsn is ahead of the durable Calc-Flow cursor",
                ));
            }
            if start_lsn != 0 && restart > start_lsn {
                return Err(cdc_error(
                    "preflight",
                    "required WAL was recycled after the durable Calc-Flow cursor",
                ));
            }
            let relation_id = validate_cdc_relation(&client, &self.config).await?;
            Ok((relation_id, server_version))
        }
        .await;
        drop(client);
        if !driver.is_finished() {
            driver.abort();
        }
        let _ = driver.await;
        let (relation_id, server_version) = result?;
        self.relation_id = Some(relation_id);
        self.binary_protocol = resolve_binary_protocol(self.config.binary_protocol, server_version);
        Ok(())
    }

    // pgoutput messages form one transaction state machine; branching here is
    // the explicit mapping from wire variants to an atomic committed event.
    // #lizard forgives
    async fn next_committed_transaction(&mut self) -> Result<Option<SourceEvent>> {
        if self.open_gate_on_next_poll {
            self.checkpoint_gate.open();
            self.open_gate_on_next_poll = false;
        }
        if let Some(event) = self.pending_events.pop_front() {
            if self.pending_events.is_empty() {
                self.open_gate_on_next_poll = true;
            }
            return Ok(Some(event));
        }
        loop {
            if self.snapshot_client.is_some()
                && let Some(event) = self.next_snapshot_batch().await?
            {
                return Ok(Some(event));
            }
            let client = self
                .client
                .as_mut()
                .ok_or_else(|| cdc_error("read", "read before open"))?;
            let event = tokio::select! {
                changed = self.durable_lsn_rx.changed() => {
                    changed.map_err(|_| cdc_error("acknowledge", "durable cursor channel closed"))?;
                    client.update_applied_lsn(Lsn::from_u64(*self.durable_lsn_rx.borrow()));
                    continue;
                }
                event = client.recv() => event
                    .map_err(|error| cdc_error("read", safe_replication_error(&error.to_string())))?,
            };
            let Some(event) = event else {
                return Ok(None);
            };
            match event {
                ReplicationEvent::KeepAlive { .. } | ReplicationEvent::Message { .. } => {}
                ReplicationEvent::StoppedAt { .. } => return Ok(None),
                ReplicationEvent::Begin {
                    final_lsn,
                    xid,
                    commit_time_micros,
                } => self.begin_transaction(final_lsn, xid, commit_time_micros)?,
                ReplicationEvent::XLogData { data, .. } => self.decode_change(&data)?,
                ReplicationEvent::Commit {
                    lsn,
                    end_lsn,
                    commit_time_micros,
                } => {
                    if let Some(event) =
                        self.finish_transaction(lsn, end_lsn, commit_time_micros)?
                    {
                        return Ok(Some(event));
                    }
                }
            }
        }
    }

    fn begin_transaction(
        &mut self,
        final_lsn: Lsn,
        xid: u32,
        commit_time_micros: i64,
    ) -> Result<()> {
        if self.transaction.is_some() {
            return Err(cdc_error("decode", "nested pgoutput transaction boundary"));
        }
        self.checkpoint_gate.close();
        self.transaction = Some(Transaction {
            xid,
            final_lsn: final_lsn.as_u64(),
            commit_time_micros,
            slab: Vec::new(),
            cells: Vec::new(),
            changes: Vec::new(),
            buffered_bytes: 0,
        });
        Ok(())
    }

    fn active_transaction_mut(&mut self) -> Result<&mut Transaction> {
        self.transaction.as_mut().ok_or_else(|| {
            cdc_error(
                "decode",
                "row change arrived outside a transaction boundary",
            )
        })
    }

    fn decode_change(&mut self, data: &[u8]) -> Result<()> {
        let mut decoder = Decoder::new(data);
        let tag = decoder.byte()?;
        match tag {
            b'R' => self.decode_relation(decoder)?,
            b'I' => self.decode_insert(decoder)?,
            b'U' => self.decode_update(decoder)?,
            b'D' => self.decode_delete(decoder)?,
            b'T' => {
                return Err(cdc_error(
                    "decode",
                    "TRUNCATE is outside the append-only CDC contract",
                ));
            }
            b'Y' | b'O' => {}
            other => {
                return Err(cdc_error(
                    "decode",
                    format!("unsupported pgoutput message tag {other:#x}"),
                ));
            }
        }
        Ok(())
    }

    fn validate_relation_metadata(&self, relation: &Relation) -> Result<()> {
        if self.relation_id != Some(relation.id) || relation.name != self.config.table {
            return Err(cdc_error(
                "schema",
                format!(
                    "publication emitted unexpected relation {:?}.{:?}",
                    relation.namespace, relation.name
                ),
            ));
        }
        if self.config.require_before && relation.replica_identity != b'f' {
            return Err(cdc_error(
                "replica_identity",
                "require_before needs REPLICA IDENTITY FULL",
            ));
        }
        Ok(())
    }

    fn relation_changed(&self, relation: &Relation) -> bool {
        self.relations
            .get(&relation.id)
            .is_some_and(|previous| previous.as_ref() != relation)
    }

    fn decode_relation(&mut self, mut decoder: Decoder<'_>) -> Result<()> {
        let relation = Arc::new(decoder.relation()?);
        decoder.finish()?;
        self.validate_relation_metadata(&relation)?;
        validate_relation_schema(&self.config, &relation)?;
        if self.relation_changed(&relation) {
            return Err(cdc_error(
                "schema",
                "relation schema changed while the CDC source was running",
            ));
        }
        self.relations.insert(relation.id, relation);
        Ok(())
    }

    fn decode_insert(&mut self, mut decoder: Decoder<'_>) -> Result<()> {
        let relation = self.relation(decoder.u32()?)?;
        decoder.expect(b'N', "insert new tuple")?;
        let new = decoder.tuple(relation.columns.len())?;
        decoder.finish()?;
        let (after, key) = {
            let tx = self.active_transaction_mut()?;
            let after = tx.append_tuple(&new, None)?;
            let key = tx.append_key_from(&relation, after);
            (after, key)
        };
        self.push_change(Change {
            operation: Operation::Insert,
            relation,
            key,
            before: None,
            after: Some(after),
        })
    }

    fn parse_update_old_tuple<'a>(
        decoder: &mut Decoder<'a>,
        width: usize,
    ) -> Result<OldUpdateTuple<'a>> {
        let old_kind = decoder.byte()?;
        if old_kind == b'N' {
            return Ok(OldUpdateTuple {
                old: None,
                new_tag: b'N',
            });
        }
        if !matches!(old_kind, b'K' | b'O') {
            return Err(cdc_error(
                "decode",
                format!("invalid update tuple tag {old_kind:#x}"),
            ));
        }
        let tuple = decoder.tuple(width)?;
        let new_tag = decoder.byte()?;
        Ok(OldUpdateTuple {
            old: Some((old_kind, tuple)),
            new_tag,
        })
    }

    fn parse_update_tuples<'a>(
        decoder: &mut Decoder<'a>,
        width: usize,
    ) -> Result<UpdateTuples<'a>> {
        let OldUpdateTuple { old, new_tag } = Self::parse_update_old_tuple(decoder, width)?;
        if new_tag != b'N' {
            return Err(cdc_error("decode", "update is missing its new tuple"));
        }
        let new = decoder.tuple(width)?;
        decoder.finish()?;
        Ok(UpdateTuples { old, new })
    }

    fn decode_update(&mut self, mut decoder: Decoder<'_>) -> Result<()> {
        let relation = self.relation(decoder.u32()?)?;
        let UpdateTuples { old, new } =
            Self::parse_update_tuples(&mut decoder, relation.columns.len())?;
        if self.config.require_before && !matches!(old.as_ref(), Some((b'O', _))) {
            return Err(cdc_error(
                "replica_identity",
                "UPDATE did not include the required complete old row",
            ));
        }
        let change = self.stage_update_change(relation, old.as_ref(), &new)?;
        self.push_change(change)
    }

    fn stage_update_change(
        &mut self,
        relation: Arc<Relation>,
        old: Option<&(u8, Vec<RawTupleValue<'_>>)>,
        new: &[RawTupleValue<'_>],
    ) -> Result<Change> {
        let tx = self.active_transaction_mut()?;
        let old_slice = old
            .map(|(_, tuple)| tx.append_tuple(tuple, None))
            .transpose()?;
        let before = matches!(old, Some((b'O', _)))
            .then_some(old_slice)
            .flatten();
        let after = tx.append_tuple(new, before)?;
        let key = tx.append_key_from(&relation, old_slice.unwrap_or(after));
        Ok(Change {
            operation: Operation::Update,
            relation,
            key,
            before,
            after: Some(after),
        })
    }

    fn parse_delete_tuple<'a>(
        decoder: &mut Decoder<'a>,
        width: usize,
    ) -> Result<(u8, Vec<RawTupleValue<'a>>)> {
        let kind = decoder.byte()?;
        if !matches!(kind, b'K' | b'O') {
            return Err(cdc_error("decode", "delete is missing its old/key tuple"));
        }
        let old = decoder.tuple(width)?;
        decoder.finish()?;
        Ok((kind, old))
    }

    fn decode_delete(&mut self, mut decoder: Decoder<'_>) -> Result<()> {
        let relation = self.relation(decoder.u32()?)?;
        let (kind, old) = Self::parse_delete_tuple(&mut decoder, relation.columns.len())?;
        if self.config.require_before && kind != b'O' {
            return Err(cdc_error(
                "replica_identity",
                "DELETE did not include the required complete old row",
            ));
        }
        let (before, key) = {
            let tx = self.active_transaction_mut()?;
            let values = tx.append_tuple(&old, None)?;
            let key = tx.append_key_from(&relation, values);
            ((kind == b'O').then_some(values), key)
        };
        self.push_change(Change {
            operation: Operation::Delete,
            relation,
            key,
            before,
            after: None,
        })
    }

    fn relation(&self, id: u32) -> Result<Arc<Relation>> {
        self.relations
            .get(&id)
            .cloned()
            .ok_or_else(|| cdc_error("decode", format!("row change names unknown relation {id}")))
    }

    fn push_change(&mut self, change: Change) -> Result<()> {
        let max_rows = usize::try_from(self.config.max_transaction_rows).unwrap_or(usize::MAX);
        let max_bytes = self.config.max_transaction_bytes;
        let transaction = self.active_transaction_mut()?;
        let change_bytes = change.encoded_bytes(&transaction.cells)?;
        transaction.buffered_bytes = transaction
            .buffered_bytes
            .checked_add(change_bytes)
            .ok_or_else(|| cdc_error("bounds", "transaction byte count exhausted usize"))?;
        transaction.changes.push(change);
        if transaction.changes.len() > max_rows {
            return Err(cdc_error(
                "bounds",
                "one database transaction exceeds max_transaction_rows",
            ));
        }
        if u64::try_from(transaction.buffered_bytes).unwrap_or(u64::MAX) > max_bytes {
            return Err(cdc_error(
                "bounds",
                "one database transaction exceeds max_transaction_bytes",
            ));
        }
        Ok(())
    }

    fn finish_transaction(
        &mut self,
        commit_lsn: Lsn,
        end_lsn: Lsn,
        commit_time_micros: i64,
    ) -> Result<Option<SourceEvent>> {
        let transaction = self
            .transaction
            .take()
            .ok_or_else(|| cdc_error("decode", "commit arrived without begin"))?;
        let end_lsn = end_lsn.as_u64();
        if end_lsn <= self.last_commit_lsn || commit_lsn.as_u64() > end_lsn {
            return Err(cdc_error(
                "cursor",
                "commit LSN did not advance monotonically",
            ));
        }
        if transaction.final_lsn != 0 && transaction.final_lsn != commit_lsn.as_u64() {
            return Err(cdc_error(
                "decode",
                "begin final LSN disagrees with the commit LSN",
            ));
        }
        self.last_commit_lsn = end_lsn;
        if transaction.changes.is_empty() {
            self.checkpoint_gate.open();
            return Ok(None);
        }
        let effective_time = if commit_time_micros == 0 {
            transaction.commit_time_micros
        } else {
            commit_time_micros
        };
        let records = bounded_transaction_records(
            &transaction,
            end_lsn,
            effective_time.saturating_add(POSTGRES_EPOCH_UNIX_MICROS),
            self.config.max_batch_rows,
            self.config.max_batch_bytes,
        )?;
        let batch_count = u64::try_from(records.len()).unwrap_or(u64::MAX);
        for (index, record) in records.into_iter().enumerate() {
            self.sequence = self
                .sequence
                .checked_add(1)
                .ok_or_else(|| cdc_error("sequence", "source sequence exhausted"))?;
            let batch_index = u64::try_from(index)
                .unwrap_or(u64::MAX)
                .checked_add(1)
                .ok_or_else(|| cdc_error("sequence", "transaction batch index exhausted"))?;
            let metadata = BatchMetadata::new(
                "postgresql-cdc",
                self.sequence,
                BTreeMap::from([
                    ("slot".into(), Value::String(self.slot().to_string())),
                    ("transaction_id".into(), Value::from(transaction.xid)),
                    ("commit_lsn".into(), Value::from(end_lsn)),
                    ("transaction_batch".into(), Value::from(batch_index)),
                    ("transaction_batches".into(), Value::from(batch_count)),
                    (
                        "transaction_complete".into(),
                        Value::Bool(batch_index == batch_count),
                    ),
                ]),
            )?;
            let batch = Batch::table(vec![record], metadata)?;
            let cursor = cdc_cursor(
                self.slot(),
                end_lsn,
                batch_index,
                true,
                batch_index == batch_count,
            )?;
            self.pending_events
                .push_back(SourceEvent::Data { batch, cursor });
        }
        let event = self
            .pending_events
            .pop_front()
            .ok_or_else(|| cdc_error("batch", "committed transaction produced no batches"))?;
        if self.pending_events.is_empty() {
            self.open_gate_on_next_poll = true;
        }
        Ok(Some(event))
    }

    fn slot(&self) -> &str {
        self.config
            .slot
            .as_deref()
            .expect("logical CDC validates a slot")
    }
}

#[async_trait]
impl StreamSource for PostgresCdcSource {
    fn capabilities(&self) -> SourceCapabilities {
        self.capabilities.clone()
    }

    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        let start_lsn = cursor
            .as_ref()
            .map(|cursor| cursor_lsn(cursor, self.slot()))
            .transpose()?
            .unwrap_or(0);
        if start_lsn != 0 {
            self.checkpoint_gate.open();
            return self.connect(start_lsn).await;
        }
        match self
            .config
            .slot_policy
            .expect("logical CDC validates a slot policy")
        {
            PgSlotPolicy::RequireExisting => {
                self.checkpoint_gate.open();
                self.connect(0).await
            }
            PgSlotPolicy::CreateWithSnapshot => self.bootstrap_snapshot(false).await,
            PgSlotPolicy::RecreateWithSnapshot => self.bootstrap_snapshot(true).await,
        }
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        self.next_committed_transaction().await
    }

    fn durable_cursor_acknowledger(&self) -> Option<Arc<dyn DurableCursorAcknowledger>> {
        Some(self.ack.clone())
    }

    fn checkpoint_gate(&self) -> Option<Arc<dyn SourceCheckpointGate>> {
        Some(self.checkpoint_gate.clone())
    }

    async fn close(&mut self) -> Result<()> {
        if let Some(client) = self.snapshot_client.as_ref() {
            let _ = client.batch_execute("ROLLBACK").await;
        }
        let snapshot_result =
            settle_connection(&mut self.snapshot_client, &mut self.snapshot_driver).await;
        let replication_result = if let Some(client) = self.client.as_mut() {
            client
                .shutdown()
                .await
                .map_err(|error| cdc_error("close", safe_replication_error(&error.to_string())))
        } else {
            Ok(())
        };
        self.client = None;
        snapshot_result.and(replication_result)
    }
}

struct CdcAcknowledger {
    slot: String,
    last_acknowledged: Mutex<u64>,
    durable_lsn_tx: watch::Sender<u64>,
}

struct CdcCheckpointGate {
    ready: AtomicBool,
    notify: Notify,
}

impl CdcCheckpointGate {
    const fn new(ready: bool) -> Self {
        Self {
            ready: AtomicBool::new(ready),
            notify: Notify::const_new(),
        }
    }

    fn open(&self) {
        self.ready.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }

    fn close(&self) {
        self.ready.store(false, Ordering::Release);
    }
}

#[async_trait]
impl SourceCheckpointGate for CdcCheckpointGate {
    fn accepts_cursor(&self, cursor: &Cursor) -> bool {
        complete_cut(cursor)
    }

    async fn wait_ready(&self) -> Result<()> {
        while !self.ready.load(Ordering::Acquire) {
            let notified = self.notify.notified();
            if self.ready.load(Ordering::Acquire) {
                break;
            }
            notified.await;
        }
        Ok(())
    }
}

#[async_trait]
impl DurableCursorAcknowledger for CdcAcknowledger {
    async fn acknowledge(&self, cursor: &Cursor) -> Result<()> {
        let lsn = cursor_lsn(cursor, &self.slot)?;
        let mut current = self
            .last_acknowledged
            .lock()
            .map_err(|_| cdc_error("acknowledge", "durable cursor lock was poisoned"))?;
        if lsn < *current {
            return Err(cdc_error(
                "acknowledge",
                "durable commit LSN attempted to move backwards",
            ));
        }
        if lsn > *current {
            *current = lsn;
            // A terminal checkpoint can publish after the replication task
            // has stopped. Recovery starts at this same durable cursor.
            self.durable_lsn_tx.send_replace(lsn);
        }
        Ok(())
    }
}

fn complete_cut(cursor: &Cursor) -> bool {
    // Historical manifests predate the explicit cut marker.
    cursor
        .payload()
        .get("cut_complete")
        .is_none_or(|value| value == &Value::Bool(true))
}

fn cursor_lsn(cursor: &Cursor, slot: &str) -> Result<u64> {
    if !complete_cut(cursor) {
        return Err(cdc_error(
            "cursor",
            "cannot resume a partial snapshot or transaction",
        ));
    }
    if cursor.payload().get("slot").and_then(Value::as_str) != Some(slot) {
        return Err(cdc_error(
            "cursor",
            "cursor names a different replication slot",
        ));
    }
    let lsn = cursor
        .payload()
        .get("commit_lsn")
        .and_then(Value::as_u64)
        .ok_or_else(|| cdc_error("cursor", "cursor commit_lsn is missing"))?;
    let order = cursor.order();
    if (order.len() != 8 && order.len() != 16) || order[..8] != lsn.to_be_bytes() {
        return Err(cdc_error(
            "cursor",
            "cursor order does not match commit_lsn",
        ));
    }
    Ok(lsn)
}

fn cdc_cursor(
    slot: &str,
    lsn: u64,
    suffix: u64,
    snapshot_complete: bool,
    cut_complete: bool,
) -> Result<Cursor> {
    let mut order = Vec::with_capacity(16);
    order.extend_from_slice(&lsn.to_be_bytes());
    order.extend_from_slice(&suffix.to_be_bytes());
    Cursor::unbound(
        order,
        BTreeMap::from([
            ("slot".into(), Value::String(slot.to_string())),
            ("commit_lsn".into(), Value::from(lsn)),
            ("cut_complete".into(), Value::Bool(cut_complete)),
            (
                "initial_snapshot_complete".into(),
                Value::Bool(snapshot_complete),
            ),
        ]),
    )
}

const fn resolve_binary_protocol(configured: Option<bool>, server_version_num: i32) -> bool {
    match configured {
        Some(false) => false,
        Some(true) | None => server_version_num >= MIN_BINARY_PROTOCOL_VERSION,
    }
}

fn replication_config(
    endpoint_url: &str,
    source: &PostgresSourceConfig,
    start_lsn: u64,
    binary: bool,
) -> Result<ReplicationConfig> {
    let ssl_mode = crate::postgresql::postgres_ssl_mode(endpoint_url)
        .map_err(|message| cdc_error("open", message))?;
    let tls = match ssl_mode {
        crate::postgresql::PostgresUrlSslMode::Disable => TlsConfig::disabled(),
        crate::postgresql::PostgresUrlSslMode::Require
        | crate::postgresql::PostgresUrlSslMode::VerifyFull => TlsConfig::verify_full(None),
        crate::postgresql::PostgresUrlSslMode::VerifyCa => TlsConfig::verify_ca(None),
        crate::postgresql::PostgresUrlSslMode::Prefer => {
            return Err(cdc_error(
                "open",
                "logical_cdc requires sslmode=require, verify-ca, verify-full, or disable",
            ));
        }
    };
    let normalized_url = crate::postgresql::normalized_postgres_url(endpoint_url)
        .map_err(|message| cdc_error("open", message))?;
    let parsed = tokio_postgres::Config::from_str(&normalized_url)
        .map_err(|_| cdc_error("open", "connection URL could not be parsed"))?;
    if parsed.get_hosts().len() != 1 || parsed.get_ports().len() > 1 {
        return Err(cdc_error(
            "open",
            "logical_cdc requires exactly one PostgreSQL host and port",
        ));
    }
    let host = match &parsed.get_hosts()[0] {
        Host::Tcp(host) => host.clone(),
        #[cfg(unix)]
        Host::Unix(path) => path
            .to_str()
            .ok_or_else(|| cdc_error("open", "Unix socket path is not UTF-8"))?
            .to_string(),
    };
    let user = parsed
        .get_user()
        .ok_or_else(|| cdc_error("open", "connection URL is missing a user"))?;
    let password = std::str::from_utf8(parsed.get_password().unwrap_or_default())
        .map_err(|_| cdc_error("open", "connection password is not UTF-8"))?;
    let database = parsed
        .get_dbname()
        .ok_or_else(|| cdc_error("open", "connection URL is missing a database"))?;
    let mut config = ReplicationConfig::new(
        host,
        user,
        password,
        database,
        source.slot.clone().expect("logical CDC validates a slot"),
        source
            .publication
            .clone()
            .expect("logical CDC validates a publication"),
    )
    .with_start_lsn(Lsn::from_u64(start_lsn))
    .with_tls(tls)
    .with_buffer_size(1)
    .with_binary(binary);
    config.port = parsed.get_ports().first().copied().unwrap_or(5432);
    Ok(config)
}

trait BootstrapIo: AsyncRead + AsyncWrite + Unpin + Send {}

impl<T: AsyncRead + AsyncWrite + Unpin + Send> BootstrapIo for T {}

type BootstrapStream = Box<dyn BootstrapIo>;

struct SlotExport {
    stream: BootstrapStream,
    consistent_lsn: u64,
    snapshot_name: String,
}

struct SlotBootstrapFailure {
    error: CalcFlowError,
    cleanup_needed: bool,
}

async fn create_exported_slot(
    config: &ReplicationConfig,
) -> std::result::Result<SlotExport, SlotBootstrapFailure> {
    let mut creation_attempted = false;
    let mut creation_confirmed = false;
    let result = async {
        let mut stream = connect_bootstrap_stream(config).await?;
        let params = [
            ("user", config.user.as_str()),
            ("database", config.database.as_str()),
            ("replication", "database"),
            ("client_encoding", "UTF8"),
            ("application_name", "calc-flow-slot-bootstrap"),
        ];
        write_startup_message(&mut stream, 196_608, &params).await?;
        authenticate_bootstrap(&mut stream, config).await?;
        // A transport failure after this point leaves creation ambiguous until
        // the server confirms the new slot in a DataRow.
        creation_attempted = true;
        write_query(
            &mut stream,
            &format!(
                "CREATE_REPLICATION_SLOT {} LOGICAL pgoutput (SNAPSHOT 'export')",
                config.slot
            ),
        )
        .await?;
        let mut export = None;
        loop {
            let message = read_backend_message(&mut stream).await?;
            match message.tag {
                b'D' => {
                    creation_confirmed = true;
                    export = Some(parse_slot_export_row(&message.payload)?);
                }
                b'E' => {
                    return Err(PgWireError::Server(parse_error_response(&message.payload)));
                }
                b'Z' => {
                    let (consistent_lsn, snapshot_name) = export.ok_or_else(|| {
                        PgWireError::Protocol(
                            "CREATE_REPLICATION_SLOT returned no exported snapshot row".into(),
                        )
                    })?;
                    return Ok(SlotExport {
                        stream,
                        consistent_lsn,
                        snapshot_name,
                    });
                }
                _ => {}
            }
        }
    }
    .await;
    result.map_err(|error: PgWireError| {
        let ambiguous =
            creation_attempted && !creation_confirmed && !matches!(&error, PgWireError::Server(_));
        let detail = safe_replication_error(&error.to_string());
        SlotBootstrapFailure {
            cleanup_needed: creation_confirmed,
            error: cdc_error(
                "slot_bootstrap",
                if ambiguous {
                    format!(
                        "{detail}; replication slot creation outcome is unknown; inspect the slot \
                         and remove it manually if this bootstrap created it"
                    )
                } else {
                    detail
                },
            ),
        }
    })
}

async fn connect_bootstrap_stream(
    config: &ReplicationConfig,
) -> std::result::Result<BootstrapStream, PgWireError> {
    #[cfg(unix)]
    if config.is_unix_socket() {
        if config.tls.mode.requires_tls() {
            return Err(PgWireError::Tls(
                "TLS is unavailable for a Unix-domain replication socket".into(),
            ));
        }
        let stream = UnixStream::connect(config.unix_socket_path()).await?;
        return Ok(Box::new(stream));
    }
    let tcp = TcpStream::connect((config.host.as_str(), config.port)).await?;
    let stream: MaybeTlsStream = maybe_upgrade_to_tls(tcp, &config.tls, &config.host).await?;
    Ok(Box::new(stream))
}

async fn authenticate_bootstrap(
    stream: &mut BootstrapStream,
    config: &ReplicationConfig,
) -> std::result::Result<(), PgWireError> {
    loop {
        let message = read_backend_message(stream).await?;
        match message.tag {
            b'R' => {
                let (code, data) = parse_auth_request(&message.payload)?;
                match code {
                    0 => {}
                    3 => {
                        let mut password = config.password.as_bytes().to_vec();
                        password.push(0);
                        write_password_message(stream, &password).await?;
                    }
                    10 => authenticate_bootstrap_scram(stream, config, data).await?,
                    _ => {
                        return Err(PgWireError::Auth(format!(
                            "unsupported authentication method code {code}"
                        )));
                    }
                }
            }
            b'E' => {
                return Err(PgWireError::Server(parse_error_response(&message.payload)));
            }
            b'Z' => return Ok(()),
            _ => {}
        }
    }
}

async fn authenticate_bootstrap_scram(
    stream: &mut BootstrapStream,
    config: &ReplicationConfig,
    mechanisms: &[u8],
) -> std::result::Result<(), PgWireError> {
    if !mechanisms
        .split(|byte| *byte == 0)
        .any(|value| value == b"SCRAM-SHA-256")
    {
        return Err(PgWireError::Auth(
            "server does not offer SCRAM-SHA-256".into(),
        ));
    }
    let scram = ScramClient::new(&config.user);
    let mut initial = b"SCRAM-SHA-256\0".to_vec();
    initial.extend_from_slice(
        &i32::try_from(scram.client_first.len())
            .map_err(|_| PgWireError::Protocol("SCRAM message is too large".into()))?
            .to_be_bytes(),
    );
    initial.extend_from_slice(scram.client_first.as_bytes());
    write_password_message(stream, &initial).await?;
    let server_first = read_bootstrap_auth_data(stream, 11).await?;
    let (client_final, auth_message, salted_password) =
        scram.client_final(&config.password, &String::from_utf8_lossy(&server_first))?;
    write_password_message(stream, client_final.as_bytes()).await?;
    let server_final = read_bootstrap_auth_data(stream, 12).await?;
    ScramClient::verify_server_final(
        &String::from_utf8_lossy(&server_final),
        &salted_password,
        &auth_message,
    )
}

async fn read_bootstrap_auth_data(
    stream: &mut BootstrapStream,
    expected_code: i32,
) -> std::result::Result<Vec<u8>, PgWireError> {
    loop {
        let message = read_backend_message(stream).await?;
        match message.tag {
            b'R' => {
                let (code, data) = parse_auth_request(&message.payload)?;
                if code == expected_code {
                    return Ok(data.to_vec());
                }
                return Err(PgWireError::Auth(format!(
                    "unexpected authentication code {code}, expected {expected_code}"
                )));
            }
            b'E' => {
                return Err(PgWireError::Server(parse_error_response(&message.payload)));
            }
            _ => {}
        }
    }
}

fn parse_slot_export_row(payload: &[u8]) -> std::result::Result<(u64, String), PgWireError> {
    let mut offset = 0;
    let count = read_bootstrap_u16(payload, &mut offset)?;
    let mut values = Vec::with_capacity(usize::from(count));
    for _ in 0..count {
        let length = read_bootstrap_i32(payload, &mut offset)?;
        if length < 0 {
            values.push(None);
            continue;
        }
        let length = usize::try_from(length)
            .map_err(|_| PgWireError::Protocol("negative DataRow length".into()))?;
        let end = offset
            .checked_add(length)
            .ok_or_else(|| PgWireError::Protocol("DataRow length overflow".into()))?;
        let bytes = payload
            .get(offset..end)
            .ok_or_else(|| PgWireError::Protocol("truncated DataRow value".into()))?;
        let value = std::str::from_utf8(bytes)
            .map_err(|_| PgWireError::Protocol("DataRow value is not UTF-8".into()))?;
        values.push(Some(value.to_string()));
        offset = end;
    }
    if offset != payload.len() || values.len() != 4 {
        return Err(PgWireError::Protocol(
            "unexpected CREATE_REPLICATION_SLOT row shape".into(),
        ));
    }
    let consistent_lsn = values
        .get(1)
        .and_then(Option::as_deref)
        .ok_or_else(|| PgWireError::Protocol("slot consistent point is null".into()))?;
    let snapshot_name = values
        .get(2)
        .and_then(Option::as_deref)
        .ok_or_else(|| PgWireError::Protocol("slot exported snapshot is null".into()))?;
    let lsn = Lsn::parse(consistent_lsn)
        .map_err(|_| PgWireError::Protocol("slot consistent point is invalid".into()))?;
    Ok((lsn.as_u64(), snapshot_name.to_string()))
}

fn read_bootstrap_u16(payload: &[u8], offset: &mut usize) -> std::result::Result<u16, PgWireError> {
    let end = offset
        .checked_add(2)
        .ok_or_else(|| PgWireError::Protocol("DataRow offset overflow".into()))?;
    let bytes = payload
        .get(*offset..end)
        .ok_or_else(|| PgWireError::Protocol("truncated DataRow field count".into()))?;
    *offset = end;
    Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
}

fn read_bootstrap_i32(payload: &[u8], offset: &mut usize) -> std::result::Result<i32, PgWireError> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| PgWireError::Protocol("DataRow offset overflow".into()))?;
    let bytes = payload
        .get(*offset..end)
        .ok_or_else(|| PgWireError::Protocol("truncated DataRow value length".into()))?;
    *offset = end;
    Ok(i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn safe_replication_error(message: &str) -> String {
    message
        .split_whitespace()
        .take(8)
        .map(|part| {
            if part.contains("://") || part.to_ascii_lowercase().contains("password") {
                "<redacted>"
            } else {
                part
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[derive(Clone)]
struct SnapshotColumn {
    pg: PgColumn,
    key: bool,
}

async fn validate_cdc_relation(client: &Client, config: &PostgresSourceConfig) -> Result<u32> {
    let row = client
        .query_one(
            "SELECT EXISTS (SELECT 1 FROM pg_publication_tables p \
             WHERE p.pubname = $1 AND p.tablename = $2 \
               AND p.schemaname = (SELECT n.nspname FROM pg_class c \
                   JOIN pg_namespace n ON n.oid = c.relnamespace \
                   WHERE c.oid = to_regclass($2))), \
             (SELECT c.relreplident::text FROM pg_class c \
              WHERE c.oid = to_regclass($2)), \
             (SELECT c.oid FROM pg_class c WHERE c.oid = to_regclass($2))",
            &[&config.publication.as_deref(), &config.table],
        )
        .await
        .map_err(|error| cdc_error("preflight", safe_replication_error(&error.to_string())))?;
    if !row.get::<_, bool>(0) {
        return Err(cdc_error(
            "preflight",
            "publication does not include the configured table",
        ));
    }
    if config.require_before && row.get::<_, Option<String>>(1).as_deref() != Some("f") {
        return Err(cdc_error(
            "preflight",
            "require_before needs REPLICA IDENTITY FULL",
        ));
    }
    row.get::<_, Option<u32>>(2)
        .ok_or_else(|| cdc_error("preflight", "configured table is missing"))
}

async fn load_snapshot_columns(
    client: &Client,
    config: &PostgresSourceConfig,
) -> Result<Vec<SnapshotColumn>> {
    let rows = client
        .query(
            "SELECT a.attname, format_type(a.atttypid, a.atttypmod), NOT a.attnotnull, \
             EXISTS (SELECT 1 FROM pg_index i WHERE i.indrelid = c.oid \
                     AND i.indisprimary AND a.attnum = ANY(i.indkey)) \
             FROM pg_attribute a \
             JOIN pg_class c ON c.oid = a.attrelid \
             WHERE c.oid = to_regclass($1) \
               AND c.relkind IN ('r', 'p') AND a.attnum > 0 AND NOT a.attisdropped \
             ORDER BY a.attnum",
            &[&config.table],
        )
        .await
        .map_err(|error| cdc_error("snapshot", safe_replication_error(&error.to_string())))?;
    if rows.is_empty() {
        return Err(cdc_error(
            "snapshot",
            "configured table is missing or has no visible columns",
        ));
    }
    let columns = rows
        .into_iter()
        .map(|row| {
            let data_type = crate::postgresql::parse_pg_type(row.get::<_, String>(1).as_str());
            arrow_data_type(&data_type)
                .map_err(|error| cdc_error("snapshot", error.to_string()))?;
            Ok(SnapshotColumn {
                pg: PgColumn {
                    name: row.get(0),
                    data_type,
                    nullable: row.get(2),
                },
                key: row.get(3),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    validate_frozen_snapshot_schema(config, &columns)?;
    Ok(columns)
}

fn validate_frozen_snapshot_schema(
    config: &PostgresSourceConfig,
    columns: &[SnapshotColumn],
) -> Result<()> {
    let expected = crate::arrow_schema::schema_from_spec(&config.columns)?;
    if expected.fields().len() != columns.len() {
        return Err(cdc_error(
            "schema",
            "database columns differ from the frozen logical_cdc schema",
        ));
    }
    for (field, column) in expected.fields().iter().zip(columns) {
        let actual = arrow_data_type(&column.pg.data_type)
            .map_err(|error| cdc_error("schema", error.to_string()))?;
        if field.name() != &column.pg.name
            || field.data_type() != &actual
            || field.is_nullable() != column.pg.nullable
        {
            return Err(cdc_error(
                "schema",
                format!(
                    "database column {:?} differs from the frozen schema",
                    column.pg.name
                ),
            ));
        }
    }
    Ok(())
}

fn snapshot_record_batch(
    relation: &str,
    columns: &[SnapshotColumn],
    rows: &[Row],
    consistent_lsn: u64,
    snapshot_time_unix_micros: i64,
) -> Result<RecordBatch> {
    let pg_columns = columns
        .iter()
        .map(|column| column.pg.clone())
        .collect::<Vec<_>>();
    let values = record_batch(&pg_columns, rows)
        .map_err(|error| cdc_error("snapshot", error.to_string()))?;
    let nested_fields = Fields::from(
        columns
            .iter()
            .map(|column| {
                arrow_data_type(&column.pg.data_type).map(|data_type| {
                    // One shared nested schema serves key/before/after. Its
                    // children must therefore be nullable even when the table
                    // column itself is NOT NULL, because non-key and missing
                    // before values are represented as null children.
                    Arc::new(Field::new(&column.pg.name, data_type, true))
                })
            })
            .collect::<Result<Vec<_>>>()?,
    );
    let row_count = rows.len();
    let after = StructArray::try_new(
        nested_fields.clone(),
        values.columns().to_vec(),
        Some(NullBuffer::from(vec![true; row_count])),
    )
    .map_err(|error| cdc_error("snapshot", error.to_string()))?;
    let key_present = columns.iter().any(|column| column.key);
    let key = StructArray::try_new(
        nested_fields.clone(),
        columns
            .iter()
            .enumerate()
            .map(|(index, column)| {
                if column.key {
                    values.column(index).clone()
                } else {
                    new_null_array(values.column(index).data_type(), row_count)
                }
            })
            .collect(),
        Some(NullBuffer::from(vec![key_present; row_count])),
    )
    .map_err(|error| cdc_error("snapshot", error.to_string()))?;
    let before = StructArray::try_new(
        nested_fields.clone(),
        values
            .columns()
            .iter()
            .map(|array| new_null_array(array.data_type(), row_count))
            .collect(),
        Some(NullBuffer::from(vec![false; row_count])),
    )
    .map_err(|error| cdc_error("snapshot", error.to_string()))?;
    let schema = cdc_event_schema(nested_fields);
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![SNAPSHOT_OPERATION; row_count])),
            Arc::new(StringArray::from(vec![relation; row_count])),
            Arc::new(UInt32Array::from(vec![0; row_count])),
            Arc::new(UInt64Array::from(vec![consistent_lsn; row_count])),
            Arc::new(
                TimestampMicrosecondArray::from(vec![snapshot_time_unix_micros; row_count])
                    .with_timezone("UTC"),
            ),
            Arc::new(key),
            Arc::new(before),
            Arc::new(after),
        ],
    )
    .map_err(|error| cdc_error("snapshot", error.to_string()))
}

fn cdc_event_schema(nested_fields: Fields) -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("operation", DataType::Utf8, false),
        Field::new("relation", DataType::Utf8, false),
        Field::new("transaction_id", DataType::UInt32, false),
        Field::new("commit_lsn", DataType::UInt64, false),
        Field::new(
            "commit_time",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new("key", DataType::Struct(nested_fields.clone()), true),
        Field::new("before", DataType::Struct(nested_fields.clone()), true),
        Field::new("after", DataType::Struct(nested_fields), true),
    ]))
}

fn configured_cdc_schema(config: &PostgresSourceConfig) -> Result<Arc<Schema>> {
    let table_schema = crate::arrow_schema::schema_from_spec(&config.columns)?;
    let nested_fields = Fields::from(
        table_schema
            .fields()
            .iter()
            .map(|field| Arc::new(Field::new(field.name(), field.data_type().clone(), true)))
            .collect::<Vec<_>>(),
    );
    Ok(cdc_event_schema(nested_fields))
}

fn unix_time_micros() -> Result<i64> {
    let duration = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|_| cdc_error("snapshot", "system time precedes the Unix epoch"))?;
    i64::try_from(duration.as_micros())
        .map_err(|_| cdc_error("snapshot", "system time exceeds PostgreSQL timestamp range"))
}

fn pg_literal(value: &str) -> String {
    format!("'{}'", value.replace('\'', "''"))
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Relation {
    id: u32,
    namespace: String,
    name: String,
    replica_identity: u8,
    columns: Vec<RelationColumn>,
}

fn validate_relation_schema(config: &PostgresSourceConfig, relation: &Relation) -> Result<()> {
    let expected = crate::arrow_schema::schema_from_spec(&config.columns)?;
    if expected.fields().len() != relation.columns.len() {
        return Err(cdc_error(
            "schema",
            "pgoutput relation width differs from the frozen schema",
        ));
    }
    for (field, column) in expected.fields().iter().zip(&relation.columns) {
        let actual = arrow_data_type(&column.pg_type)
            .map_err(|error| cdc_error("schema", error.to_string()))?;
        if field.name() != &column.name || field.data_type() != &actual {
            return Err(cdc_error(
                "schema",
                format!(
                    "pgoutput column {:?} differs from the frozen schema",
                    column.name
                ),
            ));
        }
    }
    Ok(())
}

struct OldUpdateTuple<'a> {
    old: Option<(u8, Vec<RawTupleValue<'a>>)>,
    new_tag: u8,
}

struct UpdateTuples<'a> {
    old: Option<(u8, Vec<RawTupleValue<'a>>)>,
    new: Vec<RawTupleValue<'a>>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct RelationColumn {
    name: String,
    key: bool,
    pg_type: PgType,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SlabCell {
    Null,
    Text { start: usize, len: usize },
    Binary { start: usize, len: usize },
}

impl SlabCell {
    fn as_ref(self, slab: &[u8]) -> Option<CellRef<'_>> {
        match self {
            Self::Null => None,
            Self::Text { start, len } => Some(CellRef::Text(&slab[start..start + len])),
            Self::Binary { start, len } => Some(CellRef::Binary(&slab[start..start + len])),
        }
    }

    const fn encoded_bytes(self) -> usize {
        match self {
            Self::Null => 1,
            Self::Text { len, .. } | Self::Binary { len, .. } => len.saturating_add(1),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CellRef<'a> {
    Text(&'a [u8]),
    Binary(&'a [u8]),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct TupleSlice {
    start: usize,
    len: usize,
}

struct Transaction {
    xid: u32,
    final_lsn: u64,
    commit_time_micros: i64,
    slab: Vec<u8>,
    cells: Vec<SlabCell>,
    changes: Vec<Change>,
    buffered_bytes: usize,
}

impl Transaction {
    fn append_tuple(
        &mut self,
        raw: &[RawTupleValue<'_>],
        previous: Option<TupleSlice>,
    ) -> Result<TupleSlice> {
        let start = self.cells.len();
        self.cells.reserve(raw.len());
        for (index, value) in raw.iter().enumerate() {
            let cell = match *value {
                RawTupleValue::Null => SlabCell::Null,
                RawTupleValue::Text(bytes) => {
                    let offset = self.slab.len();
                    self.slab.extend_from_slice(bytes);
                    SlabCell::Text {
                        start: offset,
                        len: bytes.len(),
                    }
                }
                RawTupleValue::Binary(bytes) => {
                    let offset = self.slab.len();
                    self.slab.extend_from_slice(bytes);
                    SlabCell::Binary {
                        start: offset,
                        len: bytes.len(),
                    }
                }
                RawTupleValue::Unchanged => previous
                    .and_then(|prev| self.cells.get(prev.start + index).copied())
                    .ok_or_else(|| {
                        cdc_error(
                            "decode",
                            "unchanged TOAST value cannot be reconstructed without a complete old row",
                        )
                    })?,
            };
            self.cells.push(cell);
        }
        Ok(TupleSlice {
            start,
            len: raw.len(),
        })
    }

    fn append_key_from(&mut self, relation: &Relation, source: TupleSlice) -> Option<TupleSlice> {
        if !relation.columns.iter().any(|column| column.key) {
            return None;
        }
        let start = self.cells.len();
        self.cells.reserve(relation.columns.len());
        for (index, column) in relation.columns.iter().enumerate() {
            let cell = if column.key {
                self.cells
                    .get(source.start + index)
                    .copied()
                    .unwrap_or(SlabCell::Null)
            } else {
                SlabCell::Null
            };
            self.cells.push(cell);
        }
        Some(TupleSlice {
            start,
            len: relation.columns.len(),
        })
    }
}

struct Change {
    operation: Operation,
    relation: Arc<Relation>,
    key: Option<TupleSlice>,
    before: Option<TupleSlice>,
    after: Option<TupleSlice>,
}

impl Change {
    fn encoded_bytes(&self, cells: &[SlabCell]) -> Result<usize> {
        [
            tuple_encoded_bytes(cells, self.key)?,
            tuple_encoded_bytes(cells, self.before)?,
            tuple_encoded_bytes(cells, self.after)?,
            self.relation.name.len(),
            self.operation.as_str().len(),
        ]
        .into_iter()
        .try_fold(0_usize, |total, bytes| {
            total
                .checked_add(bytes)
                .ok_or_else(|| cdc_error("bounds", "change byte count exhausted usize"))
        })
    }
}

fn tuple_encoded_bytes(cells: &[SlabCell], slice: Option<TupleSlice>) -> Result<usize> {
    let Some(slice) = slice else {
        return Ok(0);
    };
    cells[slice.start..slice.start + slice.len]
        .iter()
        .try_fold(0_usize, |total, cell| {
            total
                .checked_add(cell.encoded_bytes())
                .ok_or_else(|| cdc_error("bounds", "tuple byte count exhausted usize"))
        })
}

#[derive(Clone, Copy)]
enum Operation {
    Insert,
    Update,
    Delete,
}

impl Operation {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Insert => "insert",
            Self::Update => "update",
            Self::Delete => "delete",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RawTupleValue<'a> {
    Null,
    Unchanged,
    Text(&'a [u8]),
    Binary(&'a [u8]),
}

struct Decoder<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Decoder<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn byte(&mut self) -> Result<u8> {
        let value = self
            .bytes
            .get(self.offset)
            .copied()
            .ok_or_else(|| cdc_error("decode", "truncated pgoutput message"))?;
        self.offset += 1;
        Ok(value)
    }

    fn expect(&mut self, expected: u8, field: &str) -> Result<()> {
        let actual = self.byte()?;
        if actual != expected {
            return Err(cdc_error(
                "decode",
                format!("{field} has tag {actual:#x}, expected {expected:#x}"),
            ));
        }
        Ok(())
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_be_bytes(self.take_array()?))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(self.take_array()?))
    }

    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_be_bytes(self.take_array()?))
    }

    fn take_array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let bytes = self.take(N)?;
        bytes
            .try_into()
            .map_err(|_| cdc_error("decode", "truncated pgoutput integer"))
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .offset
            .checked_add(len)
            .ok_or_else(|| cdc_error("decode", "pgoutput length overflow"))?;
        let value = self
            .bytes
            .get(self.offset..end)
            .ok_or_else(|| cdc_error("decode", "truncated pgoutput payload"))?;
        self.offset = end;
        Ok(value)
    }

    fn string(&mut self) -> Result<String> {
        let tail = self
            .bytes
            .get(self.offset..)
            .ok_or_else(|| cdc_error("decode", "truncated pgoutput string"))?;
        let len = tail
            .iter()
            .position(|byte| *byte == 0)
            .ok_or_else(|| cdc_error("decode", "unterminated pgoutput string"))?;
        let value = std::str::from_utf8(&tail[..len])
            .map_err(|_| cdc_error("decode", "pgoutput identifier is not UTF-8"))?
            .to_string();
        self.offset += len + 1;
        Ok(value)
    }

    // Relation decoding is an exhaustive, bounds-checked wire parser kept
    // contiguous so a partially decoded schema can never escape.
    // #lizard forgives
    fn relation(&mut self) -> Result<Relation> {
        let id = self.u32()?;
        let namespace = self.string()?;
        let name = self.string()?;
        let replica_identity = self.byte()?;
        let count = usize::from(self.u16()?);
        let columns = (0..count)
            .map(|_| {
                let flags = self.byte()?;
                let name = self.string()?;
                let oid = self.u32()?;
                let _type_modifier = self.i32()?;
                let pg_type = PgType::from_oid(oid).ok_or_else(|| {
                    cdc_error("schema", format!("unknown PostgreSQL type OID {oid}"))
                })?;
                arrow_data_type(&pg_type)
                    .map_err(|error| cdc_error("schema", error.to_string()))?;
                Ok(RelationColumn {
                    name,
                    key: flags & 1 == 1,
                    pg_type,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Relation {
            id,
            namespace,
            name,
            replica_identity,
            columns,
        })
    }

    fn tuple_bytes(&mut self) -> Result<&'a [u8]> {
        let len = usize::try_from(self.i32()?)
            .map_err(|_| cdc_error("decode", "negative tuple value length"))?;
        self.take(len)
    }

    fn tuple_value(&mut self) -> Result<RawTupleValue<'a>> {
        match self.byte()? {
            b'n' => Ok(RawTupleValue::Null),
            b'u' => Ok(RawTupleValue::Unchanged),
            b't' => Ok(RawTupleValue::Text(self.tuple_bytes()?)),
            b'b' => Ok(RawTupleValue::Binary(self.tuple_bytes()?)),
            other => Err(cdc_error(
                "decode",
                format!("unknown tuple value tag {other:#x}"),
            )),
        }
    }

    fn tuple(&mut self, width: usize) -> Result<Vec<RawTupleValue<'a>>> {
        let count = usize::from(self.u16()?);
        if count != width {
            return Err(cdc_error(
                "decode",
                "tuple width disagrees with its relation schema",
            ));
        }
        (0..count).map(|_| self.tuple_value()).collect()
    }

    fn finish(&self) -> Result<()> {
        if self.offset != self.bytes.len() {
            return Err(cdc_error("decode", "pgoutput message has trailing bytes"));
        }
        Ok(())
    }
}

fn bounded_transaction_records(
    transaction: &Transaction,
    commit_lsn: u64,
    commit_time_unix_micros: i64,
    max_batch_rows: u64,
    max_batch_bytes: u64,
) -> Result<Vec<RecordBatch>> {
    let row_limit = usize::try_from(max_batch_rows)
        .map_err(|_| cdc_error("bounds", "max_batch_rows does not fit this platform"))?;
    let mut ranges = (0..transaction.changes.len())
        .step_by(row_limit)
        .map(|start| (start, (start + row_limit).min(transaction.changes.len())))
        .collect::<VecDeque<_>>();
    let mut records = Vec::new();
    while let Some((start, end)) = ranges.pop_front() {
        let record = transaction_record_batch(
            transaction,
            &transaction.changes[start..end],
            commit_lsn,
            commit_time_unix_micros,
        )?;
        let bytes = u64::try_from(record.get_array_memory_size()).unwrap_or(u64::MAX);
        if bytes > max_batch_bytes {
            if end - start == 1 {
                return Err(cdc_error("bounds", "one CDC row exceeds max_batch_bytes"));
            }
            let middle = start + (end - start) / 2;
            ranges.push_front((middle, end));
            ranges.push_front((start, middle));
        } else {
            records.push(record);
        }
    }
    Ok(records)
}

fn transaction_record_batch(
    transaction: &Transaction,
    changes: &[Change],
    commit_lsn: u64,
    commit_time_unix_micros: i64,
) -> Result<RecordBatch> {
    let relation = changes
        .first()
        .map(|change| Arc::clone(&change.relation))
        .ok_or_else(|| cdc_error("decode", "empty transaction cannot build a batch"))?;
    if changes
        .iter()
        .any(|change| change.relation.as_ref() != relation.as_ref())
    {
        return Err(cdc_error(
            "schema",
            "one transaction changed multiple relation schemas",
        ));
    }
    let nested_fields = relation
        .columns
        .iter()
        .map(|column| {
            arrow_data_type(&column.pg_type)
                .map(|data_type| Arc::new(Field::new(&column.name, data_type, true)))
                .map_err(|error| cdc_error("schema", error.to_string()))
        })
        .collect::<Result<Vec<_>>>()?;
    let nested_fields = Fields::from(nested_fields);
    let operations = StringArray::from(
        changes
            .iter()
            .map(|change| change.operation.as_str())
            .collect::<Vec<_>>(),
    );
    let relations = StringArray::from(vec![relation.name.as_str(); changes.len()]);
    let xids = UInt32Array::from(vec![transaction.xid; changes.len()]);
    let lsns = UInt64Array::from(vec![commit_lsn; changes.len()]);
    let times = TimestampMicrosecondArray::from(vec![commit_time_unix_micros; changes.len()])
        .with_timezone("UTC");
    let key = change_struct_array(
        &relation,
        &nested_fields,
        &transaction.slab,
        &transaction.cells,
        changes.iter().map(|change| change.key),
    )?;
    let before = change_struct_array(
        &relation,
        &nested_fields,
        &transaction.slab,
        &transaction.cells,
        changes.iter().map(|change| change.before),
    )?;
    let after = change_struct_array(
        &relation,
        &nested_fields,
        &transaction.slab,
        &transaction.cells,
        changes.iter().map(|change| change.after),
    )?;
    let schema = cdc_event_schema(nested_fields);
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(operations),
            Arc::new(relations),
            Arc::new(xids),
            Arc::new(lsns),
            Arc::new(times),
            Arc::new(key),
            Arc::new(before),
            Arc::new(after),
        ],
    )
    .map_err(|error| cdc_error("batch", error.to_string()))
}

fn change_struct_array(
    relation: &Relation,
    fields: &Fields,
    slab: &[u8],
    cells: &[SlabCell],
    rows: impl Iterator<Item = Option<TupleSlice>>,
) -> Result<StructArray> {
    let rows = rows.collect::<Vec<_>>();
    let validity = NullBuffer::from(rows.iter().map(Option::is_some).collect::<Vec<_>>());
    let mut values = Vec::with_capacity(rows.len());
    let mut arrays = Vec::with_capacity(relation.columns.len());
    for (index, column) in relation.columns.iter().enumerate() {
        values.clear();
        for row in &rows {
            let cell = row
                .and_then(|slice| (index < slice.len).then(|| cells[slice.start + index]))
                .and_then(|cell| cell.as_ref(slab));
            values.push(cell);
        }
        arrays.push(cdc_column_array(column, &values)?);
    }
    StructArray::try_new(fields.clone(), arrays, Some(validity))
        .map_err(|error| cdc_error("batch", error.to_string()))
}

fn cdc_column_array(column: &RelationColumn, values: &[Option<CellRef<'_>>]) -> Result<ArrayRef> {
    match column.pg_type {
        PgType::BOOL
        | PgType::INT2
        | PgType::INT4
        | PgType::INT8
        | PgType::FLOAT4
        | PgType::FLOAT8 => cdc_scalar_array(column, values),
        PgType::TEXT
        | PgType::VARCHAR
        | PgType::BPCHAR
        | PgType::NAME
        | PgType::JSON
        | PgType::JSONB
        | PgType::NUMERIC
        | PgType::BYTEA => cdc_text_or_bytes_array(column, values),
        PgType::DATE | PgType::TIMESTAMP | PgType::TIMESTAMPTZ | PgType::UUID => {
            cdc_temporal_or_uuid_array(column, values)
        }
        ref other => Err(cdc_error(
            "schema",
            format!("unsupported PostgreSQL type {}", other.name()),
        )),
    }
}

fn cdc_scalar_array(column: &RelationColumn, values: &[Option<CellRef<'_>>]) -> Result<ArrayRef> {
    let name = &column.name;
    match column.pg_type {
        PgType::BOOL => cdc_bool_array(values),
        PgType::INT2 => cdc_prim_array::<Int16Array, i16, 2>(name, values, i16::from_be_bytes),
        PgType::INT4 => cdc_prim_array::<Int32Array, i32, 4>(name, values, i32::from_be_bytes),
        PgType::INT8 => cdc_prim_array::<Int64Array, i64, 8>(name, values, i64::from_be_bytes),
        PgType::FLOAT4 => cdc_prim_array::<Float32Array, f32, 4>(name, values, f32::from_be_bytes),
        _ => cdc_prim_array::<Float64Array, f64, 8>(name, values, f64::from_be_bytes),
    }
}

fn cdc_text_or_bytes_array(
    column: &RelationColumn,
    values: &[Option<CellRef<'_>>],
) -> Result<ArrayRef> {
    match column.pg_type {
        PgType::TEXT | PgType::VARCHAR | PgType::BPCHAR | PgType::NAME | PgType::JSON => {
            cdc_text_array(values)
        }
        PgType::JSONB => cdc_jsonb_array(values),
        PgType::NUMERIC => cdc_numeric_array(values),
        _ => cdc_bytea_array(values),
    }
}

fn cdc_temporal_or_uuid_array(
    column: &RelationColumn,
    values: &[Option<CellRef<'_>>],
) -> Result<ArrayRef> {
    match column.pg_type {
        PgType::DATE => cdc_date_array(values),
        PgType::TIMESTAMP => cdc_timestamp_array(values, false),
        PgType::TIMESTAMPTZ => cdc_timestamp_array(values, true),
        _ => cdc_uuid_array(values),
    }
}

fn borrow_utf8(bytes: &[u8]) -> Result<&str> {
    std::str::from_utf8(bytes).map_err(|_| cdc_error("decode", "text tuple value is not UTF-8"))
}

fn fixed_be<const N: usize>(bytes: &[u8], kind: &str) -> Result<[u8; N]> {
    bytes
        .try_into()
        .map_err(|_| cdc_error("decode", format!("invalid binary {kind} tuple length")))
}

fn cdc_bool_array(values: &[Option<CellRef<'_>>]) -> Result<ArrayRef> {
    let mut out = Vec::with_capacity(values.len());
    for cell in values {
        let parsed = match cell {
            None => None,
            Some(CellRef::Text(bytes)) => Some(parse_bool_text(borrow_utf8(bytes)?)?),
            Some(CellRef::Binary([0])) => Some(false),
            Some(CellRef::Binary([1])) => Some(true),
            Some(CellRef::Binary(_)) => {
                return Err(cdc_error("decode", "invalid binary boolean tuple value"));
            }
        };
        out.push(parsed);
    }
    Ok(Arc::new(BooleanArray::from(out)))
}

fn parse_bool_text(value: &str) -> Result<bool> {
    match value {
        "t" | "true" => Ok(true),
        "f" | "false" => Ok(false),
        _ => Err(cdc_error("decode", "invalid boolean tuple value")),
    }
}

fn cdc_prim_array<A, T, const N: usize>(
    name: &str,
    values: &[Option<CellRef<'_>>],
    from_be: fn([u8; N]) -> T,
) -> Result<ArrayRef>
where
    A: From<Vec<Option<T>>> + arrow::array::Array + 'static,
    T: std::str::FromStr,
{
    let mut out = Vec::with_capacity(values.len());
    for cell in values {
        let parsed = match cell {
            None => None,
            Some(CellRef::Text(bytes)) => {
                let value = borrow_utf8(bytes)?.parse::<T>().map_err(|_| {
                    cdc_error("decode", format!("column {name:?} has an invalid value"))
                })?;
                Some(value)
            }
            Some(CellRef::Binary(bytes)) => Some(from_be(fixed_be(bytes, name)?)),
        };
        out.push(parsed);
    }
    Ok(Arc::new(A::from(out)))
}

fn cdc_text_array(values: &[Option<CellRef<'_>>]) -> Result<ArrayRef> {
    let mut builder = StringBuilder::with_capacity(values.len(), values.len().saturating_mul(16));
    for cell in values {
        match cell {
            None => builder.append_null(),
            Some(CellRef::Text(bytes) | CellRef::Binary(bytes)) => {
                builder.append_value(borrow_utf8(bytes)?);
            }
        }
    }
    Ok(Arc::new(builder.finish()))
}

fn cdc_jsonb_array(values: &[Option<CellRef<'_>>]) -> Result<ArrayRef> {
    let mut builder = StringBuilder::with_capacity(values.len(), values.len().saturating_mul(32));
    for cell in values {
        match cell {
            None => builder.append_null(),
            Some(CellRef::Text(bytes)) => builder.append_value(borrow_utf8(bytes)?),
            Some(CellRef::Binary([1, rest @ ..])) => builder.append_value(borrow_utf8(rest)?),
            Some(CellRef::Binary(_)) => {
                return Err(cdc_error(
                    "decode",
                    "unsupported binary jsonb version in pgoutput tuple",
                ));
            }
        }
    }
    Ok(Arc::new(builder.finish()))
}

fn cdc_numeric_array(values: &[Option<CellRef<'_>>]) -> Result<ArrayRef> {
    let mut builder = StringBuilder::with_capacity(values.len(), values.len().saturating_mul(16));
    let mut scratch = String::with_capacity(32);
    for cell in values {
        match cell {
            None => builder.append_null(),
            Some(CellRef::Text(bytes)) => builder.append_value(borrow_utf8(bytes)?),
            Some(CellRef::Binary(bytes)) => {
                scratch.clear();
                format_pg_binary_numeric(bytes, &mut scratch)?;
                builder.append_value(&scratch);
            }
        }
    }
    Ok(Arc::new(builder.finish()))
}

fn special_pg_numeric_literal(sign: u16, ndigits: usize) -> Option<&'static str> {
    if ndigits != 0 {
        return None;
    }
    match sign {
        0xC000 => Some("NaN"),
        0xD000 => Some("Infinity"),
        0xF000 => Some("-Infinity"),
        _ => None,
    }
}

fn format_pg_binary_numeric(bytes: &[u8], out: &mut String) -> Result<()> {
    if bytes.len() < 8 {
        return Err(cdc_error("decode", "truncated binary numeric header"));
    }
    let ndigits = usize::from(u16::from_be_bytes([bytes[0], bytes[1]]));
    let weight = i16::from_be_bytes([bytes[2], bytes[3]]);
    let sign = u16::from_be_bytes([bytes[4], bytes[5]]);
    let dscale = usize::from(u16::from_be_bytes([bytes[6], bytes[7]]));
    if bytes.len() != 8 + ndigits.saturating_mul(2) || dscale > 0x3FFF {
        return Err(cdc_error("decode", "invalid binary numeric payload"));
    }
    if let Some(literal) = special_pg_numeric_literal(sign, ndigits) {
        out.push_str(literal);
        return Ok(());
    }
    if sign == 0x0000 || sign == 0x4000 {
        return format_finite_pg_numeric(&bytes[8..], ndigits, weight, sign == 0x4000, dscale, out);
    }
    Err(cdc_error("decode", "invalid binary numeric sign"))
}

fn read_numeric_digit(digit_bytes: &[u8], index: usize) -> Result<u16> {
    let offset = index * 2;
    let digit = u16::from_be_bytes([digit_bytes[offset], digit_bytes[offset + 1]]);
    if digit >= 10_000 {
        return Err(cdc_error("decode", "binary numeric digit out of range"));
    }
    Ok(digit)
}

fn format_finite_pg_numeric(
    digit_bytes: &[u8],
    ndigits: usize,
    weight: i16,
    negative: bool,
    dscale: usize,
    out: &mut String,
) -> Result<()> {
    if negative {
        out.push('-');
    }
    for idx in 0..ndigits {
        read_numeric_digit(digit_bytes, idx)?;
    }
    format_pg_numeric_integer(digit_bytes, ndigits, weight, out)?;
    if dscale > 0 {
        format_pg_numeric_fraction(digit_bytes, ndigits, weight, dscale, out)?;
    }
    Ok(())
}

fn checked_numeric_int_groups(weight: i16) -> Result<usize> {
    usize::try_from(weight)
        .ok()
        .and_then(|w| w.checked_add(1))
        .filter(|&g| g <= 32_769)
        .ok_or_else(|| cdc_error("decode", "binary numeric weight out of range"))
}

fn format_pg_numeric_integer(
    digit_bytes: &[u8],
    ndigits: usize,
    weight: i16,
    out: &mut String,
) -> Result<()> {
    use std::fmt::Write as _;
    if weight < 0 || ndigits == 0 {
        out.push('0');
        return Ok(());
    }
    let int_groups = checked_numeric_int_groups(weight)?;
    let _ = write!(out, "{}", read_numeric_digit(digit_bytes, 0)?);
    for idx in 1..int_groups {
        let digit = if idx < ndigits {
            read_numeric_digit(digit_bytes, idx)?
        } else {
            0
        };
        let _ = write!(out, "{digit:04}");
    }
    Ok(())
}

fn push_ascii_zeros(out: &mut String, count: usize) {
    out.extend(std::iter::repeat_n('0', count));
}

fn push_numeric_fraction_group(digit: u16, take: usize, out: &mut String) {
    let chars = [
        b'0' + (digit / 1000) as u8,
        b'0' + ((digit / 100) % 10) as u8,
        b'0' + ((digit / 10) % 10) as u8,
        b'0' + (digit % 10) as u8,
    ];
    for &ch in &chars[..take] {
        out.push(char::from(ch));
    }
}

fn format_pg_numeric_fraction(
    digit_bytes: &[u8],
    ndigits: usize,
    weight: i16,
    dscale: usize,
    out: &mut String,
) -> Result<()> {
    out.push('.');
    let leading_zeros = usize::try_from(-i32::from(weight) - 1)
        .unwrap_or(0)
        .saturating_mul(4)
        .min(dscale);
    push_ascii_zeros(out, leading_zeros);
    let mut remaining = dscale - leading_zeros;
    let start_idx = usize::try_from(weight).map_or(0, |w| w.saturating_add(1));
    for idx in start_idx..ndigits {
        if remaining == 0 {
            break;
        }
        let digit = read_numeric_digit(digit_bytes, idx)?;
        let take = remaining.min(4);
        push_numeric_fraction_group(digit, take, out);
        remaining -= take;
    }
    push_ascii_zeros(out, remaining);
    Ok(())
}

fn cdc_bytea_array(values: &[Option<CellRef<'_>>]) -> Result<ArrayRef> {
    let mut builder = BinaryBuilder::with_capacity(values.len(), values.len().saturating_mul(16));
    for cell in values {
        match cell {
            None => builder.append_null(),
            Some(CellRef::Binary(bytes)) => builder.append_value(bytes),
            Some(CellRef::Text(bytes)) => {
                let hex_str = borrow_utf8(bytes)?
                    .strip_prefix("\\x")
                    .ok_or_else(|| cdc_error("decode", "bytea value is not hex"))?;
                let decoded =
                    hex::decode(hex_str).map_err(|_| cdc_error("decode", "invalid bytea hex"))?;
                builder.append_value(&decoded);
            }
        }
    }
    Ok(Arc::new(builder.finish()))
}

fn cdc_date_array(values: &[Option<CellRef<'_>>]) -> Result<ArrayRef> {
    let mut out = Vec::with_capacity(values.len());
    for cell in values {
        let parsed = match cell {
            None => None,
            Some(CellRef::Text(bytes)) => {
                let date = chrono::NaiveDate::parse_from_str(borrow_utf8(bytes)?, "%Y-%m-%d")
                    .map_err(|_| cdc_error("decode", "invalid date tuple value"))?;
                Some(epoch_days(date))
            }
            Some(CellRef::Binary(bytes)) => {
                let pg_days = i32::from_be_bytes(fixed_be(bytes, "date")?);
                if matches!(pg_days, i32::MIN | i32::MAX) {
                    return Err(cdc_error("decode", "infinite binary date unsupported"));
                }
                let unix_days = pg_days
                    .checked_add(POSTGRES_EPOCH_UNIX_DAYS)
                    .ok_or_else(|| cdc_error("decode", "binary date out of supported range"))?;
                Some(unix_days)
            }
        };
        out.push(parsed);
    }
    Ok(Arc::new(Date32Array::from(out)))
}

fn decode_binary_timestamp(bytes: &[u8]) -> Result<i64> {
    let pg_micros = i64::from_be_bytes(fixed_be(bytes, "timestamp")?);
    if pg_micros == i64::MIN || pg_micros == i64::MAX {
        return Err(cdc_error("decode", "infinite binary timestamp unsupported"));
    }
    pg_micros
        .checked_add(POSTGRES_EPOCH_UNIX_MICROS)
        .ok_or_else(|| cdc_error("decode", "binary timestamp out of range"))
}

fn decode_cdc_timestamp_cell(cell: Option<CellRef<'_>>, with_tz: bool) -> Result<Option<i64>> {
    match cell {
        None => Ok(None),
        Some(CellRef::Text(bytes)) => {
            let text = borrow_utf8(bytes)?;
            let micros = if with_tz {
                parse_timestamptz_text(text)?
            } else {
                parse_timestamp_text(text)?
            };
            Ok(Some(micros))
        }
        Some(CellRef::Binary(bytes)) => decode_binary_timestamp(bytes).map(Some),
    }
}

fn cdc_timestamp_array(values: &[Option<CellRef<'_>>], with_tz: bool) -> Result<ArrayRef> {
    let out: Vec<Option<i64>> = values
        .iter()
        .map(|&cell| decode_cdc_timestamp_cell(cell, with_tz))
        .collect::<Result<_>>()?;
    let array = TimestampMicrosecondArray::from(out);
    if with_tz {
        Ok(Arc::new(array.with_timezone("UTC")))
    } else {
        Ok(Arc::new(array))
    }
}

fn parse_cdc_uuid_cell(cell: Option<CellRef<'_>>) -> Result<Option<[u8; 16]>> {
    match cell {
        None => Ok(None),
        Some(CellRef::Text(bytes)) => {
            let uuid = uuid::Uuid::parse_str(borrow_utf8(bytes)?)
                .map_err(|_| cdc_error("decode", "invalid UUID tuple value"))?;
            Ok(Some(*uuid.as_bytes()))
        }
        Some(CellRef::Binary(bytes)) => fixed_be::<16>(bytes, "uuid").map(Some),
    }
}

fn cdc_uuid_array(values: &[Option<CellRef<'_>>]) -> Result<ArrayRef> {
    let mut builder = FixedSizeBinaryBuilder::with_capacity(values.len(), 16);
    for &cell in values {
        match parse_cdc_uuid_cell(cell)? {
            None => builder.append_null(),
            Some(raw) => builder
                .append_value(raw)
                .map_err(|error| cdc_error("batch", error.to_string()))?,
        }
    }
    Ok(Arc::new(builder.finish()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use pgwire_replication::SslMode;

    #[test]
    fn replication_tls_requires_certificate_verification() {
        let source = cdc_config();
        let full = replication_config(
            "postgresql://user:password@localhost:5432/db?sslmode=verify-full",
            &source,
            0,
            true,
        )
        .unwrap();
        assert_eq!(full.tls.mode, SslMode::VerifyFull);
        assert!(full.binary);
        let required = replication_config(
            "postgresql://user:password@localhost:5432/db?sslmode=require",
            &source,
            0,
            false,
        )
        .unwrap();
        assert_eq!(required.tls.mode, SslMode::VerifyFull);
        assert!(!required.binary);
        let chain = replication_config(
            "postgresql://user:password@localhost:5432/db?sslmode=verify-ca",
            &source,
            0,
            false,
        )
        .unwrap();
        assert_eq!(chain.tls.mode, SslMode::VerifyCa);
        let disabled = replication_config(
            "postgresql://user:password@localhost:5432/db?sslmode=disable",
            &source,
            0,
            true,
        )
        .unwrap();
        assert_eq!(disabled.tls.mode, SslMode::Disable);
        assert!(disabled.binary);
        assert!(
            replication_config(
                "postgresql://user:password@localhost:5432/db?sslmode=prefer",
                &source,
                0,
                false,
            )
            .is_err()
        );
    }

    #[test]
    fn binary_protocol_auto_enables_on_pg14_and_falls_back_cleanly() {
        assert!(resolve_binary_protocol(None, 140_000));
        assert!(resolve_binary_protocol(None, 170_002));
        assert!(!resolve_binary_protocol(None, 130_014));
        assert!(resolve_binary_protocol(Some(true), 140_000));
        assert!(!resolve_binary_protocol(Some(true), 130_014));
        assert!(!resolve_binary_protocol(Some(false), 160_000));
    }

    fn cdc_config() -> PostgresSourceConfig {
        PostgresSourceConfig::from_options(&BTreeMap::from([
            ("table".into(), serde_json::json!("orders")),
            ("mode".into(), serde_json::json!("logical_cdc")),
            ("slot".into(), serde_json::json!("orders_slot")),
            (
                "publication".into(),
                serde_json::json!("orders_publication"),
            ),
            ("slot_policy".into(), serde_json::json!("require_existing")),
            (
                "columns".into(),
                serde_json::json!([
                    {"name": "id", "data_type": "int64", "nullable": false},
                    {"name": "label", "data_type": "string", "nullable": false}
                ]),
            ),
        ]))
        .unwrap()
    }

    // This short constructor is reported as the rest of the nested test module
    // by lizard's Rust parser; keep the false-positive suppression local.
    // #lizard forgives
    fn relation_fixture() -> Relation {
        Relation {
            id: 42,
            namespace: "public".into(),
            name: "orders".into(),
            replica_identity: b'f',
            columns: vec![
                RelationColumn {
                    name: "id".into(),
                    key: true,
                    pg_type: PgType::INT8,
                },
                RelationColumn {
                    name: "label".into(),
                    key: false,
                    pg_type: PgType::TEXT,
                },
            ],
        }
    }

    #[test]
    fn cdc_text_values_cover_the_reviewed_postgresql_matrix() {
        let values: [(PgType, &[u8]); 15] = [
            (PgType::BOOL, b"t"),
            (PgType::INT2, b"-2"),
            (PgType::INT4, b"-3"),
            (PgType::INT8, b"-4"),
            (PgType::FLOAT4, b"1.25"),
            (PgType::FLOAT8, b"2.5"),
            (PgType::TEXT, b"text"),
            (PgType::NUMERIC, b"12.34"),
            (PgType::JSONB, b"{\"ok\":true}"),
            (PgType::BYTEA, b"\\x00ff"),
            (PgType::DATE, b"2026-08-20"),
            (PgType::TIMESTAMP, b"2026-08-20 12:34:56.123"),
            (PgType::TIMESTAMPTZ, b"2026-08-20 12:34:56+00"),
            (PgType::UUID, b"12345678-1234-5678-1234-567812345678"),
            (PgType::VARCHAR, b"varchar"),
        ];
        for (pg_type, value) in values {
            let column = RelationColumn {
                name: "value".into(),
                key: false,
                pg_type,
            };
            assert_eq!(
                cdc_column_array(&column, &[Some(CellRef::Text(value))])
                    .unwrap()
                    .len(),
                1
            );
            assert_eq!(cdc_column_array(&column, &[None]).unwrap().null_count(), 1);
        }

        let boolean = RelationColumn {
            name: "flag".into(),
            key: false,
            pg_type: PgType::BOOL,
        };
        assert!(cdc_column_array(&boolean, &[Some(CellRef::Text(b"maybe"))]).is_err());
    }

    #[test]
    fn test_cdc_date_rejects_both_infinities_in_text_and_binary() {
        for (text, days) in [("-infinity", i32::MIN), ("infinity", i32::MAX)] {
            assert!(cdc_date_array(&[Some(CellRef::Text(text.as_bytes()))]).is_err());
            assert!(cdc_date_array(&[Some(CellRef::Binary(&days.to_be_bytes()))]).is_err());
        }
    }

    #[test]
    fn test_cdc_binary_date_preserves_finite_postgresql_limits() {
        // PostgreSQL accepts Julian days in [0, DATE_END_JULIAN).
        const EPOCH_JULIAN: i32 = 2_451_545;
        const DATE_END_JULIAN: i32 = 2_147_483_494;
        for days in [-EPOCH_JULIAN, -1, 0, 1, DATE_END_JULIAN - 1 - EPOCH_JULIAN] {
            let date = cdc_date_array(&[Some(CellRef::Binary(&days.to_be_bytes()))]).unwrap();
            let date = date.as_any().downcast_ref::<Date32Array>().unwrap();
            assert_eq!(date.value(0), days + POSTGRES_EPOCH_UNIX_DAYS);
        }
    }

    #[test]
    fn cdc_binary_values_and_mixed_cells_decode_all_pg_types() {
        let uuid_bytes = [
            0x12, 0x34, 0x56, 0x78, 0x12, 0x34, 0x56, 0x78, 0x12, 0x34, 0x56, 0x78, 0x12, 0x34,
            0x56, 0x78,
        ];
        let mut jsonb_bin = vec![1_u8];
        jsonb_bin.extend_from_slice(br#"{"ok":true}"#);
        let date_bin = (epoch_days(chrono::NaiveDate::from_ymd_opt(2026, 8, 20).unwrap())
            - POSTGRES_EPOCH_UNIX_DAYS)
            .to_be_bytes();
        let ts_unix = parse_timestamp_text("2026-08-20 12:34:56.123").unwrap();
        let ts_bin = (ts_unix - POSTGRES_EPOCH_UNIX_MICROS).to_be_bytes();
        let tstz_unix = parse_timestamptz_text("2026-08-20 12:34:56+00").unwrap();
        let tstz_bin = (tstz_unix - POSTGRES_EPOCH_UNIX_MICROS).to_be_bytes();

        let cases: [(PgType, &[u8], &[u8]); 14] = [
            (PgType::BOOL, b"t", &[1]),
            (PgType::INT2, b"-2", &(-2_i16).to_be_bytes()),
            (PgType::INT4, b"-3", &(-3_i32).to_be_bytes()),
            (PgType::INT8, b"-4", &(-4_i64).to_be_bytes()),
            (PgType::FLOAT4, b"1.25", &1.25_f32.to_be_bytes()),
            (PgType::FLOAT8, b"2.5", &2.5_f64.to_be_bytes()),
            (PgType::TEXT, b"text", b"text"),
            (PgType::VARCHAR, b"varchar", b"varchar"),
            (PgType::JSON, br#"{"a":1}"#, br#"{"a":1}"#),
            (PgType::JSONB, br#"{"ok":true}"#, &jsonb_bin),
            (PgType::BYTEA, b"\\x00ff", &[0x00, 0xff]),
            (PgType::DATE, b"2026-08-20", &date_bin),
            (PgType::TIMESTAMP, b"2026-08-20 12:34:56.123", &ts_bin),
            (PgType::TIMESTAMPTZ, b"2026-08-20 12:34:56+00", &tstz_bin),
        ];
        for (pg_type, text, bin) in cases {
            let column = RelationColumn {
                name: "v".into(),
                key: false,
                pg_type,
            };
            let mixed = cdc_column_array(
                &column,
                &[Some(CellRef::Text(text)), Some(CellRef::Binary(bin)), None],
            )
            .unwrap();
            assert_eq!(mixed.len(), 3);
            assert_eq!(mixed.null_count(), 1);
            assert_eq!(mixed.slice(0, 1).to_data(), mixed.slice(1, 1).to_data());
        }

        let uuid_col = RelationColumn {
            name: "u".into(),
            key: false,
            pg_type: PgType::UUID,
        };
        let uuid_mixed = cdc_column_array(
            &uuid_col,
            &[
                Some(CellRef::Text(b"12345678-1234-5678-1234-567812345678")),
                Some(CellRef::Binary(&uuid_bytes)),
            ],
        )
        .unwrap();
        assert_eq!(
            uuid_mixed.slice(0, 1).to_data(),
            uuid_mixed.slice(1, 1).to_data()
        );
        // Invalid JSONB version fails closed.
        let jsonb_col = RelationColumn {
            name: "j".into(),
            key: false,
            pg_type: PgType::JSONB,
        };
        assert!(cdc_column_array(&jsonb_col, &[Some(CellRef::Binary(&[2, b'{', b'}']))]).is_err());
    }

    #[test]
    fn binary_pg_numeric_formats_base_10000_and_special_values() {
        let encode = |weight: i16, sign: u16, dscale: u16, digits: &[u16]| -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(&u16::try_from(digits.len()).unwrap().to_be_bytes());
            out.extend_from_slice(&weight.to_be_bytes());
            out.extend_from_slice(&sign.to_be_bytes());
            out.extend_from_slice(&dscale.to_be_bytes());
            for &d in digits {
                out.extend_from_slice(&d.to_be_bytes());
            }
            out
        };
        let cases = [
            (encode(0, 0x0000, 0, &[]), "0"),
            (encode(0, 0x0000, 2, &[]), "0.00"),
            (encode(0, 0x0000, 2, &[12, 3400]), "12.34"),
            (encode(-2, 0x4000, 5, &[5000]), "-0.00005"),
            (encode(2, 0x0000, 2, &[1]), "100000000.00"),
            (encode(-1, 0x4000, 6, &[1234, 5600]), "-0.123456"),
            (encode(0, 0xC000, 0, &[]), "NaN"),
            (encode(0, 0xD000, 0, &[]), "Infinity"),
            (encode(0, 0xF000, 0, &[]), "-Infinity"),
        ];
        let col = RelationColumn {
            name: "n".into(),
            key: false,
            pg_type: PgType::NUMERIC,
        };
        for (wire, expected) in cases {
            let array = cdc_column_array(&col, &[Some(CellRef::Binary(&wire))]).unwrap();
            let strings = array.as_any().downcast_ref::<StringArray>().unwrap();
            assert_eq!(strings.value(0), expected);
        }
        // Reject out-of-range digit (>= 10000).
        let bad = encode(0, 0x0000, 0, &[10_000]);
        assert!(cdc_column_array(&col, &[Some(CellRef::Binary(&bad))]).is_err());
    }

    #[test]
    fn decoder_rejects_truncation_unknown_tags_and_trailing_bytes() {
        assert!(Decoder::new(&[]).byte().is_err());
        assert!(Decoder::new(b"unterminated").string().is_err());

        let mut truncated_bin = Decoder::new(&[0, 1, b'b']);
        assert!(truncated_bin.tuple(1).is_err());
        let mut valid_bin = Decoder::new(&[0, 1, b'b', 0, 0, 0, 2, 0x01, 0x02]);
        assert_eq!(
            valid_bin.tuple(1).unwrap(),
            vec![RawTupleValue::Binary(&[0x01, 0x02])]
        );
        let mut unknown = Decoder::new(&[0, 1, b'x']);
        assert!(unknown.tuple(1).is_err());

        let mut trailing = Decoder::new(&[1, 2]);
        assert_eq!(trailing.byte().unwrap(), 1);
        assert!(trailing.finish().is_err());
    }

    #[test]
    fn unchanged_tuple_values_and_key_from_share_slab_without_duplicating_bytes() {
        let mut tx = Transaction {
            xid: 1,
            final_lsn: 10,
            commit_time_micros: 0,
            slab: Vec::new(),
            cells: Vec::new(),
            changes: Vec::new(),
            buffered_bytes: 0,
        };
        let relation = relation_fixture();
        assert!(
            tx.append_tuple(&[RawTupleValue::Unchanged, RawTupleValue::Null], None)
                .is_err()
        );
        let old = tx
            .append_tuple(
                &[RawTupleValue::Text(b"7"), RawTupleValue::Text(b"big-toast")],
                None,
            )
            .unwrap();
        let slab_after_old = tx.slab.len();
        assert_eq!(slab_after_old, 1 + "big-toast".len());
        let after = tx
            .append_tuple(
                &[
                    RawTupleValue::Binary(&7_i64.to_be_bytes()),
                    RawTupleValue::Unchanged,
                ],
                Some(old),
            )
            .unwrap();
        assert_eq!(tx.slab.len(), slab_after_old + 8);
        let key = tx.append_key_from(&relation, old).unwrap();
        assert_eq!(
            tx.slab.len(),
            slab_after_old + 8,
            "key_from must reference existing slab cells without copying bytes"
        );
        assert_eq!(
            tx.cells[after.start + 1].as_ref(&tx.slab),
            Some(CellRef::Text(b"big-toast"))
        );
        assert_eq!(
            tx.cells[key.start].as_ref(&tx.slab),
            Some(CellRef::Text(b"7"))
        );
    }

    #[test]
    fn frozen_schema_detects_relation_drift() {
        let config = cdc_config();
        let mut relation = relation_fixture();
        validate_relation_schema(&config, &relation).unwrap();
        relation.columns[1].name = "renamed".into();
        assert!(validate_relation_schema(&config, &relation).is_err());
    }

    #[test]
    fn pgoutput_rejects_relation_without_the_preflight_oid() {
        let mut source = PostgresCdcSource::new(cdc_config(), "unused".into()).unwrap();
        source.relation_id = Some(42);
        let mut message = relation_message();
        message[1..5].copy_from_slice(&43_u32.to_be_bytes());
        let error = source
            .decode_change(&message)
            .expect_err("same-named relation with another OID must be rejected");
        assert!(error.to_string().contains("unexpected relation"), "{error}");
    }

    #[test]
    // This is a single wire-format acceptance scenario. Its sequential fixture
    // construction is intentionally kept together for protocol readability.
    // #lizard forgives
    fn relation_and_insert_decode_to_typed_event() {
        let relation = relation_message();
        let mut decoder = Decoder::new(&relation[1..]);
        let relation = decoder.relation().unwrap();
        decoder.finish().unwrap();
        assert_eq!(relation.name, "orders");
        assert_eq!(relation.columns[0].pg_type, PgType::INT8);
        assert!(relation.columns[0].key);

        let insert = insert_message();
        let mut decoder = Decoder::new(&insert[1..]);
        assert_eq!(decoder.u32().unwrap(), 42);
        decoder.expect(b'N', "new").unwrap();
        let values = decoder.tuple(2).unwrap();
        assert_eq!(values[0], RawTupleValue::Text(b"7"));
        assert_eq!(values[1], RawTupleValue::Text(b"book"));
    }

    #[tokio::test]
    async fn cursor_ack_is_monotonic_and_slot_bound() {
        let (tx, mut rx) = watch::channel(0);
        let ack = CdcAcknowledger {
            slot: "orders_slot".into(),
            last_acknowledged: Mutex::new(0),
            durable_lsn_tx: tx,
        };
        let cursor = Cursor::unbound(
            9_u64.to_be_bytes().to_vec(),
            BTreeMap::from([
                ("slot".into(), Value::String("orders_slot".into())),
                ("commit_lsn".into(), Value::from(9)),
            ]),
        )
        .unwrap();
        ack.acknowledge(&cursor).await.unwrap();
        assert!(rx.has_changed().unwrap());
        assert_eq!(*rx.borrow_and_update(), 9);

        let backwards = Cursor::unbound(
            8_u64.to_be_bytes().to_vec(),
            BTreeMap::from([
                ("slot".into(), Value::String("orders_slot".into())),
                ("commit_lsn".into(), Value::from(8)),
            ]),
        )
        .unwrap();
        assert!(ack.acknowledge(&backwards).await.is_err());
    }

    #[test]
    fn exported_slot_row_is_bounded_and_decoded_exactly() {
        let values = [
            "orders_slot",
            "0/16B6A50",
            "00000003-0000001B-1",
            "pgoutput",
        ];
        let mut row = 4_u16.to_be_bytes().to_vec();
        for value in values {
            row.extend_from_slice(&i32::try_from(value.len()).unwrap().to_be_bytes());
            row.extend_from_slice(value.as_bytes());
        }
        let (lsn, snapshot) = parse_slot_export_row(&row).unwrap();
        assert_eq!(lsn, Lsn::parse("0/16B6A50").unwrap().as_u64());
        assert_eq!(snapshot, "00000003-0000001B-1");
        assert!(parse_slot_export_row(&row[..row.len() - 1]).is_err());
    }

    #[tokio::test]
    async fn checkpoint_gate_stays_closed_until_snapshot_transition() {
        let gate = Arc::new(CdcCheckpointGate::new(false));
        let waiting = {
            let gate = Arc::clone(&gate);
            tokio::spawn(async move { gate.wait_ready().await })
        };
        tokio::task::yield_now().await;
        assert!(!waiting.is_finished());
        gate.open();
        waiting.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn committed_transaction_splits_batches_without_opening_the_checkpoint_gate_midway() {
        let config = PostgresSourceConfig::from_options(&BTreeMap::from([
            ("table".into(), serde_json::json!("orders")),
            ("mode".into(), serde_json::json!("logical_cdc")),
            ("slot".into(), serde_json::json!("orders_slot")),
            (
                "publication".into(),
                serde_json::json!("orders_publication"),
            ),
            ("slot_policy".into(), serde_json::json!("require_existing")),
            ("max_batch_rows".into(), serde_json::json!(2)),
            ("max_batch_bytes".into(), serde_json::json!(65536)),
            ("max_transaction_rows".into(), serde_json::json!(10)),
            ("max_transaction_bytes".into(), serde_json::json!(131_072)),
            (
                "columns".into(),
                serde_json::json!([
                    {"name": "id", "data_type": "int64", "nullable": false},
                    {"name": "label", "data_type": "string", "nullable": false}
                ]),
            ),
        ]))
        .unwrap();
        let mut source = PostgresCdcSource::new(config, "unused".into()).unwrap();
        let relation = Arc::new(relation_fixture());
        source.begin_transaction(Lsn::from_u64(9), 7, 1).unwrap();
        assert!(!source.checkpoint_gate.ready.load(Ordering::Acquire));
        for id in 1..=5 {
            let id_bytes = id.to_string().into_bytes();
            let label_bytes = format!("row-{id}").into_bytes();
            let (after, key) = {
                let tx = source.transaction.as_mut().unwrap();
                let after = tx
                    .append_tuple(
                        &[
                            RawTupleValue::Text(&id_bytes),
                            RawTupleValue::Text(&label_bytes),
                        ],
                        None,
                    )
                    .unwrap();
                let key = tx.append_key_from(&relation, after);
                (after, key)
            };
            source
                .push_change(Change {
                    operation: Operation::Insert,
                    relation: Arc::clone(&relation),
                    key,
                    before: None,
                    after: Some(after),
                })
                .unwrap();
        }
        let first = source
            .finish_transaction(Lsn::from_u64(9), Lsn::from_u64(10), 1)
            .unwrap()
            .expect("first batch");
        let SourceEvent::Data { batch, cursor } = first else {
            panic!("transaction emits data")
        };
        assert_eq!(batch.num_rows(), 2);
        assert_eq!(cursor.payload()["commit_lsn"], Value::from(10));
        assert!(!source.checkpoint_gate.ready.load(Ordering::Acquire));

        for expected_rows in [2, 1] {
            let event = source
                .next_committed_transaction()
                .await
                .unwrap()
                .expect("remaining transaction batch");
            let SourceEvent::Data { batch, .. } = event else {
                panic!("transaction emits only data")
            };
            assert_eq!(batch.num_rows(), expected_rows);
            assert!(!source.checkpoint_gate.ready.load(Ordering::Acquire));
        }
        let error = source
            .next_committed_transaction()
            .await
            .expect_err("no network client is installed in the unit test");
        assert!(error.to_string().contains("read before open"), "{error}");
        assert!(source.checkpoint_gate.ready.load(Ordering::Acquire));
    }

    #[test]
    fn cdc_cursor_orders_snapshot_pages_before_later_wal() {
        let first = cdc_cursor("orders_slot", 9, 1, false, false).unwrap();
        assert!(cursor_lsn(&first, "orders_slot").is_err());
        let second = cdc_cursor("orders_slot", 9, 2, true, true).unwrap();
        let wal = cdc_cursor("orders_slot", 10, 0, true, true).unwrap();
        assert!(first.order() < second.order());
        assert!(second.order() < wal.order());
        assert_eq!(cursor_lsn(&second, "orders_slot").unwrap(), 9);
    }

    #[test]
    fn exported_snapshot_name_is_quoted_as_a_literal() {
        assert_eq!(pg_literal("0001-a'b"), "'0001-a''b'");
    }

    fn relation_message() -> Vec<u8> {
        let mut bytes = vec![b'R'];
        bytes.extend_from_slice(&42_u32.to_be_bytes());
        bytes.extend_from_slice(b"public\0orders\0");
        bytes.push(b'd');
        bytes.extend_from_slice(&2_u16.to_be_bytes());
        bytes.push(1);
        bytes.extend_from_slice(b"id\0");
        bytes.extend_from_slice(&20_u32.to_be_bytes());
        bytes.extend_from_slice(&(-1_i32).to_be_bytes());
        bytes.push(0);
        bytes.extend_from_slice(b"label\0");
        bytes.extend_from_slice(&25_u32.to_be_bytes());
        bytes.extend_from_slice(&(-1_i32).to_be_bytes());
        bytes
    }

    fn insert_message() -> Vec<u8> {
        let mut bytes = vec![b'I'];
        bytes.extend_from_slice(&42_u32.to_be_bytes());
        bytes.push(b'N');
        bytes.extend_from_slice(&2_u16.to_be_bytes());
        for value in [b"7".as_slice(), b"book".as_slice()] {
            bytes.push(b't');
            bytes.extend_from_slice(&i32::try_from(value.len()).unwrap().to_be_bytes());
            bytes.extend_from_slice(value);
        }
        bytes
    }
}
