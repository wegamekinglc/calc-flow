use async_trait::async_trait;
use calc_flow::{
    Cursor, NativeWatermarkCapability, ReplayPositioning, Result, SourceCapabilities,
    SourceDeliveryCapability, SourceEvent, SourceSchema, StreamSource,
};

use super::{
    super::snapshot_cut::MySqlSnapshotCut,
    batch::{EventBatch, MAX_VALUE_BYTES, schema},
    config::{CdcConfig, Endpoint, MAX_EVENT_BYTES},
    cursor::{FIRST_BINLOG_OFFSET, Position},
    decode::{Target, TransactionDecoder},
    fail,
    transport::{Event, EventKind, Feed, FeedOptions, next_file},
};

const MAX_CHANGES: usize = 64;
const MAX_DECODED_BYTES: usize = 64 * 1024;
const MAX_EVENTS: usize = 256;

pub(super) struct Source {
    config: CdcConfig,
    endpoint: Endpoint,
    initial: Option<SourceEvent>,
    active: Option<Reading>,
}

struct Reading {
    // Private read position. Only publish() can advance the runner's cursor.
    position: Position,
    feed: Option<Feed>,
    expects_payload: bool,
    decoder: TransactionDecoder,
}

impl Source {
    pub(super) fn new(config: CdcConfig, endpoint: Endpoint) -> Self {
        Self {
            config,
            endpoint,
            initial: None,
            active: None,
        }
    }

    async fn capture(&self) -> Result<MySqlSnapshotCut> {
        let mut cut = MySqlSnapshotCut::open_config(
            self.config.snapshot_config(),
            &self.endpoint.url,
            Some(self.endpoint.snapshot_tls()),
        )
        .await?;
        cut.verify_cdc_layout(&self.config.primary_key, &self.config.value_column)
            .await?;
        Ok(cut)
    }

    async fn initial_snapshot(&self) -> Result<(Position, SourceEvent)> {
        let cut = self.capture().await?;
        let position = Position {
            server_uuid: cut.position().server_uuid().into(),
            file: cut.position().file().into(),
            offset: cut.position().offset(),
            sequence: 1,
        };
        let mut scan = cut.into_scan();
        let mut rows = EventBatch::default();
        while let Some(page) = scan.next_batch().await? {
            rows.append_snapshot(&page, &self.config)?;
        }
        let event = publish(rows, &position, &self.config, &self.endpoint)?;
        Ok((position, event))
    }

    async fn restore(&self, cursor: &Cursor) -> Result<Position> {
        let position = Position::decode(cursor, self.config.identity(&self.endpoint))?;
        MySqlSnapshotCut::validate_resume(
            &self.config.snapshot_config(),
            &self.endpoint.url,
            self.endpoint.snapshot_tls(),
            &position.server_uuid,
            &self.config.primary_key,
            &self.config.value_column,
        )
        .await?;
        Ok(position)
    }

    async fn prepare(&self, cursor: Option<&Cursor>) -> Result<(Reading, Option<SourceEvent>)> {
        let (position, initial) = if let Some(cursor) = cursor {
            (self.restore(cursor).await?, None)
        } else {
            let (position, initial) = self.initial_snapshot().await?;
            (position, Some(initial))
        };
        let feed = Reading::connect(&self.config, &self.endpoint, &position).await?;
        let decoder = TransactionDecoder::new()?;
        Ok((
            Reading {
                position,
                feed: Some(feed),
                expects_payload: false,
                decoder,
            },
            initial,
        ))
    }
}

fn publish(
    entries: EventBatch,
    position: &Position,
    config: &CdcConfig,
    endpoint: &Endpoint,
) -> Result<SourceEvent> {
    let batch = entries.seal(position.sequence, config)?;
    let cursor = position.encode(config.identity(endpoint))?;
    Ok(SourceEvent::Data { batch, cursor })
}

impl Reading {
    async fn connect(config: &CdcConfig, endpoint: &Endpoint, position: &Position) -> Result<Feed> {
        let opts = &endpoint.opts;
        Feed::open(
            FeedOptions {
                host: opts.ip_or_hostname(),
                port: opts.tcp_port(),
                user: opts.user().expect("validated user"),
                password: opts.pass().unwrap_or_default(),
                database: endpoint.database(),
                ca_pem: &endpoint.ca,
                server_id: config.server_id,
                expected_uuid: &position.server_uuid,
                file: &position.file,
                offset: position.offset,
                max_event_bytes: MAX_EVENT_BYTES,
            },
            config.timeout,
        )
        .await
    }

    fn rotate(&mut self, body: &[u8], follow: bool) -> Result<()> {
        if !follow {
            return Err(fail(
                "read",
                "MySQL binlog file rotated; a new verified file cut is required",
            ));
        }
        if self.expects_payload {
            return Err(fail("read", "MySQL binlog rotated inside a transaction"));
        }
        self.position.file = next_file(&self.position.file, body)?;
        self.position.offset = FIRST_BINLOG_OFFSET;
        self.feed = None;
        Ok(())
    }

    async fn read_event(&mut self, config: &CdcConfig, endpoint: &Endpoint) -> Result<Event> {
        // Retain the exact target across a cancelled poll. A new dump verifies
        // TLS, the original server UUID, the requested cut and the file format.
        let feed = match &mut self.feed {
            Some(feed) => feed,
            None => self
                .feed
                .insert(Self::connect(config, endpoint, &self.position).await?),
        };
        // Bound a whole packet, including a stalled header or body.
        tokio::time::timeout(config.timeout, feed.next())
            .await
            .map_err(|_| fail("read", "MySQL replication event or heartbeat timed out"))?
    }

    async fn next(&mut self, config: &CdcConfig, endpoint: &Endpoint) -> Result<SourceEvent> {
        loop {
            let event = self.read_event(config, endpoint).await?;
            match event.kind {
                EventKind::Heartbeat => return Ok(SourceEvent::Idle),
                EventKind::Rotate => self.rotate(&event.bytes, config.follow_rotation)?,
                EventKind::TransactionPayload => return self.commit(&event, config, endpoint),
                kind => self.observe_control(kind)?,
            }
        }
    }

    fn observe_control(&mut self, kind: EventKind) -> Result<()> {
        if self.expects_payload {
            return Err(fail(
                "read",
                "missing compressed transaction after its GTID",
            ));
        }
        match kind {
            EventKind::PreviousGtids => Ok(()),
            EventKind::Gtid | EventKind::AnonymousGtid => {
                self.expects_payload = true;
                Ok(())
            }
            _ => Err(fail(
                "read",
                "unsupported event in the compressed CDC stream",
            )),
        }
    }

    fn commit(
        &mut self,
        event: &Event,
        config: &CdcConfig,
        endpoint: &Endpoint,
    ) -> Result<SourceEvent> {
        if !self.expects_payload {
            return Err(fail("read", "compressed transaction is missing its GTID"));
        }
        let target = Target {
            database: endpoint.database(),
            table: &config.table,
            primary_key: &config.primary_key,
            value_column: &config.value_column,
            max_rows: config.max_batch_rows.min(MAX_CHANGES),
            max_value_bytes: MAX_VALUE_BYTES,
            max_decoded_bytes: MAX_DECODED_BYTES,
            max_events: MAX_EVENTS,
        };
        let changes = self.decoder.decode(&event.bytes, &target)?;
        let mut rows = EventBatch::for_changes(&changes);
        rows.append_changes(&changes, config)?;
        let mut next = self.position.clone();
        next.offset = event.end_position;
        next.sequence = next
            .sequence
            .checked_add(1)
            .ok_or_else(|| fail("read", "source sequence overflow"))?;
        let event = publish(rows, &next, config, endpoint)?;
        self.position = next;
        self.expects_payload = false;
        Ok(event)
    }
}

#[async_trait]
impl StreamSource for Source {
    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            replay_positioning: ReplayPositioning::ExactPauseReportAndSeek,
            delivery: SourceDeliveryCapability::Lossless,
            max_batch_rows: self.config.max_batch_rows,
            max_batch_bytes: self.config.max_batch_bytes,
            schema: SourceSchema::Exact(schema()),
            native_watermarks: NativeWatermarkCapability::NeverEmits,
        }
    }

    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        self.close().await?;
        let (active, initial) =
            tokio::time::timeout(self.config.timeout, self.prepare(cursor.as_ref()))
                .await
                .map_err(|_| fail("open", "MySQL CDC startup reached its deadline"))??;
        self.active = Some(active);
        self.initial = initial;
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        if let Some(initial) = self.initial.take() {
            return Ok(Some(initial));
        }
        let active = self
            .active
            .as_mut()
            .ok_or_else(|| fail("read", "source is not open"))?;
        let outcome = active.next(&self.config, &self.endpoint).await;
        if outcome.is_err() {
            self.active = None;
        }
        outcome.map(Some)
    }

    async fn close(&mut self) -> Result<()> {
        self.initial = None;
        self.active = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rotation_cannot_split_a_transaction_or_advance_its_sequence() {
        let position = Position {
            file: "binlog.000001".into(),
            offset: 128,
            server_uuid: "3e11fa47-71ca-11e1-9e33-c80aa9429562".into(),
            sequence: 7,
        };
        let mut body = 4_u64.to_le_bytes().to_vec();
        body.extend(b"binlog.000002");
        for kind in [EventKind::Gtid, EventKind::AnonymousGtid] {
            let mut reading = Reading {
                position: position.clone(),
                feed: None,
                expects_payload: false,
                decoder: TransactionDecoder::new().unwrap(),
            };
            reading.observe_control(kind).unwrap();
            assert!(reading.rotate(&body, true).is_err());
            assert_eq!(reading.position, position);
        }
    }
}
