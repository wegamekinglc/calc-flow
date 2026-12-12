//! Bounded `MySQL` classic-protocol replication over verified TLS.

mod connect;
mod event;
mod identity;
mod wire;

use std::{fmt, time::Duration};

use calc_flow::Result;

use super::fail;
use connect::Connection;

type ProtocolResult<T> = std::result::Result<T, &'static str>;

const CONTROL_LIMIT: usize = 8192;
const MAX_EVENT_BYTES: usize = 0xff_fffd;
const MIN_EVENT_BYTES: usize = 23;

pub(super) struct FeedOptions<'a> {
    pub(super) host: &'a str,
    pub(super) port: u16,
    pub(super) user: &'a str,
    pub(super) password: &'a str,
    pub(super) database: &'a str,
    pub(super) ca_pem: &'a [u8],
    pub(super) server_id: u32,
    pub(super) expected_uuid: &'a str,
    pub(super) file: &'a str,
    pub(super) offset: u64,
    pub(super) max_event_bytes: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum EventKind {
    Query,
    Rotate,
    Xid,
    TableMap,
    Heartbeat,
    WriteRows,
    UpdateRows,
    DeleteRows,
    Gtid,
    AnonymousGtid,
    PreviousGtids,
    TransactionPayload,
}

pub(super) struct Event {
    pub(super) kind: EventKind,
    pub(super) bytes: Vec<u8>,
    pub(super) end_position: u64,
    pub(super) wire_bytes: usize,
}

pub(super) fn next_file(file: &str, body: &[u8]) -> Result<String> {
    event::next_file(file, body).map_err(|detail| fail("read", detail))
}

impl fmt::Debug for Event {
    fn fmt(&self, format: &mut fmt::Formatter<'_>) -> fmt::Result {
        format
            .debug_struct("Event")
            .field("kind", &self.kind)
            .field("body_bytes", &self.bytes.len())
            .field("end_position", &self.end_position)
            .field("wire_bytes", &self.wire_bytes)
            .finish_non_exhaustive()
    }
}

pub(super) struct Feed {
    connection: Option<Connection>,
    file: String,
    position: u64,
    max_event_bytes: usize,
}

impl Feed {
    pub(super) async fn open(options: FeedOptions<'_>, timeout: Duration) -> Result<Self> {
        let future = Self::connect(options);
        tokio::time::timeout(timeout, future)
            .await
            .map_err(|_| fail("open", "MySQL replication handshake timed out"))?
            .map_err(|detail| fail("open", detail))
    }

    async fn connect(options: FeedOptions<'_>) -> ProtocolResult<Self> {
        validate_cut(&options)?;
        let mut connection = Connection::open(&options).await?;
        connection.start_dump(&options).await?;
        let position = read_preamble(&mut connection, options.file, options.offset).await?;
        Ok(Self {
            connection: Some(connection),
            file: options.file.to_owned(),
            position,
            max_event_bytes: options.max_event_bytes,
        })
    }

    // Dropping this future preserves partial wire reads on the same connection.
    // An error closes the connection and requires reopening at an agreed cut.
    pub(super) async fn next(&mut self) -> Result<Event> {
        let result = self.read_next().await;
        if result.is_err() {
            self.connection = None;
        }
        result.map_err(|detail| fail("read", detail))
    }

    async fn read_next(&mut self) -> ProtocolResult<Event> {
        let conn = self
            .connection
            .as_mut()
            .ok_or("MySQL replication feed is closed")?;
        let packet = conn.next_packet(self.max_event_bytes + 1).await?;
        let event = event::admit(packet, &self.file, self.position)?;
        self.position = event.end_position;
        Ok(event)
    }
}

fn validate_cut(options: &FeedOptions<'_>) -> ProtocolResult<()> {
    validate_position(options.file, options.offset)?;
    if options.server_id == 0 {
        return Err("MySQL replication server ID must be nonzero");
    }
    if !identity::valid_uuid(options.expected_uuid.as_bytes()) {
        return Err("MySQL replication requires a valid expected server UUID");
    }
    if !(MIN_EVENT_BYTES..=MAX_EVENT_BYTES).contains(&options.max_event_bytes) {
        return Err("MySQL replication event limit exceeds classic packet bounds");
    }
    Ok(())
}

fn validate_position(file: &str, offset: u64) -> ProtocolResult<()> {
    let Some((name, number)) = file.rsplit_once('.') else {
        return Err("invalid MySQL binlog file name");
    };
    if name.is_empty()
        || file.len() > 128
        || !name.bytes().all(valid_file_byte)
        || number.is_empty()
        || !number.bytes().all(|byte| byte.is_ascii_digit())
    {
        return Err("invalid MySQL binlog file name");
    }
    if !(4..=u64::from(u32::MAX)).contains(&offset) {
        return Err("invalid MySQL binlog file offset");
    }
    Ok(())
}

fn valid_file_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-')
}

async fn read_preamble(conn: &mut Connection, file: &str, offset: u64) -> ProtocolResult<u64> {
    let packet = conn.next_packet(CONTROL_LIMIT).await?;
    event::check_rotate(&packet, file, offset)?;
    let packet = conn.next_packet(CONTROL_LIMIT).await?;
    event::check_format(&packet, offset)
}
