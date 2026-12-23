mod compressed;
mod rows;

#[cfg(test)]
mod tests;

pub(super) struct Target<'a> {
    pub(super) database: &'a str,
    pub(super) table: &'a str,
    pub(super) primary_key: &'a str,
    pub(super) value_column: &'a str,
    pub(super) max_rows: usize,
    pub(super) max_value_bytes: usize,
    pub(super) max_decoded_bytes: usize,
    pub(super) max_events: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Operation {
    Insert,
    Update,
    Delete,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Image {
    pub(super) id: u64,
    pub(super) text: String,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Change {
    pub(super) op: Operation,
    pub(super) before: Option<Image>,
    pub(super) after: Option<Image>,
}

const EVENT_HEADER: usize = 19;
const QUERY: u8 = 2;
const XID: u8 = 16;
const TABLE_MAP: u8 = 19;
const WRITE_ROWS_V2: u8 = 30;
const UPDATE_ROWS_V2: u8 = 31;
const DELETE_ROWS_V2: u8 = 32;

type DecodeResult<T> = Result<T, &'static str>;

pub(super) struct TransactionDecoder {
    zstd: compressed::ZstdDecompressor,
}

impl TransactionDecoder {
    pub(super) fn new() -> calc_flow::Result<Self> {
        Ok(Self {
            zstd: compressed::ZstdDecompressor::new()
                .map_err(|detail| super::fail("decode", detail))?,
        })
    }

    pub(super) fn decode(
        &mut self,
        event_body: &[u8],
        target: &Target<'_>,
    ) -> calc_flow::Result<Vec<Change>> {
        self.zstd
            .decode(event_body, target.max_decoded_bytes)
            .and_then(|decoded| collect(&decoded, target))
            .map_err(|detail| super::fail("decode", detail))
    }
}

/// Decode the body of one CRC-verified transaction payload event. Pending
/// row changes are returned only after a terminal XID. The caller owns the cut.
#[cfg(test)]
pub(super) fn decode_transaction(
    event_body: &[u8],
    target: &Target<'_>,
) -> calc_flow::Result<Vec<Change>> {
    compressed::decode(event_body, target.max_decoded_bytes)
        .and_then(|decoded| collect(&decoded, target))
        .map_err(|detail| super::fail("decode", detail))
}

#[derive(Clone, Copy)]
struct Frame<'a> {
    kind: u8,
    body: &'a [u8],
}

impl<'a> Frame<'a> {
    fn next(input: &mut &'a [u8]) -> DecodeResult<Self> {
        let (header, _) = input
            .split_first_chunk::<EVENT_HEADER>()
            .ok_or("truncated inner event header")?;
        let mut size_bytes = &header[9..13];
        let size = u32::from_le_bytes(take(&mut size_bytes)?) as usize;
        require(size >= EVENT_HEADER, "invalid inner event length")?;
        let raw = span(input, size, "inner event length exceeds transaction")?;
        Ok(Self {
            kind: header[4],
            body: &raw[EVENT_HEADER..],
        })
    }
}

fn collect(mut decoded: &[u8], target: &Target<'_>) -> DecodeResult<Vec<Change>> {
    begin(Frame::next(&mut decoded)?)?;
    let mut pending = Pending::default();
    for _ in 1..target.max_events {
        require(!decoded.is_empty(), "transaction ended before XID")?;
        let frame = Frame::next(&mut decoded)?;
        if frame.kind == XID {
            return pending.finish(frame.body, decoded);
        }
        pending.push(frame, target)?;
    }
    Err("inner transaction event budget exceeded")
}

fn begin(frame: Frame<'_>) -> DecodeResult<()> {
    require(
        frame.kind == QUERY,
        "transaction must start with a BEGIN query",
    )?;
    // MySQL v4 Query_event post-header: thread, execution duration, database
    // length, error code, and status length. The ignored status and current
    // default database are bounded spans preceding the literal query.
    let mut body = frame.body;
    let header: [u8; 13] = take(&mut body)?;
    let default_db_len = usize::from(header[8]);
    let status_len = usize::from(u16::from_le_bytes([header[11], header[12]]));
    span(
        &mut body,
        status_len + default_db_len,
        "truncated BEGIN query",
    )?;
    require(
        header[9..11] == [0, 0] && body == b"\0BEGIN",
        "only a successful BEGIN query is admitted",
    )
}

#[derive(Default)]
struct Pending {
    active_map: Option<u64>,
    changes: Vec<Change>,
}

impl Pending {
    fn push(&mut self, frame: Frame<'_>, target: &Target<'_>) -> DecodeResult<()> {
        match frame.kind {
            TABLE_MAP => self.map(frame.body, target),
            WRITE_ROWS_V2 => self.rows(Operation::Insert, frame.body, target),
            UPDATE_ROWS_V2 => self.rows(Operation::Update, frame.body, target),
            DELETE_ROWS_V2 => self.rows(Operation::Delete, frame.body, target),
            QUERY => Err("DDL or an unexpected query inside the transaction"),
            _ => Err("unsupported inner MySQL event type"),
        }
    }

    fn map(&mut self, body: &[u8], target: &Target<'_>) -> DecodeResult<()> {
        require(
            self.active_map.is_none(),
            "replaced table map before end of statement",
        )?;
        self.active_map = Some(rows::map(body, target)?);
        Ok(())
    }

    fn rows(&mut self, op: Operation, mut body: &[u8], target: &Target<'_>) -> DecodeResult<()> {
        let table = self.active_map.ok_or("row event without its table map")?;
        let statement_end = rows::header(op, table, &mut body)?;
        require(!body.is_empty(), "empty row event")?;
        self.collect_images(op, body, target)?;
        if statement_end {
            self.active_map = None;
        }
        Ok(())
    }

    fn collect_images(
        &mut self,
        op: Operation,
        mut body: &[u8],
        target: &Target<'_>,
    ) -> DecodeResult<()> {
        while !body.is_empty() {
            require(
                self.changes.len() < target.max_rows,
                "row change budget exceeded",
            )?;
            self.changes
                .push(rows::change(op, &mut body, target.max_value_bytes)?);
        }
        Ok(())
    }

    fn finish(self, xid: &[u8], rest: &[u8]) -> DecodeResult<Vec<Change>> {
        require(
            rest.is_empty(),
            "XID must terminate the complete transaction",
        )?;
        require(xid.len() == 8, "invalid inner XID length")?;
        require(
            self.active_map.is_none() && !self.changes.is_empty(),
            "XID followed an incomplete or empty statement",
        )?;
        Ok(self.changes)
    }
}

fn lenenc(bytes: &mut &[u8]) -> DecodeResult<u64> {
    let [tag] = take(bytes)?;
    match tag {
        0..=250 => Ok(u64::from(tag)),
        0xfc => take(bytes).map(|raw| u64::from(u16::from_le_bytes(raw))),
        0xfd => take(bytes).map(|[a, b, c]| u64::from(u32::from_le_bytes([a, b, c, 0]))),
        0xfe => take(bytes).map(u64::from_le_bytes),
        _ => Err("unsupported MySQL length-encoded integer"),
    }
}

fn take<const N: usize>(bytes: &mut &[u8]) -> DecodeResult<[u8; N]> {
    let (value, rest) = bytes
        .split_first_chunk::<N>()
        .ok_or("truncated MySQL event body")?;
    *bytes = rest;
    Ok(*value)
}

fn span<'a>(bytes: &mut &'a [u8], count: usize, error: &'static str) -> DecodeResult<&'a [u8]> {
    let (value, rest) = bytes.split_at_checked(count).ok_or(error)?;
    *bytes = rest;
    Ok(value)
}

fn require(condition: bool, error: &'static str) -> DecodeResult<()> {
    condition.then_some(()).ok_or(error)
}
