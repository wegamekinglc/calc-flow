use mysql_common::binlog::{
    consts::BinlogVersion,
    events::{Event, FormatDescriptionEvent, QueryEvent},
};

use super::DECODED_LIMIT;
use crate::{Change, Image, Outcome, require};

pub(super) const TABLE: &str = "calc_flow_bounded_binlog_probe";
pub(super) const MAX_CHANGES: usize = 64;
const MAX_EVENTS: usize = 256;
const MAX_TEXT_BYTES: usize = 256;
const HEADER_BYTES: usize = 19;

#[derive(Debug)]
pub(super) struct Committed {
    pub(super) cut: u64,
    pub(super) changes: Vec<Change>,
}

pub(super) struct CommitGate {
    cut: u64,
}

impl CommitGate {
    pub(super) fn new(cut: u64) -> Self {
        Self { cut }
    }

    pub(super) fn committed_cut(&self) -> u64 {
        self.cut
    }

    pub(super) fn commit(&mut self, decoded: &[u8], outer_end: u64) -> Outcome<Committed> {
        require(outer_end > self.cut, "outer commit position must advance")?;
        let changes = collect(decoded)?;
        // The caller can only obtain the typed images and new position together
        // after the entire transaction has validated through its terminal XID.
        self.cut = outer_end;
        Ok(Committed {
            cut: outer_end,
            changes,
        })
    }
}

struct Frame<'a> {
    kind: u8,
    raw: &'a [u8],
}

impl<'a> Frame<'a> {
    fn next(input: &mut &'a [u8]) -> Outcome<Self> {
        let (header, _) = input
            .split_first_chunk::<HEADER_BYTES>()
            .ok_or("truncated inner event header")?;
        let mut size_bytes = &header[9..13];
        let size = u32::from_le_bytes(take(&mut size_bytes)?) as usize;
        require(size >= HEADER_BYTES, "invalid inner event length")?;
        let (raw, rest) = input
            .split_at_checked(size)
            .ok_or("inner event length exceeds transaction")?;
        *input = rest;
        Ok(Self {
            kind: header[4],
            raw,
        })
    }

    fn body(&self) -> &'a [u8] {
        &self.raw[HEADER_BYTES..]
    }
}

fn collect(mut decoded: &[u8]) -> Outcome<Vec<Change>> {
    require(
        decoded.len() as u64 <= DECODED_LIMIT,
        "inner transaction byte budget exceeded",
    )?;
    begin(Frame::next(&mut decoded)?)?;
    let mut pending = Pending::default();
    for _ in 1..MAX_EVENTS {
        let frame = next_before_xid(&mut decoded)?;
        if frame.kind == 16 {
            return pending.finish(frame.body(), decoded);
        }
        pending.push(frame)?;
    }
    Err("inner transaction event budget exceeded".into())
}

fn next_before_xid<'a>(decoded: &mut &'a [u8]) -> Outcome<Frame<'a>> {
    require(!decoded.is_empty(), "transaction ended before XID")?;
    Frame::next(decoded)
}

fn begin(frame: Frame<'_>) -> Outcome<()> {
    require(frame.kind == 2, "transaction must start with a BEGIN query")?;
    // mysql_common only sees a complete v4 QUERY_EVENT that passed the
    // envelope length and overall decoded-byte budgets. Compressed inner
    // Query events have no CRC32 footer.
    let format = FormatDescriptionEvent::new(BinlogVersion::Version4);
    let event = Event::read(&format, frame.raw)?;
    let query = event.read_event::<QueryEvent<'_>>()?;
    require(
        query.query_raw() == b"BEGIN",
        "only BEGIN query is admitted",
    )
}

#[derive(Default)]
struct Pending {
    table: Option<u64>,
    changes: Vec<Change>,
}

impl Pending {
    fn push(&mut self, frame: Frame<'_>) -> Outcome<()> {
        match frame.kind {
            19 => self.map(frame.body()),
            30..=32 => self.rows(frame.kind, frame.body()),
            2 => Err("DDL or an unexpected query inside the transaction".into()),
            _ => Err(format!("unsupported inner event type {}", frame.kind).into()),
        }
    }

    fn map(&mut self, body: &[u8]) -> Outcome<()> {
        require(
            self.table.is_none(),
            "replaced table map before end of statement",
        )?;
        self.table = Some(validate_map(body)?);
        Ok(())
    }

    fn rows(&mut self, kind: u8, mut body: &[u8]) -> Outcome<()> {
        let table = self.table.ok_or("row event without its table map")?;
        let statement_end = row_header(kind, table, &mut body)?;
        require(!body.is_empty(), "empty row event")?;
        while !body.is_empty() {
            require(
                self.changes.len() < MAX_CHANGES,
                "row change budget exceeded",
            )?;
            self.changes.push(change(kind, &mut body)?);
        }
        if statement_end {
            self.table = None;
        }
        Ok(())
    }

    fn finish(self, xid: &[u8], rest: &[u8]) -> Outcome<Vec<Change>> {
        require(
            rest.is_empty(),
            "XID must terminate the complete transaction",
        )?;
        require(xid.len() == 8, "invalid inner XID length")?;
        require(
            self.table.is_none() && !self.changes.is_empty(),
            "XID followed an incomplete or empty statement",
        )?;
        Ok(self.changes)
    }
}

fn validate_map(mut input: &[u8]) -> Outcome<u64> {
    let id = map_table(&mut input)?;
    // 2 columns: LONGLONG and BLOB/TEXT with a two-byte length prefix
    // and no nullable columns. Optional metadata distinguishes semantics.
    let layout: [u8; 6] = take(&mut input)?;
    require(
        layout == [2, 8, 252, 1, 2, 0],
        "unsupported MySQL table column layout",
    )?;
    validate_metadata(input)?;
    Ok(id)
}

fn map_table(input: &mut &[u8]) -> Outcome<u64> {
    let id = table_id(input)?;
    let flags = u16::from_le_bytes(take(input)?);
    require(flags == 1, "unsupported table map flags")?;
    require(name(input)? == b"calcflow", "table map database differs")?;
    require(name(input)? == TABLE.as_bytes(), "unexpected table map")?;
    Ok(id)
}

fn name<'a>(input: &mut &'a [u8]) -> Outcome<&'a [u8]> {
    let [length] = take(input)?;
    let (name, rest) = input
        .split_at_checked(usize::from(length))
        .ok_or("truncated table map name")?;
    *input = rest;
    require(take(input)? == [0], "unterminated table map name")?;
    Ok(name)
}

fn validate_metadata(mut input: &[u8]) -> Outcome<()> {
    let mut seen = 0;
    while !input.is_empty() {
        let [kind, length] = take(&mut input)?;
        let (data, rest) = input
            .split_at_checked(usize::from(length))
            .ok_or("truncated table metadata length")?;
        let (bit, expected) = metadata_field(kind)?;
        require(
            seen & bit == 0 && data == expected,
            "duplicate or changed table schema metadata",
        )?;
        seen |= bit;
        input = rest;
    }
    require(
        seen == 31,
        "full unsigned key, UTF-8, and column metadata are required",
    )
}

fn metadata_field(kind: u8) -> Outcome<(u8, &'static [u8])> {
    match kind {
        // unsigned first column, utf8mb4_0900_ai_ci, names, simple primary
        // key at index zero and two visible columns from MySQL FULL metadata.
        1 => Ok((1, &[0x80])),
        2 => Ok((2, &[0xfc, 0xff, 0])),
        4 => Ok((4, b"\x02id\x07payload")),
        8 => Ok((8, &[0])),
        12 => Ok((16, &[0xc0])),
        _ => Err("unsupported table schema metadata".into()),
    }
}

fn row_header(kind: u8, table: u64, body: &mut &[u8]) -> Outcome<bool> {
    require(
        table_id(body)? == table,
        "row table id differs from its map",
    )?;
    let flags = u16::from_le_bytes(take(body)?);
    require(flags & !1 == 0, "unsupported row event flags")?;
    row_layout(kind, body)?;
    Ok(flags == 1)
}

fn row_layout(kind: u8, body: &mut &[u8]) -> Outcome<()> {
    // (extra-data length 2, without extensions), followed by two columns.
    require(
        take(body)? == [2, 0, 2],
        "unsupported row layout or extra metadata",
    )?;
    check_columns(body)?;
    if kind == 31 {
        check_columns(body)?;
    }
    Ok(())
}

fn check_columns(body: &mut &[u8]) -> Outcome<()> {
    let [bitmap] = take(body)?;
    require(bitmap & 3 == 3, "row event lacks a full image")
}

fn change(kind: u8, body: &mut &[u8]) -> Outcome<Change> {
    match kind {
        30 => Ok((None, Some(image(body)?))),
        31 => Ok((Some(image(body)?), Some(image(body)?))),
        32 => Ok((Some(image(body)?), None)),
        _ => Err("unsupported row-event type".into()),
    }
}

fn image(body: &mut &[u8]) -> Outcome<Image> {
    let [null] = take(body)?;
    require(null & 3 == 0, "null values are outside the probe schema")?;
    let id = u64::from_le_bytes(take(body)?);
    let len = usize::from(u16::from_le_bytes(take(body)?));
    require(
        len <= MAX_TEXT_BYTES,
        "row text exceeds the image byte budget",
    )?;
    let (text, rest) = body.split_at_checked(len).ok_or("truncated row value")?;
    let text = std::str::from_utf8(text)?.to_owned();
    *body = rest;
    Ok((id, text))
}

fn table_id(input: &mut &[u8]) -> Outcome<u64> {
    let [a, b, c, d, e, f] = take(input)?;
    let id = u64::from_le_bytes([a, b, c, d, e, f, 0, 0]);
    require(id > 0, "invalid zero table id")?;
    Ok(id)
}

fn take<const N: usize>(input: &mut &[u8]) -> Outcome<[u8; N]> {
    let (bytes, rest) = input
        .split_first_chunk::<N>()
        .ok_or("truncated inner event body")?;
    *input = rest;
    Ok(*bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    // MySQL 8.4.13 CRC32/Zstandard fixture. The inner bytes have no checksum
    // trailer. Its SQL inserts two rows, updates id 1, and deletes id 2.
    const REAL: &[u8] = include_bytes!("fixtures/mysql84-compressed-iud.bin");
    const PREVIOUS: u64 = 694;
    const COMMIT: u64 = 1036;
    const QUERY_END: usize = 75;
    const TABLE_MAP_END: usize = 177;
    const INSERT_END: usize = 242;
    const XID_BYTES: usize = 27;

    fn expected() -> Vec<Change> {
        vec![
            (None, Some((1, "old".into()))),
            (None, Some((2, "untouched".into()))),
            (Some((1, "old".into())), Some((1, "new".into()))),
            (Some((2, "untouched".into())), None),
        ]
    }

    #[test]
    fn real_inner_payload_releases_ordered_changes_and_outer_cursor_at_xid() {
        let mut gate = CommitGate::new(PREVIOUS);
        let batch = gate.commit(REAL, COMMIT).unwrap();
        assert_eq!(batch.changes, expected());
        assert_eq!((batch.cut, gate.committed_cut()), (COMMIT, COMMIT));
    }

    #[test]
    fn drop_after_real_rows_and_before_xid_preserves_the_replay_cut() {
        let saved = {
            let mut gate = CommitGate::new(PREVIOUS);
            let error = gate
                .commit(&REAL[..REAL.len() - XID_BYTES], COMMIT)
                .unwrap_err();
            assert!(error.to_string().contains("XID"), "{error}");
            gate.committed_cut()
        };
        assert_eq!(saved, PREVIOUS);
        let mut restored = CommitGate::new(saved);
        assert_eq!(restored.commit(REAL, COMMIT).unwrap().changes, expected());
    }

    #[test]
    fn malformed_frames_or_missing_map_leave_the_commit_cut_unchanged() {
        let mut undersized = REAL.to_vec();
        undersized[9..13].copy_from_slice(&18_u32.to_le_bytes());
        let mut oversize = REAL.to_vec();
        oversize[9..13].copy_from_slice(&u32::MAX.to_le_bytes());
        let no_map = [&REAL[..QUERY_END], &REAL[TABLE_MAP_END..]].concat();
        let tail = [REAL, &[1]].concat();
        for (bytes, reason) in [
            (undersized, "inner event length"),
            (oversize, "inner event length"),
            (no_map, "table map"),
            (tail, "XID must terminate"),
        ] {
            let mut gate = CommitGate::new(PREVIOUS);
            let error = gate.commit(&bytes, COMMIT).unwrap_err();
            assert!(error.to_string().contains(reason), "{error}");
            assert_eq!(gate.committed_cut(), PREVIOUS);
        }
    }

    #[test]
    fn changed_schema_partial_images_and_excess_text_fail_before_commit() {
        let mut signed = REAL.to_vec();
        let metadata = signed
            .windows(5)
            .position(|bytes| bytes == [1, 1, 0x80, 2, 3])
            .unwrap();
        signed[metadata + 2] = 0;
        let mut partial = REAL.to_vec();
        partial[TABLE_MAP_END + HEADER_BYTES + 11] = 1;
        let mut text = REAL.to_vec();
        let length = TABLE_MAP_END + HEADER_BYTES + 12 + 1 + 8;
        text[length..length + 2].copy_from_slice(&257_u16.to_le_bytes());
        for (bytes, reason) in [
            (signed, "schema metadata"),
            (partial, "full image"),
            (text, "image byte budget"),
        ] {
            let mut gate = CommitGate::new(PREVIOUS);
            let error = gate.commit(&bytes, COMMIT).unwrap_err();
            assert!(error.to_string().contains(reason), "{error}");
            assert_eq!(gate.committed_cut(), PREVIOUS);
        }
    }

    #[test]
    fn ddl_and_accumulated_row_budget_fail_the_whole_transaction() {
        let mut ddl = REAL.to_vec();
        ddl[QUERY_END - 5..QUERY_END].copy_from_slice(b"ALTER");
        let large = [
            &REAL[..QUERY_END],
            &REAL[QUERY_END..INSERT_END].repeat(33),
            &REAL[REAL.len() - XID_BYTES..],
        ]
        .concat();
        for (bytes, reason) in [(ddl, "only BEGIN"), (large, "row change budget")] {
            let mut gate = CommitGate::new(PREVIOUS);
            let error = gate.commit(&bytes, COMMIT).unwrap_err();
            assert!(error.to_string().contains(reason), "{error}");
            assert_eq!(gate.committed_cut(), PREVIOUS);
        }
    }
}
