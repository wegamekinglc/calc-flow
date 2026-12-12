use super::super::cursor::FIRST_BINLOG_OFFSET;
use super::{Event, EventKind, MIN_EVENT_BYTES, ProtocolResult};

pub(super) const ROTATE: u8 = 4;
pub(super) const FORMAT_DESCRIPTION: u8 = 15;
const EVENT_HEADER: usize = 19;
const CHECKSUM_BYTES: usize = 4;

struct Frame<'a> {
    kind: u8,
    end: u32,
    body: &'a [u8],
    wire_bytes: usize,
}

fn frame(packet: &[u8]) -> ProtocolResult<Frame<'_>> {
    let Some((&0, event)) = packet.split_first() else {
        return Err("MySQL dump returned an error, EOF, or invalid status");
    };
    let (covered, checksum) = event
        .split_last_chunk::<CHECKSUM_BYTES>()
        .ok_or("short MySQL binlog checksum")?;
    let (header, body) = covered
        .split_first_chunk::<EVENT_HEADER>()
        .ok_or("short MySQL binlog event header")?;
    let length = u32::from_le_bytes(
        header[9..13]
            .try_into()
            .map_err(|_| "invalid event length")?,
    );
    if length as usize != event.len() {
        return Err("MySQL binlog event length does not match its packet");
    }
    if crc32fast::hash(covered) != u32::from_le_bytes(*checksum) {
        return Err("MySQL binlog CRC32 mismatch");
    }
    let end = u32::from_le_bytes(
        header[13..17]
            .try_into()
            .map_err(|_| "invalid event position")?,
    );
    Ok(Frame {
        kind: header[4],
        end,
        body,
        wire_bytes: event.len(),
    })
}

pub(super) fn check_rotate(packet: &[u8], file: &str, offset: u64) -> ProtocolResult<()> {
    let event = frame(packet)?;
    if event.kind != ROTATE {
        return Err("expected initial synthetic MySQL binlog rotate");
    }
    let (position, name) = rotate_target(event.body)?;
    if position != offset || name != file.as_bytes() || event.end != 0 {
        return Err("MySQL binlog rotate differs from the requested position");
    }
    Ok(())
}

fn rotate_target(body: &[u8]) -> ProtocolResult<(u64, &[u8])> {
    let (position, name) = body
        .split_first_chunk::<8>()
        .ok_or("truncated MySQL binlog rotate")?;
    Ok((u64::from_le_bytes(*position), name))
}

pub(super) fn next_file(file: &str, body: &[u8]) -> ProtocolResult<String> {
    let (offset, name) = rotate_target(body)?;
    let (stem, suffix) = file
        .rsplit_once('.')
        .ok_or("invalid MySQL binlog file name")?;
    let number = suffix
        .parse::<u32>()
        .map_err(|_| "invalid MySQL binlog file number")?;
    if suffix.len() != 6 || number >= 999_999 {
        return Err("MySQL binlog file sequence exhausted or invalid");
    }
    let expected = format!("{stem}.{:06}", number + 1);
    if offset != FIRST_BINLOG_OFFSET || name != expected.as_bytes() {
        return Err("MySQL binlog rotate must start the next consecutive file at byte 4");
    }
    Ok(expected)
}

pub(super) fn check_format(packet: &[u8], offset: u64) -> ProtocolResult<u64> {
    let event = frame(packet)?;
    if !valid_format(&event) {
        return Err("expected MySQL binlog v4 with a 19-byte header and CRC32");
    }
    // A dump within an existing file first sends a synthetic format description
    // with no next position. A dump starting at byte 4 may send its real event.
    if event.end == 0 {
        return Ok(offset);
    }
    if offset == FIRST_BINLOG_OFFSET {
        return physical_end(&event, offset);
    }
    Err("unexpected MySQL binlog format position")
}

fn valid_format(event: &Frame<'_>) -> bool {
    event.kind == FORMAT_DESCRIPTION
        && event.body.get(..2) == Some(&[4, 0])
        && event.body.get(56) == Some(&19)
        && event.body.last() == Some(&1)
}

const SUPPORTED_EVENTS: [Option<EventKind>; 41] = {
    let mut kinds = [None; 41];
    kinds[2] = Some(EventKind::Query);
    kinds[4] = Some(EventKind::Rotate);
    kinds[16] = Some(EventKind::Xid);
    kinds[19] = Some(EventKind::TableMap);
    kinds[27] = Some(EventKind::Heartbeat);
    kinds[30] = Some(EventKind::WriteRows);
    kinds[31] = Some(EventKind::UpdateRows);
    kinds[32] = Some(EventKind::DeleteRows);
    kinds[33] = Some(EventKind::Gtid);
    kinds[34] = Some(EventKind::AnonymousGtid);
    kinds[35] = Some(EventKind::PreviousGtids);
    kinds[40] = Some(EventKind::TransactionPayload);
    kinds
};

fn kind(code: u8) -> ProtocolResult<EventKind> {
    SUPPORTED_EVENTS
        .get(usize::from(code))
        .copied()
        .flatten()
        .ok_or("unsupported MySQL binlog event kind")
}

fn physical_end(event: &Frame<'_>, position: u64) -> ProtocolResult<u64> {
    let end = u64::from(event.end);
    if position.checked_add(event.wire_bytes as u64) != Some(end) {
        return Err("MySQL binlog event end does not match its physical byte length");
    }
    Ok(end)
}

fn heartbeat(event: &Frame<'_>, file: &str, position: u64) -> ProtocolResult<u64> {
    if event.body != file.as_bytes() || ![0, position].contains(&u64::from(event.end)) {
        return Err("MySQL replication heartbeat differs from the current file position");
    }
    Ok(position)
}

pub(super) fn admit(mut packet: Vec<u8>, file: &str, position: u64) -> ProtocolResult<Event> {
    let frame = frame(&packet)?;
    let kind = kind(frame.kind)?;
    let end_position = if kind == EventKind::Heartbeat {
        heartbeat(&frame, file, position)?
    } else {
        physical_end(&frame, position)?
    };
    let wire_bytes = frame.wire_bytes;
    packet.copy_within(1 + EVENT_HEADER..1 + wire_bytes - CHECKSUM_BYTES, 0);
    packet.truncate(wire_bytes - MIN_EVENT_BYTES);
    Ok(Event {
        kind,
        bytes: packet,
        end_position,
        wire_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packet(kind: u8, end: u32, body: &[u8]) -> Vec<u8> {
        let mut header = [0u8; EVENT_HEADER];
        header[4] = kind;
        let length = u32::try_from(EVENT_HEADER + body.len() + CHECKSUM_BYTES).unwrap();
        header[9..13].copy_from_slice(&length.to_le_bytes());
        header[13..17].copy_from_slice(&end.to_le_bytes());
        let mut packet = vec![0];
        packet.extend(header);
        packet.extend(body);
        let checksum = crc32fast::hash(&packet[1..]);
        packet.extend(checksum.to_le_bytes());
        packet
    }

    #[test]
    fn test_admission_keeps_opaque_payload_and_checks_contiguous_next_position() {
        let bytes = b"opaque compressed bytes";
        let end = u32::try_from(128 + bytes.len() + MIN_EVENT_BYTES).unwrap();
        let valid = packet(40, end, bytes);
        let record = admit(valid.clone(), "binlog.000001", 128).unwrap();
        assert_eq!(record.kind, EventKind::TransactionPayload);
        assert_eq!(record.bytes, bytes);
        let debug = format!("{record:?}");
        assert!(debug.contains(&format!("body_bytes: {}", bytes.len())));
        assert!(!debug.contains(&format!("{bytes:?}")));
        assert_eq!(record.end_position, u64::from(end));
        assert_eq!(record.wire_bytes, valid.len() - 1);
        assert!(admit(valid.clone(), "binlog.000001", 127).is_err());

        let mut corrupted = valid;
        corrupted[EVENT_HEADER + 1] ^= 1;
        assert_eq!(
            admit(corrupted, "binlog.000001", 128).unwrap_err(),
            "MySQL binlog CRC32 mismatch"
        );
        assert!(admit(packet(99, end, bytes), "binlog.000001", 128).is_err());
    }

    #[test]
    fn test_fake_rotate_requires_the_exact_opened_file_and_offset() {
        let file = "binlog.000012";
        let body = rotate_body(128, file);
        let packet = packet(ROTATE, 0, &body);
        assert!(check_rotate(&packet, file, 128).is_ok());
        assert!(check_rotate(&packet, file, 127).is_err());
        assert!(check_rotate(&packet, "binlog.000013", 128).is_err());
        assert!(admit(packet, file, 128).is_err());
    }

    fn rotate_body(offset: u64, file: &str) -> Vec<u8> {
        let mut body = offset.to_le_bytes().to_vec();
        body.extend(file.as_bytes());
        body
    }

    #[test]
    fn test_live_rotate_must_end_at_the_next_physical_position_in_the_old_file() {
        let file = "mysql-bin.000009";
        let body = rotate_body(4, "mysql-bin.000010");
        let end = u32::try_from(128 + MIN_EVENT_BYTES + body.len()).unwrap();
        let live = packet(ROTATE, end, &body);
        assert!(check_rotate(&live, "mysql-bin.000010", 4).is_err());
        assert!(admit(live.clone(), file, 127).is_err());
        assert!(admit(packet(ROTATE, 0, &body), file, 128).is_err());
        let event = admit(live, file, 128).unwrap();
        assert_eq!(event.kind, EventKind::Rotate);
        assert_eq!(next_file(file, &event.bytes).unwrap(), "mysql-bin.000010");
    }

    #[test]
    fn test_rotation_rejects_gaps_rewinds_and_noncanonical_targets() {
        let file = "binlog.000009";
        for target in [
            "binlog.000009",
            "binlog.000008",
            "binlog.000011",
            "other.000010",
            "binlog.10",
            "binlog.00001x",
            "binlog.000010\0",
        ] {
            assert!(
                next_file(file, &rotate_body(4, target)).is_err(),
                "{target}"
            );
        }
        assert!(next_file(file, &rotate_body(5, "binlog.000010")).is_err());
        assert!(next_file(file, &[4; 7]).is_err());
        assert!(next_file("binlog.999999", &rotate_body(4, "binlog.1000000")).is_err());
    }

    #[test]
    fn test_format_and_heartbeats_cannot_advance_an_unrelated_position() {
        let mut fde = [0; 58];
        fde[0] = 4;
        fde[56] = 19;
        fde[57] = 1;
        assert_eq!(
            check_format(&packet(FORMAT_DESCRIPTION, 0, &fde), 128),
            Ok(128)
        );
        let end = u32::try_from(4 + MIN_EVENT_BYTES + fde.len()).unwrap();
        assert_eq!(
            check_format(&packet(FORMAT_DESCRIPTION, end, &fde), 4),
            Ok(u64::from(end))
        );
        assert!(check_format(&packet(FORMAT_DESCRIPTION, end, &fde), 128).is_err());
        fde[57] = 0;
        assert!(check_format(&packet(FORMAT_DESCRIPTION, end, &fde), 4).is_err());
        assert!(check_format(&packet(FORMAT_DESCRIPTION, 0, &fde), 128).is_err());

        let body = b"binlog.000012";
        let heartbeat = admit(packet(27, 128, body), "binlog.000012", 128).unwrap();
        assert_eq!(heartbeat.kind, EventKind::Heartbeat);
        assert_eq!(heartbeat.end_position, 128);
        assert!(admit(packet(27, 129, body), "binlog.000012", 128).is_err());
        assert!(admit(packet(27, 128, body), "binlog.000013", 128).is_err());
    }
}
