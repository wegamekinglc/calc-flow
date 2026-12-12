// MySQL 8.4 classic-protocol v4 event admission for one CRC32 packet.
// The returned compressed payload is borrowed, and no inflater is created.

type EventResult<T> = Result<T, &'static str>;
pub(super) const ROTATE: u8 = 4;
pub(super) const FORMAT_DESCRIPTION: u8 = 15;
pub(super) const TRANSACTION_PAYLOAD: u8 = 40;
const EVENT_HEADER: usize = 19;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Payload<'a> {
    pub(super) decoded: u64,
    pub(super) raw: &'a [u8],
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Frame<'a> {
    pub(super) kind: u8,
    pub(super) end: u32,
    pub(super) body: &'a [u8],
    pub(super) wire_bytes: usize,
}

pub(super) fn frame(packet: &[u8]) -> EventResult<Frame<'_>> {
    let Some((&0, event)) = packet.split_first() else {
        return Err("MySQL dump returned an error, EOF, or invalid status");
    };
    let (covered, checksum) = event
        .split_last_chunk::<4>()
        .ok_or("short binlog checksum")?;
    let (header, body) = covered
        .split_first_chunk::<EVENT_HEADER>()
        .ok_or("short binlog event header")?;
    let length = u32::from_le_bytes(
        header[9..13]
            .try_into()
            .map_err(|_| "invalid event length")?,
    );
    if length as usize != event.len() {
        return Err("binlog event length does not match the packet");
    }
    if crc32fast::hash(covered) != u32::from_le_bytes(*checksum) {
        return Err("binlog CRC32 mismatch");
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

pub(super) fn payload(mut bytes: &[u8]) -> EventResult<Payload<'_>> {
    let fields = metadata(&mut bytes)?;
    let [Some(length), Some(0), Some(decoded)] = fields else {
        return Err("transaction payload must declare lengths and Zstandard compression");
    };
    if length == 0 || decoded == 0 || length != bytes.len() as u64 {
        return Err("transaction payload length mismatch");
    }
    Ok(Payload {
        decoded,
        raw: bytes,
    })
}

fn metadata(bytes: &mut &[u8]) -> EventResult<[Option<u64>; 3]> {
    let mut fields = [None; 3];
    for _ in 0..fields.len() {
        let field = lenenc(bytes)?;
        let index = match field {
            1..=3 => usize::try_from(field - 1).map_err(|_| "invalid payload field")?,
            _ => return Err("unsupported transaction payload metadata field"),
        };
        parse_field(&mut fields[index], bytes)?;
    }
    if lenenc(bytes)? != 0 {
        return Err("transaction payload metadata must end after three fields");
    }
    Ok(fields)
}

fn parse_field(slot: &mut Option<u64>, bytes: &mut &[u8]) -> EventResult<()> {
    if slot.is_some() {
        return Err("duplicate transaction payload metadata field");
    }
    let size = usize::try_from(lenenc(bytes)?).map_err(|_| "invalid metadata length")?;
    let (mut field, rest) = bytes
        .split_at_checked(size)
        .ok_or("truncated payload metadata field")?;
    let value = lenenc(&mut field)?;
    if !field.is_empty() {
        return Err("transaction payload metadata field length mismatch");
    }
    *slot = Some(value);
    *bytes = rest;
    Ok(())
}

fn lenenc(bytes: &mut &[u8]) -> EventResult<u64> {
    let [tag] = take(bytes)?;
    match tag {
        0..=250 => Ok(u64::from(tag)),
        0xfc => take(bytes).map(|raw| u64::from(u16::from_le_bytes(raw))),
        0xfd => take(bytes).map(|[a, b, c]| u64::from(u32::from_le_bytes([a, b, c, 0]))),
        0xfe => take(bytes).map(u64::from_le_bytes),
        _ => Err("unsupported MySQL length-encoded integer"),
    }
}

fn take<const N: usize>(bytes: &mut &[u8]) -> EventResult<[u8; N]> {
    let (value, rest) = bytes
        .split_first_chunk::<N>()
        .ok_or("truncated payload metadata")?;
    *bytes = rest;
    Ok(*value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_checks_crc_length_and_dump_status_before_returning_data() {
        let mut raw = [0u8; EVENT_HEADER];
        raw[4] = TRANSACTION_PAYLOAD;
        raw[9..13].copy_from_slice(&24u32.to_le_bytes());
        raw[13..17].copy_from_slice(&30u32.to_le_bytes());
        let mut packet = vec![0];
        packet.extend(raw);
        packet.push(0xaa);
        let checksum = crc32fast::hash(&packet[1..]).to_le_bytes();
        packet.extend(checksum);
        let parsed = frame(&packet).unwrap();
        assert_eq!(parsed.body, &[0xaa]);
        assert_eq!(parsed.end, 30);
        packet[EVENT_HEADER + 1] ^= 1;
        assert_eq!(frame(&packet), Err("binlog CRC32 mismatch"));
        packet[10] = 0;
        assert_eq!(
            frame(&packet),
            Err("binlog event length does not match the packet")
        );
        packet[0] = 0xff;
        assert!(frame(&packet).is_err());
    }

    #[test]
    fn transaction_payload_checks_fixed_metadata_before_exposing_raw_bytes() {
        // Algorithm=ZSTD, decoded=4096, declared raw length=3, end, payload.
        let bytes = [2, 1, 0, 3, 3, 0xfc, 0x00, 0x10, 1, 1, 3, 0, 1, 2, 3];
        assert_eq!(
            payload(&bytes),
            Ok(Payload {
                decoded: 4096,
                raw: &[1, 2, 3]
            })
        );
        for mut invalid in [bytes; 5].into_iter().enumerate().map(|(index, mut bad)| {
            match index {
                0 => bad[2] = 17,
                1 => bad[4] = 1,
                2 => bad[8] = 3,
                3 => bad[10] = 2,
                _ => bad[11] = 1,
            }
            bad
        }) {
            assert!(payload(&invalid).is_err(), "{invalid:?}");
            invalid[0] = 99;
            assert!(payload(&invalid).is_err());
        }
    }
}
