use mysql_common::constants::StatusFlags;

use super::{ProtocolResult, connect::Connection};

const IDENTITY_QUERY: &[u8] = b"\x03SELECT @@server_uuid";

pub(super) async fn verify(connection: &mut Connection, expected: &str) -> ProtocolResult<()> {
    connection.command(IDENTITY_QUERY).await?;
    header(connection).await?;
    let response = connection.control_packet().await?;
    verify_row(&response, expected)?;
    eof(&connection.control_packet().await?)
}

async fn header(connection: &mut Connection) -> ProtocolResult<()> {
    if connection.control_packet().await? != [1] {
        return Err("MySQL server identity query did not return one column");
    }
    column(&connection.control_packet().await?)?;
    eof(&connection.control_packet().await?)
}

fn column(mut packet: &[u8]) -> ProtocolResult<()> {
    let catalog = short_field(&mut packet)?;
    let name = column_name(&mut packet)?;
    if catalog != b"def"
        || name != b"@@server_uuid"
        || !matches!(packet, [12, ..] if packet.len() == 13)
    {
        return Err("unexpected MySQL server identity column metadata");
    }
    Ok(())
}

fn column_name<'a>(packet: &mut &'a [u8]) -> ProtocolResult<&'a [u8]> {
    for _ in 0..3 {
        short_field(packet)?;
    }
    let name = short_field(packet)?;
    short_field(packet)?;
    Ok(name)
}

fn short_field<'a>(packet: &mut &'a [u8]) -> ProtocolResult<&'a [u8]> {
    let Some((&length @ 0..=250, bytes)) = packet.split_first() else {
        return Err("invalid MySQL server identity result field");
    };
    let (field, tail) = bytes
        .split_at_checked(usize::from(length))
        .ok_or("truncated MySQL server identity result field")?;
    *packet = tail;
    Ok(field)
}

fn verify_row(response: &[u8], expected: &str) -> ProtocolResult<()> {
    let Some((&36, uuid)) = response.split_first() else {
        return Err("invalid MySQL server UUID response");
    };
    if !valid_uuid(uuid) || !uuid.eq_ignore_ascii_case(expected.as_bytes()) {
        return Err("unexpected MySQL replication server UUID");
    }
    Ok(())
}

pub(super) fn valid_uuid(uuid: &[u8]) -> bool {
    let mut groups = uuid.split(|byte| *byte == b'-');
    [8, 4, 4, 4, 12].into_iter().all(|length| {
        groups
            .next()
            .is_some_and(|part| part.len() == length && part.iter().all(u8::is_ascii_hexdigit))
    }) && groups.next().is_none()
}

fn eof(packet: &[u8]) -> ProtocolResult<()> {
    let [0xfe, 0, 0, lo, hi] = packet else {
        return Err("MySQL server identity result did not complete cleanly");
    };
    let flags = StatusFlags::from_bits_truncate(u16::from_le_bytes([*lo, *hi]));
    if flags.contains(StatusFlags::SERVER_MORE_RESULTS_EXISTS) {
        return Err("MySQL server identity query returned extra results");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const UUID: &str = "3e11fa47-71ca-11e1-9e33-c80aa9429562";

    #[test]
    fn test_only_one_well_formed_expected_uuid_is_admitted() {
        let mut row = vec![36];
        row.extend(UUID.as_bytes());
        assert!(verify_row(&row, UUID).is_ok());
        assert!(verify_row(&row, &UUID.to_ascii_uppercase()).is_ok());
        assert!(verify_row(&row, "00000000-0000-0000-0000-000000000000").is_err());
        row.push(b' ');
        assert!(verify_row(&row, UUID).is_err());
        assert!(verify_row(&[0xff], UUID).is_err());
    }

    #[test]
    fn test_identity_result_terminator_rejects_warnings_more_rows_or_error_payload() {
        assert!(eof(&[0xfe, 0, 0, 2, 0]).is_ok());
        assert!(eof(&[0xfe, 1, 0, 2, 0]).is_err());
        assert!(eof(&[0xfe, 0, 0, 8, 0]).is_err());
        assert!(eof(&[0xff, 0, 0, 2, 0]).is_err());
        assert!(eof(UUID.as_bytes()).is_err());
    }
}
