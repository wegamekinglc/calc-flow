use super::*;

// MySQL 8.4.13 CRC32/Zstandard fixture copied from the bounded changes probe.
// The compressed event decodes to these inner v4 frames without CRC32 footers.
const REAL: &[u8] = include_bytes!("fixtures/mysql84-compressed-iud.bin");
const QUERY_END: usize = 75;
const TABLE_MAP_END: usize = 177;
const XID_BYTES: usize = 27;

fn target() -> Target<'static> {
    Target {
        database: "calcflow",
        table: "calc_flow_bounded_binlog_probe",
        primary_key: "id",
        value_column: "payload",
        max_rows: 4,
        max_value_bytes: 32,
        max_decoded_bytes: 4096,
        max_events: 8,
    }
}

fn put_lenenc(bytes: &mut Vec<u8>, value: u16) {
    if let Ok(value) = u8::try_from(value)
        && value <= 250
    {
        bytes.push(value);
    } else {
        bytes.push(0xfc);
        bytes.extend(value.to_le_bytes());
    }
}

fn envelope(raw: &[u8], claimed: usize) -> Vec<u8> {
    let mut body = Vec::new();
    for (kind, value) in [(1, raw.len()), (2, 0), (3, claimed)] {
        let mut encoded = Vec::new();
        put_lenenc(&mut encoded, u16::try_from(value).unwrap());
        body.extend([kind, u8::try_from(encoded.len()).unwrap()]);
        body.extend(encoded);
    }
    body.push(0);
    body.extend(raw);
    body
}

fn encode(inner: &[u8]) -> Vec<u8> {
    let frame = zstd::bulk::compress(inner, 3).unwrap();
    envelope(&frame, inner.len())
}

fn change(op: Operation, before: Option<(u64, &str)>, after: Option<(u64, &str)>) -> Change {
    let image = |(id, text): (u64, &str)| Image {
        id,
        text: text.into(),
    };
    Change {
        op,
        before: before.map(image),
        after: after.map(image),
    }
}

#[test]
fn decodes_committed_full_images_in_wire_order() {
    assert_eq!(
        decode_transaction(&encode(REAL), &target()).unwrap(),
        [
            change(Operation::Insert, None, Some((1, "old"))),
            change(Operation::Insert, None, Some((2, "untouched"))),
            change(Operation::Update, Some((1, "old")), Some((1, "new"))),
            change(Operation::Delete, Some((2, "untouched")), None),
        ]
    );
}

fn rejects(inner: &[u8], target: &Target<'_>, reason: &str) {
    let error = decode_transaction(&encode(inner), target)
        .unwrap_err()
        .to_string();
    assert!(error.contains(reason), "{error}");
}

#[test]
fn validates_table_and_column_names_from_the_configured_target() {
    let mut bytes = REAL.to_vec();
    let name = b"\x02id\x07payload";
    for index in REAL
        .windows(name.len())
        .enumerate()
        .filter_map(|(index, bytes)| (bytes == name).then_some(index))
    {
        bytes[index..index + name.len()].copy_from_slice(b"\x02pk\x07message");
    }
    let mut target = target();
    rejects(&bytes, &target, "schema metadata");
    target.primary_key = "pk";
    target.value_column = "message";
    assert_eq!(
        decode_transaction(&encode(&bytes), &target).unwrap().len(),
        4
    );
    target.table = "other_table";
    rejects(&bytes, &target, "table map");
}

#[test]
fn rejects_truncation_and_unknown_events_before_releasing_any_change() {
    rejects(&REAL[..REAL.len() - XID_BYTES], &target(), "before XID");
    let tail = [REAL, &[1]].concat();
    rejects(&tail, &target(), "XID must terminate");
    let no_map = [&REAL[..QUERY_END], &REAL[TABLE_MAP_END..]].concat();
    rejects(&no_map, &target(), "without its table map");
    let mut malformed = REAL.to_vec();
    malformed[TABLE_MAP_END + 9..TABLE_MAP_END + 13].copy_from_slice(&u32::MAX.to_le_bytes());
    rejects(&malformed, &target(), "inner event length");
    let mut unexpected = REAL.to_vec();
    unexpected[TABLE_MAP_END + 4] = 2;
    rejects(&unexpected, &target(), "unexpected query");
}

#[test]
fn requires_complete_images_and_exact_schema_metadata() {
    let mut changed = REAL.to_vec();
    let metadata = changed
        .windows(5)
        .position(|bytes| bytes == [1, 1, 0x80, 2, 3])
        .unwrap();
    changed[metadata + 2] = 0;
    rejects(&changed, &target(), "schema metadata");
    let mut partial = REAL.to_vec();
    partial[TABLE_MAP_END + 19 + 11] = 1;
    rejects(&partial, &target(), "full image");
}

#[test]
fn enforces_row_text_event_and_decoded_byte_limits() {
    let mut limits = target();
    limits.max_rows -= 1;
    rejects(REAL, &limits, "row change budget");
    limits = target();
    limits.max_value_bytes = 3;
    rejects(REAL, &limits, "image byte budget");
    limits = target();
    limits.max_events -= 1;
    rejects(REAL, &limits, "event budget");
    limits = target();
    limits.max_decoded_bytes = REAL.len() - 1;
    rejects(REAL, &limits, "decoded byte limit");
}

#[test]
fn rejects_wrong_zstandard_length_and_additional_frames() {
    let raw = zstd::bulk::compress(REAL, 3).unwrap();
    for (body, reason) in [
        (envelope(&raw, REAL.len() - 1), "exceeds advertised length"),
        (envelope(&raw, REAL.len() + 1), "shorter than advertised"),
        (
            envelope(&[raw.as_slice(), &raw].concat(), REAL.len()),
            "concatenated",
        ),
        (
            envelope(&raw[..raw.len() - 1], REAL.len()),
            "complete Zstandard frame",
        ),
    ] {
        let error = decode_transaction(&body, &target())
            .unwrap_err()
            .to_string();
        assert!(error.contains(reason), "{error}");
    }
}

#[test]
fn known_content_size_does_not_bypass_the_decode_window_cap() {
    let mut frame = zstd::bulk::compress(REAL, 3).unwrap();
    assert_ne!(frame[4] & 0x20, 0);
    frame[4] &= !0x20;
    frame.insert(5, (22 - 10) << 3);
    assert_eq!(
        zstd_safe::get_frame_content_size(&frame).unwrap(),
        Some(REAL.len() as u64)
    );
    let error = decode_transaction(&envelope(&frame, REAL.len()), &target())
        .unwrap_err()
        .to_string();
    assert!(error.contains("declared decode window"), "{error}");
}

#[test]
fn reusable_transaction_decoder_handles_repeated_valid_and_invalid_frames() {
    let mut decoder = TransactionDecoder::new().unwrap();
    let target = target();
    let valid = encode(REAL);
    assert_eq!(decoder.decode(&valid, &target).unwrap().len(), 4);

    let raw = zstd::bulk::compress(REAL, 3).unwrap();
    let oversized = envelope(&raw, REAL.len() - 1);
    assert!(
        decoder
            .decode(&oversized, &target)
            .unwrap_err()
            .to_string()
            .contains("exceeds advertised length")
    );
    let mut corrupt = raw;
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0xff;
    assert!(
        decoder
            .decode(&envelope(&corrupt, REAL.len()), &target)
            .is_err()
    );
    // Reusable DCtx cleanly decodes subsequent valid frames after errors.
    assert_eq!(decoder.decode(&valid, &target).unwrap().len(), 4);
}
