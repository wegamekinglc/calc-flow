use super::{Change, DecodeResult, Image, Operation, Target, lenenc, require, span, take};

pub(super) fn map(mut body: &[u8], target: &Target<'_>) -> DecodeResult<u64> {
    let id = map_target(&mut body, target)?;
    // Two non-nullable columns: LONGLONG and BLOB/TEXT with a two-byte
    // length prefix. Full optional metadata confirms the SQL semantics.
    require(
        take(&mut body)? == [2, 8, 252, 1, 2, 0],
        "unsupported MySQL table column layout",
    )?;
    validate_metadata(body, target)?;
    Ok(id)
}

fn map_target(input: &mut &[u8], target: &Target<'_>) -> DecodeResult<u64> {
    let id = table_id(input)?;
    let flags = u16::from_le_bytes(take(input)?);
    require(flags == 1, "unsupported table map flags")?;
    require(
        name(input)? == target.database.as_bytes(),
        "table map database differs from configured target",
    )?;
    require(
        name(input)? == target.table.as_bytes(),
        "table map differs from configured target",
    )?;
    Ok(id)
}

fn name<'a>(input: &mut &'a [u8]) -> DecodeResult<&'a [u8]> {
    let [length] = take(input)?;
    let name = span(input, usize::from(length), "truncated table map name")?;
    require(take(input)? == [0], "unterminated table map name")?;
    Ok(name)
}

fn validate_metadata(mut input: &[u8], target: &Target<'_>) -> DecodeResult<()> {
    let mut seen = 0;
    while !input.is_empty() {
        let [kind] = take(&mut input)?;
        let bytes = length_prefixed(&mut input)?;
        let (bit, exact) = metadata_field(kind, bytes, target)?;
        require(
            seen & bit == 0 && exact,
            "duplicate or changed table schema metadata",
        )?;
        seen |= bit;
    }
    require(seen == 31, "full table schema metadata is required")
}

fn metadata_field(kind: u8, data: &[u8], target: &Target<'_>) -> DecodeResult<(u8, bool)> {
    // Unsigned first column, utf8mb4_0900_ai_ci, configured names, simple
    // primary key at column zero, and two visible columns.
    match kind {
        1 => Ok((1, data == [0x80])),
        2 => Ok((2, data == [0xfc, 0xff, 0])),
        4 => Ok((4, column_names(data, target)?)),
        8 => Ok((8, data == [0])),
        12 => Ok((16, data == [0xc0])),
        _ => Err("unsupported table schema metadata"),
    }
}

fn column_names(mut input: &[u8], target: &Target<'_>) -> DecodeResult<bool> {
    let key = length_prefixed(&mut input)?;
    let value = length_prefixed(&mut input)?;
    Ok(input.is_empty()
        && key == target.primary_key.as_bytes()
        && value == target.value_column.as_bytes())
}

fn length_prefixed<'a>(input: &mut &'a [u8]) -> DecodeResult<&'a [u8]> {
    let len =
        usize::try_from(lenenc(input)?).map_err(|_| "invalid table schema metadata length")?;
    span(input, len, "truncated table schema metadata")
}

pub(super) fn header(op: Operation, table: u64, body: &mut &[u8]) -> DecodeResult<bool> {
    require(
        table_id(body)? == table,
        "row table id differs from its map",
    )?;
    let flags = u16::from_le_bytes(take(body)?);
    require(flags & !1 == 0, "unsupported row event flags")?;
    row_layout(op, body)?;
    Ok(flags == 1)
}

fn row_layout(op: Operation, body: &mut &[u8]) -> DecodeResult<()> {
    // A V2 row event with no extra data and both configured columns present.
    require(
        take(body)? == [2, 0, 2],
        "unsupported row layout or extra metadata",
    )?;
    check_columns(body)?;
    if op == Operation::Update {
        check_columns(body)?;
    }
    Ok(())
}

fn check_columns(body: &mut &[u8]) -> DecodeResult<()> {
    let [bitmap] = take(body)?;
    require(bitmap & 3 == 3, "row event lacks a full image")
}

pub(super) fn change(
    op: Operation,
    body: &mut &[u8],
    max_value_bytes: usize,
) -> DecodeResult<Change> {
    let (before, after) = match op {
        Operation::Insert => (None, Some(image(body, max_value_bytes)?)),
        Operation::Update => (
            Some(image(body, max_value_bytes)?),
            Some(image(body, max_value_bytes)?),
        ),
        Operation::Delete => (Some(image(body, max_value_bytes)?), None),
    };
    Ok(Change { op, before, after })
}

fn image(body: &mut &[u8], max_value_bytes: usize) -> DecodeResult<Image> {
    let [null] = take(body)?;
    require(
        null.trailing_zeros() >= 2,
        "null values are outside the configured MySQL schema",
    )?;
    let id = u64::from_le_bytes(take(body)?);
    let len = usize::from(u16::from_le_bytes(take(body)?));
    require(
        len <= max_value_bytes,
        "row text exceeds the image byte budget",
    )?;
    let value = span(body, len, "truncated row value")?;
    let text = std::str::from_utf8(value)
        .map_err(|_| "row text is not valid UTF-8")?
        .to_owned();
    Ok(Image { id, text })
}

fn table_id(input: &mut &[u8]) -> DecodeResult<u64> {
    let low: [u8; 6] = take(input)?;
    let mut bytes = [0; 8];
    bytes[..low.len()].copy_from_slice(&low);
    let id = u64::from_le_bytes(bytes);
    require(id > 0, "invalid zero table id")?;
    Ok(id)
}
