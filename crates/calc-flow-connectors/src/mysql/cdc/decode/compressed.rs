use super::{DecodeResult, lenenc, require, span};

const MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];
const WINDOW_LOG: u32 = 21;

pub(super) struct ZstdDecompressor {
    dctx: zstd_safe::DCtx<'static>,
}

impl ZstdDecompressor {
    pub(super) fn new() -> DecodeResult<Self> {
        let mut dctx = zstd_safe::DCtx::try_create().ok_or("cannot create Zstandard decoder")?;
        dctx.set_parameter(zstd_safe::DParameter::WindowLogMax(WINDOW_LOG))
            .map_err(|_| "cannot set Zstandard decode window")?;
        Ok(Self { dctx })
    }

    pub(super) fn decode(
        &mut self,
        body: &[u8],
        max_decoded_bytes: usize,
    ) -> DecodeResult<Vec<u8>> {
        let (raw, claimed) = payload(body)?;
        let length = admitted_length(claimed, max_decoded_bytes)?;
        validate_frame(raw)?;
        self.decompress_exact(raw, length)
    }

    fn decompress_exact(&mut self, raw: &[u8], length: usize) -> DecodeResult<Vec<u8>> {
        let mut decoded = Vec::with_capacity(length.saturating_add(1));
        match self.dctx.decompress(&mut decoded, raw) {
            Ok(written) if written == length => Ok(decoded),
            Ok(written) if written > length => Err("Zstandard output exceeds advertised length"),
            Ok(_) => Err("Zstandard output is shorter than advertised"),
            Err(code) => Err(classify_zstd_error(code)),
        }
    }
}

#[cfg(test)]
pub(super) fn decode(body: &[u8], max_decoded_bytes: usize) -> DecodeResult<Vec<u8>> {
    ZstdDecompressor::new()?.decode(body, max_decoded_bytes)
}

fn classify_zstd_error(code: usize) -> &'static str {
    if zstd_safe::get_error_name(code).contains("too small") {
        return "Zstandard output exceeds advertised length";
    }
    "invalid Zstandard frame or decode window"
}

fn payload(mut bytes: &[u8]) -> DecodeResult<(&[u8], u64)> {
    let [Some(compressed), Some(0), Some(decoded)] = metadata(&mut bytes)? else {
        return Err("transaction payload must declare lengths and Zstandard compression");
    };
    require(
        compressed != 0 && compressed == bytes.len() as u64,
        "transaction payload length mismatch",
    )?;
    Ok((bytes, decoded))
}

fn metadata(bytes: &mut &[u8]) -> DecodeResult<[Option<u64>; 3]> {
    let mut fields = [None; 3];
    for _ in 0..fields.len() {
        let field = lenenc(bytes)?;
        let index = field_index(field)?;
        parse_field(&mut fields[index], bytes)?;
    }
    require(
        lenenc(bytes)? == 0,
        "transaction payload metadata must end after three fields",
    )?;
    Ok(fields)
}

fn field_index(field: u64) -> DecodeResult<usize> {
    match field {
        1 => Ok(0),
        2 => Ok(1),
        3 => Ok(2),
        _ => Err("unsupported transaction payload metadata field"),
    }
}

fn parse_field(slot: &mut Option<u64>, bytes: &mut &[u8]) -> DecodeResult<()> {
    require(
        slot.is_none(),
        "duplicate transaction payload metadata field",
    )?;
    let size = usize::try_from(lenenc(bytes)?).map_err(|_| "invalid payload metadata length")?;
    let mut field = span(bytes, size, "truncated payload metadata field")?;
    let value = lenenc(&mut field)?;
    require(
        field.is_empty(),
        "transaction payload metadata field length mismatch",
    )?;
    *slot = Some(value);
    Ok(())
}

fn admitted_length(claim: u64, cap: usize) -> DecodeResult<usize> {
    let len = usize::try_from(claim).map_err(|_| "decoded byte limit exceeded")?;
    require(
        len != 0 && len <= cap,
        "decoded byte limit exceeded or empty transaction",
    )?;
    Ok(len)
}

fn validate_frame(raw: &[u8]) -> DecodeResult<()> {
    require(
        raw.starts_with(&MAGIC),
        "expected one standard Zstandard frame",
    )?;
    let compressed = zstd_safe::find_frame_compressed_size(raw)
        .map_err(|_| "expected a complete Zstandard frame")?;
    require(
        compressed == raw.len(),
        "trailing bytes or concatenated Zstandard frames",
    )?;
    // Check before creating the native decoder. Its complete-input shortcut
    // for known-size frames can bypass its streaming window limit.
    require(
        frame_window(raw)? <= 1u64 << WINDOW_LOG,
        "Zstandard declared decode window exceeds limit",
    )
}

fn frame_window(raw: &[u8]) -> DecodeResult<u64> {
    let descriptor = raw
        .get(MAGIC.len())
        .ok_or("missing Zstandard frame header")?;
    if descriptor & 0x20 != 0 {
        return zstd_safe::get_frame_content_size(raw)
            .ok()
            .flatten()
            .ok_or("single-segment Zstandard frame lacks a content size");
    }
    let window = raw
        .get(MAGIC.len() + 1)
        .ok_or("missing Zstandard window descriptor")?;
    // RFC 8878 section 3.1.1.1.2 gives the window size from its descriptor.
    let base = 1u64 << (10 + (window >> 3));
    Ok(base + (base / 8) * u64::from(window & 7))
}
