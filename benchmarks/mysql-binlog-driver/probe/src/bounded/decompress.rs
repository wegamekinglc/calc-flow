use std::io::{self, Read};

const ZSTD_MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];

pub(super) fn decode(
    raw: &[u8],
    declared: u64,
    max_output: usize,
    window_log: u32,
) -> io::Result<Vec<u8>> {
    let length = admitted_length(declared, max_output)?;
    validate_frame(raw, window_log)?;
    let mut reader = zstd::stream::read::Decoder::with_buffer(raw)?.single_frame();
    reader.window_log_max(window_log)?;

    // Allocate only the admitted claim. The one-byte probe distinguishes an
    // exact frame from a false small claim without growing the output buffer.
    let mut decoded = vec![0; length];
    reader.read_exact(&mut decoded).map_err(read_error)?;
    if reader.read(&mut [0]).map_err(read_error)? != 0 {
        return Err(invalid("Zstandard output exceeds advertised length"));
    }
    Ok(decoded)
}

fn admitted_length(declared: u64, max_output: usize) -> io::Result<usize> {
    let length = usize::try_from(declared).map_err(|_| invalid("decoded byte limit exceeded"))?;
    if length == 0 || length > max_output {
        return Err(invalid("decoded byte limit exceeded or empty transaction"));
    }
    Ok(length)
}

fn validate_frame(raw: &[u8], window_log: u32) -> io::Result<()> {
    if !raw.starts_with(&ZSTD_MAGIC) {
        return Err(invalid("expected one standard Zstandard frame"));
    }
    let size = zstd_safe::find_frame_compressed_size(raw)
        .map_err(|_| invalid("expected a complete Zstandard frame"))?;
    if size != raw.len() {
        return Err(invalid("trailing bytes or concatenated Zstandard frames"));
    }
    validate_window(raw, window_log)
}

fn validate_window(raw: &[u8], window_log: u32) -> io::Result<()> {
    let limit = 1u64
        .checked_shl(window_log)
        .ok_or_else(|| invalid("invalid decode window budget"))?;
    if frame_window(raw)? > limit {
        return Err(invalid("Zstandard declared decode window exceeds limit"));
    }
    Ok(())
}

fn frame_window(raw: &[u8]) -> io::Result<u64> {
    let descriptor = raw
        .get(ZSTD_MAGIC.len())
        .ok_or_else(|| invalid("missing Zstandard frame header"))?;
    if descriptor & 0x20 != 0 {
        // In a single segment the frame content size is the decode window.
        return zstd_safe::get_frame_content_size(raw)
            .ok()
            .flatten()
            .ok_or_else(|| invalid("single-segment Zstandard frame lacks a content size"));
    }
    let window = raw
        .get(ZSTD_MAGIC.len() + 1)
        .ok_or_else(|| invalid("missing Zstandard window descriptor"))?;
    // RFC 8878 §3.1.1.1.2. Exponent is at most 31, so the shift is < 64.
    let base = 1u64 << (10 + (window >> 3));
    Ok(base + (base / 8) * u64::from(window & 7))
}

fn read_error(error: io::Error) -> io::Error {
    if error.kind() == io::ErrorKind::UnexpectedEof {
        return invalid("Zstandard output is shorter than advertised");
    }
    io::Error::new(
        error.kind(),
        format!("invalid Zstandard frame or decode window: {error}"),
    )
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode(output: &[u8]) -> Vec<u8> {
        zstd::stream::encode_all(output, 3).unwrap()
    }

    fn diagnostic(raw: &[u8], declared: u64) -> String {
        decode(raw, declared, 16 * 1024, 21)
            .unwrap_err()
            .to_string()
    }

    #[test]
    fn standalone_frame_yields_exactly_its_advertised_bytes() {
        let expected = b"bounded MySQL transaction image";
        let raw = encode(expected);
        let decoded = decode(&raw, expected.len() as u64, 1024, 21).unwrap();
        assert_eq!(decoded, expected);
    }

    #[test]
    fn output_cap_applies_even_when_frame_does_not_declare_content_size() {
        let raw = encode(&[b'x'; 4096]);
        assert!(matches!(zstd_safe::get_frame_content_size(&raw), Ok(None)));
        assert!(
            decode(&raw, 4096, 1024, 21)
                .unwrap_err()
                .to_string()
                .contains("decoded byte limit")
        );
        assert!(diagnostic(&raw, 20).contains("exceeds advertised length"));
        assert!(diagnostic(&raw, 8192).contains("shorter than advertised"));
    }

    #[test]
    fn decoder_caps_window_separately_from_output() {
        let raw = encode(&[b'x'; 8192]);
        assert_eq!(decode(&raw, 8192, 16 * 1024, 21).unwrap().len(), 8192);
        assert!(
            decode(&raw, 8192, 16 * 1024, 10)
                .unwrap_err()
                .to_string()
                .contains("decode window")
        );
    }

    #[test]
    fn known_content_size_does_not_bypass_the_independent_window_budget() {
        let contents = [b'x'; 4096];
        let mut frame = zstd::bulk::compress(&contents, 3).unwrap();
        assert_eq!(
            zstd_safe::get_frame_content_size(&frame).unwrap(),
            Some(4096)
        );
        assert_ne!(
            frame[4] & 0x20,
            0,
            "fixture starts with a single-segment frame"
        );
        // The two-byte content size remains in the header after introducing a
        // distinct window descriptor that claims 2 MiB of decode window.
        frame[4] &= !0x20;
        frame.insert(5, (21 - 10) << 3);
        assert_eq!(
            zstd_safe::get_frame_content_size(&frame).unwrap(),
            Some(4096)
        );
        assert_eq!(decode(&frame, 4096, 4096, 21).unwrap(), contents);
        assert!(
            decode(&frame, 4096, 4096, 12)
                .unwrap_err()
                .to_string()
                .contains("decode window")
        );

        // A 4 KiB exponent with a nonzero mantissa also exceeds a 4 KiB budget.
        frame[5] = ((12 - 10) << 3) | 1;
        assert!(
            decode(&frame, 4096, 4096, 12)
                .unwrap_err()
                .to_string()
                .contains("decode window")
        );
        frame[5] &= !1;
        assert_eq!(decode(&frame, 4096, 4096, 12).unwrap(), contents);
    }

    #[test]
    fn rejects_truncated_trailing_concatenated_and_skippable_frames() {
        let raw = encode(b"record");
        assert!(diagnostic(&raw[..raw.len() - 1], 6).contains("complete Zstandard frame"));
        assert!(diagnostic(&[raw.as_slice(), &[0]].concat(), 6).contains("trailing"));
        assert!(diagnostic(&[raw.as_slice(), &raw].concat(), 6).contains("trailing"));
        assert!(
            diagnostic(&[0x50, 0x2a, 0x4d, 0x18, 0, 0, 0, 0], 6)
                .contains("standard Zstandard frame")
        );
    }
}
