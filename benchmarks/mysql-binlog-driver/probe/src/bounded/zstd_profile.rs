use std::time::Instant;

use mysql_async::{BinlogStream, Opts, binlog::events::EventData};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{DECODED_LIMIT, decompress, event::Payload};
use crate::{Outcome, Position, next_event, require, stream};

pub(super) const MAX_WINDOW_LOG: u32 = 21;

pub(super) struct Expansion {
    sha256: String,
    bytes: usize,
    pub(super) elapsed_ns: u128,
}

impl Expansion {
    pub(super) fn verify(&self, oracle: &str, decoded: u64) -> Outcome<()> {
        require(
            self.sha256 == oracle && self.bytes as u64 == decoded,
            "bounded Zstandard output differs from independently decoded fixture bytes",
        )
    }

    pub(super) fn evidence(&self) -> Value {
        json!({"decoded_sha256": self.sha256, "decoded_bytes": self.bytes,
            "decode_elapsed_ns": self.elapsed_ns, "max_window_log":MAX_WINDOW_LOG})
    }
}

pub(super) fn expand(payload: &Payload<'_>) -> Outcome<Expansion> {
    let begin = Instant::now();
    let decoded = decompress::decode(
        payload.raw,
        payload.decoded,
        usize::try_from(DECODED_LIMIT)?,
        MAX_WINDOW_LOG,
    )?;
    let elapsed_ns = begin.elapsed().as_nanos();
    Ok(Expansion {
        sha256: digest(&decoded),
        bytes: decoded.len(),
        elapsed_ns,
    })
}

pub(super) async fn oracle(opts: &Opts, cut: &Position, expected: u64) -> Outcome<String> {
    let mut reader = stream(opts, cut).await?;
    let result = trusted_fixture_digest(&mut reader, expected).await;
    let cleanup = reader.close().await;
    let digest = result?;
    cleanup?;
    Ok(digest)
}

async fn trusted_fixture_digest(reader: &mut BinlogStream, expected: u64) -> Outcome<String> {
    // The oracle only sees the independently verified small SQL fixture.
    for _ in 0..8 {
        let event = next_event(reader).await?;
        if let Some(EventData::TransactionPayloadEvent(payload)) = event.read_data()? {
            require(
                payload.uncompressed_size() == expected && expected <= DECODED_LIMIT,
                "oracle fixture exceeded its verified decoded byte bound",
            )?;
            let decoded = payload.danger_decompress();
            require(
                decoded.len() as u64 == expected,
                "oracle expansion length differed",
            )?;
            return Ok(digest(&decoded));
        }
    }
    Err("oracle did not observe the fixture payload".into())
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
