use calc_flow::{Cursor, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::super::failure;

const CURSOR_VERSION: u8 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Position {
    pub(super) group: usize,
    pub(super) row: usize,
}

impl Position {
    fn order(self) -> [u8; 16] {
        let mut order = [0; 16];
        order[..8].copy_from_slice(&(self.group as u64).to_be_bytes());
        order[8..].copy_from_slice(&(self.row as u64).to_be_bytes());
        order
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Record {
    layout: u8,
    key: String,
    version_id: String,
    identity: String,
    row_group: usize,
    row_in_group: usize,
    sequence: u64,
}

pub(super) struct Object {
    key: String,
    version: String,
    identity: String,
}

impl Object {
    pub(super) fn new(key: &str, version: &str, identity: &impl Serialize) -> Result<Self> {
        let bytes = serde_json::to_vec(identity)
            .map_err(|_| failure("open", "invalid S3 object identity"))?;
        Ok(Self {
            key: key.to_owned(),
            version: version.to_owned(),
            identity: format!("{:x}", Sha256::digest(bytes)),
        })
    }

    pub(super) fn restore(&self, cursor: &Cursor) -> Result<(Position, u64)> {
        let record = decode(cursor)?;
        if record.layout != CURSOR_VERSION {
            return Err(failure("open", "unsupported S3 Parquet cursor layout"));
        }
        if record.key != self.key
            || record.version_id != self.version
            || record.identity != self.identity
        {
            return Err(failure(
                "open",
                "S3 Parquet cursor belongs to a different object version or scan configuration",
            ));
        }
        let position = Position {
            group: record.row_group,
            row: record.row_in_group,
        };
        if cursor.order() != position.order() || record.sequence == 0 {
            return Err(failure("open", "invalid S3 Parquet cursor order"));
        }
        Ok((position, record.sequence))
    }

    pub(super) fn capture(&self, position: Position, sequence: u64) -> Result<Cursor> {
        let record = Record {
            layout: CURSOR_VERSION,
            key: self.key.clone(),
            version_id: self.version.clone(),
            identity: self.identity.clone(),
            row_group: position.group,
            row_in_group: position.row,
            sequence,
        };
        let payload = serde_json::to_value(record)
            .and_then(serde_json::from_value)
            .map_err(|_| failure("read", "could not encode S3 Parquet cursor"))?;
        Cursor::unbound(position.order().to_vec(), payload)
    }
}

fn decode(cursor: &Cursor) -> Result<Record> {
    serde_json::to_value(cursor.payload())
        .and_then(serde_json::from_value)
        .map_err(|_| failure("open", "invalid S3 Parquet cursor payload"))
}
