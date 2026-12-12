use bytes::Bytes;
use calc_flow::{Epoch, JsonMap, Result};
use object_store::path::Path;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{super::failure, Config, storage::Object};

const LAYOUT: u8 = 1;
pub(super) const MAX_MANIFEST_BYTES: usize = 64 * 1024;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Part {
    pub(super) key: String,
    pub(super) object: Object,
    pub(super) sha256: String,
    pub(super) rows: usize,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Manifest {
    format_version: u8,
    target: String,
    lineage: String,
    epoch: Epoch,
    pub(super) rows: usize,
    pub(super) parts: Vec<Part>,
}

impl Manifest {
    pub(super) fn new(epoch: Epoch, config: &Config) -> Self {
        Self {
            format_version: LAYOUT,
            target: config.target.clone(),
            lineage: config.lineage.clone(),
            epoch,
            rows: 0,
            parts: Vec::new(),
        }
    }

    pub(super) fn decode(evidence: &JsonMap, epoch: Epoch, config: &Config) -> Result<Self> {
        let parts = evidence.get("parts").and_then(serde_json::Value::as_array);
        if parts.is_none_or(|parts| parts.len() > config.max_parts) {
            return Err(failure(
                "recover",
                "S3 manifest exceeds its part count bound",
            ));
        }
        let manifest: Self = serde_json::to_value(evidence)
            .and_then(serde_json::from_value)
            .map_err(|_| failure("recover", "invalid S3 manifest evidence"))?;
        manifest.validate(epoch, config)?;
        manifest.encode()?;
        Ok(manifest)
    }

    pub(super) fn encode(&self) -> Result<Bytes> {
        let bytes = serde_json::to_vec(self)
            .map_err(|_| failure("pre_commit", "cannot encode S3 manifest"))?;
        if bytes.len() > MAX_MANIFEST_BYTES {
            return Err(failure(
                "pre_commit",
                "S3 manifest exceeds the recovery evidence bound",
            ));
        }
        Ok(Bytes::from(bytes))
    }

    pub(super) fn evidence(&self) -> Result<JsonMap> {
        serde_json::from_slice(&self.encode()?)
            .map_err(|_| failure("pre_commit", "cannot encode S3 checkpoint evidence"))
    }

    fn validate(&self, epoch: Epoch, config: &Config) -> Result<()> {
        if self.format_version != LAYOUT
            || self.epoch != epoch
            || self.target != config.target
            || self.lineage != config.lineage
        {
            return Err(failure(
                "recover",
                "S3 manifest evidence names a different target, lineage, or epoch",
            ));
        }
        config.check_epoch_budget(self.parts.len(), self.bytes())?;
        if self.rows
            != self
                .parts
                .iter()
                .map(|part| part.rows)
                .fold(0, usize::saturating_add)
        {
            return Err(failure(
                "recover",
                "S3 manifest row count differs from its parts",
            ));
        }
        self.validate_parts(epoch, config)
    }

    fn validate_parts(&self, epoch: Epoch, config: &Config) -> Result<()> {
        for (index, part) in self.parts.iter().enumerate() {
            part.validate(epoch, index, config)?;
        }
        Ok(())
    }

    pub(super) fn bytes(&self) -> usize {
        self.parts
            .iter()
            .map(|part| part.object.bytes)
            .fold(0, usize::saturating_add)
    }
}

impl Part {
    fn validate(&self, epoch: Epoch, index: usize, config: &Config) -> Result<()> {
        if !valid_digest(&self.sha256)
            || self.key != part_path(&config.prefix, epoch, index, &self.sha256).as_ref()
        {
            return Err(failure(
                "recover",
                "S3 manifest part key differs from its content identity",
            ));
        }
        if self.rows == 0
            || self.rows > config.max_part_rows
            || !self.object.valid(config.max_part_bytes)
        {
            return Err(failure(
                "recover",
                "S3 manifest part exceeds supported recovery bounds",
            ));
        }
        Ok(())
    }
}

fn valid_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

pub(super) fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub(super) fn manifest_path(prefix: &Path, epoch: Epoch) -> Path {
    prefix
        .clone()
        .join("epochs")
        .join(format!("{:020}", epoch.as_u64()))
        .join("manifest.json")
}

pub(super) fn part_path(prefix: &Path, epoch: Epoch, index: usize, sha256: &str) -> Path {
    prefix
        .clone()
        .join("parts")
        .join(format!("{:020}", epoch.as_u64()))
        .join(format!("{index:04}-{sha256}.parquet"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_manifest_rejects_evidence_above_the_runtime_ceiling() {
        let manifest = Manifest {
            format_version: LAYOUT,
            target: "target".into(),
            lineage: "x".repeat(64 * 1024),
            epoch: Epoch::INITIAL,
            rows: 0,
            parts: Vec::new(),
        };
        let error = manifest.evidence().unwrap_err();
        assert!(error.to_string().contains("recovery evidence bound"));
    }
}
