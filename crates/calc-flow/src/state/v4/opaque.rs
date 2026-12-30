//! Opaque v4 adapters for operators whose state-table migration is pending.

use std::{collections::BTreeMap, sync::Arc};

use sha2::{Digest, Sha256};

use super::{OpaqueObject, OperatorV4, Result, V4Handle, V4InflightBudget, V4Store, mismatch};
use crate::{JsonMap, OperatorStateSnapshot, StateSegment};

#[derive(Debug)]
pub(crate) struct V4OpaqueAdapter {
    owner: String,
    inline_metadata: JsonMap,
    state_fingerprint: String,
    blocks: Vec<OpaqueObject>,
}

fn finish_encoded(
    encoded: Vec<super::EncodedObject>,
    state_fingerprint: String,
    inline_metadata: JsonMap,
) -> (OperatorV4, Vec<V4Handle>) {
    let handles = encoded
        .into_iter()
        .map(|object| object.handle)
        .collect::<Vec<_>>();
    (
        OperatorV4::Opaque {
            progress: BTreeMap::new(),
            output_frontier: None,
            state_fingerprint,
            inline_metadata,
            blocks: handles.clone(),
        },
        handles,
    )
}

#[allow(
    dead_code,
    reason = "P3.4 runner uses opaque adapters for un-migrated operators"
)]
impl V4OpaqueAdapter {
    pub(crate) fn from_snapshot(owner: &str, snapshot: &OperatorStateSnapshot) -> Self {
        let epoch = snapshot
            .inline_metadata
            .get("epoch")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let inline_metadata = snapshot.inline_metadata.clone();
        let metadata_value =
            serde_json::to_value(&inline_metadata).expect("snapshot metadata is JSON");
        let inline_bytes = crate::canonical_json(&metadata_value)
            .expect("snapshot metadata is JSON")
            .into_bytes();
        let state_fingerprint = hex::encode(Sha256::digest(&inline_bytes));
        let blocks = snapshot
            .segments
            .iter()
            .map(|(id, segment)| OpaqueObject {
                owner: owner.to_owned(),
                object_id: id.clone(),
                generation: epoch,
                sha256: segment.sha256().to_owned(),
                bytes: segment.bytes_arc(),
            })
            .collect();
        Self {
            owner: owner.to_owned(),
            inline_metadata,
            state_fingerprint,
            blocks,
        }
    }

    pub(crate) fn owner(&self) -> &str {
        &self.owner
    }

    pub(crate) fn into_parts(self) -> (String, JsonMap, String, Vec<OpaqueObject>) {
        (
            self.owner,
            self.inline_metadata,
            self.state_fingerprint,
            self.blocks,
        )
    }

    pub(crate) fn build_operator(
        mut blocks: Vec<V4Handle>,
        state_fingerprint: String,
        inline_metadata: JsonMap,
    ) -> OperatorV4 {
        blocks.sort_by(|left, right| left.object_id.cmp(&right.object_id));
        OperatorV4::Opaque {
            progress: BTreeMap::new(),
            output_frontier: None,
            state_fingerprint,
            inline_metadata,
            blocks,
        }
    }

    pub(crate) fn blocks_for_encoding(&self) -> Vec<OpaqueObject> {
        self.blocks.clone()
    }

    pub(crate) async fn persist_preencoded(
        self,
        store: &mut V4Store,
        encoded: Vec<super::EncodedObject>,
    ) -> Result<(OperatorV4, Vec<V4Handle>)> {
        let encoded = store.write_encoded_opaque(encoded).await?;
        Ok(finish_encoded(
            encoded,
            self.state_fingerprint,
            self.inline_metadata,
        ))
    }

    pub(crate) async fn persist(
        self,
        store: &mut V4Store,
        epoch: u64,
    ) -> Result<(OperatorV4, Vec<V4Handle>)> {
        let encoded = store.write_opaque(epoch, self.blocks).await?;
        Ok(finish_encoded(
            encoded,
            self.state_fingerprint,
            self.inline_metadata,
        ))
    }

    pub(crate) fn restore(
        store: &mut V4Store,
        manifest: &super::V4Manifest,
        owner: &str,
    ) -> Result<OperatorStateSnapshot> {
        let Some(OperatorV4::Opaque {
            inline_metadata,
            blocks,
            state_fingerprint,
            ..
        }) = manifest.operators.get(owner)
        else {
            return Err(mismatch(
                "opaque operator is absent from the manifest".into(),
            ));
        };
        let mut segments = BTreeMap::new();
        for handle in blocks {
            let bytes = store.read_opaque(handle)?;
            // Opaque v4 handles hash raw segment bytes directly, so `read_opaque`
            // has already validated `handle.sha256`.
            segments.insert(
                handle.object_id.clone(),
                StateSegment::from_validated(bytes, handle.sha256.clone()),
            );
        }
        verify_opaque_fingerprint(inline_metadata, state_fingerprint)?;
        Ok(OperatorStateSnapshot {
            inline_metadata: inline_metadata.clone(),
            segments,
        })
    }

    #[cfg(test)]
    pub(crate) fn restore_parallel(
        store: &V4Store,
        manifest: &super::V4Manifest,
        owner: &str,
        max_workers: usize,
    ) -> Result<OperatorStateSnapshot> {
        let budget = V4InflightBudget::default();
        Self::restore_parallel_budgeted(store, manifest, owner, &budget, max_workers)
    }

    pub(crate) fn restore_parallel_budgeted(
        store: &V4Store,
        manifest: &super::V4Manifest,
        owner: &str,
        budget: &V4InflightBudget,
        max_workers: usize,
    ) -> Result<OperatorStateSnapshot> {
        let Some(OperatorV4::Opaque {
            inline_metadata,
            blocks,
            state_fingerprint,
            ..
        }) = manifest.operators.get(owner)
        else {
            return Err(mismatch(
                "opaque operator is absent from the manifest".into(),
            ));
        };
        let total_bytes = blocks.iter().try_fold(0_u64, |acc, handle| {
            acc.checked_add(handle.byte_len)
                .ok_or_else(|| mismatch("opaque block byte length overflowed".into()))
        })?;
        let reservation: Arc<dyn std::any::Any + Send + Sync> =
            Arc::new(budget.reserve(total_bytes)?);
        let loaded = super::store::run_parallel_map(blocks, max_workers, |handle| {
            let bytes = store.read_opaque_owned(handle)?;
            Ok((
                handle.object_id.clone(),
                StateSegment::from_validated(bytes, handle.sha256.clone())
                    .with_owner(Arc::clone(&reservation)),
            ))
        })?;
        verify_opaque_fingerprint(inline_metadata, state_fingerprint)?;
        Ok(OperatorStateSnapshot {
            inline_metadata: inline_metadata.clone(),
            segments: loaded.into_iter().collect(),
        })
    }
}

fn verify_opaque_fingerprint(inline_metadata: &JsonMap, state_fingerprint: &str) -> Result<()> {
    let metadata_value = serde_json::to_value(inline_metadata).expect("manifest metadata is JSON");
    let expected = hex::encode(Sha256::digest(
        crate::canonical_json(&metadata_value)
            .expect("manifest metadata is JSON")
            .as_bytes(),
    ));
    if state_fingerprint != expected {
        return Err(mismatch(
            "opaque state fingerprint differs from metadata".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, sync::Arc};

    use super::V4OpaqueAdapter;
    use crate::{OperatorStateSnapshot, StateSegment};

    #[test]
    fn snapshot_keeps_segment_bytes_and_digest_shared() {
        let segment = StateSegment::new(vec![1, 2, 3, 4]);
        let expected = segment.bytes_arc();
        let digest = segment.sha256().to_owned();
        let snapshot = OperatorStateSnapshot {
            inline_metadata: BTreeMap::new(),
            segments: BTreeMap::from([("segment".into(), segment)]),
        };

        let mut blocks = V4OpaqueAdapter::from_snapshot("owner", &snapshot).blocks_for_encoding();
        let block = blocks.remove(0);
        assert!(Arc::ptr_eq(&block.bytes, &expected));
        assert_eq!(block.sha256, digest);
    }

    #[tokio::test]
    async fn restore_parallel_reuses_validated_opaque_digest() {
        use crate::state::v4::{JobKind, V4Manifest, V4Store, manifest_fingerprint};
        use sha2::{Digest, Sha256};

        let dir = tempfile::tempdir().unwrap();
        let mut store = V4Store::new(dir.path().join("lineage"));
        let segments = (0..6)
            .map(|idx| {
                (
                    format!("seg-{idx}"),
                    StateSegment::new(format!("payload-{idx}").into_bytes()),
                )
            })
            .collect::<BTreeMap<_, _>>();
        let snapshot = OperatorStateSnapshot {
            inline_metadata: BTreeMap::from([("epoch".into(), serde_json::json!(1))]),
            segments: segments.clone(),
        };
        let (operator, _) = V4OpaqueAdapter::from_snapshot("op", &snapshot)
            .persist(&mut store, 1)
            .await
            .unwrap();
        let mut manifest = V4Manifest {
            format_version: 4,
            pipeline_name: "opaque-restore".into(),
            pipeline_fingerprint: "f".repeat(64),
            runtime_config_hash: "cfg".into(),
            epoch: 1,
            created_at: chrono::Utc::now(),
            recovery_status: "final".into(),
            job_kind: JobKind::Runner,
            recovery_fingerprint: "f".repeat(64),
            sources: BTreeMap::new(),
            operators: BTreeMap::from([("op".into(), operator)]),
            sinks: BTreeMap::new(),
            static_inputs: BTreeMap::new(),
            manifest_fingerprint: String::new(),
        };
        manifest.manifest_fingerprint = manifest_fingerprint(&manifest).unwrap();

        let restored = V4OpaqueAdapter::restore_parallel(&store, &manifest, "op", 4).unwrap();
        assert_eq!(restored.segments.len(), 6);
        for (id, orig) in &segments {
            let loaded = &restored.segments[id];
            assert_eq!(loaded.bytes(), orig.bytes());
            assert_eq!(loaded.sha256(), orig.sha256());
            assert_eq!(loaded.sha256(), hex::encode(Sha256::digest(loaded.bytes())));
        }
    }
}
