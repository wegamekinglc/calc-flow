//! Native selection of the highest complete runner checkpoint-v4 manifest.

use std::{path::Path, sync::Arc};

use crate::state::PreparedManifestIdentity;
use crate::state::v4::manifest::{is_legacy_manifest, manifest_epoch};
use crate::state::v4::{V4Manifest, mismatch};
use crate::{Epoch, Result};

#[derive(Debug)]
pub(in crate::runtime::streaming) struct SelectedRunnerV4 {
    pub manifest: Arc<V4Manifest>,
    pub next_epoch: Epoch,
    pub runtime_config_changed: bool,
}

pub(super) async fn select_latest(
    manifest_root: &Path,
    identity: &PreparedManifestIdentity,
) -> Result<Option<SelectedRunnerV4>> {
    reject_legacy_manifests(manifest_root).await?;
    let directory = manifest_root.join("lineage/manifests");
    let mut entries = match tokio::fs::read_dir(&directory).await {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(crate::CalcFlowError::Io {
                path: directory.to_string_lossy().into_owned(),
                source: error,
            });
        }
    };
    let mut selected: Option<(u64, V4Manifest)> = None;
    while let Some(entry) =
        entries
            .next_entry()
            .await
            .map_err(|error| crate::CalcFlowError::Io {
                path: directory.to_string_lossy().into_owned(),
                source: error,
            })?
    {
        let path = entry.path();
        let Some(epoch) = manifest_epoch(&path) else {
            continue;
        };
        let document = tokio::fs::read(&path)
            .await
            .map_err(|error| crate::CalcFlowError::Io {
                path: path.to_string_lossy().into_owned(),
                source: error,
            })?;
        let manifest = V4Manifest::from_bytes(&document)?;
        identity.validate_runner_checkpoint(&manifest, epoch)?;
        if selected
            .as_ref()
            .is_none_or(|(current, _)| epoch > *current)
        {
            selected = Some((epoch, manifest));
        }
    }
    selected
        .map(|(_, manifest)| {
            let next_epoch = manifest.next_runner_epoch()?;
            Ok(SelectedRunnerV4 {
                runtime_config_changed: manifest.runtime_config_hash
                    != identity.runtime_config_hash,
                manifest: Arc::new(manifest),
                next_epoch,
            })
        })
        .transpose()
}

async fn reject_legacy_manifests(manifest_root: &Path) -> Result<()> {
    let mut entries = match tokio::fs::read_dir(manifest_root).await {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => {
            return Err(crate::CalcFlowError::Io {
                path: manifest_root.to_string_lossy().into_owned(),
                source: error,
            });
        }
    };
    while let Some(entry) =
        entries
            .next_entry()
            .await
            .map_err(|error| crate::CalcFlowError::Io {
                path: manifest_root.to_string_lossy().into_owned(),
                source: error,
            })?
    {
        if is_legacy_manifest(&entry.path()) {
            return Err(mismatch(V4Manifest::v3_rejection_message().into()));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use chrono::Utc;

    use super::super::{
        CheckpointRuntimeSpec, ValidatedCheckpointRuntime, open_checkpoint_runtime,
    };
    use super::{select_latest, *};
    use crate::JsonMap;
    use crate::state::v4::{JobKind, OperatorV4, SinkV4, SourceV4, V4Store, manifest_fingerprint};
    use crate::state::{SinkDeliveryManifest, SourceWatermarkManifestState};

    fn identity() -> PreparedManifestIdentity {
        PreparedManifestIdentity {
            pipeline_name: "pipeline".into(),
            pipeline_fingerprint: "f".repeat(64),
            runtime_config_hash: "runtime".into(),
            source_ids: BTreeSet::from(["source".into()]),
            operator_ids: BTreeSet::from(["operator".into()]),
            sink_ids: BTreeSet::from(["sink".into()]),
            static_inputs: BTreeMap::new(),
        }
    }

    fn manifest(identity: &PreparedManifestIdentity, epoch: u64) -> V4Manifest {
        let mut manifest = V4Manifest {
            format_version: 4,
            pipeline_name: identity.pipeline_name.clone(),
            pipeline_fingerprint: identity.pipeline_fingerprint.clone(),
            runtime_config_hash: identity.runtime_config_hash.clone(),
            epoch,
            created_at: Utc::now(),
            recovery_status: "final".into(),
            job_kind: JobKind::Runner,
            recovery_fingerprint: identity.pipeline_fingerprint.clone(),
            sources: BTreeMap::from([(
                "source".into(),
                SourceV4 {
                    cursor: None,
                    identity_hash: "identity".into(),
                    next_sequence: 0,
                    ended: false,
                    watermark_policy: SourceWatermarkManifestState::Disabled { idle: false },
                    session_ordered_max: None,
                    session_watermark: None,
                    history: None,
                },
            )]),
            operators: BTreeMap::from([(
                "operator".into(),
                OperatorV4::Opaque {
                    progress: BTreeMap::new(),
                    output_frontier: None,
                    state_fingerprint: "state".into(),
                    inline_metadata: JsonMap::new(),
                    blocks: Vec::new(),
                },
            )]),
            sinks: BTreeMap::from([(
                "sink".into(),
                SinkV4 {
                    delivery: SinkDeliveryManifest::Ordinary,
                    pre_commit: None,
                    blocks: Vec::new(),
                },
            )]),
            static_inputs: BTreeMap::new(),
            manifest_fingerprint: String::new(),
        };
        manifest.manifest_fingerprint = manifest_fingerprint(&manifest).unwrap();
        manifest
    }

    #[tokio::test]
    async fn snapshot_loader_shares_selected_manifest_with_worker() {
        let root = tempfile::tempdir().unwrap();
        let identity = identity();
        let mut store = V4Store::new(root.path().join("lineage"));
        store.publish_manifest(&manifest(&identity, 1)).unwrap();
        let backend = Arc::new(
            crate::LocalStateBackend::new(root.path().join("state"))
                .await
                .unwrap(),
        );
        let spec =
            CheckpointRuntimeSpec::new(backend, root.path(), crate::StreamRuntimeConfig::default())
                .unwrap();
        let checkpoint = open_checkpoint_runtime(
            ValidatedCheckpointRuntime { spec, identity },
            &crate::CancellationToken::new(),
            None,
        )
        .await
        .unwrap();
        let manifest = Arc::clone(&checkpoint.selected_v4.as_ref().unwrap().manifest);
        let source = Arc::as_ptr(&manifest) as usize;

        let snapshots = super::super::checkpoint_v4::load_snapshots(
            &checkpoint,
            &manifest,
            std::iter::empty::<&crate::pipeline::RuntimeStreamNode>(),
        )
        .await
        .unwrap();
        assert!(snapshots.is_empty());
        let worker = super::super::checkpoint_v4::take_snapshot_manifest_handoff(source)
            .expect("the restore worker must receive a manifest");
        assert_eq!(
            worker, source,
            "the restore worker deep-cloned the manifest"
        );
    }

    #[tokio::test]
    async fn selects_highest_complete_v4_epoch() {
        let root = tempfile::tempdir().unwrap();
        let identity = identity();
        let mut store = V4Store::new(root.path().join("lineage"));
        store.publish_manifest(&manifest(&identity, 1)).unwrap();
        store.publish_manifest(&manifest(&identity, 2)).unwrap();
        let selected = select_latest(root.path(), &identity)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(selected.manifest.epoch, 2);
        assert_eq!(selected.next_epoch.as_u64(), 3);
    }

    #[tokio::test]
    async fn rejects_legacy_manifest_instead_of_restoring_it() {
        let root = tempfile::tempdir().unwrap();
        tokio::fs::write(
            root.path().join("manifest-00000000000000000001.json"),
            b"{}",
        )
        .await
        .unwrap();
        let error = select_latest(root.path(), &identity()).await.unwrap_err();
        assert!(matches!(
            error,
            crate::CalcFlowError::CheckpointMismatch { .. }
        ));
    }
}
