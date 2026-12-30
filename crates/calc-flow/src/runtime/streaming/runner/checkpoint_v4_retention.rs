use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

use super::super::checkpoint_runtime::OpenedCheckpointRuntime;
use crate::state::v4::{OperatorV4, V4Manifest, V4Store, native::native_partition_handles};
use crate::{CalcFlowError, Result};

pub(super) struct PendingRetentionSweep {
    root: PathBuf,
    retained_manifests: Vec<PathBuf>,
    max_epoch: u64,
}

pub(super) async fn retain(checkpoint: &OpenedCheckpointRuntime) -> Result<usize> {
    retain_root(&checkpoint.manifest_root, checkpoint.config.retained_epochs).await
}

/// Synchronously unlinks expired manifests and stale temporary files (O(1)
/// directory check) and returns any unreferenced-object sweep to run off the
/// checkpoint completion critical path.
pub(super) async fn prune_manifests_for_background(
    checkpoint: &OpenedCheckpointRuntime,
    max_epoch: u64,
) -> Result<Option<PendingRetentionSweep>> {
    let root = checkpoint.manifest_root.clone();
    let retained_epochs = checkpoint.config.retained_epochs;
    tokio::task::spawn_blocking(move || prune_manifests_sync(&root, retained_epochs, max_epoch))
        .await
        .map_err(|error| CalcFlowError::Internal {
            message: format!("checkpoint-v4 manifest retention worker failed: {error}"),
        })?
}

pub(super) async fn run_background_sweep(sweep: PendingRetentionSweep) -> Result<usize> {
    tokio::task::spawn_blocking(move || {
        sweep_unreferenced_sync(&sweep.root, &sweep.retained_manifests, sweep.max_epoch)
    })
    .await
    .map_err(|error| CalcFlowError::Internal {
        message: format!("checkpoint-v4 retention sweep worker failed: {error}"),
    })?
}

pub(in crate::runtime::streaming) fn retain_root_sync(
    root: &Path,
    retained_epochs: usize,
) -> Result<usize> {
    retain_sync(root, retained_epochs)
}

pub(in crate::runtime::streaming) async fn retain_root(
    root: &Path,
    retained_epochs: usize,
) -> Result<usize> {
    let root = root.to_owned();
    tokio::task::spawn_blocking(move || retain_sync(&root, retained_epochs))
        .await
        .map_err(|error| CalcFlowError::Internal {
            message: format!("checkpoint-v4 retention worker failed: {error}"),
        })?
}

fn prune_manifests_sync(
    root: &Path,
    retained_epochs: usize,
    max_epoch: u64,
) -> Result<Option<PendingRetentionSweep>> {
    let (mut epochs, removed_tmp) = manifest_files(root)?;
    epochs.retain(|(epoch, _)| *epoch <= max_epoch);
    epochs.sort_by_key(|entry| std::cmp::Reverse(entry.0));
    let retained = retained_epochs.min(epochs.len());
    let expired_count = epochs.len() - retained;
    for (_, path) in &epochs[retained..] {
        std::fs::remove_file(path).map_err(|error| io_error(path, error))?;
    }
    let retained_ids: HashSet<u64> = epochs[..retained].iter().map(|(e, _)| *e).collect();
    let needs_sweep = expired_count > 0
        || removed_tmp > 0
        || has_unretained_epoch_dir(root, &retained_ids, max_epoch);
    if !needs_sweep {
        return Ok(None);
    }
    Ok(Some(PendingRetentionSweep {
        root: root.to_owned(),
        retained_manifests: epochs[..retained].iter().map(|(_, p)| p.clone()).collect(),
        max_epoch,
    }))
}

fn has_unretained_epoch_dir(root: &Path, retained_ids: &HashSet<u64>, max_epoch: u64) -> bool {
    let Ok(entries) = std::fs::read_dir(root.join("lineage/epochs")) else {
        return false;
    };
    for entry in entries.flatten() {
        let Some(epoch) = entry
            .file_name()
            .to_str()
            .and_then(|name| name.parse::<u64>().ok())
        else {
            return true;
        };
        if epoch <= max_epoch && !retained_ids.contains(&epoch) {
            return true;
        }
    }
    false
}

fn sweep_unreferenced_sync(
    root: &Path,
    retained_manifests: &[PathBuf],
    max_epoch: u64,
) -> Result<usize> {
    let mut referenced = HashSet::new();
    let mut store = V4Store::new(root.join("lineage"));
    for path in retained_manifests {
        let bytes = std::fs::read(path).map_err(|error| io_error(path, error))?;
        let manifest = V4Manifest::from_bytes(&bytes)?;
        collect_references(&mut store, &manifest, &mut referenced)?;
    }
    remove_unreferenced(root, &referenced, Some(max_epoch))
}

fn retain_sync(root: &Path, retained_epochs: usize) -> Result<usize> {
    let (mut epochs, _) = manifest_files(root)?;
    epochs.sort_by_key(|entry| std::cmp::Reverse(entry.0));
    let mut referenced = HashSet::new();
    let mut store = V4Store::new(root.join("lineage"));
    let retained = retained_epochs.min(epochs.len());
    for (_, path) in &epochs[..retained] {
        let bytes = std::fs::read(path).map_err(|error| io_error(path, error))?;
        let manifest = V4Manifest::from_bytes(&bytes)?;
        collect_references(&mut store, &manifest, &mut referenced)?;
    }
    for (_, path) in &epochs[retained..] {
        std::fs::remove_file(path).map_err(|error| io_error(path, error))?;
    }
    remove_unreferenced(root, &referenced, None)
}

fn is_temp_manifest_name(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| {
            name.starts_with("epoch-")
                && Path::new(name)
                    .extension()
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("tmp"))
        })
}

fn parse_manifest_epoch(path: &Path) -> Option<u64> {
    path.file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_prefix("epoch-"))
        .and_then(|name| name.strip_suffix(".json"))
        .and_then(|name| name.parse::<u64>().ok())
}

fn read_dir_if_exists(directory: &Path) -> Result<Option<std::fs::ReadDir>> {
    match std::fs::read_dir(directory) {
        Ok(entries) => Ok(Some(entries)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(io_error(directory, error)),
    }
}

fn manifest_files(root: &Path) -> Result<(Vec<(u64, PathBuf)>, usize)> {
    let directory = root.join("lineage/manifests");
    let Some(entries) = read_dir_if_exists(&directory)? else {
        return Ok((Vec::new(), 0));
    };
    let mut manifests = Vec::new();
    let mut removed_tmp = 0_usize;
    for entry in entries {
        let path = entry.map_err(|error| io_error(&directory, error))?.path();
        if is_temp_manifest_name(&path) {
            std::fs::remove_file(&path).map_err(|error| io_error(&path, error))?;
            removed_tmp += 1;
        } else if let Some(epoch) = parse_manifest_epoch(&path) {
            manifests.push((epoch, path));
        }
    }
    Ok((manifests, removed_tmp))
}

fn collect_references(
    store: &mut V4Store,
    manifest: &V4Manifest,
    referenced: &mut HashSet<String>,
) -> Result<()> {
    for source in manifest.sources.values() {
        if let Some(history) = &source.history {
            referenced.extend(
                history
                    .segments
                    .iter()
                    .map(|handle| handle.relative_path.clone()),
            );
        }
    }
    for operator in manifest.operators.values() {
        match operator {
            OperatorV4::Opaque { blocks, .. } => {
                referenced.extend(blocks.iter().map(|handle| handle.relative_path.clone()));
            }
            OperatorV4::Table { partitions, .. } => {
                for partition in partitions {
                    referenced.insert(partition.root.relative_path.clone());
                    referenced.extend(
                        native_partition_handles(store, partition, manifest.epoch)?
                            .into_iter()
                            .map(|handle| handle.relative_path),
                    );
                }
            }
        }
    }
    for sink in manifest.sinks.values() {
        referenced.extend(
            sink.blocks
                .iter()
                .map(|handle| handle.relative_path.clone()),
        );
    }
    Ok(())
}

fn is_future_epoch_dir(
    directory: &Path,
    epochs_root: &Path,
    path: &Path,
    max_epoch: Option<u64>,
) -> bool {
    let Some(limit) = max_epoch else {
        return false;
    };
    directory == epochs_root
        && path
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(|name| name.parse::<u64>().ok())
            .is_some_and(|epoch| epoch > limit)
}

fn remove_unreferenced_file(
    root: &Path,
    path: &Path,
    referenced: &HashSet<String>,
) -> Result<bool> {
    let relative = path
        .strip_prefix(root)
        .map_err(|_| mismatch("v4 object escapes its lineage root"))?
        .to_string_lossy()
        .replace('\\', "/");
    if referenced.contains(&relative) {
        return Ok(false);
    }
    std::fs::remove_file(path).map_err(|error| io_error(path, error))?;
    Ok(true)
}

struct RetentionScan<'a> {
    root: &'a Path,
    epochs: &'a Path,
    referenced: &'a HashSet<String>,
    max_epoch: Option<u64>,
}

impl RetentionScan<'_> {
    fn visit_entry(
        &self,
        directory: &Path,
        entry: std::io::Result<std::fs::DirEntry>,
        directories: &mut Vec<PathBuf>,
    ) -> Result<(bool, usize)> {
        let entry = entry.map_err(|error| io_error(directory, error))?;
        let path = entry.path();
        let file_type = entry.file_type().map_err(|error| io_error(&path, error))?;
        if file_type.is_dir() {
            if is_future_epoch_dir(directory, self.epochs, &path, self.max_epoch) {
                return Ok((true, 0));
            }
            directories.push(path);
            return Ok((false, 0));
        }
        if remove_unreferenced_file(self.root, &path, self.referenced)? {
            Ok((false, 1))
        } else {
            Ok((true, 0))
        }
    }

    fn scan_directory(
        &self,
        directory: &Path,
        directories: &mut Vec<PathBuf>,
    ) -> Result<(bool, usize)> {
        let Some(entries) = read_dir_if_exists(directory)? else {
            return Ok((false, 0));
        };
        let mut retained_entry = false;
        let mut removed = 0;
        for entry in entries {
            let (kept_one, removed_one) = self.visit_entry(directory, entry, directories)?;
            retained_entry |= kept_one;
            removed += removed_one;
        }
        Ok((retained_entry, removed))
    }
}

fn prune_empty_directories(visited: Vec<PathBuf>, mut kept: HashSet<PathBuf>) -> Result<()> {
    for directory in visited.into_iter().rev() {
        if kept.contains(&directory) {
            if let Some(parent) = directory.parent() {
                kept.insert(parent.to_path_buf());
            }
            continue;
        }
        match std::fs::remove_dir(&directory) {
            Ok(()) => {}
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::DirectoryNotEmpty | std::io::ErrorKind::NotFound
                ) => {}
            Err(error) => return Err(io_error(&directory, error)),
        }
    }
    Ok(())
}

fn remove_unreferenced(
    root: &Path,
    referenced: &HashSet<String>,
    max_epoch: Option<u64>,
) -> Result<usize> {
    let epochs = root.join("lineage/epochs");
    let scan = RetentionScan {
        root,
        epochs: &epochs,
        referenced,
        max_epoch,
    };
    let mut directories = vec![epochs.clone()];
    let mut visited = Vec::new();
    let mut kept = HashSet::new();
    if max_epoch.is_some() {
        // Keep the top-level epochs root intact while newer epochs may write concurrently.
        kept.insert(epochs.clone());
    }
    let mut removed = 0;
    while let Some(directory) = directories.pop() {
        let (retained_entry, dir_removed) = scan.scan_directory(&directory, &mut directories)?;
        visited.push(directory.clone());
        removed += dir_removed;
        if retained_entry {
            kept.insert(directory);
        }
    }
    prune_empty_directories(visited, kept)?;
    Ok(removed)
}

fn mismatch(message: &str) -> CalcFlowError {
    CalcFlowError::CheckpointMismatch {
        message: message.into(),
    }
}

fn io_error(path: &Path, source: std::io::Error) -> CalcFlowError {
    CalcFlowError::Io {
        path: path.to_string_lossy().into_owned(),
        source,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use sha2::{Digest, Sha256};

    use super::retain_root;
    use crate::state::v4::{
        JobKind, NewObject, ObjectKind, ObjectPayload, OperatorV4, SinkV4, SourceV4, V4Handle,
        V4Manifest, V4Store, manifest::PartitionV4, manifest_fingerprint,
    };
    use crate::{JsonMap, SinkDeliveryManifest, SourceWatermarkManifestState};

    async fn object(store: &mut V4Store, epoch: u64, id: &str) -> V4Handle {
        let bytes = id.as_bytes().to_vec();
        store
            .write_opaque(
                epoch,
                vec![crate::state::v4::OpaqueObject {
                    owner: "operator".into(),
                    object_id: id.into(),
                    generation: epoch,
                    sha256: hex::encode(Sha256::digest(&bytes)),
                    bytes: bytes.into(),
                }],
            )
            .await
            .unwrap()
            .remove(0)
            .handle
    }

    fn manifest(epoch: u64, blocks: Vec<V4Handle>) -> V4Manifest {
        let metadata = JsonMap::new();
        let state_fingerprint = hex::encode(Sha256::digest(b"{}"));
        let mut manifest = V4Manifest {
            format_version: 4,
            pipeline_name: "retention-test".into(),
            pipeline_fingerprint: "fingerprint".into(),
            runtime_config_hash: "runtime".into(),
            epoch,
            created_at: chrono::Utc::now(),
            recovery_status: "final".into(),
            job_kind: JobKind::Runner,
            recovery_fingerprint: "fingerprint".into(),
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
                    state_fingerprint,
                    inline_metadata: metadata,
                    blocks,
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
    async fn retention_preserves_carried_handles_and_removes_orphans() {
        let root = tempfile::tempdir().unwrap();
        let manifest_root = root.path().join("manifests");
        let mut store = V4Store::new(manifest_root.join("lineage"));
        let first = object(&mut store, 1, "first").await;
        let second = object(&mut store, 2, "second").await;
        store
            .publish_manifest(&manifest(1, vec![first.clone()]))
            .unwrap();
        store
            .publish_manifest(&manifest(2, vec![first.clone(), second.clone()]))
            .unwrap();
        let orphan = object(&mut store, 3, "orphan").await;
        assert_eq!(retain_root(&manifest_root, 1).await.unwrap(), 1);
        assert!(
            !manifest_root
                .join("lineage/manifests/epoch-1.json")
                .exists()
        );
        assert_eq!(store.read_opaque(&first).unwrap(), b"first");
        assert_eq!(store.read_opaque(&second).unwrap(), b"second");
        assert!(store.read_opaque(&orphan).is_err());
    }

    #[tokio::test]
    async fn retention_preserves_native_partition_pages() {
        let root = tempfile::tempdir().unwrap();
        let manifest_root = root.path().join("manifests");
        let mut store = V4Store::new(manifest_root.join("lineage"));
        let capture = crate::state::v4::native::NativeCapture::new(
            JsonMap::from_iter([("layout_version".into(), 12.into())]),
            vec![crate::state::v4::native::NativePartition {
                key_group: 0,
                pages: crate::state::v4::native::NativePageSet::full(vec![
                    crate::state::v4::native::NativePage::json(
                        "run-0",
                        serde_json::json!({"rows": 1}),
                        0,
                        0..1,
                    ),
                ])
                .unwrap(),
            }],
        )
        .unwrap();
        let operator = crate::state::v4::native::persist_native(
            &mut store,
            "operator",
            capture,
            1,
            BTreeMap::new(),
            None,
        )
        .await
        .unwrap();
        let mut manifest = manifest(1, Vec::new());
        manifest.operators.insert("operator".into(), operator);
        manifest.manifest_fingerprint = manifest_fingerprint(&manifest).unwrap();
        store.publish_manifest(&manifest).unwrap();
        assert_eq!(retain_root(&manifest_root, 1).await.unwrap(), 0);
        let snapshot =
            crate::state::v4::native::load_native(&mut store, &manifest, "operator").unwrap();
        assert_eq!(snapshot.segments["run-0"].bytes(), br#"{"rows":1}"#);
    }

    async fn empty_partition_root(store: &mut V4Store) -> V4Handle {
        let object = NewObject {
            kind: ObjectKind::PartitionIndex,
            owner: "operator".into(),
            object_id: "0".into(),
            generation: 1,
            payload: ObjectPayload::Json(serde_json::json!({
                "format_version": 4, "kind": "partition_index", "key_group": 0,
                "next_generations": {}, "free_slots": [], "pages": [],
            })),
        };
        store
            .write_objects(1, vec![object])
            .await
            .unwrap()
            .remove(0)
            .handle
    }

    fn publish_partition(store: &mut V4Store, root: V4Handle) {
        let mut manifest = manifest(1, Vec::new());
        manifest.operators.insert(
            "operator".into(),
            OperatorV4::Table {
                progress: BTreeMap::new(),
                output_frontier: None,
                state_fingerprint: "0".repeat(64),
                partitions: vec![PartitionV4 { key_group: 0, root }],
            },
        );
        manifest.manifest_fingerprint = manifest_fingerprint(&manifest).unwrap();
        store.publish_manifest(&manifest).unwrap();
    }

    #[tokio::test]
    async fn retention_rejects_oversized_partition_index_before_read() {
        let root = tempfile::tempdir().unwrap();
        let manifest_root = root.path().join("manifests");
        let mut store = V4Store::new(manifest_root.join("lineage"));
        let mut partition = empty_partition_root(&mut store).await;
        tokio::fs::remove_file(manifest_root.join(&partition.relative_path))
            .await
            .unwrap();
        partition.byte_len = 128 * 1024 * 1024;
        publish_partition(&mut store, partition);
        assert!(matches!(
            retain_root(&manifest_root, 1).await,
            Err(crate::CalcFlowError::CheckpointMismatch { message })
                if message.contains("partition index exceeds its byte limit")
        ));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn retention_rejects_symlink_partition_index_before_open() {
        let root = tempfile::tempdir().unwrap();
        let manifest_root = root.path().join("manifests");
        let mut store = V4Store::new(manifest_root.join("lineage"));
        let partition = empty_partition_root(&mut store).await;
        let path = manifest_root.join(&partition.relative_path);
        let external = root.path().join("partition-copy");
        std::fs::rename(&path, &external).unwrap();
        std::os::unix::fs::symlink(&external, &path).unwrap();
        publish_partition(&mut store, partition);
        assert!(matches!(
            retain_root(&manifest_root, 1).await,
            Err(crate::CalcFlowError::CheckpointMismatch { message })
                if message.contains("is not a regular file")
        ));
    }

    #[tokio::test]
    async fn background_sweep_preserves_newer_epoch_objects_written_concurrently() {
        let root = tempfile::tempdir().unwrap();
        let manifest_root = root.path().join("manifests");
        let mut store = V4Store::new(manifest_root.join("lineage"));
        let h1 = object(&mut store, 1, "old").await;
        let h2 = object(&mut store, 2, "kept").await;
        let mut m1 = manifest(1, vec![h1.clone()]);
        m1.manifest_fingerprint = manifest_fingerprint(&m1).unwrap();
        store.publish_manifest(&m1).unwrap();
        let mut m2 = manifest(2, vec![h2.clone()]);
        m2.manifest_fingerprint = manifest_fingerprint(&m2).unwrap();
        store.publish_manifest(&m2).unwrap();
        // Prepare a background sweep capped at epoch 2, then write epoch 3
        // objects before the sweep runs (simulating concurrent next-epoch persistence).
        let sweep = super::prune_manifests_sync(&manifest_root, 1, 2)
            .unwrap()
            .expect("epoch 1 expired");
        let h3 = object(&mut store, 3, "inflight-next").await;
        let removed = super::run_background_sweep(sweep).await.unwrap();
        assert_eq!(removed, 1);
        assert!(!manifest_root.join(&h1.relative_path).exists());
        assert!(manifest_root.join(&h2.relative_path).exists());
        assert!(manifest_root.join(&h3.relative_path).exists());
    }
}
