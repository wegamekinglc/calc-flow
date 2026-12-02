use std::{
    cmp::Reverse,
    fs::{self, File, Metadata},
    io::{self, Read},
    path::{Path, PathBuf},
};

use serde::Serialize;
use serde_json::{Value, json};

use super::{
    PreparedManifestIdentity,
    v4::{
        JobKind, MAX_MANIFEST_DOCUMENT_BYTES, OperatorV4, V4Handle, V4Manifest,
        manifest::{is_legacy_manifest, manifest_epoch},
    },
};
use crate::{CalcFlowError, ManifestIngressState, Result};

/// Read a payload-safe JSON summary of the latest managed v4 checkpoint.
///
/// Pass the same local root used by the checkpoint runtime. Call this blocking
/// function on an offline, stable runner or session root. It validates the
/// checkpoint manifest candidates and summarizes their direct object references.
/// It opens no state objects or connectors and performs no filesystem writes.
///
/// # Errors
///
/// Returns an error if the root has no complete v4 manifest, contains a legacy
/// manifest, or has malformed, unreadable, linked, or non-regular manifest
/// artifacts. Verification of state objects requires a separate operation.
///
/// ```no_run
/// use calc_flow::inspect_checkpoint;
///
/// let report = inspect_checkpoint(".calc-flow-state/orders")?;
/// println!("{report}");
/// # Ok::<(), calc_flow::CalcFlowError>(())
/// ```
pub fn inspect_checkpoint(root: impl AsRef<Path>) -> Result<Value> {
    let (_, manifest) = select_checkpoint(root.as_ref())?;
    summarize(&manifest)
}

pub(super) fn select_checkpoint(root: &Path) -> Result<(PathBuf, V4Manifest)> {
    select_checkpoint_with(root, |_| Ok(()))
}

pub(crate) fn select_runner_checkpoint(
    root: &Path,
    identity: &PreparedManifestIdentity,
) -> Result<V4Manifest> {
    let (_, manifest) = select_checkpoint_with(root, |candidate| {
        identity
            .validate_runner_checkpoint(candidate, candidate.epoch)
            .map_err(|_| CalcFlowError::CheckpointMismatch {
                message: format!(
                    "checkpoint epoch {} does not match the target runner identity",
                    candidate.epoch
                ),
            })
    })?;
    Ok(manifest)
}

fn select_checkpoint_with(
    root: &Path,
    check: impl Fn(&V4Manifest) -> Result<()>,
) -> Result<(PathBuf, V4Manifest)> {
    let root: PathBuf = root.components().collect();
    directory_metadata(&root, "checkpoint root")?;
    let manifest_root = root.join("manifests");
    directory_metadata(&manifest_root, "checkpoint manifest root")?;
    reject_legacy_manifests(&manifest_root)?;
    let lineage = manifest_root.join("lineage");
    directory_metadata(&lineage, "checkpoint lineage")?;
    let manifest = latest_manifest(&lineage.join("manifests"), check)?;
    Ok((manifest_root, manifest))
}

fn directory_metadata(path: &Path, label: &'static str) -> Result<()> {
    let metadata = fs::symlink_metadata(path).map_err(|error| match error.kind() {
        io::ErrorKind::NotFound => missing_manifest(),
        _ => safe_io(label, error),
    })?;
    if !metadata.is_dir() {
        return Err(unsafe_artifact(label));
    }
    Ok(())
}

fn reject_legacy_manifests(directory: &Path) -> Result<()> {
    let mut found_legacy = false;
    for entry in
        fs::read_dir(directory).map_err(|error| safe_io("checkpoint manifest root", error))?
    {
        let entry = entry.map_err(|error| safe_io("checkpoint manifest root", error))?;
        if is_legacy_manifest(&entry.path()) {
            let kind = entry
                .file_type()
                .map_err(|error| safe_io("legacy checkpoint manifest", error))?;
            if !kind.is_file() {
                return Err(unsafe_artifact("legacy checkpoint manifest"));
            }
            found_legacy = true;
        }
    }
    if found_legacy {
        return Err(CalcFlowError::UnsupportedVersion {
            expected: 4,
            found: 3,
        });
    }
    Ok(())
}

fn latest_manifest(
    directory: &Path,
    check: impl Fn(&V4Manifest) -> Result<()>,
) -> Result<V4Manifest> {
    let mut candidates = candidate_paths(directory)?.into_iter();
    let (epoch, path) = candidates.next().ok_or_else(missing_manifest)?;
    let selected = checked_candidate(epoch, &path, &check)?;
    for (epoch, path) in candidates {
        if checked_candidate(epoch, &path, &check)?.job_kind != selected.job_kind {
            return Err(corrupt_manifest(epoch));
        }
    }
    Ok(selected)
}

fn checked_candidate(
    epoch: u64,
    path: &Path,
    check: &impl Fn(&V4Manifest) -> Result<()>,
) -> Result<V4Manifest> {
    let manifest = read_manifest(epoch, path)?;
    check(&manifest)?;
    Ok(manifest)
}

fn candidate_paths(directory: &Path) -> Result<Vec<(u64, PathBuf)>> {
    directory_metadata(directory, "checkpoint manifest directory")?;
    let mut paths = Vec::new();
    for entry in
        fs::read_dir(directory).map_err(|error| safe_io("checkpoint manifest directory", error))?
    {
        let path = entry
            .map_err(|error| safe_io("checkpoint manifest directory", error))?
            .path();
        if let Some(epoch) = manifest_epoch(&path) {
            paths.push((epoch, path));
        }
    }
    paths.sort_unstable_by_key(|(epoch, _)| Reverse(*epoch));
    if let Some(pair) = paths.windows(2).find(|pair| pair[0].0 == pair[1].0) {
        return Err(corrupt_manifest(pair[0].0));
    }
    Ok(paths)
}

fn read_manifest(epoch: u64, path: &Path) -> Result<V4Manifest> {
    let mut bytes = Vec::new();
    open_manifest_file(path, epoch)?
        .take(MAX_MANIFEST_DOCUMENT_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| safe_io("checkpoint manifest", error))?;
    let manifest = V4Manifest::from_bytes(&bytes).map_err(|error| match error {
        CalcFlowError::UnsupportedVersion { .. } => error,
        _ => corrupt_manifest(epoch),
    })?;
    if manifest.epoch != epoch {
        return Err(corrupt_manifest(epoch));
    }
    Ok(manifest)
}

fn open_manifest_file(path: &Path, epoch: u64) -> Result<File> {
    let metadata =
        fs::symlink_metadata(path).map_err(|error| safe_io("checkpoint manifest", error))?;
    validate_manifest_file(&metadata, epoch)?;
    let file = File::open(path).map_err(|error| safe_io("checkpoint manifest", error))?;
    let metadata = file
        .metadata()
        .map_err(|error| safe_io("checkpoint manifest", error))?;
    validate_manifest_file(&metadata, epoch)?;
    Ok(file)
}

fn validate_manifest_file(metadata: &Metadata, epoch: u64) -> Result<()> {
    if !metadata.is_file() {
        return Err(unsafe_artifact("checkpoint manifest"));
    }
    if metadata.len() > MAX_MANIFEST_DOCUMENT_BYTES as u64 {
        return Err(corrupt_manifest(epoch));
    }
    Ok(())
}

pub(super) fn summarize(manifest: &V4Manifest) -> Result<Value> {
    let ingresses = manifest
        .operators
        .values()
        .flat_map(|operator| operator.progress().values());
    let source_count = manifest.sources.len();
    let ended_sources = manifest
        .sources
        .values()
        .filter(|source| source.ended)
        .count();
    let ingress_count = ingresses.clone().count();
    let ended_ingresses = ingresses
        .filter(|ingress| ingress.state == ManifestIngressState::Ended)
        .count();
    let terminal = source_count == ended_sources;
    if manifest.job_kind == JobKind::Runner && terminal != (ingress_count == ended_ingresses) {
        return Err(corrupt_manifest(manifest.epoch));
    }
    Ok(json!({
        "report_version": 1,
        "manifest_version": manifest.format_version,
        "job_kind": manifest.job_kind,
        "epoch": manifest.epoch,
        "created_at": manifest.created_at,
        "terminal": terminal,
        "participants": {
            "sources": source_count,
            "ended_sources": ended_sources,
            "operators": manifest.operators.len(),
            "operator_ingresses": ingress_count,
            "ended_operator_ingresses": ended_ingresses,
            "sinks": manifest.sinks.len(),
            "static_inputs": manifest.static_inputs.len(),
        },
        "direct_object_references": object_references(manifest)?,
    }))
}

fn object_references(manifest: &V4Manifest) -> Result<Value> {
    let source_history = manifest
        .sources
        .values()
        .filter_map(|source| source.history.as_ref())
        .flat_map(|history| &history.segments);
    let operator_blocks = manifest
        .operators
        .values()
        .filter_map(|operator| match operator {
            OperatorV4::Opaque { blocks, .. } => Some(blocks),
            OperatorV4::Table { .. } => None,
        })
        .flatten();
    let partition_roots = manifest
        .operators
        .values()
        .filter_map(OperatorV4::partitions)
        .flatten()
        .map(|partition| &partition.root);
    let sink_blocks = manifest.sinks.values().flat_map(|sink| &sink.blocks);
    let epoch = manifest.epoch;
    Ok(json!({
        "source_history": summarize_references(source_history, epoch)?,
        "operator_blocks": summarize_references(operator_blocks, epoch)?,
        "operator_partition_roots": summarize_references(partition_roots, epoch)?,
        "sink_blocks": summarize_references(sink_blocks, epoch)?,
    }))
}

#[derive(Default, Serialize)]
struct ObjectReferences {
    count: usize,
    declared_bytes: u64,
}

fn summarize_references<'a>(
    mut handles: impl Iterator<Item = &'a V4Handle>,
    epoch: u64,
) -> Result<ObjectReferences> {
    handles.try_fold(ObjectReferences::default(), |summary, handle| {
        Ok(ObjectReferences {
            count: summary.count + 1,
            declared_bytes: summary
                .declared_bytes
                .checked_add(handle.byte_len)
                .ok_or_else(|| corrupt_manifest(epoch))?,
        })
    })
}

fn missing_manifest() -> CalcFlowError {
    CalcFlowError::NotFound {
        resource: "checkpoint manifest".into(),
        key: "v4".into(),
    }
}

pub(super) fn unsafe_artifact(label: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: "checkpoint root".into(),
        message: format!("{label} is a link or has an unexpected file type"),
    }
}

fn corrupt_manifest(epoch: u64) -> CalcFlowError {
    CalcFlowError::Format {
        message: format!("invalid checkpoint manifest for epoch {epoch}"),
    }
}

pub(super) fn safe_io(label: &str, error: io::Error) -> CalcFlowError {
    CalcFlowError::Io {
        path: label.into(),
        source: error,
    }
}
