use std::{
    collections::BTreeMap,
    fs::{self, File, Metadata},
    io::{self, Read},
    path::{Path, PathBuf},
};

use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{
    inspect::{safe_io, select_checkpoint, summarize, unsafe_artifact},
    table::v4::{MAX_INDEX_BYTES, PartitionIndex},
    v4::{
        ObjectKind, OperatorV4, V4Handle, V4Manifest,
        manifest::PartitionV4,
        native::parse_partition_index,
        object::{HEADER_BYTES, decode_object_header},
    },
};
use crate::{CalcFlowError, Result, json::validate_portable_identifier};

/// Verify the persisted object bytes reachable from the latest managed v4 checkpoint.
///
/// Call this blocking function on an offline, stable runner or session root.
/// It uses the same manifest report as [`crate::inspect_checkpoint`] and adds
/// counts and byte totals for verified files, including native partition pages.
/// Verification covers on-disk integrity. Execution-plan compatibility and the
/// connector recovery protocol are checked when the job is restored.
///
/// # Errors
///
/// Returns an error for invalid manifest candidates or any missing, unreadable,
/// linked, non-regular, or corrupt referenced object.
///
/// ```no_run
/// use calc_flow::verify_checkpoint;
///
/// let report = verify_checkpoint(".calc-flow-state/orders")?;
/// println!("{report}");
/// # Ok::<(), calc_flow::CalcFlowError>(())
/// ```
pub fn verify_checkpoint(root: impl AsRef<Path>) -> Result<Value> {
    let (namespace, manifest) = select_checkpoint(root.as_ref())?;
    let mut report = summarize(&manifest)?;
    let verified = ObjectVerifier {
        namespace: &namespace,
        epoch: manifest.epoch,
        seen: BTreeMap::new(),
        stats: VerificationStats::default(),
    }
    .verify(&manifest)?;
    report["verification"] = json!(verified);
    Ok(report)
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Encoding {
    Raw,
    Native(ObjectKind),
}

#[derive(Default, Serialize)]
struct VerificationStats {
    objects: usize,
    bytes: u64,
    partition_indexes: usize,
    pages: usize,
}

struct ObjectVerifier<'a> {
    namespace: &'a Path,
    epoch: u64,
    seen: BTreeMap<String, (V4Handle, Encoding)>,
    stats: VerificationStats,
}

impl ObjectVerifier<'_> {
    fn verify(mut self, manifest: &V4Manifest) -> Result<VerificationStats> {
        for (owner, source) in &manifest.sources {
            if let Some(history) = &source.history {
                self.verify_raw(owner, &history.segments)?;
            }
        }
        for (owner, operator) in &manifest.operators {
            self.verify_operator(owner, operator)?;
        }
        for (owner, sink) in &manifest.sinks {
            self.verify_raw(owner, &sink.blocks)?;
        }
        Ok(self.stats)
    }

    fn verify_operator(&mut self, owner: &str, operator: &OperatorV4) -> Result<()> {
        match operator {
            OperatorV4::Opaque { blocks, .. } => self.verify_raw(owner, blocks),
            OperatorV4::Table { partitions, .. } => {
                for partition in partitions {
                    self.verify_partition(owner, partition)?;
                }
                Ok(())
            }
        }
    }

    fn verify_raw(&mut self, owner: &str, handles: &[V4Handle]) -> Result<()> {
        for handle in handles {
            self.verify_object(owner, handle, Encoding::Raw)?;
        }
        Ok(())
    }

    fn verify_partition(&mut self, owner: &str, partition: &PartitionV4) -> Result<()> {
        let handle = &partition.root;
        if handle.object_id != partition.key_group.to_string() {
            return Err(corrupt_object("checkpoint partition identity differs"));
        }
        let encoding = Encoding::Native(ObjectKind::PartitionIndex);
        let Some(file) = self.open_unseen(owner, handle, encoding)? else {
            return Ok(());
        };
        let index = read_partition(file, partition, self.epoch)?;
        self.record(handle, encoding)?;
        for page in index.pages {
            self.verify_object(owner, &page.handle, Encoding::Native(ObjectKind::Page))?;
        }
        Ok(())
    }

    fn verify_object(&mut self, owner: &str, handle: &V4Handle, encoding: Encoding) -> Result<()> {
        let Some(mut file) = self.open_unseen(owner, handle, encoding)? else {
            return Ok(());
        };
        let (mut digest, remaining) = match encoding {
            Encoding::Raw => (Sha256::new(), handle.byte_len),
            Encoding::Native(kind) => (
                read_native_header(&mut file, kind, handle.byte_len)?,
                handle.byte_len - HEADER_BYTES as u64,
            ),
        };
        read_object_bytes(&mut file, &mut digest, remaining)?;
        check_digest(digest, handle)?;
        self.record(handle, encoding)
    }

    fn open_unseen(
        &self,
        owner: &str,
        handle: &V4Handle,
        encoding: Encoding,
    ) -> Result<Option<File>> {
        validate_object_location(owner, handle, self.epoch)?;
        if let Some((seen, seen_encoding)) = self.seen.get(&handle.relative_path) {
            if seen != handle || *seen_encoding != encoding {
                return Err(corrupt_object("conflicting checkpoint object references"));
            }
            return Ok(None);
        }
        open_object(self.namespace, handle).map(Some)
    }

    fn record(&mut self, handle: &V4Handle, encoding: Encoding) -> Result<()> {
        self.stats.bytes = self
            .stats
            .bytes
            .checked_add(handle.byte_len)
            .ok_or_else(|| corrupt_object("verified checkpoint byte count exceeds u64"))?;
        self.stats.objects += 1;
        match encoding {
            Encoding::Native(ObjectKind::PartitionIndex) => self.stats.partition_indexes += 1,
            Encoding::Native(ObjectKind::Page) => self.stats.pages += 1,
            _ => {}
        }
        self.seen
            .insert(handle.relative_path.clone(), (handle.clone(), encoding));
        Ok(())
    }
}

fn validate_object_location(owner: &str, handle: &V4Handle, epoch: u64) -> Result<()> {
    handle
        .validate(epoch)
        .map_err(|_| corrupt_object("invalid checkpoint object reference"))?;
    let prefix = format!("lineage/epochs/{}/{owner}/", handle.epoch);
    if handle.owner != owner || !handle.relative_path.starts_with(&prefix) {
        return Err(corrupt_object(
            "checkpoint object is outside its lineage or owner",
        ));
    }
    if handle.relative_path.split('/').any(|component| {
        matches!(component, "." | "..")
            || validate_portable_identifier("checkpoint object path component", component).is_err()
    }) {
        return Err(corrupt_object("checkpoint object path is invalid"));
    }
    Ok(())
}

fn open_object(namespace: &Path, handle: &V4Handle) -> Result<File> {
    let (directory, filename) = handle
        .relative_path
        .rsplit_once('/')
        .ok_or_else(|| corrupt_object("checkpoint object path is invalid"))?;
    let path = checked_directory(namespace, directory)?.join(filename);
    let metadata = fs::symlink_metadata(&path).map_err(object_io)?;
    check_object_metadata(&metadata, handle.byte_len)?;
    let file = File::open(path).map_err(object_io)?;
    let metadata = file.metadata().map_err(object_io)?;
    check_object_metadata(&metadata, handle.byte_len)?;
    Ok(file)
}

fn checked_directory(namespace: &Path, directory: &str) -> Result<PathBuf> {
    let mut path = namespace.to_path_buf();
    for component in directory.split('/') {
        path.push(component);
        let metadata = fs::symlink_metadata(&path).map_err(object_io)?;
        if !metadata.is_dir() {
            return Err(unsafe_artifact("checkpoint object directory"));
        }
    }
    Ok(path)
}

fn check_object_metadata(metadata: &Metadata, byte_len: u64) -> Result<()> {
    if !metadata.is_file() {
        return Err(unsafe_artifact("checkpoint object"));
    }
    if metadata.len() != byte_len {
        return Err(corrupt_object(
            "checkpoint object length differs from its handle",
        ));
    }
    Ok(())
}

fn read_partition(mut file: File, partition: &PartitionV4, epoch: u64) -> Result<PartitionIndex> {
    let handle = &partition.root;
    let mut digest = read_native_header(&mut file, ObjectKind::PartitionIndex, handle.byte_len)?;
    let body_len = handle.byte_len - HEADER_BYTES as u64;
    if body_len > MAX_INDEX_BYTES as u64 {
        return Err(corrupt_object(
            "checkpoint partition index exceeds its byte limit",
        ));
    }
    let mut body = Vec::new();
    read_object_bytes(&mut file, &mut body, body_len)?;
    digest.update(&body);
    check_digest(digest, handle)?;
    parse_partition_index(&body, partition.key_group, epoch)
        .map_err(|_| corrupt_object("invalid checkpoint partition index"))
}

fn read_native_header(file: &mut File, expected: ObjectKind, byte_len: u64) -> Result<Sha256> {
    let mut header = [0; HEADER_BYTES];
    file.read_exact(&mut header).map_err(object_io)?;
    let actual = decode_object_header(&header, byte_len)
        .map_err(|_| corrupt_object("invalid checkpoint native object envelope"))?;
    if actual != expected {
        return Err(corrupt_object(
            "checkpoint native object kind differs from its reference",
        ));
    }
    let mut digest = Sha256::new();
    digest.update(header);
    Ok(digest)
}

fn read_object_bytes(file: &mut File, sink: &mut impl io::Write, byte_len: u64) -> Result<()> {
    let copied = io::copy(&mut file.by_ref().take(byte_len), sink).map_err(object_io)?;
    if copied != byte_len || file.read(&mut [0]).map_err(object_io)? != 0 {
        return Err(corrupt_object(
            "checkpoint object length differs from its handle",
        ));
    }
    Ok(())
}

fn check_digest(digest: Sha256, handle: &V4Handle) -> Result<()> {
    if hex::encode(digest.finalize()) != handle.sha256 {
        return Err(corrupt_object(
            "checkpoint object checksum differs from its handle",
        ));
    }
    Ok(())
}

fn corrupt_object(message: &str) -> CalcFlowError {
    CalcFlowError::CheckpointMismatch {
        message: message.into(),
    }
}

fn object_io(error: io::Error) -> CalcFlowError {
    match error.kind() {
        io::ErrorKind::NotFound => CalcFlowError::NotFound {
            resource: "checkpoint object".into(),
            key: "v4".into(),
        },
        io::ErrorKind::UnexpectedEof => {
            corrupt_object("checkpoint object ended before its declared length")
        }
        _ => safe_io("checkpoint object", error),
    }
}
