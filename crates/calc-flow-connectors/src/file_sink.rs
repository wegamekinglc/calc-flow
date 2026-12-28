//! The transactional Parquet sink (feature `file`).
//!
//! Each epoch stages Parquet part files under a hidden staging directory
//! on the same filesystem as the target, publishes a manifest before
//! durable publication, and commits by atomically renaming the staged
//! epoch directory to its final `epoch=<n>` location. Committing the same
//! epoch again is idempotent, staging artifacts never count as committed
//! output, and unrelated user files outside the managed epoch directories
//! are never touched.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use arrow::record_batch::RecordBatch;
use async_trait::async_trait;
use calc_flow::{
    Batch, BatchMetadata, CalcFlowError, ConnectorError, ConnectorIdentity, ConnectorOperation,
    Epoch, JsonMap, Result, SinkRecovery, TransactionalStreamSink,
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::options::{required_string, u64_option};
use crate::parquet::ParquetCodec;

/// The sink connector identity.
pub const IDENTITY_VERSION: &str = "2.0.0";

/// Data-only configuration for one transactional Parquet sink.
#[derive(Clone, Debug)]
pub struct FileSinkConfig {
    /// Root directory that owns `<output>/epoch=<n>` outputs.
    pub root: PathBuf,
    /// Stable output directory name under the root.
    pub output: String,
}

impl FileSinkConfig {
    /// Parses the sink configuration from connector options.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] for a missing
    /// or non-string option.
    pub fn from_options(options: &JsonMap) -> Result<Self> {
        let root = required_string(options, "path")?;
        let output = required_string(options, "output")?;
        if output.is_empty()
            || output.contains('/')
            || output.contains('\\')
            || output == "."
            || output == ".."
        {
            return Err(CalcFlowError::InvalidArgument {
                field: "output".into(),
                message: "output must be one non-empty directory name".into(),
            });
        }
        Ok(Self {
            root: PathBuf::from(root),
            output,
        })
    }

    fn output_dir(&self) -> PathBuf {
        self.root.join(&self.output)
    }

    fn staging_root(&self) -> PathBuf {
        self.output_dir().join(".staging")
    }

    fn staging_dir(&self, epoch: Epoch) -> PathBuf {
        self.staging_root()
            .join(format!("epoch={}", epoch.as_u64()))
    }

    fn final_dir(&self, epoch: Epoch) -> PathBuf {
        self.output_dir().join(format!("epoch={}", epoch.as_u64()))
    }
}

/// The transactional Parquet file sink.
pub struct TransactionalParquetSink {
    config: FileSinkConfig,
    codec: ParquetCodec,
    epoch: Option<Epoch>,
    part: u32,
    parts: Vec<String>,
    lineage: Uuid,
    writer: Arc<OnceLock<std::fs::File>>,
    proof: PartProof,
    rows: u64,
    pending: Option<PendingFileOperation>,
    buffer: Option<PartBuffer>,
}

const TARGET_PART_ROWS: &str = "target_part_rows";
const TARGET_PART_BYTES: &str = "target_part_bytes";
const MAX_PART_ROWS: usize = 1_000_000;
const MAX_PART_BYTES: usize = 256 * 1024 * 1024;
const MAX_BUFFERED_RECORD_BATCHES: usize = 1024;

struct PartTarget {
    rows: usize,
    bytes: usize,
}

impl PartTarget {
    fn from_options(options: &JsonMap) -> Result<Option<Self>> {
        let rows = bounded_target(options, TARGET_PART_ROWS, MAX_PART_ROWS)?;
        let bytes = bounded_target(options, TARGET_PART_BYTES, MAX_PART_BYTES)?;
        Ok((rows.is_some() || bytes.is_some()).then(|| Self {
            rows: rows.unwrap_or(65_536),
            bytes: bytes.unwrap_or(64 * 1024 * 1024),
        }))
    }
}

fn bounded_target(options: &JsonMap, field: &str, max: usize) -> Result<Option<usize>> {
    u64_option(options, field)?
        .map(|value| {
            usize::try_from(value)
                .ok()
                .filter(|amount| (1..=max).contains(amount))
                .ok_or_else(|| CalcFlowError::InvalidArgument {
                    field: field.into(),
                    message: format!("expected 1 through {max}"),
                })
        })
        .transpose()
}

struct PartBuffer {
    target: PartTarget,
    batches: Vec<RecordBatch>,
    rows: usize,
    bytes: usize,
}

impl PartBuffer {
    fn exceeds(&self, batches: &[RecordBatch], rows: usize, bytes: usize) -> bool {
        self.rows.saturating_add(rows) > self.target.rows
            || self.bytes.saturating_add(bytes) > self.target.bytes
            || self.batches.len().saturating_add(batches.len()) > MAX_BUFFERED_RECORD_BATCHES
            || self
                .batches
                .first()
                .is_some_and(|batch| batch.schema_ref() != batches[0].schema_ref())
    }

    fn reset(&mut self) -> Vec<RecordBatch> {
        self.rows = 0;
        self.bytes = 0;
        std::mem::take(&mut self.batches)
    }
}

struct PendingFileOperation {
    task: tokio::task::JoinHandle<Result<()>>,
    path: PathBuf,
    operation: &'static str,
}

impl TransactionalParquetSink {
    /// Builds the sink.
    ///
    /// # Errors
    ///
    /// Returns the codec construction error.
    pub fn new(config: FileSinkConfig) -> Result<Self> {
        Ok(Self {
            config,
            codec: ParquetCodec::new(crate::parquet::IDENTITY_VERSION)?,
            epoch: None,
            part: 0,
            parts: Vec::new(),
            lineage: Uuid::new_v4(),
            writer: Arc::default(),
            proof: PartProof::default(),
            rows: 0,
            pending: None,
            buffer: None,
        })
    }

    pub(crate) fn validate_options(options: &JsonMap) -> Result<()> {
        FileSinkConfig::from_options(options)?;
        PartTarget::from_options(options)?;
        Ok(())
    }

    pub(crate) fn from_options(options: &JsonMap) -> Result<Self> {
        let mut sink = Self::new(FileSinkConfig::from_options(options)?)?;
        sink.buffer = PartTarget::from_options(options)?.map(|target| PartBuffer {
            target,
            batches: Vec::new(),
            rows: 0,
            bytes: 0,
        });
        Ok(sink)
    }

    async fn flush_part(&mut self, epoch: Epoch) -> Result<()> {
        let Some(buffer) = &mut self.buffer else {
            return Ok(());
        };
        if buffer.batches.is_empty() {
            return Ok(());
        }
        let batch = Batch::table(
            buffer.reset(),
            BatchMetadata::new("file", 0, BTreeMap::new())?,
        )?;
        self.stage_part(epoch, batch).await
    }

    fn reserve_part(&mut self, epoch: Epoch, rows: usize) -> Result<PathBuf> {
        let name = format!("part-{:04}.parquet", self.part);
        let path = self.config.staging_dir(epoch).join(&name);
        let part = self
            .part
            .checked_add(1)
            .ok_or_else(|| Self::fail("write", &path, "part number exhausted"))?;
        let rows = self
            .rows
            .checked_add(u64::try_from(rows).unwrap_or(u64::MAX))
            .ok_or_else(|| Self::fail("write", &path, "row count exhausted"))?;
        self.part = part;
        self.rows = rows;
        self.parts.push(name);
        Ok(path)
    }

    async fn buffer_part(&mut self, epoch: Epoch, batch: &Batch) -> Result<()> {
        let buffer = self.buffer.as_ref().expect("part grouping is enabled");
        let records = batch.table_payload()?.batches();
        let rows = batch.num_rows();
        let bytes = records
            .iter()
            .map(RecordBatch::get_array_memory_size)
            .fold(0usize, usize::saturating_add);
        if buffer.exceeds(records, rows, bytes) {
            self.flush_part(epoch).await?;
        }
        let buffer = self.buffer.as_mut().expect("part grouping is enabled");
        if buffer.exceeds(records, rows, bytes) {
            return self.stage_part(epoch, batch.clone()).await;
        }
        buffer.batches.extend_from_slice(records);
        buffer.rows += rows;
        buffer.bytes += bytes;
        Ok(())
    }

    async fn stage_part(&mut self, epoch: Epoch, batch: Batch) -> Result<()> {
        let path = self.reserve_part(epoch, batch.num_rows())?;
        let codec = self.codec.clone();
        let (send, receive) = tokio::sync::oneshot::channel();
        self.blocking(path.clone(), "write", move || {
            let proof = write_staged_part(&codec, &batch, &path)?;
            let _ = send.send(proof);
            Ok(())
        })
        .await?;
        let (len, digest) = receive.await.map_err(|_| {
            Self::fail(
                "write",
                &self.config.output_dir(),
                "part evidence unavailable",
            )
        })?;
        let name = self.parts.last().expect("part reserved before writing");
        self.proof.record(name, len, digest);
        Ok(())
    }

    fn identity() -> ConnectorIdentity {
        ConnectorIdentity::new("calc-flow-connectors", "file", IDENTITY_VERSION)
            .expect("the file sink identity is valid")
    }

    fn map_io(operation: &'static str, path: PathBuf) -> impl Fn(std::io::Error) -> CalcFlowError {
        move |error| Self::fail(operation, &path, &error.to_string())
    }

    fn fail(operation: &str, path: &Path, detail: &str) -> CalcFlowError {
        CalcFlowError::Connector(ConnectorError::new(
            Self::identity(),
            ConnectorOperation::new(operation).expect("operation name is non-empty"),
            &format!("{}: {detail}", path.display()),
        ))
    }

    async fn settle_pending(&mut self) -> Result<()> {
        let Some(pending) = self.pending.as_mut() else {
            return Ok(());
        };
        // Keep ownership in the sink when its caller cancels this wait.
        let result = (&mut pending.task).await;
        let completed = self
            .pending
            .take()
            .expect("completed file operation is owned");
        result
            .map_err(|error| Self::fail(completed.operation, &completed.path, &error.to_string()))?
    }

    async fn blocking<F>(&mut self, path: PathBuf, operation: &'static str, work: F) -> Result<()>
    where
        F: FnOnce() -> Result<()> + Send + 'static,
    {
        self.settle_pending().await?;
        // Detached blocking work must retain the output lock even when
        // its async caller is cancelled and the sink is dropped.
        let writer = self.writer.clone();
        self.pending = Some(PendingFileOperation {
            task: tokio::task::spawn_blocking(move || {
                let _writer = writer;
                work()
            }),
            path,
            operation,
        });
        self.settle_pending().await
    }

    async fn claim_writer(&mut self) -> Result<()> {
        if self.writer.get().is_some() {
            return Ok(());
        }
        let path = self.config.staging_root().join("writer.lock");
        let writer = self.writer.clone();
        self.blocking(path.clone(), "claim", move || {
            let file = std::fs::File::options()
                .write(true)
                .create(true)
                .truncate(false)
                .open(&path)
                .map_err(Self::map_io("claim", path.clone()))?;
            file.try_lock()
                .map_err(|error| Self::fail("claim", &path, &error.to_string()))?;
            let _ = writer.set(file);
            Ok(())
        })
        .await
    }

    fn manifest_evidence(&self, epoch: Epoch, parts: &[String], rows: u64) -> JsonMap {
        BTreeMap::from([
            (
                "output".to_string(),
                Value::String(self.config.output.clone()),
            ),
            ("epoch".to_string(), Value::from(epoch.as_u64())),
            (
                "parts".to_string(),
                Value::Array(
                    parts
                        .iter()
                        .map(|part| Value::String(part.clone()))
                        .collect(),
                ),
            ),
            ("rows".to_string(), Value::from(rows)),
            ("lineage".into(), Value::String(self.lineage.to_string())),
            ("parts_sha256".into(), Value::String(self.proof.hex())),
        ])
    }
}

struct HashingWriter<W> {
    inner: W,
    hasher: Sha256,
    bytes: u64,
}

impl<W: std::io::Write> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            bytes: 0,
        }
    }

    fn finish(mut self) -> std::io::Result<(u64, sha2::digest::Output<Sha256>)> {
        self.inner.flush()?;
        Ok((self.bytes, self.hasher.finalize()))
    }
}

impl<W: std::io::Write> std::io::Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.hasher.update(&buf[..written]);
        self.bytes = self
            .bytes
            .checked_add(u64::try_from(written).unwrap_or(u64::MAX))
            .ok_or_else(|| std::io::Error::other("parquet part byte count overflowed"))?;
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

fn write_staged_part(
    codec: &ParquetCodec,
    batch: &Batch,
    path: &Path,
) -> Result<(u64, sha2::digest::Output<Sha256>)> {
    let file = std::fs::File::create(path).map_err(TransactionalParquetSink::map_io(
        "write",
        path.to_path_buf(),
    ))?;
    let writer = std::io::BufWriter::with_capacity(256 * 1024, HashingWriter::new(file));
    let result = codec.encode_to_writer(batch, writer).and_then(|writer| {
        writer
            .into_inner()
            .map_err(|error| {
                TransactionalParquetSink::map_io("write", path.to_path_buf())(error.into_error())
            })?
            .finish()
            .map_err(TransactionalParquetSink::map_io(
                "write",
                path.to_path_buf(),
            ))
    });
    if result.is_err() {
        let _ = std::fs::remove_file(path);
    }
    result
}

// Bind the ordered inventory without adding per-part JSON to the bounded
// checkpoint. Length prefixes make the byte stream unambiguous.
#[derive(Default)]
struct PartProof {
    digest: Sha256,
    count: usize,
}

impl PartProof {
    fn record(&mut self, name: &str, size: u64, digest: sha2::digest::Output<Sha256>) {
        self.digest.update((name.len() as u64).to_be_bytes());
        self.digest.update(name.as_bytes());
        self.digest.update(size.to_be_bytes());
        self.digest.update(digest);
        self.count += 1;
    }

    fn hex(&self) -> String {
        format!("{:x}", self.digest.clone().finalize())
    }
}

fn write_manifest(staging: &Path, evidence: &JsonMap) -> std::result::Result<(), CalcFlowError> {
    let encoded = serde_json::to_vec(evidence).map_err(|error| {
        TransactionalParquetSink::fail("pre_commit", staging, &error.to_string())
    })?;
    let manifest = staging.join("manifest.json");
    let temp = staging.join("manifest.json.tmp");
    std::fs::write(&temp, &encoded).map_err(|error| {
        TransactionalParquetSink::fail("pre_commit", &manifest, &error.to_string())
    })?;
    sync_file(&temp)?;
    std::fs::rename(&temp, &manifest).map_err(|error| {
        TransactionalParquetSink::fail("pre_commit", &manifest, &error.to_string())
    })?;
    sync_directory(staging)?;
    Ok(())
}

fn sync_file(path: &Path) -> std::result::Result<(), CalcFlowError> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(|error| TransactionalParquetSink::fail("pre_commit", path, &error.to_string()))?;
    file.sync_all()
        .map_err(|error| TransactionalParquetSink::fail("pre_commit", path, &error.to_string()))?;
    Ok(())
}

#[cfg_attr(
    not(unix),
    allow(
        clippy::unnecessary_wraps,
        reason = "the fallible signature only pays off on unix, where directory fsync can fail"
    )
)]
fn sync_directory(directory: &Path) -> std::result::Result<(), CalcFlowError> {
    // Windows cannot fsync a directory through a file handle; durability
    // there rests on the per-file syncs.
    #[cfg(unix)]
    {
        let file = std::fs::File::open(directory).map_err(|error| {
            TransactionalParquetSink::fail("pre_commit", directory, &error.to_string())
        })?;
        file.sync_all().map_err(|error| {
            TransactionalParquetSink::fail("pre_commit", directory, &error.to_string())
        })?;
    }
    #[cfg(not(unix))]
    let _ = directory;
    Ok(())
}

/// Commits one staged epoch: replays idempotently when the final
/// directory already carries matching manifest evidence, otherwise
/// renames the staged directory into place atomically.
fn commit_staged(staging: &Path, final_dir: &Path, evidence: &JsonMap) -> Result<()> {
    if final_dir.exists() {
        return validate_recovery_directory(final_dir, evidence);
    }
    if read_manifest(staging).as_ref() != Some(evidence) {
        return Err(TransactionalParquetSink::fail(
            "commit",
            staging,
            "staged manifest is missing or disagrees with the commit evidence",
        ));
    }
    std::fs::rename(staging, final_dir).map_err(TransactionalParquetSink::map_io(
        "commit",
        final_dir.to_path_buf(),
    ))?;
    sync_directory(final_dir.parent().unwrap_or(final_dir))
}

fn read_manifest(dir: &Path) -> Option<JsonMap> {
    let bytes = std::fs::read(dir.join("manifest.json")).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn validate_recovery_identity(
    directory: &Path,
    evidence: &JsonMap,
    epoch: Epoch,
    output: &str,
) -> Result<()> {
    if evidence.get("epoch").and_then(Value::as_u64) != Some(epoch.as_u64())
        || evidence.get("output").and_then(Value::as_str) != Some(output)
    {
        return Err(TransactionalParquetSink::fail(
            "recover",
            directory,
            "epoch manifest identity disagrees with the requested epoch or output",
        ));
    }
    Ok(())
}

fn validate_recovery_directory(directory: &Path, evidence: &JsonMap) -> Result<()> {
    let stored = read_manifest(directory).ok_or_else(|| {
        TransactionalParquetSink::fail("recover", directory, "epoch is missing its manifest")
    })?;
    if stored != *evidence {
        return Err(TransactionalParquetSink::fail(
            "recover",
            directory,
            "epoch manifest disagrees with the recovery evidence",
        ));
    }
    let parts = evidence
        .get("parts")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            TransactionalParquetSink::fail(
                "recover",
                directory,
                "epoch manifest has no part inventory",
            )
        })?;
    validate_part_proof(directory, evidence, parts)?;
    validate_recovery_inventory(directory, parts)
}

fn validate_part_proof(directory: &Path, evidence: &JsonMap, parts: &[Value]) -> Result<()> {
    let expected = match (evidence.get("lineage"), evidence.get("parts_sha256")) {
        // A legacy recovery can only check the original inventory.
        (None, None) => None,
        (Some(Value::String(owner)), Some(Value::String(digest)))
            if Uuid::parse_str(owner).is_ok() =>
        {
            Some(digest)
        }
        _ => {
            return Err(TransactionalParquetSink::fail(
                "recover",
                directory,
                "invalid manifest part evidence",
            ));
        }
    };
    let mut proof = expected.map(|_| PartProof::default());
    for part in parts {
        validate_recovery_part(directory, part, proof.as_mut())?;
    }
    if let (Some(digest), Some(actual)) = (expected, proof)
        && *digest != actual.hex()
    {
        return Err(TransactionalParquetSink::fail(
            "recover",
            directory,
            "Parquet part differs from its manifest digest",
        ));
    }
    Ok(())
}

fn validate_recovery_part(
    directory: &Path,
    part: &Value,
    proof: Option<&mut PartProof>,
) -> Result<()> {
    let name = part
        .as_str()
        .filter(|name| {
            let mut components = Path::new(name).components();
            matches!(components.next(), Some(std::path::Component::Normal(_)))
                && components.next().is_none()
        })
        .ok_or_else(|| {
            TransactionalParquetSink::fail(
                "recover",
                directory,
                "epoch manifest has an invalid part name",
            )
        })?;
    let path = directory.join(name);
    if !path
        .symlink_metadata()
        .is_ok_and(|metadata| metadata.is_file())
    {
        return Err(TransactionalParquetSink::fail(
            "recover",
            directory,
            "epoch is missing a prepared Parquet part",
        ));
    }
    if let Some(accumulator) = proof {
        let io = || TransactionalParquetSink::map_io("recover", path.clone());
        let mut file = std::fs::File::open(&path).map_err(io())?;
        let mut digest = Sha256::new();
        let bytes = std::io::copy(&mut file, &mut digest).map_err(io())?;
        accumulator.record(name, bytes, digest.finalize());
    }
    Ok(())
}

fn validate_recovery_inventory(directory: &Path, parts: &[Value]) -> Result<()> {
    let expected = parts
        .iter()
        .filter_map(Value::as_str)
        .chain(["manifest.json"])
        .collect::<BTreeSet<_>>();
    let io_error = || TransactionalParquetSink::map_io("recover", directory.to_path_buf());
    for entry in std::fs::read_dir(directory).map_err(io_error())? {
        let entry = entry.map_err(io_error())?;
        if !entry.file_type().map_err(io_error())?.is_file()
            || !entry
                .file_name()
                .to_str()
                .is_some_and(|name| expected.contains(name))
        {
            return Err(TransactionalParquetSink::fail(
                "recover",
                directory,
                "epoch contains an unexpected entry outside its prepared file inventory",
            ));
        }
    }
    Ok(())
}

#[async_trait]
impl TransactionalStreamSink for TransactionalParquetSink {
    fn set_checkpoint_lineage(&mut self, identity: [u8; 16]) {
        self.lineage = Uuid::from_bytes(identity);
    }

    async fn open(&mut self) -> Result<()> {
        let staging_root = self.config.staging_root();
        self.blocking(staging_root.clone(), "open", move || {
            std::fs::create_dir_all(&staging_root)
                .map_err(Self::map_io("open", staging_root.clone()))?;
            Ok(())
        })
        .await
    }

    async fn settle_open(&mut self) -> Result<()> {
        self.settle_pending().await
    }

    async fn begin_epoch(&mut self, epoch: Epoch) -> Result<()> {
        self.settle_pending().await?;
        let staging = self.config.staging_dir(epoch);
        let staging_root = self.config.staging_root();
        self.claim_writer().await?;
        let lineage = self.lineage.to_string();
        let committed = self.config.final_dir(epoch);
        self.part = 0;
        self.parts.clear();
        self.proof = PartProof::default();
        self.rows = 0;
        if let Some(buffer) = &mut self.buffer {
            buffer.reset();
        }
        self.blocking(staging.clone(), "begin_epoch", move || {
            if committed
                .try_exists()
                .map_err(Self::map_io("begin_epoch", committed.clone()))?
            {
                return Err(Self::fail(
                    "begin_epoch",
                    &committed,
                    "epoch already committed; use the owning checkpoint to recover",
                ));
            }
            if staging.exists() {
                let prepared = staging
                    .join("manifest.json")
                    .try_exists()
                    .map_err(Self::map_io("begin_epoch", staging.clone()))?;
                if prepared
                    && read_manifest(&staging).and_then(|mut m| m.remove("lineage"))
                        != Some(Value::String(lineage))
                {
                    return Err(Self::fail(
                        "begin_epoch",
                        &staging,
                        "prepared epoch belongs to another checkpoint lineage",
                    ));
                }
                std::fs::remove_dir_all(&staging)
                    .map_err(Self::map_io("begin_epoch", staging.clone()))?;
            }
            std::fs::create_dir_all(&staging).map_err(Self::map_io("begin_epoch", staging_root))?;
            Ok(())
        })
        .await?;
        self.epoch = Some(epoch);
        Ok(())
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        self.settle_pending().await?;
        let Some(epoch) = self.epoch else {
            return Err(Self::fail(
                "write",
                &self.config.output_dir(),
                "write before begin_epoch",
            ));
        };
        if self.buffer.is_some() {
            self.buffer_part(epoch, batch).await
        } else {
            self.stage_part(epoch, batch.clone()).await
        }
    }

    async fn pre_commit(&mut self, epoch: Epoch) -> Result<JsonMap> {
        let Some(active) = self.epoch else {
            return Err(Self::fail(
                "pre_commit",
                &self.config.output_dir(),
                "pre_commit before begin_epoch",
            ));
        };
        if active != epoch {
            return Err(Self::fail(
                "pre_commit",
                &self.config.output_dir(),
                "pre_commit names an inactive epoch",
            ));
        }
        self.flush_part(epoch).await?;
        let staging = self.config.staging_dir(epoch);
        if self.proof.count != self.parts.len() {
            return Err(Self::fail(
                "pre_commit",
                &staging,
                "incomplete Parquet part evidence",
            ));
        }
        let parts = self.parts.clone();
        let evidence = self.manifest_evidence(epoch, &self.parts, self.rows);
        let evidence_for_manifest = evidence.clone();
        self.blocking(staging.clone(), "pre_commit", move || {
            for name in parts {
                sync_file(&staging.join(name))?;
            }
            write_manifest(&staging, &evidence_for_manifest)
        })
        .await?;
        Ok(evidence)
    }

    async fn commit(&mut self, epoch: Epoch, pre_commit: &JsonMap) -> Result<()> {
        let staging = self.config.staging_dir(epoch);
        let final_dir = self.config.final_dir(epoch);
        self.claim_writer().await?;
        let evidence = pre_commit.clone();
        self.blocking(final_dir.clone(), "commit", move || {
            commit_staged(&staging, &final_dir, &evidence)
        })
        .await
    }

    async fn abort(&mut self, epoch: Epoch, _pre_commit: Option<&JsonMap>) -> Result<()> {
        let pending = self.settle_pending().await;
        if self.epoch != Some(epoch) {
            return pending;
        }
        let staging = self.config.staging_dir(epoch);
        self.epoch = None;
        self.parts.clear();
        self.proof = PartProof::default();
        self.rows = 0;
        if let Some(buffer) = &mut self.buffer {
            buffer.reset();
        }
        let aborted = self
            .blocking(staging.clone(), "abort", move || {
                if staging.exists() {
                    std::fs::remove_dir_all(&staging).map_err(|error| {
                        TransactionalParquetSink::fail("abort", &staging, &error.to_string())
                    })?;
                }
                Ok(())
            })
            .await;
        pending.and(aborted)
    }

    async fn recover(&mut self, recovery: &SinkRecovery) -> Result<()> {
        self.claim_writer().await?;
        let epoch = recovery.epoch();
        let output = self.config.output.clone();
        let staging = self.config.staging_dir(epoch);
        let final_dir = self.config.final_dir(epoch);
        let evidence = recovery.pre_commit().clone();
        let owner = evidence
            .get("lineage")
            .and_then(Value::as_str)
            .and_then(|id| Uuid::parse_str(id).ok());
        self.blocking(final_dir.clone(), "recover", move || {
            if evidence.is_empty() && !final_dir.exists() && !staging.exists() {
                return Ok(());
            }
            let directory = if final_dir.exists() {
                &final_dir
            } else {
                &staging
            };
            validate_recovery_identity(directory, &evidence, epoch, &output)?;
            if directory == &staging {
                validate_recovery_directory(directory, &evidence)?;
            }
            commit_staged(&staging, &final_dir, &evidence)
        })
        .await?;
        if let Some(owner) = owner {
            self.lineage = owner;
        }
        Ok(())
    }

    async fn close(&mut self) -> Result<()> {
        let result = self.settle_pending().await;
        self.epoch = None;
        self.writer = Arc::default();
        result
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::mpsc, time::Duration};

    use super::*;

    struct ReleaseBlockingWork(Option<mpsc::Sender<()>>);

    impl Drop for ReleaseBlockingWork {
        fn drop(&mut self) {
            if let Some(release) = self.0.take() {
                let _ = release.send(());
            }
        }
    }

    #[tokio::test]
    async fn test_cancelled_file_work_settles_before_epoch_abort() {
        let root = tempfile::tempdir().unwrap();
        let mut sink = TransactionalParquetSink::new(FileSinkConfig {
            root: root.path().to_path_buf(),
            output: "cancelled".into(),
        })
        .unwrap();
        sink.open().await.unwrap();
        sink.begin_epoch(Epoch::INITIAL).await.unwrap();
        let staging = sink.config.staging_dir(Epoch::INITIAL);
        let worker_staging = staging.clone();
        let (release, released) = mpsc::channel();
        let release = ReleaseBlockingWork(Some(release));
        let (started, start) = tokio::sync::oneshot::channel();
        let (finished, finish) = tokio::sync::oneshot::channel();
        let mut beginning = Box::pin(sink.blocking(staging.clone(), "begin_epoch", move || {
            started.send(()).unwrap();
            released.recv_timeout(Duration::from_secs(5)).unwrap();
            let result = std::fs::create_dir_all(&worker_staging).map_err(
                TransactionalParquetSink::map_io("begin_epoch", worker_staging),
            );
            let _ = finished.send(());
            result
        }));
        tokio::select! {
            result = &mut beginning => panic!("gated file work returned early: {result:?}"),
            result = start => result.unwrap(),
        }
        drop(beginning);
        let mut abort = Box::pin(sink.abort(Epoch::INITIAL, None));
        let early = tokio::time::timeout(Duration::from_millis(100), &mut abort).await;
        drop(release);
        let overtook_work = early.is_ok();
        match early {
            Ok(result) => result.unwrap(),
            Err(_) => abort.await.unwrap(),
        }
        tokio::time::timeout(Duration::from_secs(5), finish)
            .await
            .unwrap()
            .unwrap();
        assert!(
            !overtook_work,
            "epoch abort overtook cancelled blocking work"
        );
        assert!(
            !staging.exists(),
            "cancelled work recreated aborted staging"
        );
    }

    #[test]
    fn streaming_hash_writer_produces_bit_identical_parquet_and_proof() {
        use arrow::array::{Int64Array, StringArray};
        use arrow::datatypes::{DataType, Field, Schema};
        use calc_flow::FormatEncoder as _;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("part-0000.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("tag", DataType::Utf8, true),
        ]));
        let record = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec![Some("a"), None, Some("c")])),
            ],
        )
        .unwrap();
        let batch = Batch::table(vec![record], BatchMetadata::default()).unwrap();
        let codec = ParquetCodec::new(crate::parquet::IDENTITY_VERSION).unwrap();
        let expected_bytes = codec.encode(&batch).unwrap();
        let expected_sha = Sha256::digest(&expected_bytes);

        let (len, sha) = write_staged_part(&codec, &batch, &path).unwrap();
        let written_bytes = std::fs::read(&path).unwrap();
        assert_eq!(written_bytes, expected_bytes);
        assert_eq!(len, expected_bytes.len() as u64);
        assert_eq!(sha, expected_sha);

        // Partial file is cleaned up on encoding failure (non-table batch).
        let bad_path = dir.path().join("bad.parquet");
        let array_batch = Batch::static_array_bool("numpy", vec![1], None, vec![true]).unwrap();
        assert!(write_staged_part(&codec, &array_batch, &bad_path).is_err());
        assert!(!bad_path.exists());
    }
}
