//! Shared discovery and provenance for finite file scans.

use std::fs::{File, Metadata};
use std::path::{Component, Path, PathBuf};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::time::{SystemTime, UNIX_EPOCH};

use arrow::record_batch::RecordBatch;
use async_trait::async_trait;
use calc_flow::{
    CalcFlowError, ConnectorDescriptor, ConnectorError, ConnectorKind, ConnectorOperation,
    FiniteSourceFactory, FormatIdentity, JsonMap, OpenedFiniteSource, ProjectSourceBinding, Result,
    SecretResolver,
};
use datafusion::common::DataFusionError;
use tokio::sync::mpsc::Sender;

use crate::{
    batch_csv, batch_ipc, batch_ndjson, batch_parquet, file_connector_descriptor,
    file_connector_identity, options,
};

pub(crate) type BatchSender = Sender<datafusion::common::Result<RecordBatch>>;

fn scan_error(path: &Path, error: CalcFlowError) -> DataFusionError {
    DataFusionError::External(Box::new(error)).context(path.display().to_string())
}

/// Decode concurrently, but drain the bounded per-file queues in snapshot order.
pub(crate) fn read_ordered(
    files: &[(PathBuf, FileStamp)],
    sender: &BatchSender,
    workers: usize,
    capacity: usize,
    format: &str,
    read: impl Fn(&Path, &FileStamp, &BatchSender) -> Result<()>,
    prefetch: impl Fn(&Path, &FileStamp, &SyncSender<RecordBatch>) -> Result<()> + Copy + Send,
) -> datafusion::common::Result<()> {
    if workers <= 1 || files.len() < 2 {
        return read_sequential(files, sender, read);
    }

    for wave in files.chunks(workers) {
        if sender.is_closed() {
            break;
        }
        std::thread::scope(|scope| {
            let mut receivers = Vec::with_capacity(wave.len());
            let mut handles = Vec::with_capacity(wave.len());
            for (path, stamp) in wave {
                let (tx, rx) = sync_channel(capacity);
                receivers.push(rx);
                handles.push(scope.spawn(move || prefetch(path, stamp, &tx)));
            }
            // Drop all receivers before joining. File errors travel only via the
            // worker results, which we inspect in snapshot order.
            forward_receivers(receivers, sender);
            join_workers(wave, handles, format)
        })?;
    }
    Ok(())
}

fn read_sequential(
    files: &[(PathBuf, FileStamp)],
    sender: &BatchSender,
    read: impl Fn(&Path, &FileStamp, &BatchSender) -> Result<()>,
) -> datafusion::common::Result<()> {
    for (path, stamp) in files {
        if sender.is_closed() {
            break;
        }
        read(path, stamp, sender).map_err(|error| scan_error(path, error))?;
    }
    Ok(())
}

fn forward_receivers(receivers: Vec<Receiver<RecordBatch>>, sender: &BatchSender) {
    for rx in receivers {
        for batch in rx {
            if sender.blocking_send(Ok(batch)).is_err() {
                return;
            }
        }
    }
}

fn join_workers(
    wave: &[(PathBuf, FileStamp)],
    handles: Vec<std::thread::ScopedJoinHandle<'_, Result<()>>>,
    format: &str,
) -> datafusion::common::Result<()> {
    let mut first_err = None;
    for ((path, _), handle) in wave.iter().zip(handles) {
        let worker = handle.join().map_err(|_| {
            DataFusionError::Execution(format!("{format} prefetch worker panicked"))
        })?;
        if first_err.is_none()
            && let Err(error) = worker
        {
            first_err = Some(scan_error(path, error));
        }
    }
    match first_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

pub(crate) const DEFAULT_BATCH_ROWS: usize = 8192;
pub(crate) const DEFAULT_BATCH_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const MAX_ROW_LIMIT: usize = 1_000_000;
pub(crate) const MAX_BYTE_LIMIT: usize = 1024 * 1024 * 1024;

#[derive(Clone, Copy)]
pub(crate) enum FileFormat {
    ArrowIpc,
    Csv,
    Ndjson,
    Parquet,
}

impl FileFormat {
    fn parse(binding: &ProjectSourceBinding) -> Result<Self> {
        match binding
            .format
            .as_ref()
            .map(|format| (format.name.as_str(), format.version.as_str()))
        {
            Some((batch_ipc::IDENTITY, "1")) => Ok(Self::ArrowIpc),
            Some(("csv", "1")) => Ok(Self::Csv),
            Some(("json", "1")) => Ok(Self::Ndjson),
            Some(("parquet", "1")) => Ok(Self::Parquet),
            _ => Err(invalid(
                "format",
                "finite file sources require arrow_ipc/1, csv/1, json/1, or parquet/1",
            )),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::ArrowIpc => batch_ipc::IDENTITY,
            Self::Csv => "csv",
            Self::Ndjson => "json",
            Self::Parquet => "parquet",
        }
    }

    fn extensions(self) -> &'static [&'static str] {
        match self {
            Self::ArrowIpc => &["arrow"],
            Self::Csv => &["csv"],
            Self::Ndjson => &["jsonl", "ndjson"],
            Self::Parquet => &["parquet"],
        }
    }

    pub(crate) fn domain(self) -> &'static [u8] {
        match self {
            Self::ArrowIpc => b"calc-flow/batch-arrow-ipc/input-snapshot/v1",
            Self::Csv => b"calc-flow/batch-csv/input-snapshot/v1",
            Self::Ndjson => b"calc-flow/batch-ndjson/input-snapshot/v1",
            Self::Parquet => b"calc-flow/batch-parquet/input-snapshot/v1",
        }
    }
}

pub(crate) struct FileBatchSourceFactory(ConnectorDescriptor);

impl FileBatchSourceFactory {
    pub(crate) fn new() -> Self {
        let mut descriptor = file_connector_descriptor();
        descriptor.kind = ConnectorKind::Source;
        descriptor.formats = [
            FileFormat::ArrowIpc,
            FileFormat::Csv,
            FileFormat::Ndjson,
            FileFormat::Parquet,
        ]
        .into_iter()
        .map(|format| FormatIdentity::new(format.name(), "1").expect("fixed format identity"))
        .collect();
        descriptor.config_schema = JsonMap::from([
            ("path".into(), "string".into()),
            ("max_batch_rows".into(), "u64".into()),
            ("max_batch_bytes".into(), "u64".into()),
            ("header".into(), "boolean".into()),
        ]);
        Self(descriptor)
    }
}

#[async_trait]
impl FiniteSourceFactory for FileBatchSourceFactory {
    fn provides_local_snapshot(&self) -> bool {
        true
    }

    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.0
    }

    fn validate(&self, binding: &ProjectSourceBinding) -> Result<()> {
        match FileFormat::parse(binding)? {
            FileFormat::ArrowIpc => batch_ipc::validate(binding),
            FileFormat::Csv => batch_csv::validate(binding),
            FileFormat::Ndjson => batch_ndjson::validate(binding),
            FileFormat::Parquet => batch_parquet::validate(binding),
        }
    }

    async fn open(
        &self,
        binding: &ProjectSourceBinding,
        _secrets: &dyn SecretResolver,
    ) -> Result<OpenedFiniteSource> {
        match FileFormat::parse(binding)? {
            FileFormat::ArrowIpc => batch_ipc::open(binding).await,
            FileFormat::Csv => batch_csv::open(binding).await,
            FileFormat::Ndjson => batch_ndjson::open(binding).await,
            FileFormat::Parquet => batch_parquet::open(binding).await,
        }
    }
}

pub(crate) fn invalid(field: &str, message: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: field.into(),
        message: message.into(),
    }
}

pub(crate) fn failure(operation: &str, error: impl std::fmt::Display) -> CalcFlowError {
    CalcFlowError::Connector(ConnectorError::new(
        file_connector_identity(),
        ConnectorOperation::new(operation).expect("operation name is non-empty"),
        &error.to_string(),
    ))
}

pub(crate) fn bounded_option(
    options: &JsonMap,
    key: &str,
    default: usize,
    limit: usize,
) -> Result<usize> {
    match options::u64_option(options, key)? {
        Some(value) => usize::try_from(value)
            .ok()
            .filter(|number| (1..=limit).contains(number))
            .ok_or_else(|| invalid(key, &format!("expected 1 through {limit}"))),
        None => Ok(default),
    }
}

pub(crate) fn binding_path(options: &JsonMap) -> Result<PathBuf> {
    let path = PathBuf::from(options::required_str(options, "path")?);
    if path.as_os_str().is_empty() || path.components().any(|part| part == Component::ParentDir) {
        return Err(invalid(
            "path",
            "expected a local path without parent traversal",
        ));
    }
    Ok(path)
}

pub(crate) fn check_options(options: &JsonMap, allowed: &[&str]) -> Result<()> {
    if let Some(name) = options
        .keys()
        .find(|name| !allowed.contains(&name.as_str()))
    {
        return Err(invalid(name, "unsupported finite file option"));
    }
    Ok(())
}

#[derive(Debug, Eq, PartialEq)]
pub(crate) struct FileStamp {
    pub(crate) bytes: u64,
    modified: SystemTime,
    #[cfg(unix)]
    device: u64,
    #[cfg(unix)]
    inode: u64,
    #[cfg(unix)]
    changed: (i64, i64),
}

impl FileStamp {
    fn from_metadata(metadata: &Metadata) -> std::io::Result<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        if !metadata.is_file() {
            return Err(std::io::Error::other("expected a regular file"));
        }
        Ok(Self {
            bytes: metadata.len(),
            modified: metadata.modified()?,
            #[cfg(unix)]
            device: metadata.dev(),
            #[cfg(unix)]
            inode: metadata.ino(),
            #[cfg(unix)]
            changed: (metadata.ctime(), metadata.ctime_nsec()),
        })
    }

    pub(crate) fn at(path: &Path) -> std::io::Result<Self> {
        Self::from_metadata(&std::fs::symlink_metadata(path)?)
    }
}

pub(crate) fn snapshot_paths(
    path: &Path,
    format: FileFormat,
) -> std::io::Result<(PathBuf, Vec<PathBuf>)> {
    let metadata = std::fs::symlink_metadata(path)?;
    let root = std::fs::canonicalize(path)?;
    if metadata.is_file() {
        return Ok((root.clone(), vec![root]));
    }
    if !metadata.is_dir() {
        return Err(std::io::Error::other(
            "input must be a regular file or directory",
        ));
    }
    let files = directory_files(&root, format)?;
    Ok((root, files))
}

fn directory_files(root: &Path, format: FileFormat) -> std::io::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(root)? {
        let entry = entry?;
        let file = entry.path();
        validate_directory_entry(&file, entry.file_type()?.is_file(), format)?;
        files.push(file);
        if files.len() > 4096 {
            return Err(std::io::Error::other(
                "input directory exceeds the 4096 file limit",
            ));
        }
    }
    files.sort();
    Ok(files)
}

fn validate_directory_entry(file: &Path, regular: bool, format: FileFormat) -> std::io::Result<()> {
    if !regular {
        return Err(std::io::Error::other(
            "input directory entries must be regular files",
        ));
    }
    if !file.extension().is_some_and(|suffix| {
        format
            .extensions()
            .iter()
            .any(|accepted| suffix.eq_ignore_ascii_case(accepted))
    }) {
        return Err(std::io::Error::other(format!(
            "input directory contains a file outside the {} format",
            format.name()
        )));
    }
    Ok(())
}

pub(crate) fn source_identity(binding: &ProjectSourceBinding) -> Result<(PathBuf, String)> {
    let format = FileFormat::parse(binding)?;
    let path = binding_path(&binding.options)?;
    let (root, paths) = snapshot_paths(&path, format).map_err(|error| failure("open", error))?;
    let stamps = paths
        .iter()
        .map(|path| FileStamp::at(path).map_err(|error| failure("open", error)))
        .collect::<Result<Vec<_>>>()?;
    let identity = snapshot_identity(&root, format.domain(), paths.iter().zip(&stamps));
    Ok((root, identity))
}

pub(crate) fn snapshot_identity<'a>(
    root: &Path,
    domain: &[u8],
    files: impl IntoIterator<Item = (&'a PathBuf, &'a FileStamp)>,
) -> String {
    use sha2::{Digest, Sha256};
    let mut digest = Sha256::new();
    let mut hash = |value: &[u8]| {
        digest.update((value.len() as u64).to_le_bytes());
        digest.update(value);
    };
    hash(domain);
    hash(root.as_os_str().as_encoded_bytes());
    for (file, stamp) in files {
        hash(file.as_os_str().as_encoded_bytes());
        hash(&stamp.bytes.to_le_bytes());
        let (sign, time) = match stamp.modified.duration_since(UNIX_EPOCH) {
            Ok(time) => (1, time),
            Err(error) => (0, error.duration()),
        };
        hash(&[sign]);
        hash(&time.as_secs().to_le_bytes());
        hash(&time.subsec_nanos().to_le_bytes());
        #[cfg(unix)]
        for value in [
            stamp.device.to_le_bytes(),
            stamp.inode.to_le_bytes(),
            stamp.changed.0.to_le_bytes(),
            stamp.changed.1.to_le_bytes(),
        ] {
            hash(&value);
        }
    }
    format!("{:x}", digest.finalize())
}

pub(crate) fn open_unchanged(path: &Path, stamp: &FileStamp) -> std::io::Result<File> {
    let file = File::open(path)?;
    if &FileStamp::from_metadata(&file.metadata()?)? != stamp || &FileStamp::at(path)? != stamp {
        return Err(std::io::Error::other("file input changed during the run"));
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use std::time::Duration;

    fn inputs(dir: &Path) -> Vec<(PathBuf, FileStamp)> {
        ["first", "second", "third"]
            .map(|name| {
                let path = dir.join(name);
                std::fs::write(&path, b"x").unwrap();
                let stamp = FileStamp::at(&path).unwrap();
                (path, stamp)
            })
            .into()
    }

    #[test]
    fn test_ordered_scan_reports_first_file_error_in_serial_and_parallel() {
        let dir = tempfile::tempdir().unwrap();
        let files = inputs(dir.path());
        let (sender, _receiver) = tokio::sync::mpsc::channel(1);
        for workers in [1, 2] {
            let error = read_ordered(
                &files,
                &sender,
                workers,
                1,
                "CSV",
                |_, _, _| Err(failure("read", "unreadable")),
                |_, _, _| Err(failure("read", "unreadable")),
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains(&files[0].0.display().to_string()), "{error}");
            assert!(error.contains("unreadable"));
        }
    }

    #[test]
    fn test_full_downstream_preserves_every_batch_across_files() {
        use arrow::array::{ArrayRef, Int64Array};

        let (sender, mut receiver) = tokio::sync::mpsc::channel(1);
        let batches = (0..33)
            .map(|id| {
                let column: ArrayRef = Arc::new(Int64Array::from(vec![id]));
                RecordBatch::try_from_iter([("id", column)]).unwrap()
            })
            .collect::<Vec<_>>();
        sender.try_send(Ok(batches[0].clone())).unwrap();
        let mut files = Vec::new();
        for group in batches[1..].chunks(16) {
            let (tx, rx) = sync_channel(group.len());
            for batch in group {
                tx.send(batch.clone()).unwrap();
            }
            files.push(rx);
        }
        let forward = std::thread::spawn(move || forward_receivers(files, &sender));
        for expected in batches {
            assert_eq!(receiver.blocking_recv().unwrap().unwrap(), expected);
        }
        assert!(receiver.blocking_recv().is_none());
        forward.join().unwrap();
    }

    #[test]
    fn test_downstream_close_unblocks_prefetch_and_skips_next_wave() {
        let dir = tempfile::tempdir().unwrap();
        let files = inputs(dir.path());
        let (sender, mut receiver) = tokio::sync::mpsc::channel(1);
        let (done, finished) = std::sync::mpsc::channel();
        let scan = std::thread::spawn(move || {
            let stopped = AtomicUsize::new(0);
            let batch = RecordBatch::new_empty(Arc::new(arrow::datatypes::Schema::empty()));
            read_ordered(
                &files,
                &sender,
                2,
                1,
                "NDJSON",
                |_, _, _| panic!("expected parallel scan"),
                |_, _, tx| {
                    while tx.send(batch.clone()).is_ok() {}
                    stopped.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
            )
            .unwrap();
            done.send(stopped.into_inner()).unwrap();
        });
        receiver.blocking_recv().unwrap().unwrap();
        drop(receiver);
        assert_eq!(finished.recv_timeout(Duration::from_secs(5)).unwrap(), 2);
        scan.join().unwrap();
    }
}
