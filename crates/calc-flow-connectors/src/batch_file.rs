//! Shared discovery and provenance for finite file scans.

use std::fs::{File, Metadata};
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use calc_flow::{
    CalcFlowError, ConnectorDescriptor, ConnectorError, ConnectorKind, ConnectorOperation,
    FiniteSourceFactory, FormatIdentity, JsonMap, OpenedFiniteSource, ProjectSourceBinding, Result,
    SecretResolver,
};

use crate::{
    batch_csv, batch_ipc, batch_ndjson, batch_parquet, file_connector_descriptor,
    file_connector_identity, options,
};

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
