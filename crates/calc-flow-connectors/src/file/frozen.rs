use super::{FileFormat, FileSource, FileSourceConfig, grouped};
use async_trait::async_trait;
use calc_flow::{
    Cursor, Result, SourceCapabilities, SourceEvent, SourceHistoryContext, SourceHistoryLimits,
    SourceHistoryManifestEntry, SourceHistoryReplayFactory, SourceHistorySegmentHandle,
    SourceHistorySpec, StreamSource,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::{Component, Path, PathBuf},
    sync::Arc,
};

const CONTRACT: &str = "file_frozen_v1";

struct ReplayFactory {
    config: FileSourceConfig,
    limits: SourceHistoryLimits,
    parquet_row_group_replay: bool,
}

impl SourceHistoryReplayFactory for ReplayFactory {
    fn create(&self, history: SourceHistoryContext) -> Result<Box<dyn StreamSource>> {
        let mut source = FrozenFileSource::construct(
            self.config.clone(),
            self.limits,
            self.parquet_row_group_replay,
        )?;
        let manifest =
            history
                .manifest()
                .ok_or_else(|| calc_flow::CalcFlowError::CheckpointMismatch {
                    message: "missing frozen replay history".into(),
                })?;
        source.inner.files = source.filenames(&manifest)?;
        source.inner.history = Some(history);
        Ok(Box::new(source.inner))
    }
}

/// A file snapshot archived in managed checkpoint storage before opening.
///
/// Recovery reads the archive even when the original files were changed or removed.
/// Use explicit source bindings with a managed `StreamingRunner`.
pub struct FrozenFileSource {
    inner: FileSource,
    limits: SourceHistoryLimits,
}

impl FrozenFileSource {
    /// Constructs a source without filesystem access.
    ///
    /// # Errors
    /// Returns a configuration error for invalid schema or decode limits.
    pub fn new(config: FileSourceConfig) -> Result<Self> {
        Self::with_limits(config, SourceHistoryLimits::default())
    }

    /// Constructs a source with explicit immutable-history limits.
    ///
    /// # Errors
    /// Returns a configuration error for invalid history or decode limits.
    pub fn with_limits(config: FileSourceConfig, limits: SourceHistoryLimits) -> Result<Self> {
        Self::construct(config, limits, false)
    }

    /// Constructs an archived Parquet source that can seek inside row groups.
    ///
    /// # Errors
    /// Returns a configuration error for a non-Parquet format, invalid
    /// history or decode limits, or an invalid schema.
    pub fn with_parquet_row_group_replay(
        config: FileSourceConfig,
        limits: SourceHistoryLimits,
    ) -> Result<Self> {
        Self::construct(config, limits, true)
    }

    fn construct(
        config: FileSourceConfig,
        limits: SourceHistoryLimits,
        parquet_row_group_replay: bool,
    ) -> Result<Self> {
        SourceHistorySpec::new(CONTRACT, limits)?;
        Ok(Self {
            inner: FileSource::with_replay_mode(config, parquet_row_group_replay)?,
            limits,
        })
    }

    fn configuration(&self) -> Value {
        let (format, header) = match self.inner.config.format {
            FileFormat::Csv { header } => ("csv", header),
            FileFormat::JsonLines => ("json", false),
            FileFormat::Parquet if self.inner.parquet_row_group_replay => {
                ("parquet_row_groups", false)
            }
            FileFormat::Parquet => ("parquet", false),
        };
        json!({
            "format": format,
            "header": header,
            "schema": self.inner.config.schema,
            "max_batch_rows": self.inner.config.max_batch_rows,
            "max_batch_bytes": self.inner.config.max_batch_bytes,
            "max_file_bytes": self.inner.config.max_file_bytes,
        })
    }

    fn filenames(&self, history: &SourceHistoryManifestEntry) -> Result<Vec<PathBuf>> {
        self.validate_history_configuration(history)?;
        let files = history
            .inline_metadata
            .get("files")
            .and_then(Value::as_array)
            .ok_or_else(invalid_history)?;
        if files.len() != history.segments.len() || files.len() > self.limits.max_segments {
            return Err(invalid_history());
        }
        let mut paths = Vec::with_capacity(files.len());
        for (index, file) in files.iter().enumerate() {
            let path = self.history_filename(
                file,
                index,
                &history.segments[index],
                paths.last().map(PathBuf::as_path),
            )?;
            paths.push(path);
        }
        Ok(paths)
    }

    fn validate_history_configuration(&self, history: &SourceHistoryManifestEntry) -> Result<()> {
        if self.inner.parquet_row_group_replay
            && history
                .inline_metadata
                .get("configuration")
                .and_then(|value| value.get("format"))
                == Some(&json!("parquet"))
        {
            return Err(FileSource::fail(
                "open",
                &self.inner.config.path,
                grouped::LEGACY_MIGRATION,
            ));
        }
        if history.contract != CONTRACT
            || history.format_version != calc_flow::SOURCE_HISTORY_FORMAT_VERSION
            || history.inline_metadata.len() != 2
            || history.inline_metadata.get("configuration") != Some(&self.configuration())
        {
            return Err(invalid_history());
        }
        Ok(())
    }

    fn history_filename(
        &self,
        file: &Value,
        index: usize,
        handle: &SourceHistorySegmentHandle,
        previous: Option<&Path>,
    ) -> Result<PathBuf> {
        let name = file.as_str().ok_or_else(invalid_history)?;
        let path = PathBuf::from(name);
        if path.components().count() != 1
            || !matches!(path.components().next(), Some(Component::Normal(_)))
            || previous.is_some_and(|last| last >= path.as_path())
            || handle.segment_id() != segment_id(index)
            || handle.byte_len() > self.inner.config.max_file_bytes
        {
            return Err(invalid_history());
        }
        Ok(path)
    }

    async fn capture(&mut self, history: &SourceHistoryContext) -> Result<()> {
        let files = history
            .discover_files(
                &self.inner.config.path,
                self.inner.config.format.expected_extension(),
            )
            .await?;
        let mut names = Vec::with_capacity(files.len());
        for (index, path) in files.iter().enumerate() {
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .ok_or_else(|| FileSource::fail("open", path, "file identity must be UTF-8"))?;
            history
                .archive_file(&segment_id(index), path, self.inner.config.max_file_bytes)
                .await?;
            names.push(json!(name));
        }
        history.seal(BTreeMap::from([
            ("files".into(), Value::Array(names)),
            ("configuration".into(), self.configuration()),
        ]))
    }
}

pub(super) fn segment_id(index: usize) -> String {
    format!("file-{index:020}")
}

#[async_trait]
impl StreamSource for FrozenFileSource {
    fn capabilities(&self) -> SourceCapabilities {
        self.inner.capabilities()
    }

    fn history_spec(&self) -> Option<SourceHistorySpec> {
        Some(SourceHistorySpec {
            contract: CONTRACT.into(),
            limits: self.limits,
        })
    }
    fn history_replay_factory(&self) -> Option<Arc<dyn SourceHistoryReplayFactory>> {
        Some(Arc::new(ReplayFactory {
            config: self.inner.config.clone(),
            limits: self.limits,
            parquet_row_group_replay: self.inner.parquet_row_group_replay,
        }))
    }

    fn validate_history(&self, history: &SourceHistoryManifestEntry) -> Result<()> {
        self.filenames(history).map(|_| ())
    }

    async fn prepare_history(&mut self, history: SourceHistoryContext) -> Result<()> {
        if history.manifest().is_none() {
            self.capture(&history).await?;
        }
        self.inner.files = self.filenames(&history.manifest().ok_or_else(|| {
            calc_flow::CalcFlowError::Internal {
                message: "missing frozen descriptor".into(),
            }
        })?)?;
        self.inner.history = Some(history);
        Ok(())
    }

    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        if self.inner.history.is_none() {
            return Err(FileSource::fail(
                "open",
                &self.inner.config.path,
                "frozen history requires managed runtime preparation",
            ));
        }
        self.inner.open(cursor).await
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        self.inner.next().await
    }

    async fn close(&mut self) -> Result<()> {
        self.inner.close().await
    }
}

fn invalid_history() -> calc_flow::CalcFlowError {
    calc_flow::CalcFlowError::CheckpointMismatch {
        message: "invalid frozen file history".into(),
    }
}
