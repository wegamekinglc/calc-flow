//! The file/directory snapshot source (feature `file`).
//!
//! The source scans one file or one flat directory of regular files,
//! orders them by stable file identity (lexicographic file name), and
//! emits bounded immutable batches through the registered format codecs.
//! Replay cursors carry the file identity plus the consumed row offset;
//! newline JSON advances per bounded chunk. CSV and legacy Parquet emit
//! one bounded batch per nonempty file. Parquet row-group replay can resume
//! inside a group using an exact input snapshot. Discovery fails closed on symlinks, subdirectories,
//! unexpected extensions, path traversal, and files above the configured
//! byte ceiling.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use async_trait::async_trait;
use calc_flow::{
    ArrowFieldSpec, Batch, ConnectorError, ConnectorIdentity, ConnectorOperation, Cursor,
    DecodeBounds, FormatDecoder, FormatIdentity, Result, SourceCapabilities, SourceEvent,
    SourceSchema, StreamSource,
};
use serde_json::Value;

mod frozen;
mod grouped;
pub use frozen::FrozenFileSource;

use crate::arrow_schema::{bounded_table_batch, codec_connector_identity, schema_from_spec};
use crate::csv::CsvCodec;
use crate::json_lines::JsonLinesCodec;
use crate::options::{bool_option, required_str, u64_option};

/// Default ceiling for one decoded file payload.
pub const DEFAULT_MAX_FILE_BYTES: u64 = 256 * 1024 * 1024;
/// Default row bound for one decoded batch; fits the default edge
/// budget of 10,000 rows.
pub const DEFAULT_MAX_BATCH_ROWS: u64 = 8_192;
/// Default byte bound for one decoded batch.
pub const DEFAULT_MAX_BATCH_BYTES: u64 = 8 * 1024 * 1024;

/// The selected wire format and its codec options.
#[derive(Clone, Debug)]
pub enum FileFormat {
    /// RFC 4180-style CSV with an optional header record.
    Csv { header: bool },
    /// Newline-delimited JSON objects.
    JsonLines,
    /// Parquet columnar files.
    Parquet,
}

impl FileFormat {
    /// Parses the data-only format vocabulary.
    ///
    /// # Errors
    ///
    /// Returns [`calc_flow::CalcFlowError::InvalidArgument`] for an
    /// unknown format name.
    pub fn parse(value: &str, header: bool) -> Result<Self> {
        match value {
            "csv" => Ok(Self::Csv { header }),
            "json" => Ok(Self::JsonLines),
            "parquet" => Ok(Self::Parquet),
            other => Err(calc_flow::CalcFlowError::InvalidArgument {
                field: "format".into(),
                message: format!("unsupported file format {other:?}"),
            }),
        }
    }

    fn expected_extension(&self) -> &'static str {
        match self {
            Self::Csv { .. } => "csv",
            Self::JsonLines => "json",
            Self::Parquet => "parquet",
        }
    }

    fn decode_owned(
        &self,
        bytes: FileBytes,
        bounds: &DecodeBounds,
        schema: &[ArrowFieldSpec],
    ) -> Result<(FormatIdentity, Vec<RecordBatch>)> {
        match self {
            Self::Csv { header } => {
                let codec = CsvCodec::new(crate::csv::IDENTITY_VERSION, *header)?;
                let batches = codec.decode_records(bytes.bytes(), bounds, schema)?;
                Ok((codec.identity(), batches))
            }
            Self::Parquet => {
                let codec = crate::parquet::ParquetCodec::new(crate::parquet::IDENTITY_VERSION)?;
                let batches = codec.decode_records_bytes(bytes.into_bytes(), bounds, schema)?;
                Ok((codec.identity(), batches))
            }
            Self::JsonLines => unreachable!("json advances through the line cache"),
        }
    }
}

/// Data-only configuration for one file snapshot source.
#[derive(Clone, Debug)]
pub struct FileSourceConfig {
    /// File or flat directory to scan.
    pub path: PathBuf,
    /// Wire format of the scanned files.
    pub format: FileFormat,
    /// Optional explicit Arrow schema every file must match.
    pub schema: Vec<ArrowFieldSpec>,
    /// Row bound of one decoded batch.
    pub max_batch_rows: u64,
    /// Byte bound of one decoded batch.
    pub max_batch_bytes: u64,
    /// Ceiling for one decoded file payload.
    pub max_file_bytes: u64,
}

impl FileSourceConfig {
    /// Parses the configuration from connector options.
    ///
    /// # Errors
    ///
    /// Option-key admission against the registered descriptor happens in
    /// the core registry; this parser validates the values it reads. Use
    /// [`FileSource::from_options`] to construct a source from complete
    /// project options, including optional Parquet row-group replay.
    ///
    /// Returns [`calc_flow::CalcFlowError::InvalidArgument`] naming the
    /// offending option for a missing path or format, a path containing
    /// `..` traversal, or a non-positive bound.
    pub fn from_options(options: &calc_flow::JsonMap) -> Result<Self> {
        let path = parse_path(options)?;
        let format = FileFormat::parse(
            required_str(options, "format")?,
            bool_option(options, "header")?.unwrap_or(true),
        )?;
        let (max_batch_rows, max_batch_bytes, max_file_bytes) = parse_bounds(options)?;
        Ok(Self {
            path,
            format,
            schema: parse_schema(options)?,
            max_batch_rows,
            max_batch_bytes,
            max_file_bytes,
        })
    }

    fn bounds(&self) -> Result<DecodeBounds> {
        DecodeBounds::new(self.max_batch_rows, self.max_batch_bytes)
    }
}

fn require_parquet_replay(config: &FileSourceConfig) -> Result<()> {
    if matches!(config.format, FileFormat::Parquet) {
        return Ok(());
    }
    Err(calc_flow::CalcFlowError::InvalidArgument {
        field: "parquet_row_group_replay".into(),
        message: "row-group replay requires format=parquet".into(),
    })
}

fn parse_bounds(options: &calc_flow::JsonMap) -> Result<(u64, u64, u64)> {
    Ok((
        u64_option(options, "max_batch_rows")?.unwrap_or(DEFAULT_MAX_BATCH_ROWS),
        u64_option(options, "max_batch_bytes")?.unwrap_or(DEFAULT_MAX_BATCH_BYTES),
        u64_option(options, "max_file_bytes")?.unwrap_or(DEFAULT_MAX_FILE_BYTES),
    ))
}

fn parse_path(options: &calc_flow::JsonMap) -> Result<PathBuf> {
    let path = PathBuf::from(required_str(options, "path")?);
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir | Component::CurDir))
    {
        return Err(calc_flow::CalcFlowError::InvalidArgument {
            field: "path".into(),
            message: "file source paths must name a file or directory without traversal".into(),
        });
    }
    Ok(path)
}

fn parse_schema(options: &calc_flow::JsonMap) -> Result<Vec<ArrowFieldSpec>> {
    match options.get("schema") {
        None => Ok(Vec::new()),
        Some(value) => {
            serde_json::from_value::<Vec<ArrowFieldSpec>>(value.clone()).map_err(|error| {
                calc_flow::CalcFlowError::InvalidArgument {
                    field: "schema".into(),
                    message: format!("schema must be a field list: {error}"),
                }
            })
        }
    }
}

/// The finite file snapshot source.
pub struct FileSource {
    config: FileSourceConfig,
    schema_specs: Arc<[ArrowFieldSpec]>,
    exact_schema: Option<SchemaRef>,
    capabilities: SourceCapabilities,
    files: Vec<PathBuf>,
    file_index: usize,
    row_offset: u64,
    line_cache: Option<JsonLineCache>,
    scan: grouped::Scan,
    parquet_row_group_replay: bool,
    history: Option<calc_flow::SourceHistoryContext>,
    sequence: u64,
}

enum FileBytes {
    Local(Vec<u8>),
    History(calc_flow::SourceHistoryBytes),
}

impl FileBytes {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Local(bytes) => bytes,
            Self::History(bytes) => bytes.bytes(),
        }
    }

    fn into_bytes(self) -> bytes::Bytes {
        match self {
            Self::Local(bytes) => bytes::Bytes::from(bytes),
            Self::History(bytes) => bytes::Bytes::copy_from_slice(bytes.bytes()),
        }
    }
}

struct JsonLineCache {
    bytes: Arc<FileBytes>,
    offset: usize,
}

impl JsonLineCache {
    fn next_line(&self, offset: usize) -> Option<(usize, &[u8])> {
        next_line_range(self.bytes.bytes(), offset)
            .map(|(next, start, end)| (next, &self.bytes.bytes()[start..end]))
    }
}

fn next_line_range(bytes: &[u8], mut offset: usize) -> Option<(usize, usize, usize)> {
    while offset < bytes.len() {
        let end = bytes[offset..]
            .iter()
            .position(|byte| *byte == b'\n')
            .map_or(bytes.len(), |end| offset + end);
        let next = end.saturating_add(1).min(bytes.len());
        if end > offset {
            return Some((next, offset, end));
        }
        offset = next;
    }
    None
}

impl FileSource {
    /// Builds a file source from complete project connector options.
    ///
    /// Set `parquet_row_group_replay = true` with `format = "parquet"` to
    /// emit bounded batches and resume inside a row group.
    ///
    /// # Errors
    /// Returns the option, schema, or decode bound validation error.
    pub fn from_options(options: &calc_flow::JsonMap) -> Result<Self> {
        let config = FileSourceConfig::from_options(options)?;
        let replay = bool_option(options, "parquet_row_group_replay")?.unwrap_or(false);
        Self::with_replay_mode(config, replay)
    }

    /// Builds a Parquet source that can seek inside row groups.
    ///
    /// # Errors
    /// Returns an error for a non-Parquet format, invalid bounds, or an invalid schema.
    pub fn new_with_parquet_row_group_replay(config: FileSourceConfig) -> Result<Self> {
        Self::with_replay_mode(config, true)
    }

    /// Builds the source and freezes its preflight capabilities.
    ///
    /// # Errors
    ///
    /// Returns the configuration error for invalid bounds or schema
    /// specifications.
    pub fn new(config: FileSourceConfig) -> Result<Self> {
        Self::with_replay_mode(config, false)
    }

    fn with_replay_mode(config: FileSourceConfig, parquet_row_group_replay: bool) -> Result<Self> {
        if parquet_row_group_replay {
            require_parquet_replay(&config)?;
        }
        let (exact_schema, schema) = if config.schema.is_empty() {
            (None, SourceSchema::DynamicOrUnknown)
        } else {
            let parsed = schema_from_spec(&config.schema)?;
            (Some(Arc::clone(&parsed)), SourceSchema::Exact(parsed))
        };
        let bounds = config.bounds()?;
        let capabilities = SourceCapabilities {
            replay_positioning: calc_flow::ReplayPositioning::ExactPauseReportAndSeek,
            delivery: calc_flow::SourceDeliveryCapability::Lossless,
            max_batch_rows: usize::try_from(bounds.max_rows).unwrap_or(usize::MAX),
            max_batch_bytes: usize::try_from(bounds.max_bytes).unwrap_or(usize::MAX),
            schema,
            native_watermarks: calc_flow::NativeWatermarkCapability::NeverEmits,
        };
        let schema_specs: Arc<[ArrowFieldSpec]> = Arc::from(config.schema.as_slice());
        Ok(Self {
            config,
            schema_specs,
            exact_schema,
            capabilities,
            files: Vec::new(),
            file_index: 0,
            row_offset: 0,
            line_cache: None,
            scan: grouped::Scan::default(),
            parquet_row_group_replay,
            history: None,
            sequence: 0,
        })
    }

    fn identity() -> ConnectorIdentity {
        codec_connector_identity(
            &FormatIdentity::new("file", "2.0.0")
                .expect("the file connector identity is non-empty"),
        )
    }

    fn fail(operation: &str, path: &Path, detail: &str) -> calc_flow::CalcFlowError {
        calc_flow::CalcFlowError::Connector(ConnectorError::new(
            Self::identity(),
            ConnectorOperation::new(operation).expect("operation name is non-empty"),
            &format!("{}: {detail}", path.display()),
        ))
    }

    async fn discover(&mut self) -> Result<()> {
        let path = self.config.path.clone();
        let expected = self.config.format.expected_extension();
        let discover_path = path.clone();
        let files = tokio::task::spawn_blocking(move || discover_files(&discover_path, expected))
            .await
            .map_err(|error| Self::fail("open", &path, &error.to_string()))??;
        self.files = files;
        Ok(())
    }

    fn cursor_for(&self, file_index: usize, row: u64) -> Result<Cursor> {
        let sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| Self::fail("read", &self.config.path, "batch sequence exhausted"))?;
        let name = self
            .files
            .get(file_index)
            .and_then(|path| path.file_name())
            .and_then(|name| name.to_str())
            .unwrap_or_default()
            .to_string();
        let order = cursor_order(file_index, row).to_vec();
        let payload = BTreeMap::from([
            ("file".to_string(), Value::String(name)),
            ("row".to_string(), Value::from(row)),
            ("sequence".to_string(), Value::from(sequence)),
        ]);
        Cursor::unbound(order, payload)
    }

    fn decode_cursor(&self, cursor: &Cursor, fields: usize) -> Result<(usize, u64, u64)> {
        let invalid = |field| {
            Self::fail(
                "open",
                &self.config.path,
                &format!("invalid cursor.{field}"),
            )
        };
        let payload = cursor.payload();
        let file = payload
            .get("file")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("file"))?;
        let row = payload
            .get("row")
            .and_then(Value::as_u64)
            .ok_or_else(|| invalid("row"))?;
        let sequence = payload
            .get("sequence")
            .and_then(Value::as_u64)
            .ok_or_else(|| invalid("sequence"))?;
        let index = self.cursor_file_index(file)?;
        let position = (index, row, sequence);
        if !cursor_matches(cursor, fields, position) {
            return Err(Self::fail(
                "open",
                &self.config.path,
                "invalid cursor position",
            ));
        }
        Ok(position)
    }

    fn cursor_file_index(&self, file: &str) -> Result<usize> {
        self.files
            .iter()
            .position(|path| path.file_name().and_then(|name| name.to_str()) == Some(file))
            .ok_or_else(|| {
                Self::fail(
                    "open",
                    &self.config.path,
                    &format!("cursor names unknown file {file:?}"),
                )
            })
    }

    async fn read_file(&mut self, path: &Path) -> Result<FileBytes> {
        if let Some(history) = &self.history {
            return history
                .load(&frozen::segment_id(self.file_index))
                .await
                .map(FileBytes::History);
        }
        let detail_path = path.to_path_buf();
        let ceiling = self.config.max_file_bytes;
        tokio::task::spawn_blocking(move || read_local_file_sync(&detail_path, ceiling))
            .await
            .map_err(|error| Self::fail("read", path, &error.to_string()))?
            .map(FileBytes::Local)
    }

    async fn decode_history_file(
        history: &calc_flow::SourceHistoryContext,
        file_index: usize,
        path: &Path,
        format: FileFormat,
        bounds: DecodeBounds,
        schema: Arc<[ArrowFieldSpec]>,
    ) -> Result<Option<Batch>> {
        let bytes = history
            .load(&frozen::segment_id(file_index))
            .await
            .map(FileBytes::History)?;
        tokio::task::spawn_blocking(move || decode_file_batch(bytes, &format, &bounds, &schema))
            .await
            .map_err(|error| Self::fail("read", path, &error.to_string()))?
    }

    async fn decode_current_file(&mut self, path: &Path) -> Result<Option<Batch>> {
        let bounds = self.config.bounds()?;
        let format = self.config.format.clone();
        let schema = Arc::clone(&self.schema_specs);
        if let Some(history) = &self.history {
            return Self::decode_history_file(
                history,
                self.file_index,
                path,
                format,
                bounds,
                schema,
            )
            .await;
        }
        let detail_path = path.to_path_buf();
        let ceiling = self.config.max_file_bytes;
        tokio::task::spawn_blocking(move || {
            let bytes = FileBytes::Local(read_local_file_sync(&detail_path, ceiling)?);
            decode_file_batch(bytes, &format, &bounds, &schema)
        })
        .await
        .map_err(|error| Self::fail("read", path, &error.to_string()))?
    }

    async fn next_whole_file(&mut self) -> Result<Option<SourceEvent>> {
        loop {
            let Some(path) = self.files.get(self.file_index).cloned() else {
                return Ok(None);
            };
            if let Some(batch) = self.decode_current_file(&path).await? {
                let rows = u64::try_from(batch.num_rows()).unwrap_or(u64::MAX);
                if rows > self.row_offset {
                    let cursor = self.cursor_for(self.file_index, rows)?;
                    self.file_index += 1;
                    self.row_offset = 0;
                    self.sequence += 1;
                    let batch = batch.with_metadata(relabel(&path, self.sequence)?);
                    return Ok(Some(SourceEvent::Data { batch, cursor }));
                }
            }
            // Skip zero-row files and files already covered by the cursor.
            self.file_index += 1;
            self.row_offset = 0;
        }
    }

    async fn ensure_json_lines(&mut self) -> Result<bool> {
        while self.line_cache.is_none() {
            let Some(path) = self.files.get(self.file_index).cloned() else {
                return Ok(false);
            };
            let bytes = Arc::new(self.read_file(&path).await?);
            let mut cache = JsonLineCache { bytes, offset: 0 };
            if cache.next_line(0).is_none() {
                self.file_index += 1;
                self.row_offset = 0;
                continue;
            }
            for _ in 0..self.row_offset {
                let Some((next, _)) = cache.next_line(cache.offset) else {
                    break;
                };
                cache.offset = next;
            }
            self.line_cache = Some(cache);
        }
        Ok(true)
    }

    fn json_file_exhausted(&mut self) -> bool {
        let cache = self
            .line_cache
            .as_ref()
            .expect("the caller loaded the file");
        if cache.next_line(cache.offset).is_some() {
            return false;
        }
        self.line_cache = None;
        self.file_index += 1;
        self.row_offset = 0;
        true
    }

    async fn emit_json_chunk(&mut self) -> Result<SourceEvent> {
        let bounds = self.config.bounds()?;
        let (bytes, start_offset) = {
            let cache = self
                .line_cache
                .as_ref()
                .expect("the caller loaded the file");
            (Arc::clone(&cache.bytes), cache.offset)
        };
        let schema_specs = Arc::clone(&self.schema_specs);
        let exact_schema = self.exact_schema.clone();
        let path = self
            .files
            .get(self.file_index)
            .cloned()
            .unwrap_or_else(|| self.config.path.clone());
        let err_path = path.clone();
        let (batch, taken, offset) = tokio::task::spawn_blocking(move || {
            decode_json_chunk_sync(
                &bytes,
                start_offset,
                &bounds,
                &schema_specs,
                exact_schema.as_ref(),
                &err_path,
            )
        })
        .await
        .map_err(|error| Self::fail("read", &path, &error.to_string()))??;
        let consumed = self.row_offset + taken;
        let cursor = self.cursor_for(self.file_index, consumed)?;
        self.row_offset = consumed;
        self.sequence += 1;
        self.line_cache
            .as_mut()
            .expect("the caller loaded the file")
            .offset = offset;
        let label_path = self.files.get(self.file_index).cloned().unwrap_or_default();
        let batch = batch.with_metadata(relabel(&label_path, self.sequence)?);
        self.json_file_exhausted();
        Ok(SourceEvent::Data { batch, cursor })
    }

    async fn next_json_lines(&mut self) -> Result<Option<SourceEvent>> {
        loop {
            if !self.ensure_json_lines().await? {
                return Ok(None);
            }
            if self.json_file_exhausted() {
                continue;
            }
            return Ok(Some(self.emit_json_chunk().await?));
        }
    }
}

fn read_local_file_sync(path: &Path, ceiling: u64) -> Result<Vec<u8>> {
    use std::io::Read;
    let file = std::fs::File::open(path)
        .map_err(|error| FileSource::fail("read", path, &error.to_string()))?;
    let hint = file.metadata().ok().map_or(0, |meta| meta.len());
    if hint > ceiling {
        return Err(FileSource::fail(
            "read",
            path,
            &format!("payload exceeds the {ceiling} byte file ceiling"),
        ));
    }
    let capacity = usize::try_from(hint.min(ceiling))
        .unwrap_or(0)
        .saturating_add(1);
    let mut bytes = Vec::with_capacity(capacity);
    file.take(ceiling.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| FileSource::fail("read", path, &error.to_string()))?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > ceiling {
        return Err(FileSource::fail(
            "read",
            path,
            &format!("payload exceeds the {ceiling} byte file ceiling"),
        ));
    }
    Ok(bytes)
}

fn decode_file_batch(
    bytes: FileBytes,
    format: &FileFormat,
    bounds: &DecodeBounds,
    schema: &[ArrowFieldSpec],
) -> Result<Option<Batch>> {
    let (identity, batches) = format.decode_owned(bytes, bounds, schema)?;
    // The codec has checked the schema even when there were no records.
    if batches.is_empty() {
        return Ok(None);
    }
    bounded_table_batch(&identity, batches, bounds, &identity.name, 0).map(Some)
}

struct JsonChunkSlice {
    lines: Vec<(usize, usize)>,
    chunk_bytes: usize,
    next_offset: usize,
}

fn scan_json_chunk_ranges(
    raw: &[u8],
    start_offset: usize,
    bounds: &DecodeBounds,
    err_path: &Path,
) -> Result<JsonChunkSlice> {
    let mut offset = start_offset;
    let mut lines = Vec::new();
    let mut chunk_bytes = 0_usize;
    while let Some((next, start, end)) = next_line_range(raw, offset) {
        let line_len = end - start;
        if u64::try_from(lines.len()).unwrap_or(u64::MAX) >= bounds.max_rows
            || u64::try_from(chunk_bytes + line_len + 1).unwrap_or(u64::MAX) > bounds.max_bytes
        {
            break;
        }
        lines.push((start, end));
        chunk_bytes += line_len + 1;
        offset = next;
    }
    if lines.is_empty() {
        return Err(FileSource::fail(
            "read",
            err_path,
            "a single line exceeds the batch byte limit",
        ));
    }
    Ok(JsonChunkSlice {
        lines,
        chunk_bytes,
        next_offset: offset,
    })
}

fn try_decode_fast_ndjson(
    raw: &[u8],
    lines: &[(usize, usize)],
    expected: &SchemaRef,
    bounds: &DecodeBounds,
) -> Result<Option<Batch>> {
    let indices: Vec<usize> = (0..expected.fields().len()).collect();
    let Some(mut fast) = crate::fixed_json::FastNdjsonDecoder::new_projected(
        expected,
        expected,
        &indices,
        lines.len().clamp(1, 65_536),
    ) else {
        return Ok(None);
    };
    for &(start, end) in lines {
        if !fast.push_single_object(&raw[start..end]) {
            fast.discard_partial();
            return Ok(None);
        }
    }
    let Some(record) = fast.flush() else {
        return Ok(None);
    };
    let has_all_null_nullable = expected.fields().iter().enumerate().any(|(idx, field)| {
        field.is_nullable() && record.column(idx).null_count() == record.num_rows()
    });
    if has_all_null_nullable {
        return Ok(None);
    }
    let identity = crate::json_lines::identity(crate::json_lines::IDENTITY_VERSION)?;
    bounded_table_batch(
        &identity,
        vec![record],
        bounds,
        crate::json_lines::IDENTITY,
        0,
    )
    .map(Some)
}

fn decode_json_chunk_sync(
    bytes: &FileBytes,
    start_offset: usize,
    bounds: &DecodeBounds,
    schema_specs: &[ArrowFieldSpec],
    exact_schema: Option<&SchemaRef>,
    err_path: &Path,
) -> Result<(Batch, u64, usize)> {
    let raw = bytes.bytes();
    let slice = scan_json_chunk_ranges(raw, start_offset, bounds, err_path)?;
    let taken = u64::try_from(slice.lines.len()).unwrap_or(u64::MAX);
    if let Some(expected) = exact_schema
        && let Some(batch) = try_decode_fast_ndjson(raw, &slice.lines, expected, bounds)?
    {
        return Ok((batch, taken, slice.next_offset));
    }
    let mut chunk = Vec::with_capacity(slice.chunk_bytes);
    for &(start, end) in &slice.lines {
        chunk.extend_from_slice(&raw[start..end]);
        chunk.push(b'\n');
    }
    let codec = JsonLinesCodec::new(crate::json_lines::IDENTITY_VERSION)?;
    let batch = codec.decode(&chunk, bounds, schema_specs)?;
    Ok((batch, taken, slice.next_offset))
}

fn cursor_matches(cursor: &Cursor, fields: usize, position: (usize, u64, u64)) -> bool {
    let (index, row, sequence) = position;
    cursor.payload().len() == fields
        && row > 0
        && sequence > 0
        && cursor.order() == cursor_order(index, row)
}

fn cursor_order(index: usize, row: u64) -> [u8; 16] {
    let mut order = [0; 16];
    order[..8].copy_from_slice(&(index as u64).to_be_bytes());
    order[8..].copy_from_slice(&row.to_be_bytes());
    order
}

fn relabel(path: &Path, sequence: u64) -> Result<calc_flow::BatchMetadata> {
    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("file");
    calc_flow::BatchMetadata::new(
        "file",
        sequence,
        BTreeMap::from([("file".to_string(), Value::String(name.to_string()))]),
    )
}

fn discover_files(path: &Path, expected: &str) -> Result<Vec<PathBuf>> {
    let metadata = std::fs::symlink_metadata(path)
        .map_err(|error| FileSource::fail("open", path, &error.to_string()))?;
    if metadata.file_type().is_symlink() {
        return Err(FileSource::fail(
            "open",
            path,
            "symlinks are rejected; name a regular file or directory",
        ));
    }
    let files = if metadata.is_dir() {
        discover_directory(path, expected)?
    } else if metadata.is_file() {
        vec![path.to_path_buf()]
    } else {
        return Err(FileSource::fail(
            "open",
            path,
            "path is neither a regular file nor a directory",
        ));
    };
    for file in &files {
        if file.file_name().and_then(|name| name.to_str()).is_none() {
            return Err(FileSource::fail(
                "open",
                file,
                "file names must be valid UTF-8 for exact replay cursors",
            ));
        }
    }
    Ok(files)
}

fn discover_directory(directory: &Path, expected: &str) -> Result<Vec<PathBuf>> {
    let mut names: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(directory)
        .map_err(|error| FileSource::fail("open", directory, &error.to_string()))?
    {
        let entry =
            entry.map_err(|error| FileSource::fail("open", directory, &error.to_string()))?;
        let file_type = entry
            .file_type()
            .map_err(|error| FileSource::fail("open", directory, &error.to_string()))?;
        let path = entry.path();
        if file_type.is_symlink() {
            return Err(FileSource::fail(
                "open",
                &path,
                "symlinked entries are rejected",
            ));
        }
        if !file_type.is_file() {
            return Err(FileSource::fail(
                "open",
                &path,
                "directory entries must be regular files; subdirectories are rejected",
            ));
        }
        let extension = path
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or_default();
        if !extension.eq_ignore_ascii_case(expected) {
            return Err(FileSource::fail(
                "open",
                &path,
                &format!("unexpected extension; the format requires .{expected} files"),
            ));
        }
        names.push(path);
    }
    names.sort();
    Ok(names)
}

#[async_trait]
impl StreamSource for FileSource {
    fn capabilities(&self) -> SourceCapabilities {
        self.capabilities.clone()
    }

    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        if self.parquet_row_group_replay {
            self.close_parquet_groups().await;
        } else if self.history.is_none() {
            self.discover().await?;
        }
        self.file_index = 0;
        self.row_offset = 0;
        self.line_cache = None;
        self.sequence = 0;
        if self.parquet_row_group_replay {
            return self.open_parquet_groups(cursor).await;
        }
        if let Some(cursor) = cursor {
            let (index, row, sequence) = self.decode_cursor(&cursor, 3)?;
            self.file_index = index;
            self.row_offset = row;
            self.sequence = sequence;
        }
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        if self.parquet_row_group_replay {
            return self.next_parquet_groups().await;
        }
        match self.config.format {
            FileFormat::JsonLines => self.next_json_lines().await,
            FileFormat::Csv { .. } | FileFormat::Parquet => self.next_whole_file().await,
        }
    }

    async fn close(&mut self) -> Result<()> {
        self.line_cache = None;
        if self.parquet_row_group_replay {
            self.close_parquet_groups().await;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Int64Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use calc_flow::FormatEncoder as _;

    #[tokio::test]
    async fn file_source_fast_ndjson_fallback_and_parquet_bytes_from_work_off_tokio() {
        let dir = tempfile::tempdir().unwrap();
        let json_path = dir.path().join("events.json");
        std::fs::write(
            &json_path,
            b"{\"id\":1,\"label\":\"a\"}\n{\"id\":2,\"label\":\"b\"}\n",
        )
        .unwrap();
        let opts = BTreeMap::from([
            (
                "path".into(),
                Value::String(json_path.display().to_string()),
            ),
            ("format".into(), Value::String("json".into())),
            (
                "schema".into(),
                serde_json::json!([
                    {"name": "id", "data_type": "int64", "nullable": false},
                    {"name": "label", "data_type": "string", "nullable": true}
                ]),
            ),
        ]);
        let mut src = FileSource::new(FileSourceConfig::from_options(&opts).unwrap()).unwrap();
        src.open(None).await.unwrap();
        let Some(SourceEvent::Data { batch, .. }) = src.next().await.unwrap() else {
            panic!("expected data batch");
        };
        assert_eq!(batch.num_rows(), 2);

        // Malformed line falls back via discard_partial() and preserves strict codec error.
        let bad_path = dir.path().join("bad.json");
        std::fs::write(
            &bad_path,
            b"{\"id\":1,\"label\":\"ok\"}\n{\"id\":\"wrong\",\"label\":\"bad\"}\n",
        )
        .unwrap();
        let mut bad_opts = opts.clone();
        bad_opts.insert("path".into(), Value::String(bad_path.display().to_string()));
        let mut bad_src =
            FileSource::new(FileSourceConfig::from_options(&bad_opts).unwrap()).unwrap();
        bad_src.open(None).await.unwrap();
        assert!(bad_src.next().await.is_err());

        // Omitted nullable column across entire chunk falls back and enforces strict field match.
        let missing_path = dir.path().join("missing.json");
        std::fs::write(&missing_path, b"{\"id\":1}\n{\"id\":2}\n").unwrap();
        let mut missing_opts = opts.clone();
        missing_opts.insert(
            "path".into(),
            Value::String(missing_path.display().to_string()),
        );
        let mut missing_src =
            FileSource::new(FileSourceConfig::from_options(&missing_opts).unwrap()).unwrap();
        missing_src.open(None).await.unwrap();
        assert!(missing_src.next().await.is_err());

        // Parquet decode uses Bytes::from(vec) inside one spawn_blocking call.
        let pq_path = dir.path().join("events.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("label", DataType::Utf8, false),
        ]));
        let rec = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![10, 20])),
                Arc::new(StringArray::from(vec!["x", "y"])),
            ],
        )
        .unwrap();
        let batch = Batch::table(vec![rec], calc_flow::BatchMetadata::default()).unwrap();
        let codec = crate::parquet::ParquetCodec::new(crate::parquet::IDENTITY_VERSION).unwrap();
        std::fs::write(&pq_path, codec.encode(&batch).unwrap()).unwrap();
        let pq_opts = BTreeMap::from([
            ("path".into(), Value::String(pq_path.display().to_string())),
            ("format".into(), Value::String("parquet".into())),
        ]);
        let mut pq_src =
            FileSource::new(FileSourceConfig::from_options(&pq_opts).unwrap()).unwrap();
        pq_src.open(None).await.unwrap();
        let Some(SourceEvent::Data { batch: out, .. }) = pq_src.next().await.unwrap() else {
            panic!("expected parquet batch");
        };
        assert_eq!(out.num_rows(), 2);
    }
}
