use std::fs::{File, Metadata};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

use bytes::Bytes;
use calc_flow::{
    Batch, CancellationToken, Cursor, DecodeBounds, Result, SourceEvent, SourceHistoryBytes,
};
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReader,
    ParquetRecordBatchReaderBuilder,
};
use parquet::file::metadata::ParquetMetaData;
use parquet::file::reader::{ChunkReader, Length};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio::task::JoinHandle;

use super::{FileSource, discover_files, frozen, relabel};
use crate::arrow_schema::bounded_table_batch;

#[cfg(test)]
mod tests;

const CURSOR_VERSION: u64 = 2;

pub(super) const LEGACY_MIGRATION: &str = "legacy Parquet cursor cannot open in row-group replay mode; resume with parquet_row_group_replay=false or start a new checkpoint lineage";

#[derive(Default)]
pub(super) struct Scan {
    snapshot: Option<Snapshot>,
    reader: Mutex<Option<Reader>>,
    capture: Option<CaptureTask>,
    inspect: Option<InspectTask>,
    pending: Option<DecodeTask>,
    cancellation: Option<CancellationToken>,
    #[cfg(test)]
    snapshot_gate: Option<tests::Gate>,
    #[cfg(test)]
    reader_gate: Option<tests::Gate>,
}

type CaptureTask = JoinHandle<Result<(Vec<PathBuf>, Snapshot)>>;
type InspectTask = JoinHandle<Result<Reader>>;
type DecodeTask = JoinHandle<Result<(Reader, Option<Batch>)>>;

impl Scan {
    fn reader(&mut self) -> &mut Option<Reader> {
        self.reader
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

async fn worker_result<T>(
    task: &mut Option<JoinHandle<Result<T>>>,
    operation: &str,
    path: &Path,
) -> Result<T> {
    let result = task.as_mut().expect("Parquet work was started").await;
    *task = None;
    result.map_err(|error| FileSource::fail(operation, path, &error.to_string()))?
}

async fn stop_worker<T>(task: &mut Option<JoinHandle<Result<T>>>) {
    if let Some(pending) = task.as_mut() {
        pending.abort();
        let _ = pending.await;
    }
    *task = None;
}

struct Snapshot {
    digest: String,
    local: Option<Vec<Stamp>>,
}

impl FileSource {
    pub(super) async fn open_parquet_groups(&mut self, cursor: Option<Cursor>) -> Result<()> {
        let position = cursor
            .as_ref()
            .map(|cursor| self.group_position(cursor))
            .transpose()?;
        let snapshot = self.parquet_snapshot().await?;
        self.scan.snapshot = Some(snapshot);
        if let (Some(cursor), Some(position)) = (cursor, position)
            && let Err(error) = self.restore_parquet_groups(&cursor, position).await
        {
            self.scan.snapshot = None;
            return Err(error);
        }
        Ok(())
    }

    pub(super) async fn close_parquet_groups(&mut self) {
        if let Some(cancellation) = &self.scan.cancellation {
            cancellation.cancel();
        }
        stop_worker(&mut self.scan.capture).await;
        stop_worker(&mut self.scan.inspect).await;
        stop_worker(&mut self.scan.pending).await;
        self.scan = Scan::default();
    }

    async fn restore_parquet_groups(&mut self, cursor: &Cursor, position: Position) -> Result<()> {
        let snapshot = self.parquet_digest()?;
        if cursor.payload().get("snapshot").and_then(Value::as_str) != Some(snapshot) {
            return Err(Self::fail(
                "open",
                &self.config.path,
                "Parquet input snapshot changed",
            ));
        }
        let (index, row, sequence) = self.decode_cursor(cursor, 7)?;
        let path = self.files[index].clone();
        let reader = self.parquet_reader(index, &path, row).await?;
        if position != reader.layout.position(row)
            || (row != reader.layout.rows() && row % self.config.max_batch_rows != 0)
        {
            return Err(Self::fail(
                "open",
                &path,
                "invalid Parquet row-group cursor coordinates",
            ));
        }
        self.file_index = index;
        self.row_offset = row;
        self.sequence = sequence;
        *self.scan.reader() = Some(reader);
        Ok(())
    }

    fn group_position(&self, cursor: &Cursor) -> Result<Position> {
        let payload = cursor.payload();
        if payload.get("version").is_none() {
            return Err(Self::fail("open", &self.config.path, LEGACY_MIGRATION));
        }
        let invalid = || {
            Self::fail(
                "open",
                &self.config.path,
                "invalid Parquet row-group cursor",
            )
        };
        if payload.get("version").and_then(Value::as_u64) != Some(CURSOR_VERSION) {
            return Err(invalid());
        }
        let group = payload
            .get("row_group")
            .and_then(Value::as_u64)
            .ok_or_else(invalid)?;
        let offset = payload
            .get("row_in_group")
            .and_then(Value::as_u64)
            .ok_or_else(invalid)?;
        Ok(Position {
            group: usize::try_from(group).map_err(|_| invalid())?,
            offset,
        })
    }

    fn parquet_digest(&self) -> Result<&str> {
        self.scan
            .snapshot
            .as_ref()
            .map(|snapshot| snapshot.digest.as_str())
            .ok_or_else(|| {
                Self::fail(
                    "open",
                    &self.config.path,
                    "Parquet row-group source is not open",
                )
            })
    }

    async fn parquet_snapshot(&mut self) -> Result<Snapshot> {
        let config = &self.config;
        let signature = serde_json::to_vec(&(
            &config.schema,
            config.max_batch_rows,
            config.max_batch_bytes,
            config.max_file_bytes,
        ))
        .map_err(|error| Self::fail("open", &config.path, &error.to_string()))?;
        if let Some(history) = &self.history {
            let manifest = history.manifest().ok_or_else(|| {
                Self::fail(
                    "open",
                    &config.path,
                    "missing frozen Parquet history manifest",
                )
            })?;
            let mut digest = SnapshotDigest::new(&signature, b"archive");
            for (path, handle) in self.files.iter().zip(&manifest.segments) {
                digest.file(path, handle.sha256().as_bytes())?;
            }
            return Ok(Snapshot {
                digest: digest.finish(),
                local: None,
            });
        }
        self.capture_parquet_snapshot(signature).await
    }

    async fn capture_parquet_snapshot(&mut self, signature: Vec<u8>) -> Result<Snapshot> {
        let config = &self.config;
        let path = config.path.clone();
        let ceiling = config.max_file_bytes;
        let cancellation = CancellationToken::new();
        self.scan.cancellation = Some(cancellation.clone());
        #[cfg(test)]
        let gate = self.scan.snapshot_gate.take();
        self.scan.capture = Some(tokio::task::spawn_blocking(move || {
            #[cfg(test)]
            tests::hold(gate);
            let files = discover_files(&path, "parquet")?;
            let snapshot = local_snapshot(&files, &signature, ceiling, &cancellation)?;
            Ok((files, snapshot))
        }));
        let result = worker_result(&mut self.scan.capture, "open", &config.path).await;
        self.scan.cancellation = None;
        let (files, snapshot) = result?;
        self.files = files;
        Ok(snapshot)
    }

    async fn parquet_reader(&mut self, index: usize, path: &Path, row: u64) -> Result<Reader> {
        if self.scan.inspect.is_none() {
            let input = self.parquet_input(index, path).await?;
            let schema = self.config.schema.clone();
            let ceiling = self.config.max_file_bytes;
            let bounds = self.config.bounds()?;
            let path = path.to_path_buf();
            #[cfg(test)]
            let gate = self.scan.reader_gate.take();
            self.scan.inspect = Some(tokio::task::spawn_blocking(move || {
                #[cfg(test)]
                tests::hold(gate);
                Reader::open(input, &path, &schema, ceiling, bounds, row)
            }));
        }
        worker_result(&mut self.scan.inspect, "read", path).await
    }

    async fn parquet_input(&mut self, index: usize, path: &Path) -> Result<ReaderInput> {
        if let Some(history) = &self.history {
            let raw = history.load(&frozen::segment_id(index)).await?;
            return Ok(ReaderInput::Archived(Bytes::from_owner(ArchivedBytes(raw))));
        }
        let stamp = self
            .scan
            .snapshot
            .as_ref()
            .and_then(|snapshot| snapshot.local.as_ref())
            .and_then(|stamps| stamps.get(index))
            .ok_or_else(|| Self::fail("read", path, "missing Parquet snapshot metadata"))?;
        Ok(ReaderInput::Local(stamp.clone()))
    }

    pub(super) async fn next_parquet_groups(&mut self) -> Result<Option<SourceEvent>> {
        while let Some(path) = self.files.get(self.file_index).cloned() {
            self.parquet_digest()?;
            let (reader, batch) = self.read_parquet_group(&path).await?;
            if let Some(batch) = batch {
                let event = self.publish_parquet_group(&path, &reader, &batch)?;
                *self.scan.reader() = Some(reader);
                return Ok(Some(event));
            }
            self.file_index += 1;
            self.row_offset = 0;
        }
        Ok(None)
    }

    async fn read_parquet_group(&mut self, path: &Path) -> Result<(Reader, Option<Batch>)> {
        if self.scan.pending.is_none() {
            let mut reader = match self.scan.reader().take() {
                Some(reader) => reader,
                None => {
                    self.parquet_reader(self.file_index, path, self.row_offset)
                        .await?
                }
            };
            let path = path.to_path_buf();
            self.scan.pending = Some(tokio::task::spawn_blocking(move || {
                let batch = reader.next_batch(&path)?;
                Ok((reader, batch))
            }));
        }
        worker_result(&mut self.scan.pending, "read", path).await
    }

    fn publish_parquet_group(
        &mut self,
        path: &Path,
        reader: &Reader,
        batch: &Batch,
    ) -> Result<SourceEvent> {
        let row = reader.row;
        let position = reader.layout.position(row);
        let cursor = self.cursor_for(self.file_index, row)?;
        let mut payload = cursor.payload().clone();
        payload.extend([
            ("version".into(), Value::from(CURSOR_VERSION)),
            ("row_group".into(), Value::from(position.group)),
            ("row_in_group".into(), Value::from(position.offset)),
            ("snapshot".into(), Value::from(self.parquet_digest()?)),
        ]);
        let cursor = Cursor::unbound(cursor.order().to_vec(), payload)?;
        let batch = batch.with_metadata(relabel(path, self.sequence + 1)?);
        self.row_offset = row;
        self.sequence += 1;
        Ok(SourceEvent::Data { batch, cursor })
    }
}

struct SnapshotDigest(Sha256);

impl SnapshotDigest {
    fn new(config: &[u8], storage: &[u8]) -> Self {
        let mut digest = Self(Sha256::new());
        digest.field(b"calc-flow/parquet-stream-snapshot/v1");
        digest.field(config);
        digest.field(storage);
        digest
    }

    fn file(&mut self, path: &Path, hash: &[u8]) -> Result<()> {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| FileSource::fail("open", path, "Parquet file identity must be UTF-8"))?;
        self.field(name.as_bytes());
        self.field(hash);
        Ok(())
    }

    fn field(&mut self, data: &[u8]) {
        self.0.update((data.len() as u64).to_le_bytes());
        self.0.update(data);
    }

    fn finish(self) -> String {
        format!("{:x}", self.0.finalize())
    }
}

fn local_snapshot(
    paths: &[PathBuf],
    signature: &[u8],
    ceiling: u64,
    cancellation: &CancellationToken,
) -> Result<Snapshot> {
    let mut digest = SnapshotDigest::new(signature, b"local");
    let mut stamps = Vec::with_capacity(paths.len());
    for path in paths {
        let (stamp, hash) = hash_local_file(path, ceiling, cancellation)?;
        digest.file(path, &hash)?;
        stamps.push(stamp);
    }
    Ok(Snapshot {
        digest: digest.finish(),
        local: Some(stamps),
    })
}

fn hash_local_file(
    path: &Path,
    ceiling: u64,
    cancellation: &CancellationToken,
) -> Result<(Stamp, [u8; 32])> {
    let fail = |error: io::Error| FileSource::fail("open", path, &error.to_string());
    let stamp = Stamp::at(path).map_err(fail)?;
    if stamp.length > ceiling {
        return Err(FileSource::fail(
            "open",
            path,
            &format!("payload exceeds the {ceiling} byte file ceiling"),
        ));
    }
    let hash = hash_contents(path, &stamp, cancellation)?;
    Ok((stamp, hash))
}

fn hash_contents(path: &Path, stamp: &Stamp, cancellation: &CancellationToken) -> Result<[u8; 32]> {
    let fail = |error: io::Error| FileSource::fail("open", path, &error.to_string());
    let input = stamp.open(path).map_err(fail)?.take(stamp.length);
    let mut input = SnapshotReader {
        input,
        cancellation,
    };
    let mut hash = Sha256::new();
    let copied = io::copy(&mut input, &mut hash).map_err(fail)?;
    if copied != stamp.length || &Stamp::at(path).map_err(fail)? != stamp {
        return Err(FileSource::fail(
            "open",
            path,
            "Parquet input changed while hashing",
        ));
    }
    Ok(hash.finalize().into())
}

struct SnapshotReader<'a, R> {
    input: R,
    cancellation: &'a CancellationToken,
}

impl<R: Read> Read for SnapshotReader<'_, R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        if self.cancellation.is_cancelled() {
            return Err(io::Error::other("Parquet snapshot capture cancelled"));
        }
        self.input.read(buffer)
    }
}

#[derive(Clone, Eq, PartialEq)]
struct Stamp {
    length: u64,
    modified: SystemTime,
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
}

impl Stamp {
    fn from_metadata(metadata: &Metadata) -> io::Result<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        if !metadata.is_file() {
            return Err(io::Error::other("expected a regular Parquet file"));
        }
        Ok(Self {
            length: metadata.len(),
            modified: metadata.modified()?,
            #[cfg(unix)]
            identity: (
                metadata.dev(),
                metadata.ino(),
                metadata.ctime(),
                metadata.ctime_nsec(),
            ),
        })
    }

    fn at(path: &Path) -> io::Result<Self> {
        Self::from_metadata(&std::fs::symlink_metadata(path)?)
    }

    fn open(&self, path: &Path) -> io::Result<File> {
        self.check(path)?;
        let file = File::open(path)?;
        if &Self::from_metadata(&file.metadata()?)? != self {
            return Err(io::Error::other("Parquet input changed while opening"));
        }
        self.check(path)?;
        Ok(file)
    }

    fn check(&self, path: &Path) -> io::Result<()> {
        if &Self::at(path)? != self {
            return Err(io::Error::other("Parquet input changed during the run"));
        }
        Ok(())
    }
}

struct ArchivedBytes(SourceHistoryBytes);

impl AsRef<[u8]> for ArchivedBytes {
    fn as_ref(&self) -> &[u8] {
        self.0.bytes()
    }
}

enum ReaderInput {
    Local(Stamp),
    Archived(Bytes),
}

impl ReaderInput {
    fn open(self, path: &Path) -> Result<(Input, Option<Stamp>)> {
        match self {
            Self::Local(stamp) => {
                let file = stamp
                    .open(path)
                    .map_err(|error| FileSource::fail("read", path, &error.to_string()))?;
                Ok((Input::Local(file, stamp.length), Some(stamp)))
            }
            Self::Archived(bytes) => Ok((Input::Archived(bytes), None)),
        }
    }
}

enum Input {
    Local(File, u64),
    Archived(Bytes),
}

impl Length for Input {
    fn len(&self) -> u64 {
        match self {
            Self::Local(_, length) => *length,
            Self::Archived(bytes) => Length::len(bytes),
        }
    }
}

impl ChunkReader for Input {
    type T = Box<dyn Read>;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        let remaining = remaining_bytes(self.len(), start)?;
        match self {
            Self::Local(file, _) => Ok(Box::new(file.get_read(start)?.take(remaining))),
            Self::Archived(bytes) => Ok(Box::new(bytes.get_read(start)?.take(remaining))),
        }
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<Bytes> {
        if length as u64 > remaining_bytes(self.len(), start)? {
            return Err(parquet::errors::ParquetError::EOF(
                "read exceeds frozen Parquet input length".into(),
            ));
        }
        match self {
            Self::Local(file, _) => file.get_bytes(start, length),
            Self::Archived(bytes) => bytes.get_bytes(start, length),
        }
    }
}

fn remaining_bytes(length: u64, start: u64) -> parquet::errors::Result<u64> {
    length.checked_sub(start).ok_or_else(|| {
        parquet::errors::ParquetError::EOF("offset exceeds frozen Parquet input length".into())
    })
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct Position {
    group: usize,
    offset: u64,
}

struct Layout {
    ends: Vec<u64>,
}

impl Layout {
    fn from_metadata(metadata: &ParquetMetaData, ceiling: u64, path: &Path) -> Result<Self> {
        let mut row = 0u64;
        let mut ends = Vec::with_capacity(metadata.num_row_groups());
        for (index, group) in metadata.row_groups().iter().enumerate() {
            let bytes = u64::try_from(group.total_byte_size()).unwrap_or(u64::MAX);
            if bytes > ceiling {
                return Err(FileSource::fail(
                    "read",
                    path,
                    &format!(
                        "Parquet row group {index} exceeds the {ceiling} byte uncompressed ceiling"
                    ),
                ));
            }
            row = u64::try_from(group.num_rows())
                .ok()
                .and_then(|rows| row.checked_add(rows))
                .ok_or_else(|| {
                    FileSource::fail("read", path, "invalid Parquet row-group counts")
                })?;
            ends.push(row);
        }
        if u64::try_from(metadata.file_metadata().num_rows()).ok() != Some(row) {
            return Err(FileSource::fail(
                "read",
                path,
                "Parquet footer and row-group counts disagree",
            ));
        }
        Ok(Self { ends })
    }

    fn rows(&self) -> u64 {
        self.ends.last().copied().unwrap_or_default()
    }

    fn position(&self, row: u64) -> Position {
        let group = self.ends.partition_point(|end| *end <= row);
        let lower = group.checked_sub(1).map_or(0, |index| self.ends[index]);
        Position {
            group,
            offset: row - lower,
        }
    }

    fn reader(
        &self,
        input: Input,
        metadata: ArrowReaderMetadata,
        row: u64,
        batch_rows: u64,
        path: &Path,
    ) -> Result<Option<ParquetRecordBatchReader>> {
        if row == self.rows() {
            return Ok(None);
        }
        let position = self.position(row);
        let offset = usize::try_from(position.offset)
            .map_err(|error| FileSource::fail("read", path, &error.to_string()))?;
        ParquetRecordBatchReaderBuilder::new_with_metadata(input, metadata)
            .with_row_groups((position.group..self.ends.len()).collect())
            .with_offset(offset)
            .with_batch_size(usize::try_from(batch_rows).unwrap_or(usize::MAX))
            .build()
            .map(Some)
            .map_err(|error| FileSource::fail("read", path, &error.to_string()))
    }
}

struct Reader {
    layout: Layout,
    batches: Option<ParquetRecordBatchReader>,
    local: Option<Stamp>,
    bounds: DecodeBounds,
    row: u64,
}

impl Reader {
    fn open(
        source: ReaderInput,
        path: &Path,
        schema: &[calc_flow::ArrowFieldSpec],
        ceiling: u64,
        bounds: DecodeBounds,
        row: u64,
    ) -> Result<Self> {
        let (input, local) = source.open(path)?;
        let metadata = ArrowReaderMetadata::load(&input, ArrowReaderOptions::default())
            .map_err(|error| FileSource::fail("read", path, &error.to_string()))?;
        let identity = crate::parquet::identity(crate::parquet::IDENTITY_VERSION)?;
        crate::parquet::verify_stored_schema(&identity, metadata.schema(), schema)?;
        let layout = Layout::from_metadata(metadata.metadata(), ceiling, path)?;
        if row > layout.rows() {
            return Err(FileSource::fail(
                "open",
                path,
                "Parquet cursor row exceeds the file row count",
            ));
        }
        let batches = layout.reader(input, metadata, row, bounds.max_rows, path)?;
        Ok(Self {
            layout,
            batches,
            local,
            bounds,
            row,
        })
    }

    fn next_batch(&mut self, path: &Path) -> Result<Option<Batch>> {
        let record = self
            .batches
            .as_mut()
            .and_then(Iterator::next)
            .transpose()
            .map_err(|error| FileSource::fail("read", path, &error.to_string()))?;
        if let Some(stamp) = &self.local {
            stamp
                .check(path)
                .map_err(|error| FileSource::fail("read", path, &error.to_string()))?;
        }
        let actual = record.as_ref().map_or(0, |batch| batch.num_rows() as u64);
        let expected = (self.layout.rows() - self.row).min(self.bounds.max_rows);
        if actual != expected {
            return Err(FileSource::fail(
                "read",
                path,
                "Parquet decode does not match the bounded row layout",
            ));
        }
        let Some(record) = record else {
            return Ok(None);
        };
        let identity = crate::parquet::identity(crate::parquet::IDENTITY_VERSION)?;
        let batch = bounded_table_batch(&identity, vec![record], &self.bounds, &identity.name, 0)?;
        self.row += actual;
        Ok(Some(batch))
    }
}
