use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::datatypes::{Metadata, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use arrow::row::{RowConverter, SortField};
use async_trait::async_trait;
use calc_flow::{
    CalcFlowError, CancellationToken, ConnectorDescriptor, ConnectorKind, FiniteSinkFactory,
    FiniteWriteContext, FiniteWriteReceipt, ProjectSinkBinding, ProjectSourceBinding, Result,
    SecretResolver,
};
use datafusion::physical_plan::SendableRecordBatchStream;
use futures_util::StreamExt;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;
use parquet::file::metadata::{KeyValue, RowGroupMetaData};
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;
use tokio::sync::mpsc::{self, Receiver};
use tokio::sync::oneshot;
use tokio::time::Instant;

use super::parquet_path;
use crate::batch_file::{
    DEFAULT_BATCH_BYTES, DEFAULT_BATCH_ROWS, MAX_BYTE_LIMIT, MAX_ROW_LIMIT, bounded_option,
    failure, invalid, source_identity,
};

const OPERATION: &str = "calc-flow.batch.parquet.v1.operation";
const PLAN: &str = "calc-flow.batch.parquet.v1.plan";
const SOURCE: &str = "calc-flow.batch.parquet.v1.source";
const CONTENT: &str = "calc-flow.batch.parquet.v1.digest";

struct SinkOptions {
    path: PathBuf,
    row_group_rows: usize,
    row_group_bytes: usize,
}

impl SinkOptions {
    fn parse(binding: &ProjectSinkBinding) -> Result<Self> {
        let options = &binding.options;
        Ok(Self {
            path: parquet_path(
                binding.format.as_ref(),
                options,
                &["path", "max_row_group_rows", "max_row_group_bytes"],
            )?,
            row_group_rows: bounded_option(
                options,
                "max_row_group_rows",
                DEFAULT_BATCH_ROWS,
                MAX_ROW_LIMIT,
            )?,
            row_group_bytes: bounded_option(
                options,
                "max_row_group_bytes",
                DEFAULT_BATCH_BYTES,
                MAX_BYTE_LIMIT,
            )?,
        })
    }
}

pub(crate) struct ParquetSinkFactory(ConnectorDescriptor);

impl ParquetSinkFactory {
    pub(crate) fn new() -> Self {
        Self(super::descriptor(
            ConnectorKind::Sink,
            &[
                ("path", "string"),
                ("max_row_group_rows", "u64"),
                ("max_row_group_bytes", "u64"),
            ],
        ))
    }
}

#[async_trait]
impl FiniteSinkFactory for ParquetSinkFactory {
    fn requires_local_snapshot(&self) -> bool {
        true
    }

    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.0
    }

    fn validate(&self, binding: &ProjectSinkBinding) -> Result<()> {
        SinkOptions::parse(binding).map(drop)
    }

    async fn write(
        &self,
        binding: &ProjectSinkBinding,
        _secrets: &dyn SecretResolver,
        mut stream: SendableRecordBatchStream,
        context: &FiniteWriteContext<'_>,
    ) -> Result<FiniteWriteReceipt> {
        let write = build_write_request(binding, stream.schema(), context)?;
        let (send, receive) = mpsc::channel(4);
        let (ready, opened) = oneshot::channel();
        let task = tokio::task::spawn_blocking(move || write.run(receive, ready));
        if opened.await.is_err() {
            return task.await.map_err(|error| failure("write", error))?;
        }
        let read_result = forward_stream(&mut stream, send).await;
        let receipt = task.await.map_err(|error| failure("write", error))?;
        read_result?;
        receipt
    }

    async fn verify(
        &self,
        binding: &ProjectSinkBinding,
        _secrets: &dyn SecretResolver,
        operation_id: &str,
        plan_fingerprint: &str,
    ) -> Result<FiniteWriteReceipt> {
        let options = SinkOptions::parse(binding)?;
        check_operation_id(operation_id)?;
        let operation = operation_id.to_owned();
        let plan = plan_fingerprint.to_owned();
        let binding = binding.binding.clone();
        tokio::task::spawn_blocking(move || {
            verify_publication(&options, &operation, &plan, binding)
        })
        .await
        .map_err(|error| failure("verify", error))?
    }
}

fn build_write_request(
    binding: &ProjectSinkBinding,
    schema: SchemaRef,
    context: &FiniteWriteContext<'_>,
) -> Result<WriteRequest> {
    let options = SinkOptions::parse(binding)?;
    check_operation_id(context.operation_id)?;
    let source_snapshot = context
        .source_snapshot
        .ok_or_else(|| {
            invalid(
                "source",
                "Parquet publication requires a local source snapshot identity",
            )
        })?
        .to_owned();
    Ok(WriteRequest {
        options,
        binding: binding.binding.clone(),
        operation: context.operation_id.to_owned(),
        plan: context.plan_fingerprint.to_owned(),
        source: context.source.clone(),
        source_snapshot,
        schema,
        cancellation: context.cancellation.clone(),
        deadline: context.deadline,
    })
}

async fn forward_stream(
    stream: &mut SendableRecordBatchStream,
    send: mpsc::Sender<Input>,
) -> Result<()> {
    loop {
        let next = tokio::select! {
            () = send.closed() => break,
            next = stream.next() => next,
        };
        match next {
            Some(Ok(batch)) => {
                if send.send(Input::Batch(batch)).await.is_err() {
                    break;
                }
            }
            Some(Err(error)) => {
                return Err(failure("read", error));
            }
            None => {
                let _ = send.send(Input::End).await;
                break;
            }
        }
    }
    Ok(())
}

fn check_operation_id(value: &str) -> Result<()> {
    if value.is_empty() || value.len() > 128 || value.chars().any(char::is_control) {
        return Err(invalid(
            "operation_id",
            "expected 1 to 128 bytes without control characters",
        ));
    }
    Ok(())
}

enum Input {
    Batch(RecordBatch),
    End,
}

struct WriteRequest {
    options: SinkOptions,
    binding: String,
    operation: String,
    plan: String,
    source: ProjectSourceBinding,
    source_snapshot: String,
    schema: SchemaRef,
    cancellation: CancellationToken,
    deadline: Option<Instant>,
}

struct Publication {
    path: PathBuf,
    source_identity: String,
    content_digest: String,
    rows: u64,
    bytes: u64,
}

impl WriteRequest {
    fn run(
        self,
        receive: Receiver<Input>,
        ready: oneshot::Sender<()>,
    ) -> Result<FiniteWriteReceipt> {
        let (target, parent, source_identity) = self.prepare()?;
        let temporary = tempfile::Builder::new()
            .prefix(".calc-flow-parquet-")
            .tempfile_in(&parent)
            .map_err(|error| failure("open", error))?;
        let mut writer = self.writer(&temporary)?;
        let (rows, content_digest) = self.consume(&mut writer, receive, ready)?;
        self.check_source(&source_identity)?;
        for (key, value) in [
            (OPERATION, &self.operation),
            (PLAN, &self.plan),
            (SOURCE, &source_identity),
            (CONTENT, &content_digest),
        ] {
            writer.append_key_value_metadata(KeyValue::new(key.to_owned(), value.clone()));
        }
        let bytes = self.seal(writer, &temporary)?;
        self.publish(
            temporary,
            &parent,
            Publication {
                path: target,
                source_identity,
                content_digest,
                rows,
                bytes,
            },
        )
    }

    fn check_source(&self, expected_identity: &str) -> Result<()> {
        if expected_identity != source_identity(&self.source)?.1 {
            return Err(failure("write", "file input changed during the run"));
        }
        Ok(())
    }

    fn prepare(&self) -> Result<(PathBuf, PathBuf, String)> {
        self.check_cancelled()?;
        let (target, parent) = resolve_target(&self.options.path)?;
        let (source_path, source_identity) = source_identity(&self.source)?;
        if source_identity != self.source_snapshot {
            return Err(failure(
                "write",
                "file input changed after the source snapshot opened",
            ));
        }
        if target == source_path || target.starts_with(&source_path) {
            return Err(invalid(
                "path",
                "output aliases the input or is inside the input directory",
            ));
        }
        reject_other_operation(&target, &self.operation, &self.plan, &source_identity)?;
        Ok((target, parent, source_identity))
    }

    fn consume(
        &self,
        writer: &mut ArrowWriter<BufWriter<File>>,
        mut receive: Receiver<Input>,
        ready: oneshot::Sender<()>,
    ) -> Result<(u64, String)> {
        let mut digest = ContentDigest::new(&self.schema)?;
        let max_groups = max_metadata_groups(&self.schema);
        if ready.send(()).is_err() {
            return Err(failure("write", "input stopped before completion"));
        }
        let (hash_tx, hash_rx) = std::sync::mpsc::sync_channel::<RecordBatch>(2);
        std::thread::scope(|scope| {
            let hasher = scope.spawn(move || {
                for batch in hash_rx {
                    digest.append(&batch)?;
                }
                Ok::<(u64, String), CalcFlowError>(digest.finish())
            });
            let write_res = self.consume_loop(writer, &mut receive, &hash_tx, max_groups);
            drop(hash_tx);
            let hash_res = hasher
                .join()
                .map_err(|_| failure("write", "Parquet digest worker panicked"))?;
            write_res?;
            hash_res
        })
    }

    fn consume_loop(
        &self,
        writer: &mut ArrowWriter<BufWriter<File>>,
        receive: &mut Receiver<Input>,
        hash_tx: &std::sync::mpsc::SyncSender<RecordBatch>,
        max_groups: usize,
    ) -> Result<()> {
        loop {
            self.check_cancelled()?;
            match receive.blocking_recv() {
                Some(Input::Batch(batch)) => {
                    self.write_batch_pipelined(writer, hash_tx, &batch, max_groups)?;
                }
                Some(Input::End) => return Ok(()),
                None => return Err(failure("write", "input stopped before completion")),
            }
        }
    }

    fn seal(&self, writer: ArrowWriter<BufWriter<File>>, temporary: &NamedTempFile) -> Result<u64> {
        self.check_cancelled()?;
        let metadata = writer.close().map_err(|error| failure("write", error))?;
        if metadata.memory_size() > DEFAULT_BATCH_BYTES {
            return Err(failure(
                "write",
                "Parquet footer exceeds the publication metadata budget",
            ));
        }
        check_group_bytes(
            metadata.row_groups(),
            self.options.row_group_bytes.max(DEFAULT_BATCH_BYTES),
        )?;
        let file = temporary.as_file();
        file.sync_all().map_err(|error| failure("write", error))?;
        let bytes = file
            .metadata()
            .map_err(|error| failure("write", error))?
            .len();
        self.check_cancelled()?;
        Ok(bytes)
    }

    fn writer(&self, temporary: &NamedTempFile) -> Result<ArrowWriter<BufWriter<File>>> {
        let file = temporary
            .as_file()
            .try_clone()
            .map_err(|error| failure("open", error))?;
        let buffered = BufWriter::with_capacity(256 * 1024, file);
        let properties = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .set_write_batch_size(8192)
            .set_max_row_group_row_count(Some(self.options.row_group_rows))
            .set_max_row_group_bytes(Some(self.options.row_group_bytes))
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .set_offset_index_disabled(true)
            .build();
        ArrowWriter::try_new(buffered, Arc::clone(&self.schema), Some(properties))
            .map_err(|error| failure("open", error))
    }

    fn write_bounded_slices(
        &self,
        writer: &mut ArrowWriter<BufWriter<File>>,
        batch: &RecordBatch,
        max_groups: usize,
    ) -> Result<()> {
        let mut offset = 0;
        while offset < batch.num_rows() {
            // Reserve room for the currently buffered group as well. Each
            // `row_group_rows` span can flush at most one row group.
            let free = max_groups.saturating_sub(writer.flushed_row_groups().len() + 1);
            if free == 0 {
                return Err(failure(
                    "write",
                    "Parquet output exceeds the row-group metadata budget",
                ));
            }
            let max_rows = free.saturating_mul(self.options.row_group_rows).max(free);
            let rows = (batch.num_rows() - offset).min(max_rows);
            let slice = if offset == 0 && rows == batch.num_rows() {
                None
            } else {
                Some(batch.slice(offset, rows))
            };
            let target = slice.as_ref().unwrap_or(batch);
            writer
                .write(target)
                .map_err(|error| failure("write", error))?;
            offset += rows;
        }
        Ok(())
    }

    fn write_batch_pipelined(
        &self,
        writer: &mut ArrowWriter<BufWriter<File>>,
        hash_tx: &std::sync::mpsc::SyncSender<RecordBatch>,
        batch: &RecordBatch,
        max_groups: usize,
    ) -> Result<()> {
        let bytes = batch.get_array_memory_size();
        if bytes > self.options.row_group_bytes {
            return Err(failure(
                "write",
                "Parquet write batch exceeds max_row_group_bytes",
            ));
        }
        if writer.in_progress_size().saturating_add(bytes) > self.options.row_group_bytes {
            writer.flush().map_err(|error| failure("write", error))?;
        }
        if hash_tx.send(batch.clone()).is_err() {
            return Err(failure("write", "Parquet digest worker stopped early"));
        }
        self.write_bounded_slices(writer, batch, max_groups)
    }

    fn check_cancelled(&self) -> Result<()> {
        if self
            .deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            return Err(invalid(
                "runtime.options.timeout_seconds",
                "finite execution deadline expired",
            ));
        }
        if self.cancellation.is_cancelled() {
            return Err(CalcFlowError::Cancelled {
                run_id: self.operation.clone(),
            });
        }
        Ok(())
    }

    fn publish(
        self,
        temporary: NamedTempFile,
        parent: &Path,
        publication: Publication,
    ) -> Result<FiniteWriteReceipt> {
        let bytes = match temporary.persist_noclobber(&publication.path) {
            Ok(_) => {
                sync_directory(parent)?;
                publication.bytes
            }
            Err(error) if error.error.kind() == std::io::ErrorKind::AlreadyExists => {
                self.recover_collision(parent, &publication)?
            }
            Err(error) => return Err(failure("commit", error.error)),
        };
        Ok(FiniteWriteReceipt {
            operation_id: self.operation,
            binding: self.binding,
            target: publication.path.to_string_lossy().into_owned(),
            rows: publication.rows,
            bytes,
            content_digest: publication.content_digest,
        })
    }
    fn recover_collision(&self, parent: &Path, publication: &Publication) -> Result<u64> {
        let existing = existing_commit(&publication.path)?;
        if !existing.matches_publication(self, publication) {
            return Err(failure(
                "commit",
                "conflict: existing output differs from this operation",
            ));
        }
        verify_publication(
            &self.options,
            &self.operation,
            &self.plan,
            self.binding.clone(),
        )?;
        sync_directory(parent)?;
        Ok(existing.bytes)
    }
}

fn resolve_target(path: &Path) -> Result<(PathBuf, PathBuf)> {
    let name = path
        .file_name()
        .ok_or_else(|| invalid("path", "output must name a file"))?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let parent = std::fs::canonicalize(parent).map_err(|error| failure("open", error))?;
    Ok((parent.join(name), parent))
}

fn sync_directory(parent: &Path) -> Result<()> {
    if cfg!(unix) {
        File::open(parent)
            .and_then(|directory| directory.sync_all())
            .map_err(|error| failure("commit", error))?;
    }
    Ok(())
}

struct ExistingCommit {
    operation: String,
    plan: String,
    source: String,
    digest: String,
    rows: u64,
    bytes: u64,
}

fn publication_reader(
    path: &Path,
    limit: usize,
) -> Result<ParquetRecordBatchReaderBuilder<super::read::BoundedReader>> {
    let metadata = std::fs::symlink_metadata(path).map_err(|error| failure("commit", error))?;
    if !metadata.is_file() {
        return Err(failure("commit", "conflict: target is not a regular file"));
    }
    let file = File::open(path).map_err(|error| failure("commit", error))?;
    let bounded = super::read::BoundedReader::new(file, metadata.len(), limit);
    ParquetRecordBatchReaderBuilder::try_new(bounded).map_err(|error| {
        failure(
            "commit",
            format!("conflict: target is not readable Parquet ({error})"),
        )
    })
}

impl ExistingCommit {
    fn check_contents(&self, rows: u64, digest: &str) -> Result<()> {
        if rows != self.rows || digest != self.digest {
            return Err(failure(
                "verify",
                "published Parquet does not match the recorded contents",
            ));
        }
        Ok(())
    }

    fn matches_publication(&self, request: &WriteRequest, publication: &Publication) -> bool {
        self.operation == request.operation
            && self.plan == request.plan
            && self.source == publication.source_identity
            && self.digest == publication.content_digest
            && self.rows == publication.rows
    }

    fn at(
        path: &Path,
        reader: &ParquetRecordBatchReaderBuilder<super::read::BoundedReader>,
        phase: &str,
    ) -> Result<Self> {
        let bytes = std::fs::metadata(path)
            .map_err(|error| failure(phase, error))?
            .len();
        Self::read(reader, bytes)
    }

    fn read(
        reader: &ParquetRecordBatchReaderBuilder<super::read::BoundedReader>,
        bytes: u64,
    ) -> Result<Self> {
        let footer = reader.metadata().file_metadata();
        let find = |key| {
            let mut entries = footer
                .key_value_metadata()
                .into_iter()
                .flat_map(|metadata| metadata.iter())
                .filter(|entry| entry.key == key);
            let value = entries
                .next()
                .and_then(|entry| entry.value.clone())
                .ok_or_else(|| {
                    failure(
                        "commit",
                        "conflict: target does not contain batch publication evidence",
                    )
                })?;
            if entries.next().is_some() {
                return Err(failure(
                    "commit",
                    "conflict: target has duplicate publication evidence",
                ));
            }
            Ok(value)
        };
        Ok(Self {
            operation: find(OPERATION)?,
            plan: find(PLAN)?,
            source: find(SOURCE)?,
            digest: find(CONTENT)?,
            rows: u64::try_from(footer.num_rows()).map_err(|error| failure("commit", error))?,
            bytes,
        })
    }
}

fn existing_commit(path: &Path) -> Result<ExistingCommit> {
    let reader = publication_reader(path, DEFAULT_BATCH_BYTES)?;
    ExistingCommit::at(path, &reader, "commit")
}

fn reject_other_operation(path: &Path, operation: &str, plan: &str, source: &str) -> Result<()> {
    if matches!(std::fs::symlink_metadata(path), Err(error) if error.kind() == std::io::ErrorKind::NotFound)
    {
        return Ok(());
    }
    let existing = existing_commit(path)?;
    if existing.operation != operation || existing.plan != plan || existing.source != source {
        return Err(failure(
            "commit",
            "conflict: target belongs to a different operation or input",
        ));
    }
    Ok(())
}

fn verify_publication(
    options: &SinkOptions,
    operation: &str,
    plan: &str,
    binding: String,
) -> Result<FiniteWriteReceipt> {
    let (target, _) = resolve_target(&options.path)?;
    let verify_bytes = options.row_group_bytes.max(DEFAULT_BATCH_BYTES);
    let reader = publication_reader(&target, verify_bytes)?;
    let existing = ExistingCommit::at(&target, &reader, "verify")?;
    if existing.operation != operation || existing.plan != plan {
        return Err(failure(
            "verify",
            "conflict: target belongs to a different operation or plan",
        ));
    }
    let (rows, content_digest) = publication_digest(reader, options, verify_bytes)?;
    existing.check_contents(rows, &content_digest)?;
    Ok(FiniteWriteReceipt {
        operation_id: existing.operation,
        binding,
        target: target.to_string_lossy().into_owned(),
        rows,
        bytes: existing.bytes,
        content_digest,
    })
}

fn clean_publication_schema(schema: &Schema) -> SchemaRef {
    let mut metadata = schema.metadata().clone();
    for key in [OPERATION, PLAN, SOURCE, CONTENT] {
        metadata.remove(key);
    }
    Arc::new(Schema::new_with_metadata(schema.fields().clone(), metadata))
}

fn publication_digest(
    reader: ParquetRecordBatchReaderBuilder<super::read::BoundedReader>,
    options: &SinkOptions,
    verify_bytes: usize,
) -> Result<(u64, String)> {
    let clean = clean_publication_schema(reader.schema());
    check_group_bytes(reader.metadata().row_groups(), verify_bytes)?;
    let mut digest = ContentDigest::new(&clean)?;
    let batches = reader
        .with_batch_size(options.row_group_rows.min(DEFAULT_BATCH_ROWS))
        .build()
        .map_err(|error| failure("verify", error))?;
    for batch in batches {
        let batch = batch.map_err(|error| failure("verify", error))?;
        if batch.get_array_memory_size() > verify_bytes {
            return Err(failure(
                "verify",
                "published batch exceeds verification byte limit",
            ));
        }
        digest.append(&batch)?;
    }
    Ok(digest.finish())
}

const DIGEST_BUFFER_BYTES: usize = 64 * 1024;

struct ContentDigest {
    hasher: Sha256,
    converter: RowConverter,
    buf: Vec<u8>,
    rows: u64,
}

impl ContentDigest {
    fn new(schema: &SchemaRef) -> Result<Self> {
        let mut hasher = Sha256::new();
        hasher.update(b"calc-flow/batch-parquet/arrow-row/v1\0");
        hasher.update((schema.fields().len() as u64).to_le_bytes());
        for field in schema.fields() {
            hash_bytes(&mut hasher, field.name().as_bytes());
            hash_bytes(&mut hasher, field.data_type().to_string().as_bytes());
            hasher.update([u8::from(field.is_nullable())]);
            hash_metadata(&mut hasher, field.metadata());
        }
        hash_metadata(&mut hasher, schema.metadata());
        let converter = RowConverter::new(
            schema
                .fields()
                .iter()
                .map(|field| SortField::new(field.data_type().clone()))
                .collect(),
        )
        .map_err(|error| failure("write", error))?;
        Ok(Self {
            hasher,
            converter,
            buf: Vec::with_capacity(DIGEST_BUFFER_BYTES),
            rows: 0,
        })
    }

    fn append(&mut self, batch: &RecordBatch) -> Result<()> {
        let rows = self
            .converter
            .convert_columns(batch.columns())
            .map_err(|error| failure("write", error))?;
        for row in &rows {
            let bytes = row.as_ref();
            let needed = size_of::<u64>().saturating_add(bytes.len());
            if self.buf.len().saturating_add(needed) > DIGEST_BUFFER_BYTES && !self.buf.is_empty() {
                self.hasher.update(&self.buf);
                self.buf.clear();
            }
            if needed > DIGEST_BUFFER_BYTES {
                hash_bytes(&mut self.hasher, bytes);
            } else {
                self.buf
                    .extend_from_slice(&(bytes.len() as u64).to_le_bytes());
                self.buf.extend_from_slice(bytes);
            }
        }
        if !self.buf.is_empty() {
            self.hasher.update(&self.buf);
            self.buf.clear();
        }
        self.rows = self
            .rows
            .checked_add(batch.num_rows() as u64)
            .ok_or_else(|| failure("write", "row count overflowed"))?;
        Ok(())
    }

    fn finish(self) -> (u64, String) {
        (self.rows, format!("{:x}", self.hasher.finalize()))
    }
}

fn hash_bytes(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn hash_metadata(hasher: &mut Sha256, entries: &Metadata) {
    hasher.update((entries.len() as u64).to_le_bytes());
    for (key, value) in entries {
        hash_bytes(hasher, key.as_bytes());
        hash_bytes(hasher, value.as_bytes());
    }
}

fn max_metadata_groups(schema: &SchemaRef) -> usize {
    // Each chunk contributes column-path, encoding, and bounded statistics
    // metadata. Verify the actual metadata size before publication as well.
    let estimate = schema
        .fields()
        .iter()
        .map(|field| 1024_usize.saturating_add(field.name().len()))
        .fold(512_usize, usize::saturating_add);
    DEFAULT_BATCH_BYTES / estimate
}

fn check_group_bytes(groups: &[RowGroupMetaData], limit: usize) -> Result<()> {
    for group in groups {
        let bytes = usize::try_from(group.total_byte_size()).unwrap_or(usize::MAX);
        if bytes > limit {
            return Err(failure(
                "verify",
                "Parquet row group exceeds verification byte limit",
            ));
        }
    }
    Ok(())
}
