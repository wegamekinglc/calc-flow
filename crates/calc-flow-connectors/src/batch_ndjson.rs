//! Bounded local NDJSON scans for finite batch projects.

mod row;

use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::datatypes::SchemaRef;
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use arrow_json::ReaderBuilder;
use arrow_json::reader::Decoder;
use async_trait::async_trait;
use calc_flow::{OpenedFiniteSource, ProjectSourceBinding, Result};
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::DataFusionError;
use datafusion::execution::TaskContext;
use datafusion::logical_expr::{Expr, TableType};
use datafusion::physical_plan::stream::RecordBatchReceiverStreamBuilder;
use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
use datafusion::physical_plan::{ExecutionPlan, SendableRecordBatchStream};
use tokio::sync::mpsc::Sender;

use crate::arrow_schema::schema_from_spec;
use crate::batch_file::{
    DEFAULT_BATCH_BYTES, DEFAULT_BATCH_ROWS, FileFormat, FileStamp, MAX_BYTE_LIMIT, MAX_ROW_LIMIT,
    binding_path, bounded_option, check_options, failure, invalid, open_unchanged,
    snapshot_identity, snapshot_paths,
};

const TAPE_BYTES_PER_FIELD: usize = 32;
const NDJSON_READ_BUF_BYTES: usize = 64 * 1024;
const NDJSON_CHANNEL_CAPACITY: usize = 4;
const MAX_NDJSON_WORKERS: usize = 8;

type BatchSender = Sender<datafusion::common::Result<RecordBatch>>;

#[derive(Debug)]
struct SourceOptions {
    path: PathBuf,
    schema: SchemaRef,
    batch_rows: usize,
    batch_bytes: usize,
}

impl SourceOptions {
    fn parse(binding: &ProjectSourceBinding) -> Result<Self> {
        let options = &binding.options;
        check_options(options, &["path", "max_batch_rows", "max_batch_bytes"])?;
        let path = binding_path(options)?;
        let schema = declared_schema(binding)?;
        let batch_bytes = bounded_option(
            options,
            "max_batch_bytes",
            DEFAULT_BATCH_BYTES,
            MAX_BYTE_LIMIT,
        )?;
        let batch_rows =
            bounded_option(options, "max_batch_rows", DEFAULT_BATCH_ROWS, MAX_ROW_LIMIT)?;
        // Limit the Arrow decoder's eager token and offset reservations.
        let row_overhead = (schema.fields().len() + 1).saturating_mul(TAPE_BYTES_PER_FIELD);
        let batch_rows = (batch_bytes / row_overhead).min(batch_rows);
        if batch_rows == 0 {
            return Err(invalid(
                "max_batch_bytes",
                "NDJSON column count leaves insufficient space to decode one record",
            ));
        }
        Ok(Self {
            path,
            schema,
            batch_rows,
            batch_bytes,
        })
    }
}

fn declared_schema(binding: &ProjectSourceBinding) -> Result<SchemaRef> {
    if binding.schema.is_empty() {
        return Err(invalid(
            "schema",
            "finite NDJSON requires a declared input schema",
        ));
    }
    let names: BTreeSet<_> = binding.schema.iter().map(|field| &field.name).collect();
    if names.len() != binding.schema.len() {
        return Err(invalid("schema", "schema field names must be unique"));
    }
    schema_from_spec(&binding.schema)
}

pub(crate) fn validate(binding: &ProjectSourceBinding) -> Result<()> {
    SourceOptions::parse(binding).map(drop)
}

pub(crate) async fn open(binding: &ProjectSourceBinding) -> Result<OpenedFiniteSource> {
    let options = SourceOptions::parse(binding)?;
    tokio::task::spawn_blocking(move || {
        let format = FileFormat::Ndjson;
        let (root, paths) =
            snapshot_paths(&options.path, format).map_err(|error| failure("open", error))?;
        let files = paths
            .into_iter()
            .map(|path| {
                let stamp = FileStamp::at(&path).map_err(|error| failure("open", error))?;
                Ok((path, stamp))
            })
            .collect::<Result<Vec<_>>>()?;
        let snapshot = snapshot_identity(
            &root,
            format.domain(),
            files.iter().map(|(path, stamp)| (path, stamp)),
        );
        Ok(OpenedFiniteSource {
            provider: Arc::new(NdjsonTable {
                options: Arc::new(options),
                files: files.into(),
            }),
            snapshot: Some(snapshot),
        })
    })
    .await
    .map_err(|error| failure("open", error))?
}

#[derive(Debug)]
struct NdjsonTable {
    options: Arc<SourceOptions>,
    files: Arc<[(PathBuf, FileStamp)]>,
}

#[async_trait]
impl TableProvider for NdjsonTable {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.options.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    async fn scan(
        &self,
        _state: &dyn Session,
        projection: Option<&[usize]>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
        let schema = projection
            .map(|columns| self.options.schema.project(columns).map(Arc::new))
            .transpose()?
            .unwrap_or_else(|| self.schema());
        let partition = NdjsonPartition {
            options: Arc::clone(&self.options),
            files: Arc::clone(&self.files),
            schema: Arc::clone(&schema),
        };
        Ok(Arc::new(StreamingTableExec::try_new(
            schema,
            vec![Arc::new(partition)],
            None,
            [],
            false,
            None,
        )?))
    }
}

#[derive(Clone, Debug)]
struct NdjsonPartition {
    options: Arc<SourceOptions>,
    files: Arc<[(PathBuf, FileStamp)]>,
    schema: SchemaRef,
}

impl PartitionStream for NdjsonPartition {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, context: Arc<TaskContext>) -> SendableRecordBatchStream {
        let workers = context
            .session_config()
            .target_partitions()
            .clamp(1, MAX_NDJSON_WORKERS);
        let mut builder = RecordBatchReceiverStreamBuilder::new(
            Arc::clone(&self.schema),
            NDJSON_CHANNEL_CAPACITY,
        );
        let sender = builder.tx();
        let scan = self.clone();
        builder.spawn_blocking(move || scan.read_all(&sender, workers));
        builder.build()
    }
}

impl NdjsonPartition {
    fn read_all(&self, sender: &BatchSender, workers: usize) -> datafusion::common::Result<()> {
        if workers <= 1 || self.files.len() < 2 {
            for (path, stamp) in &*self.files {
                if sender.is_closed() {
                    break;
                }
                self.read_file(path, stamp, sender).map_err(|error| {
                    DataFusionError::External(Box::new(error)).context(path.display().to_string())
                })?;
            }
            return Ok(());
        }
        self.read_files_parallel_ordered(sender, workers)
    }

    fn read_files_parallel_ordered(
        &self,
        sender: &BatchSender,
        workers: usize,
    ) -> datafusion::common::Result<()> {
        for wave in self.files.chunks(workers) {
            if sender.is_closed() {
                break;
            }
            self.read_file_wave(wave, sender)?;
        }
        Ok(())
    }

    fn read_file_wave(
        &self,
        wave: &[(PathBuf, FileStamp)],
        sender: &BatchSender,
    ) -> datafusion::common::Result<()> {
        std::thread::scope(|scope| {
            let mut receivers = Vec::with_capacity(wave.len());
            let mut handles = Vec::with_capacity(wave.len());
            for (path, stamp) in wave {
                let (tx, rx) =
                    std::sync::mpsc::sync_channel::<Result<RecordBatch>>(NDJSON_CHANNEL_CAPACITY);
                receivers.push((path, rx));
                handles.push(scope.spawn(move || self.read_file_into(path, stamp, &tx)));
            }
            let forward = forward_ndjson_receivers(receivers, sender);
            join_ndjson_workers(wave, handles, forward)
        })
    }

    fn read_file_into(
        &self,
        path: &Path,
        stamp: &FileStamp,
        tx: &std::sync::mpsc::SyncSender<Result<RecordBatch>>,
    ) -> Result<()> {
        let file = open_unchanged(path, stamp).map_err(|error| failure("read", error))?;
        let mut input = BufReader::with_capacity(NDJSON_READ_BUF_BYTES, file);
        let mut scan = NdjsonReader::new(&self.options, &self.schema)?;
        scan.read_with_sink(&mut input, &mut |batch| Ok(tx.send(Ok(batch)).is_ok()))?;
        if &FileStamp::at(path).map_err(|error| failure("read", error))? != stamp {
            return Err(failure("read", "NDJSON input changed during the run"));
        }
        Ok(())
    }

    fn read_file(&self, path: &Path, stamp: &FileStamp, sender: &BatchSender) -> Result<()> {
        let file = open_unchanged(path, stamp).map_err(|error| failure("read", error))?;
        let mut input = BufReader::with_capacity(NDJSON_READ_BUF_BYTES, file);
        let mut scan = NdjsonReader::new(&self.options, &self.schema)?;
        scan.read(&mut input, sender)?;
        if !sender.is_closed()
            && &FileStamp::at(path).map_err(|error| failure("read", error))? != stamp
        {
            return Err(failure("read", "NDJSON input changed during the run"));
        }
        Ok(())
    }
}

struct NdjsonReader<'a> {
    line: Vec<u8>,
    projected: SchemaRef,
    fast: Option<crate::fixed_json::FastNdjsonDecoder>,
    decoder: Option<Decoder>,
    layout: row::Layout<'a>,
    rows: usize,
    bytes: usize,
    batch_rows: usize,
    batch_bytes: usize,
}

impl<'a> NdjsonReader<'a> {
    fn new(options: &'a SourceOptions, projected: &SchemaRef) -> Result<Self> {
        let projection = projected_indices(&options.schema, projected);
        let fast = projection.as_deref().and_then(|indices| {
            crate::fixed_json::FastNdjsonDecoder::new_projected(
                &options.schema,
                projected,
                indices,
                options.batch_rows,
            )
        });
        let decoder = (fast.is_none() && !projected.fields().is_empty())
            .then(|| build_arrow_decoder(projected, options.batch_rows))
            .transpose()?;
        Ok(Self {
            line: Vec::new(),
            fast,
            decoder,
            projected: Arc::clone(projected),
            layout: row::Layout::new(&options.schema, projected),
            rows: 0,
            bytes: 0,
            batch_rows: options.batch_rows,
            batch_bytes: options.batch_bytes,
        })
    }

    fn read(&mut self, input: &mut impl BufRead, sender: &BatchSender) -> Result<()> {
        self.read_with_sink(input, &mut |batch| {
            Ok(sender.blocking_send(Ok(batch)).is_ok())
        })
    }

    fn read_with_sink(
        &mut self,
        input: &mut impl BufRead,
        emit: &mut dyn FnMut(RecordBatch) -> Result<bool>,
    ) -> Result<()> {
        let mut line_number = 0usize;
        let mut keep_going = true;
        while keep_going && self.step_read_loop(input, &mut line_number, emit, &mut keep_going)? {}
        if keep_going {
            self.flush_sink(emit).map(drop)?;
        }
        Ok(())
    }

    fn step_read_loop(
        &mut self,
        input: &mut impl BufRead,
        line_number: &mut usize,
        emit: &mut dyn FnMut(RecordBatch) -> Result<bool>,
        keep_going: &mut bool,
    ) -> Result<bool> {
        match self.try_fast_step(input, line_number, emit)? {
            BufferStep::Consumed => Ok(true),
            BufferStep::Stopped => {
                *keep_going = false;
                Ok(false)
            }
            BufferStep::Eof => Ok(false),
            BufferStep::NeedSlowLine => {
                self.read_next_slow_line(input, line_number, emit, keep_going)
            }
        }
    }

    fn read_next_slow_line(
        &mut self,
        input: &mut impl BufRead,
        line_number: &mut usize,
        emit: &mut dyn FnMut(RecordBatch) -> Result<bool>,
        keep_going: &mut bool,
    ) -> Result<bool> {
        if !read_line(input, &mut self.line, self.batch_bytes)? {
            return Ok(false);
        }
        *line_number += 1;
        *keep_going = self.process_line_sink(*line_number, emit)?;
        Ok(true)
    }

    fn try_fast_step(
        &mut self,
        input: &mut impl BufRead,
        line_number: &mut usize,
        emit: &mut dyn FnMut(RecordBatch) -> Result<bool>,
    ) -> Result<BufferStep> {
        if self.fast.is_none() {
            return Ok(BufferStep::NeedSlowLine);
        }
        self.drain_buffered_fast(input, line_number, emit)
    }

    /// Zero-copy fast path: parses complete lines directly out of `BufReader::fill_buf()`
    /// without copying into `self.line`.
    fn drain_buffered_fast(
        &mut self,
        input: &mut impl BufRead,
        line_number: &mut usize,
        emit: &mut dyn FnMut(RecordBatch) -> Result<bool>,
    ) -> Result<BufferStep> {
        let available = input.fill_buf().map_err(|error| failure("read", error))?;
        if available.is_empty() {
            return Ok(BufferStep::Eof);
        }
        let mut consumed = 0usize;
        let mut outcome = BufferStep::Consumed;
        while let Some(rel) = find_newline(&available[consumed..]) {
            let line = &available[consumed..=(consumed + rel)];
            match self.consume_fast_line(line, line_number, emit) {
                Ok(BufferStep::Consumed) => consumed += rel + 1,
                Ok(step) => {
                    outcome = step;
                    break;
                }
                Err(error) => {
                    input.consume(consumed);
                    return Err(error);
                }
            }
        }
        input.consume(consumed);
        Ok(finish_fast_drain(outcome, consumed))
    }

    fn consume_fast_line(
        &mut self,
        line: &[u8],
        line_number: &mut usize,
        emit: &mut dyn FnMut(RecordBatch) -> Result<bool>,
    ) -> Result<BufferStep> {
        if line.len() > self.batch_bytes {
            return Err(failure("read", "NDJSON line exceeds max_batch_bytes"));
        }
        if is_blank_fast_line(line) {
            *line_number += 1;
            return Ok(BufferStep::Consumed);
        }
        if self.line_exceeds_batch(line.len()) && !self.flush_sink(emit)? {
            return Ok(BufferStep::Stopped);
        }
        if let Some(fast) = &mut self.fast
            && fast.push_single_object(line)
        {
            self.rows += 1;
            self.bytes += line.len();
            *line_number += 1;
            return Ok(BufferStep::Consumed);
        }
        Ok(BufferStep::NeedSlowLine)
    }

    fn line_exceeds_batch(&self, line_len: usize) -> bool {
        self.rows == self.batch_rows || line_len > self.batch_bytes - self.bytes
    }

    fn process_line_sink(
        &mut self,
        line_number: usize,
        emit: &mut dyn FnMut(RecordBatch) -> Result<bool>,
    ) -> Result<bool> {
        if blank_line(&self.line) {
            return Ok(true);
        }
        if self.batch_full() && !self.flush_sink(emit)? {
            return Ok(false);
        }
        self.push_line_sink(line_number, emit)
    }

    fn batch_full(&self) -> bool {
        self.rows == self.batch_rows || self.line.len() > self.batch_bytes - self.bytes
    }

    fn push_line_sink(
        &mut self,
        line_number: usize,
        emit: &mut dyn FnMut(RecordBatch) -> Result<bool>,
    ) -> Result<bool> {
        if let Some(fast) = &mut self.fast {
            if fast.push_single_object(&self.line) {
                self.rows += 1;
                self.bytes += self.line.len();
                return Ok(true);
            }
            return self.push_line_fallback_sink(line_number, emit);
        }
        self.push_line_arrow(line_number)?;
        Ok(true)
    }

    fn push_line_fallback_sink(
        &mut self,
        line_number: usize,
        emit: &mut dyn FnMut(RecordBatch) -> Result<bool>,
    ) -> Result<bool> {
        if !self.flush_or_reset_fast_sink(emit)? {
            return Ok(false);
        }
        self.ensure_arrow_decoder()?;
        self.push_line_arrow(line_number)?;
        self.flush_arrow_sink(emit)
    }

    fn flush_or_reset_fast_sink(
        &mut self,
        emit: &mut dyn FnMut(RecordBatch) -> Result<bool>,
    ) -> Result<bool> {
        if self.rows > 0 {
            return self.flush_sink(emit);
        }
        if let Some(fast) = &mut self.fast {
            fast.discard_partial();
        }
        Ok(true)
    }

    fn ensure_arrow_decoder(&mut self) -> Result<()> {
        if !self.projected.fields().is_empty() && self.decoder.is_none() {
            self.decoder = Some(build_arrow_decoder(&self.projected, self.batch_rows)?);
        }
        Ok(())
    }

    fn push_line_arrow(&mut self, line_number: usize) -> Result<()> {
        let validated = self.layout.prepare(&self.line).map_err(|error| {
            failure(
                "read",
                format_args!("invalid NDJSON at line {line_number}: {error}"),
            )
        })?;
        if let Some(decoder) = &mut self.decoder {
            let consumed = decoder
                .decode(validated)
                .map_err(|error| failure("read", error))?;
            if consumed != validated.len() {
                return Err(failure(
                    "read",
                    "NDJSON decoder did not consume a complete line",
                ));
            }
        }
        self.rows += 1;
        self.bytes += self.line.len();
        Ok(())
    }

    fn flush_sink(&mut self, emit: &mut dyn FnMut(RecordBatch) -> Result<bool>) -> Result<bool> {
        if let Some(fast) = &mut self.fast {
            let batch = fast.flush();
            self.rows = 0;
            self.bytes = 0;
            return self.emit_batch_sink(batch, emit);
        }
        self.flush_arrow_sink(emit)
    }

    fn flush_arrow_sink(
        &mut self,
        emit: &mut dyn FnMut(RecordBatch) -> Result<bool>,
    ) -> Result<bool> {
        let batch = if let Some(decoder) = &mut self.decoder {
            decoder.flush().map_err(|error| failure("read", error))?
        } else if self.rows == 0 {
            None
        } else {
            // Constant expressions need the validated row count only.
            let options = RecordBatchOptions::new().with_row_count(Some(self.rows));
            Some(
                RecordBatch::try_new_with_options(self.projected.clone(), Vec::new(), &options)
                    .map_err(|error| failure("read", error))?,
            )
        };
        self.rows = 0;
        self.bytes = 0;
        self.emit_batch_sink(batch, emit)
    }

    fn emit_batch_sink(
        &self,
        batch: Option<RecordBatch>,
        emit: &mut dyn FnMut(RecordBatch) -> Result<bool>,
    ) -> Result<bool> {
        match batch {
            Some(batch) if batch.get_array_memory_size() > self.batch_bytes => Err(failure(
                "read",
                "decoded NDJSON batch exceeds max_batch_bytes",
            )),
            Some(batch) => emit(batch),
            None => Ok(true),
        }
    }
}

enum BufferStep {
    Consumed,
    NeedSlowLine,
    Stopped,
    Eof,
}

fn is_blank_fast_line(line: &[u8]) -> bool {
    line[0] != b'{' && blank_line(line)
}

fn finish_fast_drain(outcome: BufferStep, consumed: usize) -> BufferStep {
    match outcome {
        BufferStep::Consumed if consumed > 0 => BufferStep::Consumed,
        BufferStep::Consumed => BufferStep::NeedSlowLine,
        other => other,
    }
}

fn find_newline(buf: &[u8]) -> Option<usize> {
    let mut chunks = buf.chunks_exact(8);
    let mut offset = 0usize;
    for chunk in &mut chunks {
        let word = u64::from_le_bytes(chunk.try_into().unwrap());
        let xor = word ^ 0x0a0a_0a0a_0a0a_0a0a;
        let has_zero = xor.wrapping_sub(0x0101_0101_0101_0101) & !xor & 0x8080_8080_8080_8080;
        if has_zero != 0 {
            let lane = usize::try_from(has_zero.trailing_zeros() / 8).unwrap();
            return Some(offset + lane);
        }
        offset += 8;
    }
    chunks
        .remainder()
        .iter()
        .position(|&b| b == b'\n')
        .map(|pos| offset + pos)
}

fn forward_ndjson_receivers(
    receivers: Vec<(&PathBuf, std::sync::mpsc::Receiver<Result<RecordBatch>>)>,
    sender: &BatchSender,
) -> datafusion::common::Result<()> {
    for (path, rx) in receivers {
        for item in rx {
            let batch = item.map_err(|error| {
                DataFusionError::External(Box::new(error)).context(path.display().to_string())
            })?;
            if sender.blocking_send(Ok(batch)).is_err() {
                return Ok(());
            }
        }
    }
    Ok(())
}

fn join_ndjson_workers(
    wave: &[(PathBuf, FileStamp)],
    handles: Vec<std::thread::ScopedJoinHandle<'_, Result<()>>>,
    forward: datafusion::common::Result<()>,
) -> datafusion::common::Result<()> {
    let mut first_err = forward.err();
    for ((path, _), handle) in wave.iter().zip(handles) {
        let worker_res = handle
            .join()
            .map_err(|_| DataFusionError::Execution("NDJSON prefetch worker panicked".into()))?;
        if first_err.is_none()
            && let Err(error) = worker_res
        {
            first_err = Some(
                DataFusionError::External(Box::new(error)).context(path.display().to_string()),
            );
        }
    }
    match first_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

fn build_arrow_decoder(projected: &SchemaRef, batch_rows: usize) -> Result<Decoder> {
    ReaderBuilder::new(Arc::clone(projected))
        .with_batch_size(batch_rows)
        .with_strict_mode(true)
        .build_decoder()
        .map_err(|error| failure("read", error))
}

fn projected_indices(
    full: &arrow::datatypes::Schema,
    projected: &arrow::datatypes::Schema,
) -> Option<Vec<usize>> {
    projected
        .fields()
        .iter()
        .map(|field| full.index_of(field.name()).ok())
        .collect()
}

fn blank_line(line: &[u8]) -> bool {
    line.iter()
        .all(|byte| matches!(byte, b' ' | b'\t' | b'\r' | b'\n'))
}

fn read_line(input: &mut impl BufRead, line: &mut Vec<u8>, limit: usize) -> Result<bool> {
    line.clear();
    // Limit read_until before it grows the line buffer. The extra byte catches
    // overflow even when the source ends without a newline.
    let bytes = input
        .take((limit + 1) as u64)
        .read_until(b'\n', line)
        .map_err(|error| failure("read", error))?;
    if bytes > limit {
        return Err(failure("read", "NDJSON line exceeds max_batch_bytes"));
    }
    Ok(bytes != 0)
}

#[cfg(test)]
mod tests {
    use std::io::{BufReader, Cursor};

    use super::read_line;

    #[test]
    fn caps_a_logical_line_before_copying_the_entire_input() {
        let bytes = b"0123456789\nnext";
        let mut input = BufReader::with_capacity(3, Cursor::new(bytes));
        let mut line = Vec::new();
        let error = read_line(&mut input, &mut line, 6).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("NDJSON line exceeds max_batch_bytes")
        );
        assert_eq!(line, b"0123456");
    }

    #[test]
    fn preserves_the_final_line_without_a_line_terminator() {
        let mut input = BufReader::with_capacity(2, Cursor::new(b"{}\n{\"a\":1}"));
        let mut line = Vec::new();
        assert!(read_line(&mut input, &mut line, 8).unwrap());
        assert_eq!(line, b"{}\n");
        assert!(read_line(&mut input, &mut line, 8).unwrap());
        assert_eq!(line, b"{\"a\":1}");
        assert!(!read_line(&mut input, &mut line, 8).unwrap());
    }

    #[test]
    fn fast_ndjson_handles_projection_count_only_escaped_key_fallback_and_errors() {
        use std::sync::Arc;

        use arrow::array::Int64Array;
        use arrow::datatypes::{DataType, Field, Schema};

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("memo", DataType::Utf8, true),
        ]));
        let run = |bytes: &[u8], projection: &[usize]| -> super::Result<Vec<super::RecordBatch>> {
            let options = super::SourceOptions {
                path: super::PathBuf::from("test.ndjson"),
                schema: Arc::clone(&schema),
                batch_rows: 4,
                batch_bytes: 64 * 1024,
            };
            let projected = Arc::new(schema.project(projection).unwrap());
            let (tx, mut rx) = tokio::sync::mpsc::channel(16);
            let mut reader = super::NdjsonReader::new(&options, &projected)?;
            let mut input = BufReader::new(Cursor::new(bytes));
            reader.read(&mut input, &tx)?;
            drop(tx);
            let mut batches = Vec::new();
            while let Ok(item) = rx.try_recv() {
                batches.push(item.unwrap());
            }
            Ok(batches)
        };

        // Mix normal rows and escaped field name fallback in one stream.
        let mixed = b"{\"id\":1,\"memo\":\"a\"}\n{\"\\u0069d\":2,\"memo\":\"b\"}\n{\"id\":3}\n";
        let projected = run(mixed, &[0]).unwrap();
        let ids: Vec<i64> = projected
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(ids, vec![1, 2, 3]);

        // Empty count-only projection validates all fields and preserves total row count.
        let count_only = run(mixed, &[]).unwrap();
        assert_eq!(
            count_only
                .iter()
                .map(super::RecordBatch::num_rows)
                .sum::<usize>(),
            3
        );

        // Two objects on one line and unknown/duplicate fields still return exact error text.
        let dup = run(b"{\"id\":1,\"id\":2}\n", &[0]).unwrap_err().to_string();
        assert!(dup.contains("duplicate field"), "{dup}");
        let two = run(b"{\"id\":1}{\"id\":2}\n", &[0])
            .unwrap_err()
            .to_string();
        assert!(two.contains("invalid NDJSON"), "{two}");
    }

    #[test]
    fn swar_find_newline_handles_all_alignments_and_tails() {
        for len in 0..24 {
            let mut buf = vec![b'x'; len];
            assert_eq!(super::find_newline(&buf), None);
            buf.push(b'\n');
            buf.extend_from_slice(b"tail");
            assert_eq!(super::find_newline(&buf), Some(len));
        }
    }

    #[tokio::test]
    async fn parallel_ndjson_multi_file_preserves_exact_order() {
        use arrow::array::Int64Array;
        use datafusion::prelude::{SessionConfig, SessionContext};
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::write(dir.path().join("01.ndjson"), "{\"id\":1}\n\n{\"id\":2}\n").unwrap();
        std::fs::write(dir.path().join("02.ndjson"), "{\"id\":3}\n{\"id\":4}\n").unwrap();
        std::fs::write(dir.path().join("03.ndjson"), "{\"id\":5}\n{\"id\":6}").unwrap();
        let binding: calc_flow::ProjectSourceBinding = serde_json::from_value(serde_json::json!({
            "binding": "input",
            "connector": {"provider": "calc-flow-connectors", "name": "file", "version": "2.0.0"},
            "format": {"name": "ndjson", "version": "1"},
            "options": {"path": dir.path(), "max_batch_rows": 16, "max_batch_bytes": 65_536},
            "schema": [{"name": "id", "data_type": "int64", "nullable": false}]
        }))
        .unwrap();
        let opened = super::open(&binding).await.unwrap();
        let ctx = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(4));
        ctx.register_table("t", opened.provider).unwrap();
        let batches = ctx
            .sql("SELECT id FROM t")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let ids: Vec<i64> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(ids, vec![1, 2, 3, 4, 5, 6]);
    }
}
