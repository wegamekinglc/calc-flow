//! Bounded local CSV scans for finite batch projects.

use std::collections::BTreeSet;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::compute::cast;
use arrow::datatypes::{DataType, Schema, SchemaRef};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use arrow_csv::ReaderBuilder;
use arrow_csv::reader::Decoder;
use async_trait::async_trait;
use calc_flow::{OpenedFiniteSource, ProjectSourceBinding, Result};
use csv_core::{ReadRecordResult, Reader};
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
use crate::options::bool_option;

const BUFFER_BYTES: usize = 65_536;
const CSV_CHANNEL_CAPACITY: usize = 8;
const MAX_CSV_WORKERS: usize = 8;
const CSV_OFFSET_BUDGET_PER_FIELD: usize = 16;

type BatchSender = Sender<datafusion::common::Result<RecordBatch>>;

#[derive(Debug)]
struct SourceOptions {
    path: PathBuf,
    schema: SchemaRef,
    header: bool,
    batch_rows: usize,
    batch_bytes: usize,
}

impl SourceOptions {
    fn parse(binding: &ProjectSourceBinding) -> Result<Self> {
        let options = &binding.options;
        check_options(
            options,
            &["path", "header", "max_batch_rows", "max_batch_bytes"],
        )?;
        let batch_bytes = bounded_option(
            options,
            "max_batch_bytes",
            DEFAULT_BATCH_BYTES,
            MAX_BYTE_LIMIT,
        )?;
        let configured_rows =
            bounded_option(options, "max_batch_rows", DEFAULT_BATCH_ROWS, MAX_ROW_LIMIT)?;
        Ok(Self {
            path: binding_path(options)?,
            schema: schema_from_spec(&binding.schema)?,
            header: bool_option(options, "header")?.unwrap_or(true),
            batch_rows: row_target(binding, configured_rows, batch_bytes)?,
            batch_bytes,
        })
    }
}

fn row_target(
    binding: &ProjectSourceBinding,
    configured_rows: usize,
    batch_bytes: usize,
) -> Result<usize> {
    if binding.schema.is_empty() {
        return Err(invalid(
            "schema",
            "finite CSV requires a declared input schema",
        ));
    }
    let distinct = binding
        .schema
        .iter()
        .map(|field| &field.name)
        .collect::<BTreeSet<_>>();
    if distinct.len() != binding.schema.len() {
        return Err(invalid("schema", "schema field names must be unique"));
    }
    // Arrow CSV allocates per-field offsets and estimated values up front.
    let row_overhead = binding
        .schema
        .len()
        .saturating_mul(CSV_OFFSET_BUDGET_PER_FIELD);
    let batch_rows = configured_rows.min(batch_bytes / row_overhead);
    if batch_rows == 0 {
        return Err(invalid(
            "max_batch_bytes",
            "CSV column count leaves insufficient space to decode one record",
        ));
    }
    Ok(batch_rows)
}

pub(crate) fn validate(binding: &ProjectSourceBinding) -> Result<()> {
    SourceOptions::parse(binding).map(drop)
}

pub(crate) async fn open(binding: &ProjectSourceBinding) -> Result<OpenedFiniteSource> {
    let options = SourceOptions::parse(binding)?;
    tokio::task::spawn_blocking(move || {
        let (root, paths) = snapshot_paths(&options.path, FileFormat::Csv)
            .map_err(|error| failure("open", error))?;
        let files = paths
            .into_iter()
            .map(|path| {
                let stamp = FileStamp::at(&path).map_err(|error| failure("open", error))?;
                Ok((path, stamp))
            })
            .collect::<Result<Vec<_>>>()?;
        let snapshot = snapshot_identity(
            &root,
            FileFormat::Csv.domain(),
            files.iter().map(|(path, stamp)| (path, stamp)),
        );
        Ok(OpenedFiniteSource {
            provider: Arc::new(CsvTable {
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
struct CsvTable {
    options: Arc<SourceOptions>,
    files: Arc<[(PathBuf, FileStamp)]>,
}

#[async_trait]
impl TableProvider for CsvTable {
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
        let partition = CsvPartition {
            options: Arc::clone(&self.options),
            files: Arc::clone(&self.files),
            schema: Arc::clone(&schema),
            projection: projection.map(<[usize]>::to_vec),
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
struct CsvPartition {
    options: Arc<SourceOptions>,
    files: Arc<[(PathBuf, FileStamp)]>,
    schema: SchemaRef,
    projection: Option<Vec<usize>>,
}

impl PartitionStream for CsvPartition {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, context: Arc<TaskContext>) -> SendableRecordBatchStream {
        let workers = context
            .session_config()
            .target_partitions()
            .clamp(1, MAX_CSV_WORKERS);
        let mut builder =
            RecordBatchReceiverStreamBuilder::new(Arc::clone(&self.schema), CSV_CHANNEL_CAPACITY);
        let sender = builder.tx();
        let scan = self.clone();
        builder.spawn_blocking(move || scan.read_all(&sender, workers));
        builder.build()
    }
}

impl CsvPartition {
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
                    std::sync::mpsc::sync_channel::<Result<RecordBatch>>(CSV_CHANNEL_CAPACITY);
                receivers.push((path, rx));
                handles.push(scope.spawn(move || self.read_file_into(path, stamp, &tx)));
            }
            let forward = forward_csv_receivers(receivers, sender);
            join_csv_workers(wave, handles, forward)
        })
    }

    fn read_file_into(
        &self,
        path: &Path,
        stamp: &FileStamp,
        tx: &std::sync::mpsc::SyncSender<Result<RecordBatch>>,
    ) -> Result<()> {
        let file = open_unchanged(path, stamp).map_err(|error| failure("read", error))?;
        let mut input = BufReader::with_capacity(BUFFER_BYTES, file);
        let completed = self.stream_csv_into(&mut input, tx)?;
        if completed && &FileStamp::at(path).map_err(|error| failure("read", error))? != stamp {
            return Err(failure("read", "CSV input changed during the run"));
        }
        Ok(())
    }

    fn stream_csv_into(
        &self,
        input: &mut impl BufRead,
        tx: &std::sync::mpsc::SyncSender<Result<RecordBatch>>,
    ) -> Result<bool> {
        let mut decoder = self.decoder();
        let mut frames = CsvFrames::new(self.options.batch_rows, self.options.batch_bytes);
        loop {
            let eof = frames.read_unbounded_cancel(input, || false)?;
            if let Some(batch) = decode(&mut decoder, &frames.batch, eof)? {
                let batch = adapt_batch(batch, &self.schema, self.options.batch_bytes)?;
                if tx.send(Ok(batch)).is_err() {
                    return Ok(false);
                }
            }
            if eof {
                return Ok(true);
            }
        }
    }
    fn read_file(&self, path: &Path, stamp: &FileStamp, sender: &BatchSender) -> Result<()> {
        let file = open_unchanged(path, stamp).map_err(|error| failure("read", error))?;
        let mut input = BufReader::with_capacity(BUFFER_BYTES, file);
        self.read_batches(&mut input, sender)?;
        if !sender.is_closed()
            && &FileStamp::at(path).map_err(|error| failure("read", error))? != stamp
        {
            return Err(failure("read", "CSV input changed during the run"));
        }
        Ok(())
    }

    fn decoder(&self) -> Decoder {
        let mut builder = ReaderBuilder::new(decoder_schema(&self.options.schema))
            .with_header(self.options.header)
            .with_header_validation(self.options.header)
            .with_batch_size(self.options.batch_rows);
        if let Some(columns) = &self.projection {
            builder = builder.with_projection(columns.clone());
        }
        builder.build_decoder()
    }

    fn read_batches(&self, input: &mut impl BufRead, sender: &BatchSender) -> Result<()> {
        let mut decoder = self.decoder();
        let mut frames = CsvFrames::new(self.options.batch_rows, self.options.batch_bytes);
        loop {
            let eof = frames.read(input, sender)?;
            if sender.is_closed() {
                return Ok(());
            }
            if let Some(batch) = decode(&mut decoder, &frames.batch, eof)? {
                let batch = adapt_batch(batch, &self.schema, self.options.batch_bytes)?;
                if sender.blocking_send(Ok(batch)).is_err() {
                    return Ok(());
                }
            }
            if eof {
                break;
            }
        }
        Ok(())
    }
}

fn decoder_schema(schema: &SchemaRef) -> SchemaRef {
    if !schema
        .fields()
        .iter()
        .any(|field| field.data_type() == &DataType::LargeUtf8)
    {
        return Arc::clone(schema);
    }
    // Arrow CSV decodes Utf8. A frame is at most 1 GiB and therefore fits
    // within Utf8's offset range before the projected results are widened.
    let fields = schema
        .fields()
        .iter()
        .map(|field| match field.data_type() {
            DataType::LargeUtf8 => Arc::new(field.as_ref().clone().with_data_type(DataType::Utf8)),
            _ => Arc::clone(field),
        })
        .collect::<Vec<_>>();
    Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()))
}

fn adapt_batch(batch: RecordBatch, schema: &SchemaRef, limit: usize) -> Result<RecordBatch> {
    let batch = if batch.schema() == *schema {
        batch
    } else {
        widen_strings(&batch, schema).map_err(|error| failure("read", error))?
    };
    check_batch_size(&batch, limit)?;
    Ok(batch)
}

fn widen_strings(
    batch: &RecordBatch,
    schema: &SchemaRef,
) -> std::result::Result<RecordBatch, arrow::error::ArrowError> {
    let columns = batch
        .columns()
        .iter()
        .zip(schema.fields())
        .map(|(column, field)| {
            if field.data_type() == &DataType::LargeUtf8 {
                cast(column, &DataType::LargeUtf8)
            } else {
                Ok(Arc::clone(column))
            }
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
    RecordBatch::try_new_with_options(Arc::clone(schema), columns, &options)
}

fn check_batch_size(batch: &RecordBatch, limit: usize) -> Result<()> {
    if batch.get_array_memory_size() > limit {
        return Err(failure("read", "decoded CSV batch exceeds max_batch_bytes"));
    }
    Ok(())
}

fn decode(decoder: &mut Decoder, mut input: &[u8], eof: bool) -> Result<Option<RecordBatch>> {
    while !input.is_empty() {
        let consumed = decoder
            .decode(input)
            .map_err(|error| failure("read", error))?;
        if consumed == 0 {
            return Err(failure(
                "read",
                "CSV decoder did not consume a complete input frame",
            ));
        }
        input = &input[consumed..];
    }
    if eof {
        decoder
            .decode(&[])
            .map_err(|error| failure("read", error))?;
    }
    decoder.flush().map_err(|error| failure("read", error))
}

/// Keeps a bounded frame of whole logical records and one lookahead record.
/// Framing and column conversion use the same CSV quoting rules.
struct CsvFrames {
    records: Reader,
    scratch: Box<[u8]>,
    ends: [usize; 64],
    pending: Vec<u8>,
    batch: Vec<u8>,
    rows: usize,
    bytes: usize,
    eof: bool,
    frame_saw_quote: bool,
}

impl CsvFrames {
    fn new(rows: usize, bytes: usize) -> Self {
        Self {
            records: Reader::new(),
            scratch: vec![0; BUFFER_BYTES].into_boxed_slice(),
            ends: [0; 64],
            pending: Vec::new(),
            batch: Vec::new(),
            rows,
            bytes,
            eof: false,
            frame_saw_quote: false,
        }
    }

    fn read(&mut self, input: &mut impl BufRead, sender: &BatchSender) -> Result<bool> {
        self.read_unbounded_cancel(input, || sender.is_closed())
    }

    fn read_unbounded_cancel(
        &mut self,
        input: &mut impl BufRead,
        is_closed: impl Fn() -> bool,
    ) -> Result<bool> {
        self.batch.clear();
        self.frame_saw_quote = false;
        let mut rows_left = self.rows;
        while rows_left > 0 {
            let filled = self.step_frame_fill(input, rows_left, &is_closed)?;
            if filled == 0 {
                break;
            }
            rows_left -= filled;
        }
        Ok(self.eof && self.pending.is_empty())
    }

    fn step_frame_fill(
        &mut self,
        input: &mut impl BufRead,
        rows_left: usize,
        is_closed: &impl Fn() -> bool,
    ) -> Result<usize> {
        if self.pending.is_empty() && !self.eof {
            let taken = self.read_fresh_rows(input, rows_left, is_closed)?;
            if taken > 0 {
                return Ok(taken);
            }
        }
        Ok(self.take_pending_row())
    }

    fn read_fresh_rows(
        &mut self,
        input: &mut impl BufRead,
        rows_left: usize,
        is_closed: &impl Fn() -> bool,
    ) -> Result<usize> {
        let taken = self.try_read_unquoted_bulk(input, rows_left)?;
        if taken > 0 {
            return Ok(taken);
        }
        Ok(usize::from(self.read_record_checked(input, is_closed)?))
    }

    fn take_pending_row(&mut self) -> usize {
        if self.pending.is_empty() || self.pending.len() > self.bytes - self.batch.len() {
            return 0;
        }
        self.batch.extend_from_slice(&self.pending);
        self.pending.clear();
        1
    }

    /// Zero-`csv_core` fast path: bulk-copies complete unquoted lines directly
    /// from the `BufReader` buffer into `self.batch` when no `"` appears.
    fn try_read_unquoted_bulk(
        &mut self,
        input: &mut impl BufRead,
        rows_left: usize,
    ) -> Result<usize> {
        if self.frame_saw_quote {
            return Ok(0);
        }
        let available = input.fill_buf().map_err(|error| failure("read", error))?;
        if available.is_empty() {
            return Ok(0);
        }
        let max_bytes = self.bytes - self.batch.len();
        let scan_len = available.len().min(max_bytes);
        let (end, count, saw_quote) = scan_unquoted_lines(&available[..scan_len], rows_left);
        if count == 0 {
            if saw_quote {
                self.frame_saw_quote = true;
            }
            return Ok(0);
        }
        self.batch.extend_from_slice(&available[..end]);
        input.consume(end);
        Ok(count)
    }

    fn fits_directly(&self, state: &ReadRecordResult, consumed: usize) -> bool {
        *state == ReadRecordResult::Record
            && self.pending.is_empty()
            && consumed > 0
            && consumed <= self.bytes - self.batch.len()
    }

    // True means a complete record fit directly in this frame. Only
    // fragmented and lookahead records need the second buffer.
    fn read_record_checked(
        &mut self,
        input: &mut impl BufRead,
        is_closed: &impl Fn() -> bool,
    ) -> Result<bool> {
        while !is_closed() {
            let available = input.fill_buf().map_err(|error| failure("read", error))?;
            if self.pending.is_empty() {
                let blank = available
                    .iter()
                    .take_while(|byte| matches!(byte, b'\r' | b'\n'))
                    .count();
                if blank > 0 {
                    input.consume(blank);
                    continue;
                }
            }
            self.eof = available.is_empty();
            let (state, consumed, _, _) =
                self.records
                    .read_record(available, &mut self.scratch, &mut self.ends);
            if consumed > self.bytes - self.pending.len() {
                return Err(failure("read", "CSV record exceeds max_batch_bytes"));
            }
            if self.fits_directly(&state, consumed) {
                self.batch.extend_from_slice(&available[..consumed]);
                input.consume(consumed);
                return Ok(true);
            }
            self.pending.extend_from_slice(&available[..consumed]);
            input.consume(consumed);
            if matches!(state, ReadRecordResult::End | ReadRecordResult::Record) {
                return Ok(false);
            }
        }
        Ok(false)
    }
}

fn scan_unquoted_lines(buf: &[u8], max_rows: usize) -> (usize, usize, bool) {
    let mut pos = 0usize;
    let mut last_nl = 0usize;
    let mut rows = 0usize;
    let mut line_has_content = false;
    while pos < buf.len() && rows < max_rows {
        let b = buf[pos];
        if b == b'"' {
            return (last_nl, rows, true);
        }
        if b == b'\n' {
            if !line_has_content {
                break;
            }
            rows += 1;
            last_nl = pos + 1;
            line_has_content = false;
        } else if b != b'\r' {
            line_has_content = true;
        }
        pos += 1;
    }
    (last_nl, rows, false)
}

fn forward_csv_receivers(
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

fn join_csv_workers(
    wave: &[(PathBuf, FileStamp)],
    handles: Vec<std::thread::ScopedJoinHandle<'_, Result<()>>>,
    forward: datafusion::common::Result<()>,
) -> datafusion::common::Result<()> {
    let mut first_err = forward.err();
    for ((path, _), handle) in wave.iter().zip(handles) {
        let worker_res = handle
            .join()
            .map_err(|_| DataFusionError::Execution("CSV prefetch worker panicked".into()))?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Int64Array;
    use datafusion::prelude::{SessionConfig, SessionContext};
    use tempfile::TempDir;

    #[test]
    fn scan_unquoted_lines_stops_on_quotes_and_blank_lines() {
        let (end, rows, quoted) = scan_unquoted_lines(b"1,a\n2,b\n\n3,c\n", 10);
        assert_eq!((end, rows, quoted), (8, 2, false));
        let (q_end, q_rows, saw_q) = scan_unquoted_lines(b"1,a\n2,\"x,y\"\n", 10);
        assert_eq!((q_end, q_rows, saw_q), (4, 1, true));
    }

    #[tokio::test]
    async fn parallel_csv_multi_file_preserves_exact_order_and_handles_quotes() {
        let dir = TempDir::new().unwrap();
        std::fs::write(dir.path().join("01.csv"), "id,label\n1,a\n2,b\n").unwrap();
        std::fs::write(dir.path().join("02.csv"), "id,label\n3,\"c,1\"\n4,d\n").unwrap();
        std::fs::write(dir.path().join("03.csv"), "id,label\n5,e\n\n6,f\n").unwrap();
        let binding: ProjectSourceBinding = serde_json::from_value(serde_json::json!({
            "binding": "input",
            "connector": {"provider": "calc-flow-connectors", "name": "file", "version": "2.0.0"},
            "format": {"name": "csv", "version": "1"},
            "options": {"path": dir.path(), "max_batch_rows": 16, "max_batch_bytes": 65_536},
            "schema": [
                {"name": "id", "data_type": "int64", "nullable": false},
                {"name": "label", "data_type": "string", "nullable": false}
            ]
        }))
        .unwrap();
        let opened = open(&binding).await.unwrap();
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
