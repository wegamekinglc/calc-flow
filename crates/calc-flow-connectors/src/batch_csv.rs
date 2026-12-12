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

const BUFFER_BYTES: usize = 8192;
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

    fn execute(&self, _context: Arc<TaskContext>) -> SendableRecordBatchStream {
        let mut builder = RecordBatchReceiverStreamBuilder::new(Arc::clone(&self.schema), 1);
        let sender = builder.tx();
        let scan = self.clone();
        builder.spawn_blocking(move || {
            for (path, stamp) in &*scan.files {
                if sender.is_closed() {
                    break;
                }
                scan.read_file(path, stamp, &sender).map_err(|error| {
                    DataFusionError::External(Box::new(error)).context(path.display().to_string())
                })?;
            }
            Ok(())
        });
        builder.build()
    }
}

impl CsvPartition {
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
    scratch: [u8; BUFFER_BYTES],
    ends: [usize; 64],
    pending: Vec<u8>,
    batch: Vec<u8>,
    rows: usize,
    bytes: usize,
    eof: bool,
}

impl CsvFrames {
    fn new(rows: usize, bytes: usize) -> Self {
        Self {
            records: Reader::new(),
            scratch: [0; BUFFER_BYTES],
            ends: [0; 64],
            pending: Vec::new(),
            batch: Vec::new(),
            rows,
            bytes,
            eof: false,
        }
    }

    fn read(&mut self, input: &mut impl BufRead, sender: &BatchSender) -> Result<bool> {
        self.batch.clear();
        for _ in 0..self.rows {
            if self.pending.is_empty() && !self.eof && self.read_record(input, sender)? {
                continue;
            }
            if self.pending.is_empty() || self.pending.len() > self.bytes - self.batch.len() {
                break;
            }
            self.batch.extend_from_slice(&self.pending);
            self.pending.clear();
        }
        Ok(self.eof && self.pending.is_empty())
    }

    fn fits_directly(&self, state: &ReadRecordResult, consumed: usize) -> bool {
        *state == ReadRecordResult::Record
            && self.pending.is_empty()
            && consumed > 0
            && consumed <= self.bytes - self.batch.len()
    }

    // True means a complete record fit directly in this frame. Only
    // fragmented and lookahead records need the second buffer.
    fn read_record(&mut self, input: &mut impl BufRead, sender: &BatchSender) -> Result<bool> {
        while !sender.is_closed() {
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
