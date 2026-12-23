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
const NDJSON_CHANNEL_CAPACITY: usize = 8;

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

    fn execute(&self, _context: Arc<TaskContext>) -> SendableRecordBatchStream {
        let mut builder = RecordBatchReceiverStreamBuilder::new(
            Arc::clone(&self.schema),
            NDJSON_CHANNEL_CAPACITY,
        );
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

impl NdjsonPartition {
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
        let mut line_number = 0;
        while !sender.is_closed() && read_line(input, &mut self.line, self.batch_bytes)? {
            line_number += 1;
            if !self.process_line(line_number, sender)? {
                break;
            }
        }
        self.flush(sender).map(drop)
    }

    fn process_line(&mut self, line_number: usize, sender: &BatchSender) -> Result<bool> {
        if blank_line(&self.line) {
            return Ok(true);
        }
        if self.batch_full() && !self.flush(sender)? {
            return Ok(false);
        }
        self.push_line(line_number, sender)
    }

    fn batch_full(&self) -> bool {
        self.rows == self.batch_rows || self.line.len() > self.batch_bytes - self.bytes
    }

    fn push_line(&mut self, line_number: usize, sender: &BatchSender) -> Result<bool> {
        if let Some(fast) = &mut self.fast {
            if fast.push_single_object(&self.line) {
                self.rows += 1;
                self.bytes += self.line.len();
                return Ok(true);
            }
            return self.push_line_fallback(line_number, sender);
        }
        self.push_line_arrow(line_number)?;
        Ok(true)
    }

    fn push_line_fallback(&mut self, line_number: usize, sender: &BatchSender) -> Result<bool> {
        if !self.flush_or_reset_fast(sender)? {
            return Ok(false);
        }
        self.ensure_arrow_decoder()?;
        self.push_line_arrow(line_number)?;
        self.flush_arrow(sender)
    }

    fn flush_or_reset_fast(&mut self, sender: &BatchSender) -> Result<bool> {
        if self.rows > 0 {
            return self.flush(sender);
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

    fn flush(&mut self, sender: &BatchSender) -> Result<bool> {
        if sender.is_closed() {
            return Ok(false);
        }
        if let Some(fast) = &mut self.fast {
            let batch = fast.flush();
            self.rows = 0;
            self.bytes = 0;
            return self.emit_batch(batch, sender);
        }
        self.flush_arrow(sender)
    }

    fn flush_arrow(&mut self, sender: &BatchSender) -> Result<bool> {
        if sender.is_closed() {
            return Ok(false);
        }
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
        self.emit_batch(batch, sender)
    }

    fn emit_batch(&self, batch: Option<RecordBatch>, sender: &BatchSender) -> Result<bool> {
        match batch {
            Some(batch) if batch.get_array_memory_size() > self.batch_bytes => Err(failure(
                "read",
                "decoded NDJSON batch exceeds max_batch_bytes",
            )),
            Some(batch) => Ok(sender.blocking_send(Ok(batch)).is_ok()),
            None => Ok(true),
        }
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
}
