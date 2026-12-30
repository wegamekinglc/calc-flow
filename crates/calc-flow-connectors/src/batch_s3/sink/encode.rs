use std::io::{self, Write};

use arrow::{datatypes::SchemaRef, record_batch::RecordBatch};
use bytes::Bytes;
use calc_flow::{Batch, Result};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

use super::{super::failure, Config};

pub(super) struct Input {
    batches: Vec<RecordBatch>,
    rows: usize,
}

impl Input {
    pub(super) fn from_batch(batch: &Batch, config: &Config) -> Result<Option<Self>> {
        let table = batch.table_payload()?;
        if batch.num_rows() == 0 {
            return Ok(None);
        }
        let bytes = table
            .batches()
            .iter()
            .map(RecordBatch::get_array_memory_size)
            .fold(0, usize::saturating_add);
        if bytes > config.max_part_bytes || batch.num_rows() > config.max_part_rows {
            return Err(failure(
                "write",
                "Arrow batch exceeds the S3 Parquet part budget",
            ));
        }
        Ok(Some(Self {
            batches: table.batches().to_vec(),
            rows: batch.num_rows(),
        }))
    }

    pub(super) fn schema(&self) -> SchemaRef {
        self.batches[0].schema()
    }

    pub(super) fn encode(self, limit: usize) -> Result<(Bytes, usize)> {
        let properties = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build();
        let mut writer = ArrowWriter::try_new(
            Writer {
                limit,
                bytes: Vec::new(),
            },
            self.batches[0].schema(),
            Some(properties),
        )
        .map_err(|error| map_encode(&error))?;
        for batch in &self.batches {
            writer.write(batch).map_err(|error| map_encode(&error))?;
        }
        let bytes = writer
            .into_inner()
            .map_err(|error| map_encode(&error))?
            .bytes;
        Ok((Bytes::from(bytes), self.rows))
    }
}

struct Writer {
    limit: usize,
    bytes: Vec<u8>,
}

impl Write for Writer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > self.limit - self.bytes.len() {
            return Err(io::Error::other(
                "encoded Parquet part exceeds max_part_bytes",
            ));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn map_encode(error: &parquet::errors::ParquetError) -> calc_flow::CalcFlowError {
    failure("write", error.to_string())
}

pub(super) fn verify_metadata(bytes: Bytes, rows: usize) -> Result<SchemaRef> {
    let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(bytes)
        .map_err(|_| failure("recover", "invalid Parquet footer in manifested S3 part"))?;
    if usize::try_from(reader.metadata().file_metadata().num_rows()).ok() != Some(rows) {
        return Err(failure(
            "recover",
            "Parquet row count differs from the manifested S3 part",
        ));
    }
    Ok(reader.schema().clone())
}
