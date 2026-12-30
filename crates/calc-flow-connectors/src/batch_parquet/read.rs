use std::collections::BTreeSet;
use std::fs::File;
use std::io::{BufReader, Read, Take};
use std::path::PathBuf;
use std::sync::Arc;

use arrow::datatypes::{DataType, SchemaRef};
use arrow::record_batch::RecordBatch;
use async_trait::async_trait;
use bytes::Bytes;
use calc_flow::{OpenedFiniteSource, ProjectSourceBinding, Result};
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::{DataFusionError, ScalarValue};
use datafusion::execution::TaskContext;
use datafusion::logical_expr::expr::BinaryExpr;
use datafusion::logical_expr::{Expr, Operator, TableProviderFilterPushDown, TableType};
use datafusion::physical_plan::stream::RecordBatchReceiverStreamBuilder;
use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
use datafusion::physical_plan::{ExecutionPlan, SendableRecordBatchStream};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder,
};
use parquet::errors::{ParquetError, Result as ParquetResult};
use parquet::file::metadata::RowGroupMetaData;
use parquet::file::reader::{ChunkReader, Length};
use parquet::file::statistics::Statistics;

use super::parquet_path;
use crate::arrow_schema::schema_from_spec;
use crate::batch_file::{
    DEFAULT_BATCH_BYTES, DEFAULT_BATCH_ROWS, FileFormat, FileStamp, MAX_BYTE_LIMIT, MAX_ROW_LIMIT,
    bounded_option, failure, invalid, open_unchanged, snapshot_identity, snapshot_paths,
};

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
        let path = parquet_path(
            binding.format.as_ref(),
            options,
            &["path", "max_batch_rows", "max_batch_bytes"],
        )?;
        if binding.schema.is_empty() {
            return Err(invalid(
                "schema",
                "finite Parquet requires a declared input schema",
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
        Ok(Self {
            path,
            schema: schema_from_spec(&binding.schema)?,
            batch_rows: bounded_option(
                options,
                "max_batch_rows",
                DEFAULT_BATCH_ROWS,
                MAX_ROW_LIMIT,
            )?,
            batch_bytes: bounded_option(
                options,
                "max_batch_bytes",
                DEFAULT_BATCH_BYTES,
                MAX_BYTE_LIMIT,
            )?,
        })
    }
}

pub(crate) fn validate(binding: &ProjectSourceBinding) -> Result<()> {
    SourceOptions::parse(binding).map(drop)
}

pub(crate) async fn open(binding: &ProjectSourceBinding) -> Result<OpenedFiniteSource> {
    let options = SourceOptions::parse(binding)?;
    let (table, snapshot) = tokio::task::spawn_blocking(move || ParquetTable::open(options))
        .await
        .map_err(|error| failure("open", error))??;
    Ok(OpenedFiniteSource {
        provider: Arc::new(table),
        snapshot: Some(snapshot),
    })
}

#[derive(Debug)]
struct FrozenFile {
    path: PathBuf,
    stamp: FileStamp,
    metadata: ArrowReaderMetadata,
}

impl FrozenFile {
    fn open(path: PathBuf, schema: &SchemaRef, byte_limit: usize) -> Result<Self> {
        let stamp = FileStamp::at(&path).map_err(|error| failure("open", error))?;
        let file = open_unchanged(&path, &stamp).map_err(|error| failure("open", error))?;
        let reader = BoundedReader {
            file,
            length: stamp.bytes,
            byte_limit,
        };
        let metadata = ArrowReaderMetadata::load(&reader, ArrowReaderOptions::default())
            .map_err(|error| failure("open", error))?;
        // Project declarations define the returned field identity and nullability.
        // File-level Parquet metadata does not change the declared Arrow schema.
        let same_fields =
            metadata
                .schema()
                .fields()
                .iter()
                .zip(schema.fields())
                .all(|(found, expected)| {
                    found.name() == expected.name()
                        && found.data_type() == expected.data_type()
                        && found.is_nullable() == expected.is_nullable()
                });
        if metadata.schema().fields().len() != schema.fields().len() || !same_fields {
            return Err(failure(
                "open",
                format!(
                    "{}: stored schema differs from the declaration",
                    path.display()
                ),
            ));
        }
        Ok(Self {
            path,
            stamp,
            metadata,
        })
    }
}

pub(super) struct BoundedReader {
    file: File,
    length: u64,
    byte_limit: usize,
}

impl BoundedReader {
    pub(super) fn new(file: File, length: u64, byte_limit: usize) -> Self {
        Self {
            file,
            length,
            byte_limit,
        }
    }
}

impl Length for BoundedReader {
    fn len(&self) -> u64 {
        self.length
    }
}

impl ChunkReader for BoundedReader {
    type T = Take<BufReader<File>>;

    fn get_read(&self, start: u64) -> ParquetResult<Self::T> {
        Ok(self.file.get_read(start)?.take(self.byte_limit as u64))
    }

    fn get_bytes(&self, start: u64, length: usize) -> ParquetResult<Bytes> {
        if length > self.byte_limit {
            return Err(ParquetError::General(format!(
                "Parquet read of {length} bytes exceeds the {} byte limit",
                self.byte_limit
            )));
        }
        self.file.get_bytes(start, length)
    }
}

#[derive(Debug)]
struct ParquetTable {
    files: Arc<[FrozenFile]>,
    options: SourceOptions,
}

impl ParquetTable {
    fn open(options: SourceOptions) -> Result<(Self, String)> {
        let (root, paths) = snapshot_paths(&options.path, FileFormat::Parquet)
            .map_err(|error| failure("open", error))?;
        let mut files = Vec::with_capacity(paths.len());
        let mut metadata_bytes = 0usize;
        for path in paths {
            let file = FrozenFile::open(path, &options.schema, options.batch_bytes)?;
            metadata_bytes = metadata_bytes.saturating_add(file.metadata.metadata().memory_size());
            if metadata_bytes > options.batch_bytes {
                return Err(failure(
                    "open",
                    "Parquet snapshot metadata exceeds max_batch_bytes",
                ));
            }
            files.push(file);
        }
        let identity = snapshot_identity(
            &root,
            FileFormat::Parquet.domain(),
            files.iter().map(|file| (&file.path, &file.stamp)),
        );
        Ok((
            Self {
                files: files.into(),
                options,
            },
            identity,
        ))
    }
}

#[async_trait]
impl TableProvider for ParquetTable {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.options.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> datafusion::common::Result<Vec<TableProviderFilterPushDown>> {
        Ok(filters
            .iter()
            .map(|filter| {
                if Predicate::parse(filter, &self.options.schema).is_some() {
                    TableProviderFilterPushDown::Inexact
                } else {
                    TableProviderFilterPushDown::Unsupported
                }
            })
            .collect())
    }

    async fn scan(
        &self,
        _state: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        _limit: Option<usize>,
    ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
        let projection = projection.map_or_else(
            || (0..self.options.schema.fields().len()).collect::<Vec<_>>(),
            <[usize]>::to_vec,
        );
        let predicates = filters
            .iter()
            .filter_map(|filter| Predicate::parse(filter, &self.options.schema))
            .collect::<Vec<_>>();
        let output_schema = Arc::new(self.options.schema.project(&projection)?);
        let mut columns = projection.clone();
        columns.sort_unstable();
        columns.dedup();
        let remap = projection
            .iter()
            .map(|index| {
                columns
                    .binary_search(index)
                    .expect("projection contains index")
            })
            .collect::<Vec<_>>();
        let producer = ParquetPartition {
            schema: Arc::clone(&output_schema),
            files: Arc::clone(&self.files),
            batch_rows: self.options.batch_rows,
            batch_bytes: self.options.batch_bytes,
            columns,
            remap,
            predicates,
        };
        Ok(Arc::new(StreamingTableExec::try_new(
            output_schema,
            vec![Arc::new(producer)],
            None,
            [],
            false,
            None,
        )?))
    }
}

#[derive(Clone, Copy, Debug)]
struct Predicate {
    column: usize,
    operator: Operator,
    value: i64,
}

impl Predicate {
    fn parse(expression: &Expr, schema: &SchemaRef) -> Option<Self> {
        let Expr::BinaryExpr(BinaryExpr { left, op, right }) = expression else {
            return None;
        };
        let (column, op, value) = match (left.as_ref(), right.as_ref()) {
            (Expr::Column(column), Expr::Literal(ScalarValue::Int64(Some(value)), _)) => {
                (column, *op, *value)
            }
            (Expr::Literal(ScalarValue::Int64(Some(value)), _), Expr::Column(column)) => {
                (column, op.swap()?, *value)
            }
            _ => return None,
        };
        if !matches!(
            op,
            Operator::Eq | Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq
        ) {
            return None;
        }
        let column = schema.index_of(&column.name).ok()?;
        (schema.field(column).data_type() == &DataType::Int64).then_some(Self {
            column,
            operator: op,
            value,
        })
    }

    fn excludes(self, row_group: &RowGroupMetaData) -> bool {
        // Only the flat signed Int64 mapping is admitted. Logical conversions
        // and truncated statistics cannot prove a row group irrelevant.
        let Some((min, max)) = exact_bounds(row_group, self.column) else {
            return false;
        };
        match self.operator {
            Operator::Eq => self.value < min || self.value > max,
            Operator::Gt => self.value >= max,
            Operator::GtEq => self.value > max,
            Operator::Lt => self.value <= min,
            Operator::LtEq => self.value < min,
            _ => false,
        }
    }
}

fn exact_bounds(row_group: &RowGroupMetaData, column: usize) -> Option<(i64, i64)> {
    let Statistics::Int64(stats) = row_group.columns().get(column)?.statistics()? else {
        return None;
    };
    stats
        .min_opt()
        .copied()
        .zip(stats.max_opt().copied())
        .filter(|(min, max)| stats.min_is_exact() && stats.max_is_exact() && min <= max)
}

#[derive(Clone, Debug)]
struct ParquetPartition {
    schema: SchemaRef,
    files: Arc<[FrozenFile]>,
    batch_rows: usize,
    batch_bytes: usize,
    columns: Vec<usize>,
    remap: Vec<usize>,
    predicates: Vec<Predicate>,
}

const PARQUET_CHANNEL_CAPACITY: usize = 8;
const WORKER_CHANNEL_CAPACITY: usize = 2;
const MAX_PARQUET_WORKERS: usize = 8;

impl PartitionStream for ParquetPartition {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, context: Arc<TaskContext>) -> SendableRecordBatchStream {
        let workers = context
            .session_config()
            .target_partitions()
            .clamp(1, MAX_PARQUET_WORKERS);
        let mut builder = RecordBatchReceiverStreamBuilder::new(
            Arc::clone(&self.schema),
            PARQUET_CHANNEL_CAPACITY,
        );
        let sender = builder.tx();
        let scan = self.clone();
        builder.spawn_blocking(move || {
            scan.read(&sender, workers)
                .map_err(|error| DataFusionError::External(Box::new(error)))
        });
        builder.build()
    }
}

impl ParquetPartition {
    fn read(
        &self,
        sender: &tokio::sync::mpsc::Sender<datafusion::common::Result<RecordBatch>>,
        workers: usize,
    ) -> Result<()> {
        if workers <= 1 {
            return self.read_serial(sender);
        }
        if self.files.len() == 1 {
            return self.read_single_file_parallel_ordered(&self.files[0], sender, workers);
        }
        if self.files.is_empty() {
            return Ok(());
        }
        self.read_parallel_ordered(sender, workers)
    }

    fn read_single_file_parallel_ordered(
        &self,
        file: &FrozenFile,
        sender: &tokio::sync::mpsc::Sender<datafusion::common::Result<RecordBatch>>,
        workers: usize,
    ) -> Result<()> {
        let row_groups = self.select_row_groups(file)?;
        if row_groups.len() < 2 {
            return self.read_file_with_groups(file, row_groups, sender);
        }
        for wave in row_groups.chunks(workers) {
            if sender.is_closed() {
                return Ok(());
            }
            self.read_row_group_wave(file, wave, sender)?;
        }
        if FileStamp::at(&file.path).map_err(|error| failure("read", error))? != file.stamp {
            return Err(failure("read", "Parquet input changed during the run"));
        }
        Ok(())
    }

    fn read_row_group_wave(
        &self,
        file: &FrozenFile,
        wave: &[usize],
        sender: &tokio::sync::mpsc::Sender<datafusion::common::Result<RecordBatch>>,
    ) -> Result<()> {
        std::thread::scope(|scope| {
            let mut receivers = Vec::with_capacity(wave.len());
            let mut handles = Vec::with_capacity(wave.len());
            for &rg_index in wave {
                let (tx, rx) =
                    std::sync::mpsc::sync_channel::<Result<RecordBatch>>(WORKER_CHANNEL_CAPACITY);
                receivers.push(rx);
                handles.push(scope.spawn(move || self.read_row_group_into(file, rg_index, &tx)));
            }
            let forward = forward_ordered_receivers(receivers, sender);
            join_file_workers(handles, forward)
        })
    }

    fn read_row_group_into(
        &self,
        file: &FrozenFile,
        rg_index: usize,
        tx: &std::sync::mpsc::SyncSender<Result<RecordBatch>>,
    ) -> Result<()> {
        let batches = self.open_file_groups(file, vec![rg_index])?;
        for batch in batches {
            let batch = batch.map_err(|error| failure("read", error))?;
            let batch = self.remap_batch(&batch)?;
            if tx.send(Ok(batch)).is_err() {
                return Ok(());
            }
        }
        Ok(())
    }

    fn read_serial(
        &self,
        sender: &tokio::sync::mpsc::Sender<datafusion::common::Result<RecordBatch>>,
    ) -> Result<()> {
        for file in &*self.files {
            if sender.is_closed() {
                return Ok(());
            }
            self.read_file(file, sender)?;
        }
        Ok(())
    }

    fn read_parallel_ordered(
        &self,
        sender: &tokio::sync::mpsc::Sender<datafusion::common::Result<RecordBatch>>,
        workers: usize,
    ) -> Result<()> {
        for wave in self.files.chunks(workers) {
            if sender.is_closed() {
                return Ok(());
            }
            self.read_file_wave(wave, sender)?;
        }
        Ok(())
    }

    fn read_file_wave(
        &self,
        wave: &[FrozenFile],
        sender: &tokio::sync::mpsc::Sender<datafusion::common::Result<RecordBatch>>,
    ) -> Result<()> {
        std::thread::scope(|scope| {
            let mut receivers = Vec::with_capacity(wave.len());
            let mut handles = Vec::with_capacity(wave.len());
            for file in wave {
                let (tx, rx) =
                    std::sync::mpsc::sync_channel::<Result<RecordBatch>>(WORKER_CHANNEL_CAPACITY);
                receivers.push(rx);
                handles.push(scope.spawn(move || self.read_file_into(file, &tx)));
            }
            let forward = forward_ordered_receivers(receivers, sender);
            join_file_workers(handles, forward)
        })
    }

    fn read_file_into(
        &self,
        file: &FrozenFile,
        tx: &std::sync::mpsc::SyncSender<Result<RecordBatch>>,
    ) -> Result<()> {
        let batches = self.open_file(file)?;
        for batch in batches {
            let batch = batch.map_err(|error| failure("read", error))?;
            let batch = self.remap_batch(&batch)?;
            if tx.send(Ok(batch)).is_err() {
                return Ok(());
            }
        }
        if FileStamp::at(&file.path).map_err(|error| failure("read", error))? != file.stamp {
            return Err(failure("read", "Parquet input changed during the run"));
        }
        Ok(())
    }

    fn read_file(
        &self,
        file: &FrozenFile,
        sender: &tokio::sync::mpsc::Sender<datafusion::common::Result<RecordBatch>>,
    ) -> Result<()> {
        let row_groups = self.select_row_groups(file)?;
        self.read_file_with_groups(file, row_groups, sender)
    }

    fn read_file_with_groups(
        &self,
        file: &FrozenFile,
        row_groups: Vec<usize>,
        sender: &tokio::sync::mpsc::Sender<datafusion::common::Result<RecordBatch>>,
    ) -> Result<()> {
        let batches = self.open_file_groups(file, row_groups)?;
        for batch in batches {
            let batch = batch.map_err(|error| failure("read", error))?;
            let batch = self.remap_batch(&batch)?;
            if sender.blocking_send(Ok(batch)).is_err() {
                return Ok(());
            }
        }
        if FileStamp::at(&file.path).map_err(|error| failure("read", error))? != file.stamp {
            return Err(failure("read", "Parquet input changed during the run"));
        }
        Ok(())
    }

    fn select_row_groups(&self, file: &FrozenFile) -> Result<Vec<usize>> {
        let metadata = file.metadata.metadata();
        metadata
            .row_groups()
            .iter()
            .enumerate()
            .filter(|(_, group)| {
                !self
                    .predicates
                    .iter()
                    .any(|predicate| predicate.excludes(group))
            })
            .map(|(index, group)| self.check_group(index, group))
            .collect()
    }

    fn open_file(
        &self,
        file: &FrozenFile,
    ) -> Result<parquet::arrow::arrow_reader::ParquetRecordBatchReader> {
        let row_groups = self.select_row_groups(file)?;
        self.open_file_groups(file, row_groups)
    }

    fn open_file_groups(
        &self,
        file: &FrozenFile,
        row_groups: Vec<usize>,
    ) -> Result<parquet::arrow::arrow_reader::ParquetRecordBatchReader> {
        let input =
            open_unchanged(&file.path, &file.stamp).map_err(|error| failure("read", error))?;
        let reader = BoundedReader {
            file: input,
            length: file.stamp.bytes,
            byte_limit: self.batch_bytes,
        };
        let projection =
            ProjectionMask::roots(file.metadata.parquet_schema(), self.columns.iter().copied());
        ParquetRecordBatchReaderBuilder::new_with_metadata(reader, file.metadata.clone())
            .with_batch_size(self.batch_rows)
            .with_projection(projection)
            .with_row_groups(row_groups)
            .build()
            .map_err(|error| failure("read", error))
    }

    fn remap_batch(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        if batch.get_array_memory_size() > self.batch_bytes {
            return Err(failure(
                "read",
                "decoded Parquet batch exceeds max_batch_bytes",
            ));
        }
        let arrays = self
            .remap
            .iter()
            .map(|index| Arc::clone(batch.column(*index)))
            .collect();
        RecordBatch::try_new_with_options(
            Arc::clone(&self.schema),
            arrays,
            &arrow::record_batch::RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
        )
        .map_err(|error| failure("read", error))
    }

    fn check_group(&self, index: usize, group: &RowGroupMetaData) -> Result<usize> {
        // The codec may load complete projected column chunks. Bound both
        // the encoded reads and the total uncompressed size of a row group.
        let bytes = self
            .columns
            .iter()
            .map(|column| group.column(*column).uncompressed_size())
            .map(|bytes| usize::try_from(bytes).unwrap_or(usize::MAX))
            .fold(0usize, usize::saturating_add);
        if bytes > self.batch_bytes {
            return Err(failure(
                "read",
                format!("projected Parquet row group {index} exceeds max_batch_bytes"),
            ));
        }
        Ok(index)
    }
}

fn forward_ordered_receivers(
    receivers: Vec<std::sync::mpsc::Receiver<Result<RecordBatch>>>,
    sender: &tokio::sync::mpsc::Sender<datafusion::common::Result<RecordBatch>>,
) -> Result<()> {
    for rx in receivers {
        for item in rx {
            let batch = item?;
            if sender.blocking_send(Ok(batch)).is_err() {
                return Ok(());
            }
        }
    }
    Ok(())
}

fn join_file_workers(
    handles: Vec<std::thread::ScopedJoinHandle<'_, Result<()>>>,
    forward: Result<()>,
) -> Result<()> {
    let mut first_err = forward.err();
    for handle in handles {
        let worker_res = handle
            .join()
            .map_err(|_| failure("read", "Parquet prefetch worker panicked"))?;
        if first_err.is_none() {
            first_err = worker_res.err();
        }
    }
    match first_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use arrow::array::Int64Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion::prelude::{SessionConfig, SessionContext};
    use parquet::arrow::ArrowWriter;
    use tempfile::TempDir;

    fn write_id_parquet(path: &Path, ids: &[i64]) {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(ids.to_vec()))],
        )
        .unwrap();
        let file = File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    #[tokio::test]
    async fn parallel_parquet_multi_file_preserves_exact_order() {
        let dir = TempDir::new().unwrap();
        write_id_parquet(&dir.path().join("01.parquet"), &[1, 2]);
        write_id_parquet(&dir.path().join("02.parquet"), &[3, 4]);
        write_id_parquet(&dir.path().join("03.parquet"), &[5, 6]);
        let binding: ProjectSourceBinding = serde_json::from_value(serde_json::json!({
            "binding": "input",
            "connector": {"provider": "calc-flow-connectors", "name": "file", "version": "2.0.0"},
            "format": {"name": "parquet", "version": "1"},
            "options": {"path": dir.path(), "max_batch_rows": 16, "max_batch_bytes": 65_536},
            "schema": [{"name": "id", "data_type": "int64", "nullable": false}]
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

    #[tokio::test]
    async fn p9_s34_single_file_multi_row_group_parallel_preserves_exact_order() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("multi_rg.parquet");
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let file = File::create(&path).unwrap();
        let props = parquet::file::properties::WriterProperties::builder()
            .set_max_row_group_row_count(Some(4))
            .build();
        let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(props)).unwrap();
        for start in (0..24_i64).step_by(4) {
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int64Array::from(
                    (start..start + 4).collect::<Vec<_>>(),
                ))],
            )
            .unwrap();
            writer.write(&batch).unwrap();
            writer.flush().unwrap();
        }
        writer.close().unwrap();

        let binding: ProjectSourceBinding = serde_json::from_value(serde_json::json!({
            "binding": "input",
            "connector": {"provider": "calc-flow-connectors", "name": "file", "version": "2.0.0"},
            "format": {"name": "parquet", "version": "1"},
            "options": {"path": path, "max_batch_rows": 16, "max_batch_bytes": 65_536},
            "schema": [{"name": "id", "data_type": "int64", "nullable": false}]
        }))
        .unwrap();
        let opened = open(&binding).await.unwrap();
        let ctx = SessionContext::new_with_config(
            SessionConfig::new()
                .with_target_partitions(4)
                .with_round_robin_repartition(false),
        );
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
        assert_eq!(ids, (0..24_i64).collect::<Vec<_>>());
    }
}
