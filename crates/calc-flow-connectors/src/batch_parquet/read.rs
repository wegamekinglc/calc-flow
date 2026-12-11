use std::collections::BTreeSet;
use std::fs::{File, Metadata};
use std::io::{BufReader, Read, Take};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use arrow::datatypes::{DataType, SchemaRef};
use arrow::record_batch::RecordBatch;
use async_trait::async_trait;
use bytes::Bytes;
use calc_flow::{
    ConnectorDescriptor, ConnectorKind, FiniteSourceFactory, OpenedFiniteSource,
    ProjectSourceBinding, Result, SecretResolver,
};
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

use super::{
    DEFAULT_BATCH_BYTES, DEFAULT_BATCH_ROWS, MAX_BYTE_LIMIT, MAX_ROW_LIMIT, bounded_option,
    failure, invalid, parquet_path,
};
use crate::arrow_schema::schema_from_spec;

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

pub(crate) struct ParquetSourceFactory(ConnectorDescriptor);

impl ParquetSourceFactory {
    pub(crate) fn new() -> Self {
        Self(super::descriptor(
            ConnectorKind::Source,
            &[
                ("path", "string"),
                ("max_batch_rows", "u64"),
                ("max_batch_bytes", "u64"),
            ],
        ))
    }
}

#[async_trait]
impl FiniteSourceFactory for ParquetSourceFactory {
    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.0
    }

    fn validate(&self, binding: &ProjectSourceBinding) -> Result<()> {
        SourceOptions::parse(binding).map(drop)
    }

    async fn open(
        &self,
        binding: &ProjectSourceBinding,
        _secrets: &dyn SecretResolver,
    ) -> Result<OpenedFiniteSource> {
        let options = SourceOptions::parse(binding)?;
        let (table, snapshot) = tokio::task::spawn_blocking(move || ParquetTable::open(options))
            .await
            .map_err(|error| failure("open", error))??;
        Ok(OpenedFiniteSource {
            provider: Arc::new(table),
            snapshot: Some(snapshot),
        })
    }
}

#[derive(Debug, Eq, PartialEq)]
struct FileStamp {
    bytes: u64,
    modified: SystemTime,
    #[cfg(unix)]
    device: u64,
    #[cfg(unix)]
    inode: u64,
    #[cfg(unix)]
    changed: (i64, i64),
}

impl FileStamp {
    fn from_metadata(metadata: &Metadata) -> std::io::Result<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        if !metadata.is_file() {
            return Err(std::io::Error::other("expected a regular Parquet file"));
        }
        Ok(Self {
            bytes: metadata.len(),
            modified: metadata.modified()?,
            #[cfg(unix)]
            device: metadata.dev(),
            #[cfg(unix)]
            inode: metadata.ino(),
            #[cfg(unix)]
            changed: (metadata.ctime(), metadata.ctime_nsec()),
        })
    }

    fn at(path: &Path) -> std::io::Result<Self> {
        Self::from_metadata(&std::fs::symlink_metadata(path)?)
    }
}

fn snapshot_paths(path: &Path) -> std::io::Result<(PathBuf, Vec<PathBuf>)> {
    let metadata = std::fs::symlink_metadata(path)?;
    let root = std::fs::canonicalize(path)?;
    if metadata.is_file() {
        return Ok((root.clone(), vec![root]));
    }
    if !metadata.is_dir() {
        return Err(std::io::Error::other(
            "input must be a regular file or directory",
        ));
    }
    let files = directory_files(&root)?;
    Ok((root, files))
}

fn directory_files(root: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(root)? {
        let entry = entry?;
        let file = entry.path();
        if !entry.file_type()?.is_file() {
            return Err(std::io::Error::other(
                "input directory entries must be regular files",
            ));
        }
        if !file
            .extension()
            .is_some_and(|suffix| suffix.eq_ignore_ascii_case("parquet"))
        {
            return Err(std::io::Error::other(
                "input directory contains a non-Parquet file",
            ));
        }
        files.push(file);
        if files.len() > 4096 {
            return Err(std::io::Error::other(
                "input directory exceeds the 4096 file limit",
            ));
        }
    }
    files.sort();
    Ok(files)
}

pub(super) fn source_identity(binding: &ProjectSourceBinding) -> Result<(PathBuf, String)> {
    let options = SourceOptions::parse(binding)?;
    let (root, paths) = snapshot_paths(&options.path).map_err(|error| failure("open", error))?;
    let stamps = paths
        .iter()
        .map(|path| FileStamp::at(path).map_err(|error| failure("open", error)))
        .collect::<Result<Vec<_>>>()?;
    let identity = snapshot_identity(&root, paths.iter().zip(&stamps));
    Ok((root, identity))
}

fn snapshot_identity<'a>(
    root: &Path,
    files: impl IntoIterator<Item = (&'a PathBuf, &'a FileStamp)>,
) -> String {
    use sha2::{Digest, Sha256};
    let mut digest = Sha256::new();
    let mut hash = |value: &[u8]| {
        digest.update((value.len() as u64).to_le_bytes());
        digest.update(value);
    };
    hash(b"calc-flow/batch-parquet/input-snapshot/v1");
    hash(root.as_os_str().as_encoded_bytes());
    for (file, stamp) in files {
        hash(file.as_os_str().as_encoded_bytes());
        hash(&stamp.bytes.to_le_bytes());
        let (sign, time) = match stamp.modified.duration_since(UNIX_EPOCH) {
            Ok(time) => (1, time),
            Err(error) => (0, error.duration()),
        };
        hash(&[sign]);
        hash(&time.as_secs().to_le_bytes());
        hash(&time.subsec_nanos().to_le_bytes());
        #[cfg(unix)]
        for value in [
            stamp.device.to_le_bytes(),
            stamp.inode.to_le_bytes(),
            stamp.changed.0.to_le_bytes(),
            stamp.changed.1.to_le_bytes(),
        ] {
            hash(&value);
        }
    }
    format!("{:x}", digest.finalize())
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

fn open_unchanged(path: &Path, stamp: &FileStamp) -> std::io::Result<File> {
    let file = File::open(path)?;
    if &FileStamp::from_metadata(&file.metadata()?)? != stamp || &FileStamp::at(path)? != stamp {
        return Err(std::io::Error::other(
            "Parquet input changed during the run",
        ));
    }
    Ok(file)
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
        let (root, paths) =
            snapshot_paths(&options.path).map_err(|error| failure("open", error))?;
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
        let identity = snapshot_identity(&root, files.iter().map(|file| (&file.path, &file.stamp)));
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

impl PartitionStream for ParquetPartition {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _context: Arc<TaskContext>) -> SendableRecordBatchStream {
        let mut builder = RecordBatchReceiverStreamBuilder::new(Arc::clone(&self.schema), 1);
        let sender = builder.tx();
        let scan = self.clone();
        builder.spawn_blocking(move || {
            scan.read(&sender)
                .map_err(|error| DataFusionError::External(Box::new(error)))
        });
        builder.build()
    }
}

impl ParquetPartition {
    fn read(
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

    fn read_file(
        &self,
        file: &FrozenFile,
        sender: &tokio::sync::mpsc::Sender<datafusion::common::Result<RecordBatch>>,
    ) -> Result<()> {
        let batches = self.open_file(file)?;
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

    fn open_file(
        &self,
        file: &FrozenFile,
    ) -> Result<parquet::arrow::arrow_reader::ParquetRecordBatchReader> {
        let input =
            open_unchanged(&file.path, &file.stamp).map_err(|error| failure("read", error))?;
        let metadata = file.metadata.metadata();
        let row_groups = metadata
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
            .collect::<Result<Vec<_>>>()?;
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
