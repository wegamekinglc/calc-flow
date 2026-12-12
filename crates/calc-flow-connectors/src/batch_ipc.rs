//! Bounded local Arrow IPC file scans for finite batch projects.

mod framing;

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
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

pub(crate) const IDENTITY: &str = "arrow_ipc";

type BatchSender = Sender<datafusion::common::Result<RecordBatch>>;

#[derive(Debug)]
struct SourceOptions {
    path: PathBuf,
    schema: SchemaRef,
    max_rows: usize,
    max_bytes: usize,
}

impl SourceOptions {
    fn parse(binding: &ProjectSourceBinding) -> Result<Self> {
        let options = &binding.options;
        check_options(options, &["path", "max_batch_rows", "max_batch_bytes"])?;
        if binding.schema.is_empty() {
            return Err(invalid(
                "schema",
                "finite Arrow IPC requires a declared input schema",
            ));
        }
        Ok(Self {
            path: binding_path(options)?,
            schema: schema_from_spec(&binding.schema)?,
            max_rows: bounded_option(options, "max_batch_rows", DEFAULT_BATCH_ROWS, MAX_ROW_LIMIT)?,
            max_bytes: bounded_option(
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
    tokio::task::spawn_blocking(move || open_snapshot(options))
        .await
        .map_err(|error| failure("open", error))?
}

fn open_snapshot(options: SourceOptions) -> Result<OpenedFiniteSource> {
    let format = FileFormat::ArrowIpc;
    let (root, paths) =
        snapshot_paths(&options.path, format).map_err(|error| failure("open", error))?;
    let files = paths
        .into_iter()
        .map(|path| FileStamp::at(&path).map(|stamp| (path, stamp)))
        .collect::<std::io::Result<Vec<_>>>()
        .map_err(|error| failure("open", error))?;
    let snapshot = snapshot_identity(
        &root,
        format.domain(),
        files.iter().map(|(path, stamp)| (path, stamp)),
    );
    Ok(OpenedFiniteSource {
        provider: Arc::new(IpcTable {
            options: Arc::new(options),
            files: files.into(),
        }),
        snapshot: Some(snapshot),
    })
}

#[derive(Debug)]
struct IpcTable {
    options: Arc<SourceOptions>,
    files: Arc<[(PathBuf, FileStamp)]>,
}

#[async_trait]
impl TableProvider for IpcTable {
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
            .map(|indices| self.options.schema.project(indices).map(Arc::new))
            .transpose()?
            .unwrap_or_else(|| self.schema());
        let partition = IpcPartition {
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
struct IpcPartition {
    options: Arc<SourceOptions>,
    files: Arc<[(PathBuf, FileStamp)]>,
    schema: SchemaRef,
    projection: Option<Vec<usize>>,
}

impl PartitionStream for IpcPartition {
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

impl IpcPartition {
    fn read_file(&self, path: &Path, stamp: &FileStamp, sender: &BatchSender) -> Result<()> {
        let mut file = open_unchanged(path, stamp).map_err(|error| failure("read", error))?;
        self.read_batches(&mut file, stamp.bytes, sender)?;
        if !sender.is_closed()
            && &FileStamp::at(path).map_err(|error| failure("read", error))? != stamp
        {
            return Err(failure("read", "Arrow IPC input changed during the run"));
        }
        Ok(())
    }

    fn read_batches(&self, file: &mut File, bytes: u64, sender: &BatchSender) -> Result<()> {
        let blocks = framing::read_blocks(file, bytes, &self.options)?;
        for block in blocks {
            if sender.is_closed() {
                break;
            }
            let batch = block.decode(file, &self.options, self.projection.as_deref())?;
            if batch.num_rows() != 0 && sender.blocking_send(Ok(batch)).is_err() {
                break;
            }
        }
        Ok(())
    }
}
