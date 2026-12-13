mod cursor;

use std::{collections::BTreeMap, sync::Arc};

use async_trait::async_trait;
use calc_flow::{
    Batch, BatchMetadata, ConnectorDescriptor, ConnectorFactories, ConnectorKind,
    ConnectorRegistry, ConnectorSourceFactory, Cursor, JsonMap, NativeWatermarkCapability,
    ProjectSourceBinding, ReplayCapability, ReplayPositioning, Result, SecretResolver,
    SourceBoundedness, SourceCapabilities, SourceDeliveryCapability, SourceEvent, SourceSchema,
    StreamSource, TransactionSupport,
};
use futures_util::StreamExt;
use parquet::arrow::{
    arrow_reader::ArrowReaderMetadata,
    async_reader::{ParquetRecordBatchStream, ParquetRecordBatchStreamBuilder},
};

use super::{
    Projection, S3ParquetSourceFactory, failure, options::Options, range::VersionedReader,
    validate_schema,
};
use cursor::{Object, Position};

pub(crate) fn register(registry: &mut ConnectorRegistry) -> Result<()> {
    let mut descriptor = S3ParquetSourceFactory::new().0;
    descriptor.kind = ConnectorKind::Both;
    descriptor.capabilities.replay = ReplayCapability::ReplayableExact;
    descriptor.capabilities.transaction = TransactionSupport::PreCommitCommit;
    descriptor.config_schema.extend(
        super::sink::OPTIONS
            .into_iter()
            .map(|(name, kind)| (name.into(), kind.into())),
    );
    registry.register_connector(
        descriptor.clone(),
        ConnectorFactories::both(
            Arc::new(Factory(descriptor.clone())),
            Arc::new(super::sink::Factory(descriptor)),
        ),
    )
}

struct Factory(ConnectorDescriptor);

#[async_trait]
impl ConnectorSourceFactory for Factory {
    fn read_descriptor(&self) -> ConnectorDescriptor {
        let mut descriptor = self.0.clone();
        descriptor.config_schema = S3ParquetSourceFactory::new().0.config_schema;
        descriptor
    }
    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.0
    }

    fn validate_project_source(
        &self,
        binding: &ProjectSourceBinding,
        _may_coalesce: bool,
    ) -> Result<()> {
        Options::parse(binding).map(drop)
    }

    fn project_source_boundedness(
        &self,
        binding: &ProjectSourceBinding,
    ) -> Result<SourceBoundedness> {
        Options::parse(binding).map(|_| SourceBoundedness::Bounded)
    }

    async fn open(
        &self,
        _options: &JsonMap,
        _secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSource>> {
        Err(failure(
            "open",
            "S3 Parquet stream requires a project source binding with its Arrow schema",
        ))
    }

    async fn open_project_source(
        &self,
        binding: &ProjectSourceBinding,
        secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSource>> {
        let options = Options::parse(binding)?;
        let store = Arc::new(options.object.client(binding, secrets)?);
        Ok(Box::new(Source {
            options,
            store,
            binding: binding.clone(),
            active: None,
        }))
    }
}

struct Source {
    options: Options,
    store: Arc<object_store::aws::AmazonS3>,
    binding: ProjectSourceBinding,
    active: Option<Scan>,
}

#[async_trait]
impl StreamSource for Source {
    fn boundedness(&self) -> SourceBoundedness {
        SourceBoundedness::Bounded
    }

    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            replay_positioning: ReplayPositioning::ExactPauseReportAndSeek,
            delivery: SourceDeliveryCapability::Lossless,
            max_batch_rows: self.options.batch_rows,
            max_batch_bytes: self.options.batch_bytes,
            schema: SourceSchema::Exact(self.options.schema.clone()),
            native_watermarks: NativeWatermarkCapability::NeverEmits,
        }
    }

    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        self.active = None;
        let (reader, metadata) = self.open_object().await?;
        let object = self.checkpoint_object(&reader)?;
        let layout = Layout {
            metadata,
            batch_rows: self.options.batch_rows,
        };
        let (position, sequence) = layout.restore(&object, cursor.as_ref())?;
        let projection = Projection::new(&self.options.schema, None)
            .map_err(|error| failure("open", error.to_string()))?;
        self.active = Some(Scan {
            layout,
            object,
            position,
            sequence,
            projection,
            reader: reader.with_limit(self.options.batch_bytes),
            active_group: None,
        });
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        let scan = self
            .active
            .as_mut()
            .ok_or_else(|| failure("read", "S3 Parquet stream is not open"))?;
        scan.next(&self.binding.binding, self.options.batch_bytes)
            .await
    }

    async fn close(&mut self) -> Result<()> {
        self.active = None;
        Ok(())
    }
}

impl Source {
    async fn open_object(&mut self) -> Result<(VersionedReader, ArrowReaderMetadata)> {
        let locator = &self.options.object;
        let mut reader = VersionedReader::open(
            self.store.clone(),
            locator.key.clone(),
            locator.version.clone(),
        )
        .await?;
        let metadata = reader.metadata().await?;
        validate_schema(&self.options.schema, metadata.schema())?;
        Ok((reader, metadata))
    }

    fn checkpoint_object(&self, reader: &VersionedReader) -> Result<Object> {
        let locator = &self.options.object;
        Object::new(
            locator.key.as_ref(),
            &locator.version,
            &(
                locator.origin(),
                locator.key.as_ref(),
                &locator.version,
                reader.stamp(),
                &self.binding.binding,
                &self.binding.schema,
                self.options.batch_rows,
                self.options.batch_bytes,
            ),
        )
    }
}

struct Layout {
    metadata: ArrowReaderMetadata,
    batch_rows: usize,
}

impl Layout {
    fn groups(&self) -> &[parquet::file::metadata::RowGroupMetaData] {
        self.metadata.metadata().row_groups()
    }

    fn group_rows(&self, group: usize) -> Result<usize> {
        self.groups()
            .get(group)
            .and_then(|metadata| usize::try_from(metadata.num_rows()).ok())
            .ok_or_else(|| failure("read", "invalid S3 Parquet row group size"))
    }

    fn first_group(&self, start: usize) -> usize {
        self.groups()[start..]
            .iter()
            .position(|group| group.num_rows() != 0)
            .map_or(self.groups().len(), |offset| start + offset)
    }

    fn restore(&self, object: &Object, cursor: Option<&Cursor>) -> Result<(Position, u64)> {
        let Some(cursor) = cursor else {
            return Ok((
                Position {
                    group: self.first_group(0),
                    row: 0,
                },
                0,
            ));
        };
        let (position, sequence) = object.restore(cursor)?;
        if !self.valid_position(position) || self.sequence(position)? != sequence {
            return Err(failure(
                "open",
                "invalid S3 Parquet cursor row group or offset",
            ));
        }
        Ok((position, sequence))
    }

    fn valid_position(&self, position: Position) -> bool {
        if position.group == self.groups().len() {
            return position.row == 0;
        }
        self.group_rows(position.group)
            .is_ok_and(|rows| position.row < rows && position.row.is_multiple_of(self.batch_rows))
    }

    fn sequence(&self, position: Position) -> Result<u64> {
        let mut total = (position.row / self.batch_rows) as u64;
        for group in 0..position.group {
            let batches = self.group_rows(group)?.div_ceil(self.batch_rows) as u64;
            total = total
                .checked_add(batches)
                .ok_or_else(|| failure("open", "S3 Parquet cursor batch count exceeds u64"))?;
        }
        Ok(total)
    }
}

struct Scan {
    layout: Layout,
    object: Object,
    position: Position,
    sequence: u64,
    projection: Projection,
    reader: VersionedReader,
    active_group: Option<ParquetRecordBatchStream<VersionedReader>>,
}

impl Scan {
    async fn next(&mut self, binding: &str, byte_limit: usize) -> Result<Option<SourceEvent>> {
        if self.position.group == self.layout.groups().len() {
            return Ok(None);
        }
        let batch = self.record_batch(byte_limit).await?;
        self.emit(binding, batch).map(Some)
    }

    fn emit(
        &mut self,
        binding: &str,
        record: arrow::record_batch::RecordBatch,
    ) -> Result<SourceEvent> {
        let position = self.next_position(record.num_rows())?;
        let sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| failure("read", "S3 Parquet batch count exceeds u64"))?;
        let metadata = BatchMetadata::new(binding, sequence, BTreeMap::new())?;
        let batch = Batch::table(vec![record], metadata)?;
        let cursor = self.object.capture(position, sequence)?;
        self.commit(position, sequence);
        Ok(SourceEvent::Data { batch, cursor })
    }

    fn next_position(&self, rows: usize) -> Result<Position> {
        let remaining = self.layout.group_rows(self.position.group)? - self.position.row;
        if rows != remaining.min(self.layout.batch_rows) {
            return Err(failure(
                "read",
                "S3 Parquet row group produced an unexpected row count",
            ));
        }
        Ok(self.advance(rows, remaining))
    }

    fn commit(&mut self, position: Position, sequence: u64) {
        if position.group != self.position.group {
            self.active_group = None;
        }
        self.position = position;
        self.sequence = sequence;
    }

    async fn record_batch(
        &mut self,
        byte_limit: usize,
    ) -> Result<arrow::record_batch::RecordBatch> {
        if self.active_group.is_none() {
            self.active_group = Some(self.open_group(byte_limit)?);
        }
        let stream = self
            .active_group
            .as_mut()
            .expect("current group stream was created");
        let batch = stream
            .next()
            .await
            .ok_or_else(|| failure("read", "S3 Parquet row group ended early"))?
            .map_err(|error| failure("read", error.to_string()))?;
        self.projection.remap(&batch, byte_limit)
    }

    fn open_group(&self, byte_limit: usize) -> Result<ParquetRecordBatchStream<VersionedReader>> {
        self.projection
            .check_group(&self.layout.groups()[self.position.group], byte_limit)?;
        ParquetRecordBatchStreamBuilder::new_with_metadata(
            self.reader.clone(),
            self.layout.metadata.clone(),
        )
        .with_row_groups(vec![self.position.group])
        .with_offset(self.position.row)
        .with_batch_size(self.layout.batch_rows)
        .build()
        .map_err(|error| failure("read", error.to_string()))
    }

    fn advance(&self, rows: usize, remaining: usize) -> Position {
        if rows == remaining {
            Position {
                group: self.layout.first_group(self.position.group + 1),
                row: 0,
            }
        } else {
            Position {
                group: self.position.group,
                row: self.position.row + rows,
            }
        }
    }
}
