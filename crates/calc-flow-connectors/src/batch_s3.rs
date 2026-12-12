//! Finite version-pinned Parquet scans against S3-compatible object stores.

mod options;
mod range;
mod sink;
mod stream;
pub(crate) use stream::register as register_stream;
mod transport;

use std::{collections::BTreeSet, sync::Arc};

use arrow::{
    datatypes::SchemaRef,
    record_batch::{RecordBatch, RecordBatchOptions},
};
use async_trait::async_trait;
use calc_flow::{
    CalcFlowError, ConnectorDescriptor, ConnectorError, ConnectorIdentity, ConnectorKind,
    ConnectorOperation, ConnectorRegistry, FiniteSourceFactory, FormatIdentity, OpenedFiniteSource,
    ProjectSourceBinding, ReplayCapability, Result, SecretResolver, TransactionSupport,
};
use datafusion::{
    catalog::{Session, TableProvider},
    common::DataFusionError,
    execution::TaskContext,
    logical_expr::{Expr, TableType},
    physical_plan::{
        ExecutionPlan, SendableRecordBatchStream,
        stream::RecordBatchStreamAdapter,
        streaming::{PartitionStream, StreamingTableExec},
    },
};
use futures_util::StreamExt;
use parquet::{
    arrow::{
        ProjectionMask, arrow_reader::ArrowReaderMetadata,
        async_reader::ParquetRecordBatchStreamBuilder,
    },
    file::metadata::RowGroupMetaData,
};

use options::{OPTIONS, Options, REQUIRED_SECRETS, SESSION_TOKEN};
use range::VersionedReader;

fn identity() -> ConnectorIdentity {
    ConnectorIdentity::new("calc-flow-connectors", "s3", "1.0.0").expect("fixed connector identity")
}

pub(crate) fn preflight_registration(registry: &ConnectorRegistry) -> Result<()> {
    let identity = identity();
    let snapshot = registry.snapshot();
    let same_slot = |registered: &ConnectorIdentity| {
        registered.provider == identity.provider && registered.name == identity.name
    };
    let occupied = snapshot
        .identities()
        .into_iter()
        .filter(same_slot)
        .chain(
            snapshot
                .finite_identities()
                .into_iter()
                .filter(|registered| {
                    same_slot(registered) && registered.version != identity.version
                }),
        )
        .next();
    if let Some(occupied) = occupied {
        return Err(CalcFlowError::Conflict {
            resource: "connector".into(),
            key: occupied.to_string(),
        });
    }
    if snapshot.resolve_finite_source(&identity).is_ok() {
        return Err(CalcFlowError::Conflict {
            resource: "finite source connector".into(),
            key: identity.to_string(),
        });
    }
    Ok(())
}

fn invalid(field: &str, message: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: field.into(),
        message: message.into(),
    }
}

fn failure(operation: &str, detail: impl AsRef<str>) -> CalcFlowError {
    CalcFlowError::Connector(ConnectorError::new(
        identity(),
        ConnectorOperation::new(operation).expect("fixed operation name"),
        detail.as_ref(),
    ))
}

pub(crate) struct S3ParquetSourceFactory(ConnectorDescriptor);

impl S3ParquetSourceFactory {
    pub(crate) fn new() -> Self {
        let mut descriptor = crate::file_connector_descriptor();
        descriptor.identity = identity();
        descriptor.kind = ConnectorKind::Source;
        descriptor.capabilities.transaction = TransactionSupport::None;
        descriptor.capabilities.replay = ReplayCapability::Unreplayable;
        descriptor.formats =
            vec![FormatIdentity::new("parquet", "1").expect("fixed format identity")];
        descriptor.config_schema = OPTIONS
            .into_iter()
            .map(|(name, kind)| (name.into(), kind.into()))
            .collect();
        descriptor.required_secret_slots =
            REQUIRED_SECRETS.into_iter().map(str::to_owned).collect();
        descriptor.secret_slots = descriptor.required_secret_slots.clone();
        descriptor.secret_slots.insert(SESSION_TOKEN.into());
        Self(descriptor)
    }
}

#[async_trait]
impl FiniteSourceFactory for S3ParquetSourceFactory {
    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.0
    }

    fn validate(&self, binding: &ProjectSourceBinding) -> Result<()> {
        Options::parse(binding).map(drop)
    }

    async fn open(
        &self,
        binding: &ProjectSourceBinding,
        secrets: &dyn SecretResolver,
    ) -> Result<OpenedFiniteSource> {
        let options = Options::parse(binding)?;
        let client = options.object.client(binding, secrets)?;
        let mut reader =
            VersionedReader::open(Arc::new(client), options.object.key, options.object.version)
                .await?;
        let metadata = reader.metadata().await?;
        validate_schema(&options.schema, metadata.schema())?;
        let table = S3Table {
            metadata,
            reader: reader.with_limit(options.batch_bytes),
            schema: options.schema,
            batch_rows: options.batch_rows,
            batch_bytes: options.batch_bytes,
        };
        Ok(OpenedFiniteSource {
            provider: Arc::new(table),
            snapshot: None,
        })
    }
}

fn validate_schema(expected: &SchemaRef, stored: &SchemaRef) -> Result<()> {
    let same_fields = expected
        .fields()
        .iter()
        .zip(stored.fields())
        .all(|(left, right)| {
            left.name() == right.name()
                && left.data_type() == right.data_type()
                && left.is_nullable() == right.is_nullable()
        });
    if !same_fields || expected.fields().len() != stored.fields().len() {
        return Err(failure(
            "open",
            "stored S3 Parquet schema differs from the declaration",
        ));
    }
    Ok(())
}

#[derive(Clone)]
struct S3Table {
    metadata: ArrowReaderMetadata,
    reader: VersionedReader,
    schema: SchemaRef,
    batch_rows: usize,
    batch_bytes: usize,
}

impl std::fmt::Debug for S3Table {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("S3Table")
            .field("schema", &self.schema)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl TableProvider for S3Table {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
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
        let projection = Projection::new(&self.schema, projection)?;
        let partition = S3Partition {
            table: self.clone(),
            projection,
        };
        let schema = Arc::clone(&partition.projection.schema);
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
struct Projection {
    schema: SchemaRef,
    roots: Vec<usize>,
    order: Vec<usize>,
}

impl Projection {
    fn new(input: &SchemaRef, projection: Option<&[usize]>) -> datafusion::common::Result<Self> {
        let requested =
            projection.map_or_else(|| (0..input.fields().len()).collect(), <[usize]>::to_vec);
        let schema = Arc::new(input.project(&requested)?);
        let roots = requested
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let order = requested
            .iter()
            .map(|index| roots.binary_search(index).expect("selected column"))
            .collect();
        Ok(Self {
            schema,
            roots,
            order,
        })
    }

    fn remap(&self, batch: &RecordBatch, byte_limit: usize) -> Result<RecordBatch> {
        if batch.get_array_memory_size() > byte_limit {
            return Err(failure(
                "read",
                "decoded S3 Parquet batch exceeds max_batch_bytes",
            ));
        }
        let arrays = self
            .order
            .iter()
            .map(|index| Arc::clone(batch.column(*index)))
            .collect();
        RecordBatch::try_new_with_options(
            Arc::clone(&self.schema),
            arrays,
            &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
        )
        .map_err(|error| failure("read", error.to_string()))
    }

    fn check_group(&self, metadata: &RowGroupMetaData, byte_limit: usize) -> Result<()> {
        let (compressed, uncompressed) = self
            .roots
            .iter()
            .map(|index| metadata.column(*index))
            .fold((0, 0), |(compressed, uncompressed), column| {
                (
                    add_bytes(compressed, column.compressed_size()),
                    add_bytes(uncompressed, column.uncompressed_size()),
                )
            });
        if compressed.max(uncompressed) > byte_limit {
            return Err(failure(
                "read",
                "projected S3 Parquet row group exceeds max_batch_bytes",
            ));
        }
        Ok(())
    }
}

fn add_bytes(total: usize, added: i64) -> usize {
    total.saturating_add(usize::try_from(added).unwrap_or(usize::MAX))
}

#[derive(Debug)]
struct S3Partition {
    table: S3Table,
    projection: Projection,
}

impl S3Partition {
    fn stream(&self) -> Result<SendableRecordBatchStream> {
        let table = &self.table;
        for group in table.metadata.metadata().row_groups() {
            self.projection.check_group(group, table.batch_bytes)?;
        }
        let mask = ProjectionMask::roots(
            table.metadata.parquet_schema(),
            self.projection.roots.iter().copied(),
        );
        let stream = ParquetRecordBatchStreamBuilder::new_with_metadata(
            table.reader.clone(),
            table.metadata.clone(),
        )
        .with_batch_size(table.batch_rows)
        .with_projection(mask)
        .build()
        .map_err(|error| failure("read", error.to_string()))?;
        let schema = Arc::clone(&self.projection.schema);
        let projection = self.projection.clone();
        let byte_limit = table.batch_bytes;
        let stream = stream.map(move |batch| {
            let batch = batch.map_err(|error| external(failure("read", error.to_string())))?;
            projection.remap(&batch, byte_limit).map_err(external)
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }
}

fn external(error: CalcFlowError) -> DataFusionError {
    DataFusionError::External(Box::new(error))
}

impl PartitionStream for S3Partition {
    fn schema(&self) -> &SchemaRef {
        &self.projection.schema
    }

    fn execute(&self, _context: Arc<TaskContext>) -> SendableRecordBatchStream {
        match self.stream() {
            Ok(stream) => stream,
            Err(error) => Box::pin(RecordBatchStreamAdapter::new(
                Arc::clone(self.schema()),
                futures_util::stream::once(async { Err(external(error)) }),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rejects_occupied_s3_source_without_registering_files_or_formats() {
        for version in ["1.0.0", "9.0.0"] {
            let mut registry = ConnectorRegistry::new();
            let mut factory = S3ParquetSourceFactory::new();
            factory.0.identity =
                ConnectorIdentity::new("calc-flow-connectors", "s3", version).unwrap();
            registry.register_finite_source(Arc::new(factory)).unwrap();
            let before = registry.snapshot();

            let error = crate::register_file_connectors(&mut registry).unwrap_err();
            assert!(matches!(error, CalcFlowError::Conflict { .. }));

            let after = registry.snapshot();
            assert_eq!(after.identities(), before.identities(), "S3 {version}");
            assert_eq!(
                after.finite_identities(),
                before.finite_identities(),
                "S3 {version}"
            );
            assert_eq!(
                after.format_identities(),
                before.format_identities(),
                "S3 {version}"
            );
        }
    }
}
