//! Connector implementations for the Calc-Flow continuous runtime.
//!
//! This crate owns the transport and codec glue; contracts, validation,
//! and the trusted registry live in the `calc-flow` core crate. Every
//! connector registers through [`calc_flow::ConnectorRegistry`] and
//! implements the A6-public source and sink lifecycles, so plans built
//! from data-only documents keep resolving factories through trusted
//! process-local code.
//!
//! Feature gates follow the frozen M6 decision: lightweight pure-Rust
//! format codecs (CSV, newline JSON) always compile, the Parquet codec
//! and the file transport compile behind the default `file` feature,
//! and the protobuf codec compiles behind the `kafka` feature whose
//! transport consumes it.
//!
//! # Example
//!
//! ```
//! use calc_flow::ConnectorRegistry;
//! use calc_flow_connectors::register_format_codecs;
//!
//! let mut registry = ConnectorRegistry::new();
//! register_format_codecs(&mut registry).expect("format codecs register");
//! assert_eq!(
//!     registry
//!         .snapshot()
//!         .format_identities()
//!         .iter()
//!         .map(|identity| identity.name.to_string())
//!         .collect::<Vec<String>>(),
//!     vec!["csv", "custom", "json"]
//! );
//! ```

pub mod arrow_schema;
pub mod csv;
#[cfg(any(
    feature = "clickhouse",
    feature = "kafka",
    feature = "postgresql",
    feature = "mysql"
))]
mod evidence;
#[cfg(feature = "fixed-json")]
mod fixed_json;
pub mod json_lines;
#[cfg(all(feature = "websocket", target_os = "linux"))]
mod ndjson_stdout;
#[cfg(all(feature = "websocket", target_os = "linux"))]
pub use ndjson_stdout::register_ndjson_stdout_connector;
#[cfg(feature = "mysql")]
pub mod mysql;
#[cfg(feature = "mysql-cdc")]
pub use mysql::register_mysql_cdc_connector;
#[cfg(feature = "mysql")]
pub use mysql::{MySqlSinkFactory, MySqlSourceFactory, register_mysql_connectors};
mod options;
#[cfg(feature = "file")]
pub mod parquet;
#[cfg(all(test, any(feature = "websocket", feature = "postgresql")))]
mod tls_test_support;

#[cfg(feature = "file")]
mod batch_csv;
#[cfg(feature = "file")]
mod batch_file;
#[cfg(feature = "file")]
mod batch_ipc;
#[cfg(feature = "file")]
mod batch_ndjson;
#[cfg(feature = "file")]
mod batch_parquet;
#[cfg(feature = "s3")]
mod batch_s3;
#[cfg(feature = "clickhouse")]
pub mod clickhouse;
#[cfg(feature = "clickhouse")]
pub mod clickhouse_sink;
#[cfg(feature = "postgresql")]
pub mod database_types;
#[cfg(feature = "file")]
mod file;
#[cfg(feature = "file")]
mod file_sink;
#[cfg(feature = "http")]
pub mod http;
#[cfg(feature = "jetstream")]
pub mod jetstream;
#[cfg(feature = "kafka")]
pub mod kafka;
#[cfg(feature = "postgresql")]
pub mod postgresql;
#[cfg(feature = "postgresql")]
mod postgresql_cdc;
#[cfg(feature = "kafka")]
pub mod protobuf;
#[cfg(feature = "websocket")]
pub mod websocket;

#[cfg(feature = "clickhouse")]
pub use clickhouse::{
    ClickHouseSinkFactory, ClickHouseSourceFactory, register_clickhouse_connectors,
};
#[cfg(feature = "http")]
pub use http::{HttpSourceFactory, register_http_connectors};
#[cfg(feature = "jetstream")]
pub use jetstream::{jetstream_source, register_jetstream_connectors};
#[cfg(feature = "kafka")]
pub use kafka::{
    KAFKA_CONNECTOR_VERSION, KafkaDecoderRegistry, KafkaSinkFactory, KafkaSourceFactory,
    register_kafka_connectors, register_kafka_connectors_with_decoders,
};
#[cfg(feature = "postgresql")]
pub use postgresql::{PostgresSinkFactory, PostgresSourceFactory, register_postgresql_connectors};
#[cfg(feature = "websocket")]
pub use websocket::{
    WebSocketSourceFactory, register_fixed_websocket_connector, register_websocket_connectors,
};

#[cfg(feature = "file")]
pub use file::{FileFormat, FileSource, FileSourceConfig, FrozenFileSource};
#[cfg(feature = "file")]
pub use file_sink::{FileSinkConfig, TransactionalParquetSink};

#[cfg(feature = "file")]
use std::{collections::BTreeSet, sync::Arc};

#[cfg(feature = "file")]
use async_trait::async_trait;
#[cfg(feature = "file")]
use calc_flow::{
    Batch, ConnectorCapabilities, ConnectorDescriptor, ConnectorFactories, ConnectorIdentity,
    ConnectorKind, ConnectorRegistrySnapshot, ConnectorSinkFactory, ConnectorSourceFactory,
    DeliveryCapability, Epoch, JsonMap, SecretResolver, StreamSink, StreamSource,
    TransactionSupport, TransactionalStreamSink, WatermarkSupport,
};
use calc_flow::{ConnectorRegistry, FormatDescriptor, FormatIdentity, Result};

/// The connector identity of the built-in file transport (feature
/// `file`).
pub const FILE_CONNECTOR_VERSION: &str = "2.0.0";

/// The custom payload format identity name.
///
/// A custom payload is decoded by a trusted decoder registered out of
/// band (for example the Kafka connector's decoder registry); data-only
/// documents name the decoder through the transport's `decoder` option.
/// The identity registers once here so every transport can list it
/// without conflict.
pub const CUSTOM_FORMAT_IDENTITY: &str = "custom";

/// The custom payload format version.
pub const CUSTOM_FORMAT_VERSION: &str = "1";

#[cfg(feature = "file")]
fn file_connector_identity() -> ConnectorIdentity {
    ConnectorIdentity::new("calc-flow-connectors", "file", FILE_CONNECTOR_VERSION)
        .expect("the file connector identity is valid")
}

#[cfg(feature = "file")]
fn file_connector_descriptor() -> ConnectorDescriptor {
    ConnectorDescriptor {
        identity: file_connector_identity(),
        kind: ConnectorKind::Both,
        capabilities: ConnectorCapabilities {
            delivery: DeliveryCapability::AtLeastOnce,
            replay: calc_flow::ReplayCapability::ReplayableExact,
            watermark: WatermarkSupport::GeneratedOnly,
            transaction: TransactionSupport::PreCommitCommit,
            snapshot: true,
            polling: false,
            cdc: false,
            lookup: false,
        },
        formats: vec![
            FormatIdentity::new(csv::IDENTITY, csv::IDENTITY_VERSION).expect("csv identity"),
            FormatIdentity::new(json_lines::IDENTITY, json_lines::IDENTITY_VERSION)
                .expect("json identity"),
            #[cfg(feature = "file")]
            FormatIdentity::new(parquet::IDENTITY, parquet::IDENTITY_VERSION)
                .expect("parquet identity"),
        ],
        config_schema: JsonMap::from([
            ("path".to_string(), serde_json::json!("string")),
            ("format".to_string(), serde_json::json!("string")),
            (
                "parquet_row_group_replay".to_string(),
                serde_json::json!("boolean"),
            ),
            ("header".to_string(), serde_json::json!("boolean")),
            ("schema".to_string(), serde_json::json!("array")),
            ("max_batch_rows".to_string(), serde_json::json!("u64")),
            ("max_batch_bytes".to_string(), serde_json::json!("u64")),
            ("max_file_bytes".to_string(), serde_json::json!("u64")),
            ("target_part_rows".to_string(), serde_json::json!("u64")),
            ("target_part_bytes".to_string(), serde_json::json!("u64")),
            // Sink-side option naming the output directory under `path`.
            ("output".to_string(), serde_json::json!("string")),
        ]),
        secret_slots: BTreeSet::new(),
        required_secret_slots: BTreeSet::new(),
    }
}

/// Trusted source factory for the file transport (feature `file`).
#[cfg(feature = "file")]
pub struct FileSourceFactory {
    descriptor: ConnectorDescriptor,
}

#[cfg(feature = "file")]
impl FileSourceFactory {
    /// Creates the factory.
    pub fn new() -> Self {
        Self {
            descriptor: file_connector_descriptor(),
        }
    }
}

#[cfg(feature = "file")]
impl Default for FileSourceFactory {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "file")]
#[async_trait]
impl ConnectorSourceFactory for FileSourceFactory {
    fn read_descriptor(&self) -> ConnectorDescriptor {
        let mut result = self.descriptor.clone();
        result.config_schema.retain(|key, _| {
            !matches!(
                key.as_str(),
                "output" | "target_part_bytes" | "target_part_rows"
            )
        });
        result
    }

    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.descriptor
    }

    fn validate(&self, options: &JsonMap) -> Result<()> {
        FileSource::from_options(options).map(drop)
    }

    async fn open(
        &self,
        options: &JsonMap,
        _secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSource>> {
        Ok(Box::new(FileSource::from_options(options)?))
    }
}

/// Trusted sink factory for the file transport (feature `file`).
#[cfg(feature = "file")]
pub struct FileSinkFactory {
    descriptor: ConnectorDescriptor,
}

#[cfg(feature = "file")]
impl FileSinkFactory {
    /// Creates the factory.
    pub fn new() -> Self {
        Self {
            descriptor: file_connector_descriptor(),
        }
    }
}

#[cfg(feature = "file")]
impl Default for FileSinkFactory {
    fn default() -> Self {
        Self::new()
    }
}

/// Ordinary (at-least-once) file sink writing Parquet parts directly.
///
/// The exactly-once path uses [`TransactionalParquetSink`]; the ordinary
/// sink exists for plans whose delivery requirement stops at
/// at-least-once.
#[cfg(feature = "file")]
pub struct OrdinaryParquetSink {
    inner: TransactionalParquetSink,
    epoch: Epoch,
}

#[cfg(feature = "file")]
impl OrdinaryParquetSink {
    /// Builds the sink over one auto-committing epoch directory.
    ///
    /// # Errors
    ///
    /// Returns the configuration error.
    pub fn new(config: FileSinkConfig, epoch: Epoch) -> Result<Self> {
        Ok(Self {
            inner: TransactionalParquetSink::new(config)?,
            epoch,
        })
    }
}

#[cfg(feature = "file")]
#[async_trait]
impl StreamSink for OrdinaryParquetSink {
    async fn open(&mut self) -> Result<()> {
        self.inner.open().await?;
        self.inner.begin_epoch(self.epoch).await
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        self.inner.write(batch).await
    }

    async fn close(&mut self) -> Result<()> {
        let evidence = self.inner.pre_commit(self.epoch).await?;
        self.inner.commit(self.epoch, &evidence).await?;
        self.inner.close().await
    }
}

#[cfg(feature = "file")]
#[async_trait]
impl ConnectorSinkFactory for FileSinkFactory {
    fn write_descriptor(&self) -> ConnectorDescriptor {
        let mut result = self.descriptor.clone();
        result
            .formats
            .retain(|format| format.name.as_ref() == "parquet");
        result.config_schema.retain(|key, _| {
            matches!(
                key.as_str(),
                "path" | "output" | "target_part_bytes" | "target_part_rows"
            )
        });
        result
    }

    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.descriptor
    }

    fn validate(&self, options: &JsonMap) -> Result<()> {
        TransactionalParquetSink::validate_options(options)
    }

    async fn open(
        &self,
        options: &JsonMap,
        _secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSink>> {
        Ok(Box::new(OrdinaryParquetSink {
            inner: TransactionalParquetSink::from_options(options)?,
            epoch: Epoch::INITIAL,
        }))
    }

    async fn open_transactional(
        &self,
        options: &JsonMap,
        _secrets: &dyn SecretResolver,
    ) -> Result<Option<Box<dyn TransactionalStreamSink>>> {
        Ok(Some(Box::new(TransactionalParquetSink::from_options(
            options,
        )?)))
    }
}

/// Registers the built-in format codecs (always available).
///
/// # Errors
///
/// Returns the registry conflict error when a format identity is already
/// registered.
pub fn register_format_codecs(registry: &mut ConnectorRegistry) -> Result<()> {
    registry.register_format(FormatDescriptor {
        identity: FormatIdentity::new(csv::IDENTITY, csv::IDENTITY_VERSION)?,
    })?;
    registry.register_format(FormatDescriptor {
        identity: FormatIdentity::new(json_lines::IDENTITY, json_lines::IDENTITY_VERSION)?,
    })?;
    registry.register_format(FormatDescriptor {
        identity: FormatIdentity::new(CUSTOM_FORMAT_IDENTITY, CUSTOM_FORMAT_VERSION)?,
    })?;
    Ok(())
}

/// Registers the built-in file connectors and their format codecs into
/// one trusted registry (feature `file`).
///
/// With the `s3` feature, this also registers S3 Parquet sources and a transactional sink.
/// An occupied S3 source slot fails before the file and format registrations.
///
/// # Errors
///
/// Returns the registry conflict error when a connector slot or format
/// identity is already occupied.
#[cfg(feature = "file")]
pub fn register_file_connectors(registry: &mut ConnectorRegistry) -> Result<()> {
    #[cfg(feature = "s3")]
    batch_s3::preflight_registration(registry)?;
    register_file_stream(registry)?;
    registry.register_finite_source(Arc::new(batch_file::FileBatchSourceFactory::new()))?;
    registry.register_finite_sink(Arc::new(batch_parquet::ParquetSinkFactory::new()))?;
    #[cfg(feature = "s3")]
    {
        batch_s3::register_stream(registry)?;
        registry.register_finite_source(Arc::new(batch_s3::S3ParquetSourceFactory::new()))?;
    }
    Ok(())
}

#[cfg(feature = "file")]
fn register_file_stream(registry: &mut ConnectorRegistry) -> Result<()> {
    register_format_codecs(registry)?;
    registry.register_format(FormatDescriptor {
        identity: FormatIdentity::new(parquet::IDENTITY, parquet::IDENTITY_VERSION)?,
    })?;
    registry.register_format(FormatDescriptor {
        identity: FormatIdentity::new(batch_ipc::IDENTITY, "1")?,
    })?;
    registry.register_connector(
        file_connector_descriptor(),
        ConnectorFactories::both(
            Arc::new(FileSourceFactory::new()),
            Arc::new(FileSinkFactory::new()),
        ),
    )
}

/// Resolves the file source factory through one captured snapshot.
///
/// # Errors
///
/// Returns the resolution error when the snapshot has no file connector.
#[cfg(feature = "file")]
pub fn resolve_file_source(
    snapshot: &ConnectorRegistrySnapshot,
) -> Result<Arc<dyn ConnectorSourceFactory>> {
    snapshot.resolve_source(&file_connector_identity())
}
