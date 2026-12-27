//! The Kafka connector (feature `kafka`).
//!
//! The source owns an explicit partition assignment — deterministic by
//! construction because the runtime leases one execution plan to exactly
//! one job, so no consumer-group rebalancing participates in placement.
//! Replay cursors carry every assigned partition's committed offset; the
//! sink commits through Kafka transactions with a transactional ID
//! derived from the pipeline and sink identity, never from secrets.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use arrow::datatypes::SchemaRef;
use arrow::ipc::reader::StreamReader as ArrowIpcStreamReader;
use arrow::ipc::writer::StreamWriter as ArrowIpcStreamWriter;
use arrow::record_batch::RecordBatch;
use async_trait::async_trait;
use calc_flow::{
    ArrowFieldSpec, Batch, BatchMetadata, CalcFlowError, CompiledProjectSource, ConnectorError,
    ConnectorIdentity, ConnectorOperation, Cursor, DecodeBounds, DeliveryGuarantee, FormatDecoder,
    JsonMap, ProjectSourceBinding, Result, SecretHandle, SecretReference, SecretResolver,
    SecretResolverKind, SinkRecovery, SourceCapabilities, SourceEvent, SourceSchema, StreamSink,
    StreamSource, TransactionalStreamSink,
};
use rdkafka::admin::{AdminClient, AdminOptions, ResourceSpecifier};
use rdkafka::client::DefaultClientContext;
use rdkafka::consumer::{Consumer, StreamConsumer};
use rdkafka::error::{KafkaError, RDKafkaErrorCode};
use rdkafka::message::Message;
use rdkafka::producer::Producer;
use rdkafka::topic_partition_list::TopicPartitionList;
use rdkafka::{Offset, config::ClientConfig};
use serde_json::Value;
use sha2::{Digest as _, Sha256};

use crate::arrow_schema::{bounded_table_batch, schema_from_spec};
use crate::csv::CsvCodec;
use crate::json_lines::JsonLinesCodec;
use crate::options::{bool_option, required_string, u64_option};
use crate::protobuf::{self, ProtobufCodec};

mod avro;
mod finite;
mod parallel_decode;
mod ready_batch;
mod sink_producer;

use ready_batch::{MESSAGE_LIMIT_OPTION, ReadyBatching, message_limit};
use sink_producer::{NativeProducer, PipelinedKafkaProducer, StagedEpochBuffer};

/// The connector implementation version.
pub const IDENTITY_VERSION: &str = "2.0.0";

/// How long one source poll waits before reporting idleness.
const POLL_TIMEOUT: Duration = Duration::from_millis(250);

// Ranges match the corresponding librdkafka consumer properties.
const FETCH_QUEUE_OPTIONS: [(&str, u64, u64); 8] = [
    ("fetch.queue.backoff.ms", 0, 300_000),
    ("queued.max.messages.kbytes", 1, i32::MAX as u64 / 1024),
    ("queued.min.messages", 1, 10_000_000),
    ("fetch.min.bytes", 1, 100_000_000),
    ("fetch.wait.max.ms", 0, 300_000),
    ("max.partition.fetch.bytes", 1_024, 1_073_741_824),
    ("fetch.max.bytes", 1_024, i32::MAX as u64),
    ("socket.receive.buffer.bytes", 0, 100_000_000),
];
const PRODUCER_U64_OPTIONS: [(&str, u64, u64); 7] = [
    ("linger.ms", 0, 900_000),
    ("batch.size", 1, i32::MAX as u64),
    ("batch.num.messages", 1, 1_000_000),
    ("queue.buffering.max.messages", 1, 10_000_000),
    ("queue.buffering.max.kbytes", 1, i32::MAX as u64 / 1024),
    ("message.max.bytes", 1_000, 1_000_000_000),
    ("socket.send.buffer.bytes", 0, 100_000_000),
];
const TRANSACTIONAL_OPTION: &str = "transactional";
const COMPRESSION_CODEC_OPTION: &str = "compression.codec";
const ACKS_OPTION: &str = "acks";
const FIXED_JSON_SCHEMA_OPTION: &str = "fixed_json_schema";
const DECODE_CONCURRENCY_OPTION: &str = "decode_concurrency";
const MAX_DECODE_CONCURRENCY: usize = 16;

fn connector_identity() -> ConnectorIdentity {
    ConnectorIdentity::new("calc-flow-connectors", "kafka", IDENTITY_VERSION)
        .expect("the kafka connector identity is valid")
}

fn fail(operation: &str, detail: &str) -> CalcFlowError {
    connector_failure(operation, detail).into()
}

fn connector_failure(operation: &str, detail: &str) -> ConnectorError {
    ConnectorError::new(
        connector_identity(),
        ConnectorOperation::new(operation).expect("operation name is non-empty"),
        detail,
    )
}

const ARROW_IPC_FORMAT: &str = "arrow_ipc";
const ARROW_IPC_VERSION: &str = "1";

type ProducerCall =
    Box<dyn FnOnce(&NativeProducer) -> rdkafka::error::KafkaResult<()> + Send + 'static>;

struct ProducerCommand {
    producer: NativeProducer,
    call: ProducerCall,
    response: tokio::sync::oneshot::Sender<std::result::Result<(), String>>,
}

struct ProducerLifecycle(tokio::sync::mpsc::UnboundedSender<ProducerCommand>);

impl ProducerLifecycle {
    fn new() -> Self {
        Self(spawn_producer_actor())
    }
}

fn spawn_producer_actor() -> tokio::sync::mpsc::UnboundedSender<ProducerCommand> {
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel::<ProducerCommand>();
    tokio::spawn(async move {
        while let Some(command) = receiver.recv().await {
            let ProducerCommand {
                producer,
                call,
                response,
            } = command;
            let result = tokio::task::spawn_blocking(move || call(&producer))
                .await
                .map_err(|error| format!("Kafka worker failed: {error}"))
                .and_then(|result| result.map_err(|error| error.to_string()));
            let _ = response.send(result);
        }
    });
    sender
}

async fn send_producer_call(
    sender: &tokio::sync::mpsc::UnboundedSender<ProducerCommand>,
    producer: &NativeProducer,
    operation: &'static str,
    call: impl FnOnce(&NativeProducer) -> rdkafka::error::KafkaResult<()> + Send + 'static,
) -> Result<()> {
    let (response, completed) = tokio::sync::oneshot::channel();
    sender
        .send(ProducerCommand {
            producer: Arc::clone(producer),
            call: Box::new(call),
            response,
        })
        .map_err(|_| fail(operation, "Kafka lifecycle worker stopped"))?;
    completed
        .await
        .map_err(|error| fail(operation, &format!("Kafka worker stopped: {error}")))?
        .map_err(|error| fail(operation, &error))
}

fn start_transaction_init(
    producer: &NativeProducer,
) -> tokio::sync::oneshot::Receiver<std::result::Result<(), String>> {
    let producer = Arc::clone(producer);
    let (response, completed) = tokio::sync::oneshot::channel();
    std::thread::spawn(move || {
        let result = producer
            .init_transactions(Duration::from_secs(30))
            .map_err(|error| error.to_string());
        let _ = response.send(result);
    });
    completed
}

async fn finish_transaction_init(
    completion: &mut tokio::sync::oneshot::Receiver<std::result::Result<(), String>>,
) -> Result<()> {
    completion
        .await
        .map_err(|error| fail("open", &format!("Kafka init worker stopped: {error}")))?
        .map_err(|error| fail("open", &error))
}

async fn blocking_producer_call(
    producer: &NativeProducer,
    lifecycle: &OnceLock<ProducerLifecycle>,
    operation: &'static str,
    call: impl FnOnce(&NativeProducer) -> rdkafka::error::KafkaResult<()> + Send + 'static,
) -> Result<()> {
    let lifecycle = lifecycle.get_or_init(ProducerLifecycle::new);
    send_producer_call(&lifecycle.0, producer, operation, call).await
}

/// Attaches one record's coordinates to its decode failure.
///
/// The codec detail is dropped rather than forwarded: Arrow and Python
/// client messages may echo payload bytes, and connector error details
/// must stay payload-free. The codec identity and operation survive, and
/// the topic, partition, and offset pinpoint the poison record for
/// triage and dead-lettering.
fn decode_failure(
    topic: &str,
    partition: i32,
    offset: i64,
    error: CalcFlowError,
) -> ConnectorError {
    let detail = format!(
        "topic {topic:?} partition {partition} offset {offset}: record payload could not be decoded"
    );
    match error {
        CalcFlowError::Connector(inner) => {
            ConnectorError::new(inner.identity, inner.operation, &detail)
        }
        _ => connector_failure("poll", &detail),
    }
}

/// The wire format of Kafka record values.
#[derive(Clone, Copy, Debug)]
pub enum KafkaFormat {
    /// Newline-delimited JSON payloads.
    Json,
    /// CSV payloads.
    Csv,
    /// Arrow IPC stream payloads for high-throughput columnar messaging.
    ArrowIpc,
    /// One protobuf message per record value, decoded through a
    /// runtime-loaded descriptor set.
    Protobuf,
    /// A trusted decoder registered out-of-band, selected by the
    /// `decoder` option identity.
    Custom,
}

impl KafkaFormat {
    /// Parses the data-only format vocabulary.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] for an unknown name.
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "json" => Ok(Self::Json),
            "csv" => Ok(Self::Csv),
            ARROW_IPC_FORMAT => Ok(Self::ArrowIpc),
            "protobuf" => Ok(Self::Protobuf),
            "custom" => Ok(Self::Custom),
            other => Err(CalcFlowError::InvalidArgument {
                field: "format".into(),
                message: format!("unsupported kafka payload format {other:?}"),
            }),
        }
    }
}

/// Transport security selected for every Kafka client in one binding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KafkaSecurityProtocol {
    /// No TLS or SASL authentication.
    Plaintext,
    /// TLS transport without SASL authentication.
    Ssl,
    /// SASL authentication over an unencrypted transport.
    SaslPlaintext,
    /// SASL authentication over TLS.
    SaslSsl,
}

impl KafkaSecurityProtocol {
    fn parse(value: &str) -> Result<Self> {
        match value {
            "plaintext" => Ok(Self::Plaintext),
            "ssl" => Ok(Self::Ssl),
            "sasl_plaintext" => Ok(Self::SaslPlaintext),
            "sasl_ssl" => Ok(Self::SaslSsl),
            _ => Err(security_option_error(
                "security_protocol",
                "expected plaintext, ssl, sasl_plaintext, or sasl_ssl",
            )),
        }
    }

    fn librdkafka_value(self) -> &'static str {
        match self {
            Self::Plaintext => "plaintext",
            Self::Ssl => "ssl",
            Self::SaslPlaintext => "sasl_plaintext",
            Self::SaslSsl => "sasl_ssl",
        }
    }

    fn uses_sasl(self) -> bool {
        matches!(self, Self::SaslPlaintext | Self::SaslSsl)
    }

    fn uses_tls(self) -> bool {
        matches!(self, Self::Ssl | Self::SaslSsl)
    }
}

/// Data-only Kafka security options; passwords arrive through secret slots.
#[derive(Clone, Debug)]
pub struct KafkaSecurityConfig {
    /// Transport security mode.
    pub protocol: KafkaSecurityProtocol,
    /// Optional trusted CA bundle path for TLS connections.
    pub ssl_ca_location: Option<String>,
    /// SASL mechanism: `PLAIN`, `SCRAM-SHA-256`, or `SCRAM-SHA-512`.
    pub sasl_mechanism: Option<String>,
    /// SASL username; the password uses the `sasl_password` secret slot.
    pub sasl_username: Option<String>,
}

impl KafkaSecurityConfig {
    fn from_options(options: &JsonMap) -> Result<Self> {
        if options.contains_key("sasl_password") {
            return Err(security_option_error(
                "sasl_password",
                "passwords must use the sasl_password secret slot",
            ));
        }
        let protocol = KafkaSecurityProtocol::parse(
            optional_security_string(options, "security_protocol")?
                .as_deref()
                .unwrap_or("plaintext"),
        )?;
        let ssl_ca_location = optional_security_string(options, "ssl_ca_location")?;
        let sasl_mechanism = optional_security_string(options, "sasl_mechanism")?;
        let sasl_username = optional_security_string(options, "sasl_username")?;
        let config = Self {
            protocol,
            ssl_ca_location,
            sasl_mechanism,
            sasl_username,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<()> {
        self.validate_tls()?;
        self.validate_sasl()
    }

    fn validate_tls(&self) -> Result<()> {
        if self
            .ssl_ca_location
            .as_ref()
            .is_some_and(|path| path.trim().is_empty())
        {
            return Err(security_option_error(
                "ssl_ca_location",
                "must be a non-empty string",
            ));
        }
        if self.ssl_ca_location.is_some() && !self.protocol.uses_tls() {
            return Err(security_option_error(
                "ssl_ca_location",
                "a CA path requires ssl or sasl_ssl",
            ));
        }
        Ok(())
    }

    fn validate_sasl(&self) -> Result<()> {
        if self.protocol.uses_sasl() {
            if !matches!(
                self.sasl_mechanism.as_deref(),
                Some("PLAIN" | "SCRAM-SHA-256" | "SCRAM-SHA-512")
            ) {
                return Err(security_option_error(
                    "sasl_mechanism",
                    "SASL requires PLAIN, SCRAM-SHA-256, or SCRAM-SHA-512",
                ));
            }
            if self
                .sasl_username
                .as_ref()
                .is_none_or(|value| value.trim().is_empty())
            {
                return Err(security_option_error(
                    "sasl_username",
                    "SASL requires a username",
                ));
            }
        } else if self.sasl_mechanism.is_some() || self.sasl_username.is_some() {
            return Err(security_option_error(
                "sasl_mechanism",
                "SASL options require sasl_plaintext or sasl_ssl",
            ));
        }
        Ok(())
    }

    fn resolve_password(&self, secrets: &dyn SecretResolver) -> Result<Option<SecretHandle>> {
        let reference = SecretReference::new(SecretResolverKind::Registered, "sasl_password")
            .map_err(|_| fail("open", "the SASL password reference is invalid"))?;
        if !self.protocol.uses_sasl() {
            return match secrets.has_reference(&reference) {
                Some(true) => Err(fail(
                    "open",
                    "sasl_password was supplied for a non-SASL Kafka binding",
                )),
                Some(false) => Ok(None),
                None => Err(fail(
                    "open",
                    "the resolver cannot confirm whether sasl_password was supplied",
                )),
            };
        }
        secrets
            .resolve(&reference)
            .map(Some)
            .map_err(|_| fail("open", "the SASL password secret could not be resolved"))
    }
}

fn security_option_error(field: &str, message: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: field.into(),
        message: message.into(),
    }
}

fn optional_security_string(options: &JsonMap, key: &str) -> Result<Option<String>> {
    match options.get(key) {
        None => Ok(None),
        Some(Value::String(value)) if !value.trim().is_empty() => Ok(Some(value.clone())),
        _ => Err(security_option_error(key, "must be a non-empty string")),
    }
}

fn kafka_client_config(
    bootstrap_servers: &str,
    security: &KafkaSecurityConfig,
    password: Option<&SecretHandle>,
) -> Result<ClientConfig> {
    security.validate()?;
    let mut client = ClientConfig::new();
    client.set("bootstrap.servers", bootstrap_servers);
    client.set("security.protocol", security.protocol.librdkafka_value());
    if let Some(path) = &security.ssl_ca_location {
        client.set("ssl.ca.location", path);
    }
    configure_sasl(&mut client, security, password)?;
    Ok(client)
}

fn configure_sasl(
    client: &mut ClientConfig,
    security: &KafkaSecurityConfig,
    password: Option<&SecretHandle>,
) -> Result<()> {
    if !security.protocol.uses_sasl() {
        return if password.is_some() {
            Err(fail(
                "open",
                "SASL password supplied for a non-SASL Kafka binding",
            ))
        } else {
            Ok(())
        };
    }
    let password = sasl_password_text(password)?;
    client.set(
        "sasl.mechanism",
        security
            .sasl_mechanism
            .as_deref()
            .ok_or_else(|| security_option_error("sasl_mechanism", "SASL mechanism is missing"))?,
    );
    client.set(
        "sasl.username",
        security
            .sasl_username
            .as_deref()
            .ok_or_else(|| security_option_error("sasl_username", "SASL username is missing"))?,
    );
    client.set("sasl.password", password);
    Ok(())
}

fn sasl_password_text(password: Option<&SecretHandle>) -> Result<&str> {
    let password = password.ok_or_else(|| {
        fail(
            "open",
            "the SASL password secret is required for this Kafka binding",
        )
    })?;
    let password = std::str::from_utf8(password.expose())
        .map_err(|_| fail("open", "the SASL password secret is not valid UTF-8"))?;
    if password.is_empty() {
        return Err(fail("open", "the SASL password secret is empty"));
    }
    Ok(password)
}

/// Data-only configuration for one Kafka source.
#[derive(Clone, Debug)]
pub struct KafkaSourceConfig {
    /// Comma-separated bootstrap broker list.
    pub bootstrap_servers: String,
    /// Transport security shared by the source consumer.
    pub security: KafkaSecurityConfig,
    /// Topic to read.
    pub topic: String,
    /// Explicitly owned partitions in ascending order.
    pub partitions: Vec<i32>,
    /// Reset offset for partitions without a replay cursor.
    pub auto_offset_reset: KafkaOffsetReset,
    /// Payload wire format.
    pub format: KafkaFormat,
    /// Protobuf descriptor-set path (required for the protobuf format).
    pub descriptor_set: Option<String>,
    /// Fully-qualified protobuf message name (required for the protobuf
    /// format).
    pub message: Option<String>,
    /// Registered decoder identity (required for the custom format).
    pub decoder: Option<FormatIdentity>,
    /// Optional explicit Arrow schema every payload must match.
    pub schema: Vec<ArrowFieldSpec>,
    /// Row bound of one decoded batch.
    pub max_batch_rows: u64,
    /// Byte bound of one decoded batch.
    pub max_batch_bytes: u64,
}

/// Where a partition starts when no cursor names its offset.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KafkaOffsetReset {
    /// The earliest retained record.
    Earliest,
    /// The next record to be produced.
    Latest,
}

impl KafkaSourceConfig {
    /// Parses the source configuration for single-message polling.
    ///
    /// Ready-message batching is configured through a compiled project source
    /// binding, which validates the graph and watermark policy.
    ///
    /// Use [`KafkaSourceFactory`] or a project source binding to configure
    /// `fixed_json_schema`, consumer fetch-queue options, or registry-backed Avro.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] naming the offending
    /// option for a missing or malformed value or a batching limit above one.
    pub fn from_options(options: &JsonMap) -> Result<Self> {
        require_single_message_limit(options)?;
        if let Some((key, _, _)) = FETCH_QUEUE_OPTIONS
            .iter()
            .find(|(key, _, _)| options.contains_key(*key))
        {
            return Err(CalcFlowError::InvalidArgument {
                field: (*key).into(),
                message: "option requires KafkaSourceFactory or a project source binding".into(),
            });
        }
        Self::parse_options(options)
    }

    fn parse_options(options: &JsonMap) -> Result<Self> {
        let (bootstrap_servers, topic, format) = parse_kafka_endpoint(options)?;
        let (max_batch_rows, max_batch_bytes) = parse_kafka_bounds(options)?;
        let schema = parse_kafka_schema(options)?;
        let (descriptor_set, message, decoder) = parse_format_companions(options, format, &schema)?;
        Ok(Self {
            bootstrap_servers,
            security: KafkaSecurityConfig::from_options(options)?,
            topic,
            partitions: parse_partitions(options)?,
            auto_offset_reset: parse_offset_reset(options)?,
            format,
            descriptor_set,
            message,
            decoder,
            schema,
            max_batch_rows,
            max_batch_bytes,
        })
    }

    fn decoder(&self, decoders: &KafkaDecoderRegistry) -> Result<KafkaDecoder> {
        match self.format {
            KafkaFormat::Json => Ok(KafkaDecoder::Json(JsonLinesCodec::new(
                json_lines::IDENTITY_VERSION,
            )?)),
            KafkaFormat::Csv => Ok(KafkaDecoder::Csv(CsvCodec::new(
                csv::IDENTITY_VERSION,
                true,
            )?)),
            KafkaFormat::ArrowIpc => {
                let schema = if self.schema.is_empty() {
                    None
                } else {
                    Some(schema_from_spec(&self.schema)?)
                };
                Ok(KafkaDecoder::ArrowIpc(schema))
            }
            KafkaFormat::Protobuf => self.protobuf_decoder(),
            KafkaFormat::Custom => {
                let identity =
                    self.decoder
                        .as_ref()
                        .ok_or_else(|| CalcFlowError::InvalidArgument {
                            field: "decoder".into(),
                            message: "custom payloads require a decoder identity".into(),
                        })?;
                Ok(KafkaDecoder::Custom(decoders.resolve(identity)?))
            }
        }
    }

    fn protobuf_decoder(&self) -> Result<KafkaDecoder> {
        let descriptor_set =
            self.descriptor_set
                .as_deref()
                .ok_or_else(|| CalcFlowError::InvalidArgument {
                    field: "descriptor_set".into(),
                    message: "protobuf payloads require a descriptor set path".into(),
                })?;
        let message = self
            .message
            .as_deref()
            .ok_or_else(|| CalcFlowError::InvalidArgument {
                field: "message".into(),
                message: "protobuf payloads require a message name".into(),
            })?;
        Ok(KafkaDecoder::Protobuf(ProtobufCodec::new(
            protobuf::IDENTITY_VERSION,
            Path::new(descriptor_set),
            message,
        )?))
    }

    #[cfg(test)]
    fn decode(&self, payload: &[u8], decoders: &KafkaDecoderRegistry) -> Result<Batch> {
        self.decoder(decoders)?.decode(payload, self)
    }
}

/// The payload decoder prepared once per source, including the exact JSON
/// schema or the protobuf descriptor pool when selected.
enum KafkaDecoder {
    Json(JsonLinesCodec),
    FixedJson(SchemaRef),
    Csv(CsvCodec),
    ArrowIpc(Option<SchemaRef>),
    Protobuf(ProtobufCodec),
    Custom(Arc<dyn FormatDecoder>),
}

impl KafkaDecoder {
    fn prepare(
        config: &KafkaSourceConfig,
        decoders: &KafkaDecoderRegistry,
        fixed_json_schema: Option<SchemaRef>,
    ) -> Result<(SourceSchema, Self)> {
        if let Some(schema) = fixed_json_schema {
            return Ok((
                SourceSchema::Exact(Arc::clone(&schema)),
                Self::FixedJson(schema),
            ));
        }
        let schema = if config.schema.is_empty() {
            SourceSchema::DynamicOrUnknown
        } else {
            SourceSchema::Exact(schema_from_spec(&config.schema)?)
        };
        Ok((schema, config.decoder(decoders)?))
    }

    fn decode(&self, payload: &[u8], config: &KafkaSourceConfig) -> Result<Batch> {
        let bounds = DecodeBounds::new(config.max_batch_rows, config.max_batch_bytes)?;
        match self {
            Self::Json(codec) => codec.decode(payload, &bounds, &config.schema),
            Self::FixedJson(schema) => decode_fixed_json_batch(payload, schema, &bounds),
            Self::Csv(codec) => codec.decode(payload, &bounds, &config.schema),
            Self::ArrowIpc(expected) => decode_arrow_ipc(payload, &bounds, expected.as_ref()),
            Self::Protobuf(codec) => codec.decode(payload, &bounds, &config.schema),
            Self::Custom(decoder) => decoder.decode(payload, &bounds, &config.schema),
        }
    }
}

fn decode_fixed_json_batch(
    payload: &[u8],
    schema: &SchemaRef,
    bounds: &DecodeBounds,
) -> Result<Batch> {
    let record = crate::fixed_json::decode(
        payload,
        schema,
        usize::try_from(bounds.max_rows).unwrap_or(usize::MAX),
        usize::try_from(bounds.max_bytes).unwrap_or(usize::MAX),
    )
    .map_err(|detail| fail("decode", detail))?;
    Batch::table(vec![record], BatchMetadata::default())
}

fn arrow_ipc_format_id() -> FormatIdentity {
    FormatIdentity::new(ARROW_IPC_FORMAT, ARROW_IPC_VERSION).expect("arrow_ipc identity is valid")
}

pub(super) fn decode_arrow_ipc_batches(
    payload: &[u8],
    expected_schema: Option<&SchemaRef>,
) -> Result<(Vec<RecordBatch>, usize, usize)> {
    let reader = ArrowIpcStreamReader::try_new(std::io::Cursor::new(payload), None)
        .map_err(|error| fail("decode", &format!("invalid Arrow IPC payload: {error}")))?;
    let schema = reader.schema();
    if let Some(expected) = expected_schema
        && schema != *expected
    {
        return Err(fail(
            "decode",
            "Arrow IPC payload schema does not match the declared Kafka schema",
        ));
    }
    let mut batches = Vec::new();
    let mut rows = 0_usize;
    let mut bytes = 0_usize;
    for item in reader {
        let record =
            item.map_err(|error| fail("decode", &format!("invalid Arrow IPC batch: {error}")))?;
        rows = rows.saturating_add(record.num_rows());
        bytes = bytes.saturating_add(record.get_array_memory_size());
        batches.push(record);
    }
    if batches.is_empty() {
        let empty = RecordBatch::new_empty(schema);
        bytes = empty.get_array_memory_size();
        batches.push(empty);
    }
    Ok((batches, rows, bytes))
}

fn decode_arrow_ipc(
    payload: &[u8],
    bounds: &DecodeBounds,
    expected_schema: Option<&SchemaRef>,
) -> Result<Batch> {
    let (batches, _, _) = decode_arrow_ipc_batches(payload, expected_schema)?;
    bounded_table_batch(&arrow_ipc_format_id(), batches, bounds, ARROW_IPC_FORMAT, 0)
}

fn encode_arrow_ipc_into(batch: &Batch, out: &mut Vec<u8>) -> Result<()> {
    let table = batch
        .table_payload()
        .map_err(|_| fail("encode", "Arrow IPC encodes table batches only"))?;
    let mut writer = ArrowIpcStreamWriter::try_new(out, table.schema().as_ref())
        .map_err(|error| fail("encode", &format!("Arrow IPC writer failed: {error}")))?;
    for record in table.batches() {
        writer
            .write(record)
            .map_err(|error| fail("encode", &format!("Arrow IPC write failed: {error}")))?;
    }
    writer
        .finish()
        .map_err(|error| fail("encode", &format!("Arrow IPC finish failed: {error}")))
}

/// Shared registry of trusted payload decoders for the custom Kafka format.
///
/// Decoders register under their [`FormatDecoder::identity`]; data-only
/// project options then name the identity to select one. The registry is
/// cheap to clone and registrations stay visible through every clone, so
/// a factory snapshotted into a plan still observes decoders registered
/// before the job opens. The built-in `json`, `csv`, and `protobuf`
/// format names are reserved and cannot be shadowed.
#[derive(Clone, Default)]
pub struct KafkaDecoderRegistry {
    decoders: Arc<std::sync::RwLock<BTreeMap<FormatIdentity, Arc<dyn FormatDecoder>>>>,
}

impl std::fmt::Debug for KafkaDecoderRegistry {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let decoders = self
            .decoders
            .read()
            .expect("the decoder registry lock is never poisoned by debugging");
        formatter
            .debug_struct("KafkaDecoderRegistry")
            .field("identities", &decoders.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl KafkaDecoderRegistry {
    /// Registers one decoder under its identity.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] when the identity shadows
    /// a built-in format name, or [`CalcFlowError::Conflict`] when the
    /// identity is already registered.
    ///
    /// # Panics
    ///
    /// Never in practice; the `expect` documents that the registry lock can
    /// only be poisoned by a panic while held, which registration itself
    /// never triggers.
    pub fn register(&self, decoder: Arc<dyn FormatDecoder>) -> Result<()> {
        let identity = decoder.identity();
        if matches!(
            identity.name.as_ref(),
            "json" | "csv" | ARROW_IPC_FORMAT | "protobuf" | "custom"
        ) {
            return Err(CalcFlowError::InvalidArgument {
                field: "decoder".into(),
                message: format!(
                    "decoder name {:?} shadows a built-in kafka payload format",
                    identity.name
                ),
            });
        }
        let mut decoders = self
            .decoders
            .write()
            .expect("the decoder registry lock is never poisoned by registration");
        if decoders.insert(identity.clone(), decoder).is_some() {
            return Err(CalcFlowError::Conflict {
                resource: "kafka decoder".into(),
                key: format!("{}/{}", identity.name, identity.version),
            });
        }
        Ok(())
    }

    /// Resolves one registered decoder by identity.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] naming the identity when
    /// no decoder is registered for it.
    ///
    /// # Panics
    ///
    /// Never in practice; the `expect` documents that the registry lock can
    /// only be poisoned by a panic while held, which resolution itself
    /// never triggers.
    pub fn resolve(&self, identity: &FormatIdentity) -> Result<Arc<dyn FormatDecoder>> {
        self.decoders
            .read()
            .expect("the decoder registry lock is never poisoned by resolution")
            .get(identity)
            .cloned()
            .ok_or_else(|| CalcFlowError::InvalidArgument {
                field: "decoder".into(),
                message: format!(
                    "no kafka decoder registered for {}/{}",
                    identity.name, identity.version
                ),
            })
    }
}

type PartitionOffsets = BTreeMap<i32, i64>;

struct PendingOffsetLookup {
    cancel: calc_flow::CancellationToken,
    task: tokio::task::JoinHandle<Result<Option<PartitionOffsets>>>,
}

impl Drop for PendingOffsetLookup {
    fn drop(&mut self) {
        self.cancel.cancel();
        self.task.abort();
    }
}

/// The Kafka source over an explicit partition assignment.
pub struct KafkaSource {
    capabilities: SourceCapabilities,
    config: KafkaSourceConfig,
    decoder: Option<KafkaDecoder>,
    avro: Option<avro::Source>,
    consumer: Arc<StreamConsumer>,
    offsets: BTreeMap<i32, i64>,
    sequence: u64,
    ready_batching: Option<ReadyBatching>,
    pending_offsets: Option<PendingOffsetLookup>,
}

impl KafkaSource {
    /// Builds the source with no custom decoders and freezes its
    /// capabilities.
    ///
    /// # Errors
    ///
    /// Returns the configuration error for invalid bounds, schema, or
    /// protobuf descriptors, or the Kafka error when the consumer cannot
    /// be created. The custom payload format requires
    /// [`KafkaSource::with_decoders`].
    pub fn new(config: KafkaSourceConfig) -> Result<Self> {
        Self::with_decoders(config, &KafkaDecoderRegistry::default())
    }

    /// Builds the source over one shared custom decoder registry and
    /// freezes its capabilities.
    ///
    /// # Errors
    ///
    /// Returns the configuration error for invalid bounds, schema, or
    /// protobuf descriptors, the resolution error when the custom format
    /// names an unregistered decoder, or the Kafka error when the consumer
    /// cannot be created.
    pub fn with_decoders(
        config: KafkaSourceConfig,
        decoders: &KafkaDecoderRegistry,
    ) -> Result<Self> {
        Self::with_decoders_and_password(
            KafkaSourceSettings {
                config,
                fixed_json_schema: None,
                ready_batching: None,
                fetch_queue_options: Vec::new(),
                avro: None,
            },
            decoders,
            None,
            None,
        )
    }

    fn with_decoders_and_password(
        settings: KafkaSourceSettings,
        decoders: &KafkaDecoderRegistry,
        password: Option<&SecretHandle>,
        avro: Option<avro::Source>,
    ) -> Result<Self> {
        let client = settings.client_config(password)?;
        let KafkaSourceSettings {
            config,
            fixed_json_schema,
            ready_batching,
            ..
        } = settings;
        let bounds = DecodeBounds::new(config.max_batch_rows, config.max_batch_bytes)?;
        let (schema, decoder) =
            Self::source_decoder(&config, decoders, fixed_json_schema, avro.as_ref())?;
        let explicit_offsets =
            avro.is_some() || ready_batching.is_some() || config.partitions.len() > 1;
        let consumer = kafka_source_consumer(client, explicit_offsets)?;
        let source = Self {
            capabilities: source_capabilities(schema, bounds),
            config,
            decoder,
            avro,
            consumer: Arc::new(consumer),
            offsets: BTreeMap::new(),
            sequence: 0,
            ready_batching,
            pending_offsets: None,
        };
        if !explicit_offsets {
            source
                .assign_partitions(None)
                .map_err(|error| fail("open", &format!("partition assignment failed: {error}")))?;
        }
        Ok(source)
    }

    fn source_decoder(
        config: &KafkaSourceConfig,
        decoders: &KafkaDecoderRegistry,
        fixed_json_schema: Option<SchemaRef>,
        avro: Option<&avro::Source>,
    ) -> Result<(SourceSchema, Option<KafkaDecoder>)> {
        if let Some(source) = avro {
            return Ok((SourceSchema::Exact(Arc::clone(source.schema())), None));
        }
        let (schema, decoder) = KafkaDecoder::prepare(config, decoders, fixed_json_schema)?;
        Ok((schema, Some(decoder)))
    }

    fn assign_partitions(
        &self,
        resume: Option<&BTreeMap<i32, i64>>,
    ) -> rdkafka::error::KafkaResult<()> {
        let mut assignment = TopicPartitionList::new();
        for partition in &self.config.partitions {
            let offset = match resume.and_then(|offsets| offsets.get(partition).copied()) {
                Some(offset) => Offset::Offset(offset),
                None => match self.config.auto_offset_reset {
                    KafkaOffsetReset::Earliest => Offset::Beginning,
                    KafkaOffsetReset::Latest => Offset::End,
                },
            };
            assignment.add_partition_offset(&self.config.topic, *partition, offset)?;
        }
        self.consumer.assign(&assignment)
    }

    fn cursor_from_offsets(&self) -> Result<Cursor> {
        kafka_cursor(&self.offsets, self.sequence)
    }

    fn start_offset_lookup(
        &mut self,
        resume: Option<PartitionOffsets>,
        tolerate_unavailable: bool,
    ) {
        let consumer = Arc::clone(&self.consumer);
        let config = self.config.clone();
        let cancel = calc_flow::CancellationToken::new();
        let cancelled = cancel.clone();
        let task = tokio::task::spawn_blocking(move || {
            fetch_partition_offsets(
                &consumer,
                &config,
                resume.as_ref(),
                &cancelled,
                tolerate_unavailable,
            )
        });
        self.pending_offsets = Some(PendingOffsetLookup { cancel, task });
    }

    async fn finish_offset_lookup(&mut self) -> Result<Option<PartitionOffsets>> {
        let task = &mut self
            .pending_offsets
            .as_mut()
            .expect("offset lookup started")
            .task;
        let result = task.await;
        self.pending_offsets = None;
        result.map_err(|error| {
            fail(
                "open",
                &format!("partition offset lookup could not complete: {error}"),
            )
        })?
    }

    async fn poll_initial_offsets(&mut self) -> Result<bool> {
        if self.pending_offsets.is_none() {
            self.start_offset_lookup(None, true);
        }
        let Ok(result) = tokio::time::timeout(POLL_TIMEOUT, self.finish_offset_lookup()).await
        else {
            return Ok(false);
        };
        let Some(offsets) = result? else {
            tokio::time::sleep(POLL_TIMEOUT).await;
            return Ok(false);
        };
        self.assign_partitions(Some(&offsets))
            .map_err(|error| fail("open", &error.to_string()))?;
        self.offsets = offsets;
        Ok(true)
    }

    async fn settle_pending_offsets(&mut self) {
        if let Some(pending) = &mut self.pending_offsets {
            pending.cancel.cancel();
            pending.task.abort();
            let _ = (&mut pending.task).await;
            self.pending_offsets = None;
        }
    }

    fn refresh_assigned_positions(&mut self) -> Result<()> {
        let positions = self
            .consumer
            .position()
            .map_err(|error| fail("poll", &error.to_string()))?;
        let mut offsets = BTreeMap::new();
        for element in positions.elements_for_topic(&self.config.topic) {
            let offset = match element.offset() {
                Offset::Offset(offset) if offset >= 0 => offset,
                _ => {
                    return Err(fail(
                        "poll",
                        "Kafka did not resolve every assigned partition position",
                    ));
                }
            };
            offsets.insert(element.partition(), offset);
        }
        let expected = self.config.partitions.clone();
        let actual = offsets.keys().copied().collect::<Vec<_>>();
        if actual != expected {
            return Err(fail(
                "poll",
                "Kafka position set does not match the frozen assignment",
            ));
        }
        self.offsets = offsets;
        Ok(())
    }

    async fn open_ordinary(&mut self, cursor: Option<Cursor>) -> Result<()> {
        self.settle_pending_offsets().await;
        if let Some(cursor) = cursor {
            let (resume, sequence) = self.state_from_cursor(&cursor)?;
            self.assign_partitions(Some(&resume))
                .map_err(|error| fail("open", &error.to_string()))?;
            self.offsets = resume;
            self.sequence = sequence;
        } else {
            self.open_ordinary_initial()?;
        }
        if let Some(decoder) = &mut self.avro {
            decoder.reset();
        }
        Ok(())
    }

    fn open_ordinary_initial(&mut self) -> Result<()> {
        if self.config.partitions.len() > 1 {
            self.consumer
                .unassign()
                .map_err(|error| fail("open", &error.to_string()))?;
        } else if self.avro.is_some() {
            self.assign_partitions(None)
                .map_err(|error| fail("open", &error.to_string()))?;
        } else {
            return Ok(());
        }
        self.offsets.clear();
        self.sequence = 0;
        Ok(())
    }

    fn ordinary_decoder(&self) -> &KafkaDecoder {
        self.decoder
            .as_ref()
            .expect("ordinary Kafka source has its synchronous decoder")
    }

    fn ordinary_event(
        &mut self,
        message: &rdkafka::message::BorrowedMessage<'_>,
    ) -> Result<SourceEvent> {
        let partition = message.partition();
        let offset = message.offset();
        let payload = message.payload().unwrap_or_default();
        let batch = self
            .ordinary_decoder()
            .decode(payload, &self.config)
            .map_err(|error| decode_failure(&self.config.topic, partition, offset, error))?;
        self.admit_ordinary(&batch, partition, offset)
    }

    fn admit_ordinary(
        &mut self,
        batch: &Batch,
        partition: i32,
        offset: i64,
    ) -> Result<SourceEvent> {
        self.advance_ordinary_offset(partition, offset)?;
        let cursor = self.cursor_from_offsets()?;
        let batch = batch.with_metadata(self.ordinary_metadata(partition, offset)?);
        Ok(SourceEvent::Data { batch, cursor })
    }

    async fn avro_ready_event(&mut self) -> Result<SourceEvent> {
        let avro = self
            .avro
            .as_mut()
            .expect("avro ready batching requires an avro source");
        let batching = self
            .ready_batching
            .as_mut()
            .expect("avro ready batching requires ready_batching");
        batching.next_avro(&self.consumer, avro, &self.config).await
    }

    async fn avro_event(&mut self) -> Result<SourceEvent> {
        let Some(decoder) = &mut self.avro else {
            return Err(fail("poll", "Avro source decoder is absent"));
        };
        decoder.fail_if_poisoned()?;
        if !decoder.is_pending() {
            let Some(message) = poll_borrowed_message(&self.consumer).await? else {
                return Ok(SourceEvent::Idle);
            };
            if let Some((batch, partition, offset)) =
                decoder.try_decode_borrowed(&message, &self.config.topic)?
            {
                return self.admit_ordinary(&batch, partition, offset);
            }
        }
        // With a buffered value, dropping this poll cannot skip a record or
        // complete a request after close. No offset is built before decode.
        let (batch, partition, offset) = decoder.decode_pending(&self.config.topic).await?;
        self.admit_ordinary(&batch, partition, offset)
    }

    async fn next_single_message(&mut self) -> Result<SourceEvent> {
        if self.avro.is_some() {
            return self.avro_event().await;
        }
        let consumer = Arc::clone(&self.consumer);
        match poll_borrowed_message(&consumer).await? {
            Some(message) => self.ordinary_event(&message),
            None => Ok(SourceEvent::Idle),
        }
    }

    fn advance_ordinary_offset(&mut self, partition: i32, offset: i64) -> Result<()> {
        let next = offset
            .checked_add(1)
            .ok_or_else(|| fail("poll", "Kafka offset exhausted i64"))?;
        if self.config.partitions.len() == 1 && self.offsets.is_empty() {
            self.refresh_assigned_positions()?;
        }
        self.offsets.insert(partition, next);
        self.sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| fail("poll", "Kafka cursor sequence exhausted u64"))?;
        Ok(())
    }

    fn ordinary_metadata(&self, partition: i32, offset: i64) -> Result<BatchMetadata> {
        BatchMetadata::new(
            "kafka",
            self.sequence,
            BTreeMap::from([
                ("topic".into(), Value::String(self.config.topic.clone())),
                ("partition".into(), Value::from(partition)),
                ("offset".into(), Value::from(offset)),
            ]),
        )
    }

    // Cursor validation intentionally fails each malformed durable field at the
    // boundary before any consumer state changes.
    // #lizard forgives
    fn state_from_cursor(&self, cursor: &Cursor) -> Result<(BTreeMap<i32, i64>, u64)> {
        let sequence = cursor
            .payload()
            .get("sequence")
            .and_then(Value::as_u64)
            .ok_or_else(|| fail("open", "Kafka cursor sequence is missing"))?;
        if cursor.order() != sequence.to_be_bytes() {
            return Err(fail(
                "open",
                "Kafka cursor order does not match its sequence",
            ));
        }
        let entries = cursor
            .payload()
            .get("offsets")
            .and_then(Value::as_object)
            .ok_or_else(|| fail("open", "Kafka cursor partition offsets are missing"))?;
        let offsets = entries
            .iter()
            .map(|(partition, offset)| {
                let partition = partition
                    .parse::<i32>()
                    .map_err(|_| fail("open", "Kafka cursor partition is not an i32"))?;
                let offset = offset
                    .as_i64()
                    .filter(|offset| *offset >= 0)
                    .ok_or_else(|| fail("open", "Kafka cursor offset is not non-negative"))?;
                Ok((partition, offset))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        let expected = self.config.partitions.clone();
        let actual = offsets.keys().copied().collect::<Vec<_>>();
        if actual != expected {
            return Err(fail(
                "open",
                "Kafka cursor partition set does not match the frozen assignment",
            ));
        }
        Ok((offsets, sequence))
    }
}

fn kafka_source_consumer(
    mut client: ClientConfig,
    explicit_offsets: bool,
) -> Result<StreamConsumer> {
    client.set("group.id", "calc-flow-kafka-source");
    client.set("enable.auto.commit", "false");
    // Initial assignment chooses Beginning, End, or an explicit offset.
    // An out-of-range seek from a saved cursor must always fail.
    client.set("auto.offset.reset", "error");
    if explicit_offsets {
        client.set("enable.auto.offset.store", "false");
    }
    client.set("enable.partition.eof", "false");
    client
        .create()
        .map_err(|error| fail("open", &error.to_string()))
}

fn fetch_partition_offsets(
    consumer: &StreamConsumer,
    config: &KafkaSourceConfig,
    resume: Option<&PartitionOffsets>,
    cancel: &calc_flow::CancellationToken,
    tolerate_unavailable: bool,
) -> Result<Option<PartitionOffsets>> {
    let mut offsets = BTreeMap::new();
    for &partition in &config.partitions {
        if cancel.is_cancelled() {
            return Err(fail("open", "partition offset lookup cancelled"));
        }
        let result = consumer.fetch_watermarks(&config.topic, partition, Duration::from_secs(5));
        let (low, high) = match result {
            Ok(bounds) => bounds,
            Err(error) if tolerate_unavailable && retryable_offset_lookup(&error) => {
                return Ok(None);
            }
            Err(error) => {
                return Err(fail(
                    "open",
                    &format!("partition {partition} offset lookup failed: {error}"),
                ));
            }
        };
        let offset = checked_start_offset(config.auto_offset_reset, resume, partition, low, high)?;
        offsets.insert(partition, offset);
    }
    Ok(Some(offsets))
}

fn checked_start_offset(
    reset: KafkaOffsetReset,
    resume: Option<&PartitionOffsets>,
    partition: i32,
    low: i64,
    high: i64,
) -> Result<i64> {
    let reset = match reset {
        KafkaOffsetReset::Earliest => low,
        KafkaOffsetReset::Latest => high,
    };
    let offset = resume.map_or(reset, |offsets| offsets[&partition]);
    if low < 0 || !(low..=high).contains(&offset) {
        return Err(fail(
            "open",
            &format!(
                "partition {partition} offset {offset} is outside the retained range [{low}, {high}]"
            ),
        ));
    }
    Ok(offset)
}

fn kafka_cursor(offsets: &BTreeMap<i32, i64>, sequence: u64) -> Result<Cursor> {
    Cursor::unbound(
        sequence.to_be_bytes().to_vec(),
        BTreeMap::from([
            (
                "offsets".into(),
                Value::Object(
                    offsets
                        .iter()
                        .map(|(partition, offset)| (partition.to_string(), Value::from(*offset)))
                        .collect(),
                ),
            ),
            ("sequence".into(), Value::from(sequence)),
        ]),
    )
}

async fn poll_borrowed_message(
    consumer: &StreamConsumer,
) -> Result<Option<rdkafka::message::BorrowedMessage<'_>>> {
    match tokio::time::timeout(POLL_TIMEOUT, consumer.recv()).await {
        Err(_) => Ok(None),
        Ok(Ok(message)) => Ok(Some(message)),
        // Keep the job alive while a broker is down or restarting.
        Ok(Err(error)) if is_transient_transport_error(&error) => Ok(None),
        Ok(Err(error)) => Err(fail("poll", &error.to_string())),
    }
}

/// Whether a poll error reflects a broker outage rather than a
/// protocol failure.
fn is_transient_transport_error(error: &KafkaError) -> bool {
    matches!(
        error.rdkafka_error_code(),
        Some(RDKafkaErrorCode::BrokerTransportFailure | RDKafkaErrorCode::AllBrokersDown,)
    )
}

fn retryable_offset_lookup(error: &KafkaError) -> bool {
    use rdkafka::types::RDKafkaErrorCode;

    is_transient_transport_error(error)
        || matches!(
            error.rdkafka_error_code(),
            Some(
                RDKafkaErrorCode::OperationTimedOut
                    | RDKafkaErrorCode::RequestTimedOut
                    | RDKafkaErrorCode::LeaderNotAvailable
                    | RDKafkaErrorCode::NotLeaderForPartition
            )
        )
}

fn source_capabilities(schema: SourceSchema, bounds: DecodeBounds) -> SourceCapabilities {
    SourceCapabilities {
        replay_positioning: calc_flow::ReplayPositioning::ExactPauseReportAndSeek,
        delivery: calc_flow::SourceDeliveryCapability::Lossless,
        max_batch_rows: usize::try_from(bounds.max_rows).unwrap_or(usize::MAX),
        max_batch_bytes: usize::try_from(bounds.max_bytes).unwrap_or(usize::MAX),
        schema,
        native_watermarks: calc_flow::NativeWatermarkCapability::NeverEmits,
    }
}

#[async_trait]
impl StreamSource for KafkaSource {
    fn capabilities(&self) -> SourceCapabilities {
        self.capabilities.clone()
    }

    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        if self.ready_batching.is_none() {
            return self.open_ordinary(cursor).await;
        }
        let restoring = cursor.is_some();
        let (mut resume, sequence) = cursor
            .as_ref()
            .map(|cursor| self.state_from_cursor(cursor))
            .transpose()?
            .unwrap_or_default();
        let resolve_offsets = self.config.partitions.len() > 1;
        if resolve_offsets {
            self.settle_pending_offsets().await;
            self.start_offset_lookup(restoring.then_some(resume), false);
            resume = self
                .finish_offset_lookup()
                .await?
                .ok_or_else(|| fail("open", "Kafka did not resolve partition offsets"))?;
        }
        self.assign_partitions((restoring || resolve_offsets).then_some(&resume))
            .map_err(|error| fail("open", &error.to_string()))?;
        self.ready_batching
            .as_mut()
            .expect("ready batching is enabled")
            .reset(resume, sequence);
        if let Some(decoder) = &mut self.avro {
            decoder.reset();
        }
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        if self.avro.is_some() && self.ready_batching.is_some() {
            return self.avro_ready_event().await.map(Some);
        }
        if let Some(batching) = &mut self.ready_batching {
            let decoder = self
                .decoder
                .as_ref()
                .expect("ready batching uses a synchronous decoder");
            return batching
                .next(&self.consumer, decoder, &self.config)
                .await
                .map(Some);
        }
        if self.config.partitions.len() > 1
            && self.offsets.is_empty()
            && !self.poll_initial_offsets().await?
        {
            return Ok(Some(SourceEvent::Idle));
        }
        self.next_single_message().await.map(Some)
    }

    async fn close(&mut self) -> Result<()> {
        self.settle_pending_offsets().await;
        if let Some(decoder) = &mut self.avro {
            decoder.reset();
            self.consumer
                .unassign()
                .map_err(|error| fail("close", &error.to_string()))?;
        }
        Ok(())
    }
}

/// Validates that recovery evidence names this sink's transactional ID.
///
/// # Errors
///
/// Returns the connector error when the evidence names a foreign
/// transactional ID or omits it entirely.
pub fn validate_recovery_evidence(expected: &str, evidence: &JsonMap) -> Result<()> {
    match evidence.get("transactional_id").and_then(Value::as_str) {
        Some(recorded) if recorded == expected => Ok(()),
        Some(recorded) => Err(fail(
            "recover",
            &format!(
                "recovery evidence names transactional ID {recorded:?}, not this sink's {expected:?}"
            ),
        )),
        None => Err(fail(
            "recover",
            "recovery evidence is missing the transactional ID",
        )),
    }
}

/// Derives the stable, secret-free transactional ID for one sink.
///
/// # Errors
///
/// Never; the marker return keeps the signature future-proof.
pub fn transactional_id(pipeline: &str, output: &str) -> String {
    let digest = Sha256::digest(format!("{pipeline}/{output}").as_bytes());
    format!("calc-flow-{}", hex::encode(&digest[..8]))
}

/// Data-only configuration for one transactional Kafka sink.
#[derive(Clone, Debug)]
pub struct KafkaSinkConfig {
    /// Comma-separated bootstrap broker list.
    pub bootstrap_servers: String,
    /// Transport security shared by producers and recovery clients.
    pub security: KafkaSecurityConfig,
    /// Target topic.
    pub topic: String,
    /// Dedicated, one-partition compacted epoch-ledger topic.
    pub ledger_topic: String,
    /// Stable transactional ID owner; derived from pipeline and output
    /// identity by the factory, never from secrets.
    pub transactional_id: String,
    /// Payload wire format.
    pub format: KafkaFormat,
    /// Maximum source rows staged in one epoch.
    pub max_epoch_rows: u64,
    /// Maximum encoded record bytes staged in one epoch.
    pub max_epoch_bytes: u64,
}

struct KafkaSinkSettings {
    config: KafkaSinkConfig,
    transactional: bool,
    producer_options: Vec<(&'static str, String)>,
}

fn parse_producer_u64_options(options: &JsonMap) -> Result<Vec<(&'static str, String)>> {
    let mut parsed = Vec::new();
    for (key, min, max) in PRODUCER_U64_OPTIONS {
        if let Some(value) = u64_option(options, key)? {
            if !(min..=max).contains(&value) {
                return Err(CalcFlowError::InvalidArgument {
                    field: key.into(),
                    message: format!("option must be an integer from {min} through {max}"),
                });
            }
            parsed.push((key, value.to_string()));
        }
    }
    Ok(parsed)
}

fn parse_producer_str_option(
    options: &JsonMap,
    key: &'static str,
    allowed: &[&str],
) -> Result<Option<String>> {
    let Some(value) = options.get(key) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(text) = value.as_str() else {
        return Err(CalcFlowError::InvalidArgument {
            field: key.into(),
            message: "option must be a string".into(),
        });
    };
    if !allowed.contains(&text) {
        return Err(CalcFlowError::InvalidArgument {
            field: key.into(),
            message: format!("option must be one of {}", allowed.join(", ")),
        });
    }
    Ok(Some(text.to_owned()))
}

fn parse_producer_options(
    options: &JsonMap,
    transactional: bool,
) -> Result<Vec<(&'static str, String)>> {
    let mut parsed = parse_producer_u64_options(options)?;
    if let Some(codec) = parse_producer_str_option(
        options,
        COMPRESSION_CODEC_OPTION,
        &["none", "gzip", "snappy", "lz4"],
    )? {
        parsed.push((COMPRESSION_CODEC_OPTION, codec));
    }
    if let Some(acks) = parse_producer_str_option(options, ACKS_OPTION, &["0", "1", "all"])? {
        if transactional && acks != "all" {
            return Err(CalcFlowError::InvalidArgument {
                field: ACKS_OPTION.into(),
                message: "transactional Kafka sinks require acks=all".into(),
            });
        }
        parsed.push((ACKS_OPTION, acks));
    }
    Ok(parsed)
}

impl KafkaSinkSettings {
    fn from_options(options: &JsonMap) -> Result<Self> {
        reject_source_only_sink_options(options)?;
        let transactional = bool_option(options, TRANSACTIONAL_OPTION)?.unwrap_or(true);
        let producer_options = parse_producer_options(options, transactional)?;
        let (ledger_topic, tid) = if transactional {
            let pipeline = required_string(options, "pipeline")?;
            let output = required_string(options, "output")?;
            (
                required_string(options, "ledger_topic")?,
                transactional_id(&pipeline, &output),
            )
        } else {
            (String::new(), String::new())
        };
        let config = KafkaSinkConfig {
            bootstrap_servers: required_string(options, "bootstrap_servers")?,
            security: KafkaSecurityConfig::from_options(options)?,
            topic: required_string(options, "topic")?,
            ledger_topic,
            transactional_id: tid,
            format: parse_sink_format(options)?,
            max_epoch_rows: positive_kafka_option(options, "max_epoch_rows", 1_000_000)?,
            max_epoch_bytes: positive_kafka_option(options, "max_epoch_bytes", 256 * 1024 * 1024)?,
        };
        Ok(Self {
            config,
            transactional,
            producer_options,
        })
    }
}

fn reject_source_only_sink_options(options: &JsonMap) -> Result<()> {
    for (key, _, _) in FETCH_QUEUE_OPTIONS {
        if options.contains_key(key) {
            return Err(CalcFlowError::InvalidArgument {
                field: key.into(),
                message: "option is available for Kafka sources only".into(),
            });
        }
    }
    if options.contains_key(MESSAGE_LIMIT_OPTION) {
        return Err(CalcFlowError::InvalidArgument {
            field: MESSAGE_LIMIT_OPTION.into(),
            message: "option is available for Kafka sources only".into(),
        });
    }
    if options.contains_key(DECODE_CONCURRENCY_OPTION) {
        return Err(CalcFlowError::InvalidArgument {
            field: DECODE_CONCURRENCY_OPTION.into(),
            message: "option is available for Kafka sources only".into(),
        });
    }
    if options.contains_key("transactional_id") {
        return Err(CalcFlowError::InvalidArgument {
            field: "transactional_id".into(),
            message: "transactional IDs are derived from pipeline and output identity".into(),
        });
    }
    Ok(())
}

impl KafkaSinkConfig {
    /// Parses the sink configuration from connector options.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] naming the offending
    /// option for a missing or malformed value.
    pub fn from_options(options: &JsonMap) -> Result<Self> {
        KafkaSinkSettings::from_options(options).map(|settings| settings.config)
    }
}

/// The shared rejection of the source-only payload formats, kept in one
/// place so sink validation and sink encoding cannot drift apart.
const SINK_FORMAT_MESSAGE: &str =
    "protobuf and custom payloads decode from Kafka only; sinks encode json, csv, and arrow_ipc";

/// Guards one parsed format against the source-only codecs.
fn ensure_sink_format(format: KafkaFormat) -> Result<()> {
    if matches!(format, KafkaFormat::Protobuf | KafkaFormat::Custom) {
        return Err(CalcFlowError::InvalidArgument {
            field: "format".into(),
            message: SINK_FORMAT_MESSAGE.into(),
        });
    }
    Ok(())
}

/// Parses the sink payload format, rejecting the source-only codecs.
fn parse_sink_format(options: &JsonMap) -> Result<KafkaFormat> {
    if matches!(
        options.get("format").and_then(Value::as_str),
        Some(avro::FORMAT)
    ) || options.contains_key(avro::OPTION)
    {
        return Err(CalcFlowError::InvalidArgument {
            field: avro::OPTION.into(),
            message: "Avro and its schema registry apply to Kafka sources only".into(),
        });
    }
    if options.contains_key(FIXED_JSON_SCHEMA_OPTION) {
        return Err(CalcFlowError::InvalidArgument {
            field: FIXED_JSON_SCHEMA_OPTION.into(),
            message: "option applies to Kafka sources only".into(),
        });
    }
    let format = KafkaFormat::parse(&required_string(options, "format")?)?;
    ensure_sink_format(format)?;
    Ok(format)
}

/// Encodes one batch into a reusable sink buffer for its format.
fn encode_kafka_payload_into(format: KafkaFormat, batch: &Batch, out: &mut Vec<u8>) -> Result<()> {
    use calc_flow::FormatEncoder as _;
    out.clear();
    match format {
        KafkaFormat::Json => {
            JsonLinesCodec::new(json_lines::IDENTITY_VERSION)?.encode_into(batch, out, false)
        }
        KafkaFormat::Csv => {
            let encoded = CsvCodec::new(csv::IDENTITY_VERSION, true)?.encode(batch)?;
            out.extend_from_slice(&encoded);
            Ok(())
        }
        KafkaFormat::ArrowIpc => encode_arrow_ipc_into(batch, out),
        KafkaFormat::Protobuf | KafkaFormat::Custom => Err(fail("encode", SINK_FORMAT_MESSAGE)),
    }
}

/// Encodes one batch into the sink payload for its format.
#[cfg(test)]
fn encode_kafka_payload(format: KafkaFormat, batch: &Batch) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    encode_kafka_payload_into(format, batch, &mut out)?;
    Ok(out)
}

fn kafka_format_name(format: KafkaFormat) -> &'static str {
    match format {
        KafkaFormat::Json => "json",
        KafkaFormat::Csv => "csv",
        KafkaFormat::ArrowIpc => ARROW_IPC_FORMAT,
        KafkaFormat::Protobuf => "protobuf",
        KafkaFormat::Custom => "custom",
    }
}

fn kafka_schema_hash(format: KafkaFormat, schema: Option<&arrow::datatypes::Schema>) -> String {
    let fields = schema
        .map(|schema| {
            schema
                .fields()
                .iter()
                .map(|field| {
                    (
                        field.name(),
                        format!("{:?}", field.data_type()),
                        field.is_nullable(),
                        field.metadata().iter().collect::<BTreeMap<_, _>>(),
                    )
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let metadata = schema.map(|schema| schema.metadata().iter().collect::<BTreeMap<_, _>>());
    let bytes = serde_json::to_vec(&(kafka_format_name(format), fields, metadata))
        .expect("data-only Kafka schema identity serializes");
    crate::evidence::sha256_hex(&bytes)
}

fn positive_kafka_option(options: &JsonMap, key: &str, default: u64) -> Result<u64> {
    let value = u64_option(options, key)?.unwrap_or(default);
    if value == 0 {
        Err(CalcFlowError::InvalidArgument {
            field: key.into(),
            message: "option must be greater than zero".into(),
        })
    } else {
        Ok(value)
    }
}

/// Parses and normalizes the explicit partition assignment.
fn parse_kafka_bounds(options: &JsonMap) -> Result<(u64, u64)> {
    Ok((
        positive_kafka_option(options, "max_batch_rows", 8192)?,
        positive_kafka_option(options, "max_batch_bytes", 8 * 1024 * 1024)?,
    ))
}

fn parse_kafka_endpoint(options: &JsonMap) -> Result<(String, String, KafkaFormat)> {
    Ok((
        required_string(options, "bootstrap_servers")?,
        required_string(options, "topic")?,
        KafkaFormat::parse(&required_string(options, "format")?)?,
    ))
}

fn parse_partitions(options: &JsonMap) -> Result<Vec<i32>> {
    let partitions = match options.get("partitions") {
        None => vec![0],
        Some(Value::Array(values)) => values
            .iter()
            .map(|value| {
                value
                    .as_i64()
                    .and_then(|entry| i32::try_from(entry).ok())
                    .ok_or_else(|| CalcFlowError::InvalidArgument {
                        field: "partitions".into(),
                        message: "partition entries must be integers".into(),
                    })
            })
            .collect::<Result<Vec<_>>>()?,
        Some(_) => {
            return Err(CalcFlowError::InvalidArgument {
                field: "partitions".into(),
                message: "partitions must be an integer array".into(),
            });
        }
    };
    if partitions.is_empty() {
        return Err(CalcFlowError::InvalidArgument {
            field: "partitions".into(),
            message: "at least one partition must be assigned".into(),
        });
    }
    let mut sorted = partitions;
    sorted.sort_unstable();
    sorted.dedup();
    Ok(sorted)
}

/// Parses the data-only reset-offset vocabulary.
fn parse_offset_reset(options: &JsonMap) -> Result<KafkaOffsetReset> {
    match options.get("auto_offset_reset").and_then(Value::as_str) {
        None | Some("earliest") => Ok(KafkaOffsetReset::Earliest),
        Some("latest") => Ok(KafkaOffsetReset::Latest),
        Some(other) => Err(CalcFlowError::InvalidArgument {
            field: "auto_offset_reset".into(),
            message: format!("unsupported reset offset {other:?}"),
        }),
    }
}

/// Parses the optional explicit schema field list.
fn parse_kafka_schema(options: &JsonMap) -> Result<Vec<ArrowFieldSpec>> {
    match options.get("schema") {
        None => Ok(Vec::new()),
        Some(value) => {
            serde_json::from_value::<Vec<ArrowFieldSpec>>(value.clone()).map_err(|error| {
                CalcFlowError::InvalidArgument {
                    field: "schema".into(),
                    message: format!("schema must be a field list: {error}"),
                }
            })
        }
    }
}

fn require_single_message_limit(options: &JsonMap) -> Result<()> {
    if message_limit(options)? > 1 {
        return Err(ready_batch::option_error(
            "values above 1 require a compiled project source binding",
        ));
    }
    Ok(())
}

fn parse_fixed_json_schema(
    options: &JsonMap,
    config: &KafkaSourceConfig,
) -> Result<Option<SchemaRef>> {
    match options.get(FIXED_JSON_SCHEMA_OPTION) {
        None | Some(Value::Bool(false)) => Ok(None),
        Some(Value::Bool(true)) => {
            if !matches!(config.format, KafkaFormat::Json) {
                return Err(CalcFlowError::InvalidArgument {
                    field: FIXED_JSON_SCHEMA_OPTION.into(),
                    message: "option requires the json payload format".into(),
                });
            }
            let names: BTreeSet<_> = config.schema.iter().map(|field| &field.name).collect();
            if names.is_empty() || names.len() != config.schema.len() {
                return Err(CalcFlowError::InvalidArgument {
                    field: "schema".into(),
                    message: "fixed JSON requires a nonempty schema with unique field names".into(),
                });
            }
            schema_from_spec(&config.schema).map(Some)
        }
        Some(_) => Err(CalcFlowError::InvalidArgument {
            field: FIXED_JSON_SCHEMA_OPTION.into(),
            message: "option must be a boolean".into(),
        }),
    }
}

/// Validates the format companion options against the parsed format.
fn parse_format_companions(
    options: &JsonMap,
    format: KafkaFormat,
    schema: &[ArrowFieldSpec],
) -> Result<(Option<String>, Option<String>, Option<FormatIdentity>)> {
    let (descriptor_set, message) = parse_protobuf_companions(options, format, schema)?;
    let decoder = parse_custom_companion(options, format)?;
    Ok((descriptor_set, message, decoder))
}

fn parse_protobuf_companions(
    options: &JsonMap,
    format: KafkaFormat,
    schema: &[ArrowFieldSpec],
) -> Result<(Option<String>, Option<String>)> {
    if !matches!(format, KafkaFormat::Protobuf) {
        reject_misplaced_option(options, "descriptor_set", "protobuf")?;
        reject_misplaced_option(options, "message", "protobuf")?;
        return Ok((None, None));
    }
    if schema.is_empty() {
        return Err(CalcFlowError::InvalidArgument {
            field: "schema".into(),
            message: "protobuf payloads require an explicit schema".into(),
        });
    }
    Ok((
        Some(required_string(options, "descriptor_set")?),
        Some(required_string(options, "message")?),
    ))
}

fn parse_custom_companion(
    options: &JsonMap,
    format: KafkaFormat,
) -> Result<Option<FormatIdentity>> {
    if !matches!(format, KafkaFormat::Custom) {
        reject_misplaced_option(options, "decoder", "custom")?;
        return Ok(None);
    }
    let decoder = options
        .get("decoder")
        .ok_or_else(|| CalcFlowError::InvalidArgument {
            field: "decoder".into(),
            message: "custom payloads require a decoder identity".into(),
        })?;
    let name = required_decoder_field(decoder, "name")?;
    let version = required_decoder_field(decoder, "version")?;
    Ok(Some(FormatIdentity::new(name, version)?))
}

fn reject_misplaced_option(options: &JsonMap, key: &str, format: &str) -> Result<()> {
    if options.contains_key(key) {
        return Err(CalcFlowError::InvalidArgument {
            field: key.into(),
            message: format!("option applies to the {format} payload format only"),
        });
    }
    Ok(())
}

fn required_decoder_field<'a>(decoder: &'a Value, key: &str) -> Result<&'a str> {
    decoder
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| CalcFlowError::InvalidArgument {
            field: "decoder".into(),
            message: format!("decoder identity requires a {key} string"),
        })
}

/// The transactional Kafka sink.
pub struct TransactionalKafkaSink {
    config: KafkaSinkConfig,
    password: Option<SecretHandle>,
    producer: PipelinedKafkaProducer,
    lifecycle: OnceLock<ProducerLifecycle>,
    init_inflight: Option<tokio::sync::oneshot::Receiver<std::result::Result<(), String>>>,
    active: bool,
    staged_rows: u64,
    staged: StagedEpochBuffer,
    encode_buf: Vec<u8>,
    pending_schema_hash: Option<String>,
    cached_schema_hash: Option<(SchemaRef, String)>,
}

const PREPARED_RECORDS_SEGMENT: &str = "records";

impl TransactionalKafkaSink {
    /// Builds the sink. [`TransactionalStreamSink::open`] fences stale producers.
    ///
    /// # Errors
    ///
    /// Returns the connector error when the producer cannot be created.
    pub fn new(config: KafkaSinkConfig) -> Result<Self> {
        Self::new_with_options(config, None, &[])
    }

    fn new_with_options(
        config: KafkaSinkConfig,
        password: Option<SecretHandle>,
        producer_options: &[(&'static str, String)],
    ) -> Result<Self> {
        let mut client = kafka_client_config(
            &config.bootstrap_servers,
            &config.security,
            password.as_ref(),
        )?;
        client.set("transactional.id", &config.transactional_id);
        client.set("enable.idempotence", "true");
        client.set("message.timeout.ms", "30000");
        client.set("transaction.timeout.ms", "60000");
        for (key, value) in producer_options {
            client.set(*key, value);
        }
        let producer = PipelinedKafkaProducer::new(&client)?;
        Ok(Self {
            config,
            password,
            producer,
            lifecycle: OnceLock::new(),
            init_inflight: None,
            active: false,
            staged_rows: 0,
            staged: StagedEpochBuffer::new(),
            encode_buf: Vec::new(),
            pending_schema_hash: None,
            cached_schema_hash: None,
        })
    }

    fn schema_hash_for(&mut self, schema: &SchemaRef) -> String {
        if let Some((cached, hash)) = &self.cached_schema_hash
            && Arc::ptr_eq(cached, schema)
        {
            return hash.clone();
        }
        let hash = kafka_schema_hash(self.config.format, Some(schema.as_ref()));
        self.cached_schema_hash = Some((Arc::clone(schema), hash.clone()));
        hash
    }

    fn validate_epoch_schema(&mut self, batch: &Batch) -> Result<String> {
        let table = batch
            .table_payload()
            .map_err(|_| fail("write", "the Kafka sink writes table batches only"))?;
        let schema_hash = self.schema_hash_for(table.schema());
        if self
            .pending_schema_hash
            .as_ref()
            .is_some_and(|pending| pending != &schema_hash)
        {
            return Err(fail(
                "write",
                "all batches in one epoch must use the same Arrow schema",
            ));
        }
        Ok(schema_hash)
    }

    fn check_epoch_bounds(&self, batch_rows: usize, payload_len: usize) -> Result<u64> {
        let rows = u64::try_from(batch_rows).unwrap_or(u64::MAX);
        let next_rows = self
            .staged_rows
            .checked_add(rows)
            .ok_or_else(|| fail("write", "Kafka epoch row count exhausted u64"))?;
        let next_bytes = self
            .staged
            .payload_bytes()
            .checked_add(u64::try_from(payload_len).unwrap_or(u64::MAX))
            .ok_or_else(|| fail("write", "Kafka epoch byte count exhausted u64"))?;
        if next_rows > self.config.max_epoch_rows {
            return Err(fail(
                "write",
                &format!(
                    "Kafka epoch row limit exceeded: {next_rows} > {}",
                    self.config.max_epoch_rows
                ),
            ));
        }
        if next_bytes > self.config.max_epoch_bytes {
            return Err(fail(
                "write",
                &format!(
                    "Kafka epoch byte limit exceeded: {next_bytes} > {}",
                    self.config.max_epoch_bytes
                ),
            ));
        }
        Ok(next_rows)
    }

    async fn write_ledger_marker(
        &self,
        epoch: calc_flow::Epoch,
        evidence: &JsonMap,
        operation: &str,
    ) -> Result<()> {
        let segment_sha256 = evidence
            .get("segment_sha256")
            .and_then(Value::as_str)
            .ok_or_else(|| fail(operation, "prepared segment hash is missing"))?;
        let schema_hash = evidence
            .get("schema_hash")
            .and_then(Value::as_str)
            .ok_or_else(|| fail(operation, "prepared schema hash is missing"))?;
        let payload = serde_json::to_vec(&BTreeMap::from([
            ("epoch", Value::from(epoch.as_u64())),
            (
                "transactional_id",
                Value::String(self.config.transactional_id.clone()),
            ),
            ("topic", Value::String(self.config.topic.clone())),
            (
                "format",
                Value::String(kafka_format_name(self.config.format).into()),
            ),
            ("schema_hash", Value::String(schema_hash.into())),
            ("segment_sha256", Value::String(segment_sha256.to_string())),
        ]))
        .map_err(|error| fail(operation, &error.to_string()))?;
        self.producer
            .enqueue_keyed_partition(
                &self.config.ledger_topic,
                0,
                self.config.transactional_id.as_bytes(),
                &payload,
                operation,
            )
            .await?;
        self.producer.drain(operation).await
    }

    // The ledger scan is one bounded protocol state machine; splitting its
    // termination branches would obscure which Kafka event closes recovery.
    // #lizard forgives
    async fn latest_ledger_marker(&self) -> Result<Option<KafkaLedgerMarker>> {
        let mut client = kafka_client_config(
            &self.config.bootstrap_servers,
            &self.config.security,
            self.password.as_ref(),
        )?;
        client.set(
            "group.id",
            format!("{}-recovery", self.config.transactional_id),
        );
        client.set("enable.auto.commit", "false");
        client.set("enable.partition.eof", "true");
        client.set("isolation.level", "read_committed");
        let consumer: StreamConsumer = client
            .create()
            .map_err(|error| fail("recover", &error.to_string()))?;
        let mut assignment = TopicPartitionList::new();
        assignment
            .add_partition_offset(&self.config.ledger_topic, 0, Offset::Beginning)
            .map_err(|error| fail("recover", &error.to_string()))?;
        consumer
            .assign(&assignment)
            .map_err(|error| fail("recover", &error.to_string()))?;
        let scan = async {
            let mut latest = None;
            loop {
                match consumer.recv().await {
                    Ok(message)
                        if message.key() == Some(self.config.transactional_id.as_bytes()) =>
                    {
                        let payload = message
                            .payload()
                            .ok_or_else(|| fail("recover", "Kafka ledger marker is empty"))?;
                        let marker: KafkaLedgerMarker = serde_json::from_slice(payload)
                            .map_err(|_| fail("recover", "Kafka ledger marker is malformed"))?;
                        if marker.transactional_id != self.config.transactional_id {
                            return Err(fail(
                                "recover",
                                "Kafka ledger marker names another transactional ID",
                            ));
                        }
                        latest = Some(marker);
                    }
                    Ok(_) => {}
                    Err(KafkaError::PartitionEOF(_)) => return Ok(latest),
                    Err(error) => return Err(fail("recover", &error.to_string())),
                }
            }
        };
        tokio::time::timeout(Duration::from_secs(30), scan)
            .await
            .map_err(|_| fail("recover", "Kafka ledger scan timed out"))?
    }

    // Preflight reports each broker contract failure distinctly before the
    // transactional producer can publish user data.
    // #lizard forgives
    async fn preflight_ledger(&self) -> Result<()> {
        let producer = Arc::clone(self.producer.raw());
        let ledger_topic = self.config.ledger_topic.clone();
        let metadata = tokio::task::spawn_blocking(move || {
            producer
                .client()
                .fetch_metadata(Some(&ledger_topic), Duration::from_secs(10))
        })
        .await
        .map_err(|error| fail("open", &format!("Kafka metadata worker failed: {error}")))?
        .map_err(|error| fail("open", &error.to_string()))?;
        let topic = metadata
            .topics()
            .iter()
            .find(|topic| topic.name() == self.config.ledger_topic)
            .ok_or_else(|| fail("open", "Kafka ledger topic does not exist"))?;
        if topic.partitions().len() != 1 {
            return Err(fail(
                "open",
                "Kafka ledger topic must have exactly one partition",
            ));
        }
        let admin: AdminClient<DefaultClientContext> = kafka_client_config(
            &self.config.bootstrap_servers,
            &self.config.security,
            self.password.as_ref(),
        )?
        .create()
        .map_err(|error| fail("open", &error.to_string()))?;
        let results = admin
            .describe_configs(
                &[ResourceSpecifier::Topic(&self.config.ledger_topic)],
                &AdminOptions::new().operation_timeout(Some(Duration::from_secs(10))),
            )
            .await
            .map_err(|error| fail("open", &error.to_string()))?;
        let resource = results
            .into_iter()
            .next()
            .ok_or_else(|| fail("open", "Kafka ledger topic config is missing"))?
            .map_err(|error| fail("open", &error.to_string()))?;
        let cleanup = resource
            .get("cleanup.policy")
            .and_then(|entry| entry.value.as_deref())
            .ok_or_else(|| fail("open", "Kafka ledger cleanup.policy is missing"))?;
        if cleanup != "compact" {
            return Err(fail(
                "open",
                "Kafka ledger topic must use cleanup.policy=compact without delete retention",
            ));
        }
        Ok(())
    }
}

#[derive(serde::Deserialize)]
struct KafkaLedgerMarker {
    epoch: u64,
    transactional_id: String,
    topic: Option<String>,
    format: Option<String>,
    schema_hash: Option<String>,
    segment_sha256: String,
}

fn validate_ledger_marker_target(marker: &KafkaLedgerMarker, target: &str) -> Result<()> {
    match marker.topic.as_deref() {
        Some(recorded) if recorded == target => Ok(()),
        _ => Err(fail(
            "recover",
            "Kafka ledger marker target topic differs from this sink",
        )),
    }
}

fn validate_ledger_marker_schema(marker: &KafkaLedgerMarker, evidence: &JsonMap) -> Result<()> {
    if marker.schema_hash.as_deref() == evidence.get("schema_hash").and_then(Value::as_str)
        && marker.schema_hash.is_some()
    {
        Ok(())
    } else {
        Err(fail(
            "recover",
            "Kafka ledger marker schema differs from durable evidence",
        ))
    }
}

#[cfg(test)]
fn encode_records(records: &[Vec<u8>]) -> Result<Vec<u8>> {
    let mut encoded = Vec::new();
    encoded.extend_from_slice(
        &u64::try_from(records.len())
            .map_err(|_| fail("pre_commit", "record count exceeds u64"))?
            .to_be_bytes(),
    );
    for record in records {
        encoded.extend_from_slice(
            &u64::try_from(record.len())
                .map_err(|_| fail("pre_commit", "record length exceeds u64"))?
                .to_be_bytes(),
        );
        encoded.extend_from_slice(record);
    }
    Ok(encoded)
}

// The durable record framing decoder keeps every bounds check adjacent to the
// cursor it protects so truncated evidence always fails closed.
// #lizard forgives
fn decode_records(encoded: &[u8]) -> Result<Vec<Vec<u8>>> {
    let mut offset = 0_usize;
    let take_u64 = |offset: &mut usize| -> Result<u64> {
        let end = offset
            .checked_add(8)
            .ok_or_else(|| fail("recover", "prepared record segment offset exhausted"))?;
        let bytes: [u8; 8] = encoded
            .get(*offset..end)
            .ok_or_else(|| fail("recover", "prepared record segment is truncated"))?
            .try_into()
            .expect("slice length checked");
        *offset = end;
        Ok(u64::from_be_bytes(bytes))
    };
    let count = usize::try_from(take_u64(&mut offset)?).map_err(|_| {
        fail(
            "recover",
            "prepared record count does not fit this platform",
        )
    })?;
    // Every record consumes at least its 8-byte length prefix, so a count
    // beyond the remaining bytes cannot decode; reject it before trusting
    // the value for preallocation.
    if count > (encoded.len() - offset) / 8 {
        return Err(fail("recover", "prepared record segment is truncated"));
    }
    let mut records = Vec::with_capacity(count);
    for _ in 0..count {
        let len = usize::try_from(take_u64(&mut offset)?).map_err(|_| {
            fail(
                "recover",
                "prepared record length does not fit this platform",
            )
        })?;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| fail("recover", "prepared record offset exhausted"))?;
        records.push(
            encoded
                .get(offset..end)
                .ok_or_else(|| fail("recover", "prepared record segment is truncated"))?
                .to_vec(),
        );
        offset = end;
    }
    if offset != encoded.len() {
        return Err(fail(
            "recover",
            "prepared record segment has trailing bytes",
        ));
    }
    Ok(records)
}

#[cfg(test)]
fn validate_prepared_evidence(
    config: &KafkaSinkConfig,
    epoch: calc_flow::Epoch,
    evidence: &JsonMap,
    records: &[Vec<u8>],
    live_schema_hash: Option<&str>,
) -> Result<()> {
    validate_prepared_metadata(config, epoch, evidence, live_schema_hash)?;
    let segment = encode_records(records)?;
    crate::evidence::check_segment(evidence, &segment).map_err(|message| fail("recover", &message))
}

fn validate_prepared_metadata(
    config: &KafkaSinkConfig,
    epoch: calc_flow::Epoch,
    evidence: &JsonMap,
    live_schema_hash: Option<&str>,
) -> Result<()> {
    validate_recovery_evidence(&config.transactional_id, evidence)?;
    let protocol = |message: String| fail("recover", &message);
    crate::evidence::check_epoch(evidence, epoch).map_err(protocol)?;
    validate_prepared_destination(config, evidence)?;
    crate::evidence::check_schema_hash(evidence).map_err(protocol)?;
    if live_schema_hash
        .is_some_and(|hash| evidence.get("schema_hash").and_then(Value::as_str) != Some(hash))
    {
        return Err(fail(
            "commit",
            "prepared Kafka schema differs from the active epoch",
        ));
    }
    crate::evidence::check_segment_id(evidence, PREPARED_RECORDS_SEGMENT).map_err(protocol)?;
    validate_prepared_segment_metadata(evidence)
}

fn validate_prepared_destination(config: &KafkaSinkConfig, evidence: &JsonMap) -> Result<()> {
    let protocol = |message: String| fail("recover", &message);
    if crate::evidence::string_field(evidence, "ledger_topic").map_err(protocol)?
        != config.ledger_topic
    {
        return Err(fail(
            "recover",
            "prepared Kafka evidence names another sink",
        ));
    }
    if crate::evidence::string_field(evidence, "topic").map_err(protocol)? != config.topic {
        return Err(fail(
            "recover",
            "prepared Kafka evidence names another target topic",
        ));
    }
    if crate::evidence::string_field(evidence, "format").map_err(protocol)?
        != kafka_format_name(config.format)
    {
        return Err(fail(
            "recover",
            "prepared Kafka evidence names another wire format",
        ));
    }
    Ok(())
}

fn validate_prepared_segment_metadata(evidence: &JsonMap) -> Result<()> {
    let protocol = |message: String| fail("recover", &message);
    let segment_hash =
        crate::evidence::string_field(evidence, "segment_sha256").map_err(protocol)?;
    if segment_hash.len() != 64
        || !segment_hash.bytes().all(|byte| byte.is_ascii_hexdigit())
        || evidence
            .get("segment_bytes")
            .and_then(Value::as_u64)
            .is_none_or(|bytes| bytes < 8)
    {
        return Err(fail(
            "recover",
            "prepared record segment metadata is invalid",
        ));
    }
    Ok(())
}

fn prepared_kafka_evidence_from_digest(
    config: &KafkaSinkConfig,
    epoch: calc_flow::Epoch,
    messages: u64,
    schema_hash: &str,
    segment_bytes: u64,
    segment_sha256: &str,
) -> JsonMap {
    BTreeMap::from([
        (
            "transactional_id".into(),
            Value::String(config.transactional_id.clone()),
        ),
        ("messages".into(), Value::from(messages)),
        ("epoch".into(), Value::from(epoch.as_u64())),
        (
            "ledger_topic".into(),
            Value::String(config.ledger_topic.clone()),
        ),
        ("topic".into(), Value::String(config.topic.clone())),
        (
            "format".into(),
            Value::String(kafka_format_name(config.format).into()),
        ),
        ("schema_hash".into(), Value::String(schema_hash.into())),
        (
            "segment_id".into(),
            Value::String(PREPARED_RECORDS_SEGMENT.into()),
        ),
        ("segment_bytes".into(), Value::from(segment_bytes)),
        (
            "segment_sha256".into(),
            Value::String(segment_sha256.to_owned()),
        ),
    ])
}

#[cfg(test)]
fn prepared_kafka_evidence(
    config: &KafkaSinkConfig,
    epoch: calc_flow::Epoch,
    messages: u64,
    schema_hash: &str,
    records: &[Vec<u8>],
) -> Result<JsonMap> {
    let segment = encode_records(records)?;
    Ok(prepared_kafka_evidence_from_digest(
        config,
        epoch,
        messages,
        schema_hash,
        u64::try_from(segment.len()).unwrap_or(u64::MAX),
        &crate::evidence::sha256_hex(&segment),
    ))
}

#[async_trait]
impl TransactionalStreamSink for TransactionalKafkaSink {
    async fn open(&mut self) -> Result<()> {
        let completion = self
            .init_inflight
            .get_or_insert_with(|| start_transaction_init(self.producer.raw()));
        let initialized = finish_transaction_init(completion).await;
        self.init_inflight = None;
        initialized?;
        self.preflight_ledger().await
    }

    async fn settle_open(&mut self) -> Result<()> {
        if let Some(mut completion) = self.init_inflight.take() {
            finish_transaction_init(&mut completion).await?;
        }
        Ok(())
    }

    async fn begin_epoch(&mut self, _epoch: calc_flow::Epoch) -> Result<()> {
        if self.active {
            return Err(fail(
                "begin_epoch",
                "a transaction is already active; the runtime owns epoch sequencing",
            ));
        }
        self.active = true;
        blocking_producer_call(
            self.producer.raw(),
            &self.lifecycle,
            "begin_epoch",
            |producer| producer.begin_transaction(),
        )
        .await?;
        self.staged_rows = 0;
        self.staged.clear();
        self.pending_schema_hash = None;
        Ok(())
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        if !self.active {
            return Err(fail("write", "write before begin_epoch"));
        }
        let schema_hash = self.validate_epoch_schema(batch)?;
        encode_kafka_payload_into(self.config.format, batch, &mut self.encode_buf)?;
        let next_rows = self.check_epoch_bounds(batch.num_rows(), self.encode_buf.len())?;
        self.producer
            .enqueue_for(&self.config.topic, &self.encode_buf, "write")
            .await?;
        self.staged.push(&self.encode_buf)?;
        self.staged_rows = next_rows;
        self.pending_schema_hash = Some(schema_hash);
        Ok(())
    }

    async fn pre_commit(&mut self, epoch: calc_flow::Epoch) -> Result<JsonMap> {
        if !self.active {
            return Err(fail("pre_commit", "pre_commit before begin_epoch"));
        }
        self.producer.drain("pre_commit").await?;
        let schema_hash = self
            .pending_schema_hash
            .clone()
            .unwrap_or_else(|| kafka_schema_hash(self.config.format, None));
        let (segment_bytes, segment_sha256) = self.staged.finalize();
        Ok(prepared_kafka_evidence_from_digest(
            &self.config,
            epoch,
            self.staged_rows,
            &schema_hash,
            segment_bytes,
            segment_sha256,
        ))
    }

    async fn pre_commit_segments(
        &mut self,
        _epoch: calc_flow::Epoch,
    ) -> Result<BTreeMap<String, Vec<u8>>> {
        Ok(BTreeMap::from([(
            PREPARED_RECORDS_SEGMENT.into(),
            self.staged.take_segment(),
        )]))
    }

    async fn commit(&mut self, epoch: calc_flow::Epoch, pre_commit: &JsonMap) -> Result<()> {
        if !self.active {
            return Err(fail("commit", "commit without an active transaction"));
        }
        self.producer.drain("commit").await?;
        let live_schema_hash = self
            .pending_schema_hash
            .clone()
            .unwrap_or_else(|| kafka_schema_hash(self.config.format, None));
        validate_prepared_metadata(&self.config, epoch, pre_commit, Some(&live_schema_hash))?;
        self.staged.validate_evidence(pre_commit)?;
        self.write_ledger_marker(epoch, pre_commit, "commit")
            .await?;
        blocking_producer_call(self.producer.raw(), &self.lifecycle, "commit", |producer| {
            producer.commit_transaction(Duration::from_secs(30))
        })
        .await?;
        self.active = false;
        self.staged.clear();
        self.pending_schema_hash = None;
        Ok(())
    }

    async fn abort(
        &mut self,
        _epoch: calc_flow::Epoch,
        _pre_commit: Option<&JsonMap>,
    ) -> Result<()> {
        if self.active {
            blocking_producer_call(self.producer.raw(), &self.lifecycle, "abort", |producer| {
                producer.abort_transaction(Duration::from_secs(30))
            })
            .await?;
            self.active = false;
        }
        self.producer.clear_failure();
        self.staged.clear();
        self.pending_schema_hash = None;
        Ok(())
    }

    async fn recover(&mut self, recovery: &SinkRecovery) -> Result<()> {
        let evidence = recovery.pre_commit();
        validate_prepared_metadata(&self.config, recovery.epoch(), evidence, None)?;
        let records = if let Some(segment) = recovery.segments().get(PREPARED_RECORDS_SEGMENT) {
            crate::evidence::check_segment(evidence, segment)
                .map_err(|message| fail("recover", &message))?;
            Some(decode_records(segment)?)
        } else if crate::evidence::check_segment(evidence, &0_u64.to_be_bytes()).is_ok() {
            Some(Vec::new())
        } else {
            // Older compiled projects omitted the segment. A matching
            // committed marker can settle them without reconstructing data.
            None
        };
        if let Some(marker) = self.latest_ledger_marker().await? {
            validate_ledger_marker_target(&marker, &self.config.topic)?;
            if marker.format.as_deref() != Some(kafka_format_name(self.config.format)) {
                return Err(fail(
                    "recover",
                    "Kafka ledger marker wire format differs from this sink",
                ));
            }
            if !marker.schema_hash.as_ref().is_some_and(|hash| {
                hash.len() == 64 && hash.bytes().all(|byte| byte.is_ascii_hexdigit())
            }) {
                return Err(fail(
                    "recover",
                    "Kafka ledger marker schema hash is missing or invalid",
                ));
            }
            if marker.epoch > recovery.epoch().as_u64() && records.is_some() {
                return Ok(());
            }
            if marker.epoch == recovery.epoch().as_u64() {
                validate_ledger_marker_schema(&marker, recovery.pre_commit())?;
                let expected_hash = recovery.pre_commit()["segment_sha256"]
                    .as_str()
                    .ok_or_else(|| fail("recover", "prepared segment hash is missing"))?;
                if marker.segment_sha256 != expected_hash {
                    return Err(fail(
                        "recover",
                        "ledger marker hash disagrees with durable prepared records",
                    ));
                }
                return Ok(());
            }
        }
        let records = records.ok_or_else(|| {
            fail(
                "recover",
                "prepared Kafka record segment is missing and no matching epoch was committed",
            )
        })?;
        blocking_producer_call(
            self.producer.raw(),
            &self.lifecycle,
            "recover",
            |producer| producer.begin_transaction(),
        )
        .await?;
        for payload in &records {
            self.producer
                .enqueue_for(&self.config.topic, payload, "recover")
                .await?;
        }
        self.producer.drain("recover").await?;
        self.write_ledger_marker(recovery.epoch(), recovery.pre_commit(), "recover")
            .await?;
        blocking_producer_call(
            self.producer.raw(),
            &self.lifecycle,
            "recover",
            |producer| producer.commit_transaction(Duration::from_secs(30)),
        )
        .await
    }

    async fn close(&mut self) -> Result<()> {
        blocking_producer_call(self.producer.raw(), &self.lifecycle, "close", |producer| {
            producer.flush(Duration::from_secs(30))
        })
        .await?;
        Ok(())
    }
}

/// Ordinary pipelined at-least-once Kafka sink for non-transactional plans.
pub struct OrdinaryKafkaSink {
    config: KafkaSinkConfig,
    producer: PipelinedKafkaProducer,
    encode_buf: Vec<u8>,
    sequence: u64,
}

impl OrdinaryKafkaSink {
    /// Builds the pipelined producer.
    ///
    /// # Errors
    ///
    /// Returns the connector error when the producer cannot be created.
    pub fn new(config: KafkaSinkConfig) -> Result<Self> {
        Self::new_with_options(config, None, &[])
    }

    fn new_with_options(
        config: KafkaSinkConfig,
        password: Option<&SecretHandle>,
        producer_options: &[(&'static str, String)],
    ) -> Result<Self> {
        let mut client =
            kafka_client_config(&config.bootstrap_servers, &config.security, password)?;
        let acks_override = producer_options
            .iter()
            .find(|(k, _)| *k == ACKS_OPTION)
            .map(|(_, v)| v.as_str());
        if acks_override.is_none_or(|acks| acks == "all") {
            client.set("enable.idempotence", "true");
        }
        client.set("message.timeout.ms", "30000");
        for (key, value) in producer_options {
            client.set(*key, value);
        }
        let producer = PipelinedKafkaProducer::new(&client)?;
        Ok(Self {
            config,
            producer,
            encode_buf: Vec::new(),
            sequence: 0,
        })
    }
}

#[async_trait]
impl StreamSink for OrdinaryKafkaSink {
    async fn open(&mut self) -> Result<()> {
        Ok(())
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        encode_kafka_payload_into(self.config.format, batch, &mut self.encode_buf)?;
        self.sequence += 1;
        self.producer
            .enqueue(&self.config.topic, &self.encode_buf)
            .await
    }

    async fn close(&mut self) -> Result<()> {
        self.producer.flush(Duration::from_secs(30), "close").await
    }
}

use calc_flow::{
    ConnectorCapabilities, ConnectorDescriptor, ConnectorFactories, ConnectorKind,
    ConnectorRegistry, ConnectorSinkFactory, ConnectorSourceFactory, DeliveryCapability,
    FormatDescriptor, FormatIdentity, TransactionSupport, WatermarkSupport,
};

use crate::{csv, json_lines};

/// The connector implementation version re-exported as the transport
/// identity constant.
pub const KAFKA_CONNECTOR_VERSION: &str = IDENTITY_VERSION;

/// Trusted source factory for the Kafka transport (feature `kafka`).
///
/// Set the boolean connector option `fixed_json_schema` to `true` to
/// decode `json` payloads against a nonempty, explicit `schema` option.
pub struct KafkaSourceFactory {
    descriptor: ConnectorDescriptor,
    decoders: KafkaDecoderRegistry,
}

struct KafkaSourceSettings {
    config: KafkaSourceConfig,
    fixed_json_schema: Option<SchemaRef>,
    ready_batching: Option<ReadyBatching>,
    avro: Option<avro::Settings>,
    fetch_queue_options: Vec<(&'static str, u64)>,
}

impl KafkaSourceSettings {
    fn client_config(&self, password: Option<&SecretHandle>) -> Result<ClientConfig> {
        let mut client = kafka_client_config(
            &self.config.bootstrap_servers,
            &self.config.security,
            password,
        )?;
        for (key, value) in &self.fetch_queue_options {
            client.set(*key, value.to_string());
        }
        Ok(client)
    }
}

fn parse_decode_concurrency(options: &JsonMap) -> Result<usize> {
    let Some(value) = u64_option(options, DECODE_CONCURRENCY_OPTION)? else {
        return Ok(1);
    };
    usize::try_from(value)
        .ok()
        .filter(|v| (1..=MAX_DECODE_CONCURRENCY).contains(v))
        .ok_or_else(|| CalcFlowError::InvalidArgument {
            field: DECODE_CONCURRENCY_OPTION.into(),
            message: format!("option must be an integer from 1 through {MAX_DECODE_CONCURRENCY}"),
        })
}

fn parse_fetch_queue_options(options: &JsonMap) -> Result<Vec<(&'static str, u64)>> {
    let mut fetch_queue_options = Vec::new();
    for (key, min, max) in FETCH_QUEUE_OPTIONS {
        if let Some(value) = u64_option(options, key)? {
            if !(min..=max).contains(&value) {
                return Err(CalcFlowError::InvalidArgument {
                    field: key.into(),
                    message: format!("option must be an integer from {min} through {max}"),
                });
            }
            fetch_queue_options.push((key, value));
        }
    }
    Ok(fetch_queue_options)
}

impl KafkaSourceFactory {
    /// Creates the factory with no custom decoders.
    pub fn new() -> Self {
        Self {
            descriptor: kafka_connector_descriptor(),
            decoders: KafkaDecoderRegistry::default(),
        }
    }

    /// Registers one trusted custom payload decoder.
    ///
    /// # Errors
    ///
    /// Returns the registry error when the decoder identity shadows a
    /// built-in format name or is already registered.
    pub fn with_decoder(self, decoder: Arc<dyn FormatDecoder>) -> Result<Self> {
        self.decoders.register(decoder)?;
        Ok(self)
    }

    /// Shares one custom decoder registry with the factory; registrations
    /// stay visible through the shared handle.
    #[must_use]
    pub fn with_decoders(self, decoders: KafkaDecoderRegistry) -> Self {
        Self { decoders, ..self }
    }

    /// The shared custom decoder registry of this factory.
    pub fn decoders(&self) -> &KafkaDecoderRegistry {
        &self.decoders
    }

    fn parse_source_options(options: &JsonMap) -> Result<KafkaSourceSettings> {
        let limit = message_limit(options)?;
        let decode_concurrency = parse_decode_concurrency(options)?;
        if options.get("format").and_then(Value::as_str) == Some(avro::FORMAT) {
            return Self::parse_avro_options(options);
        }
        reject_misplaced_option(options, avro::OPTION, avro::FORMAT)?;
        let config = KafkaSourceConfig::parse_options(options)?;
        let fixed_json_schema = parse_fixed_json_schema(options, &config)?;
        let ready_batching = if limit > 1 {
            Some(ReadyBatching::new(
                &config,
                options,
                limit,
                decode_concurrency,
                fixed_json_schema.as_ref(),
            )?)
        } else {
            None
        };
        Ok(KafkaSourceSettings {
            config,
            fixed_json_schema,
            ready_batching,
            fetch_queue_options: parse_fetch_queue_options(options)?,
            avro: None,
        })
    }

    fn build_avro_ready_batching(
        config: &mut KafkaSourceConfig,
        options: &JsonMap,
        limit: usize,
        decode_concurrency: usize,
    ) -> Result<Option<ReadyBatching>> {
        if limit > 1 {
            return Ok(Some(ReadyBatching::new(
                config,
                options,
                limit,
                decode_concurrency,
                None,
            )?));
        }
        config.max_batch_rows = 1;
        Ok(None)
    }

    fn parse_avro_options(options: &JsonMap) -> Result<KafkaSourceSettings> {
        let limit = message_limit(options)?;
        let decode_concurrency = parse_decode_concurrency(options)?;
        reject_misplaced_option(options, FIXED_JSON_SCHEMA_OPTION, "json")?;
        let mut common = options.clone();
        common.insert("format".into(), Value::String("json".into()));
        let mut config = KafkaSourceConfig::parse_options(&common)?;
        let ready_batching =
            Self::build_avro_ready_batching(&mut config, options, limit, decode_concurrency)?;
        let avro = avro::Settings::parse(options, &config)?;
        let fetch_queue_options = parse_fetch_queue_options(options)?;
        Ok(KafkaSourceSettings {
            config,
            fixed_json_schema: None,
            ready_batching,
            fetch_queue_options,
            avro: Some(avro),
        })
    }

    fn project_settings(binding: &ProjectSourceBinding) -> Result<KafkaSourceSettings> {
        let settings = Self::parse_source_options(&binding.options)?;
        if let Some(avro) = &settings.avro {
            avro.validate_binding(binding)?;
            if let Some(batching) = &settings.ready_batching {
                batching.validate_binding(binding)?;
            }
            return Ok(settings);
        }
        avro::reject_non_avro_secret(binding.secrets.contains_key(avro::SECRET_SLOT))?;
        match (&settings.ready_batching, &settings.fixed_json_schema) {
            (Some(batching), _) => batching.validate_binding(binding),
            (None, Some(schema)) => Self::validate_fixed_json_binding(schema, binding),
            (None, None) => Ok(()),
        }?;
        Ok(settings)
    }

    fn validate_fixed_json_binding(
        schema: &SchemaRef,
        binding: &ProjectSourceBinding,
    ) -> Result<()> {
        if !binding.schema.is_empty() && schema_from_spec(&binding.schema)? != *schema {
            return Err(CalcFlowError::InvalidArgument {
                field: "schema".into(),
                message: "fixed JSON options.schema must match the source binding schema".into(),
            });
        }
        Ok(())
    }

    fn build_source(
        &self,
        mut settings: KafkaSourceSettings,
        secrets: &dyn SecretResolver,
    ) -> Result<KafkaSource> {
        let password = settings.config.security.resolve_password(secrets)?;
        let avro = settings
            .avro
            .take()
            .map(|settings| avro::Source::new(settings, secrets))
            .transpose()?;
        if avro.is_none() {
            avro::reject_secret(secrets)?;
        }
        KafkaSource::with_decoders_and_password(settings, &self.decoders, password.as_ref(), avro)
    }
}

impl Default for KafkaSourceFactory {
    fn default() -> Self {
        Self::new()
    }
}

const SINK_ONLY_OPTIONS: &[&str] = &[
    "ledger_topic",
    "pipeline",
    "output",
    "max_epoch_rows",
    "max_epoch_bytes",
    TRANSACTIONAL_OPTION,
    "linger.ms",
    "batch.size",
    "batch.num.messages",
    "queue.buffering.max.messages",
    "queue.buffering.max.kbytes",
    "message.max.bytes",
    "socket.send.buffer.bytes",
    COMPRESSION_CODEC_OPTION,
    ACKS_OPTION,
];

#[async_trait]
impl ConnectorSourceFactory for KafkaSourceFactory {
    fn read_descriptor(&self) -> ConnectorDescriptor {
        let mut result = self.descriptor.clone();
        result
            .config_schema
            .retain(|key, _| !SINK_ONLY_OPTIONS.contains(&key.as_str()));
        result
            .formats
            .push(FormatIdentity::new(avro::FORMAT, IDENTITY_VERSION).expect("avro identity"));
        result
    }

    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.descriptor
    }

    fn validate(&self, options: &JsonMap) -> Result<()> {
        Self::parse_source_options(options).map(drop)
    }

    fn validate_project_source(
        &self,
        binding: &ProjectSourceBinding,
        may_coalesce: bool,
    ) -> Result<()> {
        let settings = Self::project_settings(binding)?;
        if settings.ready_batching.is_some() && !may_coalesce {
            return Err(ready_batch::option_error(
                "requires row-local append expressions and disabled watermarks",
            ));
        }
        Ok(())
    }

    fn validate_source_delivery(
        &self,
        options: &JsonMap,
        requested: DeliveryGuarantee,
    ) -> Result<()> {
        if requested == DeliveryGuarantee::ExactlyOnce
            && message_limit(options)? > 1
            && Self::parse_source_options(options)?.config.partitions.len() > 1
        {
            return Err(ready_batch::option_error(
                "multi-partition batching supports at most at-least-once delivery",
            ));
        }
        Ok(())
    }

    async fn open(
        &self,
        options: &JsonMap,
        secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSource>> {
        require_single_message_limit(options)?;
        let settings = Self::parse_source_options(options)?;
        Ok(Box::new(self.build_source(settings, secrets)?))
    }

    async fn open_project_source(
        &self,
        binding: &ProjectSourceBinding,
        secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSource>> {
        require_single_message_limit(&binding.options)?;
        let settings = Self::project_settings(binding)?;
        Ok(Box::new(self.build_source(settings, secrets)?))
    }

    async fn open_compiled_project_source(
        &self,
        project: CompiledProjectSource<'_>,
        secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSource>> {
        let mut settings = Self::project_settings(project.binding())?;
        if let Some(batching) = &mut settings.ready_batching {
            let capabilities = project.capabilities();
            settings.config.max_batch_rows = settings
                .config
                .max_batch_rows
                .min(u64::try_from(capabilities.max_batch_rows).unwrap_or(u64::MAX));
            batching.set_ingress_byte_limit(capabilities.max_batch_bytes);
        }
        if let Some(avro) = &mut settings.avro {
            avro.set_ingress_byte_limit(project.capabilities().max_batch_bytes);
        }
        Ok(Box::new(self.build_source(settings, secrets)?))
    }
}

/// Trusted sink factory for the Kafka transport (feature `kafka`).
pub struct KafkaSinkFactory {
    descriptor: ConnectorDescriptor,
}

impl KafkaSinkFactory {
    /// Creates the factory.
    pub fn new() -> Self {
        let mut descriptor = kafka_connector_descriptor();
        descriptor.secret_slots.remove(avro::SECRET_SLOT);
        Self { descriptor }
    }
}

impl Default for KafkaSinkFactory {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl ConnectorSinkFactory for KafkaSinkFactory {
    fn write_descriptor(&self) -> ConnectorDescriptor {
        const SHARED: &[&str] = &[
            "bootstrap_servers",
            "security_protocol",
            "ssl_ca_location",
            "sasl_mechanism",
            "sasl_username",
            "topic",
            "format",
        ];
        let mut result = self.descriptor.clone();
        result.config_schema.retain(|key, _| {
            SHARED.contains(&key.as_str()) || SINK_ONLY_OPTIONS.contains(&key.as_str())
        });
        result.formats.retain(|format| {
            matches!(
                format.name.as_ref(),
                json_lines::IDENTITY | csv::IDENTITY | ARROW_IPC_FORMAT
            )
        });
        result
    }

    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.descriptor
    }

    fn validate(&self, options: &JsonMap) -> Result<()> {
        KafkaSinkSettings::from_options(options).map(drop)
    }

    fn capabilities(&self, options: &JsonMap) -> Result<ConnectorCapabilities> {
        let settings = KafkaSinkSettings::from_options(options)?;
        let mut capabilities = self.descriptor.capabilities;
        if !settings.transactional {
            capabilities.transaction = TransactionSupport::None;
        }
        Ok(capabilities)
    }

    async fn open(
        &self,
        options: &JsonMap,
        secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSink>> {
        avro::reject_secret(secrets)?;
        let settings = KafkaSinkSettings::from_options(options)?;
        let password = settings.config.security.resolve_password(secrets)?;
        Ok(Box::new(OrdinaryKafkaSink::new_with_options(
            settings.config,
            password.as_ref(),
            &settings.producer_options,
        )?))
    }

    async fn open_transactional(
        &self,
        options: &JsonMap,
        secrets: &dyn SecretResolver,
    ) -> Result<Option<Box<dyn TransactionalStreamSink>>> {
        avro::reject_secret(secrets)?;
        let settings = KafkaSinkSettings::from_options(options)?;
        if !settings.transactional {
            return Ok(None);
        }
        let password = settings.config.security.resolve_password(secrets)?;
        Ok(Some(Box::new(TransactionalKafkaSink::new_with_options(
            settings.config,
            password,
            &settings.producer_options,
        )?)))
    }
}

fn kafka_connector_descriptor() -> ConnectorDescriptor {
    ConnectorDescriptor {
        identity: ConnectorIdentity::new("calc-flow-connectors", "kafka", IDENTITY_VERSION)
            .expect("the kafka connector identity is valid"),
        kind: ConnectorKind::Both,
        capabilities: ConnectorCapabilities {
            delivery: DeliveryCapability::AtLeastOnce,
            replay: calc_flow::ReplayCapability::ReplayableExact,
            watermark: WatermarkSupport::GeneratedOnly,
            transaction: TransactionSupport::LedgerIdempotent,
            snapshot: false,
            polling: false,
            cdc: false,
            lookup: false,
        },
        formats: vec![
            FormatIdentity::new(json_lines::IDENTITY, json_lines::IDENTITY_VERSION)
                .expect("json identity"),
            FormatIdentity::new(csv::IDENTITY, csv::IDENTITY_VERSION).expect("csv identity"),
            arrow_ipc_format_id(),
            FormatIdentity::new(protobuf::IDENTITY, protobuf::IDENTITY_VERSION)
                .expect("protobuf identity"),
            FormatIdentity::new(crate::CUSTOM_FORMAT_IDENTITY, crate::CUSTOM_FORMAT_VERSION)
                .expect("custom identity"),
        ],
        config_schema: JsonMap::from([
            ("bootstrap_servers".to_string(), serde_json::json!("string")),
            ("security_protocol".to_string(), serde_json::json!("string")),
            ("ssl_ca_location".to_string(), serde_json::json!("string")),
            ("sasl_mechanism".to_string(), serde_json::json!("string")),
            ("sasl_username".to_string(), serde_json::json!("string")),
            ("topic".to_string(), serde_json::json!("string")),
            ("partitions".to_string(), serde_json::json!("array")),
            ("auto_offset_reset".to_string(), serde_json::json!("string")),
            ("format".to_string(), serde_json::json!("string")),
            (
                FIXED_JSON_SCHEMA_OPTION.to_string(),
                serde_json::json!("boolean"),
            ),
            ("descriptor_set".to_string(), serde_json::json!("string")),
            ("message".to_string(), serde_json::json!("string")),
            ("decoder".to_string(), serde_json::json!("object")),
            (avro::OPTION.to_string(), serde_json::json!("object")),
            ("schema".to_string(), serde_json::json!("array")),
            ("max_batch_rows".to_string(), serde_json::json!("u64")),
            ("max_batch_bytes".to_string(), serde_json::json!("u64")),
            (MESSAGE_LIMIT_OPTION.to_string(), serde_json::json!("u64")),
            (
                DECODE_CONCURRENCY_OPTION.to_string(),
                serde_json::json!("u64"),
            ),
            ("fetch.queue.backoff.ms".into(), serde_json::json!("u64")),
            (
                "queued.max.messages.kbytes".into(),
                serde_json::json!("u64"),
            ),
            ("queued.min.messages".into(), serde_json::json!("u64")),
            ("fetch.min.bytes".into(), serde_json::json!("u64")),
            ("fetch.wait.max.ms".into(), serde_json::json!("u64")),
            ("max.partition.fetch.bytes".into(), serde_json::json!("u64")),
            ("fetch.max.bytes".into(), serde_json::json!("u64")),
            (
                "socket.receive.buffer.bytes".into(),
                serde_json::json!("u64"),
            ),
            ("ledger_topic".to_string(), serde_json::json!("string")),
            ("pipeline".to_string(), serde_json::json!("string")),
            ("output".to_string(), serde_json::json!("string")),
            ("max_epoch_rows".to_string(), serde_json::json!("u64")),
            ("max_epoch_bytes".to_string(), serde_json::json!("u64")),
            (
                TRANSACTIONAL_OPTION.to_string(),
                serde_json::json!("boolean"),
            ),
            ("linger.ms".to_string(), serde_json::json!("u64")),
            ("batch.size".to_string(), serde_json::json!("u64")),
            ("batch.num.messages".to_string(), serde_json::json!("u64")),
            (
                "queue.buffering.max.messages".to_string(),
                serde_json::json!("u64"),
            ),
            (
                "queue.buffering.max.kbytes".to_string(),
                serde_json::json!("u64"),
            ),
            ("message.max.bytes".to_string(), serde_json::json!("u64")),
            (
                "socket.send.buffer.bytes".to_string(),
                serde_json::json!("u64"),
            ),
            (
                COMPRESSION_CODEC_OPTION.to_string(),
                serde_json::json!("string"),
            ),
            (ACKS_OPTION.to_string(), serde_json::json!("string")),
        ]),
        secret_slots: ["sasl_password".to_string(), avro::SECRET_SLOT.to_string()]
            .into_iter()
            .collect(),
        required_secret_slots: BTreeSet::new(),
    }
}

/// Registers the Kafka connectors and their protobuf format codec into
/// one trusted registry (feature `kafka`).
///
/// # Errors
///
/// Returns the registry conflict error when a connector slot or format
/// identity is already occupied.
pub fn register_kafka_connectors(registry: &mut ConnectorRegistry) -> Result<()> {
    register_kafka_connectors_with_decoders(registry, KafkaDecoderRegistry::default())
}

/// Registers the Kafka connectors over one shared custom decoder registry
/// (feature `kafka`).
///
/// Registrations into the shared registry stay visible through the
/// snapshot taken from `registry`, so decoders may register until the job
/// opens.
///
/// # Errors
///
/// Returns the registry conflict error when a connector slot or format
/// identity is already occupied.
pub fn register_kafka_connectors_with_decoders(
    registry: &mut ConnectorRegistry,
    decoders: KafkaDecoderRegistry,
) -> Result<()> {
    let identity = connector_identity();
    let snapshot = registry.snapshot();
    let history = Arc::new(finite::HistoryFactory::new());
    if snapshot.resolve_finite_source(&identity).is_ok() {
        return registry.register_finite_source(history);
    }
    if let Some(occupied) = snapshot
        .identities()
        .into_iter()
        .chain(
            snapshot
                .finite_identities()
                .into_iter()
                .filter(|existing| existing.version != identity.version),
        )
        .find(|existing| existing.provider == identity.provider && existing.name == identity.name)
    {
        return Err(CalcFlowError::Conflict {
            resource: "connector".into(),
            key: occupied.to_string(),
        });
    }
    registry.register_format(FormatDescriptor {
        identity: FormatIdentity::new(protobuf::IDENTITY, protobuf::IDENTITY_VERSION)?,
    })?;
    registry.register_connector(
        kafka_connector_descriptor(),
        ConnectorFactories::both(
            Arc::new(KafkaSourceFactory::new().with_decoders(decoders)),
            Arc::new(KafkaSinkFactory::new()),
        ),
    )?;
    registry.register_finite_source(history)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_offset_lookup_retries_temporary_broker_errors() {
        use rdkafka::error::KafkaError;
        use rdkafka::types::RDKafkaErrorCode;

        for code in [
            RDKafkaErrorCode::OperationTimedOut,
            RDKafkaErrorCode::RequestTimedOut,
            RDKafkaErrorCode::LeaderNotAvailable,
            RDKafkaErrorCode::NotLeaderForPartition,
        ] {
            assert!(retryable_offset_lookup(&KafkaError::MetadataFetch(code)));
        }
        assert!(!retryable_offset_lookup(&KafkaError::MetadataFetch(
            RDKafkaErrorCode::UnknownPartition
        )));
    }

    #[tokio::test]
    async fn producer_lifecycle_call_runs_off_the_async_worker() {
        let mut client = ClientConfig::new();
        client.set("bootstrap.servers", "127.0.0.1:1");
        let producer = PipelinedKafkaProducer::new(&client).unwrap();
        let async_worker = std::thread::current().id();
        let lifecycle = OnceLock::new();
        blocking_producer_call(producer.raw(), &lifecycle, "test", move |_| {
            assert_ne!(std::thread::current().id(), async_worker);
            Ok(())
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn dropped_lifecycle_wait_keeps_late_begin_before_abort() {
        let mut client = ClientConfig::new();
        client.set("bootstrap.servers", "127.0.0.1:1");
        let producer = PipelinedKafkaProducer::new(&client).unwrap();
        let lifecycle = OnceLock::new();
        let order = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (started, started_rx) = std::sync::mpsc::channel();
        let begin_order = Arc::clone(&order);
        let mut begin = Box::pin(blocking_producer_call(
            producer.raw(),
            &lifecycle,
            "begin",
            move |_| {
                started.send(()).unwrap();
                std::thread::sleep(Duration::from_millis(50));
                begin_order.lock().unwrap().push("begin");
                Ok(())
            },
        ));
        assert!(
            tokio::time::timeout(Duration::from_millis(1), begin.as_mut())
                .await
                .is_err()
        );
        started_rx.recv().unwrap();
        drop(begin);
        let abort_order = Arc::clone(&order);
        blocking_producer_call(producer.raw(), &lifecycle, "abort", move |_| {
            abort_order.lock().unwrap().push("abort");
            Ok(())
        })
        .await
        .unwrap();
        assert_eq!(&*order.lock().unwrap(), &["begin", "abort"]);
    }

    #[tokio::test]
    async fn cancelled_open_retains_native_init_until_settled() {
        let config = KafkaSinkConfig::from_options(&sink_options("json")).unwrap();
        let mut sink = TransactionalKafkaSink::new(config).unwrap();
        let (response, completion) = tokio::sync::oneshot::channel();
        sink.init_inflight = Some(completion);
        {
            let settlement = sink.settle_open();
            tokio::pin!(settlement);
            tokio::select! {
                result = &mut settlement => panic!("init settled before its native worker: {result:?}"),
                () = tokio::task::yield_now() => {}
            }
            response.send(Ok(())).unwrap();
            settlement.await.unwrap();
        }
        assert!(sink.init_inflight.is_none());
    }

    fn source_options(format: &str) -> JsonMap {
        BTreeMap::from([
            (
                "bootstrap_servers".into(),
                Value::String("127.0.0.1:1".into()),
            ),
            ("topic".into(), Value::String("events".into())),
            ("format".into(), Value::String(format.into())),
            (
                "schema".into(),
                serde_json::json!([
                    {"name": "id", "data_type": "int64", "nullable": false},
                    {"name": "label", "data_type": "string", "nullable": false}
                ]),
            ),
        ])
    }

    #[test]
    fn json_and_csv_payloads_decode_against_the_frozen_schema() {
        let decoders = KafkaDecoderRegistry::default();
        let json = KafkaSourceConfig::from_options(&source_options("json")).unwrap();
        let batch = json
            .decode(b"{\"id\":1,\"label\":\"one\"}\n", &decoders)
            .unwrap();
        assert_eq!(batch.num_rows(), 1);

        let csv = KafkaSourceConfig::from_options(&source_options("csv")).unwrap();
        let batch = csv.decode(b"id,label\n2,two\n", &decoders).unwrap();
        assert_eq!(batch.num_rows(), 1);
        assert!(
            csv.decode(b"id,label\nnot-an-int,two\n", &decoders)
                .is_err()
        );
    }

    fn fixed_json_source_options() -> JsonMap {
        let mut options = source_options("json");
        options.insert("fixed_json_schema".into(), Value::Bool(true));
        options.insert(
            "schema".into(),
            serde_json::json!([
                {"name": "id", "data_type": "int64", "nullable": false},
                {"name": "label", "data_type": "string", "nullable": true},
                {"name": "price", "data_type": "float64", "nullable": false}
            ]),
        );
        options
    }

    fn test_source(factory: &KafkaSourceFactory, options: &JsonMap) -> KafkaSource {
        factory
            .build_source(
                KafkaSourceFactory::parse_source_options(options).unwrap(),
                &NoSecrets,
            )
            .unwrap()
    }

    #[test]
    fn kafka_fetch_queue_options_validate_through_source_factory() {
        let factory = KafkaSourceFactory::new();
        let mut options = fixed_json_source_options();
        options.insert("fetch.queue.backoff.ms".into(), Value::from(50));
        options.insert("queued.max.messages.kbytes".into(), Value::from(65536));
        calc_flow::validate_connector_options(factory.descriptor(), &options).unwrap();
        factory.validate(&options).unwrap();
        let configured = KafkaSourceFactory::parse_source_options(&options)
            .unwrap()
            .client_config(None)
            .unwrap()
            .create_native_config()
            .unwrap();
        let default = KafkaSourceFactory::parse_source_options(&fixed_json_source_options())
            .unwrap()
            .client_config(None)
            .unwrap();
        assert_eq!(configured.get("fetch.queue.backoff.ms").unwrap(), "50");
        assert_eq!(
            configured.get("queued.max.messages.kbytes").unwrap(),
            "65536"
        );
        for (key, _, _) in FETCH_QUEUE_OPTIONS {
            assert!(
                default.get(key).is_none(),
                "{key} should use the native default"
            );
        }

        for (key, invalid) in [
            ("fetch.queue.backoff.ms", Value::from(300_001)),
            ("queued.max.messages.kbytes", Value::from(0)),
            ("queued.max.messages.kbytes", Value::from("65536")),
        ] {
            let mut invalid_options = options.clone();
            invalid_options.insert(key.into(), invalid);
            let error = factory.validate(&invalid_options).unwrap_err();
            assert!(error.to_string().contains(key), "{error}");
        }
        let mut sink = sink_options("json");
        sink.insert("fetch.queue.backoff.ms".into(), Value::from(50));
        assert!(KafkaSinkFactory::new().validate(&sink).is_err());
    }

    #[test]
    fn fixed_json_schema_option_is_strict_and_source_only() {
        let factory = KafkaSourceFactory::new();
        let mut options = fixed_json_source_options();
        calc_flow::validate_connector_options(factory.descriptor(), &options).unwrap();
        factory.validate(&options).unwrap();

        for value in [Value::Null, Value::from("true"), Value::from(1)] {
            options.insert("fixed_json_schema".into(), value);
            let error = factory.validate(&options).unwrap_err();
            assert!(error.to_string().contains("fixed_json_schema"), "{error}");
        }

        options.insert("fixed_json_schema".into(), Value::Bool(true));
        options.insert("format".into(), Value::from("csv"));
        let error = factory.validate(&options).unwrap_err();
        assert!(error.to_string().contains("fixed_json_schema"), "{error}");

        let mut sink = sink_options("json");
        for enabled in [true, false] {
            sink.insert("fixed_json_schema".into(), Value::Bool(enabled));
            let error = KafkaSinkFactory::new().validate(&sink).unwrap_err();
            assert!(error.to_string().contains("fixed_json_schema"), "{error}");
        }
    }

    #[test]
    fn fixed_json_schema_requires_a_nonempty_unique_valid_schema() {
        let factory = KafkaSourceFactory::new();
        let mut options = fixed_json_source_options();
        options.remove("schema");
        let error = factory.validate(&options).unwrap_err();
        assert!(error.to_string().contains("schema"), "{error}");

        for schema in [
            serde_json::json!({}),
            serde_json::json!([]),
            serde_json::json!([{"name": "", "data_type": "int64"}]),
            serde_json::json!([{"name": "id", "data_type": "unknown"}]),
            serde_json::json!([
                {"name": "id", "data_type": "int64"},
                {"name": "id", "data_type": "string"}
            ]),
        ] {
            options.insert("schema".into(), schema);
            let error = factory.validate(&options).unwrap_err();
            assert!(error.to_string().contains("schema"), "{error}");
        }
    }

    #[tokio::test]
    async fn fixed_json_schema_is_opt_in_and_shares_the_source_schema() {
        use arrow::array::{Float64Array, Int64Array};

        let factory = KafkaSourceFactory::new();
        let mut options = fixed_json_source_options();
        let payload = br#"{"price":1.5,"id":9007199254740993}"#;
        let source = test_source(&factory, &options);
        let SourceSchema::Exact(schema) = source.capabilities().schema else {
            panic!("fixed JSON needs an exact source schema");
        };
        let batch = source
            .ordinary_decoder()
            .decode(payload, &source.config)
            .unwrap();
        let table = batch.table_payload().unwrap();
        assert!(Arc::ptr_eq(table.schema(), &schema));
        let record = &table.batches()[0];
        assert_eq!(record.num_rows(), 1);
        assert_eq!(record.column(1).null_count(), 1);
        assert_eq!(
            record.column(0).as_any().downcast_ref::<Int64Array>(),
            Some(&Int64Array::from(vec![9_007_199_254_740_993]))
        );
        assert_eq!(
            record.column(2).as_any().downcast_ref::<Float64Array>(),
            Some(&Float64Array::from(vec![1.5]))
        );

        for choice in [Some(Value::Bool(false)), None] {
            if let Some(value) = choice {
                options.insert("fixed_json_schema".into(), value);
            } else {
                options.remove("fixed_json_schema");
            }
            let legacy = test_source(&factory, &options);
            let error = legacy
                .ordinary_decoder()
                .decode(payload, &legacy.config)
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("payload fields do not match the explicit schema"),
                "{error}"
            );
        }

        options.remove("schema");
        let inferred = test_source(&factory, &options);
        assert!(matches!(
            inferred.capabilities().schema,
            SourceSchema::DynamicOrUnknown
        ));
        assert_eq!(
            inferred
                .ordinary_decoder()
                .decode(payload, &inferred.config)
                .unwrap()
                .num_rows(),
            1
        );
    }

    #[tokio::test]
    async fn fixed_json_schema_enforces_fields_numbers_and_decode_bounds() {
        let factory = KafkaSourceFactory::new();
        let mut options = fixed_json_source_options();
        options.insert("max_batch_rows".into(), Value::from(2));
        let source = test_source(&factory, &options);
        for payload in [
            r#"{"id":1,"price":1.5,"sentinel-field":0}"#,
            r#"{"price":1.5}"#,
            r#"{"id":null,"price":1.5}"#,
            r#"{"id":1.5,"price":1.5}"#,
            r#"{"id":1e0,"price":1}"#,
            r#"{"id":-9223372036854775809,"price":1}"#,
            r#"{"id":1,"price":1,}"#,
            r#"{"id":1,"price":1.5,}"#,
            "",
        ] {
            let error = source
                .ordinary_decoder()
                .decode(payload.as_bytes(), &source.config)
                .unwrap_err();
            assert!(!error.to_string().contains("sentinel-field"), "{error}");
        }

        let two_rows = br#"{"id":1,"price":1.5}
{"id":2,"price":2.5,"label":null}"#;
        let batch = source
            .ordinary_decoder()
            .decode(two_rows, &source.config)
            .unwrap();
        assert_eq!(batch.num_rows(), 2);
        let three_rows = br#"{"id":1,"price":1.5}
{"id":2,"price":2.5}
{"id":3,"price":3.5}"#;
        let error = source
            .ordinary_decoder()
            .decode(three_rows, &source.config)
            .unwrap_err();
        assert!(
            error.to_string().contains("batch row or byte limits"),
            "{error}"
        );

        options.insert("max_batch_bytes".into(), Value::from(1));
        let source = test_source(&factory, &options);
        let error = source
            .ordinary_decoder()
            .decode(two_rows, &source.config)
            .unwrap_err();
        assert!(
            error.to_string().contains("batch row or byte limits"),
            "{error}"
        );
    }

    #[test]
    fn decode_failures_carry_record_coordinates_without_payload() {
        let decoders = KafkaDecoderRegistry::default();
        let config = KafkaSourceConfig::from_options(&source_options("json")).unwrap();
        let decoder = config.decoder(&decoders).unwrap();
        let poison = b"{\"id\":\"sentinel-leak-marker\",\"label\":\"one\"}\n";
        let error = decoder
            .decode(poison, &config)
            .expect_err("a poison record fails to decode");
        let wrapped = decode_failure(&config.topic, 3, 42, error);
        let message = wrapped.to_string();
        assert!(message.contains("topic \"events\""), "{message}");
        assert!(message.contains("partition 3"), "{message}");
        assert!(message.contains("offset 42"), "{message}");
        assert!(!message.contains("sentinel-leak-marker"), "{message}");
    }

    #[tokio::test]
    async fn fixed_json_decode_errors_keep_coordinates_without_payloads() {
        let source = test_source(&KafkaSourceFactory::new(), &fixed_json_source_options());
        let error = source
            .ordinary_decoder()
            .decode(
                br#"{"id":1,"price":2,"private-payload-key":0}"#,
                &source.config,
            )
            .unwrap_err();
        let message = decode_failure(&source.config.topic, 3, 42, error).to_string();
        assert!(message.contains("partition 3 offset 42"), "{message}");
        assert!(!message.contains("private-payload-key"), "{message}");
    }

    #[test]
    fn configuration_rejects_ambiguous_partitions_formats_and_bounds() {
        let mut candidate = source_options("future");
        assert!(KafkaSourceConfig::from_options(&candidate).is_err());

        candidate = source_options("json");
        candidate.insert("partitions".into(), Value::Array(Vec::new()));
        assert!(KafkaSourceConfig::from_options(&candidate).is_err());

        candidate = source_options("json");
        candidate.insert("partitions".into(), serde_json::json!([1, 0, 1]));
        assert_eq!(
            KafkaSourceConfig::from_options(&candidate)
                .unwrap()
                .partitions,
            vec![0, 1]
        );

        for field in ["max_batch_rows", "max_batch_bytes"] {
            candidate = source_options("json");
            candidate.insert(field.into(), Value::from(0));
            assert!(
                KafkaSourceConfig::from_options(&candidate).is_err(),
                "{field}"
            );
        }
    }

    #[tokio::test]
    async fn durable_cursor_shape_is_strict_and_partition_bound() {
        let mut candidate = source_options("json");
        candidate.insert("partitions".into(), serde_json::json!([0, 2]));
        let mut source =
            KafkaSource::new(KafkaSourceConfig::from_options(&candidate).unwrap()).unwrap();
        source.offsets = BTreeMap::from([(0, 7), (2, 9)]);
        source.sequence = 3;
        let cursor = source.cursor_from_offsets().unwrap();
        let (offsets, sequence) = source.state_from_cursor(&cursor).unwrap();
        assert_eq!(offsets, source.offsets);
        assert_eq!(sequence, 3);
        source.open(Some(cursor)).await.unwrap();

        let wrong_order = Cursor::unbound(
            2_u64.to_be_bytes().to_vec(),
            BTreeMap::from([
                ("offsets".into(), serde_json::json!({"0": 7, "2": 9})),
                ("sequence".into(), Value::from(3)),
            ]),
        )
        .unwrap();
        assert!(source.state_from_cursor(&wrong_order).is_err());

        let wrong_partitions = Cursor::unbound(
            3_u64.to_be_bytes().to_vec(),
            BTreeMap::from([
                ("offsets".into(), serde_json::json!({"0": 7})),
                ("sequence".into(), Value::from(3)),
            ]),
        )
        .unwrap();
        assert!(source.state_from_cursor(&wrong_partitions).is_err());
    }

    #[test]
    fn protobuf_source_options_validate_their_required_companions() {
        assert!(matches!(
            KafkaFormat::parse("protobuf").expect("protobuf is a known payload format"),
            KafkaFormat::Protobuf
        ));

        let mut missing_descriptor = source_options("protobuf");
        missing_descriptor.insert("message".into(), Value::String("events.Order".into()));
        let error = KafkaSourceConfig::from_options(&missing_descriptor)
            .expect_err("protobuf without a descriptor set fails closed");
        assert!(error.to_string().contains("descriptor_set"), "{error}");

        let mut missing_message = source_options("protobuf");
        missing_message.insert("descriptor_set".into(), Value::String("orders.pb".into()));
        let error = KafkaSourceConfig::from_options(&missing_message)
            .expect_err("protobuf without a message name fails closed");
        assert!(error.to_string().contains("message"), "{error}");

        let mut missing_schema = source_options("protobuf");
        missing_schema.insert("descriptor_set".into(), Value::String("orders.pb".into()));
        missing_schema.insert("message".into(), Value::String("events.Order".into()));
        missing_schema.remove("schema");
        let error = KafkaSourceConfig::from_options(&missing_schema)
            .expect_err("protobuf without an explicit schema fails closed");
        assert!(error.to_string().contains("schema"), "{error}");
    }

    #[test]
    fn protobuf_payloads_decode_through_the_source_config() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = protobuf::fixtures::write_descriptor_set(directory.path());
        let mut options = source_options("protobuf");
        options.insert(
            "descriptor_set".into(),
            Value::String(path.to_string_lossy().into_owned()),
        );
        options.insert(
            "message".into(),
            Value::String(protobuf::fixtures::ORDER_MESSAGE.into()),
        );
        let config = KafkaSourceConfig::from_options(&options).expect("protobuf config parses");
        let payload = protobuf::fixtures::order_payload(&[
            ("id", prost_reflect::Value::I64(3)),
            ("label", prost_reflect::Value::String("three".to_string())),
        ]);
        let decoders = KafkaDecoderRegistry::default();
        let batch = config
            .decode(&payload, &decoders)
            .expect("protobuf payload decodes");
        assert_eq!(batch.num_rows(), 1);

        let mut stale = config.clone();
        stale.message = Some("events.Missing".into());
        assert!(
            stale.decode(&payload, &decoders).is_err(),
            "an unknown message name fails at decoder construction"
        );
    }

    struct RenamedJsonDecoder;

    impl FormatDecoder for RenamedJsonDecoder {
        fn identity(&self) -> FormatIdentity {
            FormatIdentity::new("orders-json", "1").expect("decoder identity")
        }

        fn decode(
            &self,
            bytes: &[u8],
            bounds: &DecodeBounds,
            schema: &[ArrowFieldSpec],
        ) -> Result<Batch> {
            JsonLinesCodec::new(json_lines::IDENTITY_VERSION)?.decode(bytes, bounds, schema)
        }
    }

    struct JsonShadowDecoder;

    impl FormatDecoder for JsonShadowDecoder {
        fn identity(&self) -> FormatIdentity {
            FormatIdentity::new("json", "9").expect("decoder identity")
        }

        fn decode(
            &self,
            bytes: &[u8],
            bounds: &DecodeBounds,
            schema: &[ArrowFieldSpec],
        ) -> Result<Batch> {
            JsonLinesCodec::new(json_lines::IDENTITY_VERSION)?.decode(bytes, bounds, schema)
        }
    }

    fn custom_source_options() -> JsonMap {
        let mut options = source_options("custom");
        options.insert(
            "decoder".into(),
            serde_json::json!({"name": "orders-json", "version": "1"}),
        );
        options
    }

    #[test]
    fn custom_format_validates_its_decoder_companion() {
        let mut missing = source_options("custom");
        let error = KafkaSourceConfig::from_options(&missing)
            .expect_err("custom without a decoder identity fails closed");
        assert!(error.to_string().contains("decoder"), "{error}");

        missing.insert("decoder".into(), serde_json::json!({"name": "orders-json"}));
        let error = KafkaSourceConfig::from_options(&missing)
            .expect_err("a decoder identity without a version fails closed");
        assert!(error.to_string().contains("version"), "{error}");

        let mut wrong_format = source_options("json");
        wrong_format.insert(
            "decoder".into(),
            serde_json::json!({"name": "orders-json", "version": "1"}),
        );
        let error = KafkaSourceConfig::from_options(&wrong_format)
            .expect_err("the decoder option applies to the custom format only");
        assert!(error.to_string().contains("custom"), "{error}");

        for key in ["descriptor_set", "message"] {
            let mut misplaced = source_options("custom");
            misplaced.insert(
                "decoder".into(),
                serde_json::json!({"name": "orders-json", "version": "1"}),
            );
            misplaced.insert(key.into(), Value::String("value".into()));
            let error = KafkaSourceConfig::from_options(&misplaced)
                .expect_err("protobuf companions apply to the protobuf format only");
            assert!(error.to_string().contains("protobuf"), "{key}: {error}");
        }
    }

    #[test]
    fn custom_decoders_register_resolve_and_decode() {
        let registry = KafkaDecoderRegistry::default();
        registry
            .register(Arc::new(RenamedJsonDecoder))
            .expect("decoder registers");
        let error = registry
            .register(Arc::new(RenamedJsonDecoder))
            .expect_err("duplicate identities conflict");
        assert!(matches!(error, CalcFlowError::Conflict { .. }), "{error}");
        let error = registry
            .register(Arc::new(JsonShadowDecoder))
            .expect_err("built-in format names are reserved");
        assert!(error.to_string().contains("shadows"), "{error}");
        let missing = FormatIdentity::new("missing", "1").expect("identity");
        assert!(
            registry.resolve(&missing).is_err(),
            "unknown identities fail"
        );

        let config =
            KafkaSourceConfig::from_options(&custom_source_options()).expect("custom parses");
        let batch = config
            .decode(b"{\"id\":1,\"label\":\"one\"}\n", &registry)
            .expect("the registered decoder decodes");
        assert_eq!(batch.num_rows(), 1);

        let factory = KafkaSourceFactory::new()
            .with_decoder(Arc::new(RenamedJsonDecoder))
            .expect("factory accepts the decoder");
        factory
            .validate(&custom_source_options())
            .expect("option shape validates without opening");

        let mut unknown = custom_source_options();
        unknown.insert(
            "decoder".into(),
            serde_json::json!({"name": "missing", "version": "1"}),
        );
        factory
            .validate(&unknown)
            .expect("validation stays data-only; resolution happens at open");
        let error = KafkaSource::with_decoders(
            KafkaSourceConfig::from_options(&unknown).expect("options parse"),
            &KafkaDecoderRegistry::default(),
        )
        .err()
        .expect("an unregistered decoder identity fails at open");
        assert!(error.to_string().contains("missing/1"), "{error}");
    }

    fn sink_options(format: &str) -> JsonMap {
        BTreeMap::from([
            (
                "bootstrap_servers".into(),
                Value::String("127.0.0.1:1".into()),
            ),
            ("topic".into(), Value::String("events".into())),
            ("ledger_topic".into(), Value::String("events-ledger".into())),
            ("pipeline".into(), Value::String("orders".into())),
            ("output".into(), Value::String("events".into())),
            ("format".into(), Value::String(format.into())),
        ])
    }

    #[test]
    fn prepared_recovery_evidence_binds_target_topic() {
        let config = KafkaSinkConfig::from_options(&sink_options("json")).expect("config");
        let records = vec![b"one".to_vec()];
        let evidence = prepared_kafka_evidence(
            &config,
            calc_flow::Epoch::INITIAL,
            1,
            &"a".repeat(64),
            &records,
        )
        .unwrap();
        validate_prepared_evidence(
            &config,
            calc_flow::Epoch::INITIAL,
            &evidence,
            &records,
            Some(&"a".repeat(64)),
        )
        .expect("matching topic is recoverable");
        crate::evidence::assert_recovery_contract(&evidence, "topic", |candidate| {
            validate_prepared_evidence(
                &config,
                calc_flow::Epoch::INITIAL,
                candidate,
                &records,
                Some(&"a".repeat(64)),
            )
            .is_ok()
        });
        let mut wrong_schema = evidence.clone();
        wrong_schema.insert("schema_hash".into(), Value::String("b".repeat(64)));
        assert!(
            validate_prepared_evidence(
                &config,
                calc_flow::Epoch::INITIAL,
                &wrong_schema,
                &records,
                Some(&"a".repeat(64)),
            )
            .is_err(),
            "live evidence cannot claim another Arrow schema"
        );
        let mut foreign = evidence.clone();
        foreign.insert("topic".into(), Value::String("other-topic".into()));
        assert!(
            validate_prepared_evidence(
                &config,
                calc_flow::Epoch::INITIAL,
                &foreign,
                &records,
                None
            )
            .is_err(),
            "another target topic must fail closed"
        );
        let mut missing = evidence;
        missing.remove("topic");
        assert!(
            validate_prepared_evidence(
                &config,
                calc_flow::Epoch::INITIAL,
                &missing,
                &records,
                None
            )
            .is_err(),
            "missing target topic must fail closed"
        );
        missing.insert("topic".into(), Value::String(config.topic.clone()));
        missing.insert("format".into(), Value::String("csv".into()));
        assert!(
            validate_prepared_evidence(
                &config,
                calc_flow::Epoch::INITIAL,
                &missing,
                &records,
                None
            )
            .is_err(),
            "a different wire format must fail closed"
        );
    }

    #[test]
    fn ledger_marker_binds_target_topic() {
        let marker = |topic: Option<&str>| {
            let mut payload = serde_json::json!({
                "epoch": 1,
                "transactional_id": "calc-flow-test",
                "schema_hash": "a".repeat(64),
                "segment_sha256": "a".repeat(64),
            });
            if let Some(topic) = topic {
                payload["topic"] = Value::String(topic.into());
            }
            serde_json::from_value::<KafkaLedgerMarker>(payload).expect("marker parses")
        };
        validate_ledger_marker_target(&marker(Some("events")), "events")
            .expect("matching target recovers");
        assert!(validate_ledger_marker_target(&marker(Some("other")), "events").is_err());
        assert!(validate_ledger_marker_target(&marker(None), "events").is_err());
        let expected = BTreeMap::from([("schema_hash".into(), Value::String("a".repeat(64)))]);
        validate_ledger_marker_schema(&marker(Some("events")), &expected)
            .expect("matching schema recovers");
        let changed = BTreeMap::from([("schema_hash".into(), Value::String("b".repeat(64)))]);
        assert!(validate_ledger_marker_schema(&marker(Some("events")), &changed).is_err());
    }

    #[test]
    fn durable_record_framing_round_trips_and_rejects_truncated_segments() {
        let records = vec![b"one".to_vec(), Vec::new(), b"three".to_vec()];
        let encoded = encode_records(&records).unwrap();
        assert_eq!(decode_records(&encoded).unwrap(), records);

        let empty = encode_records(&[]).unwrap();
        assert_eq!(empty.len(), 8);
        assert!(decode_records(&empty).unwrap().is_empty());

        let count = u64::from_be_bytes(encoded[0..8].try_into().unwrap());
        assert_eq!(count, 3);

        let truncated_header = &encoded[..7];
        let error = decode_records(truncated_header).unwrap_err();
        assert!(error.to_string().contains("truncated"), "{error}");

        let truncated_record = &encoded[..encoded.len() - 1];
        let error = decode_records(truncated_record).unwrap_err();
        assert!(error.to_string().contains("truncated"), "{error}");

        let mut lying_count = encoded.clone();
        lying_count[0..8].copy_from_slice(&4_u64.to_be_bytes());
        let error = decode_records(&lying_count).unwrap_err();
        assert!(error.to_string().contains("truncated"), "{error}");

        let mut huge_length = encoded.clone();
        huge_length[8..16].copy_from_slice(&u64::MAX.to_be_bytes());
        let error = decode_records(&huge_length).unwrap_err();
        assert!(error.to_string().contains("exhausted"), "{error}");

        let mut trailing = encoded.clone();
        trailing.push(0);
        let error = decode_records(&trailing).unwrap_err();
        assert!(error.to_string().contains("trailing bytes"), "{error}");
    }

    #[test]
    fn corrupt_record_counts_fail_closed_without_preallocating() {
        let records = vec![b"one".to_vec()];
        let encoded = encode_records(&records).unwrap();
        for count in [u64::MAX, (1 << 48) + 1] {
            let mut corrupt = encoded.clone();
            corrupt[0..8].copy_from_slice(&count.to_be_bytes());
            let error = decode_records(&corrupt)
                .expect_err("a corrupt record count fails closed instead of aborting");
            assert!(error.to_string().contains("truncated"), "{error}");
        }
    }

    #[test]
    fn schema_hash_distinguishes_equal_wire_payloads() {
        use arrow::datatypes::{DataType, Field, Schema};

        let narrow = Schema::new(vec![Field::new("a", DataType::Int32, false)]);
        let wide = Schema::new(vec![Field::new("a", DataType::Int64, false)]);
        assert_ne!(
            kafka_schema_hash(KafkaFormat::Json, Some(&narrow)),
            kafka_schema_hash(KafkaFormat::Json, Some(&wide)),
        );
    }

    #[test]
    fn sasl_tls_options_use_a_secret_and_configure_librdkafka() {
        let mut options = sink_options("json");
        options.insert("security_protocol".into(), Value::String("sasl_ssl".into()));
        options.insert(
            "sasl_mechanism".into(),
            Value::String("SCRAM-SHA-512".into()),
        );
        options.insert("sasl_username".into(), Value::String("worker".into()));
        options.insert(
            "ssl_ca_location".into(),
            Value::String("/tmp/ca.pem".into()),
        );
        calc_flow::validate_connector_options(&kafka_connector_descriptor(), &options)
            .expect("security options are declared");
        let config = KafkaSinkConfig::from_options(&options).expect("SASL over TLS parses");
        let password = SecretHandle::from_bytes(b"private-password");
        let client =
            kafka_client_config(&config.bootstrap_servers, &config.security, Some(&password))
                .expect("resolved password configures client");
        assert_eq!(client.get("security.protocol"), Some("sasl_ssl"));
        assert_eq!(client.get("sasl.mechanism"), Some("SCRAM-SHA-512"));
        assert_eq!(client.get("sasl.username"), Some("worker"));
        assert_eq!(client.get("sasl.password"), Some("private-password"));
        assert_eq!(client.get("ssl.ca.location"), Some("/tmp/ca.pem"));
        assert!(kafka_client_config(&config.bootstrap_servers, &config.security, None).is_err());

        options.insert("sasl_password".into(), Value::String("literal".into()));
        assert!(
            calc_flow::validate_connector_options(&kafka_connector_descriptor(), &options).is_err(),
            "passwords are secret references, never project options"
        );
        assert!(KafkaSinkConfig::from_options(&options).is_err());
    }

    #[test]
    fn security_options_reject_incomplete_or_incompatible_combinations() {
        let mut options = sink_options("json");
        options.insert("security_protocol".into(), Value::String("sasl_ssl".into()));
        assert!(KafkaSinkConfig::from_options(&options).is_err());
        options.insert("sasl_mechanism".into(), Value::String("PLAIN".into()));
        options.insert("sasl_username".into(), Value::String("worker".into()));
        assert!(KafkaSinkConfig::from_options(&options).is_ok());
        options.insert(
            "security_protocol".into(),
            Value::String("plaintext".into()),
        );
        assert!(KafkaSinkConfig::from_options(&options).is_err());
        options.remove("sasl_mechanism");
        options.remove("sasl_username");
        options.insert(
            "ssl_ca_location".into(),
            Value::String("/tmp/ca.pem".into()),
        );
        assert!(KafkaSinkConfig::from_options(&options).is_err());

        let mut public_config = KafkaSinkConfig::from_options(&sink_options("json")).unwrap();
        public_config.security.protocol = KafkaSecurityProtocol::SaslSsl;
        assert!(OrdinaryKafkaSink::new(public_config).is_err());
    }

    struct NoSecrets;

    impl SecretResolver for NoSecrets {
        fn has_reference(&self, _reference: &SecretReference) -> Option<bool> {
            Some(false)
        }

        fn resolve(&self, _reference: &SecretReference) -> Result<SecretHandle> {
            unreachable!("plaintext must not resolve a password")
        }
    }

    struct PasswordResolver;

    impl SecretResolver for PasswordResolver {
        fn has_reference(&self, reference: &SecretReference) -> Option<bool> {
            Some(reference.key == "sasl_password")
        }

        fn resolve(&self, reference: &SecretReference) -> Result<SecretHandle> {
            assert_eq!(reference.key, "sasl_password");
            Ok(SecretHandle::from_bytes(b"private-password"))
        }
    }

    struct UnresolvedPasswordReference;

    impl SecretResolver for UnresolvedPasswordReference {
        fn has_reference(&self, reference: &SecretReference) -> Option<bool> {
            Some(reference.key == "sasl_password")
        }

        fn resolve(&self, _reference: &SecretReference) -> Result<SecretHandle> {
            Err(CalcFlowError::NotFound {
                resource: "secret".into(),
                key: "sasl_password".into(),
            })
        }
    }

    struct UnknownPasswordReference;

    impl SecretResolver for UnknownPasswordReference {
        fn resolve(&self, _reference: &SecretReference) -> Result<SecretHandle> {
            Err(CalcFlowError::NotFound {
                resource: "secret".into(),
                key: "sasl_password".into(),
            })
        }
    }

    #[tokio::test]
    async fn factories_resolve_sasl_password_for_source_and_sink() {
        let security = [
            ("security_protocol".into(), Value::String("sasl_ssl".into())),
            ("sasl_mechanism".into(), Value::String("PLAIN".into())),
            ("sasl_username".into(), Value::String("worker".into())),
        ];
        let mut source = source_options("json");
        source.extend(security.clone());
        KafkaSourceFactory::new()
            .open(&source, &PasswordResolver)
            .await
            .expect("source factory uses password secret");

        let mut sink = sink_options("json");
        sink.extend(security);
        KafkaSinkFactory::new()
            .open(&sink, &PasswordResolver)
            .await
            .expect("sink factory uses password secret");
    }

    #[tokio::test]
    async fn plaintext_binding_rejects_supplied_password_secret() {
        let error = KafkaSinkFactory::new()
            .open(&sink_options("json"), &PasswordResolver)
            .await
            .err()
            .expect("plaintext must reject a supplied SASL password");
        assert!(error.to_string().contains("sasl_password"), "{error}");
        let error = KafkaSinkFactory::new()
            .open(&sink_options("json"), &UnresolvedPasswordReference)
            .await
            .err()
            .expect("an unresolved declared password still blocks plaintext");
        assert!(error.to_string().contains("sasl_password"), "{error}");
        let error = KafkaSinkFactory::new()
            .open(&sink_options("json"), &UnknownPasswordReference)
            .await
            .err()
            .expect("unknown secret presence cannot allow plaintext");
        assert!(error.to_string().contains("sasl_password"), "{error}");
    }

    fn sample_batch() -> Batch {
        use arrow::array::Int64Array;
        use arrow::datatypes::{DataType, Field, Schema};
        use arrow::record_batch::RecordBatch;
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
        let record = RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(vec![1, 2]))])
            .expect("record batch");
        Batch::table(
            vec![record],
            BatchMetadata::new("test", 1, BTreeMap::new()).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn sinks_reject_the_source_only_protobuf_format() {
        for format in ["protobuf", "custom"] {
            let error = KafkaSinkConfig::from_options(&sink_options(format))
                .expect_err("sinks cannot encode source-only payloads");
            assert!(error.to_string().contains("format"), "{format}: {error}");
        }
    }

    #[test]
    fn sink_parsing_and_encoding_share_one_format_guard() {
        for format in ["protobuf", "custom"] {
            let parse_error = KafkaSinkConfig::from_options(&sink_options(format))
                .expect_err("source-only formats are rejected at parse");
            let parsed = KafkaFormat::parse(format).expect("known format");
            let encode_error = encode_kafka_payload(parsed, &sample_batch())
                .expect_err("source-only formats are rejected at encode");
            let parse_message = parse_error.to_string();
            let encode_message = encode_error.to_string();
            assert!(
                parse_message.contains(SINK_FORMAT_MESSAGE),
                "{format}: {parse_message}"
            );
            assert!(
                encode_message.contains(SINK_FORMAT_MESSAGE),
                "{format}: {encode_message}"
            );
        }

        let json = encode_kafka_payload(KafkaFormat::Json, &sample_batch())
            .expect("json encodes through the shared helper");
        assert_eq!(json, b"{\"a\":1}\n{\"a\":2}\n".to_vec());
    }

    #[test]
    fn source_capabilities_preserve_exact_schema_and_bounds() {
        let config = KafkaSourceConfig::from_options(&source_options("json")).unwrap();
        let schema = SourceSchema::Exact(schema_from_spec(&config.schema).unwrap());
        let bounds = DecodeBounds::new(config.max_batch_rows, config.max_batch_bytes).unwrap();
        let capabilities = source_capabilities(schema.clone(), bounds);
        let SourceSchema::Exact(actual) = capabilities.schema else {
            panic!("the frozen Kafka schema must remain exact")
        };
        let SourceSchema::Exact(expected) = schema else {
            unreachable!("the fixture constructs an exact schema")
        };
        assert_eq!(actual, expected);
        assert_eq!(capabilities.max_batch_rows, 8192);
        assert_eq!(capabilities.max_batch_bytes, 8 * 1024 * 1024);
        assert_eq!(
            capabilities.native_watermarks,
            calc_flow::NativeWatermarkCapability::NeverEmits
        );
    }

    #[tokio::test]
    async fn kafka_non_transactional_sink_and_tuning_options_configure_clients() {
        let mut src_opts = source_options("json");
        src_opts.insert("fetch.min.bytes".into(), Value::from(65_536));
        src_opts.insert("fetch.wait.max.ms".into(), Value::from(20));
        src_opts.insert("max.partition.fetch.bytes".into(), Value::from(4_194_304));
        src_opts.insert("fetch.max.bytes".into(), Value::from(67_108_864));
        src_opts.insert("queued.min.messages".into(), Value::from(200_000));
        src_opts.insert("socket.receive.buffer.bytes".into(), Value::from(1_048_576));
        calc_flow::validate_connector_options(
            &KafkaSourceFactory::new().read_descriptor(),
            &src_opts,
        )
        .expect("source tuning options are declared");
        let parsed = KafkaSourceFactory::parse_source_options(&src_opts)
            .expect("source tuning options parse");
        let client = parsed.client_config(None).unwrap();
        assert_eq!(client.get("fetch.min.bytes"), Some("65536"));
        assert_eq!(client.get("max.partition.fetch.bytes"), Some("4194304"));

        let mut sink_opts = JsonMap::from([
            (
                "bootstrap_servers".into(),
                Value::String("localhost:1".into()),
            ),
            ("topic".into(), Value::String("out".into())),
            ("format".into(), Value::String("json".into())),
            ("transactional".into(), Value::Bool(false)),
            ("linger.ms".into(), Value::from(2)),
            ("batch.size".into(), Value::from(524_288)),
            ("batch.num.messages".into(), Value::from(20_000)),
            ("queue.buffering.max.messages".into(), Value::from(500_000)),
            ("queue.buffering.max.kbytes".into(), Value::from(524_288)),
            ("message.max.bytes".into(), Value::from(4_194_304)),
            ("socket.send.buffer.bytes".into(), Value::from(1_048_576)),
            ("compression.codec".into(), Value::String("lz4".into())),
            ("acks".into(), Value::String("1".into())),
        ]);
        let sink_factory = KafkaSinkFactory::new();
        calc_flow::validate_connector_options(&sink_factory.write_descriptor(), &sink_opts)
            .expect("ordinary sink tuning options are declared");
        let caps = sink_factory.capabilities(&sink_opts).unwrap();
        assert_eq!(caps.transaction, TransactionSupport::None);
        assert!(
            sink_factory
                .open_transactional(&sink_opts, &NoSecrets)
                .await
                .unwrap()
                .is_none()
        );
        sink_factory
            .open(&sink_opts, &NoSecrets)
            .await
            .expect("ordinary pipelined Kafka sink opens without ledger_topic");

        sink_opts.insert("transactional".into(), Value::Bool(true));
        sink_opts.insert("ledger_topic".into(), Value::String("ledger".into()));
        sink_opts.insert("pipeline".into(), Value::String("pipe".into()));
        sink_opts.insert("output".into(), Value::String("out".into()));
        assert!(
            KafkaSinkConfig::from_options(&sink_opts).is_err(),
            "transactional sinks must reject acks != all"
        );
    }

    #[test]
    fn kafka_arrow_ipc_format_parses_and_round_trips_schema() {
        let format = KafkaFormat::parse("arrow_ipc").expect("arrow_ipc format parses");
        let batch = sample_batch();
        let encoded = encode_kafka_payload(format, &batch).expect("arrow_ipc encodes");
        let mut src_opts = source_options("arrow_ipc");
        src_opts.insert(
            "schema".into(),
            serde_json::json!([{"name": "a", "data_type": "int64", "nullable": false}]),
        );
        let cfg = KafkaSourceConfig::from_options(&src_opts).expect("arrow_ipc source parses");
        let decoded = cfg
            .decode(&encoded, &KafkaDecoderRegistry::default())
            .expect("arrow_ipc decodes");
        assert_eq!(decoded.num_rows(), batch.num_rows());

        // Empty batch round-trip preserves schema.
        let empty_schema = batch.table_payload().unwrap().schema().clone();
        let empty = Batch::table(
            vec![RecordBatch::new_empty(empty_schema)],
            BatchMetadata::default(),
        )
        .unwrap();
        let empty_encoded = encode_kafka_payload(format, &empty).unwrap();
        let empty_decoded = cfg
            .decode(&empty_encoded, &KafkaDecoderRegistry::default())
            .unwrap();
        assert_eq!(empty_decoded.num_rows(), 0);

        // Schema mismatch and corrupt payloads fail closed.
        let mut wrong_opts = source_options("arrow_ipc");
        wrong_opts.insert(
            "schema".into(),
            serde_json::json!([{"name": "id", "data_type": "string", "nullable": false}]),
        );
        let wrong_cfg = KafkaSourceConfig::from_options(&wrong_opts).unwrap();
        assert!(
            wrong_cfg
                .decode(&encoded, &KafkaDecoderRegistry::default())
                .is_err()
        );
        assert!(
            cfg.decode(b"not-arrow-ipc", &KafkaDecoderRegistry::default())
                .is_err()
        );

        // Sink descriptor advertises arrow_ipc.
        let sink_desc = KafkaSinkFactory::new().write_descriptor();
        assert!(
            sink_desc
                .formats
                .iter()
                .any(|f| f.name.as_ref() == ARROW_IPC_FORMAT)
        );
    }

    #[test]
    fn kafka_decode_concurrency_option_validates_bounds_and_source_only() {
        let factory = KafkaSourceFactory::new();
        let mut opts = fixed_json_source_options();
        opts.insert("decode_concurrency".into(), Value::from(4));
        calc_flow::validate_connector_options(factory.descriptor(), &opts)
            .expect("decode_concurrency is declared in source config schema");
        factory
            .validate(&opts)
            .expect("decode_concurrency=4 validates");
        for bad in [Value::from(0), Value::from(17), Value::from("4")] {
            opts.insert("decode_concurrency".into(), bad);
            assert!(factory.validate(&opts).is_err());
        }
        let mut sink = sink_options("json");
        sink.insert("decode_concurrency".into(), Value::from(4));
        assert!(KafkaSinkFactory::new().validate(&sink).is_err());
    }
}
