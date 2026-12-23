//! Read committed, delete-retained Kafka history with a stable cut per partition.

use std::sync::Arc;
use std::time::{Duration, Instant};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use arrow::{datatypes::SchemaRef, record_batch::RecordBatch};
use async_trait::async_trait;
use calc_flow::{
    CalcFlowError, ConnectorDescriptor, ConnectorKind, DeliveryCapability, FiniteSourceFactory,
    JsonMap, OpenedFiniteSource, ProjectSourceBinding, ReplayCapability, Result, SecretResolver,
    TransactionSupport,
};
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::{DataFusionError, Result as FusionResult};
use datafusion::execution::TaskContext;
use datafusion::logical_expr::{Expr, TableType};
use datafusion::physical_plan::stream::RecordBatchReceiverStreamBuilder;
use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
use datafusion::physical_plan::{ExecutionPlan, SendableRecordBatchStream};
use rdkafka::admin::{AdminClient, AdminOptions, ResourceSpecifier};
use rdkafka::client::DefaultClientContext;
use rdkafka::consumer::{BaseConsumer, Consumer};
use rdkafka::error::KafkaError;
use rdkafka::message::{BorrowedMessage, Message};
use rdkafka::{ClientConfig, Offset, TopicPartitionList};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinSet;

use super::{KafkaSecurityConfig, fail, kafka_client_config, kafka_connector_descriptor};
use crate::arrow_schema::schema_from_spec;
use crate::fixed_json::FixedGroupDecoder;
use crate::json_lines;
use crate::options::{required_string, u64_option};

const BROKER_WAIT: Duration = Duration::from_secs(2);
const RECEIVE_WAIT: Duration = Duration::from_millis(50);
const IDLE_LIMIT: Duration = Duration::from_secs(10);
const MAX_PARTITIONS: usize = 64;
const DEFAULT_ROWS: usize = 8192;
const DEFAULT_BYTES: usize = 8 * 1024 * 1024;
const MAX_ROWS: usize = 1_000_000;
const MAX_BYTES: usize = 64 * 1024 * 1024;
const CHANNEL_CAPACITY: usize = 8;
const MAX_HISTORY_GROUP_ROWS: usize = 4096;

const OPTIONS: &[(&str, &str)] = &[
    ("bootstrap_servers", "string"),
    ("security_protocol", "string"),
    ("ssl_ca_location", "string"),
    ("sasl_mechanism", "string"),
    ("sasl_username", "string"),
    ("topic", "string"),
    ("start_offsets", "object"),
    ("max_batch_rows", "u64"),
    ("max_batch_bytes", "u64"),
];

fn invalid(field: &str, message: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: field.into(),
        message: message.into(),
    }
}

fn parse_start(partition: &str, offset: &Value) -> Result<(i32, i64)> {
    let key = partition
        .parse::<i32>()
        .ok()
        .filter(|value| *value >= 0 && value.to_string() == partition)
        .ok_or_else(|| {
            invalid(
                "start_offsets",
                "partition keys must be canonical nonnegative i32 integers",
            )
        })?;
    let value = offset
        .as_i64()
        .filter(|value| *value >= 0)
        .ok_or_else(|| invalid("start_offsets", "offsets must be nonnegative i64 integers"))?;
    Ok((key, value))
}

fn parse_starts(options: &JsonMap) -> Result<BTreeMap<i32, i64>> {
    let starts = options
        .get("start_offsets")
        .and_then(Value::as_object)
        .filter(|starts| (1..=MAX_PARTITIONS).contains(&starts.len()))
        .ok_or_else(|| {
            invalid(
                "start_offsets",
                "expected one to 64 explicitly assigned partitions",
            )
        })?;
    starts
        .iter()
        .map(|(key, value)| parse_start(key, value))
        .collect()
}

fn limit(options: &JsonMap, key: &str, default: usize, maximum: usize) -> Result<usize> {
    let Some(setting) = u64_option(options, key)? else {
        return Ok(default);
    };
    usize::try_from(setting)
        .ok()
        .filter(|value| (1..=maximum).contains(value))
        .ok_or_else(|| invalid(key, &format!("must be between 1 and {maximum}")))
}

fn validate_binding(binding: &ProjectSourceBinding) -> Result<()> {
    if !binding
        .format
        .as_ref()
        .is_some_and(|format| format.name == "json" && format.version == "1")
    {
        return Err(invalid("format", "finite Kafka history requires json/1"));
    }
    if let Some(option) = binding
        .options
        .keys()
        .find(|key| !OPTIONS.iter().any(|(name, _)| name == key))
    {
        return Err(invalid(option, "unsupported finite Kafka history option"));
    }
    let names: BTreeSet<_> = binding.schema.iter().map(|field| &field.name).collect();
    if names.is_empty() || names.len() != binding.schema.len() {
        return Err(invalid(
            "schema",
            "expected a nonempty declared schema with unique field names",
        ));
    }
    Ok(())
}

struct Settings {
    bootstrap: String,
    security: KafkaSecurityConfig,
    topic: Arc<str>,
    starts: BTreeMap<i32, i64>,
    schema: SchemaRef,
    rows: usize,
    bytes: usize,
}

impl Settings {
    fn parse(binding: &ProjectSourceBinding) -> Result<Self> {
        validate_binding(binding)?;
        let options = &binding.options;
        let (rows, bytes) = limits(options)?;
        Ok(Self {
            bootstrap: required_string(options, "bootstrap_servers")?,
            security: KafkaSecurityConfig::from_options(options)?,
            topic: required_string(options, "topic")?.into(),
            starts: parse_starts(options)?,
            schema: schema_from_spec(&binding.schema)?,
            rows,
            bytes,
        })
    }

    fn client(&self, secrets: &dyn SecretResolver) -> Result<ClientConfig> {
        let password = self.security.resolve_password(secrets)?;
        kafka_client_config(&self.bootstrap, &self.security, password.as_ref())
    }
}

fn history_config(mut config: ClientConfig) -> ClientConfig {
    config
        .set("allow.auto.create.topics", "false")
        .set("isolation.level", "read_committed")
        .set("enable.auto.commit", "false")
        .set("enable.auto.offset.store", "false")
        .set("enable.partition.eof", "true")
        .set("auto.offset.reset", "error")
        .set("fetch.wait.max.ms", "50")
        // A drained finite range should not wait the driver's default second
        // to fetch a trailing transaction marker or receive partition EOF.
        .set("fetch.queue.backoff.ms", "50")
        .set("fetch.max.bytes", DEFAULT_BYTES.to_string())
        .set("queued.min.messages", "100000")
        .set(
            "queued.max.messages.kbytes",
            (DEFAULT_BYTES / 1024).max(65_536).to_string(),
        )
        .set(
            "receive.message.max.bytes",
            (MAX_BYTES + 1024 * 1024).to_string(),
        );
    config
}

fn limits(options: &JsonMap) -> Result<(usize, usize)> {
    Ok((
        limit(options, "max_batch_rows", DEFAULT_ROWS, MAX_ROWS)?,
        limit(options, "max_batch_bytes", DEFAULT_BYTES, MAX_BYTES)?,
    ))
}

pub(super) struct HistoryFactory(ConnectorDescriptor);

impl HistoryFactory {
    pub(super) fn new() -> Self {
        let mut descriptor = kafka_connector_descriptor();
        descriptor.kind = ConnectorKind::Source;
        descriptor.capabilities.snapshot = true;
        descriptor.capabilities.delivery = DeliveryCapability::BestEffort;
        descriptor.capabilities.replay = ReplayCapability::Unreplayable;
        descriptor.capabilities.transaction = TransactionSupport::None;
        descriptor
            .formats
            .retain(|format| format.name.as_ref() == json_lines::IDENTITY);
        descriptor.config_schema = OPTIONS
            .iter()
            .map(|(name, classification)| ((*name).into(), Value::String((*classification).into())))
            .collect();
        Self(descriptor)
    }
}

#[async_trait]
impl FiniteSourceFactory for HistoryFactory {
    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.0
    }

    fn validate(&self, binding: &ProjectSourceBinding) -> Result<()> {
        Settings::parse(binding).map(drop)
    }

    async fn open(
        &self,
        binding: &ProjectSourceBinding,
        secrets: &dyn SecretResolver,
    ) -> Result<OpenedFiniteSource> {
        let settings = Settings::parse(binding)?;
        let config = settings.client(secrets)?;
        let topic = Arc::clone(&settings.topic);
        let (config, ranges) = open_snapshot(config, topic, settings.starts).await?;
        Ok(OpenedFiniteSource {
            provider: Arc::new(HistoryTable {
                scan: Arc::new(Scan {
                    config,
                    topic: settings.topic,
                    schema: settings.schema,
                    rows: settings.rows,
                    bytes: settings.bytes,
                    ranges,
                }),
            }),
            snapshot: None,
        })
    }
}

struct PolicyClient(Option<AdminClient<DefaultClientContext>>);

impl Drop for PolicyClient {
    fn drop(&mut self) {
        if let Some(admin) = self.0.take() {
            // librdkafka joins its native polling thread during destruction.
            tokio::task::spawn_blocking(move || drop(admin));
        }
    }
}

async fn require_delete_policy(config: &ClientConfig, topic: &str) -> Result<()> {
    let admin =
        PolicyClient(Some(config.create().map_err(|_| {
            fail("open", "could not create Kafka configuration client")
        })?));
    let options = AdminOptions::new().request_timeout(Some(BROKER_WAIT));
    let resource = ResourceSpecifier::Topic(topic);
    let request = admin
        .0
        .as_ref()
        .expect("policy client remains owned")
        .describe_configs([&resource], &options);
    let configs = tokio::time::timeout(BROKER_WAIT, request)
        .await
        .map_err(|_| fail("open", "Kafka DescribeConfigs timed out"))?
        .map_err(|_| fail("open", "Kafka DescribeConfigs failed"))?;
    let resource = configs
        .into_iter()
        .next()
        .and_then(std::result::Result::ok)
        .ok_or_else(|| {
            fail(
                "open",
                "cannot establish Kafka topic configuration (DescribeConfigs)",
            )
        })?;
    let delete_only = resource
        .entries
        .iter()
        .any(|entry| entry.name == "cleanup.policy" && entry.value.as_deref() == Some("delete"));
    if !delete_only {
        return Err(fail("open", "Kafka history requires cleanup.policy=delete"));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
struct Range {
    partition: i32,
    start: i64,
    end: i64,
}

type OpenResult = Result<(ClientConfig, Vec<Range>)>;

async fn open_snapshot(
    config: ClientConfig,
    topic: Arc<str>,
    starts: BTreeMap<i32, i64>,
) -> OpenResult {
    require_delete_policy(&config, &topic).await?;
    let config = history_config(config);
    let worker_config = config.clone();
    let mut worker = JoinSet::new();
    let (send, receive) = oneshot::channel();
    worker.spawn_blocking(move || {
        let result = read_ranges(&worker_config, &topic, starts, &send);
        let _ = send.send(result);
    });
    let ranges = receive
        .await
        .map_err(|_| fail("open", "Kafka metadata worker stopped"))??;
    if let Some(Err(_)) = worker.join_next().await {
        return Err(fail("open", "Kafka metadata worker stopped"));
    }
    Ok((config, ranges))
}

fn read_ranges(
    config: &ClientConfig,
    topic: &str,
    starts: BTreeMap<i32, i64>,
    cancel: &oneshot::Sender<Result<Vec<Range>>>,
) -> Result<Vec<Range>> {
    if cancel.is_closed() {
        return Ok(Vec::new());
    }
    let consumer: BaseConsumer = config
        .create()
        .map_err(|_| fail("open", "could not create Kafka offset lookup client"))?;
    let mut ranges = Vec::with_capacity(starts.len());
    for (partition, start) in starts {
        if cancel.is_closed() {
            break;
        }
        ranges.push(freeze_range(&consumer, topic, partition, start)?);
    }
    Ok(ranges)
}

fn freeze_range(consumer: &BaseConsumer, topic: &str, partition: i32, start: i64) -> Result<Range> {
    // `history_config` sets isolation.level=read_committed; librdkafka passes
    // that isolation level to ListOffsets, so the high watermark queried here
    // is the partition's last stable offset rather than the log-end offset.
    let (low, end) = watermarks(consumer, topic, partition, "open")?;
    if !(low..=end).contains(&start) {
        return Err(fail(
            "open",
            &format!(
                "partition {partition}: start offset {start} is outside retained committed range {low}..={end}"
            ),
        ));
    }
    Ok(Range {
        partition,
        start,
        end,
    })
}

fn watermarks(
    consumer: &BaseConsumer,
    topic: &str,
    partition: i32,
    operation: &str,
) -> Result<(i64, i64)> {
    let (low, high) = consumer
        .fetch_watermarks(topic, partition, BROKER_WAIT)
        .map_err(|_| {
            fail(
                operation,
                &format!("partition {partition}: Kafka offset lookup failed"),
            )
        })?;
    if low < 0 || high < low {
        return Err(fail(
            operation,
            &format!("partition {partition}: invalid Kafka watermarks"),
        ));
    }
    Ok((low, high))
}

struct Scan {
    config: ClientConfig,
    topic: Arc<str>,
    schema: SchemaRef,
    rows: usize,
    bytes: usize,
    ranges: Vec<Range>,
}

struct HistoryTable {
    scan: Arc<Scan>,
}

impl fmt::Debug for HistoryTable {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("KafkaHistoryTable")
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl TableProvider for HistoryTable {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.scan.schema)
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
    ) -> FusionResult<Arc<dyn ExecutionPlan>> {
        let schema = match projection {
            Some(columns) => Arc::new(self.schema().project(columns)?),
            None => self.schema(),
        };
        let proj = projection.map(<[usize]>::to_vec);
        let active: Vec<Range> = self
            .scan
            .ranges
            .iter()
            .copied()
            .filter(|range| range.start < range.end)
            .collect();
        let partitions: Vec<Arc<dyn PartitionStream>> = if active.is_empty() {
            vec![Arc::new(HistoryPartition {
                scan: Arc::clone(&self.scan),
                schema: Arc::clone(&schema),
                projection: proj,
                range: None,
            })]
        } else {
            active
                .into_iter()
                .map(|range| {
                    Arc::new(HistoryPartition {
                        scan: Arc::clone(&self.scan),
                        schema: Arc::clone(&schema),
                        projection: proj.clone(),
                        range: Some(range),
                    }) as Arc<dyn PartitionStream>
                })
                .collect()
        };
        Ok(Arc::new(StreamingTableExec::try_new(
            schema,
            partitions,
            None,
            [],
            false,
            None,
        )?))
    }
}

#[derive(Clone)]
struct HistoryPartition {
    scan: Arc<Scan>,
    schema: SchemaRef,
    projection: Option<Vec<usize>>,
    range: Option<Range>,
}

impl fmt::Debug for HistoryPartition {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("KafkaHistoryPartition")
            .finish_non_exhaustive()
    }
}

type OutputSender = mpsc::Sender<FusionResult<RecordBatch>>;

impl PartitionStream for HistoryPartition {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _context: Arc<TaskContext>) -> SendableRecordBatchStream {
        let mut builder =
            RecordBatchReceiverStreamBuilder::new(Arc::clone(&self.schema), CHANNEL_CAPACITY);
        let send = builder.tx();
        let partition = self.clone();
        builder.spawn_blocking(move || {
            partition
                .read(&send)
                .map_err(|error| DataFusionError::External(Box::new(error)))
        });
        builder.build()
    }
}

struct PartitionBatcher {
    decoder: Option<FixedGroupDecoder>,
    max_rows: usize,
    buffered_bytes: usize,
}

impl PartitionBatcher {
    fn new(schema: &SchemaRef, projection: Option<&[usize]>, max_rows: usize) -> Self {
        let cap = max_rows.clamp(1, MAX_HISTORY_GROUP_ROWS);
        let decoder = match projection {
            Some(cols) => FixedGroupDecoder::new_projected(schema, cols, cap),
            None => FixedGroupDecoder::new(schema, cap),
        };
        Self {
            decoder,
            max_rows: cap,
            buffered_bytes: 0,
        }
    }

    fn flush(&mut self, send: &OutputSender) -> bool {
        self.buffered_bytes = 0;
        let Some(decoder) = self.decoder.as_mut() else {
            return true;
        };
        let Some(batch) = decoder.flush() else {
            return true;
        };
        send.blocking_send(Ok(batch)).is_ok()
    }

    fn maybe_flush_for_next(
        &mut self,
        payload_len: usize,
        max_bytes: usize,
        send: &OutputSender,
    ) -> Option<bool> {
        let rows = self.decoder.as_ref()?.rows();
        let over_budget =
            rows >= self.max_rows || self.buffered_bytes.saturating_add(payload_len) > max_bytes;
        if rows > 0 && over_budget {
            return Some(self.flush(send));
        }
        Some(true)
    }

    fn flush_if_full(&mut self, send: &OutputSender) -> bool {
        if self
            .decoder
            .as_ref()
            .is_some_and(|d| d.rows() >= self.max_rows)
        {
            return self.flush(send);
        }
        true
    }

    fn push_or_flush(
        &mut self,
        payload: &[u8],
        schema: &SchemaRef,
        max_bytes: usize,
        send: &OutputSender,
    ) -> Option<bool> {
        if !self.maybe_flush_for_next(payload.len(), max_bytes, send)? {
            return Some(false);
        }
        let dec = self.decoder.as_mut()?;
        let remaining = self.max_rows.saturating_sub(dec.rows());
        if dec.push_payload(payload, schema, remaining).is_some() {
            self.buffered_bytes = self.buffered_bytes.saturating_add(payload.len());
            return Some(self.flush_if_full(send));
        }
        let _ = self.flush(send);
        self.decoder = None;
        None
    }
}

impl HistoryPartition {
    fn read(&self, send: &OutputSender) -> Result<()> {
        let Some(range) = self.range else {
            return Ok(());
        };
        if send.is_closed() || range.start == range.end {
            return Ok(());
        }
        let mut config = self.scan.config.clone();
        config.set(
            "group.id",
            format!("calc-flow-kafka-history-p{}", range.partition),
        );
        let consumer: BaseConsumer = config
            .create()
            .map_err(|_| fail("read", "could not create Kafka history consumer"))?;
        self.read_range(&consumer, range, send)
    }

    fn read_range(&self, consumer: &BaseConsumer, range: Range, send: &OutputSender) -> Result<()> {
        self.ensure_retained(consumer, range, send)?;
        if send.is_closed() {
            return Ok(());
        }
        assign(consumer, &self.scan.topic, range)?;
        let mut batcher = PartitionBatcher::new(
            &self.scan.schema,
            self.projection.as_deref(),
            self.scan.rows,
        );
        self.poll_range(consumer, range, send, &mut batcher)
    }

    fn poll_range(
        &self,
        consumer: &BaseConsumer,
        range: Range,
        send: &OutputSender,
        batcher: &mut PartitionBatcher,
    ) -> Result<()> {
        let mut last_message = Instant::now();
        while !send.is_closed() {
            let polled = consumer.poll(RECEIVE_WAIT);
            if let Some(message) = polled {
                last_message = Instant::now();
                if self.receive(consumer, range, send, batcher, message)? {
                    let _ = batcher.flush(send);
                    return self.ensure_retained(consumer, range, send);
                }
            } else if last_message.elapsed() >= IDLE_LIMIT {
                return Err(fail(
                    "read",
                    &format!(
                        "partition {}: idle before frozen end {}",
                        range.partition, range.end
                    ),
                ));
            }
        }
        Ok(())
    }

    fn ensure_retained(
        &self,
        consumer: &BaseConsumer,
        range: Range,
        send: &OutputSender,
    ) -> Result<()> {
        if send.is_closed() {
            return Ok(());
        }
        let (low, high) = watermarks(consumer, &self.scan.topic, range.partition, "read")?;
        if low > range.start || high < range.end {
            return Err(fail(
                "read",
                &format!(
                    "partition {}: frozen Kafka history {}..{} is no longer retained (broker {low}..{high})",
                    range.partition, range.start, range.end
                ),
            ));
        }
        Ok(())
    }

    fn receive(
        &self,
        consumer: &BaseConsumer,
        range: Range,
        send: &OutputSender,
        batcher: &mut PartitionBatcher,
        message: rdkafka::error::KafkaResult<BorrowedMessage<'_>>,
    ) -> Result<bool> {
        match message {
            Ok(message) => self.receive_record(range, send, batcher, &message),
            Err(KafkaError::PartitionEOF(partition)) if partition == range.partition => {
                check_eof(consumer, &self.scan.topic, range)
            }
            Err(error) => Err(fail(
                "read",
                &format!("partition {}: Kafka fetch failed: {error}", range.partition),
            )),
        }
    }

    fn receive_record(
        &self,
        range: Range,
        send: &OutputSender,
        batcher: &mut PartitionBatcher,
        message: &BorrowedMessage<'_>,
    ) -> Result<bool> {
        if message.partition() != range.partition || message.offset() < range.start {
            return Err(fail(
                "read",
                "Kafka record is outside its explicit partition assignment",
            ));
        }
        if message.offset() >= range.end {
            return Ok(true);
        }
        if send.is_closed() {
            return Ok(false);
        }
        let payload = self.checked_payload(message)?;
        let reaches_end = message.offset() + 1 == range.end;
        if let Some(open) = batcher.push_or_flush(payload, &self.scan.schema, self.scan.bytes, send)
        {
            return Ok(open && reaches_end);
        }
        let batch = self.decode_fallback(message, payload)?;
        Ok(send.blocking_send(Ok(batch)).is_ok() && reaches_end)
    }

    fn checked_payload<'a>(&self, message: &'a BorrowedMessage<'_>) -> Result<&'a [u8]> {
        let coordinates = || {
            format!(
                "partition {} offset {}",
                message.partition(),
                message.offset()
            )
        };
        let payload = message
            .payload()
            .ok_or_else(|| fail("decode", &format!("{}: null Kafka value", coordinates())))?;
        if payload.len() > self.scan.bytes {
            return Err(fail(
                "decode",
                &format!("{}: Kafka value exceeds max_batch_bytes", coordinates()),
            ));
        }
        Ok(payload)
    }

    fn decode_fallback(
        &self,
        message: &BorrowedMessage<'_>,
        payload: &[u8],
    ) -> Result<RecordBatch> {
        let coordinates = || {
            format!(
                "partition {} offset {}",
                message.partition(),
                message.offset()
            )
        };
        let batch =
            crate::fixed_json::decode(payload, &self.scan.schema, self.scan.rows, self.scan.bytes)
                .map_err(|reason| fail("decode", &format!("{}: {reason}", coordinates())))?;
        project_batch(batch, self.projection.as_deref())
    }
}

fn project_batch(batch: RecordBatch, projection: Option<&[usize]>) -> Result<RecordBatch> {
    match projection {
        Some(columns) => batch
            .project(columns)
            .map_err(|error| fail("decode", &error.to_string())),
        None => Ok(batch),
    }
}

fn assign(consumer: &BaseConsumer, topic: &str, range: Range) -> Result<()> {
    let mut assignment = TopicPartitionList::new();
    assignment
        .add_partition_offset(topic, range.partition, Offset::Offset(range.start))
        .and_then(|()| consumer.assign(&assignment))
        .map_err(|_| {
            fail(
                "read",
                &format!("partition {}: Kafka assignment failed", range.partition),
            )
        })
}

fn check_eof(consumer: &BaseConsumer, topic: &str, range: Range) -> Result<bool> {
    let positions = consumer
        .position()
        .map_err(|_| fail("read", "could not read Kafka EOF position"))?;
    let position = positions
        .find_partition(topic, range.partition)
        .map(|entry| entry.offset());
    if !matches!(position, Some(Offset::Offset(offset)) if offset >= range.end) {
        return Err(fail(
            "read",
            &format!(
                "partition {}: EOF before frozen end {}",
                range.partition, range.end
            ),
        ));
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::Schema;
    use calc_flow::{ConnectorIdentity, ConnectorRegistry};

    #[test]
    fn pre_cancelled_scan_never_constructs_a_kafka_client() {
        let mut config = ClientConfig::new();
        config.set("unrecognized.option", "client-construction-must-not-run");
        let schema = Arc::new(Schema::empty());
        let scan = HistoryPartition {
            schema: schema.clone(),
            projection: None,
            range: Some(Range {
                partition: 0,
                start: 0,
                end: 1,
            }),
            scan: Arc::new(Scan {
                config,
                topic: "cancelled-fixture".into(),
                schema,
                rows: 1,
                bytes: 4096,
                ranges: vec![Range {
                    partition: 0,
                    start: 0,
                    end: 1,
                }],
            }),
        };
        let (send, receiver) = mpsc::channel(1);
        drop(receiver);
        scan.read(&send)
            .expect("a cancelled scan must not construct an invalid client");
    }

    #[test]
    fn finite_registration_conflicts_leave_the_registry_untouched() {
        for version in [super::super::IDENTITY_VERSION, "9"] {
            let mut registry = ConnectorRegistry::new();
            let mut existing = HistoryFactory::new();
            let identity =
                ConnectorIdentity::new("calc-flow-connectors", "kafka", version).unwrap();
            existing.0.identity = identity.clone();
            let existing: Arc<dyn FiniteSourceFactory> = Arc::new(existing);
            registry.register_finite_source(existing.clone()).unwrap();
            super::super::register_kafka_connectors(&mut registry).unwrap_err();
            let after = registry.snapshot();
            assert!(after.identities().is_empty());
            assert!(after.format_identities().is_empty());
            assert!(Arc::ptr_eq(
                &existing,
                &after.resolve_finite_source(&identity).unwrap()
            ));
        }
    }

    #[test]
    fn finite_capabilities_describe_only_the_source_contract() {
        let factory = HistoryFactory::new();
        let descriptor = factory.descriptor();
        assert_eq!(descriptor.kind, ConnectorKind::Source);
        assert_eq!(
            descriptor.capabilities.delivery,
            DeliveryCapability::BestEffort
        );
        assert_eq!(
            descriptor.capabilities.replay,
            ReplayCapability::Unreplayable
        );
        assert_eq!(
            descriptor.capabilities.transaction,
            TransactionSupport::None
        );
        assert!(descriptor.capabilities.snapshot);
    }

    #[test]
    fn partition_batcher_projects_flushes_at_limits_and_falls_back_on_bad_json() {
        use arrow::array::Int64Array;
        use arrow::datatypes::{DataType, Field};

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("pad", DataType::Utf8, false),
        ]));
        let (tx, mut rx) = mpsc::channel(8);
        let mut batcher = PartitionBatcher::new(&schema, Some(&[0]), 2);
        assert_eq!(
            batcher.push_or_flush(br#"{"id":1,"pad":"aaa"}"#, &schema, 1024, &tx),
            Some(true)
        );
        assert_eq!(
            batcher.push_or_flush(br#"{"id":2,"pad":"bbb"}"#, &schema, 1024, &tx),
            Some(true)
        );
        let first = rx.try_recv().unwrap().unwrap();
        assert_eq!(first.num_columns(), 1);
        assert_eq!(
            first
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values(),
            &[1, 2]
        );
        assert_eq!(
            batcher.push_or_flush(br#"{"id":3,"pad":"ccc"}"#, &schema, 1024, &tx),
            Some(true)
        );
        // Invalid record flushes the valid prefix first and returns None for fallback.
        assert_eq!(
            batcher.push_or_flush(br#"{"id":"bad","pad":"d"}"#, &schema, 1024, &tx),
            None
        );
        let second = rx.try_recv().unwrap().unwrap();
        assert_eq!(second.num_rows(), 1);
    }
}
