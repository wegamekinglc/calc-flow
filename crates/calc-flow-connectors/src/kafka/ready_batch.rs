//! Ready-only admission for an explicitly assigned Kafka project source.

use std::collections::BTreeMap;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use arrow::datatypes::SchemaRef;
use calc_flow::{
    Batch, BatchMetadata, CalcFlowError, ConnectorError, JsonMap, ProjectSourceBinding,
    ProjectWatermarkPolicy, Result, SourceEvent,
};
use rdkafka::consumer::StreamConsumer;
use rdkafka::error::KafkaError;
use rdkafka::message::{BorrowedMessage, Message};
use serde_json::json;

use super::{
    KafkaDecoder, KafkaOffsetReset, KafkaSourceConfig, POLL_TIMEOUT, connector_failure,
    decode_failure, is_transient_transport_error, kafka_cursor, schema_from_spec,
};

pub(super) const MESSAGE_LIMIT_OPTION: &str = "max_messages_per_batch";
const MAX_MESSAGE_LIMIT: u64 = 1024;

pub(super) fn message_limit(options: &JsonMap) -> Result<usize> {
    let Some(value) = options.get(MESSAGE_LIMIT_OPTION) else {
        return Ok(1);
    };
    value
        .as_u64()
        .filter(|value| (1..=MAX_MESSAGE_LIMIT).contains(value))
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| {
            option_error(&format!(
                "must be an integer from 1 through {MAX_MESSAGE_LIMIT}"
            ))
        })
}

pub(super) fn option_error(message: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: MESSAGE_LIMIT_OPTION.into(),
        message: message.into(),
    }
}

type PolledRecord = std::result::Result<DecodedRecord, ConnectorError>;

pub(super) struct ReadyBatching {
    limit: usize,
    schema: SchemaRef,
    max_ingress_bytes: usize,
    // Only emitted records advance these values. The consumer can be one
    // record ahead while a decoded record waits for the next group.
    next_offsets: BTreeMap<i32, i64>,
    sequence: u64,
    pending: Option<DecodedRecord>,
    failure: Option<ConnectorError>,
}

impl ReadyBatching {
    pub(super) fn new(config: &KafkaSourceConfig, options: &JsonMap, limit: usize) -> Result<Self> {
        if !options.contains_key("partitions")
            || config.partitions.iter().any(|partition| *partition < 0)
        {
            return Err(option_error(
                "requires explicitly assigned non-negative partitions",
            ));
        }
        if config.schema.is_empty() {
            return Err(option_error("requires an exact schema in options.schema"));
        }
        if config.auto_offset_reset != KafkaOffsetReset::Earliest {
            return Err(option_error("requires auto_offset_reset to be earliest"));
        }
        Ok(Self {
            limit,
            schema: schema_from_spec(&config.schema)?,
            max_ingress_bytes: usize::MAX,
            next_offsets: BTreeMap::new(),
            sequence: 0,
            pending: None,
            failure: None,
        })
    }

    pub(super) fn validate_binding(&self, binding: &ProjectSourceBinding) -> Result<()> {
        if binding.watermark != Some(ProjectWatermarkPolicy::Disabled) {
            return Err(option_error(
                "requires row-local append expressions and disabled watermarks",
            ));
        }
        if binding.schema.is_empty() || schema_from_spec(&binding.schema)? != self.schema {
            return Err(option_error(
                "options.schema must match the source binding schema",
            ));
        }
        Ok(())
    }

    pub(super) fn set_ingress_byte_limit(&mut self, max_bytes: usize) {
        self.max_ingress_bytes = max_bytes;
    }

    pub(super) fn reset(&mut self, offsets: BTreeMap<i32, i64>, sequence: u64) {
        self.next_offsets = offsets;
        self.sequence = sequence;
        self.pending = None;
        self.failure = None;
    }

    pub(super) async fn next(
        &mut self,
        consumer: &StreamConsumer,
        decoder: &KafkaDecoder,
        config: &KafkaSourceConfig,
    ) -> Result<SourceEvent> {
        if let Some(error) = &self.failure {
            return Err(error.clone().into());
        }
        let schema = Arc::clone(&self.schema);
        let decode = |received| decode_polled(received, decoder, config, &schema);
        let first = if let Some(record) = self.pending.take() {
            Ok(record)
        } else {
            let Ok(received) = tokio::time::timeout(POLL_TIMEOUT, consumer.recv()).await else {
                return Ok(SourceEvent::Idle);
            };
            let Some(first) = decode(received) else {
                return Ok(SourceEvent::Idle);
            };
            first
        };

        // recv is cancellation-safe while pending. Once a record is consumed,
        // finish admission in this same poll, including all ready-only reads.
        self.collect(config, first, || {
            match pin!(consumer.recv()).poll(&mut Context::from_waker(Waker::noop())) {
                Poll::Ready(received) => decode(received),
                Poll::Pending => None,
            }
        })
    }

    fn collect(
        &mut self,
        config: &KafkaSourceConfig,
        mut candidate: PolledRecord,
        mut ready: impl FnMut() -> Option<PolledRecord>,
    ) -> Result<SourceEvent> {
        let mut group = ReadyGroup::default();
        let mut next_offsets = self.next_offsets.clone();
        let mut sequence = self.sequence;
        loop {
            let (record, next_sequence) = match candidate.and_then(|record| {
                let next_offset = next_offsets.get(&record.partition).copied();
                self.validate_candidate(record, next_offset, sequence, config)
            }) {
                Ok(valid) => valid,
                Err(error) => {
                    self.failure = Some(error.clone());
                    if group.records.is_empty() {
                        return Err(error.into());
                    }
                    break;
                }
            };
            let partition = record.partition;
            let record_end = record.next_offset;
            if let Some(deferred) = group.try_append(record, config, self.max_ingress_bytes) {
                self.pending = Some(deferred);
                break;
            }
            next_offsets.insert(partition, record_end);
            sequence = next_sequence;
            if group.records.len() == self.limit {
                break;
            }
            let Some(record) = ready() else {
                break;
            };
            candidate = record;
        }

        // Construct the complete event before publishing the new cursor state.
        // Any materialization failure keeps the whole group behind that cut.
        let event = group
            .into_event(&config.topic, &next_offsets, sequence)
            .map_err(|_| connector_failure("poll", "could not assemble admitted Kafka records"));
        match event {
            Ok(event) => {
                self.next_offsets = next_offsets;
                self.sequence = sequence;
                Ok(event)
            }
            Err(error) => {
                self.failure = Some(error.clone());
                Err(error.into())
            }
        }
    }

    fn validate_candidate(
        &self,
        record: DecodedRecord,
        next_offset: Option<i64>,
        sequence: u64,
        config: &KafkaSourceConfig,
    ) -> std::result::Result<(DecodedRecord, u64), ConnectorError> {
        if record.ingress_bytes > self.max_ingress_bytes {
            return Err(record_error(
                &config.topic,
                record.partition,
                record.offset,
                "decoded table exceeds the project ingress byte limit",
            ));
        }
        let next_sequence = record.validate_position(next_offset, sequence, config)?;
        Ok((record, next_sequence))
    }
}

fn decode_polled(
    received: std::result::Result<BorrowedMessage<'_>, KafkaError>,
    decoder: &KafkaDecoder,
    config: &KafkaSourceConfig,
    schema: &SchemaRef,
) -> Option<PolledRecord> {
    match received {
        Ok(message) => Some(DecodedRecord::decode(&message, decoder, config, schema)),
        Err(error) if is_transient_transport_error(&error) => None,
        Err(error) => Some(Err(connector_failure("poll", &error.to_string()))),
    }
}

struct DecodedRecord {
    partition: i32,
    offset: i64,
    next_offset: i64,
    rows: u64,
    bytes: u64,
    ingress_bytes: usize,
    batch: Batch,
}

impl DecodedRecord {
    fn decode(
        message: &BorrowedMessage<'_>,
        decoder: &KafkaDecoder,
        config: &KafkaSourceConfig,
        schema: &SchemaRef,
    ) -> PolledRecord {
        let partition = message.partition();
        let offset = message.offset();
        let invalid = |detail| record_error(&config.topic, partition, offset, detail);
        if message.topic() != config.topic || config.partitions.binary_search(&partition).is_err() {
            return Err(invalid("received a record outside the frozen assignment"));
        }
        let batch = decoder
            .decode(message.payload().unwrap_or_default(), config)
            .map_err(|error| decode_failure(&config.topic, partition, offset, error))?;
        Self::from_batch(config, schema, partition, offset, batch)
    }

    fn from_batch(
        config: &KafkaSourceConfig,
        schema: &SchemaRef,
        partition: i32,
        offset: i64,
        batch: Batch,
    ) -> PolledRecord {
        let invalid = |detail| record_error(&config.topic, partition, offset, detail);
        let next_offset = offset
            .checked_add(1)
            .filter(|_| offset >= 0)
            .ok_or_else(|| invalid("record offset cannot be advanced"))?;
        let (rows, bytes) = decoded_table_size(&batch, schema).map_err(invalid)?;
        if rows > config.max_batch_rows || bytes > config.max_batch_bytes {
            return Err(invalid("decoded table exceeds the Kafka batch bounds"));
        }
        let ingress_bytes = batch
            .estimated_bytes()
            .map_err(|_| invalid("decoded table ingress byte size could not be measured"))?;
        Ok(Self {
            partition,
            offset,
            next_offset,
            rows,
            bytes,
            ingress_bytes,
            batch,
        })
    }

    fn validate_position(
        &self,
        next_offset: Option<i64>,
        sequence: u64,
        config: &KafkaSourceConfig,
    ) -> std::result::Result<u64, ConnectorError> {
        let invalid = |detail| record_error(&config.topic, self.partition, self.offset, detail);
        if next_offset.is_some_and(|next| self.offset < next) {
            return Err(invalid("record is behind the admitted offset"));
        }
        sequence
            .checked_add(1)
            .ok_or_else(|| invalid("Kafka cursor sequence exhausted u64"))
    }
}

fn decoded_table_size(
    batch: &Batch,
    schema: &SchemaRef,
) -> std::result::Result<(u64, u64), &'static str> {
    let table = batch
        .table_payload()
        .map_err(|_| "record must decode to a table")?;
    if table.schema() != schema {
        return Err("decoded table does not match the exact source schema");
    }
    let rows = u64::try_from(batch.num_rows()).unwrap_or(u64::MAX);
    let bytes = table
        .batches()
        .iter()
        .try_fold(0_u64, |total, record| {
            total.checked_add(u64::try_from(record.get_array_memory_size()).ok()?)
        })
        .ok_or("decoded table byte size overflowed")?;
    Ok((rows, bytes))
}

fn record_error(topic: &str, partition: i32, offset: i64, detail: &str) -> ConnectorError {
    connector_failure(
        "poll",
        &format!("topic {topic:?} partition {partition} offset {offset}: {detail}"),
    )
}

#[derive(Default)]
struct ReadyGroup {
    records: Vec<DecodedRecord>,
    rows: u64,
    bytes: u64,
    ingress_bytes: usize,
}

impl ReadyGroup {
    fn try_append(
        &mut self,
        record: DecodedRecord,
        config: &KafkaSourceConfig,
        max_ingress_bytes: usize,
    ) -> Option<DecodedRecord> {
        if record.rows > config.max_batch_rows - self.rows
            || record.bytes > config.max_batch_bytes - self.bytes
            || record.ingress_bytes > max_ingress_bytes - self.ingress_bytes
        {
            return Some(record);
        }
        self.rows += record.rows;
        self.bytes += record.bytes;
        self.ingress_bytes += record.ingress_bytes;
        self.records.push(record);
        None
    }

    fn into_event(
        self,
        topic: &str,
        next_offsets: &BTreeMap<i32, i64>,
        sequence: u64,
    ) -> Result<SourceEvent> {
        let mut coordinates = Vec::with_capacity(self.records.len());
        let mut batches = Vec::new();
        for record in self.records {
            coordinates.push(json!([record.partition, record.offset, record.rows]));
            batches.extend_from_slice(record.batch.table_payload()?.batches());
        }
        let metadata = BatchMetadata::new(
            "kafka",
            sequence,
            BTreeMap::from([
                ("topic".into(), json!(topic)),
                ("messages".into(), json!(coordinates)),
            ]),
        )?;
        let batch = Batch::table(batches, metadata)?;
        let cursor = kafka_cursor(next_offsets, sequence)?;
        Ok(SourceEvent::Data { batch, cursor })
    }
}

#[cfg(test)]
mod tests {
    use arrow::{array::Int64Array, record_batch::RecordBatch};

    use super::*;

    fn source() -> (KafkaSourceConfig, ReadyBatching) {
        let options = JsonMap::from([
            ("bootstrap_servers".into(), json!("localhost:1")),
            ("topic".into(), json!("orders")),
            ("partitions".into(), json!([3])),
            ("format".into(), json!("json")),
            (
                "schema".into(),
                json!([{"name": "a", "data_type": "int64", "nullable": false}]),
            ),
        ]);
        let config = KafkaSourceConfig::from_options(&options).unwrap();
        let batching = ReadyBatching::new(&config, &options, 2).unwrap();
        (config, batching)
    }

    fn record(config: &KafkaSourceConfig, offset: i64, values: Vec<i64>) -> DecodedRecord {
        let schema = schema_from_spec(&config.schema).unwrap();
        let record = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(values))],
        )
        .unwrap();
        let batch = Batch::table(vec![record], BatchMetadata::default()).unwrap();
        DecodedRecord::from_batch(config, &schema, 3, offset, batch).unwrap()
    }

    fn data(event: SourceEvent) -> (Batch, calc_flow::Cursor) {
        let SourceEvent::Data { batch, cursor } = event else {
            panic!("expected Kafka data, got {event:?}");
        };
        (batch, cursor)
    }

    #[test]
    fn ready_batch_message_cap_preserves_order_and_empty_coordinates() {
        let (config, mut batching) = source();
        batching.limit = 3;
        let mut ready = [
            record(&config, 8, vec![]),
            record(&config, 9, vec![90]),
            record(&config, 10, vec![100]),
        ]
        .into_iter();
        let first = record(&config, 5, vec![50, 51]);
        let (batch, cursor) = data(
            batching
                .collect(&config, Ok(first), || ready.next().map(Ok))
                .unwrap(),
        );
        assert_eq!(
            ready.next().unwrap().offset,
            10,
            "the message cap stops polling"
        );
        assert_eq!(
            batch.metadata().attributes()["messages"],
            json!([[3, 5, 2], [3, 8, 0], [3, 9, 1]])
        );
        let values: Vec<_> = batch
            .table_payload()
            .unwrap()
            .batches()
            .iter()
            .flat_map(|record| {
                let column = record
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                column.values().iter().copied()
            })
            .collect();
        assert_eq!(values, [50, 51, 90]);
        assert_eq!(cursor.payload()["offsets"], json!({"3": 10}));
        assert_eq!(cursor.payload()["sequence"], 3);
        assert_eq!(cursor.order(), 3_u64.to_be_bytes());
        assert_eq!(batch.metadata().sequence(), 3);
    }

    #[test]
    fn ready_batch_row_and_byte_caps_defer_the_record_without_advancing() {
        for bound in ["rows", "kafka bytes", "ingress bytes"] {
            let (mut config, mut batching) = source();
            let first = record(&config, 2, vec![20, 21]);
            let next = record(&config, 3, vec![30, 31]);
            match bound {
                "rows" => config.max_batch_rows = 3,
                "kafka bytes" => config.max_batch_bytes = first.bytes.max(next.bytes),
                _ => batching.set_ingress_byte_limit(first.ingress_bytes.max(next.ingress_bytes)),
            }
            let mut ready = Some(next);
            let (_, cursor) = data(
                batching
                    .collect(&config, Ok(first), || ready.take().map(Ok))
                    .unwrap(),
            );
            assert_eq!(cursor.payload()["offsets"], json!({"3": 3}));
            let deferred = batching.pending.take().unwrap();
            let (batch, cursor) = data(batching.collect(&config, Ok(deferred), || None).unwrap());
            assert_eq!(
                batch.metadata().attributes()["messages"],
                json!([[3, 3, 2]])
            );
            assert_eq!(cursor.payload()["offsets"], json!({"3": 4}));
            assert_eq!(cursor.payload()["sequence"], 2);
        }
    }

    #[test]
    fn ready_batch_advances_only_admitted_partitions_across_deferral_and_poison() {
        let (mut config, mut batching) = source();
        config.partitions = vec![3, 4, 5];
        config.max_batch_rows = 3;
        batching.limit = 3;
        batching.reset(BTreeMap::from([(3, 5), (4, 12), (5, 9)]), 20);

        let first = record(&config, 5, vec![50, 51]);
        let mut other = Some(DecodedRecord {
            partition: 4,
            ..record(&config, 12, vec![120, 121])
        });
        let (_, cut) = data(
            batching
                .collect(&config, Ok(first), || other.take().map(Ok))
                .unwrap(),
        );
        assert_eq!(cut.payload()["offsets"], json!({"3": 6, "4": 12, "5": 9}));
        assert_eq!(cut.payload()["sequence"], 21);

        let deferred = batching.pending.take().unwrap();
        let mut ready = [
            Ok(record(&config, 6, vec![60])),
            Err(record_error(&config.topic, 4, 13, "poison")),
        ]
        .into_iter();
        let (batch, cut) = data(
            batching
                .collect(&config, Ok(deferred), || ready.next())
                .unwrap(),
        );
        assert_eq!(
            batch.metadata().attributes()["messages"],
            json!([[4, 12, 2], [3, 6, 1]])
        );
        assert_eq!(cut.payload()["offsets"], json!({"3": 7, "4": 13, "5": 9}));
        assert_eq!(cut.payload()["sequence"], 23);
        assert!(
            batching
                .failure
                .unwrap()
                .detail
                .contains("partition 4 offset 13")
        );
    }

    #[test]
    fn ready_batch_defers_failure_behind_the_valid_prefix() {
        let (config, mut batching) = source();
        batching.reset(BTreeMap::from([(3, 5)]), 18);
        let first = record(&config, 5, vec![50]);
        let mut poison = Some(record_error(&config.topic, 3, 6, "poison"));
        let (_, cursor) = data(
            batching
                .collect(&config, Ok(first), || poison.take().map(Err))
                .unwrap(),
        );
        assert_eq!(cursor.payload()["offsets"], json!({"3": 6}));
        assert_eq!(cursor.payload()["sequence"], 19);
        assert!(
            batching
                .failure
                .as_ref()
                .unwrap()
                .detail
                .contains("offset 6")
        );
        assert!(batching.pending.is_none());
    }
}
