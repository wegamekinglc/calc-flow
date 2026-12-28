//! Ready-only admission for an explicitly assigned Kafka project source.

use std::collections::{BTreeMap, VecDeque};
use std::pin::{Pin, pin};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};

use arrow::{datatypes::SchemaRef, record_batch::RecordBatch};
use calc_flow::{
    Batch, BatchMetadata, CalcFlowError, ConnectorError, JsonMap, ProjectSourceBinding,
    ProjectWatermarkPolicy, Result, SourceEvent,
};
use futures_util::{Stream as _, StreamExt as _};
use rdkafka::consumer::{DefaultConsumerContext, MessageStream, StreamConsumer};
use rdkafka::error::KafkaError;
use rdkafka::message::{BorrowedMessage, Message};
use serde_json::{Value, json};

use crate::fixed_json::{FixedGroupDecoder, GroupLayout};
use crate::protobuf::ProtoGroupDecoder;

use super::avro::{AvroGroupDecoder, Writer as AvroWriter};
use super::parallel_decode::{DecodePool, PARALLEL_MIN_MESSAGES};
use super::{
    KafkaDecoder, KafkaOffsetReset, KafkaSourceConfig, POLL_TIMEOUT, connector_failure,
    decode_arrow_ipc_batches, decode_failure, is_transient_transport_error, kafka_cursor,
    schema_from_spec,
};

pub(super) const MESSAGE_LIMIT_OPTION: &str = "max_messages_per_batch";
const MAX_MESSAGE_LIMIT: u64 = 1024;
// Arrow reserves tape space from the row limit and field count up front.
const MAX_SPECULATIVE_ROWS: usize = 1024;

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

type Received<'a> = std::result::Result<BorrowedMessage<'a>, KafkaError>;
type PolledRecord = std::result::Result<DecodedRecord, ConnectorError>;
type ProtoGroupBatch = (RecordBatch, BTreeMap<i32, i64>, u64, Vec<Value>);
type ValidatedSlice<'a> = (Vec<(i32, i64)>, Vec<&'a [u8]>, BTreeMap<i32, i64>, u64);

struct FlagWaker(AtomicBool);

impl Wake for FlagWaker {
    fn wake(self: Arc<Self>) {
        self.0.store(true, Ordering::Release);
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.store(true, Ordering::Release);
    }
}

struct ReadyStreamIter<'s, 'c> {
    stream: Pin<&'s mut MessageStream<'c, DefaultConsumerContext>>,
    flag: Arc<FlagWaker>,
    waker: Waker,
    exhausted: bool,
}

impl<'s, 'c> ReadyStreamIter<'s, 'c> {
    fn new(stream: Pin<&'s mut MessageStream<'c, DefaultConsumerContext>>) -> Self {
        let flag = Arc::new(FlagWaker(AtomicBool::new(false)));
        let waker = Waker::from(Arc::clone(&flag));
        Self {
            stream,
            flag,
            waker,
            exhausted: false,
        }
    }
}

impl<'c> Iterator for ReadyStreamIter<'_, 'c> {
    type Item = Received<'c>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.exhausted {
            return None;
        }
        let mut cx = Context::from_waker(&self.waker);
        loop {
            self.flag.0.store(false, Ordering::Relaxed);
            match self.stream.as_mut().poll_next(&mut cx) {
                Poll::Ready(Some(received)) => return Some(received),
                Poll::Ready(None) => {
                    self.exhausted = true;
                    return None;
                }
                Poll::Pending => {
                    // EventConsumed wakes immediately; keep draining ready records.
                    if self.flag.0.swap(false, Ordering::AcqRel) {
                        continue;
                    }
                    self.exhausted = true;
                    return None;
                }
            }
        }
    }
}

struct DecodedAvroPrefix {
    next_offsets: BTreeMap<i32, i64>,
    sequence: u64,
    coordinates: Vec<Value>,
    admitted: usize,
    poisoned_tail: bool,
}

struct FixedBudget {
    rows: usize,
    bytes: usize,
    input: usize,
}

impl FixedBudget {
    fn admit_decoded(
        &mut self,
        payload_len: usize,
        rows: usize,
        layout: &GroupLayout,
    ) -> Option<()> {
        if rows == 0 {
            return None;
        }
        self.rows = self.rows.checked_sub(rows)?;
        self.bytes = self
            .bytes
            .checked_sub(layout.byte_upper_bound(rows, payload_len)?)?;
        Some(())
    }
}

fn fixed_position(
    message: &BorrowedMessage<'_>,
    config: &KafkaSourceConfig,
    next_offsets: &BTreeMap<i32, i64>,
) -> Option<(i32, i64, i64)> {
    let partition = message.partition();
    let offset = message.offset();
    let next_offset = offset.checked_add(1)?;
    if message.topic() != config.topic
        || offset < 0
        || config.partitions.binary_search(&partition).is_err()
        || next_offsets
            .get(&partition)
            .is_some_and(|next| offset < *next)
    {
        return None;
    }
    Some((partition, offset, next_offset))
}

fn admit_fixed(
    candidate: Option<&Received<'_>>,
    config: &KafkaSourceConfig,
    next_offsets: &BTreeMap<i32, i64>,
    budget: &mut FixedBudget,
    layout: &GroupLayout,
    schema: &SchemaRef,
    decoder: &mut FixedGroupDecoder,
) -> Option<(i32, i64, i64, usize)> {
    let message = candidate?.as_ref().ok()?;
    let (partition, offset, next_offset) = fixed_position(message, config, next_offsets)?;
    let payload = message.payload().unwrap_or_default();
    budget.input = budget.input.checked_sub(payload.len())?;
    let rows = decoder.push_payload(payload, schema, budget.rows)?;
    budget.admit_decoded(payload.len(), rows, layout)?;
    Some((partition, offset, next_offset, rows))
}

fn ensure_buffered<'a>(
    buffered: &mut Vec<Received<'a>>,
    ready: &mut impl Iterator<Item = Received<'a>>,
    idx: usize,
) -> bool {
    if idx < buffered.len() {
        return true;
    }
    let Some(message) = ready.next() else {
        return false;
    };
    buffered.push(message);
    true
}

fn drain_ready_into<'a>(
    buffered: &mut Vec<Received<'a>>,
    ready: &mut impl Iterator<Item = Received<'a>>,
    limit: usize,
) {
    while buffered.len() < limit {
        let Some(msg) = ready.next() else {
            break;
        };
        buffered.push(msg);
    }
}

fn validate_ready_slice<'a>(
    buffered: &'a [Received<'a>],
    config: &KafkaSourceConfig,
    base_offsets: &BTreeMap<i32, i64>,
    base_sequence: u64,
    mut input_budget: usize,
) -> Option<ValidatedSlice<'a>> {
    let mut next_offsets = base_offsets.clone();
    let mut sequence = base_sequence;
    let mut positions = Vec::with_capacity(buffered.len());
    let mut payloads = Vec::with_capacity(buffered.len());
    for received in buffered {
        let message = received.as_ref().ok()?;
        let (p, o, next_o) = fixed_position(message, config, &next_offsets)?;
        let payload = message.payload().unwrap_or_default();
        input_budget = input_budget.checked_sub(payload.len())?;
        sequence = sequence.checked_add(1)?;
        next_offsets.insert(p, next_o);
        positions.push((p, o));
        payloads.push(payload);
    }
    Some((positions, payloads, next_offsets, sequence))
}

fn build_coordinates(positions: &[(i32, i64)], counts: &[usize]) -> Vec<Value> {
    positions
        .iter()
        .zip(counts)
        .map(|(&(p, o), &rows)| {
            Value::Array(vec![Value::from(p), Value::from(o), Value::from(rows)])
        })
        .collect()
}

fn admit_arrow_ipc(
    candidate: Option<&Received<'_>>,
    config: &KafkaSourceConfig,
    next_offsets: &BTreeMap<i32, i64>,
    schema: &SchemaRef,
    rem_rows: &mut usize,
    rem_bytes: &mut usize,
    out: &mut Vec<RecordBatch>,
) -> Option<(i32, i64, i64, usize)> {
    let message = candidate?.as_ref().ok()?;
    let (partition, offset, next_offset) = fixed_position(message, config, next_offsets)?;
    let payload = message.payload().unwrap_or_default();
    let (batches, rows, bytes) = decode_arrow_ipc_batches(payload, Some(schema)).ok()?;
    *rem_rows = rem_rows.checked_sub(rows)?;
    *rem_bytes = rem_bytes.checked_sub(bytes)?;
    out.extend(batches);
    Some((partition, offset, next_offset, rows))
}

fn admit_proto(
    candidate: Option<&Received<'_>>,
    config: &KafkaSourceConfig,
    next_offsets: &BTreeMap<i32, i64>,
    input_budget: &mut usize,
    decoder: &mut ProtoGroupDecoder,
) -> Option<(i32, i64, i64)> {
    let message = candidate?.as_ref().ok()?;
    let (partition, offset, next_offset) = fixed_position(message, config, next_offsets)?;
    let payload = message.payload().unwrap_or_default();
    *input_budget = input_budget.checked_sub(payload.len())?;
    decoder.push_payload(payload).ok()?;
    Some((partition, offset, next_offset))
}

fn complete_proto_record(
    decoder: &mut ProtoGroupDecoder,
    byte_budget: usize,
) -> Option<RecordBatch> {
    let record = decoder.flush()?;
    (record.get_array_memory_size() <= byte_budget).then_some(record)
}

fn complete_fixed_record(
    decoder: &mut FixedGroupDecoder,
    byte_budget: usize,
) -> Option<RecordBatch> {
    let record = decoder.flush()?;
    (record.get_array_memory_size() <= byte_budget).then_some(record)
}

pub(super) struct ReadyBatching {
    limit: usize,
    schema: SchemaRef,
    max_ingress_bytes: usize,
    fixed_layout: Option<GroupLayout>,
    // The decoders and worker pool are Send but not Sync. KafkaSource remains
    // Sync, and exclusive access to batching lets us reuse buffers via get_mut.
    fixed_decoder: Mutex<Option<FixedGroupDecoder>>,
    proto_decoder: Mutex<Option<ProtoGroupDecoder>>,
    avro_decoder: Mutex<Option<AvroGroupDecoder>>,
    decode_pool: Mutex<Option<DecodePool>>,
    // Only emitted records advance these values. The consumer can be one
    // record ahead while a decoded record waits for the next group.
    next_offsets: BTreeMap<i32, i64>,
    sequence: u64,
    pending: Option<DecodedRecord>,
    pending_avro: VecDeque<PendingAvroMessage>,
    failure: Option<ConnectorError>,
}

struct PendingAvroMessage {
    partition: i32,
    offset: i64,
    payload: Option<Vec<u8>>,
}

struct RawAvroItem<'a> {
    partition: i32,
    offset: i64,
    payload: Option<&'a [u8]>,
}

impl RawAvroItem<'_> {
    fn to_pending(&self) -> PendingAvroMessage {
        PendingAvroMessage {
            partition: self.partition,
            offset: self.offset,
            payload: self.payload.map(<[u8]>::to_vec),
        }
    }
}

struct UniformAvroPrefix<'a> {
    writer: Arc<AvroWriter>,
    bodies: Vec<&'a [u8]>,
    positions: Vec<(i32, i64)>,
    next_offsets: BTreeMap<i32, i64>,
    sequence: u64,
}

enum AvroSliceOutcome {
    Emit(SourceEvent),
    SingleFallback(PendingAvroMessage),
}

impl ReadyBatching {
    pub(super) fn new(
        config: &KafkaSourceConfig,
        options: &JsonMap,
        limit: usize,
        decode_concurrency: usize,
        fixed_json_schema: Option<&SchemaRef>,
    ) -> Result<Self> {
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
        let schema = match fixed_json_schema {
            Some(schema) => Arc::clone(schema),
            None => schema_from_spec(&config.schema)?,
        };
        let fixed_layout = fixed_json_schema.and_then(GroupLayout::new);
        let decode_pool = (decode_concurrency > 1).then(|| DecodePool::new(decode_concurrency));
        Ok(Self {
            limit,
            schema,
            max_ingress_bytes: usize::MAX,
            fixed_layout,
            fixed_decoder: Mutex::new(None),
            proto_decoder: Mutex::new(None),
            avro_decoder: Mutex::new(None),
            decode_pool: Mutex::new(decode_pool),
            next_offsets: BTreeMap::new(),
            sequence: 0,
            pending: None,
            pending_avro: VecDeque::new(),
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
        self.pending_avro.clear();
        self.failure = None;
    }

    pub(super) async fn next_avro(
        &mut self,
        consumer: &StreamConsumer,
        avro: &mut super::avro::Source,
        config: &KafkaSourceConfig,
    ) -> Result<SourceEvent> {
        if let Some(error) = &self.failure {
            return Err(error.clone().into());
        }
        avro.fail_if_poisoned()?;
        if avro.is_pending() {
            let (batch, partition, offset) = avro.decode_pending(&config.topic).await?;
            return self.admit_single_avro(config, batch, partition, offset);
        }
        if !self.pending_avro.is_empty() {
            return self.drain_pending_avro(avro, config).await;
        }
        self.poll_avro_stream(consumer, avro, config).await
    }

    async fn drain_pending_avro(
        &mut self,
        avro: &mut super::avro::Source,
        config: &KafkaSourceConfig,
    ) -> Result<SourceEvent> {
        let take = self.pending_avro.len().min(self.limit);
        let drained: Vec<PendingAvroMessage> = self.pending_avro.drain(..take).collect();
        let items: Vec<RawAvroItem<'_>> = drained
            .iter()
            .map(|msg| RawAvroItem {
                partition: msg.partition,
                offset: msg.offset,
                payload: msg.payload.as_deref(),
            })
            .collect();
        let outcome = self.process_avro_slice(&items, avro, config)?;
        self.finish_avro_outcome(outcome, avro, config).await
    }

    async fn poll_avro_stream(
        &mut self,
        consumer: &StreamConsumer,
        avro: &mut super::avro::Source,
        config: &KafkaSourceConfig,
    ) -> Result<SourceEvent> {
        let max_count = usize::try_from(config.max_batch_rows)
            .unwrap_or(usize::MAX)
            .min(self.limit);
        let outcome = {
            let mut stream = pin!(consumer.stream());
            let Ok(Some(first)) = tokio::time::timeout(POLL_TIMEOUT, stream.as_mut().next()).await
            else {
                return Ok(SourceEvent::Idle);
            };
            let mut ready = ReadyStreamIter::new(stream);
            let mut buffered = Vec::with_capacity(max_count);
            buffered.push(first);
            drain_ready_into(&mut buffered, &mut ready, max_count);
            let Some(outcome) = self.process_buffered_avro(&buffered, avro, config)? else {
                return Ok(SourceEvent::Idle);
            };
            outcome
        };
        self.finish_avro_outcome(outcome, avro, config).await
    }

    fn handle_unexpected_avro_received(
        &mut self,
        received: &Received<'_>,
        config: &KafkaSourceConfig,
    ) -> Result<bool> {
        match received {
            Ok(msg) => {
                let error = record_error(
                    &config.topic,
                    msg.partition(),
                    msg.offset(),
                    "received a record outside the frozen assignment",
                );
                self.failure = Some(error.clone());
                Err(error.into())
            }
            Err(error) if is_transient_transport_error(error) => Ok(false),
            Err(error) => {
                let failure = connector_failure("poll", &error.to_string());
                self.failure = Some(failure.clone());
                Err(failure.into())
            }
        }
    }

    fn process_buffered_avro(
        &mut self,
        buffered: &[Received<'_>],
        avro: &mut super::avro::Source,
        config: &KafkaSourceConfig,
    ) -> Result<Option<AvroSliceOutcome>> {
        let mut items = Vec::with_capacity(buffered.len());
        for received in buffered {
            if let Ok(msg) = received
                && msg.topic() == config.topic
            {
                items.push(RawAvroItem {
                    partition: msg.partition(),
                    offset: msg.offset(),
                    payload: msg.payload(),
                });
                continue;
            }
            if !items.is_empty() {
                break;
            }
            if !self.handle_unexpected_avro_received(received, config)? {
                return Ok(None);
            }
        }
        if items.is_empty() {
            return Ok(None);
        }
        self.process_avro_slice(&items, avro, config).map(Some)
    }

    async fn finish_avro_outcome(
        &mut self,
        outcome: AvroSliceOutcome,
        avro: &mut super::avro::Source,
        config: &KafkaSourceConfig,
    ) -> Result<SourceEvent> {
        match outcome {
            AvroSliceOutcome::Emit(event) => Ok(event),
            AvroSliceOutcome::SingleFallback(first) => {
                self.validate_avro_position(config, first.partition, first.offset)?;
                if let Some((batch, partition, offset)) = avro.try_decode_raw(
                    first.partition,
                    first.offset,
                    first.payload.as_deref(),
                    &config.topic,
                )? {
                    return self.admit_single_avro(config, batch, partition, offset);
                }
                let (batch, partition, offset) = avro.decode_pending(&config.topic).await?;
                self.admit_single_avro(config, batch, partition, offset)
            }
        }
    }

    fn validate_avro_position(
        &mut self,
        config: &KafkaSourceConfig,
        partition: i32,
        offset: i64,
    ) -> Result<()> {
        if config.partitions.binary_search(&partition).is_err() {
            let error = record_error(
                &config.topic,
                partition,
                offset,
                "received a record outside the frozen assignment",
            );
            self.failure = Some(error.clone());
            return Err(error.into());
        }
        if self
            .next_offsets
            .get(&partition)
            .is_some_and(|next| offset < *next)
        {
            let error = record_error(
                &config.topic,
                partition,
                offset,
                "record is behind the admitted offset",
            );
            self.failure = Some(error.clone());
            return Err(error.into());
        }
        Ok(())
    }

    fn admit_single_avro(
        &mut self,
        config: &KafkaSourceConfig,
        batch: Batch,
        partition: i32,
        offset: i64,
    ) -> Result<SourceEvent> {
        let record = DecodedRecord::from_batch(config, &self.schema, partition, offset, batch)
            .and_then(|record| {
                let next_offset = self.next_offsets.get(&record.partition).copied();
                self.validate_candidate(record, next_offset, self.sequence, config)
            });
        let (record, sequence) = match record {
            Ok(valid) => valid,
            Err(error) => {
                self.failure = Some(error.clone());
                return Err(error.into());
            }
        };
        let mut next_offsets = self.next_offsets.clone();
        next_offsets.insert(record.partition, record.next_offset);
        let mut group = ReadyGroup::default();
        group.records.push(record);
        let event = group.into_event(&config.topic, &next_offsets, sequence);
        self.publish(event, next_offsets, sequence)
    }

    fn enqueue_avro_tail_front(&mut self, tail: &[RawAvroItem<'_>]) {
        for item in tail.iter().rev() {
            self.pending_avro.push_front(item.to_pending());
        }
    }

    fn process_avro_slice(
        &mut self,
        items: &[RawAvroItem<'_>],
        avro: &mut super::avro::Source,
        config: &KafkaSourceConfig,
    ) -> Result<AvroSliceOutcome> {
        let max_rows = usize::try_from(config.max_batch_rows)
            .unwrap_or(usize::MAX)
            .min(self.limit);
        let byte_budget = usize::try_from(config.max_batch_bytes)
            .unwrap_or(usize::MAX)
            .min(self.max_ingress_bytes);
        let max_input = byte_budget.min(8 * 1024 * 1024);
        let Some(prefix) = scan_uniform_avro_prefix(
            &items[..items.len().min(max_rows)],
            config,
            avro,
            &self.next_offsets,
            self.sequence,
            max_input,
        ) else {
            self.enqueue_avro_tail_front(&items[1..]);
            return Ok(AvroSliceOutcome::SingleFallback(items[0].to_pending()));
        };
        if let Some(event) = self.try_parallel_avro(&prefix, avro, config, max_rows, byte_budget) {
            self.enqueue_avro_tail_front(&items[prefix.bodies.len()..]);
            return event.map(AvroSliceOutcome::Emit);
        }
        self.decode_avro_sequential(items, &prefix, avro, config, max_rows, byte_budget)
    }

    fn try_parallel_avro(
        &mut self,
        prefix: &UniformAvroPrefix<'_>,
        avro: &super::avro::Source,
        config: &KafkaSourceConfig,
        max_rows: usize,
        byte_budget: usize,
    ) -> Option<Result<SourceEvent>> {
        if prefix.bodies.len() < PARALLEL_MIN_MESSAGES {
            return None;
        }
        let pool = self.decode_pool.get_mut().expect("pool lock").as_mut()?;
        let (batches, counts) = pool.decode_avro(
            avro.reader(),
            &prefix.writer,
            &prefix.bodies,
            max_rows,
            byte_budget,
        )?;
        let coordinates = build_coordinates(&prefix.positions, &counts);
        let event = group_event(
            &config.topic,
            &prefix.next_offsets,
            prefix.sequence,
            coordinates,
            batches,
        );
        Some(self.publish(event, prefix.next_offsets.clone(), prefix.sequence))
    }

    fn take_avro_decoder(
        &mut self,
        reader: &Arc<super::avro::Reader>,
        max_rows: usize,
    ) -> Option<AvroGroupDecoder> {
        let cached = self
            .avro_decoder
            .get_mut()
            .expect("decoder is never locked")
            .take()
            .filter(|dec| Arc::ptr_eq(dec.reader(), reader));
        cached.or_else(|| AvroGroupDecoder::new(Arc::clone(reader), max_rows).ok())
    }

    fn decode_avro_prefix_records(
        &self,
        decoder: &mut AvroGroupDecoder,
        prefix: &UniformAvroPrefix<'_>,
        avro: &mut super::avro::Source,
        config: &KafkaSourceConfig,
        byte_budget: usize,
    ) -> Result<DecodedAvroPrefix> {
        let mut next_offsets = self.next_offsets.clone();
        let mut sequence = self.sequence;
        let mut coordinates = Vec::with_capacity(prefix.bodies.len());
        let mut admitted = 0_usize;
        for (idx, (&body, &(p, o))) in prefix.bodies.iter().zip(&prefix.positions).enumerate() {
            if admitted > 0 && decoder.estimated_bytes().saturating_add(body.len()) > byte_budget {
                break;
            }
            if let Err(detail) = decoder.push_record(&prefix.writer, body, byte_budget) {
                let error = avro.latch_error(&config.topic, p, o, detail);
                if admitted == 0 {
                    return Err(error);
                }
                return Ok(DecodedAvroPrefix {
                    next_offsets,
                    sequence,
                    coordinates,
                    admitted,
                    poisoned_tail: true,
                });
            }
            next_offsets.insert(p, o + 1);
            sequence += 1;
            coordinates.push(Value::Array(vec![
                Value::from(p),
                Value::from(o),
                Value::from(1_u64),
            ]));
            admitted = idx + 1;
        }
        Ok(DecodedAvroPrefix {
            next_offsets,
            sequence,
            coordinates,
            admitted,
            poisoned_tail: false,
        })
    }

    fn decode_avro_sequential(
        &mut self,
        items: &[RawAvroItem<'_>],
        prefix: &UniformAvroPrefix<'_>,
        avro: &mut super::avro::Source,
        config: &KafkaSourceConfig,
        max_rows: usize,
        byte_budget: usize,
    ) -> Result<AvroSliceOutcome> {
        let Some(mut decoder) = self.take_avro_decoder(avro.reader(), max_rows) else {
            self.enqueue_avro_tail_front(&items[1..]);
            return Ok(AvroSliceOutcome::SingleFallback(items[0].to_pending()));
        };
        let outcome =
            self.decode_avro_prefix_records(&mut decoder, prefix, avro, config, byte_budget);
        let record = decoder.flush();
        *self.avro_decoder.get_mut().expect("decoder lock") = Some(decoder);
        let DecodedAvroPrefix {
            next_offsets,
            sequence,
            coordinates,
            admitted,
            poisoned_tail,
        } = outcome?;
        let Some(record) = record else {
            self.enqueue_avro_tail_front(&items[1..]);
            return Ok(AvroSliceOutcome::SingleFallback(items[0].to_pending()));
        };
        if record.get_array_memory_size() > byte_budget {
            return self.handle_oversized_avro(items, admitted, avro, config);
        }
        if !poisoned_tail {
            self.enqueue_avro_tail_front(&items[admitted..]);
        }
        let event = group_event(
            &config.topic,
            &next_offsets,
            sequence,
            coordinates,
            vec![record],
        );
        self.publish(event, next_offsets, sequence)
            .map(AvroSliceOutcome::Emit)
    }

    fn handle_oversized_avro(
        &mut self,
        items: &[RawAvroItem<'_>],
        admitted: usize,
        avro: &mut super::avro::Source,
        config: &KafkaSourceConfig,
    ) -> Result<AvroSliceOutcome> {
        if admitted == 1 {
            return Err(avro.latch_error(
                &config.topic,
                items[0].partition,
                items[0].offset,
                "decoded Avro record exceeds the batch byte limit",
            ));
        }
        self.enqueue_avro_tail_front(&items[1..]);
        Ok(AvroSliceOutcome::SingleFallback(items[0].to_pending()))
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

        // Keep one MessageStream registered for this poll so draining ready
        // records takes zero WakerSlab mutex locks on the hot path.
        let mut stream = pin!(consumer.stream());
        if let Some(record) = self.pending.take() {
            let mut ready = ReadyStreamIter::new(stream);
            return self.collect(config, Ok(record), || ready.next().and_then(decode));
        }
        let Ok(Some(first)) = tokio::time::timeout(POLL_TIMEOUT, stream.as_mut().next()).await
        else {
            return Ok(SourceEvent::Idle);
        };
        let mut ready = ReadyStreamIter::new(stream);
        if !self.supports_speculative_group(decoder) {
            let Some(first) = decode(first) else {
                return Ok(SourceEvent::Idle);
            };
            return self.collect(config, first, || ready.next().and_then(decode));
        }
        let mut buffered = Vec::with_capacity(self.limit);
        buffered.push(first);
        if let Some(event) = self.try_speculative_group(config, decoder, &mut buffered, &mut ready)
        {
            return event;
        }

        // The speculative prefix fit both per-message and cumulative budgets.
        // Only its last message can cause deferral during replay. On a decode
        // failure the source stops at the bad offset and can reopen at the cut.
        let mut replay = buffered.into_iter().chain(ready);
        let Some(first) = replay.next().and_then(decode) else {
            return Ok(SourceEvent::Idle);
        };
        self.collect(config, first, || replay.next().and_then(decode))
    }

    fn supports_speculative_group(&self, decoder: &KafkaDecoder) -> bool {
        self.fixed_layout.is_some()
            || matches!(
                decoder,
                KafkaDecoder::Protobuf(_) | KafkaDecoder::ArrowIpc(_)
            )
    }

    fn try_speculative_group<'a>(
        &mut self,
        config: &KafkaSourceConfig,
        decoder: &KafkaDecoder,
        buffered: &mut Vec<Received<'a>>,
        ready: &mut impl Iterator<Item = Received<'a>>,
    ) -> Option<Result<SourceEvent>> {
        if self.fixed_layout.is_some() {
            return self.try_fixed_group(config, buffered, ready);
        }
        match decoder {
            KafkaDecoder::Protobuf(codec) => self.try_proto_group(config, codec, buffered, ready),
            KafkaDecoder::ArrowIpc(_) => self.try_arrow_ipc_group(config, buffered, ready),
            _ => None,
        }
    }

    fn try_arrow_ipc_group<'a>(
        &mut self,
        config: &KafkaSourceConfig,
        buffered: &mut Vec<Received<'a>>,
        ready: &mut impl Iterator<Item = Received<'a>>,
    ) -> Option<Result<SourceEvent>> {
        let max_rows = usize::try_from(config.max_batch_rows).unwrap_or(usize::MAX);
        let max_bytes = usize::try_from(config.max_batch_bytes).unwrap_or(usize::MAX);
        let byte_budget = max_bytes.min(self.max_ingress_bytes);
        let mut next_offsets = self.next_offsets.clone();
        let mut sequence = self.sequence;
        let mut coordinates = Vec::with_capacity(self.limit);
        let mut batches = Vec::with_capacity(self.limit);
        let mut rem_rows = max_rows;
        let mut rem_bytes = byte_budget;
        loop {
            let (p, o, next_o, rows) = admit_arrow_ipc(
                buffered.last(),
                config,
                &next_offsets,
                &self.schema,
                &mut rem_rows,
                &mut rem_bytes,
                &mut batches,
            )?;
            sequence = sequence.checked_add(1)?;
            next_offsets.insert(p, next_o);
            coordinates.push(Value::Array(vec![
                Value::from(p),
                Value::from(o),
                Value::from(rows),
            ]));
            if coordinates.len() == self.limit {
                break;
            }
            let Some(message) = ready.next() else {
                break;
            };
            buffered.push(message);
        }
        let event = group_event(&config.topic, &next_offsets, sequence, coordinates, batches);
        Some(self.publish(event, next_offsets, sequence))
    }

    fn try_parallel_fixed<'a>(
        &mut self,
        config: &KafkaSourceConfig,
        buffered: &mut Vec<Received<'a>>,
        ready: &mut impl Iterator<Item = Received<'a>>,
        max_rows: usize,
        byte_budget: usize,
    ) -> Option<Result<SourceEvent>> {
        let has_pool = self.decode_pool.get_mut().expect("pool lock").is_some();
        if !has_pool {
            return None;
        }
        drain_ready_into(buffered, ready, self.limit);
        if buffered.len() < PARALLEL_MIN_MESSAGES {
            return None;
        }
        let max_input = byte_budget.min(8 * 1024 * 1024);
        let (positions, payloads, next_offsets, sequence) = validate_ready_slice(
            buffered,
            config,
            &self.next_offsets,
            self.sequence,
            max_input,
        )?;
        let pool = self.decode_pool.get_mut().expect("pool lock").as_mut()?;
        let (batches, counts) =
            pool.decode_fixed_json(&self.schema, &payloads, max_rows, byte_budget)?;
        let coordinates = build_coordinates(&positions, &counts);
        let event = group_event(&config.topic, &next_offsets, sequence, coordinates, batches);
        Some(self.publish(event, next_offsets, sequence))
    }

    fn try_parallel_proto<'a>(
        &mut self,
        config: &KafkaSourceConfig,
        codec: &crate::protobuf::ProtobufCodec,
        buffered: &mut Vec<Received<'a>>,
        ready: &mut impl Iterator<Item = Received<'a>>,
        max_rows: usize,
        byte_budget: usize,
    ) -> Option<Result<SourceEvent>> {
        let has_pool = self.decode_pool.get_mut().expect("pool lock").is_some();
        if !has_pool {
            return None;
        }
        drain_ready_into(buffered, ready, max_rows);
        if buffered.len() < PARALLEL_MIN_MESSAGES {
            return None;
        }
        let max_input = byte_budget.min(8 * 1024 * 1024);
        let (positions, payloads, next_offsets, sequence) = validate_ready_slice(
            buffered,
            config,
            &self.next_offsets,
            self.sequence,
            max_input,
        )?;
        let pool = self.decode_pool.get_mut().expect("pool lock").as_mut()?;
        let (batches, counts) =
            pool.decode_protobuf(codec, &config.schema, &payloads, max_rows, byte_budget)?;
        let coordinates = build_coordinates(&positions, &counts);
        let event = group_event(&config.topic, &next_offsets, sequence, coordinates, batches);
        Some(self.publish(event, next_offsets, sequence))
    }

    fn try_proto_group<'a>(
        &mut self,
        config: &KafkaSourceConfig,
        codec: &crate::protobuf::ProtobufCodec,
        buffered: &mut Vec<Received<'a>>,
        ready: &mut impl Iterator<Item = Received<'a>>,
    ) -> Option<Result<SourceEvent>> {
        let max_rows = usize::try_from(config.max_batch_rows)
            .unwrap_or(usize::MAX)
            .min(self.limit);
        let max_bytes = usize::try_from(config.max_batch_bytes).unwrap_or(usize::MAX);
        let byte_budget = max_bytes.min(self.max_ingress_bytes);
        if let Some(event) =
            self.try_parallel_proto(config, codec, buffered, ready, max_rows, byte_budget)
        {
            return Some(event);
        }
        let mut group_dec = self.take_proto_decoder(codec, &config.schema, max_rows)?;
        let (record, next_offsets, sequence, coordinates) = self.collect_proto_group(
            config,
            &mut group_dec,
            max_rows,
            byte_budget,
            buffered,
            ready,
        )?;
        *self
            .proto_decoder
            .get_mut()
            .expect("decoder is never locked") = Some(group_dec);
        let event = group_event(
            &config.topic,
            &next_offsets,
            sequence,
            coordinates,
            vec![record],
        );
        Some(self.publish(event, next_offsets, sequence))
    }

    fn take_proto_decoder(
        &mut self,
        codec: &crate::protobuf::ProtobufCodec,
        schema: &[calc_flow::ArrowFieldSpec],
        max_rows: usize,
    ) -> Option<ProtoGroupDecoder> {
        self.proto_decoder
            .get_mut()
            .expect("decoder is never locked")
            .take()
            .or_else(|| codec.group_decoder(schema, max_rows).ok())
    }

    fn collect_proto_group<'a>(
        &self,
        config: &KafkaSourceConfig,
        group_dec: &mut ProtoGroupDecoder,
        max_rows: usize,
        byte_budget: usize,
        buffered: &mut Vec<Received<'a>>,
        ready: &mut impl Iterator<Item = Received<'a>>,
    ) -> Option<ProtoGroupBatch> {
        let mut next_offsets = self.next_offsets.clone();
        let mut sequence = self.sequence;
        let mut coordinates = Vec::with_capacity(max_rows);
        let mut input_budget = byte_budget.min(8 * 1024 * 1024);
        let mut idx = 0_usize;
        while ensure_buffered(buffered, ready, idx) {
            let (partition, offset, next_offset) = admit_proto(
                buffered.get(idx),
                config,
                &next_offsets,
                &mut input_budget,
                group_dec,
            )?;
            sequence = sequence.checked_add(1)?;
            next_offsets.insert(partition, next_offset);
            coordinates.push(Value::Array(vec![
                Value::from(partition),
                Value::from(offset),
                Value::from(1_u64),
            ]));
            idx += 1;
            if coordinates.len() == max_rows {
                break;
            }
        }
        let record = complete_proto_record(group_dec, byte_budget)?;
        Some((record, next_offsets, sequence, coordinates))
    }

    fn try_fixed_group<'a>(
        &mut self,
        config: &KafkaSourceConfig,
        buffered: &mut Vec<Received<'a>>,
        ready: &mut impl Iterator<Item = Received<'a>>,
    ) -> Option<Result<SourceEvent>> {
        let max_rows = usize::try_from(config.max_batch_rows)
            .unwrap_or(usize::MAX)
            .min(MAX_SPECULATIVE_ROWS);
        let max_bytes = usize::try_from(config.max_batch_bytes).unwrap_or(usize::MAX);
        let byte_budget = max_bytes.min(self.max_ingress_bytes);
        if let Some(event) = self.try_parallel_fixed(config, buffered, ready, max_rows, byte_budget)
        {
            return Some(event);
        }
        let mut decoder = self.take_fixed_decoder(max_rows)?;
        let budget = FixedBudget {
            rows: max_rows,
            bytes: byte_budget,
            // Cap speculative tape input independently of output size.
            input: max_bytes.min(8 * 1024 * 1024),
        };
        let (record, next_offsets, sequence, coordinates) =
            self.collect_fixed_group(config, &mut decoder, budget, buffered, ready)?;
        *self
            .fixed_decoder
            .get_mut()
            .expect("decoder is never locked") = Some(decoder);
        let event = group_event(
            &config.topic,
            &next_offsets,
            sequence,
            coordinates,
            vec![record],
        );
        Some(self.publish(event, next_offsets, sequence))
    }

    fn take_fixed_decoder(&mut self, max_rows: usize) -> Option<FixedGroupDecoder> {
        self.fixed_decoder
            .get_mut()
            .expect("decoder is never locked")
            .take()
            .or_else(|| FixedGroupDecoder::new(&self.schema, max_rows))
    }

    fn collect_fixed_group<'a>(
        &self,
        config: &KafkaSourceConfig,
        decoder: &mut FixedGroupDecoder,
        mut budget: FixedBudget,
        buffered: &mut Vec<Received<'a>>,
        ready: &mut impl Iterator<Item = Received<'a>>,
    ) -> Option<ProtoGroupBatch> {
        let layout = self.fixed_layout.as_ref()?;
        let byte_budget = budget.bytes;
        let mut next_offsets = self.next_offsets.clone();
        let mut sequence = self.sequence;
        let mut coordinates = Vec::with_capacity(self.limit);
        let mut idx = 0_usize;
        while ensure_buffered(buffered, ready, idx) {
            let (partition, offset, next_offset, rows) = admit_fixed(
                buffered.get(idx),
                config,
                &next_offsets,
                &mut budget,
                layout,
                &self.schema,
                decoder,
            )?;
            sequence = sequence.checked_add(1)?;
            next_offsets.insert(partition, next_offset);
            coordinates.push(Value::Array(vec![
                Value::from(partition),
                Value::from(offset),
                Value::from(rows),
            ]));
            idx += 1;
            if coordinates.len() == self.limit {
                break;
            }
        }
        let record = complete_fixed_record(decoder, byte_budget)?;
        Some((record, next_offsets, sequence, coordinates))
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
        let event = group.into_event(&config.topic, &next_offsets, sequence);
        self.publish(event, next_offsets, sequence)
    }

    fn publish(
        &mut self,
        event: Result<SourceEvent>,
        next_offsets: BTreeMap<i32, i64>,
        sequence: u64,
    ) -> Result<SourceEvent> {
        let Ok(event) = event else {
            let error = connector_failure("poll", "could not assemble admitted Kafka records");
            self.failure = Some(error.clone());
            return Err(error.into());
        };
        self.next_offsets = next_offsets;
        self.sequence = sequence;
        Ok(event)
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

fn match_or_select_avro_writer(
    selected: &mut Option<(u32, Arc<AvroWriter>)>,
    avro: &super::avro::Source,
    schema_id: u32,
) -> bool {
    match selected {
        None => match avro.cached_writer(schema_id) {
            Some(writer) => {
                *selected = Some((schema_id, writer));
                true
            }
            None => false,
        },
        Some((expected_id, _)) => *expected_id == schema_id,
    }
}

struct AvroStep<'a> {
    schema_id: u32,
    body: &'a [u8],
    next_offset: i64,
    remaining: usize,
    next_seq: u64,
}

fn next_avro_step<'a>(
    item: &RawAvroItem<'a>,
    config: &KafkaSourceConfig,
    avro: &super::avro::Source,
    next_offsets: &BTreeMap<i32, i64>,
    input_budget: usize,
    sequence: u64,
) -> Option<AvroStep<'a>> {
    let next_offset = checked_avro_offset(item, config, next_offsets)?;
    let (schema_id, body) = avro.parse_envelope(item.payload).ok()?;
    let remaining = input_budget.checked_sub(body.len())?;
    let next_seq = sequence.checked_add(1)?;
    Some(AvroStep {
        schema_id,
        body,
        next_offset,
        remaining,
        next_seq,
    })
}

fn scan_uniform_avro_prefix<'a>(
    items: &[RawAvroItem<'a>],
    config: &KafkaSourceConfig,
    avro: &super::avro::Source,
    base_offsets: &BTreeMap<i32, i64>,
    base_sequence: u64,
    mut input_budget: usize,
) -> Option<UniformAvroPrefix<'a>> {
    let mut next_offsets = base_offsets.clone();
    let mut sequence = base_sequence;
    let mut bodies = Vec::with_capacity(items.len());
    let mut positions = Vec::with_capacity(items.len());
    let mut selected: Option<(u32, Arc<AvroWriter>)> = None;
    for item in items {
        let Some(step) = next_avro_step(item, config, avro, &next_offsets, input_budget, sequence)
        else {
            break;
        };
        if !match_or_select_avro_writer(&mut selected, avro, step.schema_id) {
            break;
        }
        input_budget = step.remaining;
        sequence = step.next_seq;
        next_offsets.insert(item.partition, step.next_offset);
        positions.push((item.partition, item.offset));
        bodies.push(step.body);
    }
    let (_, writer) = selected?;
    Some(UniformAvroPrefix {
        writer,
        bodies,
        positions,
        next_offsets,
        sequence,
    })
}

fn checked_avro_offset(
    item: &RawAvroItem<'_>,
    config: &KafkaSourceConfig,
    next_offsets: &BTreeMap<i32, i64>,
) -> Option<i64> {
    let next_offset = item.offset.checked_add(1)?;
    if item.offset < 0
        || config.partitions.binary_search(&item.partition).is_err()
        || next_offsets
            .get(&item.partition)
            .is_some_and(|next| item.offset < *next)
    {
        return None;
    }
    Some(next_offset)
}

fn decode_polled(
    received: Received<'_>,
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
        group_event(topic, next_offsets, sequence, coordinates, batches)
    }
}

fn group_event(
    topic: &str,
    next_offsets: &BTreeMap<i32, i64>,
    sequence: u64,
    coordinates: Vec<Value>,
    batches: Vec<RecordBatch>,
) -> Result<SourceEvent> {
    let metadata = BatchMetadata::new(
        "kafka",
        sequence,
        BTreeMap::from([
            ("topic".into(), json!(topic)),
            ("messages".into(), Value::Array(coordinates)),
        ]),
    )?;
    let batch = Batch::table(batches, metadata)?;
    let cursor = kafka_cursor(next_offsets, sequence)?;
    Ok(SourceEvent::Data { batch, cursor })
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
        let batching = ReadyBatching::new(&config, &options, 2, 1, None).unwrap();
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

    struct EmptySecrets;
    impl calc_flow::SecretResolver for EmptySecrets {
        fn resolve(
            &self,
            _reference: &calc_flow::SecretReference,
        ) -> Result<calc_flow::SecretHandle> {
            Err(CalcFlowError::InvalidArgument {
                field: "secret".into(),
                message: "absent".into(),
            })
        }

        fn has_reference(&self, _reference: &calc_flow::SecretReference) -> Option<bool> {
            Some(false)
        }
    }

    fn avro_test_fixture(
        limit: usize,
        concurrency: usize,
    ) -> (KafkaSourceConfig, ReadyBatching, super::super::avro::Source) {
        let options = JsonMap::from([
            ("bootstrap_servers".into(), json!("localhost:1")),
            ("topic".into(), json!("orders")),
            ("partitions".into(), json!([0])),
            ("format".into(), json!("json")),
            (
                "schema".into(),
                json!([{"name": "a", "data_type": "int64", "nullable": false}]),
            ),
            (
                "schema_registry".into(),
                json!({"url": "http://127.0.0.1:1", "record_name": "Order"}),
            ),
        ]);
        let config = KafkaSourceConfig::from_options(&options).unwrap();
        let batching = ReadyBatching::new(&config, &options, limit, concurrency, None).unwrap();
        let settings = super::super::avro::Settings::parse(&options, &config).unwrap();
        let avro = super::super::avro::Source::new(settings, &EmptySecrets).unwrap();
        (config, batching, avro)
    }

    fn avro_envelope(schema_id: u32, body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(5 + body.len());
        out.push(0);
        out.extend_from_slice(&schema_id.to_be_bytes());
        out.extend_from_slice(body);
        out
    }

    fn seed_avro_writers(avro: &mut super::super::avro::Source) {
        let w1 = Arc::new(
            avro.reader()
                .compile(
                    "Order",
                    r#"{"type":"record","name":"Order","fields":[{"name":"a","type":"long"}]}"#,
                )
                .unwrap(),
        );
        let w2 = Arc::new(
            avro.reader()
                .compile(
                    "Order",
                    r#"{"type":"record","name":"Order","fields":[{"name":"a","type":"int"}]}"#,
                )
                .unwrap(),
        );
        avro.insert_cached_writer_for_test(1, w1);
        avro.insert_cached_writer_for_test(2, w2);
    }

    #[test]
    fn avro_ready_slice_parallel_dispatch_and_schema_switch_queues_tail() {
        let (config, mut batching, mut avro) = avro_test_fixture(256, 4);
        seed_avro_writers(&mut avro);

        let mut raw_msgs: Vec<Vec<u8>> =
            (0..130_u8).map(|i| avro_envelope(1, &[i & 0x7e])).collect();
        raw_msgs.push(avro_envelope(2, &[20]));
        raw_msgs.push(avro_envelope(2, &[22]));
        let items: Vec<RawAvroItem<'_>> = raw_msgs
            .iter()
            .enumerate()
            .map(|(idx, payload)| RawAvroItem {
                partition: 0,
                offset: i64::try_from(idx).unwrap(),
                payload: Some(payload.as_slice()),
            })
            .collect();
        let AvroSliceOutcome::Emit(event) = batching
            .process_avro_slice(&items, &mut avro, &config)
            .unwrap()
        else {
            panic!("expected parallel batch emit");
        };
        let (batch, cursor) = data(event);
        assert_eq!(batch.num_rows(), 130);
        assert_eq!(cursor.payload()["offsets"], json!({"0": 130}));
        assert_eq!(batching.pending_avro.len(), 2);

        let tail: Vec<PendingAvroMessage> = batching.pending_avro.drain(..).collect();
        let tail_items: Vec<RawAvroItem<'_>> = tail
            .iter()
            .map(|m| RawAvroItem {
                partition: m.partition,
                offset: m.offset,
                payload: m.payload.as_deref(),
            })
            .collect();
        let AvroSliceOutcome::Emit(tail_ev) = batching
            .process_avro_slice(&tail_items, &mut avro, &config)
            .unwrap()
        else {
            panic!("expected schema 2 emit");
        };
        let (tail_batch, tail_cursor) = data(tail_ev);
        assert_eq!(tail_batch.num_rows(), 2);
        assert_eq!(tail_cursor.payload()["offsets"], json!({"0": 132}));
    }

    #[test]
    fn avro_ready_slice_emits_valid_prefix_before_poison_and_falls_back_on_cold_schema() {
        let (config, mut batching, mut avro) = avro_test_fixture(256, 4);
        seed_avro_writers(&mut avro);

        let p0 = avro_envelope(1, &[2]);
        let p1 = avro_envelope(1, &[4]);
        let p2_bad = avro_envelope(1, &[6, 99]);
        let mixed = [
            RawAvroItem {
                partition: 0,
                offset: 0,
                payload: Some(&p0),
            },
            RawAvroItem {
                partition: 0,
                offset: 1,
                payload: Some(&p1),
            },
            RawAvroItem {
                partition: 0,
                offset: 2,
                payload: Some(&p2_bad),
            },
        ];
        let AvroSliceOutcome::Emit(prefix_ev) = batching
            .process_avro_slice(&mixed, &mut avro, &config)
            .unwrap()
        else {
            panic!("expected valid prefix emit before poison");
        };
        let (prefix_batch, prefix_cursor) = data(prefix_ev);
        assert_eq!(prefix_batch.num_rows(), 2);
        assert_eq!(prefix_cursor.payload()["offsets"], json!({"0": 2}));
        let poisoned = avro.fail_if_poisoned().unwrap_err().to_string();
        assert!(poisoned.contains("offset 2"), "{poisoned}");

        avro.reset();
        let cold0 = avro_envelope(99, &[2]);
        let warm1 = avro_envelope(1, &[4]);
        let cold_slice = [
            RawAvroItem {
                partition: 0,
                offset: 2,
                payload: Some(&cold0),
            },
            RawAvroItem {
                partition: 0,
                offset: 3,
                payload: Some(&warm1),
            },
        ];
        let AvroSliceOutcome::SingleFallback(first) = batching
            .process_avro_slice(&cold_slice, &mut avro, &config)
            .unwrap()
        else {
            panic!("expected SingleFallback for cold schema_id");
        };
        assert_eq!(first.offset, 2);
        assert_eq!(batching.pending_avro.len(), 1);
        assert_eq!(batching.pending_avro[0].offset, 3);
    }
}
