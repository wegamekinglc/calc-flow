//! Ready-only admission for an explicitly assigned Kafka project source.

use std::collections::BTreeMap;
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
    decode_pool: Mutex<Option<DecodePool>>,
    // Only emitted records advance these values. The consumer can be one
    // record ahead while a decoded record waits for the next group.
    next_offsets: BTreeMap<i32, i64>,
    sequence: u64,
    pending: Option<DecodedRecord>,
    failure: Option<ConnectorError>,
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
            decode_pool: Mutex::new(decode_pool),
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
}
