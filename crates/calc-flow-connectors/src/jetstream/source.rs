use std::{collections::VecDeque, sync::Arc, time::Duration};

use arrow::datatypes::SchemaRef;
use async_nats::{
    ConnectOptions,
    jetstream::{
        self,
        consumer::{self, AckPolicy, DeliverPolicy, PullConsumer},
        message::{Acker, Message},
        stream::{self, RetentionPolicy, Stream},
    },
};
use async_trait::async_trait;
use calc_flow::{
    Batch, BatchMetadata, Cursor, DurableCursorAcknowledger, JsonMap, NativeWatermarkCapability,
    ReplayPositioning, Result, SourceBoundedness, SourceCapabilities, SourceDeliveryCapability,
    SourceEvent, SourceSchema, StreamSource,
};
use futures_util::{StreamExt, TryStreamExt};
use serde_json::{Value, json};
use tokio::sync::{Mutex, Notify};

use super::{IO_TIMEOUT, Settings, fail};
use crate::fixed_json::FixedGroupDecoder;

const PULL_WAIT: Duration = Duration::from_millis(200);
const PENDING_WAIT: Duration = Duration::from_millis(25);
const MAX_ACK_WAIT: Duration = Duration::from_secs(3);
const RECOVER_WAIT: Duration = Duration::from_secs(5);
const HEADROOM_BYTES: usize = 4096;
const MAX_INFLIGHT_MESSAGES: usize = 4096;
const MAX_ACK_CONCURRENCY: usize = 16;

#[derive(Clone)]
struct Identity {
    stream: String,
    consumer: String,
    stream_created: String,
    consumer_created: String,
}

impl Identity {
    fn new(settings: &Settings, stream: &stream::Info, consumer: &consumer::Info) -> Self {
        Self {
            stream: settings.stream.clone(),
            consumer: settings.consumer.clone(),
            stream_created: stream.created.unix_timestamp_nanos().to_string(),
            consumer_created: consumer.created.unix_timestamp_nanos().to_string(),
        }
    }

    fn cursor(&self, sequence: u64) -> Result<Cursor> {
        Cursor::unbound(
            sequence.to_be_bytes().into(),
            JsonMap::from([
                ("stream".into(), json!(self.stream)),
                ("consumer".into(), json!(self.consumer)),
                ("stream_created".into(), json!(self.stream_created)),
                ("consumer_created".into(), json!(self.consumer_created)),
                ("stream_sequence".into(), json!(sequence)),
            ]),
        )
    }

    fn sequence(&self, cursor: &Cursor) -> Result<u64> {
        let payload = cursor.payload();
        for (field, value) in [
            ("stream", &self.stream),
            ("consumer", &self.consumer),
            ("stream_created", &self.stream_created),
            ("consumer_created", &self.consumer_created),
        ] {
            if payload.get(field).and_then(Value::as_str) != Some(value) {
                return Err(fail(
                    "cursor",
                    "JetStream stream or consumer identity changed",
                ));
            }
        }
        let sequence = payload
            .get("stream_sequence")
            .and_then(Value::as_u64)
            .ok_or_else(|| fail("cursor", "missing JetStream stream sequence"))?;
        if sequence == 0 || cursor.order() != sequence.to_be_bytes() {
            return Err(fail("cursor", "invalid JetStream stream sequence"));
        }
        Ok(sequence)
    }

    fn message_sequence(&self, message: &Message) -> Result<u64> {
        let info = message
            .info()
            .map_err(|_| fail("poll", "invalid JetStream delivery metadata"))?;
        if info.stream != self.stream || info.consumer != self.consumer {
            return Err(fail("poll", "unexpected JetStream stream or consumer"));
        }
        Ok(info.stream_sequence)
    }
}

struct Pending {
    sequence: u64,
    acker: Acker,
}

struct AckState {
    identity: Identity,
    durable: u64,
    max_pending: usize,
    pending: VecDeque<Pending>,
}

#[derive(Default)]
struct Acknowledger {
    state: Mutex<Option<AckState>>,
    cleared: Notify,
}

impl Acknowledger {
    async fn available_credit(&self) -> usize {
        self.state.lock().await.as_ref().map_or(0, |state| {
            state.max_pending.saturating_sub(state.pending.len())
        })
    }

    async fn wait_if_exhausted(&self) -> usize {
        let notified = self.cleared.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        let credit = self.available_credit().await;
        if credit > 0 {
            return credit;
        }
        let _ = tokio::time::timeout(PENDING_WAIT, notified).await;
        self.available_credit().await
    }

    async fn hold_batch(&self, entries: Vec<(u64, Acker)>) -> Result<()> {
        let mut guard = self.state.lock().await;
        let state = guard
            .as_mut()
            .ok_or_else(|| fail("poll", "JetStream source is closed"))?;
        if state.pending.len().saturating_add(entries.len()) > state.max_pending {
            return Err(fail("poll", "JetStream pending credit exhausted"));
        }
        for (sequence, acker) in entries {
            state.pending.push_back(Pending { sequence, acker });
        }
        Ok(())
    }
}

impl Acknowledger {
    async fn take_ack_batch(&self, cursor: &Cursor) -> Result<Option<(u64, Vec<Pending>)>> {
        let mut guard = self.state.lock().await;
        let state = guard
            .as_mut()
            .ok_or_else(|| fail("ack", "JetStream source is closed"))?;
        let sequence = state.identity.sequence(cursor)?;
        if sequence <= state.durable {
            return Ok(None);
        }
        let count = state
            .pending
            .iter()
            .take_while(|pending| pending.sequence <= sequence)
            .count();
        let last_seq = count
            .checked_sub(1)
            .and_then(|idx| state.pending.get(idx))
            .map(|last| last.sequence);
        if last_seq != Some(sequence) {
            return Err(fail(
                "ack",
                "durable cursor does not match the pending JetStream message",
            ));
        }
        Ok(Some((sequence, state.pending.drain(..count).collect())))
    }
}

#[async_trait]
impl DurableCursorAcknowledger for Acknowledger {
    async fn acknowledge(&self, cursor: &Cursor) -> Result<()> {
        let Some((sequence, drained)) = self.take_ack_batch(cursor).await? else {
            return Ok(());
        };
        futures_util::stream::iter(drained.into_iter().map(|pending| async move {
            tokio::time::timeout(IO_TIMEOUT, pending.acker.double_ack())
                .await
                .map_err(|_| fail("ack", "JetStream ACK reply timed out"))?
                .map_err(|_| fail("ack", "JetStream ACK failed"))
        }))
        .buffer_unordered(MAX_ACK_CONCURRENCY)
        .try_collect::<Vec<()>>()
        .await?;
        let mut guard = self.state.lock().await;
        if let Some(state) = guard.as_mut()
            && sequence > state.durable
        {
            state.durable = sequence;
        }
        drop(guard);
        self.cleared.notify_waiters();
        Ok(())
    }
}

struct Active {
    stream: Stream,
    consumer: PullConsumer,
    identity: Identity,
    seen: u64,
    group_decoder: std::sync::Mutex<Option<FixedGroupDecoder>>,
}

pub(super) struct Source {
    settings: Settings,
    schema: SchemaRef,
    options: ConnectOptions,
    ack: Arc<Acknowledger>,
    active: Option<Active>,
}

impl Source {
    pub(super) fn new(settings: Settings, schema: SchemaRef, options: ConnectOptions) -> Self {
        Self {
            settings,
            schema,
            options,
            ack: Arc::new(Acknowledger::default()),
            active: None,
        }
    }

    async fn initialize(&self, resume: Option<&Cursor>, terminal: bool) -> Result<Active> {
        let (stream, consumer) = self.connect().await?;
        let consumer_info = consumer.cached_info();
        let identity = Identity::new(&self.settings, stream.cached_info(), consumer_info);
        let durable = resume.map_or(Ok(0), |cursor| identity.sequence(cursor))?;
        let floor = validated_floor(stream.cached_info(), consumer_info, durable, terminal)?;
        let max_pending = usize::try_from(consumer_info.config.max_ack_pending)
            .unwrap_or(MAX_INFLIGHT_MESSAGES)
            .clamp(1, MAX_INFLIGHT_MESSAGES);
        *self.ack.state.lock().await = Some(AckState {
            identity: identity.clone(),
            durable: floor,
            max_pending,
            pending: VecDeque::new(),
        });
        if let Some(cursor) = resume.filter(|_| floor != durable) {
            self.recover_ack(&consumer, &identity, floor, durable, cursor)
                .await?;
        }
        let group_decoder = std::sync::Mutex::new(FixedGroupDecoder::new(
            &self.schema,
            self.settings.rows.min(max_pending),
        ));
        Ok(Active {
            stream,
            consumer,
            identity,
            seen: durable,
            group_decoder,
        })
    }

    async fn connect(&self) -> Result<(Stream, PullConsumer)> {
        let client = self
            .options
            .clone()
            .connect(self.settings.server.clone())
            .await
            .map_err(|_| fail("open", "could not connect to JetStream"))?;
        let stream = jetstream::new(client)
            .get_stream(&self.settings.stream)
            .await
            .map_err(|_| fail("open", "could not inspect JetStream stream"))?;
        validate_stream(stream.cached_info(), self.settings.bytes)?;
        let consumer: PullConsumer =
            stream
                .get_consumer(&self.settings.consumer)
                .await
                .map_err(|_| {
                    fail(
                        "open",
                        "could not open the existing JetStream pull consumer",
                    )
                })?;
        validate_consumer(consumer.cached_info(), &self.settings)?;
        Ok((stream, consumer))
    }

    async fn recover_ack(
        &self,
        consumer: &PullConsumer,
        identity: &Identity,
        floor: u64,
        durable: u64,
        cursor: &Cursor,
    ) -> Result<()> {
        let missing = usize::try_from(durable.saturating_sub(floor)).map_err(|_| {
            fail(
                "open",
                "JetStream recovery window exceeds addressable memory",
            )
        })?;
        let mut expected = next_sequence(floor)?;
        let mut held = Vec::with_capacity(missing);
        while held.len() < missing {
            let pulled = pull_batch(
                consumer,
                missing - held.len(),
                self.settings.bytes,
                RECOVER_WAIT,
            )
            .await?;
            collect_recovery_messages(pulled, identity, &mut expected, &mut held)?;
        }
        self.ack.hold_batch(held).await?;
        self.ack.acknowledge(cursor).await
    }
}

fn collect_recovery_messages(
    pulled: Vec<Message>,
    identity: &Identity,
    expected: &mut u64,
    held: &mut Vec<(u64, Acker)>,
) -> Result<()> {
    if pulled.is_empty() {
        return Err(fail(
            "open",
            "durable JetStream message could not be redelivered",
        ));
    }
    for message in pulled {
        let seq = identity.message_sequence(&message)?;
        if seq != *expected {
            return Err(fail(
                "open",
                "JetStream redelivery differs from the durable cursor",
            ));
        }
        let (_, acker) = message.split();
        held.push((seq, acker));
        *expected = next_sequence(seq)?;
    }
    Ok(())
}

#[async_trait]
impl StreamSource for Source {
    fn boundedness(&self) -> SourceBoundedness {
        SourceBoundedness::Unbounded
    }

    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            replay_positioning: ReplayPositioning::ExactPauseReportAndSeek,
            delivery: SourceDeliveryCapability::Lossless,
            max_batch_rows: self.settings.rows,
            max_batch_bytes: self.settings.bytes,
            schema: SourceSchema::Exact(self.schema.clone()),
            native_watermarks: NativeWatermarkCapability::NeverEmits,
        }
    }

    fn requires_managed_checkpoints(&self) -> bool {
        true
    }

    async fn recover_terminal_ack(&mut self, cursor: &Cursor) -> Result<()> {
        self.initialize(Some(cursor), true).await.map(drop)
    }

    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        if self.active.is_some() {
            return Err(fail("open", "JetStream source is already open"));
        }
        self.active = Some(self.initialize(cursor.as_ref(), false).await?);
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        let credit = self.ack.wait_if_exhausted().await;
        if credit == 0 {
            return Ok(Some(SourceEvent::Idle));
        }
        let active = self
            .active
            .as_mut()
            .ok_or_else(|| fail("poll", "JetStream source is closed"))?;
        let event = active
            .poll(&self.schema, &self.settings, &self.ack, credit)
            .await?;
        Ok(Some(event))
    }

    fn durable_cursor_acknowledger(&self) -> Option<Arc<dyn DurableCursorAcknowledger>> {
        Some(self.ack.clone())
    }

    async fn close(&mut self) -> Result<()> {
        self.active = None;
        // Terminal publication follows pump shutdown. The coordinator owns
        // the last pending ACK until it publishes or abandons the checkpoint.
        self.ack = Arc::new(Acknowledger::default());
        Ok(())
    }
}

impl Active {
    async fn poll(
        &mut self,
        schema: &SchemaRef,
        settings: &Settings,
        ack: &Acknowledger,
        credit: usize,
    ) -> Result<SourceEvent> {
        let expected = next_sequence(self.seen)?;
        let limit = credit.min(settings.rows).max(1);
        let messages = pull_batch(&self.consumer, limit, settings.bytes, PULL_WAIT).await?;
        if messages.is_empty() {
            self.validate_idle(expected).await?;
            return Ok(SourceEvent::Idle);
        }
        self.admit_batch(messages, schema, settings, ack, expected)
            .await
    }

    fn filter_fresh_messages(
        &self,
        messages: Vec<Message>,
        max_bytes: usize,
        mut expected: u64,
    ) -> Result<Vec<(u64, Message)>> {
        let mut fresh = Vec::with_capacity(messages.len());
        for message in messages {
            let sequence = self.identity.message_sequence(&message)?;
            if sequence <= self.seen {
                continue;
            }
            if sequence != expected {
                return Err(fail(
                    "poll",
                    "expected JetStream stream sequence was lost or skipped",
                ));
            }
            if message.payload.len() > max_bytes {
                return Err(fail(
                    "decode",
                    "JetStream payload exceeds the configured byte limit",
                ));
            }
            fresh.push((sequence, message));
            expected = next_sequence(sequence)?;
        }
        Ok(fresh)
    }

    async fn admit_batch(
        &mut self,
        messages: Vec<Message>,
        schema: &SchemaRef,
        settings: &Settings,
        ack: &Acknowledger,
        expected: u64,
    ) -> Result<SourceEvent> {
        let fresh = self.filter_fresh_messages(messages, settings.bytes, expected)?;
        let Some(&(last_sequence, _)) = fresh.last() else {
            return Ok(SourceEvent::Idle);
        };
        let batch = decode_batch(&self.group_decoder, &fresh, schema, settings)?;
        let cursor = self.identity.cursor(last_sequence)?;
        let ackers = fresh
            .into_iter()
            .map(|(seq, msg)| {
                let (_, acker) = msg.split();
                (seq, acker)
            })
            .collect();
        ack.hold_batch(ackers).await?;
        self.seen = last_sequence;
        Ok(SourceEvent::Data { batch, cursor })
    }

    async fn validate_idle(&mut self, expected: u64) -> Result<()> {
        let info = self
            .stream
            .info()
            .await
            .map_err(|_| fail("poll", "could not inspect retained JetStream stream"))?;
        if info.created.unix_timestamp_nanos().to_string() != self.identity.stream_created {
            return Err(fail("poll", "JetStream stream identity changed"));
        }
        validate_retained(info, expected)?;
        if expected <= info.state.last_sequence {
            // The bounds alone do not expose holes left by explicit deletes.
            self.stream.get_raw_message(expected).await.map_err(|_| {
                fail(
                    "poll",
                    "expected JetStream sequence could not be verified in retained history",
                )
            })?;
        }
        Ok(())
    }
}

async fn pull_batch(
    consumer: &PullConsumer,
    max_messages: usize,
    max_bytes: usize,
    wait: Duration,
) -> Result<Vec<Message>> {
    let mut messages = consumer
        .batch()
        .max_messages(max_messages)
        .max_bytes(pull_byte_limit(max_bytes))
        .expires(wait)
        .messages()
        .await
        .map_err(|_| fail("poll", "JetStream pull request failed"))?;
    let mut out = Vec::with_capacity(max_messages.min(256));
    while let Some(item) = messages.next().await {
        let message = item.map_err(|_| fail("poll", "JetStream pull delivery failed"))?;
        out.push(message);
    }
    Ok(out)
}

fn try_decode_grouped(
    group_decoder: &std::sync::Mutex<Option<FixedGroupDecoder>>,
    messages: &[(u64, Message)],
    schema: &SchemaRef,
    settings: &Settings,
) -> Result<Option<Batch>> {
    let Ok(mut guard) = group_decoder.lock() else {
        return Ok(None);
    };
    let Some(decoder) = guard.as_mut() else {
        return Ok(None);
    };
    let mut total_rows = 0_usize;
    for (_, msg) in messages {
        let Some(n) = decoder.push_payload(
            &msg.payload,
            schema,
            settings.rows.saturating_sub(total_rows),
        ) else {
            *guard = FixedGroupDecoder::new(schema, settings.rows);
            return Ok(None);
        };
        total_rows += n;
    }
    if let Some(record) = decoder.flush()
        && record.get_array_memory_size() <= settings.bytes
    {
        return Batch::table(vec![record], BatchMetadata::default()).map(Some);
    }
    Ok(None)
}

fn decode_records_fallback(
    messages: &[(u64, Message)],
    schema: &SchemaRef,
    settings: &Settings,
) -> Result<Batch> {
    let mut records = Vec::with_capacity(messages.len());
    let mut total_rows = 0_usize;
    let mut total_bytes = 0_usize;
    for (_, msg) in messages {
        let record = crate::fixed_json::decode(&msg.payload, schema, settings.rows, settings.bytes)
            .map_err(|reason| fail("decode", reason))?;
        total_rows = total_rows.saturating_add(record.num_rows());
        total_bytes = total_bytes.saturating_add(record.get_array_memory_size());
        if total_rows > settings.rows || total_bytes > settings.bytes {
            return Err(fail("decode", "JetStream batch exceeds configured limits"));
        }
        records.push(record);
    }
    Batch::table(records, BatchMetadata::default())
}

fn decode_batch(
    group_decoder: &std::sync::Mutex<Option<FixedGroupDecoder>>,
    messages: &[(u64, Message)],
    schema: &SchemaRef,
    settings: &Settings,
) -> Result<Batch> {
    if messages.len() == 1 {
        let record = crate::fixed_json::decode(
            &messages[0].1.payload,
            schema,
            settings.rows,
            settings.bytes,
        )
        .map_err(|reason| fail("decode", reason))?;
        return Batch::table(vec![record], BatchMetadata::default());
    }
    if let Some(batch) = try_decode_grouped(group_decoder, messages, schema, settings)? {
        return Ok(batch);
    }
    decode_records_fallback(messages, schema, settings)
}

fn validate_stream(info: &stream::Info, bytes: usize) -> Result<()> {
    let config = &info.config;
    if config.retention != RetentionPolicy::Limits {
        return Err(fail("open", "JetStream requires Limits retention"));
    }
    let bounded =
        usize::try_from(config.max_message_size).is_ok_and(|limit| (1..=bytes).contains(&limit));
    if !bounded {
        return Err(fail(
            "open",
            "JetStream stream max_msg_size must be positive and within max_batch_bytes",
        ));
    }
    Ok(())
}

fn pull_byte_limit(batch_bytes: usize) -> usize {
    batch_bytes + HEADROOM_BYTES
}

fn validate_consumer(info: &consumer::Info, settings: &Settings) -> Result<()> {
    let config = &info.config;
    if config.durable_name.as_deref() != Some(settings.consumer.as_str())
        || config.deliver_subject.is_some()
    {
        return Err(fail(
            "open",
            "JetStream requires the configured named durable pull consumer",
        ));
    }
    if config.ack_policy != AckPolicy::Explicit || config.max_ack_pending < 1 {
        return Err(fail(
            "open",
            "JetStream requires explicit ACK and positive max_ack_pending",
        ));
    }
    validate_delivery(config)?;
    validate_pull_limits(config, settings.bytes)
}

fn validate_pull_limits(config: &consumer::Config, batch_bytes: usize) -> Result<()> {
    let required_bytes = pull_byte_limit(batch_bytes);
    if usize::try_from(config.max_bytes).is_ok_and(|limit| limit > 0 && limit < required_bytes) {
        return Err(fail(
            "open",
            &format!("JetStream consumer max_bytes must be unlimited or at least {required_bytes}"),
        ));
    }
    if !config.max_expires.is_zero() && config.max_expires < RECOVER_WAIT {
        return Err(fail(
            "open",
            &format!(
                "JetStream consumer max_expires must be unlimited or at least {}s",
                RECOVER_WAIT.as_secs()
            ),
        ));
    }
    Ok(())
}

fn validate_delivery(config: &consumer::Config) -> Result<()> {
    if config.deliver_policy != DeliverPolicy::All
        || !config.filter_subject.is_empty()
        || !config.filter_subjects.is_empty()
        || config.headers_only
    {
        return Err(fail(
            "open",
            "JetStream requires unfiltered DeliverAll with full message bodies",
        ));
    }
    if config.max_deliver != -1 || !config.backoff.is_empty() || config.ack_wait > MAX_ACK_WAIT {
        return Err(fail(
            "open",
            "JetStream requires unlimited redelivery, no backoff, and ack_wait at most 3s",
        ));
    }
    Ok(())
}

fn validated_floor(
    stream: &stream::Info,
    consumer: &consumer::Info,
    durable: u64,
    terminal: bool,
) -> Result<u64> {
    let floor = resume_floor(consumer, durable)?;
    // Settled terminal positions have no future tail to consume.
    if !terminal || floor != durable {
        validate_retained(stream, next_sequence(floor)?)?;
    }
    Ok(floor)
}

fn resume_floor(info: &consumer::Info, durable: u64) -> Result<u64> {
    let floor = info.ack_floor.stream_sequence;
    if floor > durable {
        return Err(fail(
            "open",
            "JetStream broker ACK floor is ahead of the durable checkpoint",
        ));
    }
    if floor == durable {
        return Ok(floor);
    }
    let pending = durable.saturating_sub(floor);
    if info.delivered.stream_sequence >= durable
        && u64::try_from(info.num_ack_pending).unwrap_or(0) >= pending
    {
        return Ok(floor);
    }
    Err(fail(
        "open",
        "JetStream consumer cannot recover the durable checkpoint sequence",
    ))
}

fn validate_retained(info: &stream::Info, expected: u64) -> Result<()> {
    let state = &info.state;
    if expected <= state.last_sequence && (state.messages == 0 || expected < state.first_sequence) {
        return Err(fail(
            "open",
            "expected JetStream sequence is outside retained history",
        ));
    }
    Ok(())
}

fn next_sequence(sequence: u64) -> Result<u64> {
    sequence
        .checked_add(1)
        .ok_or_else(|| fail("cursor", "JetStream stream sequence overflow"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn acknowledger_wait_returns_immediately_when_idle_or_notified() {
        let ack = Arc::new(Acknowledger::default());
        assert_eq!(ack.wait_if_exhausted().await, 0);

        let notified = ack.cleared.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        ack.cleared.notify_waiters();
        tokio::time::timeout(Duration::from_millis(5), notified)
            .await
            .expect("notify wakes immediately");
    }

    #[test]
    fn p9_s34_consumer_validation_accepts_pipelined_max_ack_pending() {
        let settings = Settings {
            server: "nats://127.0.0.1:4222".parse().unwrap(),
            tls: false,
            tls_ca: None,
            stream: "quotes".into(),
            consumer: "cf".into(),
            rows: 1024,
            bytes: 1 << 20,
        };
        let mut info: consumer::Info = serde_json::from_value(json!({
            "stream_name": "quotes",
            "name": "cf",
            "created": "1970-01-01T00:00:00Z",
            "config": {
                "durable_name": "cf",
                "ack_policy": "explicit",
                "deliver_policy": "all",
                "ack_wait": 1_000_000_000,
                "max_deliver": -1,
                "max_ack_pending": 256
            },
            "delivered": { "consumer_seq": 0, "stream_seq": 0 },
            "ack_floor": { "consumer_seq": 0, "stream_seq": 0 },
            "num_ack_pending": 0,
            "num_redelivered": 0,
            "num_waiting": 0,
            "num_pending": 0
        }))
        .unwrap();
        validate_consumer(&info, &settings).expect("max_ack_pending=256 is accepted");
        info.config.max_ack_pending = 0;
        assert!(validate_consumer(&info, &settings).is_err());

        info.ack_floor.stream_sequence = 10;
        info.delivered.stream_sequence = 25;
        info.num_ack_pending = 15;
        assert_eq!(resume_floor(&info, 25).unwrap(), 10);
    }
}
