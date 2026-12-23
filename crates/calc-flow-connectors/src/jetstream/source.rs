use std::{sync::Arc, time::Duration};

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
use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio::sync::{Mutex, Notify};

use super::{IO_TIMEOUT, Settings, fail};

const PULL_WAIT: Duration = Duration::from_millis(200);
const PENDING_WAIT: Duration = Duration::from_millis(25);
const MAX_ACK_WAIT: Duration = Duration::from_secs(3);
const RECOVER_WAIT: Duration = Duration::from_secs(5);
const HEADROOM_BYTES: usize = 4096;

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
    pending: Option<Pending>,
}

#[derive(Default)]
struct Acknowledger {
    state: Mutex<Option<AckState>>,
    cleared: Notify,
}

impl Acknowledger {
    async fn has_pending(&self) -> bool {
        self.state
            .lock()
            .await
            .as_ref()
            .is_some_and(|state| state.pending.is_some())
    }

    async fn wait_if_pending(&self) -> bool {
        let notified = self.cleared.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if !self.has_pending().await {
            return false;
        }
        let _ = tokio::time::timeout(PENDING_WAIT, notified).await;
        self.has_pending().await
    }

    async fn hold(&self, sequence: u64, message: Message) -> Result<()> {
        let (_, acker) = message.split();
        let mut guard = self.state.lock().await;
        let state = guard
            .as_mut()
            .ok_or_else(|| fail("poll", "JetStream source is closed"))?;
        if state.pending.is_some() {
            return Err(fail("poll", "JetStream pending credit exhausted"));
        }
        state.pending = Some(Pending { sequence, acker });
        Ok(())
    }
}

#[async_trait]
impl DurableCursorAcknowledger for Acknowledger {
    async fn acknowledge(&self, cursor: &Cursor) -> Result<()> {
        let mut guard = self.state.lock().await;
        let state = guard
            .as_mut()
            .ok_or_else(|| fail("ack", "JetStream source is closed"))?;
        let sequence = state.identity.sequence(cursor)?;
        if state.durable == sequence {
            return Ok(());
        }
        let pending = state
            .pending
            .as_ref()
            .filter(|pending| pending.sequence == sequence)
            .ok_or_else(|| {
                fail(
                    "ack",
                    "durable cursor does not match the pending JetStream message",
                )
            })?;
        tokio::time::timeout(IO_TIMEOUT, pending.acker.double_ack())
            .await
            .map_err(|_| fail("ack", "JetStream ACK reply timed out"))?
            .map_err(|_| fail("ack", "JetStream ACK failed"))?;
        state.durable = sequence;
        state.pending = None;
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
        *self.ack.state.lock().await = Some(AckState {
            identity: identity.clone(),
            durable: floor,
            pending: None,
        });
        if let Some(cursor) = resume.filter(|_| floor != durable) {
            self.recover_ack(&consumer, &identity, durable, cursor)
                .await?;
        }
        Ok(Active {
            stream,
            consumer,
            identity,
            seen: durable,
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
        sequence: u64,
        cursor: &Cursor,
    ) -> Result<()> {
        let message = pull(consumer, self.settings.bytes, RECOVER_WAIT)
            .await?
            .ok_or_else(|| fail("open", "durable JetStream message could not be redelivered"))?;
        if identity.message_sequence(&message)? != sequence {
            return Err(fail(
                "open",
                "JetStream redelivery differs from the durable cursor",
            ));
        }
        self.ack.hold(sequence, message).await?;
        self.ack.acknowledge(cursor).await
    }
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
        if self.ack.wait_if_pending().await {
            return Ok(Some(SourceEvent::Idle));
        }
        let active = self
            .active
            .as_mut()
            .ok_or_else(|| fail("poll", "JetStream source is closed"))?;
        let event = active.poll(&self.schema, &self.settings, &self.ack).await?;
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
    ) -> Result<SourceEvent> {
        let expected = next_sequence(self.seen)?;
        let Some(message) = pull(&self.consumer, settings.bytes, PULL_WAIT).await? else {
            self.validate_idle(expected).await?;
            return Ok(SourceEvent::Idle);
        };
        self.admit(message, schema, settings, ack, expected).await
    }

    async fn admit(
        &mut self,
        message: Message,
        schema: &SchemaRef,
        settings: &Settings,
        ack: &Acknowledger,
        expected: u64,
    ) -> Result<SourceEvent> {
        let sequence = self.identity.message_sequence(&message)?;
        if sequence <= self.seen {
            return Ok(SourceEvent::Idle);
        }
        if sequence != expected {
            return Err(fail(
                "poll",
                "expected JetStream stream sequence was lost or skipped",
            ));
        }
        let batch = decode(&message, schema, settings)?;
        let cursor = self.identity.cursor(sequence)?;
        ack.hold(sequence, message).await?;
        self.seen = sequence;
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

async fn pull(
    consumer: &PullConsumer,
    max_bytes: usize,
    wait: Duration,
) -> Result<Option<Message>> {
    let mut messages = consumer
        .batch()
        .max_messages(1)
        .max_bytes(pull_byte_limit(max_bytes))
        .expires(wait)
        .messages()
        .await
        .map_err(|_| fail("poll", "JetStream pull request failed"))?;
    messages
        .next()
        .await
        .transpose()
        .map_err(|_| fail("poll", "JetStream pull delivery failed"))
}

fn decode(message: &Message, schema: &SchemaRef, settings: &Settings) -> Result<Batch> {
    if message.payload.len() > settings.bytes {
        return Err(fail(
            "decode",
            "JetStream payload exceeds the configured byte limit",
        ));
    }
    let record = crate::fixed_json::decode(&message.payload, schema, settings.rows, settings.bytes)
        .map_err(|reason| fail("decode", reason))?;
    Batch::table(vec![record], BatchMetadata::default())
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
    if config.ack_policy != AckPolicy::Explicit || config.max_ack_pending != 1 {
        return Err(fail(
            "open",
            "JetStream requires explicit ACK and max_ack_pending=1",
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
    if next_sequence(floor)? == durable
        && info.delivered.stream_sequence == durable
        && info.num_ack_pending == 1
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
        assert!(!ack.wait_if_pending().await);

        let notified = ack.cleared.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        ack.cleared.notify_waiters();
        tokio::time::timeout(Duration::from_millis(5), notified)
            .await
            .expect("notify wakes immediately");
    }
}
