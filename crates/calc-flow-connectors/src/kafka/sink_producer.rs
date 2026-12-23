//! Pipelined Kafka producer backed by `ThreadedProducer` with atomic in-flight
//! tracking and zero-amplification transactional epoch staging.
//!
//! Inspired by Arroyo's callback-driven `ProducerContext`, this avoids per-message
//! `oneshot::channel` / `Box<Sender>` allocations on both ordinary and transactional
//! Kafka sinks, while framing transactional epochs once into a single contiguous
//! buffer.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use calc_flow::{JsonMap, Result};
use rdkafka::ClientContext;
use rdkafka::config::ClientConfig;
use rdkafka::error::{KafkaError, RDKafkaErrorCode};
use rdkafka::producer::{BaseRecord, DeliveryResult, Producer, ProducerContext, ThreadedProducer};
use serde_json::Value;
use tokio::sync::Notify;

use super::fail;

const MAX_INFLIGHT_RECORDS: usize = 65_536;
const MAX_INFLIGHT_BYTES: usize = 64 * 1024 * 1024;
const RECORD_HEADER_BYTES: usize = 8;

struct WaiterGuard<'a>(&'a AtomicUsize);

impl<'a> WaiterGuard<'a> {
    fn enter(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter)
    }
}

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

pub(super) struct DeliveryTracker {
    inflight_records: AtomicUsize,
    inflight_bytes: AtomicUsize,
    waiters: AtomicUsize,
    failure: Mutex<Option<String>>,
    notify: Notify,
}

impl DeliveryTracker {
    pub(super) fn new() -> Self {
        Self {
            inflight_records: AtomicUsize::new(0),
            inflight_bytes: AtomicUsize::new(0),
            waiters: AtomicUsize::new(0),
            failure: Mutex::new(None),
            notify: Notify::new(),
        }
    }

    pub(super) fn check_failure(&self, operation: &str) -> Result<()> {
        let guard = self.failure.lock().expect("delivery tracker mutex");
        if let Some(detail) = guard.as_ref() {
            return Err(fail(operation, detail));
        }
        Ok(())
    }

    pub(super) fn clear_failure(&self) {
        *self.failure.lock().expect("delivery tracker mutex") = None;
    }

    pub(super) fn record_failure(&self, detail: String) {
        let mut guard = self.failure.lock().expect("delivery tracker mutex");
        if guard.is_none() {
            *guard = Some(detail);
        }
        drop(guard);
        self.notify.notify_waiters();
    }

    pub(super) fn has_capacity(&self, payload_bytes: usize) -> bool {
        let records = self.inflight_records.load(Ordering::Acquire);
        if records == 0 {
            return true;
        }
        let bytes = self.inflight_bytes.load(Ordering::Acquire);
        records < MAX_INFLIGHT_RECORDS && bytes.saturating_add(payload_bytes) <= MAX_INFLIGHT_BYTES
    }

    pub(super) fn reserve(&self, payload_bytes: usize) {
        self.inflight_records.fetch_add(1, Ordering::AcqRel);
        self.inflight_bytes
            .fetch_add(payload_bytes, Ordering::AcqRel);
    }

    pub(super) fn release(&self, payload_bytes: usize) {
        self.inflight_bytes
            .fetch_sub(payload_bytes, Ordering::AcqRel);
        self.inflight_records.fetch_sub(1, Ordering::AcqRel);
        if self.waiters.load(Ordering::Acquire) > 0 {
            self.notify.notify_waiters();
        }
    }

    pub(super) fn on_delivery(&self, ok: bool, detail: Option<String>, payload_bytes: usize) {
        if !ok && let Some(msg) = detail {
            self.record_failure(msg);
        }
        self.release(payload_bytes);
    }

    #[cfg(test)]
    pub(super) fn inflight(&self) -> (usize, usize) {
        (
            self.inflight_records.load(Ordering::Acquire),
            self.inflight_bytes.load(Ordering::Acquire),
        )
    }

    pub(super) async fn wait_for_capacity(
        &self,
        payload_bytes: usize,
        operation: &str,
    ) -> Result<()> {
        loop {
            self.check_failure(operation)?;
            if self.has_capacity(payload_bytes) {
                return Ok(());
            }
            let _guard = WaiterGuard::enter(&self.waiters);
            let notified = self.notify.notified();
            if self.has_capacity(payload_bytes) {
                return Ok(());
            }
            self.check_failure(operation)?;
            notified.await;
        }
    }

    pub(super) async fn drain(&self, operation: &str) -> Result<()> {
        loop {
            self.check_failure(operation)?;
            if self.inflight_records.load(Ordering::Acquire) == 0 {
                return Ok(());
            }
            let _guard = WaiterGuard::enter(&self.waiters);
            let notified = self.notify.notified();
            if self.inflight_records.load(Ordering::Acquire) == 0 {
                return self.check_failure(operation);
            }
            self.check_failure(operation)?;
            notified.await;
        }
    }
}

pub(super) struct DeliveryContext(Arc<DeliveryTracker>);

impl ClientContext for DeliveryContext {}

impl ProducerContext for DeliveryContext {
    type DeliveryOpaque = usize;

    fn delivery(&self, delivery_result: &DeliveryResult<'_>, payload_bytes: usize) {
        match delivery_result {
            Ok(_) => self.0.on_delivery(true, None, payload_bytes),
            Err((error, _)) => self.0.on_delivery(
                false,
                Some(format!("Kafka delivery ACK failed: {error}")),
                payload_bytes,
            ),
        }
    }
}

pub(super) type NativeProducer = Arc<ThreadedProducer<DeliveryContext>>;

pub(super) struct PipelinedKafkaProducer {
    producer: NativeProducer,
    tracker: Arc<DeliveryTracker>,
}

impl PipelinedKafkaProducer {
    pub(super) fn new(client: &ClientConfig) -> Result<Self> {
        let tracker = Arc::new(DeliveryTracker::new());
        let producer = client
            .create_with_context(DeliveryContext(Arc::clone(&tracker)))
            .map_err(|error| fail("open", &error.to_string()))?;
        Ok(Self {
            producer: Arc::new(producer),
            tracker,
        })
    }

    pub(super) fn raw(&self) -> &NativeProducer {
        &self.producer
    }

    pub(super) fn clear_failure(&self) {
        self.tracker.clear_failure();
    }

    pub(super) async fn enqueue(&self, topic: &str, payload: &[u8]) -> Result<()> {
        self.enqueue_for(topic, payload, "write").await
    }

    pub(super) async fn enqueue_for(
        &self,
        topic: &str,
        payload: &[u8],
        operation: &str,
    ) -> Result<()> {
        let len = payload.len();
        self.tracker.wait_for_capacity(len, operation).await?;
        self.send_with_retry(len, operation, || {
            BaseRecord::<(), [u8], usize>::with_opaque_to(topic, len).payload(payload)
        })
        .await
    }

    pub(super) async fn enqueue_keyed_partition(
        &self,
        topic: &str,
        partition: i32,
        key: &[u8],
        payload: &[u8],
        operation: &str,
    ) -> Result<()> {
        let len = payload.len();
        self.tracker.wait_for_capacity(len, operation).await?;
        self.send_with_retry(len, operation, || {
            BaseRecord::<[u8], [u8], usize>::with_opaque_to(topic, len)
                .partition(partition)
                .key(key)
                .payload(payload)
        })
        .await
    }

    async fn send_with_retry<'a, K: rdkafka::message::ToBytes + ?Sized + 'a>(
        &self,
        len: usize,
        operation: &str,
        make_record: impl Fn() -> BaseRecord<'a, K, [u8], usize>,
    ) -> Result<()> {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            self.tracker.check_failure(operation)?;
            self.tracker.reserve(len);
            match self.producer.send(make_record()) {
                Ok(()) => return Ok(()),
                Err((KafkaError::MessageProduction(RDKafkaErrorCode::QueueFull), _))
                    if tokio::time::Instant::now() < deadline =>
                {
                    self.tracker.release(len);
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
                Err((error, _)) => {
                    self.tracker.release(len);
                    let detail = format!("Kafka enqueue failed: {error}");
                    self.tracker.record_failure(detail.clone());
                    return Err(fail(operation, &detail));
                }
            }
        }
    }

    pub(super) async fn drain(&self, operation: &str) -> Result<()> {
        self.tracker.drain(operation).await
    }

    pub(super) async fn flush(&self, timeout: Duration, operation: &'static str) -> Result<()> {
        let producer = Arc::clone(&self.producer);
        tokio::task::spawn_blocking(move || producer.flush(timeout))
            .await
            .map_err(|error| fail(operation, &format!("Kafka flush worker failed: {error}")))?
            .map_err(|error| fail(operation, &error.to_string()))?;
        self.tracker.check_failure(operation)
    }
}

/// Incrementally framed durable record segment for one transactional epoch.
///
/// Writes the wire framing (`[count: u64_be]([len: u64_be][payload])*`) once
/// directly into a single contiguous buffer, hashes it once at `pre_commit`,
/// transfers ownership zero-copy at `pre_commit_segments`, and validates
/// `commit` against the cached digest without retaining or copying the epoch.
pub(super) struct StagedEpochBuffer {
    bytes: Vec<u8>,
    records: u64,
    payload_bytes: u64,
    digest: Option<(u64, String)>,
    taken: bool,
}

impl Default for StagedEpochBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl StagedEpochBuffer {
    pub(super) fn new() -> Self {
        Self {
            bytes: vec![0_u8; RECORD_HEADER_BYTES],
            records: 0,
            payload_bytes: 0,
            digest: None,
            taken: false,
        }
    }

    pub(super) fn clear(&mut self) {
        if self.taken {
            self.bytes = vec![0_u8; RECORD_HEADER_BYTES];
            self.taken = false;
        } else {
            self.bytes.clear();
            self.bytes.resize(RECORD_HEADER_BYTES, 0);
        }
        self.records = 0;
        self.payload_bytes = 0;
        self.digest = None;
    }

    pub(super) const fn payload_bytes(&self) -> u64 {
        self.payload_bytes
    }

    pub(super) fn push(&mut self, payload: &[u8]) -> Result<()> {
        let len = u64::try_from(payload.len())
            .map_err(|_| fail("write", "Kafka record length exceeds u64"))?;
        let next_records = self
            .records
            .checked_add(1)
            .ok_or_else(|| fail("write", "Kafka epoch record count exceeds u64"))?;
        let next_bytes = self
            .payload_bytes
            .checked_add(len)
            .ok_or_else(|| fail("write", "Kafka epoch byte count exhausted u64"))?;
        self.bytes
            .reserve(RECORD_HEADER_BYTES.saturating_add(payload.len()));
        self.bytes.extend_from_slice(&len.to_be_bytes());
        self.bytes.extend_from_slice(payload);
        self.records = next_records;
        self.payload_bytes = next_bytes;
        self.digest = None;
        Ok(())
    }

    pub(super) fn finalize(&mut self) -> (u64, &str) {
        if self.digest.is_none() {
            self.bytes[..RECORD_HEADER_BYTES].copy_from_slice(&self.records.to_be_bytes());
            let len = u64::try_from(self.bytes.len()).unwrap_or(u64::MAX);
            let hash = crate::evidence::sha256_hex(&self.bytes);
            self.digest = Some((len, hash));
        }
        let (len, hash) = self.digest.as_ref().expect("digest populated above");
        (*len, hash.as_str())
    }

    pub(super) fn take_segment(&mut self) -> Vec<u8> {
        let _ = self.finalize();
        self.taken = true;
        std::mem::take(&mut self.bytes)
    }

    pub(super) fn validate_evidence(&mut self, evidence: &JsonMap) -> Result<()> {
        let (expected_len, expected_hash) = self.finalize();
        let actual_len = evidence.get("segment_bytes").and_then(Value::as_u64);
        let actual_hash = evidence.get("segment_sha256").and_then(Value::as_str);
        if actual_len != Some(expected_len) || actual_hash != Some(expected_hash) {
            return Err(fail(
                "recover",
                "prepared record segment hash or length disagrees with active epoch",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delivery_tracker_accounts_inflight_and_latches_first_error() {
        let tracker = DeliveryTracker::new();
        assert!(tracker.has_capacity(1024));
        tracker.reserve(1024);
        assert_eq!(tracker.inflight(), (1, 1024));
        tracker.on_delivery(true, None, 1024);
        assert_eq!(tracker.inflight(), (0, 0));
        assert!(tracker.check_failure("write").is_ok());

        tracker.reserve(256);
        tracker.on_delivery(false, Some("first error".into()), 256);
        tracker.on_delivery(false, Some("second error".into()), 0);
        let err = tracker.check_failure("write").unwrap_err();
        assert!(err.to_string().contains("first error"), "{err}");
        tracker.clear_failure();
        assert!(tracker.check_failure("write").is_ok());
    }

    #[tokio::test]
    async fn delivery_tracker_wait_and_drain_unblock_on_release_and_error() {
        let tracker = Arc::new(DeliveryTracker::new());
        tracker.reserve(MAX_INFLIGHT_BYTES);
        assert!(!tracker.has_capacity(1));
        let releaser = Arc::clone(&tracker);
        let handle = tokio::spawn(async move {
            tokio::task::yield_now().await;
            releaser.release(MAX_INFLIGHT_BYTES);
        });
        tracker.wait_for_capacity(1, "write").await.unwrap();
        handle.await.unwrap();

        tracker.reserve(128);
        let drainer = Arc::clone(&tracker);
        let handle = tokio::spawn(async move {
            tokio::task::yield_now().await;
            drainer.release(128);
        });
        tracker.drain("pre_commit").await.unwrap();
        handle.await.unwrap();

        tracker.record_failure("broker down".into());
        let err = tracker.wait_for_capacity(1, "write").await.unwrap_err();
        assert!(err.to_string().contains("broker down"), "{err}");
        let err = tracker.drain("commit").await.unwrap_err();
        assert!(err.to_string().contains("broker down"), "{err}");
    }

    #[test]
    fn staged_epoch_buffer_matches_legacy_framing_and_validates_after_take() {
        let mut staged = StagedEpochBuffer::new();
        staged.push(b"alpha").unwrap();
        staged.push(b"").unwrap();
        staged.push(b"beta-123").unwrap();
        assert_eq!(staged.payload_bytes(), 13);

        let (len, hash) = staged.finalize();
        let hash = hash.to_owned();
        let segment = staged.take_segment();
        assert_eq!(segment.len() as u64, len);
        let legacy =
            super::super::encode_records(&[b"alpha".to_vec(), Vec::new(), b"beta-123".to_vec()])
                .unwrap();
        assert_eq!(segment, legacy);
        assert_eq!(crate::evidence::sha256_hex(&legacy), hash);

        let evidence = JsonMap::from([
            ("segment_bytes".into(), Value::from(len)),
            ("segment_sha256".into(), Value::String(hash)),
        ]);
        staged.validate_evidence(&evidence).unwrap();

        let bad = JsonMap::from([
            ("segment_bytes".into(), Value::from(len + 1)),
            ("segment_sha256".into(), Value::String("0".repeat(64))),
        ]);
        assert!(staged.validate_evidence(&bad).is_err());

        staged.clear();
        assert_eq!(staged.payload_bytes(), 0);
        let (empty_len, _) = staged.finalize();
        assert_eq!(empty_len, 8);
    }
}
