//! Pipelined Kafka producer backed by `ThreadedProducer` with atomic in-flight tracking.
//!
//! Inspired by Arroyo's callback-driven `ProducerContext`, this avoids per-message
//! `oneshot::channel` / `Box<Sender>` allocations and eliminates synchronous per-batch
//! `linger.ms` stalls on `OrdinaryKafkaSink`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use calc_flow::Result;
use rdkafka::ClientContext;
use rdkafka::config::ClientConfig;
use rdkafka::error::{KafkaError, RDKafkaErrorCode};
use rdkafka::producer::{BaseRecord, DeliveryResult, Producer, ProducerContext, ThreadedProducer};
use tokio::sync::Notify;

use super::fail;

const MAX_INFLIGHT_RECORDS: usize = 65_536;
const MAX_INFLIGHT_BYTES: usize = 64 * 1024 * 1024;

pub(super) struct DeliveryTracker {
    inflight_records: AtomicUsize,
    inflight_bytes: AtomicUsize,
    failure: Mutex<Option<String>>,
    notify: Notify,
}

impl DeliveryTracker {
    pub(super) fn new() -> Self {
        Self {
            inflight_records: AtomicUsize::new(0),
            inflight_bytes: AtomicUsize::new(0),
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
        let prev = self.inflight_records.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 || prev == MAX_INFLIGHT_RECORDS {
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
            let notified = self.notify.notified();
            if self.has_capacity(payload_bytes) {
                return Ok(());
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

pub(super) struct PipelinedKafkaProducer {
    producer: Arc<ThreadedProducer<DeliveryContext>>,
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

    pub(super) async fn enqueue(&self, topic: &str, payload: &[u8]) -> Result<()> {
        let len = payload.len();
        self.tracker.wait_for_capacity(len, "write").await?;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            self.tracker.check_failure("write")?;
            self.tracker.reserve(len);
            let record = BaseRecord::<(), [u8], usize>::with_opaque_to(topic, len).payload(payload);
            match self.producer.send(record) {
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
                    return Err(fail("write", &detail));
                }
            }
        }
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
    }

    #[tokio::test]
    async fn delivery_tracker_wait_for_capacity_unblocks_on_release_and_error() {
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

        tracker.record_failure("broker down".into());
        let err = tracker.wait_for_capacity(1, "write").await.unwrap_err();
        assert!(err.to_string().contains("broker down"), "{err}");
    }
}
