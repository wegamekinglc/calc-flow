//! The envelope + rows + bytes bounded channel carried by every stream edge
//! (spec S10, plan task M1.4).
//!
//! One edge owns exactly one channel with exactly one producer and exactly
//! one consumer (invariant I10): [`EdgeSender`] and [`EdgeReceiver`] are
//! deliberately not `Clone`, and both `send` and `recv` take `&mut self`, so
//! the single-producer/single-consumer contract is enforced at compile time.
//! That invariant is what makes the coordination design sound: a single
//! mutex-protected budget plus a [`tokio::sync::Notify`] wakeup performs the
//! atomic three-dimension reservation, and with at most one waiting sender a
//! release notification can never be consumed by a waiter that cannot make
//! progress (the multi-producer lost-wakeup mode the plan calls out).
//!
//! Reservation and release follow S10.1: a sender reserves all three dimensions
//! atomically with the enqueue, inside one critical section, so a blocked
//! send holds no reservation and dropping the send future leaves the budget
//! untouched; the consumer's reservation is released exactly once, when the
//! receiver dequeues the message or when the queued remainder is dropped
//! with the receiver. Closing the receiver wakes a blocked sender with
//! [`CalcFlowError::EdgeClosed`].

#[cfg(test)]
pub(crate) mod fusion_observer;

use std::{fmt, sync::Arc, time::Duration};

use tokio::sync::Notify;

use super::{
    StreamMessage,
    edge_queue::{DequeueOutcome, EdgeQueueCore},
    metrics::{MetricsRecorder, MetricsTimer},
};
use crate::{CalcFlowError, EdgeBudget, Result, batch::checked_accumulate};

/// Outcome of a non-blocking send attempt on a bounded edge channel.
pub(crate) enum TrySendOutcome {
    Sent,
    Full(StreamMessage),
}

/// Outcome of a non-blocking receive attempt on a bounded edge channel.
pub(crate) enum TryRecvOutcome {
    Message(StreamMessage),
    Empty,
    Closed,
}

/// The logical queue charge of one edge message (spec S10.2).
///
/// Data messages charge one message, the batch row count, and the batch
/// [`Batch::estimated_bytes`](crate::Batch::estimated_bytes) estimate;
/// control messages (watermark, barrier, idle, end-of-input) charge one
/// message and zero rows/bytes. Every envelope therefore consumes one finite
/// slot even when its row and byte cost is zero. Charges are
/// logical reservations, not process RSS measurements; fan-out edges each
/// charge their own channel even though the Arrow buffers are shared (S3).
///
/// All arithmetic is checked: overflowing sums are typed errors (S10.2).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EnvelopeCost {
    messages: usize,
    rows: usize,
    bytes: usize,
}

impl EnvelopeCost {
    /// The additive identity used for an empty queue.
    pub const ZERO: Self = Self {
        messages: 0,
        rows: 0,
        bytes: 0,
    };

    /// Builds a cost from explicit components, for example in tests.
    pub const fn new(messages: usize, rows: usize, bytes: usize) -> Self {
        Self {
            messages,
            rows,
            bytes,
        }
    }

    /// Computes the charge of one message before it enters the queue.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] when a table batch cannot
    /// be measured (see [`Batch::estimated_bytes`](crate::Batch::estimated_bytes)).
    pub fn of_message(message: &StreamMessage) -> Result<Self> {
        match message.as_data() {
            Some(batch) => Ok(Self {
                messages: 1,
                rows: batch.num_rows(),
                bytes: batch.estimated_bytes()?,
            }),
            None => Ok(Self {
                messages: 1,
                ..Self::ZERO
            }),
        }
    }

    pub const fn messages(&self) -> usize {
        self.messages
    }

    pub const fn rows(&self) -> usize {
        self.rows
    }

    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Adds two costs component-wise.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] when a component sum
    /// overflows `usize` (S10.2).
    pub fn checked_add(&self, other: &Self) -> Result<Self> {
        Ok(Self {
            messages: checked_accumulate(self.messages, other.messages, "envelope_cost.messages")?,
            rows: checked_accumulate(self.rows, other.rows, "envelope_cost.rows")?,
            bytes: checked_accumulate(self.bytes, other.bytes, "envelope_cost.bytes")?,
        })
    }

    /// Releases `other` from `self` component-wise.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::Internal`] when a component would underflow;
    /// releasing more than was charged violates the reservation accounting
    /// invariant and is never a caller-facing condition.
    pub fn checked_sub(&self, other: &Self) -> Result<Self> {
        let release = |charged: usize, released: usize, component: &str| {
            charged.checked_sub(released).ok_or_else(|| CalcFlowError::Internal {
                message: format!(
                    "envelope cost accounting underflowed on {component}: released {released} with only {charged} charged"
                ),
            })
        };
        Ok(Self {
            messages: release(self.messages, other.messages, "messages")?,
            rows: release(self.rows, other.rows, "rows")?,
            bytes: release(self.bytes, other.bytes, "bytes")?,
        })
    }

    /// Component-wise maximum, used for the queue high-water marks (NFR-6).
    pub(crate) fn max_components(&self, other: &Self) -> Self {
        Self {
            messages: self.messages.max(other.messages),
            rows: self.rows.max(other.rows),
            bytes: self.bytes.max(other.bytes),
        }
    }
}

struct Shared {
    core: EdgeQueueCore,
    capacity_available: Notify,
    message_available: Notify,
}

impl std::ops::Deref for Shared {
    type Target = EdgeQueueCore;
    fn deref(&self) -> &Self::Target {
        &self.core
    }
}

/// A point-in-time snapshot of one edge channel's occupancy and
/// backpressure counters (spec NFR-6; the M2.5 metrics surface aggregates
/// these per edge).
///
/// `queue_depth`, `charged_rows`, and `charged_bytes` are the current
/// reservations; the `high_water_*` fields are their monotone maxima and
/// never regress. `blocked_sends` counts sends that had to await capacity at
/// least once, and `blocked_duration` accumulates the time those sends spent
/// waiting. A send that is cancelled, or that is woken by receiver
/// close/drop, while it waits still increments `blocked_sends` but
/// contributes nothing to `blocked_duration`, which only accumulates
/// when a blocked send eventually enqueues. Snapshots are consistent: every
/// field is read under one lock.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ChannelMetrics {
    pub queue_depth: usize,
    pub charged_rows: usize,
    pub charged_bytes: usize,
    pub high_water_depth: usize,
    pub high_water_rows: usize,
    pub high_water_bytes: usize,
    pub blocked_sends: u64,
    pub blocked_duration: Duration,
}

impl fmt::Debug for Shared {
    /// Diagnostics show the edge identity and budget only; queued payloads
    /// never appear (invariant I4).
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Shared")
            .field("edge", &self.edge)
            .field("budget", &self.budget)
            .finish_non_exhaustive()
    }
}

/// Creates the bounded channel for one edge.
///
/// `edge` is the stable edge identifier assigned at compile time (plan
/// M1.1); it names the edge in errors and metrics. `budget.max_rows`
/// independently caps queued envelopes and charged rows, while
/// `budget.max_bytes` caps charged bytes (spec S10.1). Both fields must be
/// positive.
///
/// # Errors
///
/// Returns [`CalcFlowError::InvalidArgument`] when `edge` is empty or either
/// budget limit is zero.
///
/// # Examples
///
/// ```
/// use calc_flow::{EdgeBudget, edge_channel};
///
/// let (_sender, _receiver) = edge_channel(
///     "source.out->node.in",
///     EdgeBudget { max_rows: 10_000, max_bytes: 64 << 20 },
/// )?;
/// # Ok::<(), calc_flow::CalcFlowError>(())
/// ```
pub fn edge_channel(
    edge: impl Into<String>,
    budget: EdgeBudget,
) -> Result<(EdgeSender, EdgeReceiver)> {
    edge_channel_with_metrics(edge, budget, &MetricsRecorder::default())
}

pub(crate) fn edge_channel_with_metrics(
    edge: impl Into<String>,
    budget: EdgeBudget,
    metrics: &MetricsRecorder,
) -> Result<(EdgeSender, EdgeReceiver)> {
    let shared = Arc::new(Shared {
        core: EdgeQueueCore::new(edge.into(), budget, metrics)?,
        capacity_available: Notify::new(),
        message_available: Notify::new(),
    });
    #[cfg(test)]
    fusion_observer::record(&shared.edge, fusion_observer::Event::Construct);
    Ok((
        EdgeSender {
            shared: Arc::clone(&shared),
        },
        EdgeReceiver { shared },
    ))
}

/// The single producing handle of one edge channel.
///
/// Not `Clone` on purpose: every edge has exactly one producer (I10), and
/// `send` takes `&mut self`, so at most one send is ever in flight. That is
/// the precondition the budget-plus-notify coordination relies on.
pub struct EdgeSender {
    shared: Arc<Shared>,
}

impl fmt::Debug for EdgeSender {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EdgeSender")
            .field("edge", &self.shared.edge)
            .finish_non_exhaustive()
    }
}

/// The single consuming handle of one edge channel.
///
/// Not `Clone` on purpose: every edge has exactly one consumer (I10), and
/// `recv` takes `&mut self`. Dropping the receiver closes the edge for the
/// sender (a blocked send wakes with [`CalcFlowError::EdgeClosed`]) and
/// releases every queued reservation.
pub struct EdgeReceiver {
    shared: Arc<Shared>,
}

impl fmt::Debug for EdgeReceiver {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EdgeReceiver")
            .field("edge", &self.shared.edge)
            .finish_non_exhaustive()
    }
}

impl EdgeSender {
    /// Validates that one message can fit this edge without enqueueing it.
    ///
    /// The operator collector applies this to every fan-out branch before
    /// its first send, which keeps validation failures side-effect free.
    #[cfg(test)]
    pub(crate) fn validate_message(&self, message: &StreamMessage) -> Result<()> {
        self.shared.message_cost(message).map(|_| ())
    }

    /// Enqueues one message, awaiting capacity when any hard dimension is
    /// reached (the `Block` policy, spec S10.4).
    ///
    /// The three-dimensional reservation is atomic with the enqueue: a blocked
    /// send holds no reservation, so dropping this future while it waits
    /// leaves the budget exactly as if the send had never started (S10.1's
    /// cancelled-send rule). A single message larger than either row/byte
    /// limit fails before any wait; there is no oversize exception (S10.3).
    /// Every control or data envelope consumes one slot, including a
    /// zero-row/zero-byte data batch, and keeps its FIFO position (S1.1).
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] when the message's cost
    /// cannot be measured, [`CalcFlowError::EdgeBudgetExceeded`] when a complete
    /// message exceeds a configured limit, and [`CalcFlowError::EdgeClosed`]
    /// when the receiver is closed or dropped.
    pub async fn send(&mut self, message: StreamMessage) -> Result<()> {
        self.send_observed(message, None).await
    }

    pub(crate) async fn send_observed(
        &mut self,
        message: StreamMessage,
        observation: Option<&crate::operator::rolling_metrics::RollingMetricsRecorder>,
    ) -> Result<()> {
        let cost = EnvelopeCost::of_message(&message)?;
        self.send_observed_with_cost(message, cost, observation)
            .await
    }

    pub(crate) fn try_send_with_cost(
        &mut self,
        message: StreamMessage,
        cost: EnvelopeCost,
    ) -> Result<TrySendOutcome> {
        self.shared.validate_cost(&cost)?;
        let mut slot = Some(message);
        let outcome = self
            .shared
            .try_enqueue_inner(&mut slot, cost, &mut None, &mut None, false, false)?;
        if outcome.admitted {
            #[cfg(test)]
            fusion_observer::record(&self.shared.edge, fusion_observer::Event::Enqueue);
            if outcome.wake_consumer {
                self.shared.message_available.notify_one();
            }
            return Ok(TrySendOutcome::Sent);
        }
        Ok(TrySendOutcome::Full(
            slot.expect("unadmitted non-blocking send keeps its message"),
        ))
    }

    pub(crate) async fn send_observed_with_cost(
        &mut self,
        message: StreamMessage,
        cost: EnvelopeCost,
        observation: Option<&crate::operator::rolling_metrics::RollingMetricsRecorder>,
    ) -> Result<()> {
        let message = match self.try_send_with_cost(message, cost)? {
            TrySendOutcome::Sent => return Ok(()),
            TrySendOutcome::Full(message) => message,
        };
        self.send_slow_with_cost(message, cost, observation).await
    }

    async fn send_slow_with_cost(
        &mut self,
        message: StreamMessage,
        cost: EnvelopeCost,
        observation: Option<&crate::operator::rolling_metrics::RollingMetricsRecorder>,
    ) -> Result<()> {
        let mut message = Some(message);
        let notified = self.shared.capacity_available.notified();
        tokio::pin!(notified);
        let mut blocked_since = None;
        let mut metrics_blocked_since: Option<MetricsTimer> = None;
        loop {
            notified.as_mut().enable();
            let outcome = self.shared.try_enqueue_inner(
                &mut message,
                cost,
                &mut blocked_since,
                &mut metrics_blocked_since,
                true,
                true,
            )?;
            if outcome.admitted {
                #[cfg(test)]
                fusion_observer::record(&self.shared.edge, fusion_observer::Event::Enqueue);
                if outcome.wake_consumer {
                    self.shared.message_available.notify_one();
                }
                return Ok(());
            }
            {
                let _wait = observation.map(|recorder| {
                    recorder.stage(crate::operator::rolling_metrics::RollingStage::SendWait)
                });
                notified.as_mut().await;
            }
            notified.set(self.shared.capacity_available.notified());
        }
    }

    /// Returns the stable identifier of the edge this sender produces into.
    pub fn edge(&self) -> &str {
        &self.shared.edge
    }

    /// Returns a consistent snapshot of the channel's occupancy and
    /// backpressure counters.
    pub fn metrics(&self) -> ChannelMetrics {
        self.shared.metrics()
    }

    pub(crate) fn budget(&self) -> EdgeBudget {
        self.shared.budget
    }
}

impl EdgeReceiver {
    pub(crate) fn budget(&self) -> EdgeBudget {
        self.shared.budget
    }

    /// Dequeues the next message in FIFO order, awaiting one while the queue
    /// is empty.
    ///
    /// Dequeueing releases the message's reservation exactly once (S10.1) and
    /// wakes a blocked sender. Returns `None` once the queue is drained and
    /// either the sender was dropped or the receiver was closed; messages
    /// enqueued before a close remain receivable (drain semantics).
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::Internal`] when the reservation accounting
    /// underflows, which is unreachable by construction: every dequeue
    /// releases exactly the cost reserved at enqueue.
    pub async fn recv(&mut self) -> Result<Option<StreamMessage>> {
        match self.try_recv_nonblocking()? {
            TryRecvOutcome::Message(message) => return Ok(Some(message)),
            TryRecvOutcome::Closed => return Ok(None),
            TryRecvOutcome::Empty => {}
        }
        self.recv_slow().await
    }

    pub(crate) fn try_recv_nonblocking(&mut self) -> Result<TryRecvOutcome> {
        match self.shared.try_dequeue_inner(false)? {
            DequeueOutcome::Message {
                message,
                wake_producer,
            } => {
                #[cfg(test)]
                fusion_observer::record(&self.shared.edge, fusion_observer::Event::Dequeue);
                if wake_producer {
                    self.shared.capacity_available.notify_one();
                }
                Ok(TryRecvOutcome::Message(message))
            }
            DequeueOutcome::Empty => Ok(TryRecvOutcome::Empty),
            DequeueOutcome::Closed => Ok(TryRecvOutcome::Closed),
        }
    }

    async fn recv_slow(&mut self) -> Result<Option<StreamMessage>> {
        let notified = self.shared.message_available.notified();
        tokio::pin!(notified);
        loop {
            notified.as_mut().enable();
            match self.shared.try_dequeue_inner(true)? {
                DequeueOutcome::Message {
                    message,
                    wake_producer,
                } => {
                    #[cfg(test)]
                    fusion_observer::record(&self.shared.edge, fusion_observer::Event::Dequeue);
                    if wake_producer {
                        self.shared.capacity_available.notify_one();
                    }
                    return Ok(Some(message));
                }
                DequeueOutcome::Closed => return Ok(None),
                DequeueOutcome::Empty => {}
            }
            notified.as_mut().await;
            notified.set(self.shared.message_available.notified());
        }
    }

    /// Returns the stable identifier of the edge this receiver consumes.
    pub fn edge(&self) -> &str {
        &self.shared.edge
    }

    /// Returns a consistent snapshot of the channel's occupancy and
    /// backpressure counters.
    pub fn metrics(&self) -> ChannelMetrics {
        self.shared.metrics()
    }

    /// Closes the receiving side of the edge.
    ///
    /// A blocked or later send wakes/fails with [`CalcFlowError::EdgeClosed`]
    /// (S10.1). Messages already enqueued remain receivable; once the queue
    /// is drained, [`EdgeReceiver::recv`] returns `None`.
    pub fn close(&mut self) {
        self.shared.close_receiver();
        self.shared.capacity_available.notify_waiters();
    }
}

impl Drop for EdgeReceiver {
    /// Dropping the receiver closes the edge and releases every queued
    /// reservation, so a blocked sender always wakes with
    /// [`CalcFlowError::EdgeClosed`] and payload `Arc`s are released promptly
    /// instead of waiting for the sender to drop.
    fn drop(&mut self) {
        self.shared.drop_receiver();
        self.shared.capacity_available.notify_waiters();
    }
}

impl Drop for EdgeSender {
    /// Dropping the sender lets a waiting receiver observe `None` once the
    /// queue is drained; stream termination itself is the explicit
    /// end-of-input message (S1.6), never channel teardown.
    fn drop(&mut self) {
        self.shared.close_sender();
        self.shared.message_available.notify_waiters();
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::Arc, task::Poll};

    use datafusion::arrow::{array::Int64Array, record_batch::RecordBatch};

    use super::*;
    use crate::{Batch, BatchMetadata, Epoch, EventTime, StreamMessageKind};
    use parking_lot::Mutex;

    fn data_message(values: &[i64]) -> StreamMessage {
        let record = RecordBatch::try_from_iter(vec![(
            "value",
            Arc::new(Int64Array::from(values.to_vec())) as _,
        )])
        .unwrap();
        StreamMessage::data(Batch::table(vec![record], BatchMetadata::default()).unwrap())
    }

    #[derive(Default)]
    struct RollingTestClock(Mutex<Duration>);

    impl crate::operator::rolling_metrics::RollingMetricsClock for RollingTestClock {
        fn now(&self) -> Duration {
            *self.0.lock()
        }
    }

    #[tokio::test]
    async fn rolling_wait_observer_includes_repeated_wakes_and_cancelled_waits() {
        use crate::operator::rolling_metrics::{RollingCallback, RollingMetricsStore};

        let clock = Arc::new(RollingTestClock::default());
        let store = RollingMetricsStore::with_clock(clock.clone());
        let cancellation = crate::CancellationToken::new();
        let callback = store.begin(RollingCallback::Watermark, cancellation.clone());
        let recorder = callback.recorder();
        let (mut sender, receiver) = edge_channel(
            "rolling->output",
            EdgeBudget {
                max_rows: 2,
                max_bytes: 1024,
            },
        )
        .unwrap();
        sender.send(data_message(&[1, 2])).await.unwrap();
        let mut send = Box::pin(sender.send_observed(data_message(&[3, 4]), Some(&recorder)));
        assert!(futures::poll!(send.as_mut()).is_pending());
        *clock.0.lock() = Duration::from_nanos(3);
        receiver.shared.capacity_available.notify_waiters();
        assert!(futures::poll!(send.as_mut()).is_pending());
        *clock.0.lock() = Duration::from_nanos(10);
        cancellation.cancel();
        drop(send);
        drop(callback);
        let metrics = store.snapshot();
        assert_eq!(metrics.watermark.cancelled, 1);
        assert_eq!(
            metrics.watermark.send_wait_duration,
            Duration::from_nanos(10)
        );
        assert_eq!(
            metrics.watermark.callback_duration,
            Duration::from_nanos(10)
        );
        assert_eq!(receiver.metrics().blocked_sends, 1);
        assert_eq!(receiver.metrics().blocked_duration, Duration::ZERO);
        assert_eq!(receiver.metrics().charged_rows, 2);
    }

    #[tokio::test]
    async fn rolling_wait_observer_counts_closed_receiver_but_excludes_other_work() {
        use crate::operator::rolling_metrics::{RollingCallback, RollingMetricsStore};

        let clock = Arc::new(RollingTestClock::default());
        let store = RollingMetricsStore::with_clock(clock.clone());
        let callback = store.begin(RollingCallback::End, crate::CancellationToken::new());
        let recorder = callback.recorder();
        let (mut sender, mut receiver) = edge_channel(
            "rolling->output",
            EdgeBudget {
                max_rows: 1,
                max_bytes: 1024,
            },
        )
        .unwrap();
        sender.send(data_message(&[1])).await.unwrap();
        *clock.0.lock() = Duration::from_nanos(2);
        let mut send = Box::pin(sender.send_observed(data_message(&[2]), Some(&recorder)));
        assert!(futures::poll!(send.as_mut()).is_pending());
        *clock.0.lock() = Duration::from_nanos(9);
        receiver.close();
        let result = send.await;
        assert!(matches!(result, Err(CalcFlowError::EdgeClosed { .. })));
        *clock.0.lock() = Duration::from_nanos(14);
        callback.complete(&result);
        let metrics = store.snapshot();
        assert_eq!(metrics.end.failed, 1);
        assert_eq!(metrics.end.send_wait_duration, Duration::from_nanos(7));
        assert_eq!(metrics.end.other_duration, Duration::from_nanos(7));
        assert_eq!(metrics.end.callback_duration, Duration::from_nanos(14));
        assert_eq!(receiver.metrics().blocked_duration, Duration::ZERO);
    }

    #[tokio::test]
    async fn mixed_data_and_control_messages_keep_one_fifo_order() {
        let (mut sender, mut receiver) = edge_channel(
            "source.out->node.in",
            EdgeBudget {
                max_rows: 100,
                max_bytes: 1 << 20,
            },
        )
        .unwrap();

        sender.send(data_message(&[1])).await.unwrap();
        sender
            .send(StreamMessage::watermark(EventTime::from_micros(7)))
            .await
            .unwrap();
        sender.send(data_message(&[2])).await.unwrap();
        sender
            .send(StreamMessage::barrier(Epoch::INITIAL))
            .await
            .unwrap();
        sender.send(StreamMessage::idle()).await.unwrap();
        sender.send(StreamMessage::end_of_input()).await.unwrap();
        drop(sender);

        let mut kinds = Vec::new();
        while let Some(message) = receiver.recv().await.unwrap() {
            kinds.push(message.kind());
        }
        assert_eq!(
            kinds,
            [
                StreamMessageKind::Data,
                StreamMessageKind::Watermark,
                StreamMessageKind::Data,
                StreamMessageKind::Barrier,
                StreamMessageKind::Idle,
                StreamMessageKind::EndOfInput,
            ]
        );
    }

    #[tokio::test]
    async fn zero_cost_messages_block_at_the_slot_limit_and_resume_fifo() {
        const SLOT_LIMIT: usize = 3;
        const MESSAGE_COUNT: usize = 30;

        let message_factories: [fn(usize) -> StreamMessage; 3] = [
            |_| StreamMessage::idle(),
            |index| {
                StreamMessage::watermark(EventTime::from_micros(
                    i64::try_from(index).expect("the bounded test index fits i64"),
                ))
            },
            |_| data_message(&[]),
        ];

        for make_message in message_factories {
            let assert_message = |message: StreamMessage, index| {
                let expected = make_message(index);
                assert_eq!(message.kind(), expected.kind());
                assert_eq!(message.as_watermark(), expected.as_watermark());
            };
            let (mut sender, mut receiver) = edge_channel(
                "source.out->node.in",
                EdgeBudget {
                    max_rows: SLOT_LIMIT,
                    max_bytes: 1 << 20,
                },
            )
            .unwrap();

            for index in 0..SLOT_LIMIT {
                let message = make_message(index);
                let cost = EnvelopeCost::of_message(&message).unwrap();
                assert_eq!((cost.messages(), cost.rows(), cost.bytes()), (1, 0, 0));
                sender.send(message).await.unwrap();
            }

            for index in SLOT_LIMIT..MESSAGE_COUNT {
                let mut blocked = Box::pin(sender.send(make_message(index)));
                assert!(matches!(futures::poll!(blocked.as_mut()), Poll::Pending));

                let metrics = receiver.metrics();
                assert_eq!(metrics.queue_depth, SLOT_LIMIT);
                assert_eq!(metrics.charged_rows, 0);
                assert_eq!(metrics.charged_bytes, 0);
                assert_eq!(metrics.high_water_depth, SLOT_LIMIT);
                assert_eq!(metrics.high_water_rows, 0);
                assert_eq!(metrics.high_water_bytes, 0);
                assert_eq!(metrics.blocked_sends, (index + 1 - SLOT_LIMIT) as u64);

                let message = receiver.recv().await.unwrap().unwrap();
                assert_message(message, index - SLOT_LIMIT);
                assert!(matches!(
                    futures::poll!(blocked.as_mut()),
                    Poll::Ready(Ok(()))
                ));
                assert_eq!(receiver.metrics().queue_depth, SLOT_LIMIT);
            }

            for index in MESSAGE_COUNT - SLOT_LIMIT..MESSAGE_COUNT {
                let message = receiver.recv().await.unwrap().unwrap();
                assert_message(message, index);
            }
            let metrics = receiver.metrics();
            assert_eq!(metrics.queue_depth, 0);
            assert_eq!(metrics.charged_rows, 0);
            assert_eq!(metrics.charged_bytes, 0);
            assert_eq!(metrics.high_water_depth, SLOT_LIMIT);
            assert_eq!(metrics.blocked_sends, (MESSAGE_COUNT - SLOT_LIMIT) as u64);
        }
    }

    #[test]
    fn handle_debug_shows_the_edge_identity_without_payload() {
        let (sender, receiver) = edge_channel(
            "source.out->node.in",
            EdgeBudget {
                max_rows: 4,
                max_bytes: 64,
            },
        )
        .unwrap();
        let sender_debug = format!("{sender:?}");
        let receiver_debug = format!("{receiver:?}");
        assert!(sender_debug.contains("source.out->node.in"));
        assert!(receiver_debug.contains("source.out->node.in"));
        assert_eq!(sender.edge(), "source.out->node.in");
        assert_eq!(receiver.edge(), "source.out->node.in");
    }

    #[test]
    fn control_messages_cost_one_message_and_zero_rows_and_bytes() {
        for message in [
            StreamMessage::watermark(EventTime::from_micros(1)),
            StreamMessage::barrier(Epoch::INITIAL),
            StreamMessage::idle(),
            StreamMessage::end_of_input(),
        ] {
            let cost = EnvelopeCost::of_message(&message).unwrap();
            assert_eq!(cost.messages(), 1);
            assert_eq!(cost.rows(), 0);
            assert_eq!(cost.bytes(), 0);
        }
    }

    #[tokio::test]
    async fn runtime_metrics_linearize_at_queue_commit_and_dequeue_release() {
        let recorder = MetricsRecorder::new(
            [("edge".into(), EdgeBudget::new(4, 64).unwrap())],
            [],
            [],
            [],
        );
        let (mut sender, mut receiver) = edge_channel_with_metrics(
            "edge",
            EdgeBudget {
                max_rows: 4,
                max_bytes: 64,
            },
            &recorder,
        )
        .unwrap();

        sender.send(data_message(&[1, 2])).await.unwrap();
        let enqueued = recorder.snapshot().edges.remove("edge").unwrap();
        assert_eq!(
            (
                enqueued.input_batches,
                enqueued.input_rows,
                enqueued.input_bytes,
                enqueued.output_batches,
            ),
            (1, 2, 16, 0)
        );
        assert_eq!(
            (
                enqueued.channel.queue_depth,
                enqueued.channel.charged_rows,
                enqueued.channel.high_water_rows,
            ),
            (1, 2, 2)
        );

        receiver.recv().await.unwrap().unwrap();
        let dequeued = recorder.snapshot().edges.remove("edge").unwrap();
        assert_eq!(
            (
                dequeued.output_batches,
                dequeued.output_rows,
                dequeued.output_bytes,
            ),
            (1, 2, 16)
        );
        assert_eq!(
            (
                dequeued.channel.queue_depth,
                dequeued.channel.charged_rows,
                dequeued.channel.charged_bytes,
            ),
            (0, 0, 0)
        );
    }

    #[tokio::test]
    async fn receiver_drop_surfaces_a_metrics_release_invariant_violation() {
        let recorder = MetricsRecorder::new(
            [("edge".into(), EdgeBudget::new(1, 8).unwrap())],
            [],
            [],
            [],
        );
        let (mut sender, receiver) = edge_channel_with_metrics(
            "edge",
            EdgeBudget {
                max_rows: 1,
                max_bytes: 8,
            },
            &recorder,
        )
        .unwrap();
        let message = data_message(&[1]);
        let cost = EnvelopeCost::of_message(&message).unwrap();
        sender.send(message).await.unwrap();

        recorder.edge("edge").unwrap().record_drop(cost);
        drop(receiver);

        let edge = &recorder.snapshot().edges["edge"];
        assert_eq!(edge.channel.queue_depth, 0);
        assert_eq!(edge.channel.charged_rows, 0);
        assert_eq!(edge.channel.charged_bytes, 0);
        assert!(edge.drop_invariant_violated);
    }
    #[tokio::test]
    async fn test_wait_counter_overflow_rejects_before_enqueue_and_releases_input() {
        let (mut sender, mut receiver) =
            edge_channel("overflow", EdgeBudget::new(1, 8).unwrap()).unwrap();
        sender.send(data_message(&[1])).await.unwrap();
        sender.shared.set_blocked_duration_for_test(Duration::MAX);
        let message = data_message(&[2]);
        let reference = Arc::downgrade(
            message
                .as_data()
                .unwrap()
                .table_payload()
                .unwrap()
                .batches()[0]
                .column(0),
        );
        let mut waiting = Box::pin(sender.send(message));
        assert!(futures::poll!(waiting.as_mut()).is_pending());
        receiver.recv().await.unwrap().unwrap();
        let error = waiting.await.unwrap_err();
        assert!(error.to_string().contains("blocked_duration"));
        assert_eq!(receiver.metrics().queue_depth, 0);
        assert_eq!(receiver.metrics().charged_bytes, 0);
        assert!(reference.upgrade().is_none());
    }

    #[tokio::test]
    async fn try_send_full_preserves_s10_wait_metrics_and_async_wakeup_never_loses_messages() {
        let (mut sender, mut receiver) =
            edge_channel("fastpath", EdgeBudget::new(2, 1024).unwrap()).unwrap();
        let cost = EnvelopeCost::new(1, 0, 0);
        assert!(matches!(
            sender
                .try_send_with_cost(StreamMessage::idle(), cost)
                .unwrap(),
            TrySendOutcome::Sent
        ));
        assert!(matches!(
            sender
                .try_send_with_cost(StreamMessage::idle(), cost)
                .unwrap(),
            TrySendOutcome::Sent
        ));
        let returned = sender
            .try_send_with_cost(StreamMessage::idle(), cost)
            .unwrap();
        assert!(matches!(returned, TrySendOutcome::Full(_)));
        assert_eq!(receiver.metrics().blocked_sends, 0);
        assert_eq!(receiver.metrics().blocked_duration, Duration::ZERO);

        assert!(matches!(
            receiver.try_recv_nonblocking().unwrap(),
            TryRecvOutcome::Message(_)
        ));
        assert!(matches!(
            receiver.try_recv_nonblocking().unwrap(),
            TryRecvOutcome::Message(_)
        ));
        assert!(matches!(
            receiver.try_recv_nonblocking().unwrap(),
            TryRecvOutcome::Empty
        ));

        // Stress concurrent async send/recv across tight capacity to confirm no lost wakeups.
        let producer = tokio::spawn(async move {
            for index in 0..200_i64 {
                sender
                    .send(StreamMessage::watermark(EventTime::from_micros(index)))
                    .await
                    .unwrap();
            }
        });
        for expected in 0..200_i64 {
            let message = receiver.recv().await.unwrap().unwrap();
            assert_eq!(
                message.as_watermark(),
                Some(EventTime::from_micros(expected))
            );
        }
        producer.await.unwrap();
        assert!(receiver.recv().await.unwrap().is_none());
    }
}
