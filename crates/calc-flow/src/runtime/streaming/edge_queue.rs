use std::{collections::VecDeque, time::Duration};

use parking_lot::Mutex;

use super::{
    ChannelMetrics, EnvelopeCost, StreamMessage,
    metrics::{EdgeMetricsHandle, EdgeTraffic, MetricsRecorder, MetricsTimer},
};
use crate::{CalcFlowError, EdgeBudget, Result};

struct QueuedMessage {
    message: StreamMessage,
    // Each entry is one envelope. Preserve its original charge even for
    // external payloads whose reported size might change after enqueue.
    rows: usize,
    bytes: usize,
}

#[derive(Default)]
struct WaiterFlags {
    producer: bool,
    consumer: bool,
}

#[derive(Default)]
struct ChannelState {
    queue: VecDeque<QueuedMessage>,
    charged: EnvelopeCost,
    receiver_closed: bool,
    sender_closed: bool,
    waiters: WaiterFlags,
    high_water: EnvelopeCost,
    blocked_sends: u64,
    blocked_duration: Duration,
}

pub(super) struct EdgeQueueCore {
    pub(super) edge: String,
    pub(super) budget: EdgeBudget,
    metrics: EdgeMetricsHandle,
    state: Mutex<ChannelState>,
}

pub(super) struct EnqueueOutcome {
    pub(super) admitted: bool,
    pub(super) wake_consumer: bool,
}

pub(super) enum DequeueOutcome {
    Message {
        message: StreamMessage,
        wake_producer: bool,
    },
    Empty,
    Closed,
}

impl ChannelState {
    fn metrics(&self) -> ChannelMetrics {
        ChannelMetrics {
            queue_depth: self.charged.messages(),
            charged_rows: self.charged.rows(),
            charged_bytes: self.charged.bytes(),
            high_water_depth: self.high_water.messages(),
            high_water_rows: self.high_water.rows(),
            high_water_bytes: self.high_water.bytes(),
            blocked_sends: self.blocked_sends,
            blocked_duration: self.blocked_duration,
        }
    }
}

fn admitted_charge(
    charged: EnvelopeCost,
    cost: EnvelopeCost,
    budget: EdgeBudget,
) -> Option<EnvelopeCost> {
    debug_assert_eq!(cost.messages(), 1);
    let messages = charged.messages().checked_add(cost.messages())?;
    let rows = charged.rows().checked_add(cost.rows())?;
    let bytes = charged.bytes().checked_add(cost.bytes())?;
    (messages <= budget.max_rows && rows <= budget.max_rows && bytes <= budget.max_bytes)
        .then_some(EnvelopeCost::new(messages, rows, bytes))
}

impl EdgeQueueCore {
    #[cfg(test)]
    pub(super) fn message_cost(&self, message: &StreamMessage) -> Result<EnvelopeCost> {
        let cost = EnvelopeCost::of_message(message)?;
        self.validate_cost(&cost)?;
        Ok(cost)
    }

    pub(super) fn validate_cost(&self, cost: &EnvelopeCost) -> Result<()> {
        self.reject_oversize(cost)
    }

    fn prepare_enqueue(
        &self,
        state: &mut ChannelState,
        message: &StreamMessage,
        cost: EnvelopeCost,
        next: EnvelopeCost,
        blocked_since: Option<tokio::time::Instant>,
        metrics_blocked_since: Option<&MetricsTimer>,
    ) -> Result<()> {
        let blocked_elapsed = blocked_since.map(|started| started.elapsed());
        let blocked_duration = state
            .blocked_duration
            .checked_add(blocked_elapsed.unwrap_or_default())
            .ok_or_else(|| CalcFlowError::InvalidArgument {
                field: format!("runtime.metrics.{}.blocked_duration", self.edge),
                message: "counter overflow".into(),
            })?;
        let metrics_blocked_elapsed = metrics_blocked_since
            .map(|timer| timer.elapsed(&self.edge, "blocked_duration"))
            .transpose()?;
        if self.metrics.is_recording() {
            self.metrics.record_enqueue(
                EdgeTraffic::of_message(message, cost)?,
                metrics_blocked_elapsed,
            )?;
        }
        state.charged = next;
        state.high_water = state.high_water.max_components(&state.charged);
        state.blocked_duration = blocked_duration;
        Ok(())
    }

    fn begin_wait(
        &self,
        state: &mut ChannelState,
        blocked_since: &mut Option<tokio::time::Instant>,
        metrics_blocked_since: &mut Option<MetricsTimer>,
    ) -> Result<()> {
        if blocked_since.is_none() {
            let next_blocked = state.blocked_sends.checked_add(1).ok_or_else(|| {
                CalcFlowError::InvalidArgument {
                    field: format!("runtime.metrics.{}.blocked_sends", self.edge),
                    message: "counter overflow".into(),
                }
            })?;
            self.metrics.record_blocked()?;
            state.blocked_sends = next_blocked;
            *blocked_since = Some(tokio::time::Instant::now());
            *metrics_blocked_since = Some(self.metrics.timer());
        }
        Ok(())
    }

    fn reject_oversize(&self, cost: &EnvelopeCost) -> Result<()> {
        reject_oversize(&self.edge, self.budget, cost)
    }
}

/// Rejects one envelope whose rows or bytes alone exceed the edge budget.
pub(super) fn reject_oversize(edge: &str, budget: EdgeBudget, cost: &EnvelopeCost) -> Result<()> {
    if cost.rows() > budget.max_rows || cost.bytes() > budget.max_bytes {
        return Err(CalcFlowError::EdgeBudgetExceeded {
            edge: edge.into(),
            rows: cost.rows(),
            bytes: cost.bytes(),
            max_rows: budget.max_rows,
            max_bytes: budget.max_bytes,
        });
    }
    Ok(())
}

impl EdgeQueueCore {
    pub(super) fn new(edge: String, budget: EdgeBudget, metrics: &MetricsRecorder) -> Result<Self> {
        if edge.is_empty() {
            return Err(CalcFlowError::InvalidArgument {
                field: "edge".into(),
                message: "must not be empty".into(),
            });
        }
        EdgeBudget::new(budget.max_rows, budget.max_bytes)?;
        let metrics = metrics.edge(&edge)?;
        Ok(Self {
            edge,
            budget,
            metrics,
            state: Mutex::new(ChannelState::default()),
        })
    }

    fn handle_full_queue(
        &self,
        state: &mut ChannelState,
        blocked_since: &mut Option<tokio::time::Instant>,
        metrics_blocked_since: &mut Option<MetricsTimer>,
        arm_wait: bool,
        record_wait: bool,
    ) -> Result<EnqueueOutcome> {
        if record_wait {
            self.begin_wait(state, blocked_since, metrics_blocked_since)?;
        }
        if arm_wait {
            state.waiters.producer = true;
        }
        Ok(EnqueueOutcome {
            admitted: false,
            wake_consumer: false,
        })
    }

    fn dequeue_front(&self, state: &mut ChannelState) -> Result<DequeueOutcome> {
        let entry = state.queue.front().expect("non-empty queue owns its front");
        let cost = EnvelopeCost::new(1, entry.rows, entry.bytes);
        if self.metrics.is_recording() {
            self.metrics
                .record_dequeue(EdgeTraffic::of_message(&entry.message, cost)?)?;
        }
        let charged = state.charged.checked_sub(&cost)?;
        let QueuedMessage { message, .. } = state
            .queue
            .pop_front()
            .expect("locked queue still owns its front");
        state.charged = charged;
        state.waiters.consumer = false;
        let wake_producer = std::mem::take(&mut state.waiters.producer);
        Ok(DequeueOutcome::Message {
            message,
            wake_producer,
        })
    }

    pub(super) fn try_enqueue_inner(
        &self,
        message: &mut Option<StreamMessage>,
        cost: EnvelopeCost,
        blocked_since: &mut Option<tokio::time::Instant>,
        metrics_blocked_since: &mut Option<MetricsTimer>,
        arm_wait: bool,
        record_wait: bool,
    ) -> Result<EnqueueOutcome> {
        let mut state = self.state.lock();
        if state.receiver_closed {
            return Err(CalcFlowError::EdgeClosed {
                edge: self.edge.clone(),
            });
        }
        let Some(next) = admitted_charge(state.charged, cost, self.budget) else {
            return self.handle_full_queue(
                &mut state,
                blocked_since,
                metrics_blocked_since,
                arm_wait,
                record_wait,
            );
        };
        self.prepare_enqueue(
            &mut state,
            message.as_ref().expect("pending send owns its message"),
            cost,
            next,
            *blocked_since,
            metrics_blocked_since.as_ref(),
        )?;
        state.waiters.producer = false;
        let wake_consumer = std::mem::take(&mut state.waiters.consumer);
        state.queue.push_back(QueuedMessage {
            message: message
                .take()
                .expect("accepted send transfers its message once"),
            rows: cost.rows(),
            bytes: cost.bytes(),
        });
        Ok(EnqueueOutcome {
            admitted: true,
            wake_consumer,
        })
    }

    pub(super) fn try_dequeue_inner(&self, arm_wait: bool) -> Result<DequeueOutcome> {
        let mut state = self.state.lock();
        if !state.queue.is_empty() {
            return self.dequeue_front(&mut state);
        }
        if state.receiver_closed || state.sender_closed {
            state.waiters.consumer = false;
            return Ok(DequeueOutcome::Closed);
        }
        if arm_wait {
            state.waiters.consumer = true;
        }
        Ok(DequeueOutcome::Empty)
    }

    #[cfg(test)]
    pub(super) fn set_blocked_duration_for_test(&self, duration: Duration) {
        self.state.lock().blocked_duration = duration;
    }

    pub(super) fn metrics(&self) -> ChannelMetrics {
        self.state.lock().metrics()
    }

    pub(super) fn close_receiver(&self) {
        let mut state = self.state.lock();
        state.receiver_closed = true;
        state.waiters.producer = false;
    }

    pub(super) fn drop_receiver(&self) {
        let mut state = self.state.lock();
        state.receiver_closed = true;
        state.waiters.producer = false;
        self.metrics.record_drop(state.charged);
        let backlog = std::mem::take(&mut state.queue);
        state.charged = EnvelopeCost::ZERO;
        drop(state);
        // The sender can outlive the receiver. Free both the slots and their
        // payloads without holding the queue lock during external drops.
        drop(backlog);
    }

    pub(super) fn close_sender(&self) {
        let mut state = self.state.lock();
        state.sender_closed = true;
        state.waiters.consumer = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn backlog() -> EdgeQueueCore {
        let queue = EdgeQueueCore::new(
            "backlog".into(),
            EdgeBudget::new(4096, 4096).unwrap(),
            &MetricsRecorder::default(),
        )
        .unwrap();
        for _ in 0..4096 {
            let mut message = Some(StreamMessage::idle());
            let cost = queue.message_cost(message.as_ref().unwrap()).unwrap();
            assert!(
                queue
                    .try_enqueue_inner(&mut message, cost, &mut None, &mut None, false, false)
                    .unwrap()
                    .admitted
            );
        }
        queue
    }

    #[test]
    fn backlog_stores_only_variable_charge_components() {
        let queue = backlog();
        let state = queue.state.lock();
        let entry = state.queue.front().unwrap();
        assert!(size_of_val(entry) <= size_of::<StreamMessage>() + 2 * size_of::<usize>());
    }

    #[test]
    fn dropping_receiver_frees_backlog_storage_with_sender_alive() {
        let queue = backlog();
        queue.close_receiver();
        assert_eq!(queue.metrics().queue_depth, 4096);
        assert!(matches!(
            queue.try_dequeue_inner(false).unwrap(),
            DequeueOutcome::Message { .. }
        ));
        queue.drop_receiver();
        assert_eq!(queue.state.lock().queue.capacity(), 0);
        assert_eq!(queue.metrics().queue_depth, 0);
        assert_eq!(queue.metrics().high_water_depth, 4096);
    }

    #[test]
    fn nonblocking_full_enqueue_preserves_wait_metrics_and_waiter_flags() {
        let queue = EdgeQueueCore::new(
            "unit".into(),
            EdgeBudget::new(1, 1024).unwrap(),
            &MetricsRecorder::default(),
        )
        .unwrap();
        assert!(matches!(
            queue.try_dequeue_inner(false).unwrap(),
            DequeueOutcome::Empty
        ));
        assert!(!queue.state.lock().waiters.consumer);
        assert!(matches!(
            queue.try_dequeue_inner(true).unwrap(),
            DequeueOutcome::Empty
        ));
        assert!(queue.state.lock().waiters.consumer);

        let mut first = Some(StreamMessage::idle());
        let cost = queue.message_cost(first.as_ref().unwrap()).unwrap();
        let outcome = queue
            .try_enqueue_inner(&mut first, cost, &mut None, &mut None, false, false)
            .unwrap();
        assert!(outcome.admitted);
        assert!(outcome.wake_consumer);
        assert!(!queue.state.lock().waiters.consumer);

        let mut second = Some(StreamMessage::idle());
        let full = queue
            .try_enqueue_inner(&mut second, cost, &mut None, &mut None, false, false)
            .unwrap();
        assert!(!full.admitted);
        assert!(!full.wake_consumer);
        assert!(second.is_some());
        assert_eq!(queue.metrics().blocked_sends, 0);
        assert!(!queue.state.lock().waiters.producer);

        let armed = queue
            .try_enqueue_inner(&mut second, cost, &mut None, &mut None, true, true)
            .unwrap();
        assert!(!armed.admitted);
        assert_eq!(queue.metrics().blocked_sends, 1);
        assert!(queue.state.lock().waiters.producer);

        assert!(matches!(
            queue.try_dequeue_inner(false).unwrap(),
            DequeueOutcome::Message {
                wake_producer: true,
                ..
            }
        ));
        assert!(!queue.state.lock().waiters.producer);
    }
}
