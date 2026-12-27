use std::{
    collections::VecDeque,
    future::poll_fn,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    task::Poll,
};

use futures::task::AtomicWaker;
use parking_lot::Mutex;

use super::{
    ChannelMetrics, EdgeReceiver, EdgeSender, EnvelopeCost, StreamMessage,
    edge_queue::{Dequeue, EdgeQueueCore, reject_oversize},
    metrics::{EdgeMetricsHandle, EdgeTraffic, MetricsRecorder},
};
use crate::{
    CalcFlowError, EdgeBudget, Result,
    operator::rolling_metrics::{RollingMetricsRecorder, RollingStage},
};

struct Shared {
    core: EdgeQueueCore,
    producer: AtomicWaker,
    consumer: AtomicWaker,
}

pub(crate) struct LocalEdgeOwner(Arc<Shared>);
pub(crate) struct LocalEdgeSender(Arc<Shared>);
pub(crate) struct LocalEdgeReceiver(Arc<Shared>);

pub(super) fn local_edge(
    edge: String,
    budget: EdgeBudget,
    metrics: &MetricsRecorder,
) -> Result<(LocalEdgeSender, LocalEdgeReceiver, LocalEdgeOwner)> {
    let shared = Arc::new(Shared {
        core: EdgeQueueCore::new(edge, budget, metrics)?,
        producer: AtomicWaker::new(),
        consumer: AtomicWaker::new(),
    });
    Ok((
        LocalEdgeSender(Arc::clone(&shared)),
        LocalEdgeReceiver(Arc::clone(&shared)),
        LocalEdgeOwner(shared),
    ))
}

impl LocalEdgeSender {
    async fn send_observed_with_cost(
        &mut self,
        message: StreamMessage,
        cost: EnvelopeCost,
        observation: Option<&RollingMetricsRecorder>,
    ) -> Result<()> {
        self.0.core.validate_cost(&cost)?;
        let mut message = Some(message);
        let mut blocked_since = None;
        let mut metrics_blocked_since = None;
        let mut wait = None;
        poll_fn(|context| {
            self.0.producer.register(context.waker());
            match self.0.core.try_enqueue(
                &mut message,
                cost,
                &mut blocked_since,
                &mut metrics_blocked_since,
            ) {
                Ok(true) => {
                    self.0.consumer.wake();
                    Poll::Ready(Ok(()))
                }
                Ok(false) => {
                    if wait.is_none() {
                        wait = observation.map(|recorder| recorder.stage(RollingStage::SendWait));
                    }
                    Poll::Pending
                }
                Err(error) => Poll::Ready(Err(error)),
            }
        })
        .await
    }
}

impl LocalEdgeReceiver {
    async fn recv(&mut self) -> Result<Option<StreamMessage>> {
        poll_fn(|context| {
            self.0.consumer.register(context.waker());
            match self.0.core.try_dequeue() {
                Ok(Dequeue::Message(message)) => {
                    self.0.producer.wake();
                    Poll::Ready(Ok(Some(message)))
                }
                Ok(Dequeue::Closed) => Poll::Ready(Ok(None)),
                Ok(Dequeue::Empty) => Poll::Pending,
                Err(error) => Poll::Ready(Err(error)),
            }
        })
        .await
    }
}

impl Drop for LocalEdgeReceiver {
    fn drop(&mut self) {
        self.0.core.drop_receiver();
        self.0.producer.wake();
    }
}

impl Drop for LocalEdgeSender {
    fn drop(&mut self) {
        self.0.core.close_sender();
        self.0.consumer.wake();
    }
}

impl Drop for LocalEdgeOwner {
    fn drop(&mut self) {
        self.0.core.drop_receiver();
        self.0.core.close_sender();
        self.0.producer.wake();
        self.0.consumer.wake();
        drop(self.0.producer.take());
        drop(self.0.consumer.take());
    }
}

/// One caller-drained FIFO between `StreamSession` operators. It has no
/// capacity backpressure: a session call empties every queue before it returns.
struct SessionQueue {
    edge: String,
    budget: EdgeBudget,
    producer: AtomicUsize,
    queue: Mutex<VecDeque<SessionEnvelope>>,
}

pub(crate) struct SessionEnvelope {
    pub(crate) producer: Option<usize>,
    pub(crate) message: StreamMessage,
}

pub(crate) struct SessionEdgeSender {
    queue: Arc<SessionQueue>,
}
pub(crate) struct SessionEdgeReceiver(Arc<SessionQueue>);

pub(super) fn session_edge(
    edge: String,
    budget: EdgeBudget,
) -> Result<(SessionEdgeSender, SessionEdgeReceiver)> {
    if edge.is_empty() {
        return Err(CalcFlowError::InvalidArgument {
            field: "edge".into(),
            message: "must not be empty".into(),
        });
    }
    EdgeBudget::new(budget.max_rows, budget.max_bytes)?;
    let shared = Arc::new(SessionQueue {
        edge,
        budget,
        producer: AtomicUsize::new(usize::MAX),
        queue: Mutex::new(VecDeque::new()),
    });
    Ok((
        SessionEdgeSender {
            queue: Arc::clone(&shared),
        },
        SessionEdgeReceiver(shared),
    ))
}

impl SessionEdgeSender {
    fn set_producer(&self, producer: usize) {
        self.queue.producer.store(producer, Ordering::Relaxed);
    }

    /// Applies the runtime edges' oversize rule to an already computed cost.
    pub(super) fn check_cost(&self, cost: &EnvelopeCost) -> Result<()> {
        reject_oversize(&self.queue.edge, self.queue.budget, cost)
    }

    /// Appends a message whose envelope the caller already admitted.
    pub(super) fn enqueue(&self, message: StreamMessage) {
        let producer = match self.queue.producer.load(Ordering::Relaxed) {
            usize::MAX => None,
            producer => Some(producer),
        };
        self.queue
            .queue
            .lock()
            .push_back(SessionEnvelope { producer, message });
    }
}

impl SessionEdgeReceiver {
    pub(super) fn try_recv_envelope(&self) -> Option<SessionEnvelope> {
        self.0.queue.lock().pop_front()
    }

    pub(super) fn try_recv(&self) -> Option<StreamMessage> {
        self.try_recv_envelope().map(|envelope| envelope.message)
    }
}

pub(crate) struct DirectEdgeSender {
    edge: String,
    budget: EdgeBudget,
    metrics: EdgeMetricsHandle,
    pending: Option<(StreamMessage, EnvelopeCost)>,
    trailing_control: Option<(StreamMessage, EnvelopeCost)>,
}

pub(super) fn direct_expression_edge(
    edge: String,
    budget: EdgeBudget,
    metrics: &MetricsRecorder,
) -> Result<(OperatorEdgeSender, OperatorEdgeReceiver)> {
    EdgeBudget::new(budget.max_rows, budget.max_bytes)?;
    let metrics = metrics.edge(&edge)?;
    Ok((
        OperatorEdgeSender::Direct(Box::new(DirectEdgeSender {
            edge: edge.clone(),
            budget,
            metrics,
            pending: None,
            trailing_control: None,
        })),
        OperatorEdgeReceiver::Direct(edge.into_boxed_str()),
    ))
}

impl DirectEdgeSender {
    pub(super) fn handoff(&mut self, message: StreamMessage, cost: EnvelopeCost) -> Result<()> {
        let slot = if self.pending.is_none() {
            &mut self.pending
        } else if self.can_follow_frontier(&message) {
            &mut self.trailing_control
        } else {
            return Err(CalcFlowError::Internal {
                message: format!("direct edge {:?} already holds an emission", self.edge),
            });
        };
        reject_oversize(&self.edge, self.budget, &cost)?;
        self.metrics
            .record_enqueue(EdgeTraffic::of_message(&message, cost)?, None)?;
        *slot = Some((message, cost));
        Ok(())
    }

    fn can_follow_frontier(&self, message: &StreamMessage) -> bool {
        // A restored frontier can precede Idle or EOF in the same handoff.
        self.pending
            .as_ref()
            .is_some_and(|(first, _)| first.as_watermark().is_some())
            && self.trailing_control.is_none()
            && (message.is_idle() || message.is_end_of_input())
    }

    pub(super) fn take(&mut self) -> Result<Option<(StreamMessage, EnvelopeCost)>> {
        let Some((message, cost)) = &self.pending else {
            return Ok(None);
        };
        self.metrics
            .record_dequeue(EdgeTraffic::of_message(message, *cost)?)?;
        Ok(std::mem::replace(
            &mut self.pending,
            self.trailing_control.take(),
        ))
    }
}

impl Drop for DirectEdgeSender {
    fn drop(&mut self) {
        for (_, cost) in self.pending.iter().chain(self.trailing_control.iter()) {
            self.metrics.record_drop(*cost);
        }
    }
}

pub(crate) enum OperatorEdgeSender {
    Physical(EdgeSender),
    Local(LocalEdgeSender),
    Session(SessionEdgeSender),
    // The lane owns its handoff slots without growing ordinary edge handles.
    Direct(Box<DirectEdgeSender>),
}

pub(crate) enum OperatorEdgeReceiver {
    Physical(EdgeReceiver),
    Local(LocalEdgeReceiver),
    Session(SessionEdgeReceiver),
    Direct(Box<str>),
}

impl From<EdgeSender> for OperatorEdgeSender {
    fn from(sender: EdgeSender) -> Self {
        Self::Physical(sender)
    }
}

impl From<EdgeReceiver> for OperatorEdgeReceiver {
    fn from(receiver: EdgeReceiver) -> Self {
        Self::Physical(receiver)
    }
}

impl OperatorEdgeSender {
    pub(crate) fn edge(&self) -> &str {
        match self {
            Self::Physical(sender) => sender.edge(),
            Self::Local(sender) => &sender.0.core.edge,
            Self::Session(sender) => &sender.queue.edge,
            Self::Direct(sender) => &sender.edge,
        }
    }

    pub(crate) fn budget(&self) -> EdgeBudget {
        match self {
            Self::Physical(sender) => sender.budget(),
            Self::Local(sender) => sender.0.core.budget,
            Self::Session(sender) => sender.queue.budget,
            Self::Direct(sender) => sender.budget,
        }
    }

    #[cfg(test)]
    pub(crate) fn metrics(&self) -> ChannelMetrics {
        match self {
            Self::Physical(sender) => sender.metrics(),
            Self::Local(sender) => sender.0.core.metrics(),
            Self::Session(sender) => ChannelMetrics {
                queue_depth: sender.queue.queue.lock().len(),
                ..ChannelMetrics::default()
            },
            Self::Direct(_) => ChannelMetrics::default(),
        }
    }

    pub(crate) fn validate_cost(&self, cost: &EnvelopeCost) -> Result<()> {
        reject_oversize(self.edge(), self.budget(), cost)
    }

    pub(crate) fn set_session_producer(&self, producer: usize) {
        if let Self::Session(sender) = self {
            sender.set_producer(producer);
        }
    }

    pub(crate) fn send_session(
        &mut self,
        message: StreamMessage,
        cost: &EnvelopeCost,
    ) -> Result<()> {
        let Self::Session(sender) = self else {
            return Err(CalcFlowError::Internal {
                message: format!("edge {:?} is not a session edge", self.edge()),
            });
        };
        sender.check_cost(cost)?;
        sender.enqueue(message);
        Ok(())
    }

    pub(crate) async fn send(&mut self, message: StreamMessage) -> Result<()> {
        self.send_observed(message, None).await
    }

    pub(crate) async fn send_observed(
        &mut self,
        message: StreamMessage,
        observation: Option<&RollingMetricsRecorder>,
    ) -> Result<()> {
        let cost = EnvelopeCost::of_message(&message)?;
        self.send_observed_with_cost(message, cost, observation)
            .await
    }

    pub(crate) async fn send_observed_with_cost(
        &mut self,
        message: StreamMessage,
        cost: EnvelopeCost,
        observation: Option<&RollingMetricsRecorder>,
    ) -> Result<()> {
        match self {
            Self::Physical(sender) => {
                sender
                    .send_observed_with_cost(message, cost, observation)
                    .await
            }
            Self::Local(sender) => {
                sender
                    .send_observed_with_cost(message, cost, observation)
                    .await
            }
            Self::Session(sender) => {
                sender.check_cost(&cost)?;
                sender.enqueue(message);
                Ok(())
            }
            Self::Direct(sender) => sender.handoff(message, cost),
        }
    }

    pub(crate) fn into_physical(self) -> Result<EdgeSender> {
        let edge = self.edge().to_owned();
        match self {
            Self::Physical(sender) => Ok(sender),
            Self::Local(_) => Err(CalcFlowError::Internal {
                message: format!("local edge {edge:?} cannot be a source boundary"),
            }),
            Self::Session(_) => Err(CalcFlowError::Internal {
                message: format!("session edge {edge:?} cannot be a runtime source boundary"),
            }),
            Self::Direct(_) => Err(CalcFlowError::Internal {
                message: format!("direct edge {edge:?} cannot be a runtime source boundary"),
            }),
        }
    }

    pub(crate) fn into_session(self) -> Result<SessionEdgeSender> {
        match self {
            Self::Session(sender) => Ok(sender),
            other => Err(CalcFlowError::Internal {
                message: format!("edge {:?} is not a session edge", other.edge()),
            }),
        }
    }
}

impl OperatorEdgeReceiver {
    pub(crate) fn edge(&self) -> &str {
        match self {
            Self::Physical(receiver) => receiver.edge(),
            Self::Local(receiver) => &receiver.0.core.edge,
            Self::Session(receiver) => &receiver.0.edge,
            Self::Direct(edge) => edge,
        }
    }

    pub(crate) fn budget(&self) -> Option<EdgeBudget> {
        match self {
            Self::Physical(receiver) => Some(receiver.budget()),
            Self::Local(receiver) => Some(receiver.0.core.budget),
            Self::Session(receiver) => Some(receiver.0.budget),
            Self::Direct(_) => None,
        }
    }

    pub(crate) fn metrics(&self) -> ChannelMetrics {
        match self {
            Self::Physical(receiver) => receiver.metrics(),
            Self::Local(receiver) => receiver.0.core.metrics(),
            Self::Session(receiver) => ChannelMetrics {
                queue_depth: receiver.0.queue.lock().len(),
                ..ChannelMetrics::default()
            },
            Self::Direct(_) => ChannelMetrics::default(),
        }
    }

    /// A session edge never suspends: it yields its front message or `None`.
    pub(crate) async fn recv(&mut self) -> Result<Option<StreamMessage>> {
        match self {
            Self::Physical(receiver) => receiver.recv().await,
            Self::Local(receiver) => receiver.recv().await,
            Self::Session(receiver) => Ok(receiver.try_recv()),
            Self::Direct(edge) => Err(CalcFlowError::Internal {
                message: format!("direct edge {edge:?} requires an owner-local handoff"),
            }),
        }
    }

    /// Synchronously takes the front message of a session edge.
    pub(crate) fn try_recv(&mut self) -> Result<Option<StreamMessage>> {
        match self {
            Self::Session(receiver) => Ok(receiver.try_recv()),
            Self::Physical(_) | Self::Local(_) | Self::Direct(_) => Err(CalcFlowError::Internal {
                message: format!("edge {:?} is not a session edge", self.edge()),
            }),
        }
    }

    pub(crate) fn try_recv_envelope(&mut self) -> Result<Option<SessionEnvelope>> {
        match self {
            Self::Session(receiver) => Ok(receiver.try_recv_envelope()),
            Self::Physical(_) | Self::Local(_) | Self::Direct(_) => Err(CalcFlowError::Internal {
                message: format!("edge {:?} is not a session edge", self.edge()),
            }),
        }
    }

    pub(crate) fn close(&mut self) {
        match self {
            Self::Physical(receiver) => receiver.close(),
            Self::Local(receiver) => {
                receiver.0.core.close_receiver();
                receiver.0.producer.wake();
            }
            Self::Session(receiver) => receiver.0.queue.lock().clear(),
            Self::Direct(_) => {}
        }
    }

    pub(crate) fn into_physical(mut self) -> Result<EdgeReceiver> {
        let edge = self.edge().to_owned();
        if matches!(self, Self::Local(_)) {
            self.close();
        }
        match self {
            Self::Physical(receiver) => Ok(receiver),
            Self::Local(_) => Err(CalcFlowError::Internal {
                message: format!("local edge {edge:?} cannot be a sink boundary"),
            }),
            Self::Session(_) => Err(CalcFlowError::Internal {
                message: format!("session edge {edge:?} cannot be a runtime sink boundary"),
            }),
            Self::Direct(_) => Err(CalcFlowError::Internal {
                message: format!("direct edge {edge:?} cannot be a runtime sink boundary"),
            }),
        }
    }
}

impl std::fmt::Debug for OperatorEdgeReceiver {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OperatorEdgeReceiver")
            .field("edge", &self.edge())
            .field("queue", &self.metrics())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::{array::Int64Array, record_batch::RecordBatch};

    use super::*;

    #[test]
    fn test_direct_pending_handoff_accounts_only_acceptance_and_releases_on_drop() {
        let budget = EdgeBudget::new(2, 64).unwrap();
        let metrics = MetricsRecorder::new([("interior".into(), budget)], [], [], []);
        let (OperatorEdgeSender::Direct(mut sender), _) =
            direct_expression_edge("interior".into(), budget, &metrics).unwrap()
        else {
            panic!("expected a direct edge");
        };
        let record = RecordBatch::try_from_iter([(
            "value",
            Arc::new(Int64Array::from(vec![1_i64, 2])) as _,
        )])
        .unwrap();
        let message = StreamMessage::data(
            crate::Batch::table(vec![record], crate::BatchMetadata::default()).unwrap(),
        );
        let cost = EnvelopeCost::of_message(&message).unwrap();

        sender.handoff(message, cost).unwrap();
        let pending = metrics.snapshot().edges.remove("interior").unwrap();
        assert_eq!(
            (
                pending.input_batches,
                pending.input_rows,
                pending.output_batches,
                pending.channel.queue_depth,
                pending.channel.charged_rows,
                pending.channel.charged_bytes,
            ),
            (1, 2, 0, 1, 2, 16)
        );

        drop(sender);
        let abandoned = metrics.snapshot().edges.remove("interior").unwrap();
        assert_eq!(
            (
                abandoned.input_batches,
                abandoned.output_batches,
                abandoned.channel.queue_depth,
                abandoned.channel.charged_rows,
                abandoned.channel.charged_bytes,
            ),
            (1, 0, 0, 0, 0)
        );
        assert!(!abandoned.drop_invariant_violated);
    }
}
