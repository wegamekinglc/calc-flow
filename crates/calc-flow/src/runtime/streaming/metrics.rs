//! Payload-free, deterministic metrics for the crate-private M2 runtime.
//!
//! Recorder methods accept only stable component IDs selected during pure
//! preflight plus numeric costs, sequences, and durations. Batch IDs, cursor
//! payloads, attributes, row values, secrets, and arbitrary labels have no
//! representation in this module.

use std::{
    collections::BTreeMap,
    sync::Arc,
    time::{Duration, Instant},
};

use parking_lot::{Mutex, MutexGuard};

use super::{
    ChannelMetrics, EnvelopeCost, StreamMessage,
    checkpoint::coordinator::CheckpointPhase,
    runner::{ContinuousJobState, FailureOrigin, RuntimeFailure, TerminalCause},
};
use crate::{CalcFlowError, EdgeBudget, Result};

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct JobMetrics {
    pub(crate) terminal_state: Option<ContinuousJobState>,
    pub(crate) terminal_cause: Option<TerminalCause>,
    pub(crate) task_errors: u64,
    pub(crate) reaper_joins: u64,
    pub(crate) reaper_join_errors: u64,
    pub(crate) abandoned_runner_drops: u64,
    pub(crate) metrics_overflowed: bool,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct EdgeRuntimeMetrics {
    pub(crate) message_slot_limit: usize,
    pub(crate) channel: ChannelMetrics,
    pub(crate) input_batches: u64,
    pub(crate) input_rows: u64,
    pub(crate) input_bytes: u64,
    pub(crate) output_batches: u64,
    pub(crate) output_rows: u64,
    pub(crate) output_bytes: u64,
    pub(crate) drop_invariant_violated: bool,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct SourceMetrics {
    pub(crate) poll_count: u64,
    pub(crate) data_batches: u64,
    pub(crate) data_rows: u64,
    pub(crate) data_bytes: u64,
    pub(crate) fully_fanned_out_batches: u64,
    pub(crate) fully_fanned_out_rows: u64,
    pub(crate) fully_fanned_out_bytes: u64,
    pub(crate) latest_sequence: Option<u64>,
    pub(crate) ended: bool,
    pub(crate) errors: u64,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct OperatorMetrics {
    pub(crate) input_batches: u64,
    pub(crate) input_rows: u64,
    pub(crate) input_bytes: u64,
    pub(crate) fully_fanned_out_batches: u64,
    pub(crate) fully_fanned_out_rows: u64,
    pub(crate) fully_fanned_out_bytes: u64,
    pub(crate) processing_duration: Duration,
    pub(crate) watermark_processing_duration: Duration,
    pub(crate) errors: u64,
    pub(crate) late_rows: u64,
    pub(crate) affected_batches: u64,
    pub(crate) max_lateness_micros: Option<u64>,
    pub(crate) null_event_time_rows: u64,
    pub(crate) null_event_time_batches: u64,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct SinkMetrics {
    pub(crate) delivered_batches: u64,
    pub(crate) delivered_rows: u64,
    pub(crate) delivered_bytes: u64,
    pub(crate) write_duration: Duration,
    pub(crate) errors: u64,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct CheckpointMetrics {
    pub(crate) requested: u64,
    pub(crate) completed: u64,
    pub(crate) failed: u64,
    pub(crate) terminal_requested: u64,
    pub(crate) terminal_completed: u64,
    pub(crate) terminal_failed: u64,
    pub(crate) phase_duration: BTreeMap<CheckpointPhase, Duration>,
    pub(crate) total_duration: Duration,
    pub(crate) alignment_duration: Duration,
    pub(crate) state_bytes: u64,
    pub(crate) manifest_bytes: u64,
    pub(crate) restore_duration: Duration,
    pub(crate) sink_commit_retries: u64,
    pub(crate) orphan_segments_removed: u64,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct M2MetricsSnapshot {
    pub(crate) job: JobMetrics,
    pub(crate) edges: BTreeMap<String, EdgeRuntimeMetrics>,
    pub(crate) sources: BTreeMap<String, SourceMetrics>,
    pub(crate) nodes: BTreeMap<String, OperatorMetrics>,
    pub(crate) sinks: BTreeMap<String, SinkMetrics>,
    pub(crate) checkpoints: CheckpointMetrics,
}

pub(crate) trait MetricsClock: Send + Sync {
    fn now(&self) -> Duration;
}

struct MonotonicMetricsClock {
    origin: Instant,
}

impl Default for MonotonicMetricsClock {
    fn default() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl MetricsClock for MonotonicMetricsClock {
    fn now(&self) -> Duration {
        self.origin.elapsed()
    }
}

#[derive(Clone)]
pub(crate) struct MetricsTimer {
    started: Duration,
    clock: Arc<dyn MetricsClock>,
}

impl MetricsTimer {
    pub(super) fn elapsed(&self, component_id: &str, counter: &'static str) -> Result<Duration> {
        self.clock
            .now()
            .checked_sub(self.started)
            .ok_or_else(|| metrics_error(component_id, counter, "clock moved backwards"))
    }
}

#[derive(Default)]
struct SharedMetrics {
    job: JobMetrics,
    checkpoints: CheckpointMetrics,
}

struct MetricsInner {
    shared: Mutex<SharedMetrics>,
    edges: BTreeMap<String, Arc<Mutex<EdgeRuntimeMetrics>>>,
    sources: BTreeMap<String, Arc<Mutex<SourceMetrics>>>,
    operators: BTreeMap<String, Arc<Mutex<OperatorMetrics>>>,
    sinks: BTreeMap<String, Arc<Mutex<SinkMetrics>>>,
    clock: Arc<dyn MetricsClock>,
    strict_ids: bool,
}

fn lock_components<T>(
    components: &BTreeMap<String, Arc<Mutex<T>>>,
) -> Vec<(&str, MutexGuard<'_, T>)> {
    components
        .iter()
        .map(|(id, metrics)| (id.as_str(), metrics.lock()))
        .collect()
}

fn copy_components<T: Clone>(locked: Vec<(&str, MutexGuard<'_, T>)>) -> BTreeMap<String, T> {
    locked
        .into_iter()
        .map(|(id, metrics)| (id.to_owned(), metrics.clone()))
        .collect()
}

#[derive(Clone)]
pub(crate) struct EdgeMetricsHandle {
    edge_id: Arc<str>,
    metrics: Option<Arc<Mutex<EdgeRuntimeMetrics>>>,
    clock: Arc<dyn MetricsClock>,
}

impl EdgeMetricsHandle {
    pub(super) fn is_recording(&self) -> bool {
        self.metrics.is_some()
    }

    pub(super) fn timer(&self) -> MetricsTimer {
        MetricsTimer {
            started: self.clock.now(),
            clock: Arc::clone(&self.clock),
        }
    }

    /// Records one successful enqueue while the channel queue lock is held.
    pub(super) fn record_enqueue(
        &self,
        traffic: EdgeTraffic,
        blocked_elapsed: Option<Duration>,
    ) -> Result<()> {
        let Some(metrics) = &self.metrics else {
            return Ok(());
        };
        let mut metrics = metrics.lock();
        let (batches, rows, bytes) = next_edge_input(&metrics, traffic, &self.edge_id)?;
        let channel =
            next_edge_enqueue_channel(&metrics.channel, traffic, blocked_elapsed, &self.edge_id)?;
        metrics.input_batches = batches;
        metrics.input_rows = rows;
        metrics.input_bytes = bytes;
        metrics.channel = channel;
        Ok(())
    }

    pub(super) fn record_blocked(&self) -> Result<()> {
        let Some(metrics) = &self.metrics else {
            return Ok(());
        };
        let mut metrics = metrics.lock();
        checked_inc(
            &mut metrics.channel.blocked_sends,
            &self.edge_id,
            "blocked_sends",
        )
    }

    /// Records one successful dequeue before the infallible queue pop and
    /// reservation release, while the channel queue lock is held.
    pub(super) fn record_dequeue(&self, traffic: EdgeTraffic) -> Result<()> {
        let Some(metrics) = &self.metrics else {
            return Ok(());
        };
        let mut metrics = metrics.lock();
        let (batches, rows, bytes) = next_edge_output(&metrics, traffic, &self.edge_id)?;
        let channel = next_edge_dequeue_channel(&metrics.channel, traffic, &self.edge_id)?;
        metrics.output_batches = batches;
        metrics.output_rows = rows;
        metrics.output_bytes = bytes;
        metrics.channel = channel;
        Ok(())
    }

    pub(super) fn record_drop(&self, released: EnvelopeCost) {
        let Some(metrics) = &self.metrics else {
            return;
        };
        let mut metrics = metrics.lock();
        let decremented = metrics
            .channel
            .queue_depth
            .checked_sub(released.messages())
            .zip(metrics.channel.charged_rows.checked_sub(released.rows()))
            .zip(metrics.channel.charged_bytes.checked_sub(released.bytes()));
        match decremented {
            Some(((queue_depth, charged_rows), charged_bytes)) => {
                metrics.channel.queue_depth = queue_depth;
                metrics.channel.charged_rows = charged_rows;
                metrics.channel.charged_bytes = charged_bytes;
            }
            None => metrics.drop_invariant_violated = true,
        }
    }
}

#[derive(Clone)]
pub(crate) struct SourceMetricsHandle {
    source_id: Arc<str>,
    metrics: Option<Arc<Mutex<SourceMetrics>>>,
}

impl SourceMetricsHandle {
    pub(crate) fn record_poll(&self) -> Result<()> {
        let Some(metrics) = &self.metrics else {
            return Ok(());
        };
        let mut metrics = metrics.lock();
        checked_inc(&mut metrics.poll_count, &self.source_id, "poll_count")
    }

    pub(crate) fn record_data(&self, cost: EnvelopeCost, sequence: u64) -> Result<()> {
        let Some(metrics) = &self.metrics else {
            return Ok(());
        };
        let mut metrics = metrics.lock();
        let (batches, rows, bytes) = traffic_values(cost)?;
        let next_batches = checked_sum(
            metrics.data_batches,
            batches,
            &self.source_id,
            "data_batches",
        )?;
        let next_rows = checked_sum(metrics.data_rows, rows, &self.source_id, "data_rows")?;
        let next_bytes = checked_sum(metrics.data_bytes, bytes, &self.source_id, "data_bytes")?;
        metrics.data_batches = next_batches;
        metrics.data_rows = next_rows;
        metrics.data_bytes = next_bytes;
        metrics.latest_sequence = Some(sequence);
        Ok(())
    }

    pub(crate) fn record_output(&self, cost: EnvelopeCost) -> Result<()> {
        let Some(metrics) = &self.metrics else {
            return Ok(());
        };
        let mut guard = metrics.lock();
        let metrics = &mut *guard;
        checked_traffic(
            &mut metrics.fully_fanned_out_batches,
            &mut metrics.fully_fanned_out_rows,
            &mut metrics.fully_fanned_out_bytes,
            cost,
            &self.source_id,
            "fully_fanned_out",
        )
    }

    pub(crate) fn record_end(&self) {
        if let Some(metrics) = &self.metrics {
            metrics.lock().ended = true;
        }
    }
}

#[derive(Clone)]
pub(crate) struct SinkMetricsHandle {
    sink_id: Arc<str>,
    metrics: Option<Arc<Mutex<SinkMetrics>>>,
    clock: Arc<dyn MetricsClock>,
}

impl SinkMetricsHandle {
    pub(crate) fn timer(&self) -> MetricsTimer {
        MetricsTimer {
            started: self.clock.now(),
            clock: Arc::clone(&self.clock),
        }
    }

    pub(crate) fn record_delivery(&self, cost: EnvelopeCost, timer: &MetricsTimer) -> Result<()> {
        let elapsed = timer.elapsed(&self.sink_id, "write_duration")?;
        let Some(metrics) = &self.metrics else {
            return Ok(());
        };
        let mut metrics = metrics.lock();
        let (batches, rows, bytes) = traffic_values(cost)?;
        let next_batches = checked_sum(
            metrics.delivered_batches,
            batches,
            &self.sink_id,
            "delivered_batches",
        )?;
        let next_rows = checked_sum(
            metrics.delivered_rows,
            rows,
            &self.sink_id,
            "delivered_rows",
        )?;
        let next_bytes = checked_sum(
            metrics.delivered_bytes,
            bytes,
            &self.sink_id,
            "delivered_bytes",
        )?;
        let next_duration = metrics
            .write_duration
            .checked_add(elapsed)
            .ok_or_else(|| metrics_error(&self.sink_id, "write_duration", "counter overflow"))?;
        metrics.delivered_batches = next_batches;
        metrics.delivered_rows = next_rows;
        metrics.delivered_bytes = next_bytes;
        metrics.write_duration = next_duration;
        Ok(())
    }
}

#[derive(Clone)]
pub(crate) struct OperatorMetricsHandle {
    node_id: Arc<str>,
    metrics: Option<Arc<Mutex<OperatorMetrics>>>,
    clock: Arc<dyn MetricsClock>,
}

impl OperatorMetricsHandle {
    pub(crate) fn is_recording(&self) -> bool {
        self.metrics.is_some()
    }

    pub(crate) fn timer(&self) -> MetricsTimer {
        MetricsTimer {
            started: self.clock.now(),
            clock: Arc::clone(&self.clock),
        }
    }

    pub(crate) fn record_input(&self, cost: EnvelopeCost) -> Result<()> {
        let Some(handle) = &self.metrics else {
            return Ok(());
        };
        let mut guard = handle.lock();
        let metrics = &mut *guard;
        checked_traffic(
            &mut metrics.input_batches,
            &mut metrics.input_rows,
            &mut metrics.input_bytes,
            cost,
            &self.node_id,
            "input",
        )
    }

    pub(crate) fn record_output(&self, cost: EnvelopeCost) -> Result<()> {
        let Some(handle) = &self.metrics else {
            return Ok(());
        };
        let mut guard = handle.lock();
        let metrics = &mut *guard;
        checked_traffic(
            &mut metrics.fully_fanned_out_batches,
            &mut metrics.fully_fanned_out_rows,
            &mut metrics.fully_fanned_out_bytes,
            cost,
            &self.node_id,
            "fully_fanned_out",
        )
    }

    pub(crate) fn record_data_completion(
        &self,
        timer: &MetricsTimer,
        progress: &super::operator_task::OperatorProgressSnapshot,
    ) -> Result<()> {
        let Some(handle) = &self.metrics else {
            return Ok(());
        };
        let mut metrics = handle.lock();
        observe_window_metrics(&mut metrics, progress);
        let elapsed = timer.elapsed(&self.node_id, "processing_duration")?;
        metrics.processing_duration = metrics
            .processing_duration
            .checked_add(elapsed)
            .ok_or_else(|| {
                metrics_error(&self.node_id, "processing_duration", "counter overflow")
            })?;
        Ok(())
    }

    pub(crate) fn record_watermark(&self, timer: &MetricsTimer) -> Result<()> {
        let Some(handle) = &self.metrics else {
            return Ok(());
        };
        let elapsed = timer.elapsed(&self.node_id, "watermark_processing_duration")?;
        let mut metrics = handle.lock();
        let total = metrics
            .processing_duration
            .checked_add(elapsed)
            .ok_or_else(|| {
                metrics_error(&self.node_id, "processing_duration", "counter overflow")
            })?;
        let watermark = metrics
            .watermark_processing_duration
            .checked_add(elapsed)
            .ok_or_else(|| {
                metrics_error(
                    &self.node_id,
                    "watermark_processing_duration",
                    "counter overflow",
                )
            })?;
        metrics.processing_duration = total;
        metrics.watermark_processing_duration = watermark;
        Ok(())
    }

    pub(crate) fn observe_window(&self, progress: &super::operator_task::OperatorProgressSnapshot) {
        if let Some(handle) = &self.metrics {
            observe_window_metrics(&mut handle.lock(), progress);
        }
    }
}

fn observe_window_metrics(
    metrics: &mut OperatorMetrics,
    progress: &super::operator_task::OperatorProgressSnapshot,
) {
    metrics.late_rows = progress.late_rows;
    metrics.affected_batches = progress.affected_batches;
    metrics.max_lateness_micros = progress.max_lateness_micros;
    metrics.null_event_time_rows = progress.null_event_time_rows;
    metrics.null_event_time_batches = progress.null_event_time_batches;
}

/// A cloneable handle over one bounded stable-ID metrics registry.
#[derive(Clone)]
pub(crate) struct MetricsRecorder(Arc<MetricsInner>);

impl Default for MetricsRecorder {
    /// Test/legacy paths use a payload-free no-op recorder. Production M2
    /// wiring always constructs a strict registry from the compiled plan.
    fn default() -> Self {
        Self(Arc::new(MetricsInner {
            shared: Mutex::new(SharedMetrics::default()),
            edges: BTreeMap::new(),
            sources: BTreeMap::new(),
            operators: BTreeMap::new(),
            sinks: BTreeMap::new(),
            clock: Arc::new(MonotonicMetricsClock::default()),
            strict_ids: false,
        }))
    }
}

impl MetricsRecorder {
    pub(crate) fn new(
        edges: impl IntoIterator<Item = (String, EdgeBudget)>,
        sources: impl IntoIterator<Item = String>,
        nodes: impl IntoIterator<Item = String>,
        sinks: impl IntoIterator<Item = String>,
    ) -> Self {
        Self::with_clock(
            edges,
            sources,
            nodes,
            sinks,
            Arc::new(MonotonicMetricsClock::default()),
        )
    }

    pub(super) fn with_clock(
        edges: impl IntoIterator<Item = (String, EdgeBudget)>,
        sources: impl IntoIterator<Item = String>,
        nodes: impl IntoIterator<Item = String>,
        sinks: impl IntoIterator<Item = String>,
        clock: Arc<dyn MetricsClock>,
    ) -> Self {
        let edges = edges
            .into_iter()
            .map(|(id, budget)| {
                (
                    id,
                    Arc::new(Mutex::new(EdgeRuntimeMetrics {
                        message_slot_limit: budget.max_rows,
                        ..EdgeRuntimeMetrics::default()
                    })),
                )
            })
            .collect::<BTreeMap<_, _>>();
        let sources = sources
            .into_iter()
            .map(|id| (id, Arc::new(Mutex::new(SourceMetrics::default()))))
            .collect::<BTreeMap<_, _>>();
        let operators = nodes
            .into_iter()
            .map(|id| (id, Arc::new(Mutex::new(OperatorMetrics::default()))))
            .collect::<BTreeMap<_, _>>();
        let sinks = sinks
            .into_iter()
            .map(|id| (id, Arc::new(Mutex::new(SinkMetrics::default()))))
            .collect::<BTreeMap<_, _>>();
        Self(Arc::new(MetricsInner {
            shared: Mutex::new(SharedMetrics::default()),
            edges,
            sources,
            operators,
            sinks,
            clock,
            strict_ids: true,
        }))
    }

    pub(crate) fn edge(&self, edge_id: &str) -> Result<EdgeMetricsHandle> {
        let metrics = match self.0.edges.get(edge_id) {
            Some(metrics) => Some(Arc::clone(metrics)),
            None if self.0.strict_ids => return Err(unregistered_id("edge", edge_id)),
            None => None,
        };
        Ok(EdgeMetricsHandle {
            edge_id: edge_id.into(),
            metrics,
            clock: Arc::clone(&self.0.clock),
        })
    }

    pub(crate) fn source(&self, source_id: &str) -> Result<SourceMetricsHandle> {
        let metrics = match self.0.sources.get(source_id) {
            Some(metrics) => Some(Arc::clone(metrics)),
            None if self.0.strict_ids => return Err(unregistered_id("source", source_id)),
            None => None,
        };
        Ok(SourceMetricsHandle {
            source_id: source_id.into(),
            metrics,
        })
    }

    pub(crate) fn operator(&self, node_id: &str) -> Result<OperatorMetricsHandle> {
        let metrics = match self.0.operators.get(node_id) {
            Some(metrics) => Some(Arc::clone(metrics)),
            None if self.0.strict_ids => return Err(unregistered_id("node", node_id)),
            None => None,
        };
        Ok(OperatorMetricsHandle {
            node_id: node_id.into(),
            metrics,
            clock: Arc::clone(&self.0.clock),
        })
    }

    pub(crate) fn sink(&self, sink_id: &str) -> Result<SinkMetricsHandle> {
        let metrics = match self.0.sinks.get(sink_id) {
            Some(metrics) => Some(Arc::clone(metrics)),
            None if self.0.strict_ids => return Err(unregistered_id("sink", sink_id)),
            None => None,
        };
        Ok(SinkMetricsHandle {
            sink_id: sink_id.into(),
            metrics,
            clock: Arc::clone(&self.0.clock),
        })
    }

    pub(crate) fn snapshot(&self) -> M2MetricsSnapshot {
        // Match terminal error accounting's shared-first lock order and hold all
        // guards until the last component is locked. Counters then share one cut.
        let shared = self.0.shared.lock();
        let edges = lock_components(&self.0.edges);
        let sources = lock_components(&self.0.sources);
        let nodes = lock_components(&self.0.operators);
        let sinks = lock_components(&self.0.sinks);
        M2MetricsSnapshot {
            job: shared.job.clone(),
            edges: copy_components(edges),
            sources: copy_components(sources),
            nodes: copy_components(nodes),
            sinks: copy_components(sinks),
            checkpoints: shared.checkpoints.clone(),
        }
    }

    pub(crate) fn timer(&self) -> MetricsTimer {
        MetricsTimer {
            started: self.0.clock.now(),
            clock: Arc::clone(&self.0.clock),
        }
    }

    pub(crate) fn record_terminal(&self, state: ContinuousJobState, cause: TerminalCause) {
        let mut shared = self.0.shared.lock();
        if shared.job.terminal_state.is_none() {
            shared.job.terminal_state = Some(state);
            shared.job.terminal_cause = Some(cause);
        }
    }

    pub(crate) fn record_checkpoint_requested(&self, terminal: bool) -> Result<()> {
        let mut shared = self.0.shared.lock();
        let requested = checked_sum(shared.checkpoints.requested, 1, "checkpoint", "requested")?;
        let terminal_requested = if terminal {
            checked_sum(
                shared.checkpoints.terminal_requested,
                1,
                "checkpoint",
                "terminal_requested",
            )?
        } else {
            shared.checkpoints.terminal_requested
        };
        shared.checkpoints.requested = requested;
        shared.checkpoints.terminal_requested = terminal_requested;
        Ok(())
    }

    pub(crate) fn record_checkpoint_promoted_terminal(&self) -> Result<()> {
        let mut shared = self.0.shared.lock();
        shared.checkpoints.terminal_requested = checked_sum(
            shared.checkpoints.terminal_requested,
            1,
            "checkpoint",
            "terminal_requested",
        )?;
        Ok(())
    }

    pub(crate) fn record_checkpoint_phase(
        &self,
        phase: CheckpointPhase,
        elapsed: Duration,
    ) -> Result<()> {
        let mut shared = self.0.shared.lock();
        let previous = shared
            .checkpoints
            .phase_duration
            .get(&phase)
            .copied()
            .unwrap_or_default();
        let duration = checked_duration(previous, elapsed, "phase_duration")?;
        let alignment_duration = if phase == CheckpointPhase::SourcesCut {
            checked_duration(
                shared.checkpoints.alignment_duration,
                elapsed,
                "alignment_duration",
            )?
        } else {
            shared.checkpoints.alignment_duration
        };
        shared.checkpoints.phase_duration.insert(phase, duration);
        shared.checkpoints.alignment_duration = alignment_duration;
        Ok(())
    }

    pub(crate) fn record_checkpoint_manifest(
        &self,
        state_bytes: u64,
        manifest_bytes: u64,
    ) -> Result<()> {
        let mut shared = self.0.shared.lock();
        let next_state = checked_sum(
            shared.checkpoints.state_bytes,
            state_bytes,
            "checkpoint",
            "state_bytes",
        )?;
        let next_manifest = checked_sum(
            shared.checkpoints.manifest_bytes,
            manifest_bytes,
            "checkpoint",
            "manifest_bytes",
        )?;
        shared.checkpoints.state_bytes = next_state;
        shared.checkpoints.manifest_bytes = next_manifest;
        Ok(())
    }

    pub(crate) fn record_checkpoint_completed(
        &self,
        terminal: bool,
        elapsed: Duration,
    ) -> Result<()> {
        let mut shared = self.0.shared.lock();
        let completed = checked_sum(shared.checkpoints.completed, 1, "checkpoint", "completed")?;
        let terminal_completed = if terminal {
            checked_sum(
                shared.checkpoints.terminal_completed,
                1,
                "checkpoint",
                "terminal_completed",
            )?
        } else {
            shared.checkpoints.terminal_completed
        };
        let duration =
            checked_duration(shared.checkpoints.total_duration, elapsed, "total_duration")?;
        shared.checkpoints.completed = completed;
        shared.checkpoints.terminal_completed = terminal_completed;
        shared.checkpoints.total_duration = duration;
        Ok(())
    }

    pub(crate) fn record_checkpoint_failed(&self, terminal: bool) -> Result<()> {
        let mut shared = self.0.shared.lock();
        let failed = checked_sum(shared.checkpoints.failed, 1, "checkpoint", "failed")?;
        let terminal_failed = if terminal {
            checked_sum(
                shared.checkpoints.terminal_failed,
                1,
                "checkpoint",
                "terminal_failed",
            )?
        } else {
            shared.checkpoints.terminal_failed
        };
        shared.checkpoints.failed = failed;
        shared.checkpoints.terminal_failed = terminal_failed;
        Ok(())
    }

    pub(crate) fn record_checkpoint_restore(
        &self,
        elapsed: Duration,
        sink_commit_retries: usize,
    ) -> Result<()> {
        let retries = u64::try_from(sink_commit_retries)
            .map_err(|_| metrics_error("checkpoint", "sink_commit_retries", "counter overflow"))?;
        let mut shared = self.0.shared.lock();
        let restore_duration = checked_duration(
            shared.checkpoints.restore_duration,
            elapsed,
            "restore_duration",
        )?;
        let retries = checked_sum(
            shared.checkpoints.sink_commit_retries,
            retries,
            "checkpoint",
            "sink_commit_retries",
        )?;
        shared.checkpoints.restore_duration = restore_duration;
        shared.checkpoints.sink_commit_retries = retries;
        Ok(())
    }

    pub(crate) fn record_checkpoint_orphan_cleanup(&self, removed: usize) -> Result<()> {
        let removed = u64::try_from(removed).map_err(|_| {
            metrics_error("checkpoint", "orphan_segments_removed", "counter overflow")
        })?;
        let mut shared = self.0.shared.lock();
        shared.checkpoints.orphan_segments_removed = checked_sum(
            shared.checkpoints.orphan_segments_removed,
            removed,
            "checkpoint",
            "orphan_segments_removed",
        )?;
        Ok(())
    }

    pub(crate) fn record_reaper_join(&self) -> Result<()> {
        let mut shared = self.0.shared.lock();
        let result = checked_inc(&mut shared.job.reaper_joins, "job", "reaper_joins");
        if result.is_err() {
            shared.job.metrics_overflowed = true;
        }
        result
    }

    pub(crate) fn record_reaper_join_error(&self) -> Result<()> {
        let mut shared = self.0.shared.lock();
        let result = checked_inc(
            &mut shared.job.reaper_join_errors,
            "job",
            "reaper_join_errors",
        );
        if result.is_err() {
            shared.job.metrics_overflowed = true;
        }
        result
    }

    pub(crate) fn record_abandoned_runner_drop(&self) -> Result<()> {
        let mut shared = self.0.shared.lock();
        let result = checked_inc(
            &mut shared.job.abandoned_runner_drops,
            "job",
            "abandoned_runner_drops",
        );
        if result.is_err() {
            shared.job.metrics_overflowed = true;
        }
        result
    }

    /// Accounts terminal failures without ever feeding a metrics overflow
    /// back into the same error-accounting path.
    pub(crate) fn account_terminal_errors_once(
        &self,
        failures: &[Arc<RuntimeFailure>],
    ) -> Option<Arc<RuntimeFailure>> {
        let mut ordered = failures.iter().collect::<Vec<_>>();
        ordered.sort_by(|left, right| left.origin.cmp(&right.origin));
        let mut shared = self.0.shared.lock();
        let mut first_overflow: Option<(String, &'static str)> = None;
        for failure in ordered {
            attempt_terminal_increment(
                &mut shared.job.task_errors,
                "job",
                "task_errors",
                &mut first_overflow,
            );
            match &failure.origin {
                FailureOrigin::OperatorEntry { node_id }
                | FailureOrigin::NativeSequenceRecovery { node_id } => {
                    attempt_node_error(&self.0.operators, node_id, &mut first_overflow);
                }
                FailureOrigin::RollingIndicator { diagnostic } => {
                    attempt_node_error(
                        &self.0.operators,
                        diagnostic.node_id(),
                        &mut first_overflow,
                    );
                }
                FailureOrigin::SourceOpen { binding_id }
                | FailureOrigin::SourceClose { binding_id } => {
                    attempt_source_error(&self.0.sources, binding_id, &mut first_overflow);
                }
                FailureOrigin::SinkOpen { output_id, sink_id }
                | FailureOrigin::SinkClose { output_id, sink_id }
                | FailureOrigin::SinkWrite { output_id, sink_id }
                | FailureOrigin::SinkCheckpoint { output_id, sink_id } => attempt_sink_error(
                    &self.0.sinks,
                    &sink_metric_id(output_id, sink_id),
                    &mut first_overflow,
                ),
                FailureOrigin::SinkIngress { output_id, .. } => {
                    let prefix = sink_metric_prefix(output_id);
                    for (sink_id, metrics) in self
                        .0
                        .sinks
                        .iter()
                        .filter(|(id, _)| id.starts_with(&prefix))
                    {
                        attempt_terminal_increment(
                            &mut metrics.lock().errors,
                            sink_id,
                            "errors",
                            &mut first_overflow,
                        );
                    }
                }
                FailureOrigin::Task { task_name, .. } => {
                    if let Some(source_id) = task_name
                        .strip_prefix("source:")
                        .and_then(|name| name.rsplit_once(':').map(|(id, _)| id))
                    {
                        attempt_source_error(&self.0.sources, source_id, &mut first_overflow);
                    } else if let Some(node_id) = task_name.strip_prefix("operator:") {
                        attempt_node_error(&self.0.operators, node_id, &mut first_overflow);
                    }
                }
                FailureOrigin::Preflight
                | FailureOrigin::RunnerLifecycle
                | FailureOrigin::Metrics { .. } => {}
            }
        }
        let (component_id, counter) = first_overflow?;
        shared.job.metrics_overflowed = true;
        Some(Arc::new(RuntimeFailure {
            origin: FailureOrigin::Metrics {
                component_id: component_id.clone(),
                counter,
            },
            error: metrics_error(&component_id, counter, "counter overflow"),
        }))
    }

    #[cfg(test)]
    pub(crate) fn preset_operator_outputs_for_test(&self, node: &str, value: u64) {
        self.0
            .operators
            .get(node)
            .expect("registered operator metrics")
            .lock()
            .fully_fanned_out_batches = value;
    }

    #[cfg(test)]
    pub(crate) fn preset_job_task_errors_for_test(&self, value: u64) {
        self.0.shared.lock().job.task_errors = value;
    }
}

fn next_edge_input(
    metrics: &EdgeRuntimeMetrics,
    traffic: EdgeTraffic,
    edge_id: &str,
) -> Result<(u64, u64, u64)> {
    Ok((
        checked_sum(
            metrics.input_batches,
            traffic.batches,
            edge_id,
            "input_batches",
        )?,
        checked_sum(metrics.input_rows, traffic.rows, edge_id, "input_rows")?,
        checked_sum(metrics.input_bytes, traffic.bytes, edge_id, "input_bytes")?,
    ))
}

fn next_edge_output(
    metrics: &EdgeRuntimeMetrics,
    traffic: EdgeTraffic,
    edge_id: &str,
) -> Result<(u64, u64, u64)> {
    Ok((
        checked_sum(
            metrics.output_batches,
            traffic.batches,
            edge_id,
            "output_batches",
        )?,
        checked_sum(metrics.output_rows, traffic.rows, edge_id, "output_rows")?,
        checked_sum(metrics.output_bytes, traffic.bytes, edge_id, "output_bytes")?,
    ))
}

fn next_edge_enqueue_channel(
    channel: &ChannelMetrics,
    traffic: EdgeTraffic,
    blocked_elapsed: Option<Duration>,
    edge_id: &str,
) -> Result<ChannelMetrics> {
    let mut next = channel.clone();
    next.queue_depth = checked_add_usize(
        channel.queue_depth,
        traffic.messages,
        edge_id,
        "queue_depth",
    )?;
    next.charged_rows = checked_add_usize(
        channel.charged_rows,
        traffic.cost_rows,
        edge_id,
        "charged_rows",
    )?;
    next.charged_bytes = checked_add_usize(
        channel.charged_bytes,
        traffic.cost_bytes,
        edge_id,
        "charged_bytes",
    )?;
    next.blocked_duration = next_blocked_duration(channel, blocked_elapsed, edge_id)?;
    next.high_water_depth = channel.high_water_depth.max(next.queue_depth);
    next.high_water_rows = channel.high_water_rows.max(next.charged_rows);
    next.high_water_bytes = channel.high_water_bytes.max(next.charged_bytes);
    Ok(next)
}

fn next_blocked_duration(
    channel: &ChannelMetrics,
    blocked_elapsed: Option<Duration>,
    edge_id: &str,
) -> Result<Duration> {
    blocked_elapsed.map_or(Ok(channel.blocked_duration), |elapsed| {
        channel
            .blocked_duration
            .checked_add(elapsed)
            .ok_or_else(|| metrics_error(edge_id, "blocked_duration", "counter overflow"))
    })
}

fn next_edge_dequeue_channel(
    channel: &ChannelMetrics,
    traffic: EdgeTraffic,
    edge_id: &str,
) -> Result<ChannelMetrics> {
    let mut next = channel.clone();
    next.queue_depth = checked_sub_usize(
        channel.queue_depth,
        traffic.messages,
        edge_id,
        "queue_depth",
    )?;
    next.charged_rows = checked_sub_usize(
        channel.charged_rows,
        traffic.cost_rows,
        edge_id,
        "charged_rows",
    )?;
    next.charged_bytes = checked_sub_usize(
        channel.charged_bytes,
        traffic.cost_bytes,
        edge_id,
        "charged_bytes",
    )?;
    Ok(next)
}

fn checked_add_usize(
    value: usize,
    add: usize,
    edge_id: &str,
    counter: &'static str,
) -> Result<usize> {
    value
        .checked_add(add)
        .ok_or_else(|| metrics_error(edge_id, counter, "counter overflow"))
}

fn checked_sub_usize(
    value: usize,
    sub: usize,
    edge_id: &str,
    counter: &'static str,
) -> Result<usize> {
    value
        .checked_sub(sub)
        .ok_or_else(|| metrics_error(edge_id, counter, "counter underflow"))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct EdgeTraffic {
    batches: u64,
    rows: u64,
    bytes: u64,
    messages: usize,
    cost_rows: usize,
    cost_bytes: usize,
}

impl EdgeTraffic {
    pub(super) fn of_message(message: &StreamMessage, cost: EnvelopeCost) -> Result<Self> {
        let is_data = message.as_data().is_some();
        Ok(Self {
            batches: u64::from(is_data),
            rows: if is_data {
                u64::try_from(cost.rows())
                    .map_err(|_| metrics_error("edge", "rows", "counter overflow"))?
            } else {
                0
            },
            bytes: if is_data {
                u64::try_from(cost.bytes())
                    .map_err(|_| metrics_error("edge", "bytes", "counter overflow"))?
            } else {
                0
            },
            messages: cost.messages(),
            cost_rows: cost.rows(),
            cost_bytes: cost.bytes(),
        })
    }
}

pub(crate) fn sink_metric_id(output_id: &str, sink_id: &str) -> String {
    format!(
        "sink/{}/{}",
        hex::encode(output_id.as_bytes()),
        hex::encode(sink_id.as_bytes())
    )
}

fn sink_metric_prefix(output_id: &str) -> String {
    format!("sink/{}/", hex::encode(output_id.as_bytes()))
}

fn checked_traffic(
    batches: &mut u64,
    rows: &mut u64,
    bytes: &mut u64,
    cost: EnvelopeCost,
    component_id: &str,
    prefix: &str,
) -> Result<()> {
    let (add_batches, add_rows, add_bytes) = traffic_values(cost)?;
    let next_batches = checked_sum(
        *batches,
        add_batches,
        component_id,
        owned_counter(prefix, "batches"),
    )?;
    let next_rows = checked_sum(*rows, add_rows, component_id, owned_counter(prefix, "rows"))?;
    let next_bytes = checked_sum(
        *bytes,
        add_bytes,
        component_id,
        owned_counter(prefix, "bytes"),
    )?;
    *batches = next_batches;
    *rows = next_rows;
    *bytes = next_bytes;
    Ok(())
}

fn owned_counter(prefix: &str, suffix: &str) -> &'static str {
    match (prefix, suffix) {
        ("input", "batches") => "input_batches",
        ("input", "rows") => "input_rows",
        ("input", "bytes") => "input_bytes",
        ("fully_fanned_out", "batches") => "fully_fanned_out_batches",
        ("fully_fanned_out", "rows") => "fully_fanned_out_rows",
        ("fully_fanned_out", "bytes") => "fully_fanned_out_bytes",
        _ => "counter",
    }
}

fn traffic_values(cost: EnvelopeCost) -> Result<(u64, u64, u64)> {
    Ok((
        1,
        u64::try_from(cost.rows())
            .map_err(|_| metrics_error("traffic", "rows", "counter overflow"))?,
        u64::try_from(cost.bytes())
            .map_err(|_| metrics_error("traffic", "bytes", "counter overflow"))?,
    ))
}

fn checked_inc(value: &mut u64, component_id: &str, counter: &'static str) -> Result<()> {
    *value = value
        .checked_add(1)
        .ok_or_else(|| metrics_error(component_id, counter, "counter overflow"))?;
    Ok(())
}

fn checked_sum(value: u64, add: u64, component_id: &str, counter: &'static str) -> Result<u64> {
    value
        .checked_add(add)
        .ok_or_else(|| metrics_error(component_id, counter, "counter overflow"))
}

fn checked_duration(value: Duration, add: Duration, counter: &'static str) -> Result<Duration> {
    value
        .checked_add(add)
        .ok_or_else(|| metrics_error("checkpoint", counter, "counter overflow"))
}

fn attempt_source_error(
    sources: &BTreeMap<String, Arc<Mutex<SourceMetrics>>>,
    source_id: &str,
    overflow: &mut Option<(String, &'static str)>,
) {
    if let Some(metrics) = sources.get(source_id) {
        attempt_terminal_increment(&mut metrics.lock().errors, source_id, "errors", overflow);
    }
}

fn attempt_node_error(
    nodes: &BTreeMap<String, Arc<Mutex<OperatorMetrics>>>,
    node_id: &str,
    overflow: &mut Option<(String, &'static str)>,
) {
    if let Some(metrics) = nodes.get(node_id) {
        attempt_terminal_increment(&mut metrics.lock().errors, node_id, "errors", overflow);
    }
}

fn attempt_sink_error(
    sinks: &BTreeMap<String, Arc<Mutex<SinkMetrics>>>,
    sink_id: &str,
    overflow: &mut Option<(String, &'static str)>,
) {
    if let Some(metrics) = sinks.get(sink_id) {
        attempt_terminal_increment(&mut metrics.lock().errors, sink_id, "errors", overflow);
    }
}

fn attempt_terminal_increment(
    value: &mut u64,
    component_id: &str,
    counter: &'static str,
    overflow: &mut Option<(String, &'static str)>,
) {
    match value.checked_add(1) {
        Some(next) => *value = next,
        None if overflow.is_none() => *overflow = Some((component_id.to_owned(), counter)),
        None => {}
    }
}

fn metrics_error(
    component_id: &str,
    counter: &'static str,
    message: &'static str,
) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: format!("runtime.metrics.{component_id}.{counter}"),
        message: message.into(),
    }
}

fn unregistered_id(kind: &str, id: &str) -> CalcFlowError {
    CalcFlowError::Internal {
        message: format!("unregistered streaming metrics {kind} ID {id:?}"),
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::{
            Arc,
            atomic::{AtomicU64, Ordering},
        },
        time::Duration,
    };

    use super::{MetricsClock, MetricsRecorder};
    use crate::{
        CalcFlowError, EdgeBudget,
        runtime::streaming::{
            EnvelopeCost,
            operator_task::OperatorProgressSnapshot,
            runner::{FailureOrigin, RuntimeFailure},
        },
    };

    #[derive(Default)]
    struct TestClock(AtomicU64);

    impl MetricsClock for TestClock {
        fn now(&self) -> Duration {
            Duration::from_nanos(self.0.load(Ordering::SeqCst))
        }
    }

    #[test]
    fn stable_ids_and_injected_clock_produce_deterministic_snapshot() {
        let clock = Arc::new(TestClock::default());
        let recorder = MetricsRecorder::with_clock(
            [
                ("edge-b".into(), EdgeBudget::new(3, 64).unwrap()),
                ("edge-a".into(), EdgeBudget::new(2, 64).unwrap()),
            ],
            ["source".into()],
            ["node".into()],
            ["sink".into()],
            clock.clone(),
        );
        let node = recorder.operator("node").unwrap();
        node.record_input(EnvelopeCost::new(1, 2, 16)).unwrap();
        let timer = node.timer();
        clock.0.store(17, Ordering::SeqCst);
        let mut progress = OperatorProgressSnapshot::default();
        progress.late_rows = 3;
        progress.affected_batches = 2;
        node.record_data_completion(&timer, &progress).unwrap();

        let snapshot = recorder.snapshot();
        assert_eq!(
            snapshot.edges.keys().collect::<Vec<_>>(),
            ["edge-a", "edge-b"]
        );
        assert_eq!(snapshot.nodes["node"].input_batches, 1);
        assert_eq!(snapshot.nodes["node"].input_rows, 2);
        assert_eq!(
            snapshot.nodes["node"].processing_duration,
            Duration::from_nanos(17)
        );
        assert_eq!(snapshot.nodes["node"].late_rows, 3);
        assert_eq!(snapshot.nodes["node"].affected_batches, 2);
    }

    #[test]
    fn snapshots_preserve_source_to_sink_delivery_order_during_updates() {
        let recorder = MetricsRecorder::new(
            [],
            ["source".into()],
            (0..32).map(|index| format!("node-{index}")),
            ["sink".into()],
        );
        let source = recorder.source("source").unwrap();
        let sink = recorder.sink("sink").unwrap();
        let cost = EnvelopeCost::new(1, 1, 8);
        let ready = std::sync::Barrier::new(2);
        let stop = std::sync::atomic::AtomicBool::new(false);
        let violation = std::thread::scope(|scope| {
            scope.spawn(|| {
                ready.wait();
                for sequence in 0.. {
                    source.record_data(cost, sequence).unwrap();
                    sink.record_delivery(cost, &sink.timer()).unwrap();
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                }
            });
            ready.wait();
            let violation = (0..100).find_map(|_| {
                let snapshot = recorder.snapshot();
                let received = snapshot.sources["source"].data_batches;
                let delivered = snapshot.sinks["sink"].delivered_batches;
                (delivered > received).then_some((received, delivered))
            });
            stop.store(true, Ordering::Relaxed);
            violation
        });
        assert_eq!(violation, None);
    }

    #[test]
    fn edge_message_slot_limit_is_copied_from_the_validated_budget() {
        let recorder = MetricsRecorder::new(
            [("edge".into(), EdgeBudget::new(3, 64).unwrap())],
            [],
            [],
            [],
        );

        assert_eq!(recorder.snapshot().edges["edge"].message_slot_limit, 3);
    }

    #[test]
    fn terminal_error_overflow_is_one_non_recursive_secondary() {
        let recorder = MetricsRecorder::new([], [], ["node".into()], []);
        recorder.preset_job_task_errors_for_test(u64::MAX);
        let failure = Arc::new(RuntimeFailure {
            origin: FailureOrigin::OperatorEntry {
                node_id: "node".into(),
            },
            error: CalcFlowError::Operator {
                node_id: "node".into(),
                message: "primary".into(),
            },
        });

        let overflow = recorder
            .account_terminal_errors_once(&[failure])
            .expect("full task counter yields one bounded secondary");

        assert!(matches!(overflow.origin, FailureOrigin::Metrics { .. }));
        let snapshot = recorder.snapshot();
        assert_eq!(snapshot.job.task_errors, u64::MAX);
        assert!(snapshot.job.metrics_overflowed);
        assert_eq!(snapshot.nodes["node"].errors, 1);
    }

    #[test]
    fn operator_handle_preserves_exact_updates_and_overflow() {
        let recorder = MetricsRecorder::new([], [], ["node".into()], []);
        let node = recorder.operator("node").unwrap();
        node.record_input(EnvelopeCost::new(1, 2, 16)).unwrap();
        node.record_output(EnvelopeCost::new(1, 2, 16)).unwrap();

        let snapshot = recorder.snapshot();
        assert_eq!(snapshot.nodes["node"].input_batches, 1);
        assert_eq!(snapshot.nodes["node"].input_rows, 2);
        assert_eq!(snapshot.nodes["node"].fully_fanned_out_bytes, 16);
        node.metrics
            .as_ref()
            .expect("recorded node metrics")
            .lock()
            .input_batches = u64::MAX;
        let error = node.record_input(EnvelopeCost::new(1, 1, 1)).unwrap_err();
        assert!(matches!(
            error,
            CalcFlowError::InvalidArgument { ref field, .. }
                if field == "runtime.metrics.node.input_batches"
        ));
        assert_eq!(recorder.snapshot().nodes["node"].input_batches, u64::MAX);
        assert!(recorder.operator("missing").is_err());
    }

    #[test]
    fn ordinary_counter_overflow_is_exact_and_never_wraps() {
        let recorder = MetricsRecorder::new([], ["source".into()], [], []);
        let source = recorder.source("source").unwrap();
        recorder.0.sources["source"].lock().poll_count = u64::MAX;

        let error = source.record_poll().unwrap_err();

        assert!(matches!(
            error,
            CalcFlowError::InvalidArgument { ref field, ref message }
                if field == "runtime.metrics.source.poll_count" && message == "counter overflow"
        ));
        assert_eq!(recorder.snapshot().sources["source"].poll_count, u64::MAX);
    }

    #[test]
    fn edge_drop_underflow_sets_bounded_invariant_flag_without_partial_decrement() {
        let recorder = MetricsRecorder::new(
            [("edge".into(), EdgeBudget::new(1, 8).unwrap())],
            [],
            [],
            [],
        );
        let edge_handle = recorder.edge("edge").unwrap();
        {
            let mut edge = recorder.0.edges["edge"].lock();
            edge.channel.queue_depth = 1;
            edge.channel.charged_rows = 0;
            edge.channel.charged_bytes = 1;
        }

        edge_handle.record_drop(EnvelopeCost::new(1, 1, 1));

        let edge = &recorder.snapshot().edges["edge"];
        assert_eq!(edge.channel.queue_depth, 1);
        assert_eq!(edge.channel.charged_rows, 0);
        assert_eq!(edge.channel.charged_bytes, 1);
        assert!(edge.drop_invariant_violated);
    }

    #[test]
    fn edge_handle_preserves_accounting_overflow_drop_underflow_and_strict_ids() {
        let clock = Arc::new(TestClock::default());
        let recorder = MetricsRecorder::with_clock(
            [("edge".into(), EdgeBudget::new(4, 64).unwrap())],
            [],
            [],
            [],
            clock.clone(),
        );
        assert!(matches!(
            recorder.edge("missing"),
            Err(CalcFlowError::Internal { ref message })
                if message == "unregistered streaming metrics edge ID \"missing\""
        ));

        let noop = MetricsRecorder::default().edge("unregistered").unwrap();
        let record = datafusion::arrow::record_batch::RecordBatch::try_from_iter([(
            "v",
            Arc::new(datafusion::arrow::array::Int64Array::from(vec![1]))
                as datafusion::arrow::array::ArrayRef,
        )])
        .unwrap();
        let data = crate::StreamMessage::data(
            crate::Batch::table(vec![record], crate::BatchMetadata::default()).unwrap(),
        );
        let traffic = super::EdgeTraffic::of_message(&data, EnvelopeCost::new(1, 2, 16)).unwrap();
        noop.record_blocked().unwrap();
        noop.record_enqueue(traffic, Some(Duration::from_nanos(5)))
            .unwrap();
        noop.record_dequeue(traffic).unwrap();
        noop.record_drop(EnvelopeCost::new(1, 2, 16));
        assert!(MetricsRecorder::default().snapshot().edges.is_empty());

        let edge = recorder.edge("edge").unwrap();
        edge.record_blocked().unwrap();
        let timer = edge.timer();
        clock.0.store(12, Ordering::SeqCst);
        let blocked_elapsed = timer.elapsed("edge", "blocked_duration").unwrap();
        edge.record_enqueue(traffic, Some(blocked_elapsed)).unwrap();
        let after_enqueue = &recorder.snapshot().edges["edge"];
        assert_eq!(after_enqueue.input_batches, 1);
        assert_eq!(after_enqueue.input_rows, 2);
        assert_eq!(after_enqueue.input_bytes, 16);
        assert_eq!(after_enqueue.channel.queue_depth, 1);
        assert_eq!(after_enqueue.channel.charged_rows, 2);
        assert_eq!(after_enqueue.channel.charged_bytes, 16);
        assert_eq!(after_enqueue.channel.high_water_depth, 1);
        assert_eq!(after_enqueue.channel.high_water_rows, 2);
        assert_eq!(after_enqueue.channel.high_water_bytes, 16);
        assert_eq!(after_enqueue.channel.blocked_sends, 1);
        assert_eq!(
            after_enqueue.channel.blocked_duration,
            Duration::from_nanos(12)
        );

        edge.record_dequeue(traffic).unwrap();
        let after_dequeue = &recorder.snapshot().edges["edge"];
        assert_eq!(after_dequeue.output_batches, 1);
        assert_eq!(after_dequeue.output_rows, 2);
        assert_eq!(after_dequeue.output_bytes, 16);
        assert_eq!(after_dequeue.channel.queue_depth, 0);
        assert_eq!(after_dequeue.channel.charged_rows, 0);
        assert_eq!(after_dequeue.channel.charged_bytes, 0);

        edge.metrics.as_ref().unwrap().lock().input_batches = u64::MAX;
        let overflow = edge.record_enqueue(traffic, None).unwrap_err();
        assert!(matches!(
            overflow,
            CalcFlowError::InvalidArgument { ref field, ref message }
                if field == "runtime.metrics.edge.input_batches" && message == "counter overflow"
        ));
        let unchanged = &recorder.snapshot().edges["edge"];
        assert_eq!(unchanged.input_batches, u64::MAX);
        assert_eq!(unchanged.channel.queue_depth, 0);

        {
            let mut guard = edge.metrics.as_ref().unwrap().lock();
            guard.channel.queue_depth = 1;
            guard.channel.charged_rows = 0;
            guard.channel.charged_bytes = 1;
        }
        edge.record_drop(EnvelopeCost::new(1, 1, 1));
        let dropped = &recorder.snapshot().edges["edge"];
        assert!(dropped.drop_invariant_violated);
        assert_eq!(dropped.channel.queue_depth, 1);
        assert_eq!(dropped.channel.charged_rows, 0);
        assert_eq!(dropped.channel.charged_bytes, 1);
    }

    #[test]
    fn source_handle_preserves_accounting_overflow_and_strict_ids() {
        let recorder = MetricsRecorder::new([], ["src".into()], [], []);
        assert!(matches!(
            recorder.source("missing"),
            Err(CalcFlowError::Internal { ref message })
                if message == "unregistered streaming metrics source ID \"missing\""
        ));

        let noop = MetricsRecorder::default().source("unregistered").unwrap();
        noop.record_poll().unwrap();
        noop.record_data(EnvelopeCost::new(1, 3, 24), 7).unwrap();
        noop.record_output(EnvelopeCost::new(1, 3, 24)).unwrap();
        noop.record_end();

        let source = recorder.source("src").unwrap();
        source.record_poll().unwrap();
        source.record_data(EnvelopeCost::new(1, 3, 24), 7).unwrap();
        source.record_output(EnvelopeCost::new(1, 3, 24)).unwrap();
        source.record_end();

        let snap = &recorder.snapshot().sources["src"];
        assert_eq!(snap.poll_count, 1);
        assert_eq!(snap.data_batches, 1);
        assert_eq!(snap.data_rows, 3);
        assert_eq!(snap.data_bytes, 24);
        assert_eq!(snap.fully_fanned_out_batches, 1);
        assert_eq!(snap.fully_fanned_out_rows, 3);
        assert_eq!(snap.fully_fanned_out_bytes, 24);
        assert_eq!(snap.latest_sequence, Some(7));
        assert!(snap.ended);

        source.metrics.as_ref().unwrap().lock().data_rows = u64::MAX;
        let overflow = source
            .record_data(EnvelopeCost::new(1, 1, 8), 8)
            .unwrap_err();
        assert!(matches!(
            overflow,
            CalcFlowError::InvalidArgument { ref field, ref message }
                if field == "runtime.metrics.src.data_rows" && message == "counter overflow"
        ));
        let unchanged = &recorder.snapshot().sources["src"];
        assert_eq!(unchanged.data_batches, 1);
        assert_eq!(unchanged.data_rows, u64::MAX);
        assert_eq!(unchanged.data_bytes, 24);
        assert_eq!(unchanged.latest_sequence, Some(7));
    }

    #[test]
    fn sink_handle_preserves_accounting_overflow_clock_error_and_strict_ids() {
        let clock = Arc::new(TestClock::default());
        let metric_id = super::sink_metric_id("out", "s1");
        let recorder = MetricsRecorder::with_clock([], [], [], [metric_id.clone()], clock.clone());
        assert!(matches!(
            recorder.sink("missing"),
            Err(CalcFlowError::Internal { ref message })
                if message == "unregistered streaming metrics sink ID \"missing\""
        ));

        let noop = MetricsRecorder::default().sink("unregistered").unwrap();
        let noop_timer = noop.timer();
        noop.record_delivery(EnvelopeCost::new(1, 2, 16), &noop_timer)
            .unwrap();

        let sink = recorder.sink(&metric_id).unwrap();
        let timer = sink.timer();
        clock.0.store(25, Ordering::SeqCst);
        sink.record_delivery(EnvelopeCost::new(1, 4, 32), &timer)
            .unwrap();
        let snap = &recorder.snapshot().sinks[&metric_id];
        assert_eq!(snap.delivered_batches, 1);
        assert_eq!(snap.delivered_rows, 4);
        assert_eq!(snap.delivered_bytes, 32);
        assert_eq!(snap.write_duration, Duration::from_nanos(25));

        let backwards_timer = sink.timer();
        clock.0.store(10, Ordering::SeqCst);
        let backwards = sink
            .record_delivery(EnvelopeCost::new(1, 1, 8), &backwards_timer)
            .unwrap_err();
        assert!(matches!(
            backwards,
            CalcFlowError::InvalidArgument { ref field, ref message }
                if *field == format!("runtime.metrics.{metric_id}.write_duration")
                    && message == "clock moved backwards"
        ));

        clock.0.store(30, Ordering::SeqCst);
        let overflow_timer = sink.timer();
        clock.0.store(35, Ordering::SeqCst);
        sink.metrics.as_ref().unwrap().lock().write_duration = Duration::MAX;
        let overflow = sink
            .record_delivery(EnvelopeCost::new(1, 1, 8), &overflow_timer)
            .unwrap_err();
        assert!(matches!(
            overflow,
            CalcFlowError::InvalidArgument { ref field, ref message }
                if *field == format!("runtime.metrics.{metric_id}.write_duration")
                    && message == "counter overflow"
        ));
        let unchanged = &recorder.snapshot().sinks[&metric_id];
        assert_eq!(unchanged.delivered_batches, 1);
        assert_eq!(unchanged.delivered_rows, 4);
        assert_eq!(unchanged.delivered_bytes, 32);
        assert_eq!(unchanged.write_duration, Duration::MAX);
    }

    #[test]
    fn account_terminal_errors_once_updates_per_component_source_and_sink_maps() {
        let s1 = super::sink_metric_id("out", "s1");
        let s2 = super::sink_metric_id("out", "s2");
        let recorder = MetricsRecorder::new(
            [],
            ["src".into()],
            ["node".into()],
            [s1.clone(), s2.clone()],
        );
        recorder.0.sinks[&s2].lock().errors = u64::MAX;

        let failures = vec![
            Arc::new(RuntimeFailure {
                origin: FailureOrigin::SourceOpen {
                    binding_id: "src".into(),
                },
                error: CalcFlowError::Internal {
                    message: "open".into(),
                },
            }),
            Arc::new(RuntimeFailure {
                origin: FailureOrigin::Task {
                    task_id: crate::runtime::streaming::supervisor::TaskId::new(1),
                    task_name: "source:src:pump".into(),
                },
                error: CalcFlowError::Internal {
                    message: "pump".into(),
                },
            }),
            Arc::new(RuntimeFailure {
                origin: FailureOrigin::SinkWrite {
                    output_id: "out".into(),
                    sink_id: "s1".into(),
                },
                error: CalcFlowError::Internal {
                    message: "write".into(),
                },
            }),
            Arc::new(RuntimeFailure {
                origin: FailureOrigin::SinkIngress {
                    output_id: "out".into(),
                    edge_id: "edge".into(),
                },
                error: CalcFlowError::Internal {
                    message: "ingress".into(),
                },
            }),
        ];

        let overflow = recorder
            .account_terminal_errors_once(&failures)
            .expect("s2 error counter overflow returns one secondary");
        assert!(matches!(
            overflow.origin,
            FailureOrigin::Metrics { ref component_id, counter }
                if *component_id == s2 && counter == "errors"
        ));
        let snap = recorder.snapshot();
        assert_eq!(snap.job.task_errors, 4);
        assert!(snap.job.metrics_overflowed);
        assert_eq!(snap.sources["src"].errors, 2);
        assert_eq!(snap.sinks[&s1].errors, 2);
        assert_eq!(snap.sinks[&s2].errors, u64::MAX);
    }
}
