mod asof;
mod checkpoint_task;
pub(in crate::runtime::streaming) mod checkpoint_v4;
mod checkpoint_v4_metadata;
pub(in crate::runtime::streaming) mod checkpoint_v4_retention;
pub(in crate::runtime::streaming) mod checkpoint_v4_selection;
mod expression_chain;
mod join_terminal;
mod native_sequences;
pub(super) mod operator_fusion;
pub(crate) mod operator_validation;
pub(crate) mod source_history;
mod sql_recovery;
mod supervision;

#[cfg(test)]
use checkpoint_task::{
    DurableSettlementPhase, DurableSettlementRequest, maybe_request_terminal_checkpoint,
    notify_sink_abort, notify_sink_manifest_durable, settle_durable_manifest,
    source_cuts_are_terminal,
};
use checkpoint_task::{LiveCheckpointTaskInputs, run_live_checkpoint_task};
use expression_chain::ExpressionChain;
use supervision::{SupervisionHome, SupervisorLoan};
#[cfg(test)]
mod entity_work_tests;
#[cfg(test)]
mod supervision_loan_tests;

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    future::Future,
    panic::AssertUnwindSafe,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    task::{Context, Poll},
    time::Duration,
};

use chrono::Utc;
use futures::{FutureExt, future::try_join_all};
use parking_lot::Mutex;
use serde::Serialize;
use sha2::{Digest as _, Sha256};
use tokio::{
    sync::{Notify, mpsc, watch},
    task::JoinSet,
};

#[cfg(test)]
use super::entity_work::JobEntityWorkOwner;
use super::{
    ChannelMetrics, EdgeReceiver,
    channel::edge_channel_with_metrics,
    checkpoint::{
        ManagedCheckpointRuntime,
        coordinator::{
            CheckpointAck, CheckpointCoordinatorHandle, CheckpointEvent, CheckpointPhase,
            CheckpointRequest, ManualCheckpointFailure, ManualCheckpointFailureCategory,
            ParticipantSet, spawn_checkpoint_coordinator,
        },
    },
    job::{
        ContinuousJobSpec, OrdinarySinkBinding, OwningContinuousJob, StableSinkId,
        ValidatedContinuousJob, ValidatedOrdinarySink, preflight_job,
    },
    local_edge::{
        LocalEdgeOwner, OperatorEdgeReceiver, OperatorEdgeSender, direct_expression_edge,
        local_edge, session_edge,
    },
    metrics::{M2MetricsSnapshot, MetricsRecorder, MetricsTimer, sink_metric_id},
    morsel_pool::JobMorselOwner,
    operator_task::{
        OperatorCheckpointAck, OperatorCheckpointCommand, OperatorCheckpointPort, OperatorIngress,
        OperatorProgress, OperatorProgressSnapshot, OperatorRestoreState, OperatorTaskInputs,
        OperatorTerminalPort, PreparedExpressions, prepare_operator_task_group,
    },
    progress::{
        DurableProgressRestore, DurableSourceCut, LiveProgressCoordinator, LiveProgressEvidence,
        LiveProgressStatusHandle, prepare::NormalizedWatermarkMode, restore_durable_progress,
        restore_durable_progress_v4, spawn_live_progress_task, types::LogicalInstant,
    },
    projection::{JobStatus, StatusProjection},
    sink_task::{
        SinkCheckpointAck, SinkCheckpointCommand, SinkCheckpointPort, SinkEpochOwner,
        SinkFailurePhase, SinkFinalizeAck, SinkProgress, SinkTaskInputs, is_ordinary_sink_output,
        spawn_sink_task,
    },
    source_task::{
        SourceBinding, SourceProgress, SourceProgressSnapshot,
        spawn_source_tasks_gated_with_live_progress, spawn_source_tasks_gated_with_metrics,
    },
    sql_recovery_work::{CheckpointWorkOperator, JobSqlRecoveryOwner, SqlRecoveryClient},
    supervisor::{
        SupervisionReport, TaskFailure, TaskId, TaskRegistry, TaskStatus, TaskSupervisor,
        terminal::{TerminalArbiter, TerminalDecision},
    },
};
use crate::operator::rolling_metrics::RollingMetricsStore;
use crate::pipeline::{
    OperatorCheckpointCapability, RuntimeSinkRoute, RuntimeSourceRoute, RuntimeStreamNode,
    StreamRuntimePlanParts,
};
#[cfg(test)]
use crate::state::ManifestTransactionFaultPoint;
#[cfg(test)]
use crate::state::PreparedEpochManifest;
use crate::{
    CalcFlowError, CancellationToken, CheckpointManifest, CheckpointManifestFields, Epoch,
    EventTime, OperatorManifestEntry, RecoveryStatus, SinkManifestEntry, SourceManifestEntry,
    StateBackend, StateLineageKey, StreamRuntimeConfig,
    state::{ManifestTransaction, NativeRecoveryError, PreparedManifestIdentity, SelectedManifest},
};

pub(crate) use super::failure::{
    ContinuousJobOutcome, ContinuousJobState, DriverOwnership, FailureOrigin, LaunchDeliveryState,
    LaunchId, RuntimeFailure, StartFailure, StartResult, TerminalCause, runner_shutdown_failure,
};
use super::failure::{classify_failure_state, panic_message};

#[cfg(all(test, unix))]
pub(crate) use super::test_seams::configure_test_manifest_transaction;
#[cfg(test)]
pub(crate) use super::test_seams::{
    CheckpointFaultInjector, CheckpointFaultMode, CheckpointFaultPoint, CheckpointStartedTestGate,
    TerminalCommitTestSeam, TestLaunchCheckpoint, TestLaunchProbe,
};

const CONNECTOR_OPEN_TIMEOUT: Duration = Duration::from_secs(30);
const CONNECTOR_OPEN_SETTLE_TIMEOUT: Duration = Duration::from_secs(35);
const CONNECTOR_CLOSE_TIMEOUT: Duration = Duration::from_secs(5);
#[cfg(test)]
use super::registry::ABANDONED_RUNNER_WARNING;
use super::registry::{RunnerCommand, RunnerCore, RunnerRegistryState};

pub(crate) use super::checkpoint_runtime::CheckpointRuntimeSpec;
use super::checkpoint_runtime::{
    CheckpointRuntimeStorage, OpenedCheckpointRuntime, ValidatedCheckpointRuntime,
};

use super::checkpoint_status::checkpoint_protocol_error;
pub(crate) use super::checkpoint_status::{
    CheckpointFailureCategory, CheckpointStatus, CheckpointStatusHandle,
};
#[cfg(test)]
pub(crate) use super::metrics::CheckpointMetrics;

struct JobCoreState {
    owner: DriverOwnership,
    launch_delivery: LaunchDeliveryState,
    state: ContinuousJobState,
    selected_cause: Option<TerminalCause>,
    outcome: Option<Arc<ContinuousJobOutcome>>,
    start_failure: Option<StartFailure>,
}

pub(super) struct JobCore {
    launch_id: LaunchId,
    job_id: u64,
    pipeline_name: String,
    state: Mutex<JobCoreState>,
    terminal_arbiter: TerminalArbiter,
    changed: Notify,
    launch_cancel: CancellationToken,
    runner_commands: mpsc::UnboundedSender<RunnerCommand>,
    metrics: MetricsRecorder,
    status_projection: StatusProjection,
    runtime_status: Mutex<RuntimeStatus>,
    checkpoint_enabled: bool,
    sink_lifecycle_timeout: Duration,
    manual_checkpoint: Mutex<Option<CheckpointCoordinatorHandle>>,
    operation_cancel_requested: AtomicBool,
    #[cfg(test)]
    entity_work: JobEntityWorkOwner,
    #[cfg(not(test))]
    available_parallelism: usize,
    morsels: JobMorselOwner,
    sql_recovery: JobSqlRecoveryOwner,
    #[cfg(test)]
    gather_work: super::gather_work::JobGatherOwner,
    asof_loads: asof::LoadOwner,
    source_histories: source_history::HistoryOwner,
    supervision: SupervisionHome,
    #[cfg(test)]
    owned_lane_launches: Arc<AtomicU64>,
    #[cfg(test)]
    driver_abort: Mutex<Option<tokio::task::AbortHandle>>,
    #[cfg(test)]
    panic_after_prepared_report: AtomicBool,
    #[cfg(test)]
    report_publication_gate: Mutex<Option<Arc<DriverReportGate>>>,
    #[cfg(test)]
    terminal_commit_seam: Mutex<Option<TerminalCommitTestSeam>>,
    #[cfg(test)]
    launch_probe: Option<Arc<TestLaunchProbe>>,
}

#[derive(Default)]
struct RuntimeStatus {
    tasks: TaskRegistry,
    sources: BTreeMap<String, SourceProgress>,
    nodes: BTreeMap<String, OperatorProgress>,
    rolling_metrics: BTreeMap<String, RollingMetricsStore>,
    sinks: BTreeMap<String, SinkProgress>,
    sink_outputs: BTreeMap<String, String>,
    progress: Option<LiveProgressStatusHandle>,
    checkpoint: Option<CheckpointStatusHandle>,
}

impl JobCore {
    fn new(
        launch_id: LaunchId,
        job_id: u64,
        runner_commands: mpsc::UnboundedSender<RunnerCommand>,
        metrics: MetricsRecorder,
        status_projection: StatusProjection,
        checkpoint_enabled: bool,
        pipeline_name: String,
    ) -> Self {
        let sink_outputs = status_projection.sink_outputs();
        #[cfg(test)]
        let owned_lane_launches = Arc::new(AtomicU64::new(0));
        #[cfg(test)]
        let gather_work = super::gather_work::JobGatherOwner::new(job_id.to_string().into());
        #[cfg(test)]
        let morsel_workers = crate::continuous::window_sharding_tests::WINDOW_MORSEL_WIDTH
            .try_with(|probe| probe.available)
            .unwrap_or_else(|_| gather_work.parallelism());
        #[cfg(not(test))]
        let morsel_workers = {
            let hw = std::thread::available_parallelism().map_or(1, usize::from);
            tokio::runtime::Handle::try_current()
                .map_or(hw, |handle| hw.min(handle.metrics().num_workers().max(1)))
        };
        let morsels = JobMorselOwner::new(
            job_id,
            morsel_workers,
            #[cfg(test)]
            owned_lane_launches.clone(),
        );
        Self {
            launch_id,
            job_id,
            pipeline_name,
            state: Mutex::new(JobCoreState {
                owner: DriverOwnership::CoreOwned,
                launch_delivery: LaunchDeliveryState::Provisional,
                state: ContinuousJobState::Running,
                selected_cause: None,
                outcome: None,
                start_failure: None,
            }),
            terminal_arbiter: TerminalArbiter::default(),
            changed: Notify::new(),
            launch_cancel: CancellationToken::new(),
            runner_commands,
            metrics,
            status_projection,
            runtime_status: Mutex::new(RuntimeStatus {
                sink_outputs,
                ..RuntimeStatus::default()
            }),
            checkpoint_enabled,
            sink_lifecycle_timeout: CONNECTOR_CLOSE_TIMEOUT,
            manual_checkpoint: Mutex::new(None),
            operation_cancel_requested: AtomicBool::new(false),
            #[cfg(test)]
            entity_work: JobEntityWorkOwner::new(
                job_id,
                #[cfg(test)]
                owned_lane_launches.clone(),
            ),
            #[cfg(not(test))]
            available_parallelism: morsel_workers,
            morsels,
            sql_recovery: JobSqlRecoveryOwner::new(),
            #[cfg(test)]
            gather_work,
            asof_loads: asof::LoadOwner::default(),
            source_histories: source_history::HistoryOwner::default(),
            supervision: SupervisionHome::default(),
            #[cfg(test)]
            owned_lane_launches,
            #[cfg(test)]
            driver_abort: Mutex::new(None),
            #[cfg(test)]
            panic_after_prepared_report: AtomicBool::new(false),
            #[cfg(test)]
            report_publication_gate: Mutex::new(None),
            #[cfg(test)]
            terminal_commit_seam: Mutex::new(None),
            #[cfg(test)]
            launch_probe: None,
        }
    }

    fn configure_morsel_workers(&mut self, limit: Option<usize>) {
        if let Some(limit) = limit {
            self.morsels.cap_workers_before_start(limit);
        }
        #[cfg(test)]
        let _ = crate::continuous::window_sharding_tests::WINDOW_MORSEL_WIDTH.try_with(|probe| {
            probe
                .configured
                .store(self.morsels.parallelism(usize::MAX), Ordering::SeqCst);
        });
    }

    fn prepare_driver_report(&self, report: DriverReport) -> LaunchId {
        self.supervision.prepare(report);
        #[cfg(test)]
        assert!(
            !self.panic_after_prepared_report.load(Ordering::SeqCst),
            "injected panic after owned report preparation"
        );
        self.launch_id
    }

    #[cfg(test)]
    fn abort_driver_for_test(&self) {
        self.driver_abort
            .lock()
            .as_ref()
            .expect("registered job driver")
            .abort();
    }

    #[cfg(test)]
    fn panic_after_prepared_report_for_test(&self) {
        self.panic_after_prepared_report
            .store(true, Ordering::SeqCst);
    }

    #[cfg(test)]
    fn pause_report_publication_for_test(&self) -> Arc<DriverReportGate> {
        let gate = Arc::new(DriverReportGate::default());
        *self.report_publication_gate.lock() = Some(gate.clone());
        gate
    }

    fn request_cancel(&self, reaper_owned: bool) {
        self.operation_cancel_requested
            .store(true, Ordering::Release);
        self.terminal_arbiter.request_explicit_cancel();
        let cancel_launch = {
            let mut state = self.state.lock();
            if state.owner != DriverOwnership::Terminal {
                if reaper_owned {
                    state.owner = DriverOwnership::ReaperOwned;
                }
                if state.launch_delivery != LaunchDeliveryState::Claimed && reaper_owned {
                    state.launch_delivery = LaunchDeliveryState::CancelRequested;
                }
            }
            state.launch_delivery != LaunchDeliveryState::Claimed
        };
        if cancel_launch {
            self.launch_cancel.cancel();
        }
        let _ = self
            .runner_commands
            .send(RunnerCommand::Wake(self.launch_id));
        self.changed.notify_waiters();
    }

    /// Synchronously transfers a non-terminal job to runner-drop reaper
    /// ownership. The caller holds the runner registry lock, which is the
    /// linearization point shared with terminal publication.
    fn request_runner_drop_cancel(&self) -> bool {
        self.operation_cancel_requested
            .store(true, Ordering::Release);
        self.terminal_arbiter.request_explicit_cancel();
        let mut state = self.state.lock();
        if state.owner == DriverOwnership::Terminal {
            return false;
        }
        state.owner = DriverOwnership::ReaperOwned;
        let cancel_launch = state.launch_delivery != LaunchDeliveryState::Claimed;
        if cancel_launch {
            state.launch_delivery = LaunchDeliveryState::CancelRequested;
        }
        drop(state);
        if cancel_launch {
            self.launch_cancel.cancel();
        }
        let _ = self.metrics.record_abandoned_runner_drop();
        let _ = self
            .runner_commands
            .send(RunnerCommand::Wake(self.launch_id));
        self.changed.notify_waiters();
        true
    }

    fn request_shutdown(&self) {
        self.terminal_arbiter.request_graceful_shutdown();
        let mut state = self.state.lock();
        if state.state == ContinuousJobState::Running {
            state.state = ContinuousJobState::Draining;
        }
        drop(state);
        let _ = self
            .runner_commands
            .send(RunnerCommand::Wake(self.launch_id));
        self.changed.notify_waiters();
    }

    fn request_deadline(&self) {
        self.operation_cancel_requested
            .store(true, Ordering::Release);
        self.terminal_arbiter.request_deadline();
        let _ = self
            .runner_commands
            .send(RunnerCommand::Wake(self.launch_id));
        self.changed.notify_waiters();
    }

    #[cfg(test)]
    fn install_terminal_commit_seam(
        &self,
    ) -> (
        tokio::sync::oneshot::Receiver<()>,
        tokio::sync::oneshot::Sender<()>,
    ) {
        let (reached_tx, reached_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = tokio::sync::oneshot::channel();
        let previous = self
            .terminal_commit_seam
            .lock()
            .replace(TerminalCommitTestSeam {
                reached: reached_tx,
                release: release_rx,
            });
        assert!(
            previous.is_none(),
            "only one terminal commit seam may be active"
        );
        (reached_rx, release_tx)
    }

    #[cfg(test)]
    async fn pause_before_terminal_commit(&self) {
        let seam = self.terminal_commit_seam.lock().take();
        if let Some(seam) = seam {
            let _ = seam.reached.send(());
            let _ = seam.release.await;
        }
    }
}

pub(crate) struct ContinuousJob {
    core: Arc<JobCore>,
    _ownership: JobOwnershipToken,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct SourceStatus {
    pub(crate) replayable: bool,
    pub(crate) latest_observed_order: Option<Vec<u8>>,
    pub(crate) durable_order: Option<Vec<u8>>,
    pub(crate) next_sequence: Option<u64>,
    pub(crate) ended: bool,
    pub(crate) last_watermark: Option<EventTime>,
}

impl From<SourceProgressSnapshot> for SourceStatus {
    fn from(progress: SourceProgressSnapshot) -> Self {
        Self {
            replayable: progress.replayable,
            latest_observed_order: progress
                .latest_observed_cursor
                .map(|cursor| cursor.order().to_vec()),
            durable_order: progress
                .durable_cursor
                .map(|cursor| cursor.order().to_vec()),
            next_sequence: progress.next_sequence,
            ended: progress.ended,
            last_watermark: progress.last_watermark,
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct OperatorStatus {
    pub(crate) input_batches: u64,
    pub(crate) fully_fanned_out_batches: u64,
    pub(crate) datafusion_runtime_created: bool,
    pub(crate) on_end_calls: u64,
    pub(crate) ended: bool,
    pub(crate) late_rows: u64,
    pub(crate) affected_batches: u64,
    pub(crate) max_lateness_micros: Option<u64>,
    pub(crate) null_event_time_rows: u64,
    pub(crate) null_event_time_batches: u64,
    pub(crate) stream_join: Option<crate::StreamJoinStatus>,
    pub(crate) stream_asof_join: Option<crate::StreamAsofJoinStatus>,
}

impl From<OperatorProgressSnapshot> for OperatorStatus {
    fn from(progress: OperatorProgressSnapshot) -> Self {
        Self {
            input_batches: progress.input_batches,
            fully_fanned_out_batches: progress.fully_fanned_out_batches,
            datafusion_runtime_created: progress.datafusion_runtime_created,
            on_end_calls: progress.on_end_calls,
            ended: progress.ended,
            late_rows: progress.late_rows,
            affected_batches: progress.affected_batches,
            max_lateness_micros: progress.max_lateness_micros,
            null_event_time_rows: progress.null_event_time_rows,
            null_event_time_batches: progress.null_event_time_batches,
            stream_join: progress.stream_join,
            stream_asof_join: progress.stream_asof_join,
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct SinkStatus {
    pub(crate) delivered_batches: u64,
    pub(crate) delivered_rows: u64,
    pub(crate) delivered_bytes: u64,
    pub(crate) ended: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ContinuousJobStatus {
    pub(crate) job_id: u64,
    pub(crate) state: ContinuousJobState,
    pub(crate) terminal_cause: Option<TerminalCause>,
    pub(crate) tasks: BTreeMap<TaskId, TaskStatus>,
    pub(crate) edges: BTreeMap<String, ChannelMetrics>,
    pub(crate) sources: BTreeMap<String, SourceStatus>,
    pub(crate) nodes: BTreeMap<String, OperatorStatus>,
    pub(crate) sinks: BTreeMap<String, SinkStatus>,
    pub(crate) progress: Option<LiveProgressEvidence>,
    pub(crate) checkpoint: Option<CheckpointStatus>,
    pub(crate) metrics: M2MetricsSnapshot,
}

impl std::fmt::Debug for ContinuousJob {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ContinuousJob")
            .field("job_id", &self.core.job_id)
            .field("state", &self.core.state.lock().state)
            .finish_non_exhaustive()
    }
}

struct JobOwnershipToken {
    core: Arc<JobCore>,
}

impl Drop for JobOwnershipToken {
    fn drop(&mut self) {
        self.core.request_cancel(true);
    }
}

impl ContinuousJob {
    pub(crate) fn id(&self) -> u64 {
        self.core.job_id
    }

    pub(crate) fn rolling_metrics(&self) -> BTreeMap<String, crate::RollingMetrics> {
        self.core
            .runtime_status
            .lock()
            .rolling_metrics
            .iter()
            .map(|(id, store)| (id.clone(), store.snapshot()))
            .collect()
    }

    /// Collects the payload-free status of every Join node, keyed by node ID.
    pub(crate) fn stream_join_status(&self) -> BTreeMap<String, crate::StreamJoinStatus> {
        let runtime = self.core.runtime_status.lock();
        runtime
            .nodes
            .iter()
            .filter_map(|(id, progress)| {
                progress
                    .snapshot()
                    .stream_join
                    .map(|status| (id.clone(), status))
            })
            .collect()
    }

    /// Collects independent ASOF diagnostics without changing inner Join status.
    pub(crate) fn stream_asof_join_status(&self) -> BTreeMap<String, crate::StreamAsofJoinStatus> {
        self.core
            .runtime_status
            .lock()
            .nodes
            .iter()
            .filter_map(|(id, progress)| {
                progress
                    .snapshot()
                    .stream_asof_join
                    .map(|status| (id.clone(), status))
            })
            .collect()
    }

    pub(crate) fn status(&self) -> ContinuousJobStatus {
        let (state, terminal_cause) = {
            let state = self.core.state.lock();
            (state.state, state.selected_cause.clone())
        };
        let metrics = self.core.metrics.snapshot();
        let runtime = self.core.runtime_status.lock();
        let tasks = runtime.tasks.snapshot();
        let sources = runtime
            .sources
            .iter()
            .map(|(id, progress)| (id.clone(), progress.snapshot().into()))
            .collect();
        let nodes = runtime
            .nodes
            .iter()
            .map(|(id, progress)| (id.clone(), progress.snapshot().into()))
            .collect();
        let sinks = metrics
            .sinks
            .iter()
            .map(|(metric_id, sink_metrics)| {
                let ended = runtime
                    .sink_outputs
                    .get(metric_id)
                    .and_then(|output_id| runtime.sinks.get(output_id))
                    .is_some_and(|progress| progress.snapshot().ended);
                (
                    metric_id.clone(),
                    SinkStatus {
                        delivered_batches: sink_metrics.delivered_batches,
                        delivered_rows: sink_metrics.delivered_rows,
                        delivered_bytes: sink_metrics.delivered_bytes,
                        ended,
                    },
                )
            })
            .collect();
        let edges = metrics
            .edges
            .iter()
            .map(|(id, edge)| (id.clone(), edge.channel.clone()))
            .collect();
        let progress = runtime
            .progress
            .as_ref()
            .map(LiveProgressStatusHandle::snapshot);
        let checkpoint = runtime
            .checkpoint
            .as_ref()
            .map(CheckpointStatusHandle::snapshot);
        ContinuousJobStatus {
            job_id: self.core.job_id,
            state,
            terminal_cause,
            tasks,
            edges,
            sources,
            nodes,
            sinks,
            progress,
            checkpoint,
            metrics,
        }
    }

    pub(crate) fn public_status(&self) -> JobStatus {
        self.core.status_projection.project(&self.status())
    }

    #[cfg(test)]
    pub(crate) fn status_with_checkpoint_metrics_for_test(&self) -> (JobStatus, CheckpointMetrics) {
        let status = self.status();
        let public_status = self.core.status_projection.project(&status);
        (public_status, status.metrics.checkpoints)
    }

    pub(crate) fn state(&self) -> ContinuousJobState {
        self.core.state.lock().state
    }

    pub(crate) fn driver_owner(&self) -> DriverOwnership {
        self.core.state.lock().owner
    }

    pub(crate) fn wait(&self) -> OutcomeObserver {
        OutcomeObserver::new(Arc::clone(&self.core))
    }

    pub(crate) async fn trigger_checkpoint(&self) -> crate::Result<Epoch> {
        if !self.core.checkpoint_enabled {
            return Err(CalcFlowError::InvalidArgument {
                field: "runtime.checkpoint".into(),
                message: "manual checkpoints require a checkpoint runtime".into(),
            });
        }
        let coordinator = loop {
            let changed = self.core.changed.notified();
            if let Some(coordinator) = self.core.manual_checkpoint.lock().clone() {
                break coordinator;
            }
            if let Some(outcome) = self.core.state.lock().outcome.clone() {
                return Err(manual_checkpoint_terminal_error(
                    self.core.job_id,
                    &self.core.pipeline_name,
                    &outcome,
                ));
            }
            changed.await;
        };
        let result = coordinator.request_manual().await?.await;
        if matches!(&result, Err(CalcFlowError::Cancelled { .. })) {
            let outcome = self.wait().await;
            if !matches!(
                outcome.cause,
                TerminalCause::ExplicitCancel | TerminalCause::DeadlineExceeded
            ) {
                let status = self.status();
                if let Some(error) = super::projection::project_manual_terminal_outcome(
                    self.core.job_id,
                    &outcome,
                    status.checkpoint.as_ref(),
                ) {
                    return Err(CalcFlowError::Streaming(error));
                }
            }
        }
        let epoch = result?;
        self.await_checkpoint_settlement(epoch).await?;
        Ok(epoch)
    }

    async fn await_checkpoint_settlement(&self, epoch: Epoch) -> crate::Result<()> {
        loop {
            let settled = self.status().checkpoint.is_some_and(|checkpoint| {
                checkpoint
                    .last_completed_epoch
                    .is_some_and(|completed| completed >= epoch)
            });
            if settled {
                return Ok(());
            }
            if let Some(outcome) = self.core.state.lock().outcome.clone() {
                return Err(manual_checkpoint_terminal_error(
                    self.core.job_id,
                    &self.core.pipeline_name,
                    &outcome,
                ));
            }
            tokio::task::yield_now().await;
        }
    }

    pub(crate) fn shutdown(&self) -> OutcomeObserver {
        self.core.request_shutdown();
        OutcomeObserver::new(Arc::clone(&self.core))
    }

    pub(crate) fn cancel(&self) -> OutcomeObserver {
        self.core.request_cancel(false);
        OutcomeObserver::new(Arc::clone(&self.core))
    }
}

fn manual_checkpoint_terminal_error(
    job_id: u64,
    pipeline_name: &str,
    outcome: &ContinuousJobOutcome,
) -> CalcFlowError {
    match outcome.state {
        ContinuousJobState::Cancelled => CalcFlowError::Cancelled {
            run_id: format!("streaming-job-{job_id}"),
        },
        ContinuousJobState::RecoveryRequired => CalcFlowError::RecoveryRequired {
            pipeline_name: pipeline_name.into(),
            message: "job terminated while the manual checkpoint was pending".into(),
        },
        _ => CalcFlowError::Internal {
            message: format!(
                "streaming job {job_id} terminated before the manual checkpoint completed"
            ),
        },
    }
}

pub(crate) struct OutcomeObserver {
    inner: Pin<Box<dyn Future<Output = Arc<ContinuousJobOutcome>> + Send>>,
}

impl OutcomeObserver {
    fn new(core: Arc<JobCore>) -> Self {
        Self {
            inner: Box::pin(async move {
                loop {
                    let notified = core.changed.notified();
                    if let Some(outcome) = core.state.lock().outcome.clone() {
                        return outcome;
                    }
                    notified.await;
                }
            }),
        }
    }
}

impl Future for OutcomeObserver {
    type Output = Arc<ContinuousJobOutcome>;

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        self.inner.as_mut().poll(context)
    }
}

pub(crate) struct StartObserver {
    inner: Pin<Box<dyn Future<Output = StartResult<ContinuousJob>> + Send>>,
    core: Option<Arc<JobCore>>,
    delivered: Arc<AtomicBool>,
}

impl StartObserver {
    fn ready(result: StartResult<ContinuousJob>) -> Self {
        Self {
            inner: Box::pin(std::future::ready(result)),
            core: None,
            delivered: Arc::new(AtomicBool::new(true)),
        }
    }

    fn observe(core: Arc<JobCore>) -> Self {
        let delivered = Arc::new(AtomicBool::new(false));
        let delivered_in_future = Arc::clone(&delivered);
        let observed_core = Arc::clone(&core);
        let inner = Box::pin(async move {
            loop {
                let notified = observed_core.changed.notified();
                let action = {
                    let mut state = observed_core.state.lock();
                    match state.launch_delivery {
                        LaunchDeliveryState::ReadyUnclaimed => {
                            state.launch_delivery = LaunchDeliveryState::Claimed;
                            state.owner = DriverOwnership::Driving;
                            Some(Ok(()))
                        }
                        LaunchDeliveryState::Failed => Some(Err(state
                            .start_failure
                            .clone()
                            .expect("failed launch has error"))),
                        LaunchDeliveryState::CancelRequested
                            if state.owner == DriverOwnership::Terminal =>
                        {
                            Some(Err(cancelled_start_failure(observed_core.job_id)))
                        }
                        _ => None,
                    }
                };
                match action {
                    Some(Ok(())) => {
                        delivered_in_future.store(true, Ordering::Release);
                        observed_core.changed.notify_waiters();
                        return Ok(ContinuousJob {
                            core: Arc::clone(&observed_core),
                            _ownership: JobOwnershipToken {
                                core: Arc::clone(&observed_core),
                            },
                        });
                    }
                    Some(Err(error)) => return Err(error),
                    None => notified.await,
                }
            }
        });
        Self {
            inner,
            core: Some(core),
            delivered,
        }
    }
}

impl Future for StartObserver {
    type Output = StartResult<ContinuousJob>;

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        self.inner.as_mut().poll(context)
    }
}

impl Drop for StartObserver {
    fn drop(&mut self) {
        if !self.delivered.load(Ordering::Acquire)
            && let Some(core) = &self.core
        {
            core.request_cancel(true);
        }
    }
}

fn cancelled_start_failure(job_id: u64) -> StartFailure {
    StartFailure {
        primary: Arc::new(RuntimeFailure {
            origin: FailureOrigin::Preflight,
            error: CalcFlowError::Cancelled {
                run_id: job_id.to_string(),
            },
        }),
        diagnostic_id: None,
        cleanup_failures: Vec::new(),
    }
}

#[derive(Clone, Debug)]
pub(crate) struct RunnerDiagnosticRecord {
    pub(crate) id: u64,
    pub(crate) launch_id: LaunchId,
    pub(crate) cleanup_failures: Vec<Arc<RuntimeFailure>>,
    pub(crate) failures_truncated: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct RunnerDiagnosticsSnapshot {
    pub(crate) records: Vec<Arc<RunnerDiagnosticRecord>>,
    pub(crate) truncated_records: u64,
    pub(crate) diagnostics_overflowed: bool,
}

#[derive(Default)]
struct RunnerDiagnosticsState {
    records: VecDeque<Arc<RunnerDiagnosticRecord>>,
    next_id: u64,
    truncated_records: u64,
    diagnostics_overflowed: bool,
}

#[derive(Default)]
pub(super) struct RunnerDiagnostics(Mutex<RunnerDiagnosticsState>);

impl RunnerDiagnostics {
    fn record(&self, launch_id: LaunchId, mut failures: Vec<Arc<RuntimeFailure>>) -> Option<u64> {
        if failures.is_empty() {
            return None;
        }
        failures.sort_by(|left, right| left.origin.cmp(&right.origin));
        let failures_truncated = failures.len() > 64;
        failures.truncate(64);
        let mut state = self.0.lock();
        let id = state.next_id;
        match state.next_id.checked_add(1) {
            Some(next) => state.next_id = next,
            None => state.diagnostics_overflowed = true,
        }
        if state.records.len() == 64 {
            state.records.pop_front();
            state.truncated_records = state.truncated_records.saturating_add(1);
        }
        state.records.push_back(Arc::new(RunnerDiagnosticRecord {
            id,
            launch_id,
            cleanup_failures: failures,
            failures_truncated,
        }));
        Some(id)
    }

    fn snapshot(&self) -> RunnerDiagnosticsSnapshot {
        let state = self.0.lock();
        RunnerDiagnosticsSnapshot {
            records: state.records.iter().cloned().collect(),
            truncated_records: state.truncated_records,
            diagnostics_overflowed: state.diagnostics_overflowed,
        }
    }
}

pub(crate) struct ContinuousRunner {
    core: Arc<RunnerCore>,
}

#[cfg(test)]
#[derive(Clone)]
pub(crate) struct RunnerLifecycleProbe {
    core: Arc<RunnerCore>,
}

#[cfg(test)]
impl RunnerLifecycleProbe {
    pub(crate) fn registry_counts(&self) -> (usize, usize) {
        let registry = self.core.registry.lock();
        (registry.live_jobs.len(), registry.reaper_jobs.len())
    }

    pub(crate) fn is_finished(&self) -> bool {
        self.core.closed.load(Ordering::Acquire) && self.core.driver.lock().is_none()
    }

    pub(crate) async fn join(&self) -> crate::Result<()> {
        RunnerShutdownObserver::new(Arc::clone(&self.core)).await
    }
}

/// Crate-private one-shot ownership boundary used by the public continuous facade.
pub(crate) struct OneShotContinuousRunner {
    runner: ContinuousRunner,
}

pub(crate) struct OneShotStartObserver {
    inner: Pin<Box<dyn Future<Output = StartResult<OwningContinuousJob>> + Send>>,
}

impl OneShotContinuousRunner {
    pub(crate) fn new() -> Self {
        Self {
            runner: ContinuousRunner::new_one_shot(),
        }
    }

    pub(crate) fn cleanup_observer(&self) -> RunnerShutdownObserver {
        RunnerShutdownObserver::new(Arc::clone(&self.runner.core))
    }

    pub(crate) fn start(self, spec: ContinuousJobSpec) -> OneShotStartObserver {
        let runner = self.runner;
        let start = runner.start(spec);
        OneShotStartObserver::new(runner, start)
    }

    pub(crate) fn start_with_config(
        self,
        spec: ContinuousJobSpec,
        config: StreamRuntimeConfig,
    ) -> OneShotStartObserver {
        let runner = self.runner;
        let start = runner.start_with_config(spec, config);
        OneShotStartObserver::new(runner, start)
    }

    pub(crate) fn start_checkpointed(
        self,
        spec: ContinuousJobSpec,
        checkpoint: ManagedCheckpointRuntime,
    ) -> OneShotStartObserver {
        self.start_checkpointed_with_config(spec, checkpoint, StreamRuntimeConfig::default())
    }

    pub(crate) fn start_checkpointed_with_config(
        self,
        spec: ContinuousJobSpec,
        checkpoint: ManagedCheckpointRuntime,
        config: StreamRuntimeConfig,
    ) -> OneShotStartObserver {
        let runner = self.runner;
        let start = match CheckpointRuntimeSpec::managed(checkpoint, config) {
            Ok(checkpoint) => runner.start_checkpointed(spec, checkpoint),
            Err(error) => preflight_error_observer(error),
        };
        OneShotStartObserver::new(runner, start)
    }

    #[cfg(test)]
    pub(crate) fn start_checkpointed_with_config_and_fault(
        self,
        spec: ContinuousJobSpec,
        checkpoint: ManagedCheckpointRuntime,
        config: StreamRuntimeConfig,
        point: CheckpointFaultPoint,
        mode: CheckpointFaultMode,
    ) -> OneShotStartObserver {
        let runner = self.runner;
        let start = match CheckpointRuntimeSpec::managed(checkpoint, config) {
            Ok(checkpoint) => runner.start_checkpointed(spec, checkpoint.with_fault(point, mode)),
            Err(error) => preflight_error_observer(error),
        };
        OneShotStartObserver::new(runner, start)
    }

    #[cfg(test)]
    pub(crate) fn start_checkpointed_with_config_and_fault_probe(
        self,
        spec: ContinuousJobSpec,
        checkpoint: ManagedCheckpointRuntime,
        config: StreamRuntimeConfig,
        point: CheckpointFaultPoint,
        mode: CheckpointFaultMode,
    ) -> (OneShotStartObserver, CheckpointFaultInjector) {
        let runner = self.runner;
        let (start, probe) = match CheckpointRuntimeSpec::managed(checkpoint, config) {
            Ok(checkpoint) => {
                let (checkpoint, probe) = checkpoint.with_fault_probe(point, mode);
                (runner.start_checkpointed(spec, checkpoint), probe)
            }
            Err(error) => (
                preflight_error_observer(error),
                CheckpointFaultInjector::armed(point, mode),
            ),
        };
        (OneShotStartObserver::new(runner, start), probe)
    }

    #[cfg(test)]
    fn panic_lifecycle_after_shutdown_for_test(&self) {
        self.runner
            .core
            .panic_lifecycle_after_shutdown
            .store(true, Ordering::Release);
    }
}

impl OneShotStartObserver {
    fn new(mut runner: ContinuousRunner, start: StartObserver) -> Self {
        Self {
            inner: Box::pin(async move {
                match start.await {
                    Ok(job) => Ok(OwningContinuousJob::new(job, runner)),
                    Err(mut failure) => {
                        if let Err(error) = runner.shutdown().await {
                            failure
                                .cleanup_failures
                                .push(runner_shutdown_failure(error));
                        }
                        Err(failure)
                    }
                }
            }),
        }
    }
}

impl Future for OneShotStartObserver {
    type Output = StartResult<OwningContinuousJob>;

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        self.inner.as_mut().poll(context)
    }
}

impl ContinuousRunner {
    pub(crate) fn new() -> Self {
        Self::new_with_stop_after_first_job(false)
    }

    fn new_one_shot() -> Self {
        Self::new_with_stop_after_first_job(true)
    }

    fn new_with_stop_after_first_job(stop_after_first_job: bool) -> Self {
        let (commands, receiver) = mpsc::unbounded_channel();
        let core = Arc::new(RunnerCore {
            commands,
            root_cancel: CancellationToken::new(),
            stop_after_first_job,
            registry: Mutex::new(RunnerRegistryState {
                provisional: None,
                live_jobs: BTreeMap::new(),
                reaper_jobs: BTreeSet::new(),
                pending_start: None,
                shutting_down: false,
            }),
            driver: Mutex::new(None),
            diagnostics: RunnerDiagnostics::default(),
            next_launch_id: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            changed: Notify::new(),
            #[cfg(test)]
            abandonment_warnings: AtomicU64::new(0),
            #[cfg(test)]
            next_launch_probe: Mutex::new(None),
            #[cfg(test)]
            panic_lifecycle_after_shutdown: AtomicBool::new(false),
        });
        let driver = tokio::spawn(runner_lifecycle(Arc::clone(&core), receiver));
        *core.driver.lock() = Some(driver);
        Self { core }
    }

    pub(crate) fn diagnostics(&self) -> RunnerDiagnosticsSnapshot {
        self.core.diagnostics.snapshot()
    }

    #[cfg(test)]
    pub(crate) fn registry_counts(&self) -> (usize, usize) {
        let registry = self.core.registry.lock();
        (registry.live_jobs.len(), registry.reaper_jobs.len())
    }

    #[cfg(test)]
    pub(crate) fn lifecycle_probe(&self) -> RunnerLifecycleProbe {
        RunnerLifecycleProbe {
            core: Arc::clone(&self.core),
        }
    }

    pub(crate) fn start(&self, spec: ContinuousJobSpec) -> StartObserver {
        let config = StreamRuntimeConfig {
            checkpointing: false,
            checkpoint_timeout: CONNECTOR_CLOSE_TIMEOUT,
            edge_budget: spec.edge_budget,
            ..StreamRuntimeConfig::default()
        };
        self.start_with_config(spec, config)
    }

    pub(crate) fn start_with_config(
        &self,
        mut spec: ContinuousJobSpec,
        config: StreamRuntimeConfig,
    ) -> StartObserver {
        spec.edge_budget = config.edge_budget;
        self.start_internal(spec, None, config)
    }

    pub(crate) fn start_checkpointed(
        &self,
        spec: ContinuousJobSpec,
        checkpoint: CheckpointRuntimeSpec,
    ) -> StartObserver {
        let config = checkpoint.config;
        self.start_internal(spec, Some(checkpoint), config)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "preflight, registration, and ownership publication form one synchronous launch transaction"
    )]
    fn start_internal(
        &self,
        mut spec: ContinuousJobSpec,
        checkpoint: Option<CheckpointRuntimeSpec>,
        config: StreamRuntimeConfig,
    ) -> StartObserver {
        #[cfg(test)]
        let launch_probe = self.core.next_launch_probe.lock().take();
        if let Err(error) = config.validate() {
            return preflight_error_observer(error);
        }
        if config.checkpointing != checkpoint.is_some() {
            return preflight_error_observer(CalcFlowError::InvalidArgument {
                field: "checkpointing".into(),
                message: "must match the runner's checkpoint storage mode".into(),
            });
        }
        spec.context = spec
            .context
            .with_checkpointing(config.checkpointing)
            .with_checkpoint_inflight_limit(config.checkpoint_inflight_max_bytes);
        if let Err(error) = spec.plan.set_sql_budgets(&config) {
            return preflight_error_observer(error);
        }
        let runtime_config_hash = match checkpoint.as_ref() {
            Some(checkpoint) => match spec.plan.runtime_config_hash(&checkpoint.config) {
                Ok(hash) => Some(hash),
                Err(error) => return preflight_error_observer(error),
            },
            None => None,
        };
        let mut validated = match preflight_job(spec) {
            Ok(validated) => validated,
            Err(error) => {
                return StartObserver::ready(Err(StartFailure {
                    primary: Arc::new(RuntimeFailure {
                        origin: FailureOrigin::Preflight,
                        error,
                    }),
                    diagnostic_id: None,
                    cleanup_failures: Vec::new(),
                }));
            }
        };
        if checkpoint.is_none()
            && let Some(output_id) =
                validated
                    .plan
                    .requirements
                    .delivery
                    .iter()
                    .find_map(|(output_id, guarantee)| {
                        (*guarantee == crate::DeliveryGuarantee::ExactlyOnce)
                            .then_some(output_id.as_str())
                    })
        {
            return preflight_error_observer(CalcFlowError::InvalidArgument {
                field: format!("requirements.delivery.{output_id}"),
                message: "exactly-once delivery requires a checkpoint runtime".into(),
            });
        }
        if checkpoint.is_none() {
            if let Err(error) = validate_checkpoint_disabled_job(&validated) {
                return preflight_error_observer(error);
            }
            for proof in validated.delivery_proofs.values_mut() {
                proof.effective = crate::DeliveryGuarantee::BestEffort;
            }
        }
        if checkpoint.is_some()
            && let Err(error) = validate_checkpoint_operator_capabilities(&validated.plan)
        {
            return preflight_error_observer(error);
        }
        let checkpoint = match checkpoint {
            Some(spec) => {
                let identity = match checkpoint_identity(
                    &validated,
                    runtime_config_hash.expect("checkpoint configuration was hashed"),
                ) {
                    Ok(identity) => identity,
                    Err(error) => return preflight_error_observer(error),
                };
                Some(Box::new(ValidatedCheckpointRuntime { spec, identity }))
            }
            None => None,
        };
        let Ok(launch_id) =
            self.core
                .next_launch_id
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |value| {
                    value.checked_add(1)
                })
        else {
            return StartObserver::ready(Err(StartFailure {
                primary: Arc::new(RuntimeFailure {
                    origin: FailureOrigin::Preflight,
                    error: CalcFlowError::Internal {
                        message: "streaming launch ID space is exhausted".into(),
                    },
                }),
                diagnostic_id: None,
                cleanup_failures: Vec::new(),
            }));
        };
        let launch_id = LaunchId::new(launch_id);
        let job_id = validated.context.job_id();
        let status_projection = StatusProjection::new(&validated);
        let metrics = metrics_for_job(&validated);
        let mut core = JobCore {
            sink_lifecycle_timeout: config.checkpoint_timeout,
            ..JobCore::new(
                launch_id,
                job_id,
                self.core.commands.clone(),
                metrics,
                status_projection,
                checkpoint.is_some(),
                validated.plan.name.clone(),
            )
        };
        core.configure_morsel_workers(validated.morsel_worker_limit);
        #[cfg(test)]
        let core = JobCore {
            launch_probe,
            ..core
        };
        let core = Arc::new(core);
        {
            let mut registry = self.core.registry.lock();
            if registry.shutting_down {
                return conflict_observer("runner is shutting down");
            }
            let has_non_reaper_live = registry
                .live_jobs
                .values()
                .any(|job| job.state.lock().owner != DriverOwnership::ReaperOwned);
            let has_non_reaper_provisional = registry.provisional.is_some_and(|launch_id| {
                registry
                    .live_jobs
                    .get(&launch_id)
                    .is_some_and(|job| job.state.lock().owner != DriverOwnership::ReaperOwned)
            });
            if has_non_reaper_provisional || has_non_reaper_live || registry.pending_start.is_some()
            {
                return conflict_observer("active");
            }
            if registry.live_jobs.is_empty() && registry.reaper_jobs.is_empty() {
                registry.provisional = Some(launch_id);
            } else {
                registry.pending_start = Some(launch_id);
            }
            registry.live_jobs.insert(launch_id, Arc::clone(&core));
        }
        if self
            .core
            .commands
            .send(RunnerCommand::Start {
                launch_id,
                core: Arc::clone(&core),
                job: Box::new(validated),
                checkpoint,
            })
            .is_err()
        {
            return StartObserver::ready(Err(StartFailure {
                primary: Arc::new(RuntimeFailure {
                    origin: FailureOrigin::Preflight,
                    error: CalcFlowError::Internal {
                        message: "streaming runner lifecycle driver is unavailable".into(),
                    },
                }),
                diagnostic_id: None,
                cleanup_failures: Vec::new(),
            }));
        }
        StartObserver::observe(core)
    }

    #[cfg(test)]
    fn start_with_test_launch_probe(
        &self,
        spec: ContinuousJobSpec,
        probe: Arc<TestLaunchProbe>,
    ) -> StartObserver {
        let previous = self.core.next_launch_probe.lock().replace(probe);
        assert!(
            previous.is_none(),
            "test launch probe slot was already occupied"
        );
        self.start(spec)
    }

    pub(crate) fn shutdown(&mut self) -> RunnerShutdownObserver {
        {
            let mut registry = self.core.registry.lock();
            if !registry.shutting_down {
                registry.shutting_down = true;
                let _ = self.core.commands.send(RunnerCommand::Shutdown);
            }
        }
        RunnerShutdownObserver::new(Arc::clone(&self.core))
    }
}

fn validate_checkpoint_operator_capabilities(plan: &StreamRuntimePlanParts) -> crate::Result<()> {
    for node in &plan.nodes {
        let operator_id = node.operator_id.as_str();
        match node.checkpoint_capability {
            OperatorCheckpointCapability::Stateless => {}
            OperatorCheckpointCapability::CheckpointedStateful { state_version }
                if state_version > 0 => {}
            OperatorCheckpointCapability::CheckpointedStateful { .. } => {
                return Err(CalcFlowError::InvalidArgument {
                    field: format!("operators.{operator_id}.checkpoint_capability"),
                    message: "checkpoint state version must be greater than zero".into(),
                });
            }
            OperatorCheckpointCapability::Unproven => {
                return Err(CalcFlowError::InvalidArgument {
                    field: format!("operators.{operator_id}.checkpoint_capability"),
                    message: "operator checkpoint capability is unproven".into(),
                });
            }
        }
    }
    Ok(())
}

fn metrics_for_job(job: &ValidatedContinuousJob) -> MetricsRecorder {
    let sink_metric_ids = job
        .sinks
        .iter()
        .flat_map(|(output_id, sinks)| {
            sinks
                .iter()
                .map(move |sink| sink_metric_id(output_id, sink.sink_id.as_str()))
        })
        .collect::<Vec<_>>();
    MetricsRecorder::new(
        job.plan
            .edges
            .iter()
            .map(|(edge_id, edge)| (edge_id.clone(), edge.budget)),
        job.plan.source_routes.keys().cloned(),
        job.plan.nodes.iter().map(|node| node.node_id.clone()),
        sink_metric_ids,
    )
}

impl Drop for ContinuousRunner {
    fn drop(&mut self) {
        if !self.core.closed.load(Ordering::Acquire) {
            warn_abandoned_runner_drop(&self.core);
            let mut registry = self.core.registry.lock();
            self.core.root_cancel.cancel();
            registry.shutting_down = true;
            let live_jobs = registry
                .live_jobs
                .iter()
                .map(|(launch_id, job)| (*launch_id, Arc::clone(job)))
                .collect::<Vec<_>>();
            for (launch_id, job) in live_jobs {
                if job.request_runner_drop_cancel() {
                    registry.reaper_jobs.insert(launch_id);
                }
            }
            drop(registry);
            let _ = self.core.commands.send(RunnerCommand::Shutdown);
        }
    }
}

fn warn_abandoned_runner_drop(core: &RunnerCore) {
    tracing::warn!(
        target: "calc_flow::runtime::streaming",
        event = "abandoned_runner_drop",
        "continuous runner dropped before shutdown completed; cancellation requested"
    );
    #[cfg(test)]
    core.abandonment_warnings.fetch_add(1, Ordering::SeqCst);
    #[cfg(not(test))]
    let _ = core;
}

fn conflict_observer(key: &str) -> StartObserver {
    StartObserver::ready(Err(StartFailure {
        primary: Arc::new(RuntimeFailure {
            origin: FailureOrigin::Preflight,
            error: CalcFlowError::Conflict {
                resource: "streaming job".into(),
                key: key.into(),
            },
        }),
        diagnostic_id: None,
        cleanup_failures: Vec::new(),
    }))
}

fn preflight_error_observer(error: CalcFlowError) -> StartObserver {
    StartObserver::ready(Err(StartFailure {
        primary: Arc::new(RuntimeFailure {
            origin: FailureOrigin::Preflight,
            error,
        }),
        diagnostic_id: None,
        cleanup_failures: Vec::new(),
    }))
}

fn validate_checkpoint_disabled_job(job: &ValidatedContinuousJob) -> crate::Result<()> {
    for (output_id, sinks) in &job.sinks {
        for sink in sinks {
            if !sink.binding.is_ordinary() {
                return Err(CalcFlowError::InvalidArgument {
                    field: format!("sinks.{output_id}.{}.delivery", sink.sink_id),
                    message: "epoch-based sink delivery requires a checkpoint runtime".into(),
                });
            }
        }
    }
    for (source_id, source) in &job.sources {
        if source.history_spec().is_some() {
            return Err(CalcFlowError::InvalidArgument {
                field: format!("sources.{source_id}.history"),
                message: "immutable history requires managed checkpoint storage".into(),
            });
        }
    }
    Ok(())
}

fn checkpoint_identity(
    job: &ValidatedContinuousJob,
    runtime_config_hash: String,
) -> crate::Result<PreparedManifestIdentity> {
    let mut sink_outputs = BTreeMap::<String, String>::new();
    for (output_id, sinks) in &job.sinks {
        for sink in sinks {
            if let Some(previous_output) =
                sink_outputs.insert(sink.sink_id.to_string(), output_id.clone())
            {
                return Err(CalcFlowError::InvalidArgument {
                    field: format!("sinks.{}", sink.sink_id),
                    message: format!(
                        "sink ID is bound to more than one output: {previous_output:?} and {output_id:?}"
                    ),
                });
            }
        }
    }
    Ok(PreparedManifestIdentity::new(
        &job.plan.name,
        &job.plan.fingerprint,
        runtime_config_hash,
        job.plan.source_routes.keys().map(String::as_str),
        job.plan.nodes.iter().map(|node| node.operator_id.as_str()),
        sink_outputs.keys().map(String::as_str),
        job.static_inputs.digests.clone(),
    ))
}

pub(crate) struct RunnerShutdownObserver {
    core: Arc<RunnerCore>,
    closed: Pin<Box<dyn Future<Output = ()> + Send>>,
    closed_observed: bool,
}

impl RunnerShutdownObserver {
    fn new(core: Arc<RunnerCore>) -> Self {
        let observed_core = Arc::clone(&core);
        Self {
            core,
            closed: Box::pin(async move {
                loop {
                    let notified = observed_core.changed.notified();
                    if observed_core.closed.load(Ordering::Acquire) {
                        return;
                    }
                    notified.await;
                }
            }),
            closed_observed: false,
        }
    }
}

impl Future for RunnerShutdownObserver {
    type Output = crate::Result<()>;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if !this.closed_observed {
            if this.closed.as_mut().poll(context).is_pending() {
                return Poll::Pending;
            }
            this.closed_observed = true;
        }
        let mut driver = this.core.driver.lock();
        let Some(lifecycle) = driver.as_mut() else {
            return Poll::Ready(Ok(()));
        };
        match Pin::new(lifecycle).poll(context) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(joined) => {
                driver.take();
                Poll::Ready(joined.map_err(|error| CalcFlowError::Internal {
                    message: format!("runner lifecycle driver join failed: {error}"),
                }))
            }
        }
    }
}

struct PendingStart {
    launch_id: LaunchId,
    core: Arc<JobCore>,
    job: Box<ValidatedContinuousJob>,
    checkpoint: Option<Box<ValidatedCheckpointRuntime>>,
}

async fn runner_lifecycle(
    runner_core: Arc<RunnerCore>,
    mut commands: mpsc::UnboundedReceiver<RunnerCommand>,
) {
    let mut drivers = JoinSet::new();
    let mut active: Option<LaunchId> = None;
    let mut pending: Option<PendingStart> = None;
    let mut shutting_down = false;
    loop {
        if shutting_down
            && active.is_none()
            && pending.is_none()
            && runner_core.registry.lock().live_jobs.is_empty()
        {
            break;
        }
        tokio::select! {
            () = runner_core.root_cancel.cancelled(), if !shutting_down => {
                shutting_down = true;
                begin_lifecycle_shutdown(&runner_core, &mut pending);
            }
            command = commands.recv() => match command {
                Some(RunnerCommand::Start { launch_id, core: job_core, job, checkpoint }) if active.is_none() && !shutting_down => {
                    active = Some(launch_id);
                    job_core.state.lock().owner = DriverOwnership::Driving;
                    let driver = drivers.spawn(run_job_driver(launch_id, Arc::clone(&job_core), *job, checkpoint.map(|checkpoint| *checkpoint)));
                    #[cfg(test)]
                    { *job_core.driver_abort.lock() = Some(driver.clone()); }
                    drop(driver);
                }
                Some(RunnerCommand::Start { launch_id, core: job_core, job, checkpoint }) if !shutting_down => {
                    pending = Some(PendingStart { launch_id, core: job_core, job, checkpoint });
                }
                Some(RunnerCommand::Start { core: job_core, .. }) => {
                    job_core.request_cancel(true);
                    publish_abandoned_without_driver(&runner_core, &job_core);
                }
                Some(RunnerCommand::Wake(launch_id)) => {
                    let mut registry = runner_core.registry.lock();
                    if registry
                        .live_jobs
                        .get(&launch_id)
                        .is_some_and(|job| job.state.lock().owner == DriverOwnership::ReaperOwned)
                    {
                        registry.reaper_jobs.insert(launch_id);
                    }
                }
                Some(RunnerCommand::Shutdown) | None => {
                    shutting_down = true;
                    begin_lifecycle_shutdown(&runner_core, &mut pending);
                }
            },
            joined = drivers.join_next(), if active.is_some() => {
                if let Some(joined) = joined {
                    let launch_id = active.expect("an active driver owns the join");
                    let job_core = runner_core.registry.lock().live_jobs[&launch_id].clone();
                    let join_error = joined.err().map(|error| error.to_string());
                    let report = settle_driver_report(&job_core, join_error.as_deref()).await;
                    publish_driver_report(&runner_core, report);
                    active = None;
                    if runner_core.stop_after_first_job {
                        shutting_down = true;
                        begin_lifecycle_shutdown(&runner_core, &mut pending);
                    } else if !shutting_down && let Some(next) = pending.take() {
                        active = Some(next.launch_id);
                        next.core.state.lock().owner = DriverOwnership::Driving;
                        let driver = drivers.spawn(run_job_driver(
                            next.launch_id,
                            Arc::clone(&next.core),
                            *next.job,
                            next.checkpoint.map(|checkpoint| *checkpoint),
                        ));
                        #[cfg(test)]
                        { *next.core.driver_abort.lock() = Some(driver.clone()); }
                        drop(driver);
                    }
                }
            }
        }
    }
    runner_core.closed.store(true, Ordering::Release);
    runner_core.changed.notify_waiters();
    #[cfg(test)]
    assert!(
        !runner_core
            .panic_lifecycle_after_shutdown
            .load(Ordering::Acquire),
        "injected runner lifecycle shutdown panic"
    );
}

#[cfg(test)]
#[derive(Default)]
struct DriverReportGate {
    entered: Notify,
    release: Notify,
}

async fn settle_driver_report(core: &Arc<JobCore>, join_error: Option<&str>) -> DriverReport {
    if let Some(error) = core.asof_loads.close_and_drain().await {
        core.supervision
            .append_cleanup(vec![Arc::new(RuntimeFailure {
                origin: FailureOrigin::Preflight,
                error,
            })]);
    }
    if let Some(mut loan) = core.supervision.take(
        #[cfg(test)]
        core.entity_work.clone(),
        core.sql_recovery.clone(),
        #[cfg(test)]
        core.gather_work.clone(),
    ) {
        let report = loan.join_all().await;
        if !core.supervision.has_report() {
            core.supervision
                .prepare(unprepared_driver_report(core, report, join_error));
        }
        drop(loan);
    }
    core.supervision
        .append_cleanup(core.source_histories.drain().await);
    core.sql_recovery.close_admission();
    let sql_failures = core.sql_recovery.drain().await;
    core.supervision.append_cleanup(sql_failures);
    if !core.supervision.has_report() {
        #[cfg(test)]
        let secondary = {
            core.entity_work.close_admission();
            let mut secondary = core.entity_work.drain().await;
            secondary.extend(core.gather_work.close_and_drain().await);
            secondary
        };
        #[cfg(not(test))]
        let secondary = Vec::new();
        let mut failed = unprepared_driver_report(
            core,
            SupervisionReport {
                primary_error_count: 0,
                errors: Vec::new(),
            },
            join_error,
        );
        failed
            .cleanup_failures
            .extend(secondary.into_iter().map(task_runtime_failure));
        core.supervision.prepare(failed);
    }
    let morsel_error = core.morsels.close_and_drain().await.err();
    core.supervision
        .append_secondary(core.morsels.drain_failures().await);
    if let Some(error) = morsel_error {
        core.supervision
            .append_cleanup(vec![Arc::new(RuntimeFailure {
                origin: FailureOrigin::RunnerLifecycle,
                error,
            })]);
    }
    #[cfg(test)]
    {
        core.gather_work.close_admission();
        let gather_secondary = core.gather_work.close_and_drain().await;
        if !gather_secondary.is_empty() {
            core.supervision.append_secondary(gather_secondary);
        }
    }
    #[cfg(test)]
    {
        let gate = core.report_publication_gate.lock().clone();
        if let Some(gate) = gate {
            gate.entered.notify_one();
            gate.release.notified().await;
        }
    }
    core.supervision.clear_joined();
    core.supervision
        .take_report()
        .expect("the lifecycle publishes one owned report")
}

fn unprepared_driver_report(
    core: &JobCore,
    report: SupervisionReport,
    join_error: Option<&str>,
) -> DriverReport {
    let progress = {
        let status = core.runtime_status.lock();
        RuntimeTaskProgress {
            sources: status.sources.clone(),
            sinks: status.sinks.clone(),
        }
    };
    let selected = core.state.lock().selected_cause.clone();
    if report.primary_error_count > 0
        || matches!(
            selected,
            Some(TerminalCause::ExplicitCancel | TerminalCause::DeadlineExceeded)
        )
    {
        return finish_running_report(
            core.launch_id,
            selected,
            false,
            report,
            &progress,
            &core.metrics,
        );
    }
    let claimed = {
        let mut state = core.state.lock();
        if state.launch_delivery == LaunchDeliveryState::Claimed {
            true
        } else {
            // Seal handle delivery under the same lock used by StartObserver.
            state.launch_delivery = LaunchDeliveryState::Finalizing;
            false
        }
    };
    if claimed {
        failed_running_driver_report(
            core,
            report,
            &progress,
            join_error.unwrap_or("missing prepared driver report"),
        )
    } else {
        let mut failed = DriverReport::aborted(
            core.launch_id,
            join_error.unwrap_or("missing prepared driver report"),
        );
        failed.cleanup_failures.extend(runtime_failures(
            report,
            &progress.sources,
            &progress.sinks,
        ));
        failed
    }
}

fn failed_running_driver_report(
    core: &JobCore,
    report: SupervisionReport,
    progress: &RuntimeTaskProgress,
    message: &str,
) -> DriverReport {
    let mut errors = vec![Arc::new(RuntimeFailure {
        origin: FailureOrigin::RunnerLifecycle,
        error: CalcFlowError::Internal {
            message: format!("job driver join failed: {message}"),
        },
    })];
    errors.extend(runtime_failures(report, &progress.sources, &progress.sinks));
    let state = if errors
        .iter()
        .any(|failure| matches!(failure.error, CalcFlowError::RecoveryRequired { .. }))
    {
        ContinuousJobState::RecoveryRequired
    } else {
        ContinuousJobState::Failed
    };
    let cause = TerminalCause::RunnerFailure;
    core.metrics.record_terminal(state, cause.clone());
    if let Some(overflow) = core.metrics.account_terminal_errors_once(&errors) {
        errors.push(overflow);
    }
    DriverReport {
        launch_id: core.launch_id,
        completion: DriverCompletion::Outcome(Arc::new(ContinuousJobOutcome {
            state,
            cause,
            errors,
        })),
        cleanup_failures: Vec::new(),
    }
}

fn begin_lifecycle_shutdown(runner: &RunnerCore, pending: &mut Option<PendingStart>) {
    let jobs = {
        let mut registry = runner.registry.lock();
        registry.shutting_down = true;
        registry.live_jobs.values().cloned().collect::<Vec<_>>()
    };
    for job in jobs {
        job.request_cancel(true);
    }
    if let Some(pending_start) = pending.take() {
        publish_abandoned_without_driver(runner, &pending_start.core);
    }
}

fn publish_abandoned_without_driver(runner: &RunnerCore, job: &Arc<JobCore>) {
    let mut registry = runner.registry.lock();
    if !registry.live_jobs.contains_key(&job.launch_id) {
        return;
    }
    let mut state = job.state.lock();
    if state.owner != DriverOwnership::Terminal {
        let mut errors = Vec::new();
        if state.owner == DriverOwnership::ReaperOwned
            && let Err(error) = job.metrics.record_reaper_join()
        {
            errors.push(Arc::new(RuntimeFailure {
                origin: FailureOrigin::Metrics {
                    component_id: "job".into(),
                    counter: "reaper_joins",
                },
                error,
            }));
        }
        state.owner = DriverOwnership::Terminal;
        state.launch_delivery = LaunchDeliveryState::CancelRequested;
        state.state = ContinuousJobState::Cancelled;
        state.selected_cause = Some(TerminalCause::ExplicitCancel);
        state.outcome = Some(Arc::new(ContinuousJobOutcome {
            state: ContinuousJobState::Cancelled,
            cause: TerminalCause::ExplicitCancel,
            errors,
        }));
    }
    remove_job_registration(&mut registry, job.launch_id);
    drop(state);
    drop(registry);
    job.changed.notify_waiters();
}

enum DriverCompletion {
    StartFailed(StartFailure),
    Outcome(Arc<ContinuousJobOutcome>),
}

struct DriverReport {
    launch_id: LaunchId,
    completion: DriverCompletion,
    cleanup_failures: Vec<Arc<RuntimeFailure>>,
}

impl DriverReport {
    fn aborted(launch_id: LaunchId, message: &str) -> Self {
        let failure = Arc::new(RuntimeFailure {
            origin: FailureOrigin::Preflight,
            error: CalcFlowError::Internal {
                message: format!("job driver join failed: {message}"),
            },
        });
        Self {
            launch_id,
            completion: DriverCompletion::StartFailed(StartFailure {
                primary: failure,
                diagnostic_id: None,
                cleanup_failures: Vec::new(),
            }),
            cleanup_failures: Vec::new(),
        }
    }
}

fn publish_driver_report(runner: &RunnerCore, mut report: DriverReport) {
    let mut registry = runner.registry.lock();
    let job = registry.live_jobs.get(&report.launch_id).cloned();
    let Some(job) = job else {
        return;
    };
    let diagnostic_id = runner
        .diagnostics
        .record(report.launch_id, report.cleanup_failures);
    let mut state = job.state.lock();
    let was_reaper_owned = state.owner == DriverOwnership::ReaperOwned;
    if was_reaper_owned
        && let Err(error) = job.metrics.record_reaper_join()
        && let DriverCompletion::Outcome(outcome) = &mut report.completion
    {
        Arc::make_mut(outcome).errors.push(Arc::new(RuntimeFailure {
            origin: FailureOrigin::Metrics {
                component_id: "job".into(),
                counter: "reaper_joins",
            },
            error,
        }));
    }
    state.owner = DriverOwnership::Terminal;
    match &mut report.completion {
        DriverCompletion::StartFailed(failure) => {
            failure.diagnostic_id = diagnostic_id;
            state.launch_delivery = LaunchDeliveryState::Failed;
            state.state = ContinuousJobState::Failed;
            state.start_failure = Some(failure.clone());
        }
        DriverCompletion::Outcome(outcome) => {
            state.state = outcome.state;
            state.selected_cause = Some(outcome.cause.clone());
            state.outcome = Some(Arc::clone(outcome));
        }
    }
    remove_job_registration(&mut registry, report.launch_id);
    drop(state);
    drop(registry);
    job.changed.notify_waiters();
}

fn remove_job_registration(registry: &mut RunnerRegistryState, launch_id: LaunchId) {
    registry.live_jobs.remove(&launch_id);
    registry.reaper_jobs.remove(&launch_id);
    if registry.provisional == Some(launch_id) {
        registry.provisional = None;
    }
    if registry.pending_start == Some(launch_id) {
        registry.pending_start = None;
    }
}

enum ConnectorResource {
    Source {
        binding_id: String,
        binding: Box<SourceBinding>,
    },
    Sink {
        output_id: String,
        sink_id: StableSinkId,
        configured_index: usize,
        binding: OrdinarySinkBinding,
    },
}

impl ConnectorResource {
    fn open_origin(&self) -> FailureOrigin {
        match self {
            Self::Source { binding_id, .. } => FailureOrigin::SourceOpen {
                binding_id: binding_id.clone(),
            },
            Self::Sink {
                output_id, sink_id, ..
            } => FailureOrigin::SinkOpen {
                output_id: output_id.clone(),
                sink_id: sink_id.to_string(),
            },
        }
    }

    fn close_origin(&self) -> FailureOrigin {
        match self {
            Self::Source { binding_id, .. } => FailureOrigin::SourceClose {
                binding_id: binding_id.clone(),
            },
            Self::Sink {
                output_id, sink_id, ..
            } => FailureOrigin::SinkClose {
                output_id: output_id.clone(),
                sink_id: sink_id.to_string(),
            },
        }
    }

    async fn open(&mut self) -> crate::Result<()> {
        match self {
            Self::Source { binding, .. } => binding.open().await,
            Self::Sink { binding, .. } => binding.open().await,
        }
    }

    async fn settle_open(&mut self) -> crate::Result<()> {
        match self {
            Self::Source { .. } => Ok(()),
            Self::Sink { binding, .. } => binding.settle_open().await,
        }
    }

    async fn close(&mut self) -> crate::Result<()> {
        match self {
            Self::Source { binding, .. } => binding.close().await,
            Self::Sink { binding, .. } => binding.close().await,
        }
    }
}

enum OpenResult {
    Opened,
    Failed(CalcFlowError),
    Cancelled,
}

struct OpenExit {
    origin: FailureOrigin,
    resource: ConnectorResource,
    result: OpenResult,
}

#[allow(
    clippy::too_many_lines,
    reason = "gated recovery and the existing launch lifecycle share one fail-closed ownership path"
)]
async fn run_job_driver(
    launch_id: LaunchId,
    core: Arc<JobCore>,
    validated: ValidatedContinuousJob,
    checkpoint: Option<ValidatedCheckpointRuntime>,
) -> LaunchId {
    let ValidatedContinuousJob {
        context,
        mut plan,
        morsel_worker_limit: _,
        mut sources,
        mut sinks,
        progress: prepared_progress,
        delivery_mode: _,
        delivery_proofs: _,
        static_inputs,
    } = validated;
    if let Err(error) = core.sql_recovery.configure(
        plan.nodes
            .iter()
            .filter(|node| CheckpointWorkOperator::handles(&node.operator))
            .count(),
    ) {
        return core.prepare_driver_report(checkpoint_start_failure(launch_id, error));
    }
    let context = context.with_morsel_owner(core.morsels.clone());
    #[cfg(not(test))]
    let context = context.with_available_parallelism(core.available_parallelism);
    #[cfg(test)]
    let context = context.with_gather_owner(core.gather_work.clone());
    core.runtime_status.lock().rolling_metrics = plan
        .nodes
        .iter()
        .filter(|node| {
            matches!(
                &node.operator,
                crate::pipeline::CompiledStreamOperator::Rolling(_)
            )
        })
        .map(|node| {
            (
                node.operator_id.as_str().to_owned(),
                RollingMetricsStore::default(),
            )
        })
        .collect();
    let cancellation = context.cancellation().clone();
    let native_sequences = crate::array::NativeSequenceInventory::for_plan(&plan, &context);
    let checkpoint = match checkpoint {
        Some(checkpoint) => {
            match open_checkpoint_runtime(checkpoint, &cancellation, native_sequences).await {
                Ok(checkpoint) => {
                    if let Err(error) = core
                        .metrics
                        .record_checkpoint_orphan_cleanup(checkpoint.startup_orphans_removed)
                    {
                        return core
                            .prepare_driver_report(checkpoint_start_failure(launch_id, error));
                    }
                    Some(checkpoint)
                }
                Err(error) => {
                    return core
                        .prepare_driver_report(native_sequences::failure(launch_id, error, false));
                }
            }
        }
        None => None,
    };
    let recovered = checkpoint.as_ref().and_then(|checkpoint| {
        checkpoint
            .selected_v4
            .as_ref()
            .map(|selected| &selected.manifest.static_inputs)
            .or_else(|| {
                checkpoint
                    .selected
                    .as_ref()
                    .map(|selected| selected.manifest.static_inputs())
            })
    });
    let context = match crate::static_input::finalize_native(context, static_inputs, recovered) {
        Ok(context) => context,
        Err(error) => {
            return core.prepare_driver_report(checkpoint_start_failure(launch_id, error));
        }
    };
    if let Some(checkpoint) = checkpoint.as_ref() {
        core.runtime_status.lock().checkpoint = Some(checkpoint.status.clone());
        if checkpoint.managed {
            // Before the first manifest exists a restart must recognize its
            // own abandoned preparations without exposing the storage path.
            for (output, bindings) in &mut sinks {
                for sink in bindings {
                    let mut digest = Sha256::new();
                    for part in [
                        checkpoint.manifest_root.as_os_str().as_encoded_bytes(),
                        plan.fingerprint.as_bytes(),
                        output.as_bytes(),
                        sink.sink_id.as_str().as_bytes(),
                    ] {
                        digest.update(part);
                        digest.update([0]);
                    }
                    let mut id = [0; 16];
                    id.copy_from_slice(&digest.finalize()[..16]);
                    sink.binding.set_checkpoint_lineage(id);
                }
            }
        }
    }
    if let Err(error) = source_history::configure(
        checkpoint.as_ref(),
        &context,
        &mut sources,
        &core.source_histories,
        &mut plan,
    ) {
        return core.prepare_driver_report(checkpoint_start_failure(launch_id, error));
    }
    let native_snapshots = match native_sequences::load(&plan, checkpoint.as_ref(), &context).await
    {
        Ok(snapshots) => snapshots,
        Err(error) => {
            return core.prepare_driver_report(native_sequences::native_failure(launch_id, error));
        }
    };
    if let Some(checkpoint) = checkpoint.as_ref()
        && let Some(selected) = checkpoint.selected_v4.as_ref()
    {
        if let Err(error) =
            checkpoint_v4_metadata::validate_capabilities(checkpoint, &selected.manifest, &plan)
        {
            return core.prepare_driver_report(native_sequences::failure(
                launch_id,
                error,
                checkpoint.managed,
            ));
        }
        match checkpoint_v4_metadata::is_terminal(&selected.manifest, &plan) {
            Ok(true) => {
                let mut sql_frames = sql_recovery::TerminalSqlFrames::default();
                let sql_statuses = match sql_recovery::restore_terminal(
                    &mut plan,
                    &mut sql_frames,
                    checkpoint,
                    &context,
                    &core.sql_recovery,
                    &core.launch_cancel,
                )
                .await
                {
                    Ok(nodes) => nodes,
                    Err(error) => {
                        return core.prepare_driver_report(checkpoint_start_failure(
                            launch_id,
                            sanitize_managed_recovery_error(error, checkpoint.managed),
                        ));
                    }
                };
                let mut statuses = sql_statuses;
                match asof::restore_terminal(
                    &mut plan,
                    checkpoint,
                    &prepared_progress,
                    &core.asof_loads,
                    &cancellation,
                    &context,
                )
                .await
                {
                    Ok(nodes) => statuses.extend(nodes),
                    Err(error) => {
                        return core.prepare_driver_report(checkpoint_start_failure(
                            launch_id,
                            sanitize_managed_recovery_error(error, checkpoint.managed),
                        ));
                    }
                }
                match restore_terminal_joins_cancellable(
                    &mut plan,
                    checkpoint,
                    &prepared_progress,
                    &core.asof_loads,
                    &core.launch_cancel,
                    &context,
                )
                .await
                {
                    Ok(nodes) => statuses.extend(nodes),
                    Err(error) => {
                        return core.prepare_driver_report(checkpoint_start_failure(
                            launch_id,
                            sanitize_managed_recovery_error(error, checkpoint.managed),
                        ));
                    }
                }
                match restore_v4_terminal_operators(&mut plan, checkpoint, &context, statuses).await
                {
                    Ok(nodes) => core.runtime_status.lock().nodes.extend(nodes),
                    Err(error) => {
                        return core.prepare_driver_report(native_sequences::failure(
                            launch_id,
                            error,
                            checkpoint.managed,
                        ));
                    }
                }
                return core.prepare_driver_report(
                    recover_terminal_manifest_v4(launch_id, &core, checkpoint, sources, sinks)
                        .await,
                );
            }
            Ok(false) => {}
            Err(error) => {
                return core.prepare_driver_report(checkpoint_start_failure(
                    launch_id,
                    sanitize_managed_recovery_error(error, checkpoint.managed),
                ));
            }
        }
    } else if let Some(checkpoint) = checkpoint.as_ref()
        && let Some(selected) = checkpoint.selected.as_ref()
    {
        if let Err(error) = validate_manifest_operator_capabilities(&selected.manifest, &plan) {
            return core.prepare_driver_report(checkpoint_start_failure(launch_id, error));
        }
        match manifest_is_terminal(&selected.manifest, &plan) {
            Ok(true) => {
                if let Err(error) = native_sequences::restore_terminal(
                    &mut plan,
                    checkpoint,
                    native_snapshots,
                    &context,
                )
                .await
                {
                    return core
                        .prepare_driver_report(native_sequences::native_failure(launch_id, error));
                }
                let mut sql_frames = sql_recovery::TerminalSqlFrames::default();
                match sql_recovery::restore_terminal(
                    &mut plan,
                    &mut sql_frames,
                    checkpoint,
                    &context,
                    &core.sql_recovery,
                    &core.launch_cancel,
                )
                .await
                {
                    Ok(nodes) => core.runtime_status.lock().nodes.extend(nodes),
                    Err(error) => {
                        return core.prepare_driver_report(checkpoint_start_failure(
                            launch_id,
                            sanitize_managed_recovery_error(error, checkpoint.managed),
                        ));
                    }
                }
                let restored = asof::restore_terminal(
                    &mut plan,
                    checkpoint,
                    &prepared_progress,
                    &core.asof_loads,
                    &cancellation,
                    &context,
                )
                .await;
                match restored {
                    Ok(nodes) => core.runtime_status.lock().nodes.extend(nodes),
                    Err(error) => {
                        return core.prepare_driver_report(checkpoint_start_failure(
                            launch_id,
                            sanitize_managed_recovery_error(error, checkpoint.managed),
                        ));
                    }
                }
                match restore_terminal_joins_cancellable(
                    &mut plan,
                    checkpoint,
                    &prepared_progress,
                    &core.asof_loads,
                    &core.launch_cancel,
                    &context,
                )
                .await
                {
                    Ok(nodes) => core.runtime_status.lock().nodes.extend(nodes),
                    Err(error) => {
                        return core.prepare_driver_report(checkpoint_start_failure(
                            launch_id,
                            sanitize_managed_recovery_error(error, checkpoint.managed),
                        ));
                    }
                }
                drop(sources);
                return core.prepare_driver_report(
                    recover_terminal_manifest(
                        launch_id,
                        &core,
                        &checkpoint.transaction,
                        &checkpoint.identity,
                        selected,
                        sinks,
                        checkpoint.managed,
                    )
                    .await,
                );
            }
            Ok(false) => {}
            Err(error) => {
                return core.prepare_driver_report(checkpoint_start_failure(
                    launch_id,
                    sanitize_managed_recovery_error(error, checkpoint.managed),
                ));
            }
        }
    }
    let recovery_timer = checkpoint
        .as_ref()
        .filter(|checkpoint| checkpoint.selected.is_some() || checkpoint.selected_v4.is_some())
        .map(|_| core.metrics.timer());
    let (operator_restores, durable_progress) = match checkpoint.as_ref() {
        Some(checkpoint) => {
            match prepare_checkpoint_recovery(
                checkpoint,
                &mut plan,
                &prepared_progress,
                &mut sources,
                &core.asof_loads,
                &cancellation,
                native_snapshots,
            )
            .await
            {
                Ok(restored) => restored,
                Err(error) => {
                    return core.prepare_driver_report(native_sequences::failure(
                        launch_id,
                        error,
                        checkpoint.managed,
                    ));
                }
            }
        }
        None => (BTreeMap::new(), None),
    };
    let mut checkpoint_channels = checkpoint.as_ref().map(|checkpoint| {
        LiveCheckpointChannels::new(
            &plan,
            &sources,
            &sinks,
            Arc::clone(&checkpoint.transaction),
            #[cfg(test)]
            checkpoint.faults.clone(),
            #[cfg(test)]
            cancellation.clone(),
        )
    });
    let operator_checkpoint = checkpoint_channels
        .as_ref()
        .map(|channels| channels.operator.clone());
    let transport = select_operator_entry_transport(
        &prepared_progress,
        durable_progress.as_ref(),
        checkpoint.as_ref(),
        &sources,
        &sinks,
    );
    let entry = run_operator_entry(
        plan,
        &context,
        &core,
        &cancellation,
        operator_restores,
        operator_checkpoint,
        transport,
    )
    .await;
    let mut runtime = match entry {
        Ok(entry) => entry,
        Err(EntryFailure::Failed(primary)) => {
            let managed_recovery = checkpoint.as_ref().is_some_and(|checkpoint| {
                checkpoint.managed
                    && (checkpoint.selected.is_some() || checkpoint.selected_v4.is_some())
            });
            return core.prepare_driver_report(DriverReport {
                launch_id,
                completion: DriverCompletion::StartFailed(StartFailure {
                    primary: sanitize_managed_recovery_failure(primary, managed_recovery),
                    diagnostic_id: None,
                    cleanup_failures: Vec::new(),
                }),
                cleanup_failures: Vec::new(),
            });
        }
        Err(EntryFailure::Cancelled) => {
            return core.prepare_driver_report(cancelled_driver_report(launch_id, &core.metrics));
        }
    };
    if let Some(report) = cancel_after_operator_entry(launch_id, &core, &mut runtime).await {
        return core.prepare_driver_report(report);
    }
    let mut resources = connector_resources(sources, sinks);
    let open_failures = if checkpoint.is_some() {
        open_checkpoint_connector_resources(&mut resources, &core.launch_cancel).await
    } else {
        open_connector_resources(&mut resources, &core.launch_cancel).await
    };
    if !open_failures.is_empty() {
        return core.prepare_driver_report(
            finish_failed_launch(
                launch_id,
                open_failures,
                &mut resources,
                &mut runtime.supervisor,
            )
            .await,
        );
    }
    if core.launch_cancel.is_cancelled() {
        return core.prepare_driver_report(
            finish_cancelled_launch(
                launch_id,
                &mut resources,
                &mut runtime.supervisor,
                &core.metrics,
            )
            .await,
        );
    }

    let (opened_sources, opened_sinks) = opened_connector_bindings(std::mem::take(&mut resources));
    let mut opened_sinks = opened_sinks;
    if let Some(checkpoint) = checkpoint.as_ref()
        && (checkpoint.selected.is_some() || checkpoint.selected_v4.is_some())
    {
        let recovery = if checkpoint.selected_v4.is_some() {
            recover_opened_sinks_v4(&mut opened_sinks, checkpoint, &core.launch_cancel).await
        } else {
            let selected = checkpoint.selected.as_ref().unwrap();
            recover_opened_sinks(
                &mut opened_sinks,
                &selected.manifest,
                &checkpoint.transaction,
                &core.launch_cancel,
            )
            .await
        };
        let recovery = match recovery {
            Ok(()) => {
                let sink_retries = opened_sinks.values().map(Vec::len).sum();
                recovery_timer
                    .as_ref()
                    .expect("selected checkpoint created a restore timer")
                    .elapsed("checkpoint", "restore_duration")
                    .and_then(|elapsed| {
                        core.metrics
                            .record_checkpoint_restore(elapsed, sink_retries)
                    })
            }
            Err(error) => Err(sanitize_managed_recovery_error(error, checkpoint.managed)),
        };
        if let Err(error) = recovery {
            let mut resources = connector_resources(opened_sources, opened_sinks);
            return core.prepare_driver_report(
                finish_failed_launch(
                    launch_id,
                    vec![Arc::new(RuntimeFailure {
                        origin: FailureOrigin::Preflight,
                        error,
                    })],
                    &mut resources,
                    &mut runtime.supervisor,
                )
                .await,
            );
        }
    }
    let task_progress = register_boundary_tasks(
        &mut runtime,
        &context,
        opened_sources,
        opened_sinks,
        prepared_progress,
        durable_progress.as_ref(),
        checkpoint,
        checkpoint_channels.take(),
        &core,
    );

    core.state.lock().launch_delivery = LaunchDeliveryState::ReadyUnclaimed;
    core.changed.notify_waiters();
    #[cfg(test)]
    if let Some(probe) = &core.launch_probe {
        probe.pause_at(TestLaunchCheckpoint::LivePublished).await;
    }
    if !await_handle_claim(&core).await {
        runtime.supervisor.cancel();
        let report = runtime.supervisor.join_all().await;
        return core.prepare_driver_report(cancelled_driver_report_with_task_cleanup(
            launch_id,
            report,
            &task_progress,
            &core.metrics,
        ));
    }
    if runtime.data_gate.send(true).is_err() {
        cancellation.cancel();
    }
    drive_running_job(
        launch_id,
        &core,
        context.deadline().copied(),
        cancellation,
        task_progress,
        &mut runtime.supervisor,
        &core.metrics,
    )
    .await
}

fn manifest_is_terminal(
    manifest: &CheckpointManifest,
    plan: &StreamRuntimePlanParts,
) -> crate::Result<bool> {
    let sources_terminal = manifest.sources().values().all(|source| source.ended);
    let mut operators_terminal = true;
    for node in &plan.nodes {
        let operator_id = node.operator_id.as_str();
        let entry = manifest
            .operators()
            .get(operator_id)
            .expect("selected manifest operator IDs were validated");
        let expected = node.ingress_edges.keys().cloned().collect::<BTreeSet<_>>();
        let actual = entry.progress.keys().cloned().collect::<BTreeSet<_>>();
        if actual != expected {
            return Err(CalcFlowError::CheckpointMismatch {
                message: format!(
                    "terminal recovery operator {operator_id:?} ingress IDs do not match the prepared plan"
                ),
            });
        }
        operators_terminal &= entry
            .progress
            .values()
            .all(|progress| matches!(progress.state, crate::ManifestIngressState::Ended));
    }
    if sources_terminal != operators_terminal {
        return Err(CalcFlowError::CheckpointMismatch {
            message: "terminal recovery source and operator end states disagree".into(),
        });
    }
    Ok(sources_terminal)
}

async fn restore_terminal_joins_cancellable(
    plan: &mut StreamRuntimePlanParts,
    checkpoint: &OpenedCheckpointRuntime,
    prepared: &super::progress::PreparedStreamJob,
    loads: &asof::LoadOwner,
    launch_cancel: &CancellationToken,
    job: &super::StreamJobContext,
) -> crate::Result<BTreeMap<String, OperatorProgress>> {
    job.check_cancelled()?;
    let restore =
        join_terminal::restore_terminal(plan, checkpoint, prepared, loads, job.cancellation(), job);
    tokio::pin!(restore);
    let result = tokio::select! {
        biased;
        () = launch_cancel.cancelled() => {
            job.cancellation().cancel();
            restore.await
        }
        result = &mut restore => result,
    };
    if launch_cancel.is_cancelled() {
        job.cancellation().cancel();
    }
    job.check_cancelled()?;
    result
}

async fn recover_terminal_manifest(
    launch_id: LaunchId,
    core: &Arc<JobCore>,
    transaction: &Arc<ManifestTransaction>,
    identity: &PreparedManifestIdentity,
    selected: &SelectedManifest,
    sinks: BTreeMap<String, Vec<ValidatedOrdinarySink>>,
    managed: bool,
) -> DriverReport {
    let recovery_timer = core.metrics.timer();
    let mut resources = connector_resources(BTreeMap::new(), sinks);
    let open_failures = open_connector_resources(&mut resources, &core.launch_cancel).await;
    if !open_failures.is_empty() {
        let mut supervisor = TaskSupervisor::new(core.launch_cancel.clone());
        return finish_failed_launch(launch_id, open_failures, &mut resources, &mut supervisor)
            .await;
    }
    let (_, mut opened_sinks) = opened_connector_bindings(std::mem::take(&mut resources));
    if let Err(error) = recover_opened_sinks(
        &mut opened_sinks,
        &selected.manifest,
        transaction,
        &core.launch_cancel,
    )
    .await
    {
        let mut resources = connector_resources(BTreeMap::new(), opened_sinks);
        let mut supervisor = TaskSupervisor::new(core.launch_cancel.clone());
        return finish_failed_launch(
            launch_id,
            vec![Arc::new(RuntimeFailure {
                origin: FailureOrigin::Preflight,
                error: sanitize_managed_recovery_error(error, managed),
            })],
            &mut resources,
            &mut supervisor,
        )
        .await;
    }
    let sink_retries = opened_sinks.values().map(Vec::len).sum();
    let mut resources = connector_resources(BTreeMap::new(), opened_sinks);
    let close_failures = close_resources(&mut resources).await;
    if let Some(primary) = close_failures.first().cloned() {
        return DriverReport {
            launch_id,
            completion: DriverCompletion::StartFailed(StartFailure {
                primary,
                diagnostic_id: None,
                cleanup_failures: Vec::new(),
            }),
            cleanup_failures: close_failures.into_iter().skip(1).collect(),
        };
    }
    let retention = match transaction
        .retain_cancellable(identity, None, &core.launch_cancel)
        .await
    {
        Ok(report) => report,
        Err(error) => {
            return checkpoint_start_failure(
                launch_id,
                sanitize_managed_recovery_error(error, managed),
            );
        }
    };
    let restore_metrics = recovery_timer
        .elapsed("checkpoint", "restore_duration")
        .and_then(|elapsed| {
            core.metrics
                .record_checkpoint_restore(elapsed, sink_retries)
        })
        .and_then(|()| {
            core.metrics
                .record_checkpoint_orphan_cleanup(retention.removed_orphan_segments)
        });
    if let Err(error) = restore_metrics {
        return checkpoint_start_failure(launch_id, error);
    }
    core.state.lock().launch_delivery = LaunchDeliveryState::ReadyUnclaimed;
    core.changed.notify_waiters();
    if !await_handle_claim(core).await {
        return cancelled_driver_report(launch_id, &core.metrics);
    }
    let cause = TerminalCause::NaturalEnd;
    core.metrics
        .record_terminal(ContinuousJobState::Completed, cause.clone());
    DriverReport {
        launch_id,
        completion: DriverCompletion::Outcome(Arc::new(ContinuousJobOutcome {
            state: ContinuousJobState::Completed,
            cause,
            errors: Vec::new(),
        })),
        cleanup_failures: Vec::new(),
    }
}

fn validate_manifest_operator_capabilities(
    manifest: &CheckpointManifest,
    plan: &StreamRuntimePlanParts,
) -> crate::Result<()> {
    for node in &plan.nodes {
        let operator_id = node.operator_id.as_str();
        let entry = manifest.operators().get(operator_id).ok_or_else(|| {
            CalcFlowError::CheckpointMismatch {
                message: format!("checkpoint is missing operator {operator_id:?}"),
            }
        })?;
        node.checkpoint_capability.validate_snapshot_fields(
            operator_id,
            &entry.inline_metadata,
            entry.segments.is_empty(),
        )?;
    }
    Ok(())
}

async fn restore_v4_terminal_operators(
    plan: &mut StreamRuntimePlanParts,
    checkpoint: &OpenedCheckpointRuntime,
    context: &super::StreamJobContext,
    mut statuses: BTreeMap<String, OperatorProgress>,
) -> Result<BTreeMap<String, OperatorProgress>, NativeRecoveryError> {
    let selected = checkpoint
        .selected_v4
        .as_ref()
        .expect("terminal v4 restore requires a selected manifest");
    checkpoint_v4_metadata::prepare_join_preloads(plan, &selected.manifest)?;
    let nodes = plan
        .nodes
        .iter()
        .filter(|node| !statuses.contains_key(&node.node_id));
    let mut snapshots =
        checkpoint_v4::load_snapshots(checkpoint, &selected.manifest, nodes).await?;
    for node in &mut plan.nodes {
        if statuses.contains_key(&node.node_id) {
            continue;
        }
        let id = node.operator_id.clone();
        let entry = &selected.manifest.operators[id.as_str()];
        let progress = async {
            let snapshot =
                snapshots
                    .remove(id.as_str())
                    .ok_or_else(|| CalcFlowError::CheckpointMismatch {
                        message: format!("terminal v4 operator {id:?} has no snapshot"),
                    })?;
            let mut snapshot = admit_v4_snapshot(node, entry, snapshot)?.map(|snapshot| {
                node.checkpoint_capability
                    .decode_snapshot(id.as_str(), snapshot)
            })?;
            let required = node.operator.requires_output_frontier_state();
            let metadata_frontier = if required {
                snapshot
                    .inline_metadata
                    .get(crate::pipeline::OUTPUT_FRONTIER_METADATA_KEY_V1)
                    .cloned()
            } else {
                snapshot
                    .snapshot_mut()
                    .inline_metadata
                    .remove(crate::pipeline::OUTPUT_FRONTIER_METADATA_KEY_V1)
            };
            if required {
                let expected = entry
                    .output_frontier()
                    .map_or(serde_json::Value::Null, |value| {
                        serde_json::Value::from(value.as_micros())
                    });
                if metadata_frontier != Some(expected) {
                    return Err(CalcFlowError::CheckpointMismatch {
                        message: format!("terminal v4 operator {id:?} frontier metadata differs"),
                    });
                }
            } else if metadata_frontier.is_some() || entry.output_frontier().is_some() {
                return Err(CalcFlowError::CheckpointMismatch {
                    message: format!("terminal v4 operator {id:?} unexpectedly has a frontier"),
                });
            }
            super::operator_task::validate_sql_restore_progress(
                node.ingress_edges.keys(),
                entry.progress(),
            )?;
            restore_v4_terminal_snapshot(
                &mut node.operator,
                &snapshot,
                &crate::StreamOperatorContext::new(context, id.as_str(), None),
            )
            .await?;
            if let crate::pipeline::CompiledStreamOperator::StreamJoin(operator) = &node.operator {
                operator.validate_terminal_recovery_state()?;
            }
            let progress = OperatorProgress::default();
            if let Some(mut status) = node.operator.stream_asof_join_status() {
                status.output_watermark_micros = entry.output_frontier();
                progress.observe_stream_asof_join(status);
            }
            if let Some(status) = node.operator.stream_join_status() {
                progress.observe_stream_join(status);
            }
            progress.mark_ended();
            Ok(progress)
        }
        .await
        .map_err(|error| native_sequences::recovery_error(checkpoint, id.as_str(), error))?;
        statuses.insert(node.node_id.clone(), progress);
    }
    Ok(statuses)
}

async fn restore_v4_terminal_snapshot(
    operator: &mut crate::pipeline::CompiledStreamOperator,
    snapshot: &crate::state::PreloadedSnapshot,
    context: &crate::StreamOperatorContext<'_>,
) -> crate::Result<()> {
    if snapshot.is_rolling_pages() {
        context.job().check_cancelled()?;
        operator.restore_rolling_pages(snapshot)
    } else {
        operator.restore_async(snapshot, context).await
    }
}

async fn recover_terminal_acks(
    sources: &mut BTreeMap<String, SourceBinding>,
    checkpoint: &OpenedCheckpointRuntime,
    cancellation: &CancellationToken,
) -> crate::Result<()> {
    let selected = checkpoint
        .selected_v4
        .as_ref()
        .expect("terminal v4 manifest was selected");
    let reconcile = async {
        for (id, binding) in sources {
            if let Some(cursor) = selected
                .manifest
                .sources
                .get(id)
                .and_then(|entry| entry.cursor.as_ref())
            {
                binding.recover_terminal_ack(id, cursor).await?;
            }
        }
        Ok(())
    };
    tokio::select! {
        biased;
        () = cancellation.cancelled() => Err(CalcFlowError::Cancelled { run_id: "terminal-ack".into() }),
        result = tokio::time::timeout(checkpoint.config.checkpoint_timeout, reconcile) =>
            result.unwrap_or_else(|_| Err(CalcFlowError::CheckpointMismatch {
                message: "terminal source acknowledgement timed out".into(),
            })),
    }
}

async fn recover_terminal_manifest_v4(
    launch_id: LaunchId,
    core: &Arc<JobCore>,
    checkpoint: &OpenedCheckpointRuntime,
    mut sources: BTreeMap<String, SourceBinding>,
    sinks: BTreeMap<String, Vec<ValidatedOrdinarySink>>,
) -> DriverReport {
    let recovery_timer = core.metrics.timer();
    let mut resources = connector_resources(BTreeMap::new(), sinks);
    let failures = open_connector_resources(&mut resources, &core.launch_cancel).await;
    if !failures.is_empty() {
        let mut supervisor = TaskSupervisor::new(core.launch_cancel.clone());
        return finish_failed_launch(launch_id, failures, &mut resources, &mut supervisor).await;
    }
    let (_, mut opened_sinks) = opened_connector_bindings(std::mem::take(&mut resources));
    let recovery = async {
        recover_opened_sinks_v4(&mut opened_sinks, checkpoint, &core.launch_cancel).await?;
        recover_terminal_acks(&mut sources, checkpoint, &core.launch_cancel).await
    }
    .await;
    if let Err(error) = recovery {
        let mut resources = connector_resources(BTreeMap::new(), opened_sinks);
        let mut supervisor = TaskSupervisor::new(core.launch_cancel.clone());
        return finish_failed_launch(
            launch_id,
            vec![Arc::new(RuntimeFailure {
                origin: FailureOrigin::Preflight,
                error: sanitize_managed_recovery_error(error, true),
            })],
            &mut resources,
            &mut supervisor,
        )
        .await;
    }
    let sink_retries = opened_sinks.values().map(Vec::len).sum();
    let mut resources = connector_resources(BTreeMap::new(), opened_sinks);
    let close_failures = close_resources(&mut resources).await;
    if let Some(primary) = close_failures.first().cloned() {
        return DriverReport {
            launch_id,
            completion: DriverCompletion::StartFailed(StartFailure {
                primary,
                diagnostic_id: None,
                cleanup_failures: Vec::new(),
            }),
            cleanup_failures: close_failures.into_iter().skip(1).collect(),
        };
    }
    let metrics = recovery_timer
        .elapsed("checkpoint", "restore_duration")
        .and_then(|elapsed| {
            core.metrics
                .record_checkpoint_restore(elapsed, sink_retries)
        })
        .and_then(|()| core.metrics.record_checkpoint_orphan_cleanup(0));
    if let Err(error) = metrics {
        return checkpoint_start_failure(launch_id, error);
    }
    core.state.lock().launch_delivery = LaunchDeliveryState::ReadyUnclaimed;
    core.changed.notify_waiters();
    if !await_handle_claim(core).await {
        return cancelled_driver_report(launch_id, &core.metrics);
    }
    let cause = TerminalCause::NaturalEnd;
    core.metrics
        .record_terminal(ContinuousJobState::Completed, cause.clone());
    DriverReport {
        launch_id,
        completion: DriverCompletion::Outcome(Arc::new(ContinuousJobOutcome {
            state: ContinuousJobState::Completed,
            cause,
            errors: Vec::new(),
        })),
        cleanup_failures: Vec::new(),
    }
}

fn checkpoint_start_failure(launch_id: LaunchId, error: CalcFlowError) -> DriverReport {
    DriverReport {
        launch_id,
        completion: DriverCompletion::StartFailed(StartFailure {
            primary: Arc::new(RuntimeFailure {
                origin: FailureOrigin::Preflight,
                error,
            }),
            diagnostic_id: None,
            cleanup_failures: Vec::new(),
        }),
        cleanup_failures: Vec::new(),
    }
}

async fn prepare_checkpoint_recovery(
    checkpoint: &OpenedCheckpointRuntime,
    plan: &mut StreamRuntimePlanParts,
    prepared_progress: &super::progress::PreparedStreamJob,
    sources: &mut BTreeMap<String, SourceBinding>,
    loads: &asof::LoadOwner,
    cancellation: &CancellationToken,
    mut native_snapshots: BTreeMap<String, crate::state::PreloadedSnapshot>,
) -> Result<
    (
        BTreeMap<String, OperatorRestoreState>,
        Option<DurableProgressRestore>,
    ),
    NativeRecoveryError,
> {
    if checkpoint.selected_v4.is_some() {
        return prepare_v4_checkpoint_recovery(
            checkpoint,
            plan,
            prepared_progress,
            sources,
            cancellation,
        )
        .await;
    }
    let Some(selected) = &checkpoint.selected else {
        return Ok((BTreeMap::new(), None));
    };
    let durable = restore_durable_progress(
        prepared_progress,
        selected.manifest.sources(),
        LogicalInstant::ZERO,
    )?;
    for (source_id, restored) in &durable.sources {
        sources
            .get_mut(source_id)
            .expect("selected manifest source IDs were validated")
            .restore(source_id, restored)?;
    }
    for source_id in durable
        .sources
        .iter()
        .filter_map(|(source_id, restored)| restored.ended.then_some(source_id))
    {
        sources
            .remove(source_id)
            .expect("restored ended source was validated before connector ownership");
    }
    if checkpoint.join_preload_reader.is_some() {
        asof::prepare_join_preloads(plan, selected.manifest.operators())?;
    }
    let checkpoint_capabilities = plan
        .nodes
        .iter()
        .map(|node| {
            (
                node.operator_id.as_str(),
                (
                    &node.operator,
                    node.checkpoint_capability,
                    node.operator.requires_output_frontier_state(),
                ),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let mut operators = BTreeMap::new();
    for (operator_id, entry) in selected.manifest.operators() {
        let &(operator, checkpoint_capability, requires_output_frontier) = checkpoint_capabilities
            .get(operator_id.as_str())
            .ok_or_else(|| CalcFlowError::CheckpointMismatch {
                message: format!(
                    "checkpoint operator {operator_id:?} is absent from the prepared plan"
                ),
            })?;
        let snapshot = match native_snapshots.remove(operator_id) {
            Some(snapshot) => snapshot,
            None => crate::state::PreloadedSnapshot::uncredited(
                asof::load_snapshot_with_join(
                    &checkpoint.transaction,
                    loads,
                    operator,
                    operator_id,
                    entry,
                    cancellation,
                    checkpoint.join_preload_reader.as_ref(),
                )
                .await?,
            ),
        };
        let mut snapshot = snapshot
            .map(|snapshot| checkpoint_capability.decode_snapshot(operator_id, snapshot))?;
        let restored_output_frontier = snapshot
            .snapshot_mut()
            .inline_metadata
            .remove(crate::pipeline::OUTPUT_FRONTIER_METADATA_KEY_V1);
        let output_frontier = restored_output_frontier_value(
            operator_id,
            requires_output_frontier,
            restored_output_frontier,
        )?;
        operators.insert(
            operator_id.clone(),
            OperatorRestoreState {
                snapshot: Arc::new(snapshot),
                progress: entry.progress.clone(),
                output_frontier,
                next_epoch: checkpoint.next_epoch,
            },
        );
    }
    Ok((operators, Some(durable)))
}

fn restore_v4_sources(
    prepared_progress: &super::progress::PreparedStreamJob,
    manifest: &crate::state::v4::V4Manifest,
    sources: &mut BTreeMap<String, SourceBinding>,
) -> crate::Result<DurableProgressRestore> {
    let durable =
        restore_durable_progress_v4(prepared_progress, &manifest.sources, LogicalInstant::ZERO)?;
    for (source_id, restored) in &durable.sources {
        sources
            .get_mut(source_id)
            .expect("selected v4 source IDs were validated")
            .restore(source_id, restored)?;
    }
    for source_id in durable
        .sources
        .iter()
        .filter_map(|(source_id, restored)| restored.ended.then_some(source_id))
    {
        sources
            .remove(source_id)
            .expect("restored ended v4 source was validated");
    }
    Ok(durable)
}

fn opaque_preload_bytes(entry: &crate::state::v4::OperatorV4) -> crate::Result<Option<u64>> {
    let crate::state::v4::OperatorV4::Opaque {
        inline_metadata,
        blocks,
        ..
    } = entry
    else {
        return Err(CalcFlowError::CheckpointMismatch {
            message: "runner v4 restore requires opaque operator state".into(),
        });
    };
    let metadata =
        serde_json::to_value(inline_metadata).map_err(|error| CalcFlowError::Format {
            message: format!("v4 restore metadata is not JSON: {error}"),
        })?;
    let metadata_bytes = u64::try_from(crate::canonical_json(&metadata)?.len()).map_err(|_| {
        CalcFlowError::CheckpointMismatch {
            message: "v4 restore metadata is oversized".into(),
        }
    })?;
    let bytes = blocks.iter().try_fold(
        metadata_bytes + crate::state::PreloadedSnapshot::allocation_bytes(),
        |total, block| total.checked_add(block.byte_len),
    );
    Ok(bytes)
}

fn admit_v4_snapshot(
    node: &RuntimeStreamNode,
    entry: &crate::state::v4::OperatorV4,
    snapshot: crate::OperatorStateSnapshot,
) -> crate::Result<crate::state::PreloadedSnapshot> {
    if matches!(entry, crate::state::v4::OperatorV4::Table { .. }) {
        node.checkpoint_capability.validate_snapshot_fields(
            node.operator_id.as_str(),
            &snapshot.inline_metadata,
            snapshot.segments.is_empty(),
        )?;
        if matches!(
            node.operator,
            crate::pipeline::CompiledStreamOperator::Rolling(_)
        ) {
            return Ok(crate::state::PreloadedSnapshot::from_rolling_pages(
                snapshot,
            ));
        }
        return Ok(crate::state::PreloadedSnapshot::uncredited(snapshot));
    }
    let bytes = opaque_preload_bytes(entry)?;
    let reservation = match &node.operator {
        crate::pipeline::CompiledStreamOperator::StreamJoin(operator) => {
            let bytes = bytes.ok_or_else(|| CalcFlowError::CheckpointMismatch {
                message: "v4 Join restore charge overflowed".into(),
            })?;
            let bytes = usize::try_from(bytes).map_err(|_| CalcFlowError::CheckpointMismatch {
                message: "v4 Join restore charge exceeds addressable memory".into(),
            })?;
            Some(operator.reserve_checkpoint_preload(bytes)?)
        }
        crate::pipeline::CompiledStreamOperator::StreamAsofJoin(operator) => {
            Some(operator.reserve_checkpoint_preload([bytes.ok_or_else(|| {
                CalcFlowError::CheckpointMismatch {
                    message: "v4 ASOF restore charge overflowed".into(),
                }
            })?])?)
        }
        _ => None,
    };
    let Some(reservation) = reservation else {
        return Ok(crate::state::PreloadedSnapshot::uncredited(snapshot));
    };
    let owner = Arc::new(reservation);
    let snapshot = crate::OperatorStateSnapshot {
        inline_metadata: snapshot.inline_metadata,
        segments: snapshot
            .segments
            .into_iter()
            .map(|(id, segment)| (id, segment.with_owner(owner.clone())))
            .collect(),
    };
    Ok(crate::state::PreloadedSnapshot::uncredited(snapshot))
}

async fn prepare_v4_checkpoint_recovery(
    checkpoint: &OpenedCheckpointRuntime,
    plan: &mut StreamRuntimePlanParts,
    prepared_progress: &super::progress::PreparedStreamJob,
    sources: &mut BTreeMap<String, SourceBinding>,
    cancellation: &CancellationToken,
) -> Result<
    (
        BTreeMap<String, OperatorRestoreState>,
        Option<DurableProgressRestore>,
    ),
    NativeRecoveryError,
> {
    let selected = checkpoint
        .selected_v4
        .as_ref()
        .expect("v4 recovery branch requires a selected manifest");
    checkpoint_v4_metadata::prepare_join_preloads(plan, &selected.manifest)?;
    let durable = restore_v4_sources(prepared_progress, &selected.manifest, sources)?;
    if cancellation.is_cancelled() {
        return Err(NativeRecoveryError::Legacy(CalcFlowError::Cancelled {
            run_id: "checkpoint-v4-restore".into(),
        }));
    }
    let mut snapshots =
        checkpoint_v4::load_snapshots(checkpoint, &selected.manifest, &plan.nodes).await?;
    if cancellation.is_cancelled() {
        return Err(NativeRecoveryError::Legacy(CalcFlowError::Cancelled {
            run_id: "checkpoint-v4-restore".into(),
        }));
    }
    let checkpoint_capabilities = plan
        .nodes
        .iter()
        .map(|node| (node.operator_id.as_str(), node))
        .collect::<BTreeMap<_, _>>();
    let mut operators = BTreeMap::new();
    for (operator_id, entry) in &selected.manifest.operators {
        let node = checkpoint_capabilities
            .get(operator_id.as_str())
            .ok_or_else(|| CalcFlowError::CheckpointMismatch {
                message: format!(
                    "checkpoint operator {operator_id:?} is absent from the prepared plan"
                ),
            })?;
        let checkpoint_capability = node.checkpoint_capability;
        let requires_output_frontier = node.operator.requires_output_frontier_state();
        let (snapshot, output_frontier) = async {
            let snapshot = snapshots.remove(operator_id).ok_or_else(|| {
                CalcFlowError::CheckpointMismatch {
                    message: format!("checkpoint operator {operator_id:?} has no opaque snapshot"),
                }
            })?;
            let mut snapshot = admit_v4_snapshot(node, entry, snapshot)?
                .map(|snapshot| checkpoint_capability.decode_snapshot(operator_id, snapshot))?;
            let metadata_frontier = snapshot
                .snapshot_mut()
                .inline_metadata
                .remove(crate::pipeline::OUTPUT_FRONTIER_METADATA_KEY_V1);
            let output_frontier = entry.output_frontier();
            let expected_metadata = output_frontier.map_or(serde_json::Value::Null, |frontier| {
                serde_json::Value::from(frontier.as_micros())
            });
            if requires_output_frontier {
                if metadata_frontier != Some(expected_metadata) {
                    return Err(CalcFlowError::CheckpointMismatch {
                        message: format!(
                            "checkpoint operator {operator_id:?} output-frontier metadata differs from v4 state"
                        ),
                    });
                }
            } else if metadata_frontier.is_some() || output_frontier.is_some() {
                return Err(CalcFlowError::CheckpointMismatch {
                    message: format!(
                        "checkpoint operator {operator_id:?} unexpectedly contains an output frontier"
                    ),
                });
            }
            Ok((
                snapshot,
                requires_output_frontier
                    .then_some(output_frontier)
                    .flatten(),
            ))
        }
        .await
        .map_err(|error| native_sequences::recovery_error(checkpoint, operator_id, error))?;
        operators.insert(
            operator_id.clone(),
            OperatorRestoreState {
                snapshot: Arc::new(snapshot),
                progress: entry.progress().clone(),
                output_frontier: requires_output_frontier
                    .then_some(output_frontier)
                    .flatten(),
                next_epoch: checkpoint.next_epoch,
            },
        );
    }
    Ok((operators, Some(durable)))
}

fn restored_output_frontier_value(
    operator_id: &str,
    required: bool,
    value: Option<serde_json::Value>,
) -> crate::Result<Option<EventTime>> {
    match (required, value) {
        (true, Some(serde_json::Value::Null)) | (false, None) => Ok(None),
        (true, Some(value)) => value
            .as_i64()
            .map(EventTime::from_micros)
            .map(Some)
            .ok_or_else(|| CalcFlowError::CheckpointMismatch {
                message: format!(
                    "checkpoint operator {operator_id:?} has an invalid output frontier"
                ),
            }),
        (true, None) => Err(CalcFlowError::CheckpointMismatch {
            message: format!("checkpoint operator {operator_id:?} is missing its output frontier"),
        }),
        (false, Some(_)) => Err(CalcFlowError::CheckpointMismatch {
            message: format!(
                "checkpoint operator {operator_id:?} unexpectedly contains an output frontier"
            ),
        }),
    }
}

fn restored_ended_source_cuts(
    checkpoint: &OpenedCheckpointRuntime,
) -> crate::Result<BTreeMap<super::progress::BindingIdentity, DurableSourceCut>> {
    if let Some(selected) = &checkpoint.selected_v4 {
        return selected
            .manifest
            .sources
            .iter()
            .filter(|(_, entry)| entry.ended)
            .map(|(source_id, entry)| {
                Ok((
                    super::progress::BindingIdentity::new(source_id.as_str())?,
                    DurableSourceCut {
                        history: entry.history.clone(),
                        cursor: entry.cursor.clone(),
                        next_sequence: entry.next_sequence,
                        ended: true,
                    },
                ))
            })
            .collect();
    }
    checkpoint
        .selected
        .as_ref()
        .into_iter()
        .flat_map(|selected| selected.manifest.sources())
        .filter(|(_, entry)| entry.ended)
        .map(|(source_id, entry)| {
            Ok((
                super::progress::BindingIdentity::new(source_id.as_str())?,
                DurableSourceCut {
                    history: entry.history.clone(),
                    cursor: entry.cursor.clone(),
                    next_sequence: entry.sequence,
                    ended: true,
                },
            ))
        })
        .collect()
}

fn add_restored_ended_source_cuts(
    checkpoint: &OpenedCheckpointRuntime,
    cuts: &mut BTreeMap<super::progress::BindingIdentity, DurableSourceCut>,
) -> crate::Result<()> {
    for (binding, cut) in restored_ended_source_cuts(checkpoint)? {
        if cuts.insert(binding.clone(), cut).is_some() {
            return Err(CalcFlowError::CheckpointMismatch {
                message: format!(
                    "restored ended source {:?} also produced a live checkpoint cut",
                    binding.as_str()
                ),
            });
        }
    }
    Ok(())
}

async fn recover_opened_sinks(
    sinks: &mut BTreeMap<String, Vec<ValidatedOrdinarySink>>,
    manifest: &CheckpointManifest,
    transaction: &ManifestTransaction,
    cancellation: &CancellationToken,
) -> crate::Result<()> {
    for output_sinks in sinks.values_mut() {
        super::sink_task::recover_transactional_sinks_with_state(
            output_sinks,
            manifest,
            transaction,
            cancellation,
        )
        .await?;
    }
    Ok(())
}

async fn recover_opened_sinks_v4(
    sinks: &mut BTreeMap<String, Vec<ValidatedOrdinarySink>>,
    checkpoint: &OpenedCheckpointRuntime,
    cancellation: &CancellationToken,
) -> crate::Result<()> {
    for output_sinks in sinks.values_mut() {
        super::sink_task::recover_transactional_sinks_v4(output_sinks, checkpoint, cancellation)
            .await?;
    }
    Ok(())
}

struct SelectedCheckpointState {
    selected: Option<SelectedManifest>,
    selected_v4: Option<checkpoint_v4_selection::SelectedRunnerV4>,
    startup_orphans_removed: usize,
}

async fn select_checkpoint_state(
    identity: &PreparedManifestIdentity,
    manifest_root: &std::path::Path,
    managed: bool,
    retained_epochs: usize,
) -> Result<SelectedCheckpointState, NativeRecoveryError> {
    let selected_v4 = checkpoint_v4_selection::select_latest(manifest_root, identity)
        .await
        .map_err(|error| {
            native_sequences::sanitize_preflight(NativeRecoveryError::Legacy(error), managed)
        })?;
    let startup_orphans_removed =
        checkpoint_v4_retention::retain_root(manifest_root, retained_epochs)
            .await
            .map_err(|error| {
                native_sequences::sanitize_preflight(NativeRecoveryError::Legacy(error), managed)
            })?;
    Ok(SelectedCheckpointState {
        selected: None,
        selected_v4,
        startup_orphans_removed,
    })
}

struct OpenedCheckpointStorage {
    state_backend: Arc<dyn StateBackend>,
    manifest_root: std::path::PathBuf,
    managed_storage: Option<super::checkpoint::OpenedManagedCheckpointRuntime>,
    managed: bool,
    local_backend: Option<Arc<crate::LocalStateBackend>>,
}

async fn open_checkpoint_storage(
    storage: CheckpointRuntimeStorage,
    cancellation: &CancellationToken,
) -> Result<OpenedCheckpointStorage, NativeRecoveryError> {
    match storage {
        CheckpointRuntimeStorage::LegacyParts {
            state_backend,
            manifest_root,
        } => Ok(OpenedCheckpointStorage {
            state_backend,
            manifest_root,
            managed_storage: None,
            managed: false,
            local_backend: None,
        }),
        CheckpointRuntimeStorage::Managed(storage) => {
            let opened = storage.open(cancellation).await?;
            let state_backend: Arc<dyn StateBackend> = opened.state_backend();
            let manifest_root = opened.manifest_root().to_owned();
            let local_backend = opened.state_backend();
            Ok(OpenedCheckpointStorage {
                state_backend,
                manifest_root,
                managed_storage: Some(opened),
                managed: true,
                local_backend: Some(local_backend),
            })
        }
        #[cfg(test)]
        CheckpointRuntimeStorage::ManagedTestParts {
            state_backend,
            manifest_root,
        } => Ok(OpenedCheckpointStorage {
            state_backend,
            manifest_root,
            managed_storage: None,
            managed: true,
            local_backend: None,
        }),
    }
}

async fn open_checkpoint_runtime(
    checkpoint: ValidatedCheckpointRuntime,
    cancellation: &CancellationToken,
    native_sequences: Option<Arc<crate::array::NativeSequenceInventory>>,
) -> Result<OpenedCheckpointRuntime, NativeRecoveryError> {
    let ValidatedCheckpointRuntime { spec, identity } = checkpoint;
    let OpenedCheckpointStorage {
        state_backend,
        manifest_root,
        managed_storage,
        managed,
        local_backend,
    } = open_checkpoint_storage(spec.storage, cancellation).await?;
    let key = StateLineageKey::new(&identity.pipeline_name, &identity.pipeline_fingerprint)?;
    let (lineage, join_preload_reader) = open_checkpoint_lineage(
        &state_backend,
        local_backend.as_ref(),
        &key,
        cancellation,
        managed,
    )
    .await?;
    #[cfg(test)]
    configure_join_preload_read_hook(spec.join_preload_read_hook, join_preload_reader.as_ref());
    let transaction = ManifestTransaction::open_cancellable(
        lineage,
        &key,
        &manifest_root,
        spec.config.retained_epochs,
        cancellation,
    )
    .await
    .map_err(|error| sanitize_managed_preflight_error(error, managed, false))?;
    #[cfg(all(test, unix))]
    let transaction = configure_test_manifest_transaction(transaction, &spec.faults);
    let transaction = native_sequences::attach(
        transaction,
        native_sequences.clone(),
        join_preload_reader.as_ref(),
    )?;
    let SelectedCheckpointState {
        selected,
        selected_v4,
        startup_orphans_removed,
    } = select_checkpoint_state(
        &identity,
        &manifest_root,
        managed,
        spec.config.retained_epochs,
    )
    .await?;
    #[cfg(test)]
    let transaction =
        checkpoint_transaction_faults(transaction, spec.faults.clone(), cancellation.clone());
    let transaction = Arc::new(transaction);
    let next_epoch = selected_v4
        .as_ref()
        .map(|selected| selected.next_epoch)
        .or_else(|| selected.as_ref().map(|selected| selected.next_epoch))
        .unwrap_or(Epoch::INITIAL);
    let status = match selected_v4.as_ref() {
        Some(selected) => CheckpointStatusHandle::new_restored(
            &identity,
            Some(Epoch::new(selected.manifest.epoch).expect("manifest epoch is nonzero")),
            selected.runtime_config_changed,
        ),
        None => CheckpointStatusHandle::new(&identity, selected.as_ref()),
    };
    Ok(OpenedCheckpointRuntime {
        transaction,
        native_sequences,
        join_preload_reader,
        _managed_lease: managed_storage,
        manifest_root,
        identity,
        config: spec.config,
        selected,
        selected_v4,
        next_epoch,
        status,
        startup_orphans_removed,
        managed,
        #[cfg(test)]
        faults: spec.faults,
        #[cfg(test)]
        started_gate: spec.started_gate,
    })
}

#[cfg(test)]
fn configure_join_preload_read_hook(
    hook: Option<super::checkpoint_runtime::CheckpointPrepaidReadHook>,
    reader: Option<&Arc<crate::state::LocalStateLineageBackend>>,
) {
    if let (Some(hook), Some(reader)) = (hook, reader) {
        reader.set_prepaid_read_hook(hook);
    }
}

#[cfg(test)]
fn checkpoint_transaction_faults(
    transaction: ManifestTransaction,
    faults: CheckpointFaultInjector,
    cancellation: CancellationToken,
) -> ManifestTransaction {
    transaction.with_fault_hook(Arc::new(move |point| {
        let point = match point {
            ManifestTransactionFaultPoint::StateStage => CheckpointFaultPoint::StateStage,
            ManifestTransactionFaultPoint::ManifestWrite => CheckpointFaultPoint::ManifestWrite,
            ManifestTransactionFaultPoint::ManifestRename => CheckpointFaultPoint::ManifestRename,
            ManifestTransactionFaultPoint::ManifestParentSync => {
                CheckpointFaultPoint::ManifestParentSync
            }
            ManifestTransactionFaultPoint::Compaction => CheckpointFaultPoint::Compaction,
        };
        faults.trigger(point, &cancellation)?;
        if cancellation.is_cancelled() {
            return Err(CalcFlowError::Cancelled {
                run_id: format!("checkpoint:{point:?}"),
            });
        }
        Ok(())
    }))
}

async fn open_checkpoint_lineage(
    state_backend: &Arc<dyn StateBackend>,
    local_backend: Option<&Arc<crate::LocalStateBackend>>,
    key: &StateLineageKey,
    cancellation: &CancellationToken,
    managed: bool,
) -> crate::Result<(
    Arc<dyn crate::StateLineageBackend>,
    Option<Arc<crate::state::LocalStateLineageBackend>>,
)> {
    if let Some(backend) = local_backend {
        let local = Arc::new(
            settle_checkpoint_operation(
                cancellation,
                "lineage-open",
                backend.open_local_lineage(key),
            )
            .await
            .map_err(|error| sanitize_managed_preflight_error(error, managed, false))?,
        );
        let reader = local.supports_prepaid_load().then(|| local.clone());
        Ok((local as Arc<dyn crate::StateLineageBackend>, reader))
    } else {
        let lineage = settle_checkpoint_operation(
            cancellation,
            "lineage-open",
            state_backend.open_lineage(key),
        )
        .await
        .map_err(|error| sanitize_managed_preflight_error(error, managed, false))?;
        Ok((Arc::from(lineage), None))
    }
}

fn sanitize_managed_preflight_error(
    error: CalcFlowError,
    managed: bool,
    manifest_candidate: bool,
) -> CalcFlowError {
    if !managed {
        return error;
    }
    if let CalcFlowError::CheckpointMismatch { message } = &error
        && message.starts_with("static_inputs.")
    {
        return error;
    }
    match error {
        CalcFlowError::Conflict { .. } | CalcFlowError::PlanLeased { .. } => {
            return CalcFlowError::Conflict {
                resource: "managed checkpoint directory".into(),
                key: "active".into(),
            };
        }
        CalcFlowError::Cancelled { .. } => {
            return CalcFlowError::Cancelled {
                run_id: "managed-checkpoint-open".into(),
            };
        }
        _ => {}
    }
    if manifest_candidate {
        return CalcFlowError::CheckpointMismatch {
            message: "checkpoint lineage contains an invalid manifest candidate".into(),
        };
    }
    CalcFlowError::Internal {
        message: "managed checkpoint storage initialization failed".into(),
    }
}

fn sanitize_managed_recovery_error(error: CalcFlowError, managed: bool) -> CalcFlowError {
    if !managed {
        return error;
    }
    safe_managed_recovery_error(&error)
}

fn safe_managed_recovery_error(error: &CalcFlowError) -> CalcFlowError {
    match error {
        CalcFlowError::Cancelled { .. } => CalcFlowError::Cancelled {
            run_id: "managed-checkpoint-recovery".into(),
        },
        CalcFlowError::CheckpointMismatch { message }
            if message.starts_with("native:array_sequence@1 state.") =>
        {
            CalcFlowError::CheckpointMismatch {
                message: message.clone(),
            }
        }
        CalcFlowError::CheckpointMismatch { .. } => CalcFlowError::CheckpointMismatch {
            message: "checkpoint lineage contains invalid recovery data".into(),
        },
        _ => CalcFlowError::Internal {
            message: "managed checkpoint recovery failed".into(),
        },
    }
}

fn sanitize_managed_recovery_failure(
    failure: Arc<RuntimeFailure>,
    managed: bool,
) -> Arc<RuntimeFailure> {
    if !managed || matches!(failure.origin, FailureOrigin::NativeSequenceRecovery { .. }) {
        return failure;
    }
    let error = safe_managed_recovery_error(&failure.error);
    Arc::new(RuntimeFailure {
        origin: FailureOrigin::Preflight,
        error,
    })
}

async fn settle_checkpoint_operation<T>(
    cancellation: &CancellationToken,
    operation: &str,
    future: impl Future<Output = crate::Result<T>>,
) -> crate::Result<T> {
    if cancellation.is_cancelled() {
        return Err(checkpoint_cancellation_error(operation));
    }
    tokio::pin!(future);
    tokio::select! {
        biased;
        () = cancellation.cancelled() => {
            let _ = future.await;
            Err(checkpoint_cancellation_error(operation))
        }
        result = &mut future => result,
    }
}

fn checkpoint_cancellation_error(operation: &str) -> CalcFlowError {
    CalcFlowError::Cancelled {
        run_id: format!("checkpoint:{operation}"),
    }
}

async fn cancel_after_operator_entry(
    launch_id: LaunchId,
    core: &JobCore,
    runtime: &mut RegisteredRuntime,
) -> Option<DriverReport> {
    #[cfg(test)]
    if let Some(probe) = &core.launch_probe {
        probe
            .pause_at(TestLaunchCheckpoint::AfterOperatorEntry)
            .await;
    }
    if !core.launch_cancel.is_cancelled() {
        return None;
    }
    runtime.supervisor.cancel();
    let report = runtime.supervisor.join_all().await;
    Some(cancelled_driver_report_with_task_cleanup(
        launch_id,
        report,
        &RuntimeTaskProgress {
            sources: BTreeMap::new(),
            sinks: BTreeMap::new(),
        },
        &core.metrics,
    ))
}

#[derive(Debug)]
enum EntryFailure {
    Failed(Arc<RuntimeFailure>),
    Cancelled,
}

struct RegisteredRuntime {
    supervisor: SupervisorLoan,
    data_gate: watch::Sender<bool>,
    source_outputs: BTreeMap<String, Vec<OperatorEdgeSender>>,
    inline_pipelines: BTreeMap<String, super::SharedInlinePipeline>,
    sink_inputs: BTreeMap<String, EdgeReceiver>,
}

struct RuntimeTaskProgress {
    sources: BTreeMap<String, SourceProgress>,
    sinks: BTreeMap<String, SinkProgress>,
}

#[derive(Clone)]
struct OperatorCheckpointRegistration {
    acks: mpsc::Sender<OperatorCheckpointAck>,
    transaction: Arc<ManifestTransaction>,
    terminal_ready: mpsc::Sender<String>,
    terminal_commands: Arc<Mutex<BTreeMap<String, mpsc::Receiver<OperatorCheckpointCommand>>>>,
    #[cfg(test)]
    faults: CheckpointFaultInjector,
    #[cfg(test)]
    fault_cancellation: CancellationToken,
}

impl OperatorCheckpointRegistration {
    fn port(&self, node_id: &str) -> OperatorCheckpointPort {
        OperatorCheckpointPort {
            acks: self.acks.clone(),
            transaction: Some(Arc::clone(&self.transaction)),
            terminal: Some(OperatorTerminalPort {
                ready: self.terminal_ready.clone(),
                commands: self
                    .terminal_commands
                    .lock()
                    .remove(node_id)
                    .expect("checkpoint wiring covers every validated operator"),
            }),
            #[cfg(test)]
            alignment_fault: Some({
                let faults = self.faults.clone();
                let cancellation = self.fault_cancellation.clone();
                Arc::new(move || {
                    faults.trigger(CheckpointFaultPoint::PartialAlignment, &cancellation)
                })
            }),
        }
    }
}

struct SinkCheckpointCommands {
    all: BTreeMap<String, mpsc::Sender<SinkCheckpointCommand>>,
    periodic: BTreeMap<String, mpsc::Sender<SinkCheckpointCommand>>,
}

impl SinkCheckpointCommands {
    fn for_epoch(&self, terminal: bool) -> &BTreeMap<String, mpsc::Sender<SinkCheckpointCommand>> {
        if terminal { &self.all } else { &self.periodic }
    }

    fn ordinary_outputs(&self) -> impl Iterator<Item = &String> {
        self.all
            .keys()
            .filter(|id| !self.periodic.contains_key(*id))
    }
}

struct LiveCheckpointChannels {
    operator: OperatorCheckpointRegistration,
    operator_acks: mpsc::Receiver<OperatorCheckpointAck>,
    operator_terminal_ready: mpsc::Receiver<String>,
    operator_commands: BTreeMap<String, mpsc::Sender<OperatorCheckpointCommand>>,
    sink_ack_sender: mpsc::Sender<SinkCheckpointAck>,
    sink_acks: mpsc::Receiver<SinkCheckpointAck>,
    sink_finalization_sender: Option<mpsc::Sender<SinkFinalizeAck>>,
    sink_finalizations: mpsc::Receiver<SinkFinalizeAck>,
    sink_terminal_ready_sender: mpsc::Sender<String>,
    sink_terminal_ready: mpsc::Receiver<String>,
    sink_commands: SinkCheckpointCommands,
    sink_command_receivers: BTreeMap<String, mpsc::Receiver<SinkCheckpointCommand>>,
}

impl LiveCheckpointChannels {
    fn new(
        plan: &StreamRuntimePlanParts,
        sources: &BTreeMap<String, SourceBinding>,
        sinks: &BTreeMap<String, Vec<ValidatedOrdinarySink>>,
        transaction: Arc<ManifestTransaction>,
        #[cfg(test)] faults: CheckpointFaultInjector,
        #[cfg(test)] fault_cancellation: CancellationToken,
    ) -> Self {
        let participant_count = plan
            .nodes
            .len()
            .saturating_add(sources.len())
            .saturating_add(sinks.len());
        let capacity = participant_count.max(4);
        let (operator_tx, operator_rx) = mpsc::channel(capacity);
        let (operator_terminal_tx, operator_terminal_rx) = mpsc::channel(capacity);
        let (sink_tx, sink_rx) = mpsc::channel(capacity);
        let (finalization_tx, finalization_rx) = mpsc::channel(capacity);
        let (sink_terminal_tx, sink_terminal_rx) = mpsc::channel(capacity);
        let mut operator_commands = BTreeMap::new();
        let mut operator_command_receivers = BTreeMap::new();
        for node in &plan.nodes {
            let (sender, receiver) = mpsc::channel(capacity);
            let operator_id = node.operator_id.as_str().to_owned();
            operator_commands.insert(operator_id.clone(), sender);
            operator_command_receivers.insert(operator_id, receiver);
        }
        let mut sink_commands = SinkCheckpointCommands {
            all: BTreeMap::new(),
            periodic: BTreeMap::new(),
        };
        let mut sink_command_receivers = BTreeMap::new();
        for (output_id, bindings) in sinks {
            let (sender, receiver) = mpsc::channel(capacity);
            if !is_ordinary_sink_output(bindings) {
                sink_commands
                    .periodic
                    .insert(output_id.clone(), sender.clone());
            }
            sink_commands.all.insert(output_id.clone(), sender);
            sink_command_receivers.insert(output_id.clone(), receiver);
        }
        Self {
            operator: OperatorCheckpointRegistration {
                acks: operator_tx,
                transaction,
                terminal_ready: operator_terminal_tx,
                terminal_commands: Arc::new(Mutex::new(operator_command_receivers)),
                #[cfg(test)]
                faults,
                #[cfg(test)]
                fault_cancellation,
            },
            operator_acks: operator_rx,
            operator_terminal_ready: operator_terminal_rx,
            operator_commands,
            sink_ack_sender: sink_tx,
            sink_acks: sink_rx,
            sink_finalization_sender: Some(finalization_tx),
            sink_finalizations: finalization_rx,
            sink_terminal_ready_sender: sink_terminal_tx,
            sink_terminal_ready: sink_terminal_rx,
            sink_commands,
            sink_command_receivers,
        }
    }

    fn take_sink_port(&mut self, output_id: &str, initial_epoch: Epoch) -> SinkCheckpointPort {
        let finalizations = if self.sink_command_receivers.len() == 1 {
            self.sink_finalization_sender
                .take()
                .expect("checkpoint wiring retains its finalization sender")
        } else {
            self.sink_finalization_sender
                .as_ref()
                .expect("checkpoint wiring retains its finalization sender")
                .clone()
        };
        SinkCheckpointPort {
            initial_epoch,
            acks: self.sink_ack_sender.clone(),
            commands: self
                .sink_command_receivers
                .remove(output_id)
                .expect("checkpoint wiring covers every validated sink output"),
            finalizations,
            terminal_ready: Some(self.sink_terminal_ready_sender.clone()),
            transaction: Some(Arc::clone(&self.operator.transaction)),
        }
    }
}

#[cfg(test)]
type OperatorEndpoints = (
    BTreeMap<String, OperatorEdgeSender>,
    BTreeMap<String, OperatorEdgeReceiver>,
);

#[cfg(test)]
fn create_runtime_channels(
    plan: &StreamRuntimePlanParts,
    metrics: &MetricsRecorder,
) -> crate::Result<OperatorEndpoints> {
    let channels = create_runtime_edges(plan, &BTreeMap::new(), false, metrics)?;
    Ok((channels.senders, channels.receivers))
}

struct RuntimeChannels {
    senders: BTreeMap<String, OperatorEdgeSender>,
    receivers: BTreeMap<String, OperatorEdgeReceiver>,
    local_owners: BTreeMap<String, Vec<LocalEdgeOwner>>,
}

fn create_runtime_edges(
    plan: &StreamRuntimePlanParts,
    layout: &BTreeMap<String, operator_fusion::FusionProof>,
    expression_chain: bool,
    metrics: &MetricsRecorder,
) -> crate::Result<RuntimeChannels> {
    let local_edges: BTreeMap<_, _> = layout
        .iter()
        .flat_map(|(head, proof)| proof.edges().iter().map(move |edge| (edge.as_str(), head)))
        .collect();
    let mut channels = RuntimeChannels {
        senders: BTreeMap::new(),
        receivers: BTreeMap::new(),
        local_owners: BTreeMap::new(),
    };
    for (edge_id, edge) in &plan.edges {
        let (sender, receiver) =
            if expression_chain && edge.kind == crate::pipeline::RuntimeEdgeKind::Internal {
                direct_expression_edge(edge_id.clone(), edge.budget, metrics)?
            } else if let Some(head) = local_edges.get(edge_id.as_str()) {
                let (sender, receiver, owner) = local_edge(edge_id.clone(), edge.budget, metrics)?;
                channels
                    .local_owners
                    .entry((*head).clone())
                    .or_default()
                    .push(owner);
                (
                    OperatorEdgeSender::Local(sender),
                    OperatorEdgeReceiver::Local(receiver),
                )
            } else {
                let (sender, receiver) =
                    edge_channel_with_metrics(edge_id.clone(), edge.budget, metrics)?;
                (sender.into(), receiver.into())
            };
        channels.senders.insert(edge_id.clone(), sender);
        channels.receivers.insert(edge_id.clone(), receiver);
    }
    Ok(channels)
}

fn inline_admission(
    plan: &StreamRuntimePlanParts,
    restores: &BTreeMap<String, OperatorRestoreState>,
    checkpoint: Option<&OperatorCheckpointRegistration>,
) -> bool {
    plan.source_routes.len() == 1
        && plan.static_input_ids.is_empty()
        && restores.is_empty()
        && checkpoint.is_none()
        && !plan.nodes.is_empty()
        && plan
            .requirements
            .delivery
            .values()
            .all(|guarantee| *guarantee != crate::DeliveryGuarantee::ExactlyOnce)
        && plan.nodes.iter().all(inline_admits_node)
}

fn inline_admits_node(node: &RuntimeStreamNode) -> bool {
    node.input_ports.len() == 1
        && node.ingress_edges.len() == 1
        && matches!(
            node.operator,
            crate::pipeline::CompiledStreamOperator::Expression(_)
                | crate::pipeline::CompiledStreamOperator::SyncExpression(_)
                | crate::pipeline::CompiledStreamOperator::Rolling(_)
                | crate::pipeline::CompiledStreamOperator::SyncRolling(_)
                | crate::pipeline::CompiledStreamOperator::CrossSection(_)
                | crate::pipeline::CompiledStreamOperator::SyncCrossSection(_)
                | crate::pipeline::CompiledStreamOperator::NativeSequence(_)
                | crate::pipeline::CompiledStreamOperator::SyncArraySequence(_)
        )
}

fn create_inline_runtime_edges(
    plan: &StreamRuntimePlanParts,
    metrics: &MetricsRecorder,
) -> crate::Result<RuntimeChannels> {
    let mut channels = RuntimeChannels {
        senders: BTreeMap::new(),
        receivers: BTreeMap::new(),
        local_owners: BTreeMap::new(),
    };
    for (edge_id, edge) in &plan.edges {
        let (sender, receiver) = if edge.kind == crate::pipeline::RuntimeEdgeKind::SinkBoundary {
            let (sender, receiver) =
                edge_channel_with_metrics(edge_id.clone(), edge.budget, metrics)?;
            (sender.into(), receiver.into())
        } else {
            let (sender, receiver) = session_edge(edge_id.clone(), edge.budget)?;
            (
                OperatorEdgeSender::Session(sender),
                OperatorEdgeReceiver::Session(receiver),
            )
        };
        channels.senders.insert(edge_id.clone(), sender);
        channels.receivers.insert(edge_id.clone(), receiver);
    }
    Ok(channels)
}

pub(super) fn take_node_ingresses(
    node: &RuntimeStreamNode,
    receivers: &mut BTreeMap<String, OperatorEdgeReceiver>,
) -> crate::Result<BTreeMap<String, OperatorIngress>> {
    node.ingress_edges
        .iter()
        .map(|(ingress, edge_id)| {
            let receiver = receivers
                .remove(edge_id)
                .ok_or_else(|| CalcFlowError::Internal {
                    message: format!(
                        "operator {:?} ingress {:?} lost edge {:?}",
                        node.node_id, ingress, edge_id
                    ),
                })?;
            Ok((
                ingress.clone(),
                OperatorIngress::new(ingress.as_str(), edge_id.clone(), receiver),
            ))
        })
        .collect()
}

pub(super) fn take_node_outputs(
    node: &RuntimeStreamNode,
    senders: &mut BTreeMap<String, OperatorEdgeSender>,
) -> crate::Result<BTreeMap<String, Vec<OperatorEdgeSender>>> {
    node.output_edges
        .iter()
        .map(|(port, edge_ids)| {
            let outputs = edge_ids
                .iter()
                .map(|edge_id| {
                    senders
                        .remove(edge_id)
                        .ok_or_else(|| CalcFlowError::Internal {
                            message: format!(
                                "operator {:?} output {:?} lost edge {:?}",
                                node.node_id, port, edge_id
                            ),
                        })
                })
                .collect::<crate::Result<Vec<_>>>()?;
            Ok((port.clone(), outputs))
        })
        .collect()
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum OperatorEntryTransport {
    Tasks,
    Inline,
    ExpressionChain,
}

#[cfg(test)]
impl From<bool> for OperatorEntryTransport {
    fn from(inline: bool) -> Self {
        if inline { Self::Inline } else { Self::Tasks }
    }
}

fn run_operator_entry(
    plan: StreamRuntimePlanParts,
    context: &super::StreamJobContext,
    core: &Arc<JobCore>,
    cancellation: &CancellationToken,
    restores: BTreeMap<String, OperatorRestoreState>,
    checkpoint: Option<OperatorCheckpointRegistration>,
    transport: impl Into<OperatorEntryTransport>,
) -> impl Future<Output = Result<RegisteredRuntime, EntryFailure>> + Send {
    Box::pin(run_operator_entry_inner(
        plan,
        context,
        core,
        cancellation,
        restores,
        checkpoint,
        transport.into(),
    ))
}

async fn run_operator_entry_inner(
    plan: StreamRuntimePlanParts,
    context: &super::StreamJobContext,
    core: &Arc<JobCore>,
    cancellation: &CancellationToken,
    mut restores: BTreeMap<String, OperatorRestoreState>,
    checkpoint: Option<OperatorCheckpointRegistration>,
    transport: OperatorEntryTransport,
) -> Result<RegisteredRuntime, EntryFailure> {
    let supervisor = TaskSupervisor::new_with_terminal_arbiter(
        cancellation.clone(),
        core.terminal_arbiter.clone(),
    );
    let mut supervisor = core.supervision.install(
        supervisor,
        #[cfg(test)]
        core.entity_work.clone(),
        core.sql_recovery.clone(),
        #[cfg(test)]
        core.gather_work.clone(),
    );
    core.runtime_status.lock().tasks = supervisor.registry();
    let (entry_tx, _) = watch::channel(false);
    let (data_tx, _) = watch::channel(false);
    let (ack_tx, mut ack_rx) = mpsc::unbounded_channel();
    let EntryTransportLayout {
        pipeline,
        chain,
        layout,
        channels:
            RuntimeChannels {
                mut senders,
                mut receivers,
                mut local_owners,
            },
    } = prepare_entry_transport(
        &plan,
        context,
        core,
        &restores,
        checkpoint.as_ref(),
        transport,
    )
    .await?;
    let node_count = if pipeline { 0 } else { plan.nodes.len() };
    let native_entries = native_sequences::entry_nodes(&plan, &restores, context);
    let registration = &mut OperatorRegistration {
        next_node_order: 0,
        context,
        core,
        entry_tx: &entry_tx,
        data_tx: &data_tx,
        ack_tx: &ack_tx,
        senders: &mut senders,
        receivers: &mut receivers,
        local_owners: &mut local_owners,
        supervisor: &mut supervisor,
        metrics: &core.metrics,
        runtime_status: &core.runtime_status,
        restores: &mut restores,
        checkpoint: checkpoint.as_ref(),
    };
    let source_routes = plan.source_routes;
    let sink_routes = plan.sink_routes;
    let inline_pipelines = match Box::pin(prepare_entry_nodes(
        plan.nodes,
        source_routes.keys().next().cloned(),
        pipeline,
        layout,
        chain,
        registration,
    ))
    .await
    {
        Ok(pipelines) => pipelines,
        Err(failure) => return fail_registered_entry(&mut supervisor, failure).await,
    };
    if !restores.is_empty() {
        return fail_registered_entry(
            &mut supervisor,
            preflight_entry_failure(CalcFlowError::CheckpointMismatch {
                message: "checkpoint restore contains an unknown operator".into(),
            }),
        )
        .await;
    }
    acknowledge_operator_entry(
        core,
        &mut supervisor,
        ack_tx,
        &mut ack_rx,
        entry_tx,
        &native_entries,
        node_count,
    )
    .await?;
    finish_registered_entry(
        source_routes,
        sink_routes,
        supervisor,
        data_tx,
        senders,
        receivers,
        inline_pipelines,
    )
    .await
}

struct EntryTransportLayout {
    pipeline: bool,
    chain: Option<ExpressionChain>,
    layout: BTreeMap<String, operator_fusion::FusionProof>,
    channels: RuntimeChannels,
}

async fn prepare_entry_transport(
    plan: &StreamRuntimePlanParts,
    context: &super::StreamJobContext,
    core: &JobCore,
    restores: &BTreeMap<String, OperatorRestoreState>,
    checkpoint: Option<&OperatorCheckpointRegistration>,
    transport: OperatorEntryTransport,
) -> Result<EntryTransportLayout, EntryFailure> {
    let pipeline =
        transport == OperatorEntryTransport::Inline && inline_admission(plan, restores, checkpoint);
    let chain = if transport == OperatorEntryTransport::ExpressionChain {
        tokio::select! {
            biased;
            () = core.launch_cancel.cancelled() => return Err(EntryFailure::Cancelled),
            chain = ExpressionChain::prepare(plan, context, restores) => chain,
        }
    } else {
        None
    };
    let direct_chain = matches!(&chain, Some(ExpressionChain::Direct(_)));
    let layout = if pipeline || direct_chain {
        BTreeMap::new()
    } else {
        operator_fusion::plan_fusion(plan)
    };
    let channels = if pipeline {
        create_inline_runtime_edges(plan, &core.metrics)
    } else {
        create_runtime_edges(plan, &layout, direct_chain, &core.metrics)
    }
    .map_err(preflight_entry_failure)?;
    Ok(EntryTransportLayout {
        pipeline,
        chain,
        layout,
        channels,
    })
}

async fn finish_registered_entry(
    source_routes: BTreeMap<String, RuntimeSourceRoute>,
    sink_routes: BTreeMap<String, RuntimeSinkRoute>,
    mut supervisor: SupervisorLoan,
    data_tx: watch::Sender<bool>,
    mut senders: BTreeMap<String, OperatorEdgeSender>,
    mut receivers: BTreeMap<String, OperatorEdgeReceiver>,
    inline_pipelines: BTreeMap<String, super::SharedInlinePipeline>,
) -> Result<RegisteredRuntime, EntryFailure> {
    let endpoints =
        take_boundary_endpoints(source_routes, sink_routes, &mut senders, &mut receivers);
    let (source_outputs, sink_inputs) = match endpoints {
        Ok(endpoints) if senders.is_empty() && receivers.is_empty() => endpoints,
        Ok(_) => {
            return fail_registered_entry(
                &mut supervisor,
                preflight_entry_failure(CalcFlowError::Internal {
                    message: "runtime topology left unowned channel endpoints".into(),
                }),
            )
            .await;
        }
        Err(failure) => return fail_registered_entry(&mut supervisor, failure).await,
    };
    Ok(RegisteredRuntime {
        supervisor,
        data_gate: data_tx,
        source_outputs,
        inline_pipelines,
        sink_inputs,
    })
}

struct OperatorRegistration<'a> {
    next_node_order: usize,
    context: &'a super::StreamJobContext,
    core: &'a Arc<JobCore>,
    entry_tx: &'a watch::Sender<bool>,
    data_tx: &'a watch::Sender<bool>,
    ack_tx: &'a mpsc::UnboundedSender<super::operator_task::OperatorEntryAck>,
    senders: &'a mut BTreeMap<String, OperatorEdgeSender>,
    receivers: &'a mut BTreeMap<String, OperatorEdgeReceiver>,
    local_owners: &'a mut BTreeMap<String, Vec<LocalEdgeOwner>>,
    supervisor: &'a mut TaskSupervisor,
    metrics: &'a MetricsRecorder,
    runtime_status: &'a Mutex<RuntimeStatus>,
    restores: &'a mut BTreeMap<String, OperatorRestoreState>,
    checkpoint: Option<&'a OperatorCheckpointRegistration>,
}

async fn prepare_entry_nodes(
    nodes: Vec<RuntimeStreamNode>,
    binding_id: Option<String>,
    pipeline: bool,
    layout: BTreeMap<String, operator_fusion::FusionProof>,
    chain: Option<ExpressionChain>,
    registration: &mut OperatorRegistration<'_>,
) -> Result<BTreeMap<String, super::SharedInlinePipeline>, EntryFailure> {
    if pipeline {
        return Box::pin(prepare_inline_nodes(
            nodes,
            binding_id.expect("inline admission requires one source"),
            registration,
        ))
        .await;
    }
    match chain {
        Some(ExpressionChain::Direct(stages)) => {
            ExpressionChain::register(stages, nodes, registration)?;
        }
        Some(ExpressionChain::Fallback(prepared)) => {
            register_operator_nodes(nodes, layout, registration, prepared)?;
        }
        None => register_operator_nodes(nodes, layout, registration, BTreeMap::new())?,
    }
    Ok(BTreeMap::new())
}

fn register_operator_nodes(
    nodes: Vec<RuntimeStreamNode>,
    mut layout: BTreeMap<String, operator_fusion::FusionProof>,
    registration: &mut OperatorRegistration<'_>,
    mut prepared_expressions: PreparedExpressions,
) -> Result<(), EntryFailure> {
    let mut prepared = BTreeMap::new();
    let mut original_order = Vec::new();
    for (ordinal, node) in nodes.into_iter().enumerate() {
        let inputs = prepare_operator_task(node, registration)?;
        let token = registration
            .supervisor
            .reserve_logical(format!("operator:{}", inputs.node_id));
        original_order.push(inputs.node_id.clone());
        prepared.insert(inputs.node_id.clone(), (ordinal, inputs, token));
    }
    let mut groups = Vec::new();
    for node_id in original_order {
        if !prepared.contains_key(&node_id) {
            continue;
        }
        let proof = layout.remove(&node_id);
        let members = if let Some(proof) = &proof {
            proof
                .members()
                .iter()
                .map(|(id, ordinal)| {
                    let (actual_ordinal, inputs, token) = prepared.remove(id).ok_or_else(|| {
                        preflight_entry_failure(CalcFlowError::Internal {
                            message: format!("fusion member {id:?} is missing or already claimed"),
                        })
                    })?;
                    if *ordinal != actual_ordinal {
                        return Err(preflight_entry_failure(CalcFlowError::Internal {
                            message: format!(
                                "fusion member {id:?} changed its original registration ordinal"
                            ),
                        }));
                    }
                    Ok((inputs, token))
                })
                .collect::<Result<Vec<_>, EntryFailure>>()?
        } else {
            let (_, inputs, token) = prepared
                .remove(&node_id)
                .expect("unclaimed original member exists");
            vec![(inputs, token)]
        };
        let owners = registration
            .local_owners
            .remove(&node_id)
            .unwrap_or_default();
        groups.push(
            prepare_operator_task_group(members, proof, owners, &mut prepared_expressions)
                .map_err(preflight_entry_failure)?,
        );
    }
    if !prepared.is_empty() || !layout.is_empty() || !registration.local_owners.is_empty() {
        return Err(preflight_entry_failure(CalcFlowError::Internal {
            message: "fusion layout left unowned members or local edges".into(),
        }));
    }
    for group in groups {
        registration.supervisor.spawn_prepared_group(group);
    }
    Ok(())
}

async fn prepare_inline_nodes(
    nodes: Vec<RuntimeStreamNode>,
    binding_id: String,
    registration: &mut OperatorRegistration<'_>,
) -> Result<BTreeMap<String, super::SharedInlinePipeline>, EntryFailure> {
    let mut prepared = Vec::with_capacity(nodes.len());
    let mut reservations = Vec::with_capacity(nodes.len());
    for (node_index, node) in nodes.into_iter().enumerate() {
        let mut inputs = prepare_operator_task(node, registration)?;
        for senders in inputs.outputs.values() {
            for sender in senders {
                sender.set_session_producer(node_index);
            }
        }
        let reservation = registration
            .supervisor
            .reserve_logical(format!("operator:{}", inputs.node_id));
        let task_id = reservation.task_id();
        reservations.push(reservation);
        inputs.context.bind_task_id(task_id);
        #[cfg(test)]
        if let Some(client) = &mut inputs.entity_work {
            client.activate(task_id);
        }
        if let Some(client) = &mut inputs.sql_recovery {
            client.activate(task_id);
        }
        let operator = super::operator_task::caller_driven::CallerDrivenOperator::prepare(inputs)
            .await
            .map_err(preflight_entry_failure)?;
        prepared.push(operator);
    }
    Ok(BTreeMap::from([(
        binding_id,
        super::InlinePipeline::new_shared(prepared, reservations, true),
    )]))
}

fn prepare_operator_task(
    node: RuntimeStreamNode,
    registration: &mut OperatorRegistration<'_>,
) -> Result<OperatorTaskInputs, EntryFailure> {
    let node_id = node.operator_id.as_str().to_owned();
    debug_assert_eq!(node.node_id, node_id);
    let progress = OperatorProgress::with_optional_rolling_metrics(
        registration
            .runtime_status
            .lock()
            .rolling_metrics
            .get(&node_id)
            .cloned(),
    );
    let ingresses =
        take_node_ingresses(&node, registration.receivers).map_err(preflight_entry_failure)?;
    let outputs =
        take_node_outputs(&node, registration.senders).map_err(preflight_entry_failure)?;
    let task_context = registration
        .context
        .for_node(&node_id)
        .map_err(preflight_entry_failure)?;
    let node_order = registration.next_node_order;
    registration.next_node_order += 1;
    let inputs = OperatorTaskInputs {
        sql_recovery: CheckpointWorkOperator::handles(&node.operator).then(|| SqlRecoveryClient {
            owner: registration.core.sql_recovery.clone(),
            node_order,
            task_id: None,
        }),
        late_output_ports: node.late_output_ports,
        #[cfg(test)]
        entity_work: matches!(
            &node.operator,
            crate::pipeline::CompiledStreamOperator::Rolling(_)
        )
        .then(|| {
            registration
                .core
                .entity_work
                .unbound_client(format!("operator:{node_id}").into())
        }),
        node_id: node_id.clone(),
        operator: node.operator,
        checkpoint_capability: node.checkpoint_capability,
        ingresses,
        outputs,
        output_ports: node.output_ports,
        context: task_context,
        progress: progress.clone(),
        metrics: registration
            .metrics
            .operator(&node_id)
            .map_err(preflight_entry_failure)?,
        entry_gate: registration.entry_tx.subscribe(),
        entry_ack: registration.ack_tx.clone(),
        data_gate: registration.data_tx.subscribe(),
        launch_cancel: registration.core.launch_cancel.clone(),
        checkpoint: registration
            .checkpoint
            .map(|checkpoint| checkpoint.port(&node_id)),
        restore: registration.restores.remove(&node_id),
    };
    registration
        .runtime_status
        .lock()
        .nodes
        .insert(node_id, progress);
    Ok(inputs)
}

async fn acknowledge_operator_entry(
    core: &Arc<JobCore>,
    supervisor: &mut SupervisorLoan,
    ack_tx: mpsc::UnboundedSender<super::operator_task::OperatorEntryAck>,
    ack_rx: &mut mpsc::UnboundedReceiver<super::operator_task::OperatorEntryAck>,
    entry_tx: watch::Sender<bool>,
    native_entries: &BTreeSet<String>,
    node_count: usize,
) -> Result<(), EntryFailure> {
    drop(ack_tx);
    let _ = entry_tx.send(true);
    await_operator_entry(node_count, core, ack_rx, supervisor, native_entries).await
}

async fn await_operator_entry(
    node_count: usize,
    core: &Arc<JobCore>,
    ack_rx: &mut mpsc::UnboundedReceiver<super::operator_task::OperatorEntryAck>,
    supervisor: &mut TaskSupervisor,
    native_entries: &BTreeSet<String>,
) -> Result<(), EntryFailure> {
    let mut acks = Vec::with_capacity(node_count);
    for _ in 0..node_count {
        let ack = tokio::select! {
            biased;
            () = core.launch_cancel.cancelled() => None,
            ack = ack_rx.recv() => ack,
        };
        let Some(ack) = ack else {
            break;
        };
        acks.push(ack);
    }
    let entry_failure = if acks.len() != node_count && !core.launch_cancel.is_cancelled() {
        Some(Arc::new(RuntimeFailure {
            origin: FailureOrigin::Preflight,
            error: CalcFlowError::Internal {
                message: "operator entry ack channel closed early".into(),
            },
        }))
    } else {
        acks.sort_by(|left, right| left.node_id.cmp(&right.node_id));
        acks.into_iter().find_map(|ack| {
            ack.result.err().map(|error| {
                Arc::new(RuntimeFailure {
                    origin: if native_entries.contains(&ack.node_id) {
                        FailureOrigin::NativeSequenceRecovery {
                            node_id: ack.node_id,
                        }
                    } else {
                        FailureOrigin::OperatorEntry {
                            node_id: ack.node_id,
                        }
                    },
                    error,
                })
            })
        })
    };
    if let Some(primary) = entry_failure {
        return fail_registered_entry(supervisor, EntryFailure::Failed(primary)).await;
    }
    if core.launch_cancel.is_cancelled() {
        return fail_registered_entry(supervisor, EntryFailure::Cancelled).await;
    }
    Ok(())
}

type BoundaryEndpoints = (
    BTreeMap<String, Vec<OperatorEdgeSender>>,
    BTreeMap<String, EdgeReceiver>,
);

fn take_boundary_endpoints(
    source_routes: BTreeMap<String, RuntimeSourceRoute>,
    sink_routes: BTreeMap<String, RuntimeSinkRoute>,
    senders: &mut BTreeMap<String, OperatorEdgeSender>,
    receivers: &mut BTreeMap<String, OperatorEdgeReceiver>,
) -> Result<BoundaryEndpoints, EntryFailure> {
    let source_outputs = source_routes
        .into_iter()
        .map(|(binding_id, route)| {
            let sender = senders.remove(&route.edge_id).ok_or_else(|| {
                EntryFailure::Failed(Arc::new(RuntimeFailure {
                    origin: FailureOrigin::Preflight,
                    error: CalcFlowError::Internal {
                        message: format!(
                            "source route {:?} lost edge {:?}",
                            binding_id, route.edge_id
                        ),
                    },
                }))
            })?;
            Ok((binding_id, vec![sender]))
        })
        .collect::<Result<BTreeMap<_, _>, EntryFailure>>()?;
    let sink_inputs = sink_routes
        .into_iter()
        .map(|(output_id, route)| {
            let receiver = receivers.remove(&route.edge_id).ok_or_else(|| {
                EntryFailure::Failed(Arc::new(RuntimeFailure {
                    origin: FailureOrigin::Preflight,
                    error: CalcFlowError::Internal {
                        message: format!(
                            "sink route {:?} lost edge {:?}",
                            output_id, route.edge_id
                        ),
                    },
                }))
            })?;
            Ok((
                output_id,
                receiver.into_physical().map_err(preflight_entry_failure)?,
            ))
        })
        .collect::<Result<BTreeMap<_, _>, EntryFailure>>()?;
    Ok((source_outputs, sink_inputs))
}

fn preflight_entry_failure(error: CalcFlowError) -> EntryFailure {
    EntryFailure::Failed(Arc::new(RuntimeFailure {
        origin: FailureOrigin::Preflight,
        error,
    }))
}

async fn fail_registered_entry<T>(
    supervisor: &mut TaskSupervisor,
    failure: EntryFailure,
) -> Result<T, EntryFailure> {
    supervisor.cancel();
    let _ = supervisor.join_all().await;
    Err(failure)
}

fn connector_resources(
    sources: BTreeMap<String, SourceBinding>,
    sinks: BTreeMap<String, Vec<ValidatedOrdinarySink>>,
) -> Vec<ConnectorResource> {
    let mut resources = Vec::new();
    for (binding_id, binding) in sources {
        resources.push(ConnectorResource::Source {
            binding_id,
            binding: Box::new(binding),
        });
    }
    for (output_id, bindings) in sinks {
        for (configured_index, sink) in bindings.into_iter().enumerate() {
            resources.push(ConnectorResource::Sink {
                output_id: output_id.clone(),
                sink_id: sink.sink_id,
                configured_index,
                binding: sink.binding,
            });
        }
    }
    resources
}

fn opened_connector_bindings(
    resources: Vec<ConnectorResource>,
) -> (
    BTreeMap<String, SourceBinding>,
    BTreeMap<String, Vec<ValidatedOrdinarySink>>,
) {
    let mut sources = BTreeMap::new();
    let mut sinks = BTreeMap::<String, Vec<(usize, ValidatedOrdinarySink)>>::new();
    for resource in resources {
        match resource {
            ConnectorResource::Source {
                binding_id,
                binding,
            } => {
                sources.insert(binding_id, *binding);
            }
            ConnectorResource::Sink {
                output_id,
                sink_id,
                configured_index,
                binding,
            } => sinks
                .entry(output_id)
                .or_default()
                .push((configured_index, ValidatedOrdinarySink { sink_id, binding })),
        }
    }
    let sinks = sinks
        .into_iter()
        .map(|(output_id, mut bindings)| {
            bindings.sort_by_key(|(index, _)| *index);
            (
                output_id,
                bindings.into_iter().map(|(_, binding)| binding).collect(),
            )
        })
        .collect();
    (sources, sinks)
}

fn select_operator_entry_transport(
    prepared: &super::progress::PreparedStreamJob,
    durable_progress: Option<&DurableProgressRestore>,
    checkpoint: Option<&OpenedCheckpointRuntime>,
    sources: &BTreeMap<String, SourceBinding>,
    sinks: &BTreeMap<String, Vec<ValidatedOrdinarySink>>,
) -> OperatorEntryTransport {
    if can_use_direct_source_progress(prepared, durable_progress, checkpoint) {
        OperatorEntryTransport::Inline
    } else if checkpoint.is_some_and(|runtime| runtime.managed)
        && sinks.len() == 1
        && sinks.values().all(|bindings| bindings.len() == 1)
        && admits_expression_chain_source(prepared, sources)
    {
        OperatorEntryTransport::ExpressionChain
    } else {
        OperatorEntryTransport::Tasks
    }
}

fn admits_expression_chain_source(
    prepared: &super::progress::PreparedStreamJob,
    sources: &BTreeMap<String, SourceBinding>,
) -> bool {
    const MAX_MULTI_WORKER_CHAIN_BATCH_ROWS: usize = 64;
    let [binding] = prepared.bindings.as_ref() else {
        return false;
    };
    let Some(workers) = tokio::runtime::Handle::try_current()
        .ok()
        .map(|handle| handle.metrics().num_workers())
    else {
        return false;
    };
    let Some(source) = sources.get(binding.identity.as_str()) else {
        return false;
    };
    workers == 1
        || source.sampled_capabilities().max_batch_rows <= MAX_MULTI_WORKER_CHAIN_BATCH_ROWS
}

fn can_use_direct_source_progress(
    prepared: &super::progress::PreparedStreamJob,
    durable_progress: Option<&DurableProgressRestore>,
    checkpoint: Option<&OpenedCheckpointRuntime>,
) -> bool {
    durable_progress.is_none()
        && checkpoint.is_none()
        && prepared.bindings.len() == 1
        && matches!(
            prepared.bindings[0].normalized_watermark,
            NormalizedWatermarkMode::SourceProvided { .. }
        )
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "boundary registration wires the validated sources, sinks, progress, and checkpoint owner"
)]
fn register_boundary_tasks(
    runtime: &mut RegisteredRuntime,
    context: &super::StreamJobContext,
    sources: BTreeMap<String, SourceBinding>,
    sinks: BTreeMap<String, Vec<ValidatedOrdinarySink>>,
    prepared_progress: super::progress::PreparedStreamJob,
    durable_progress: Option<&DurableProgressRestore>,
    checkpoint: Option<OpenedCheckpointRuntime>,
    mut checkpoint_channels: Option<LiveCheckpointChannels>,
    core: &Arc<JobCore>,
) -> RuntimeTaskProgress {
    let prepared_progress = Arc::new(prepared_progress);
    let source_outputs = std::mem::take(&mut runtime.source_outputs);
    let direct =
        can_use_direct_source_progress(&prepared_progress, durable_progress, checkpoint.as_ref());
    let (mut direct_outputs, live_progress) = if direct {
        (Some(source_outputs), None)
    } else {
        let source_outputs = source_outputs
            .into_iter()
            .map(|(binding_id, senders)| {
                (
                    binding_id,
                    senders
                        .into_iter()
                        .map(|sender| {
                            sender
                                .into_physical()
                                .expect("coordinated progress requires physical source edges")
                        })
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<BTreeMap<_, _>>();
        let coordinated = match durable_progress {
            Some(restored) => LiveProgressCoordinator::new_restored(
                &prepared_progress,
                source_outputs,
                context.cancellation().clone(),
                restored,
            ),
            None => LiveProgressCoordinator::new(
                &prepared_progress,
                source_outputs,
                context.cancellation().clone(),
            ),
        }
        .expect("preflight projected every prepared progress source route");
        (None, Some(coordinated))
    };
    let progress_status = live_progress
        .as_ref()
        .map(LiveProgressCoordinator::status_handle);
    let mut source_progress = BTreeMap::new();
    for (binding_id, binding) in sources {
        let progress = if let Some(coordinated) = &live_progress {
            spawn_source_tasks_gated_with_live_progress(
                &mut runtime.supervisor,
                context,
                &binding_id,
                binding,
                runtime.data_gate.subscribe(),
                core.launch_cancel.clone(),
                &core.metrics,
                coordinated.clone(),
            )
        } else {
            let outputs = direct_outputs
                .as_mut()
                .expect("direct progress retains source outputs")
                .remove(&binding_id)
                .expect("preflight projected the direct source route");
            if let Some(pipeline) = runtime.inline_pipelines.remove(&binding_id) {
                super::source_task::spawn_source_tasks_gated_with_inline(
                    &mut runtime.supervisor,
                    context,
                    &binding_id,
                    binding,
                    super::source_task::InlineSource {
                        outputs,
                        pipeline,
                        data_gate: runtime.data_gate.subscribe(),
                        launch_cancel: core.launch_cancel.clone(),
                        metrics: core.metrics.clone(),
                    },
                )
            } else {
                spawn_source_tasks_gated_with_metrics(
                    &mut runtime.supervisor,
                    context,
                    &binding_id,
                    binding,
                    outputs,
                    runtime.data_gate.subscribe(),
                    core.launch_cancel.clone(),
                    &core.metrics,
                )
            }
        }
        .expect("preflight validated every source task scope and first-hop budget");
        source_progress.insert(binding_id, progress);
    }
    let mut sink_progress = BTreeMap::new();
    for (output_id, bindings) in sinks {
        let input = runtime
            .sink_inputs
            .remove(&output_id)
            .expect("preflight projected every validated sink route");
        let progress = SinkProgress::default();
        let sink_checkpoint = checkpoint.as_ref().map(|checkpoint| {
            checkpoint_channels
                .as_mut()
                .expect("checkpoint runtime retains its bounded task channels")
                .take_sink_port(&output_id, checkpoint.next_epoch)
        });
        #[cfg(test)]
        let sink_commit_fault = checkpoint.as_ref().map(|checkpoint| {
            let faults = checkpoint.faults.clone();
            let cancellation = context.cancellation().clone();
            Arc::new(move || {
                let trigger_count = faults.trigger_count();
                faults.trigger(CheckpointFaultPoint::PartialSinkCommit, &cancellation)?;
                if faults.trigger_count() != trigger_count && cancellation.is_cancelled() {
                    Err(checkpoint_cancellation_error("partial-sink-commit"))
                } else {
                    Ok(())
                }
            }) as super::sink_task::SinkCommitFaultHook
        });
        let sink_metrics = bindings
            .iter()
            .map(|sink| {
                core.metrics
                    .sink(&sink_metric_id(&output_id, sink.sink_id.as_str()))
                    .expect("preflight registered every sink metric ID")
            })
            .collect();
        spawn_sink_task(
            &mut runtime.supervisor,
            SinkTaskInputs {
                output_id: output_id.clone(),
                pipeline_name: checkpoint
                    .as_ref()
                    .map(|checkpoint| checkpoint.identity.pipeline_name.clone()),
                sinks: bindings,
                sink_metrics,
                input,
                context: context
                    .for_sink(&output_id)
                    .expect("preflight validated every sink task scope"),
                progress: progress.clone(),
                data_gate: runtime.data_gate.subscribe(),
                launch_cancel: core.launch_cancel.clone(),
                lifecycle_timeout: core.sink_lifecycle_timeout,
                checkpoint: sink_checkpoint,
                epoch_owner: SinkEpochOwner::default(),
                #[cfg(test)]
                sink_commit_fault,
            },
        );
        sink_progress.insert(output_id, progress);
    }
    match (checkpoint, checkpoint_channels) {
        (Some(checkpoint), Some(channels)) => {
            let task_inputs = LiveCheckpointTaskInputs {
                job: context.clone(),
                checkpoint,
                channels,
                live_progress: live_progress
                    .clone()
                    .expect("checkpointed jobs retain coordinated progress"),
                sources: source_progress.clone(),
                sinks: sink_progress.clone(),
                cancellation: context.cancellation().clone(),
                metrics: core.metrics.clone(),
                core: Arc::clone(core),
            };
            runtime
                .supervisor
                .spawn("checkpoint", run_live_checkpoint_task(task_inputs));
        }
        (None, None) => {}
        _ => unreachable!("checkpoint runtime and channels are created together"),
    }
    if let Some(coordinated) = live_progress {
        spawn_live_progress_task(
            &mut runtime.supervisor,
            coordinated,
            context.cancellation().clone(),
        );
    }
    debug_assert!(runtime.source_outputs.is_empty());
    debug_assert!(runtime.inline_pipelines.is_empty());
    debug_assert!(direct_outputs.as_ref().is_none_or(BTreeMap::is_empty));
    debug_assert!(runtime.sink_inputs.is_empty());
    {
        let mut status = core.runtime_status.lock();
        status.sources = source_progress.clone();
        status.sinks = sink_progress.clone();
        status.progress = progress_status;
    }
    RuntimeTaskProgress {
        sources: source_progress,
        sinks: sink_progress,
    }
}

async fn open_connector_resources(
    resources: &mut Vec<ConnectorResource>,
    cancellation: &CancellationToken,
) -> Vec<Arc<RuntimeFailure>> {
    let mut open_units = JoinSet::new();
    for (task_id, resource) in std::mem::take(resources).into_iter().enumerate() {
        spawn_open_unit(
            &mut open_units,
            task_id as u64,
            resource,
            cancellation.clone(),
        );
    }
    let mut open_failures = Vec::new();
    while let Some(joined) = open_units.join_next().await {
        match joined {
            Ok(exit) => {
                if let OpenResult::Failed(error) = exit.result {
                    open_failures.push(Arc::new(RuntimeFailure {
                        origin: exit.origin,
                        error,
                    }));
                    cancellation.cancel();
                }
                resources.push(exit.resource);
            }
            Err(error) => {
                open_failures.push(Arc::new(RuntimeFailure {
                    origin: FailureOrigin::Preflight,
                    error: CalcFlowError::Internal {
                        message: format!("connector open unit join failed: {error}"),
                    },
                }));
                cancellation.cancel();
            }
        }
    }
    open_failures
}

async fn open_checkpoint_connector_resources(
    resources: &mut Vec<ConnectorResource>,
    cancellation: &CancellationToken,
) -> Vec<Arc<RuntimeFailure>> {
    let (mut sources, mut sinks): (Vec<_>, Vec<_>) = std::mem::take(resources)
        .into_iter()
        .partition(|resource| matches!(resource, ConnectorResource::Source { .. }));
    let failures = open_connector_resources(&mut sources, cancellation).await;
    resources.extend(sources);
    if !failures.is_empty() || cancellation.is_cancelled() {
        return failures;
    }
    let failures = open_connector_resources(&mut sinks, cancellation).await;
    resources.extend(sinks);
    failures
}

async fn await_handle_claim(core: &Arc<JobCore>) -> bool {
    loop {
        let notified = core.changed.notified();
        let delivery = core.state.lock().launch_delivery;
        if delivery == LaunchDeliveryState::Claimed || core.launch_cancel.is_cancelled() {
            return delivery == LaunchDeliveryState::Claimed && !core.launch_cancel.is_cancelled();
        }
        notified.await;
    }
}

// Existing supervision flow retains its cancellation and cleanup ordering.
// #lizard forgives
async fn drive_running_job(
    launch_id: LaunchId,
    core: &Arc<JobCore>,
    deadline: Option<chrono::DateTime<Utc>>,
    cancellation: CancellationToken,
    progress: RuntimeTaskProgress,
    supervisor: &mut SupervisorLoan,
    metrics: &MetricsRecorder,
) -> LaunchId {
    let deadline_for_wait = deadline;
    let deadline_wait = async move {
        match deadline_for_wait {
            Some(deadline) => {
                let delay = deadline
                    .signed_duration_since(Utc::now())
                    .to_std()
                    .unwrap_or(Duration::ZERO);
                tokio::time::sleep(delay).await;
            }
            None => std::future::pending().await,
        }
    };
    tokio::pin!(deadline_wait);
    let join = supervisor.join_all();
    tokio::pin!(join);
    let mut committed_terminal = None;
    let mut graceful_requested = false;
    let mut deadline_fired = false;
    loop {
        if !deadline_fired && deadline.is_some_and(|deadline| Utc::now() >= deadline) {
            deadline_fired = true;
            core.request_deadline();
        }
        if committed_terminal.is_none() {
            #[cfg(test)]
            core.pause_before_terminal_commit().await;
            let observation = core.terminal_arbiter.observe_and_commit(&cancellation);
            committed_terminal = observation.terminal.map(|decision| match decision {
                TerminalDecision::TaskFailure(primary_task_id) => {
                    TerminalCause::TaskFailure { primary_task_id }
                }
                TerminalDecision::ExplicitCancel => TerminalCause::ExplicitCancel,
                TerminalDecision::DeadlineExceeded => TerminalCause::DeadlineExceeded,
            });
            if let Some(terminal) = &committed_terminal {
                core.state.lock().selected_cause = Some(terminal.clone());
            }
            if committed_terminal.is_none() && !graceful_requested && observation.graceful_shutdown
            {
                graceful_requested = true;
                core.state.lock().selected_cause = Some(TerminalCause::GracefulShutdown);
                for source in progress.sources.values() {
                    source.request_drain();
                }
            }
        }
        tokio::select! {
            biased;
            () = cancellation.cancelled(), if committed_terminal.is_none() => {}
            report = &mut join => {
                return core.prepare_driver_report(finish_running_report(
                    launch_id,
                    committed_terminal,
                    graceful_requested,
                    report,
                    &progress,
                    metrics,
                ));
            }
            () = core.changed.notified() => {}
            () = &mut deadline_wait, if !deadline_fired => {
                deadline_fired = true;
                core.request_deadline();
            },
        }
    }
}

fn finish_running_report(
    launch_id: LaunchId,
    committed_terminal: Option<TerminalCause>,
    graceful_requested: bool,
    report: SupervisionReport,
    progress: &RuntimeTaskProgress,
    metrics: &MetricsRecorder,
) -> DriverReport {
    let primary_task_id = report
        .primary_errors()
        .first()
        .map(|failure| failure.task_id);
    let mut errors = runtime_failures(report, &progress.sources, &progress.sinks);
    let cause = match primary_task_id {
        Some(primary_task_id) => TerminalCause::TaskFailure { primary_task_id },
        None => committed_terminal.unwrap_or(if graceful_requested {
            TerminalCause::GracefulShutdown
        } else {
            TerminalCause::NaturalEnd
        }),
    };
    let recovery_required = errors
        .iter()
        .any(|failure| matches!(&failure.error, CalcFlowError::RecoveryRequired { .. }));
    let state = match cause {
        _ if recovery_required => ContinuousJobState::RecoveryRequired,
        TerminalCause::NaturalEnd | TerminalCause::GracefulShutdown => {
            ContinuousJobState::Completed
        }
        TerminalCause::ExplicitCancel | TerminalCause::DeadlineExceeded => {
            ContinuousJobState::Cancelled
        }
        TerminalCause::TaskFailure { .. } | TerminalCause::RunnerFailure => errors
            .first()
            .map_or(ContinuousJobState::Failed, |failure| {
                classify_failure_state(failure)
            }),
    };
    metrics.record_terminal(state, cause.clone());
    if let Some(overflow) = metrics.account_terminal_errors_once(&errors) {
        errors.push(overflow);
    }
    DriverReport {
        launch_id,
        completion: DriverCompletion::Outcome(Arc::new(ContinuousJobOutcome {
            state,
            cause,
            errors,
        })),
        cleanup_failures: Vec::new(),
    }
}

// Existing failure aggregation retains deterministic source and sink ordering.
// #lizard forgives
fn runtime_failures(
    report: SupervisionReport,
    sources: &BTreeMap<String, SourceProgress>,
    sinks: &BTreeMap<String, SinkProgress>,
) -> Vec<Arc<RuntimeFailure>> {
    let mut failures = Vec::new();
    let mut consumed_sources = BTreeSet::new();
    let mut close_only_pumps = BTreeSet::new();
    let mut consumed_sinks = BTreeSet::new();
    for failure in report.errors {
        if let Some((binding_id, unit)) = source_task_identity(&failure.task_name) {
            let binding_id = binding_id.to_owned();
            let is_pump = unit == "pump";
            if is_pump && close_only_pumps.contains(&binding_id) {
                continue;
            }
            if let Some(progress) = sources.get(&binding_id)
                && consumed_sources.insert(binding_id.clone())
            {
                let close = progress.take_close_failures();
                let preserve_task_error = !is_pump || close.pump_operation_failed;
                if !close.pump_operation_failed && !close.errors.is_empty() {
                    close_only_pumps.insert(binding_id.clone());
                }
                if preserve_task_error {
                    failures.push(task_runtime_failure(failure));
                }
                failures.extend(close.errors.into_iter().map(|error| {
                    Arc::new(RuntimeFailure {
                        origin: FailureOrigin::SourceClose {
                            binding_id: binding_id.clone(),
                        },
                        error,
                    })
                }));
                continue;
            }
        }
        if let Some(output_id) = failure.task_name.strip_prefix("sink:")
            && let Some(progress) = sinks.get(output_id)
        {
            let records = progress.take_failures();
            if !records.is_empty() {
                consumed_sinks.insert(output_id.to_owned());
                failures.extend(records.into_iter().map(sink_runtime_failure));
                continue;
            }
        }
        failures.push(task_runtime_failure(failure));
    }
    for (output_id, progress) in sinks {
        if !consumed_sinks.contains(output_id) {
            failures.extend(
                progress
                    .take_failures()
                    .into_iter()
                    .map(sink_runtime_failure),
            );
        }
    }
    failures
}

fn source_task_identity(task_name: &str) -> Option<(&str, &str)> {
    let (binding_id, unit) = task_name.strip_prefix("source:")?.rsplit_once(':')?;
    matches!(unit, "pump" | "task").then_some((binding_id, unit))
}

fn task_runtime_failure(failure: TaskFailure) -> Arc<RuntimeFailure> {
    let origin = match failure.indicator_diagnostic {
        Some(diagnostic) => FailureOrigin::RollingIndicator { diagnostic },
        None => FailureOrigin::Task {
            task_id: failure.task_id,
            task_name: failure.task_name,
        },
    };
    Arc::new(RuntimeFailure {
        origin,
        error: failure.error,
    })
}

fn sink_runtime_failure(failure: super::sink_task::SinkTaskFailure) -> Arc<RuntimeFailure> {
    let origin = match failure.phase {
        SinkFailurePhase::Close => FailureOrigin::SinkClose {
            output_id: failure.output_id,
            sink_id: failure.sink_id,
        },
        SinkFailurePhase::Write if matches!(&failure.error, CalcFlowError::EdgeClosed { .. }) => {
            let edge_id = match &failure.error {
                CalcFlowError::EdgeClosed { edge } => edge.clone(),
                _ => unreachable!("guard above fixes the error variant"),
            };
            FailureOrigin::SinkIngress {
                output_id: failure.output_id,
                edge_id,
            }
        }
        SinkFailurePhase::Write => FailureOrigin::SinkWrite {
            output_id: failure.output_id,
            sink_id: failure.sink_id,
        },
        SinkFailurePhase::Checkpoint => FailureOrigin::SinkCheckpoint {
            output_id: failure.output_id,
            sink_id: failure.sink_id,
        },
    };
    Arc::new(RuntimeFailure {
        origin,
        error: failure.error,
    })
}

async fn finish_failed_launch(
    launch_id: LaunchId,
    mut failures: Vec<Arc<RuntimeFailure>>,
    resources: &mut [ConnectorResource],
    supervisor: &mut TaskSupervisor,
) -> DriverReport {
    let cleanup_failures = close_resources(resources).await;
    supervisor.cancel();
    let _ = supervisor.join_all().await;
    failures.sort_by(|left, right| left.origin.cmp(&right.origin));
    DriverReport {
        launch_id,
        completion: DriverCompletion::StartFailed(StartFailure {
            primary: failures.remove(0),
            diagnostic_id: None,
            cleanup_failures: Vec::new(),
        }),
        cleanup_failures,
    }
}

async fn finish_cancelled_launch(
    launch_id: LaunchId,
    resources: &mut [ConnectorResource],
    supervisor: &mut TaskSupervisor,
    metrics: &MetricsRecorder,
) -> DriverReport {
    let cleanup_failures = close_resources(resources).await;
    supervisor.cancel();
    let _ = supervisor.join_all().await;
    DriverReport {
        cleanup_failures,
        ..cancelled_driver_report(launch_id, metrics)
    }
}

fn spawn_open_unit(
    units: &mut JoinSet<OpenExit>,
    task_id: u64,
    mut resource: ConnectorResource,
    cancellation: CancellationToken,
) {
    units.spawn(async move {
        let origin = resource.open_origin();
        let mut result = tokio::select! {
            biased;
            () = cancellation.cancelled() => OpenResult::Cancelled,
            result = tokio::time::timeout(
                CONNECTOR_OPEN_TIMEOUT,
                AssertUnwindSafe(resource.open()).catch_unwind(),
            ) => match result {
                Ok(Ok(Ok(()))) => OpenResult::Opened,
                Ok(Ok(Err(error))) => OpenResult::Failed(error),
                Ok(Err(payload)) => OpenResult::Failed(CalcFlowError::TaskPanicked {
                    task_id,
                    message: panic_message(payload.as_ref()),
                }),
                Err(_) => OpenResult::Failed(CalcFlowError::Internal {
                    message: "connector open exceeded private 30-second bound".into(),
                }),
            },
        };
        if !matches!(&result, OpenResult::Opened) {
            // A connector may have started bounded native work before its open
            // future was cancelled. Keep lineage ownership until that work ends.
            match tokio::time::timeout(CONNECTOR_OPEN_SETTLE_TIMEOUT, resource.settle_open()).await
            {
                Ok(Err(error)) if matches!(&result, OpenResult::Cancelled) => {
                    result = OpenResult::Failed(error);
                }
                Ok(_) => {}
                Err(_) => {
                    result = OpenResult::Failed(CalcFlowError::Internal {
                        message: "connector open settlement exceeded private 35-second bound"
                            .into(),
                    });
                }
            }
        }
        OpenExit {
            origin,
            resource,
            result,
        }
    });
}

async fn close_resources(resources: &mut [ConnectorResource]) -> Vec<Arc<RuntimeFailure>> {
    resources.sort_by_key(ConnectorResource::close_origin);
    let mut failures = Vec::new();
    for (task_id, resource) in resources.iter_mut().enumerate() {
        let origin = resource.close_origin();
        if let Some(error) = close_resource(task_id as u64, resource).await {
            failures.push(Arc::new(RuntimeFailure { origin, error }));
        }
    }
    failures
}

async fn close_resource(task_id: u64, resource: &mut ConnectorResource) -> Option<CalcFlowError> {
    let close = AssertUnwindSafe(resource.close()).catch_unwind();
    match tokio::time::timeout(CONNECTOR_CLOSE_TIMEOUT, close).await {
        Ok(Ok(result)) => result.err(),
        Ok(Err(payload)) => Some(CalcFlowError::TaskPanicked {
            task_id,
            message: panic_message(payload.as_ref()),
        }),
        Err(_) => Some(CalcFlowError::Internal {
            message: "connector close exceeded private teardown bound of 5 seconds".into(),
        }),
    }
}

fn cancelled_driver_report(launch_id: LaunchId, metrics: &MetricsRecorder) -> DriverReport {
    metrics.record_terminal(ContinuousJobState::Cancelled, TerminalCause::ExplicitCancel);
    DriverReport {
        launch_id,
        completion: DriverCompletion::Outcome(Arc::new(ContinuousJobOutcome {
            state: ContinuousJobState::Cancelled,
            cause: TerminalCause::ExplicitCancel,
            errors: Vec::new(),
        })),
        cleanup_failures: Vec::new(),
    }
}

fn cancelled_driver_report_with_task_cleanup(
    launch_id: LaunchId,
    report: SupervisionReport,
    progress: &RuntimeTaskProgress,
    metrics: &MetricsRecorder,
) -> DriverReport {
    let mut errors = runtime_failures(report, &progress.sources, &progress.sinks);
    metrics.record_terminal(ContinuousJobState::Cancelled, TerminalCause::ExplicitCancel);
    if let Some(overflow) = metrics.account_terminal_errors_once(&errors) {
        errors.push(overflow);
    }
    DriverReport {
        launch_id,
        completion: DriverCompletion::Outcome(Arc::new(ContinuousJobOutcome {
            state: ContinuousJobState::Cancelled,
            cause: TerminalCause::ExplicitCancel,
            errors,
        })),
        cleanup_failures: Vec::new(),
    }
}

#[cfg(test)]
mod tests;
