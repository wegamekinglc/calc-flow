use std::{
    collections::{BTreeMap, BTreeSet},
    panic::{AssertUnwindSafe, catch_unwind},
    pin::Pin,
    sync::{Arc, OnceLock},
};

use async_trait::async_trait;
use futures::{Future, FutureExt, future::select_all};
use parking_lot::Mutex;
use smallvec::SmallVec;
use tokio::sync::{mpsc, watch};

#[cfg(test)]
use super::entity_work::TaskEntityWorkClient;
use super::{
    EnvelopeCost, StreamMessage, StreamMessageKind,
    channel::{TryRecvOutcome, TrySendOutcome},
    context::{StreamTaskContext, wait_for_task_gate},
    failure::{indicator_diagnostic::SafeIndicatorDiagnostic, panic_message},
    local_edge::{LocalEdgeOwner, OperatorEdgeReceiver, OperatorEdgeSender},
    metrics::OperatorMetricsHandle,
    progress::{
        aggregate::{AggregateInput, IngressActivity, MultiInputProgress, ProgressEmissionKind},
        prepare::BindingOrdinal,
    },
    sql_recovery_work::{
        CheckpointWorkOperator, SqlCaptureRequest, SqlRecoveryClient, SqlRecoveryContext,
        SqlRestoreRequest, SqlWorkIdentity,
    },
    supervisor::{
        PreparedLogicalTask, PreparedTaskGroup, RetainedTaskResult, TaskFailureSignal, TaskId,
        TaskSupervisor, contain_task_panic,
    },
};
use crate::{
    Batch, CalcFlowError, CancellationToken, EdgeBudget, Epoch, EventTime, IngressProgress,
    IngressProgressSnapshot, IngressState, ManifestIngressState, OperatorIngressManifestEntry,
    Port, Result, StreamCollector, StreamOperatorContext,
    operator::{
        LateMetricDelta, LateMetricSink, PreparedExpression, PreparedLateMetrics,
        accumulate_late_metrics,
        rolling_metrics::{
            RollingCallback, RollingCallbackGuard, RollingMetricsRecorder, RollingMetricsStore,
            RollingStage, RollingWork,
        },
    },
    pipeline::{CompiledStreamOperator, OperatorCheckpointCapability},
    state::v4::native::ManagedOperatorCapture,
};

#[cfg(test)]
use super::{EdgeReceiver, EdgeSender, metrics::MetricsRecorder, supervisor::PreparedPair};

pub(in crate::runtime::streaming) mod caller_driven;
mod control;
mod direct_expression;
mod ingress_admission;
pub(in crate::runtime::streaming) mod join_checkpoint_credit;
mod sync_adapter;

#[cfg(test)]
mod performance_evidence;

#[cfg(test)]
mod cooperation_tests;

#[cfg(test)]
mod late_control_tests;

pub(crate) struct OperatorEntryAck {
    pub(crate) node_id: String,
    pub(crate) result: Result<()>,
}

pub(crate) type OperatorCheckpointCredit =
    Arc<datafusion::execution::memory_pool::MemoryReservation>;

pub(crate) struct OperatorCheckpointAck {
    pub(crate) node_id: String,
    pub(crate) epoch: Epoch,
    pub(crate) state: crate::OperatorManifestEntry,
    pub(crate) snapshot: crate::OperatorStateSnapshot,
    pub(crate) native: Option<ManagedOperatorCapture>,
    pub(crate) output_frontier: Option<EventTime>,
    pub(crate) working: Option<Arc<crate::state::WorkingStatePins>>,
    pub(crate) capture_credit: Option<OperatorCheckpointCredit>,
    pub(crate) reservation: crate::state::v4::V4CaptureReservation,
}

pub(crate) struct OperatorCheckpointPort {
    pub(crate) acks: mpsc::Sender<OperatorCheckpointAck>,
    pub(crate) transaction: Option<Arc<crate::state::ManifestTransaction>>,
    pub(crate) terminal: Option<OperatorTerminalPort>,
    #[cfg(test)]
    pub(crate) alignment_fault: Option<Arc<dyn Fn() -> Result<()> + Send + Sync>>,
}

pub(crate) struct OperatorTerminalPort {
    pub(crate) ready: mpsc::Sender<String>,
    pub(crate) commands: mpsc::Receiver<OperatorCheckpointCommand>,
}

pub(crate) enum OperatorCheckpointCommand {
    Capture(Epoch),
    Terminal(Epoch),
}

#[derive(Clone)]
pub(crate) struct OperatorRestoreState {
    pub(crate) snapshot: Arc<crate::state::PreloadedSnapshot>,
    pub(crate) progress: BTreeMap<String, OperatorIngressManifestEntry>,
    pub(crate) output_frontier: Option<EventTime>,
    pub(crate) next_epoch: Epoch,
}

pub(crate) struct OperatorIngress {
    name: Arc<str>,
    pub(crate) edge_id: String,
    receiver: Option<OperatorEdgeReceiver>,
    admission: Option<ingress_admission::Receiver>,
    saw_explicit_eof: bool,
    sync_ingress_index: usize,
}

impl OperatorIngress {
    pub(crate) fn new(
        name: impl std::borrow::Borrow<str>,
        edge_id: String,
        receiver: impl Into<OperatorEdgeReceiver>,
    ) -> Self {
        Self {
            name: name.borrow().into(),
            edge_id,
            receiver: Some(receiver.into()),
            admission: None,
            saw_explicit_eof: false,
            sync_ingress_index: 0,
        }
    }

    fn try_recv_nonblocking(&mut self) -> Result<TryRecvOutcome> {
        match &mut self.admission {
            Some(admission) => admission.try_recv_nonblocking(),
            None => self
                .receiver
                .as_mut()
                .expect("unprepared ingress")
                .try_recv_nonblocking(),
        }
    }

    async fn recv(&mut self) -> Result<Option<StreamMessage>> {
        match &mut self.admission {
            Some(admission) => admission.recv().await,
            None => {
                self.receiver
                    .as_mut()
                    .expect("unprepared ingress")
                    .recv()
                    .await
            }
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct OperatorProgressSnapshot {
    #[cfg(test)]
    prepared_ingresses: BTreeMap<String, u64>,
    #[cfg(test)]
    preparation_tasks_started: usize,
    #[cfg(test)]
    preparation_tasks_exited: usize,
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

#[derive(Clone, Default)]
pub(crate) struct OperatorProgress(
    Arc<Mutex<OperatorProgressSnapshot>>,
    Option<RollingMetricsStore>,
    Arc<OnceLock<EdgeBudget>>,
);

impl OperatorProgress {
    pub(crate) fn with_optional_rolling_metrics(metrics: Option<RollingMetricsStore>) -> Self {
        Self(Arc::default(), metrics, Arc::default())
    }

    fn output_budget(&self, outputs: &BTreeMap<String, Vec<OperatorEdgeSender>>) -> EdgeBudget {
        *self.2.get_or_init(|| effective_output_budget(outputs))
    }

    #[cfg(test)]
    fn with_rolling_metrics() -> Self {
        Self::with_optional_rolling_metrics(Some(RollingMetricsStore::default()))
    }

    #[cfg(test)]
    pub(crate) fn rolling_metrics(&self) -> Option<crate::RollingMetrics> {
        self.1.as_ref().map(RollingMetricsStore::snapshot)
    }

    fn begin_rolling(
        &self,
        callback: RollingCallback,
        cancellation: &CancellationToken,
    ) -> Option<RollingCallbackGuard> {
        self.1
            .as_ref()
            .map(|store| store.begin(callback, cancellation.clone()))
    }

    pub(crate) fn snapshot(&self) -> OperatorProgressSnapshot {
        self.0.lock().clone()
    }

    fn record_input(&self) -> Result<()> {
        let mut progress = self.0.lock();
        progress.input_batches =
            progress
                .input_batches
                .checked_add(1)
                .ok_or_else(|| CalcFlowError::Internal {
                    message: "operator input batch counter overflowed".into(),
                })?;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn preset_output_count_for_test(&self, value: u64) {
        self.0.lock().fully_fanned_out_batches = value;
    }

    fn record_output(&self) -> Result<()> {
        let mut progress = self.0.lock();
        progress.fully_fanned_out_batches = progress
            .fully_fanned_out_batches
            .checked_add(1)
            .ok_or_else(|| CalcFlowError::Internal {
                message: "operator output batch counter overflowed".into(),
            })?;
        Ok(())
    }

    pub(super) fn mark_ended(&self) {
        self.0.lock().ended = true;
    }

    fn record_on_end(&self) -> Result<()> {
        let mut progress = self.0.lock();
        progress.on_end_calls =
            progress
                .on_end_calls
                .checked_add(1)
                .ok_or_else(|| CalcFlowError::Internal {
                    message: "operator on_end counter overflowed".into(),
                })?;
        Ok(())
    }

    fn observe_datafusion_runtime(&self, created: bool) {
        self.0.lock().datafusion_runtime_created |= created;
    }

    pub(crate) fn observe_stream_join(&self, status: crate::StreamJoinStatus) {
        self.0.lock().stream_join = Some(status);
    }

    pub(crate) fn observe_stream_asof_join(&self, status: crate::StreamAsofJoinStatus) {
        self.0.lock().stream_asof_join = Some(status);
    }
}

impl OperatorProgressSnapshot {
    fn late_metrics(&self) -> LateMetricDelta {
        LateMetricDelta {
            late_rows: self.late_rows,
            affected_batches: self.affected_batches,
            max_lateness_micros: self.max_lateness_micros,
            null_event_time_rows: self.null_event_time_rows,
            null_event_time_batches: self.null_event_time_batches,
        }
    }

    fn install_late_metrics(&mut self, next: LateMetricDelta) {
        self.late_rows = next.late_rows;
        self.affected_batches = next.affected_batches;
        self.max_lateness_micros = next.max_lateness_micros;
        self.null_event_time_rows = next.null_event_time_rows;
        self.null_event_time_batches = next.null_event_time_batches;
    }
}

impl LateMetricSink for OperatorProgress {
    fn record(&self, delta: LateMetricDelta) -> Result<()> {
        let mut progress = self.0.lock();
        let next = accumulate_late_metrics(progress.late_metrics(), delta)?;
        progress.install_late_metrics(next);
        Ok(())
    }

    fn prepare(self: Arc<Self>, delta: LateMetricDelta) -> Result<PreparedLateMetrics> {
        let next = accumulate_late_metrics(self.0.lock().late_metrics(), delta)?;
        // One task serializes this node's late writes; fan-out progress stays independent.
        Ok(PreparedLateMetrics::new(move || {
            self.0.lock().install_late_metrics(next);
        }))
    }
    fn prepare_restore(self: Arc<Self>, totals: LateMetricDelta) -> Result<PreparedLateMetrics> {
        Ok(PreparedLateMetrics::new(move || {
            self.0.lock().install_late_metrics(totals);
        }))
    }
}

pub(crate) struct OperatorTaskInputs {
    #[cfg(test)]
    pub(crate) entity_work: Option<TaskEntityWorkClient>,
    pub(crate) sql_recovery: Option<SqlRecoveryClient>,
    pub(crate) node_id: String,
    pub(crate) operator: CompiledStreamOperator,
    pub(crate) checkpoint_capability: OperatorCheckpointCapability,
    pub(crate) ingresses: BTreeMap<String, OperatorIngress>,
    pub(crate) outputs: BTreeMap<String, Vec<OperatorEdgeSender>>,
    pub(crate) output_ports: BTreeMap<String, Port>,
    pub(crate) late_output_ports: BTreeSet<String>,
    pub(crate) context: StreamTaskContext,
    pub(crate) progress: OperatorProgress,
    pub(crate) metrics: OperatorMetricsHandle,
    pub(crate) entry_gate: watch::Receiver<bool>,
    pub(crate) entry_ack: mpsc::UnboundedSender<OperatorEntryAck>,
    pub(crate) data_gate: watch::Receiver<bool>,
    pub(crate) launch_cancel: CancellationToken,
    pub(crate) checkpoint: Option<OperatorCheckpointPort>,
    pub(crate) restore: Option<OperatorRestoreState>,
}

struct OperatorEntryFrame {
    #[cfg(test)]
    entity_work: Option<TaskEntityWorkClient>,
    sql_recovery: Option<SqlRecoveryClient>,
    node_id: String,
    checkpoint_capability: OperatorCheckpointCapability,
    ingresses: BTreeMap<String, OperatorIngress>,
    outputs: BTreeMap<String, Vec<OperatorEdgeSender>>,
    output_ports: BTreeMap<String, Port>,
    late_output_ports: BTreeSet<String>,
    context: StreamTaskContext,
    progress: OperatorProgress,
    metrics: OperatorMetricsHandle,
    entry_gate: watch::Receiver<bool>,
    entry_ack: mpsc::UnboundedSender<OperatorEntryAck>,
    data_gate: watch::Receiver<bool>,
    launch_cancel: CancellationToken,
    checkpoint: Option<OperatorCheckpointPort>,
    restore: Option<OperatorRestoreState>,
}

pub(crate) struct RetainedOperatorInputs {
    inputs: Option<OperatorTaskInputs>,
    frame: Option<OperatorEntryFrame>,
    operator: Option<CompiledStreamOperator>,
}

impl RetainedOperatorInputs {
    fn new(inputs: OperatorTaskInputs) -> Self {
        if inputs.sql_recovery.is_none()
            || inputs.restore.is_none()
            || !CheckpointWorkOperator::handles(&inputs.operator)
        {
            return Self {
                inputs: Some(inputs),
                frame: None,
                operator: None,
            };
        }
        let OperatorTaskInputs {
            #[cfg(test)]
            entity_work,
            sql_recovery,
            node_id,
            operator,
            checkpoint_capability,
            ingresses,
            outputs,
            output_ports,
            late_output_ports,
            context,
            progress,
            metrics,
            entry_gate,
            entry_ack,
            data_gate,
            launch_cancel,
            checkpoint,
            restore,
        } = inputs;
        Self {
            inputs: None,
            frame: Some(OperatorEntryFrame {
                #[cfg(test)]
                entity_work,
                sql_recovery,
                node_id,
                checkpoint_capability,
                ingresses,
                outputs,
                output_ports,
                late_output_ports,
                context,
                progress,
                metrics,
                entry_gate,
                entry_ack,
                data_gate,
                launch_cancel,
                checkpoint,
                restore,
            }),
            operator: Some(operator),
        }
    }
    fn assemble(&mut self) {
        let OperatorEntryFrame {
            #[cfg(test)]
            entity_work,
            sql_recovery,
            node_id,
            checkpoint_capability,
            ingresses,
            outputs,
            output_ports,
            late_output_ports,
            context,
            progress,
            metrics,
            entry_gate,
            entry_ack,
            data_gate,
            launch_cancel,
            checkpoint,
            restore,
        } = self.frame.take().expect("owned operator frame");
        let operator = self.operator.take().expect("returned actual operator");
        self.inputs = Some(OperatorTaskInputs {
            #[cfg(test)]
            entity_work,
            sql_recovery,
            node_id,
            operator,
            checkpoint_capability,
            ingresses,
            outputs,
            output_ports,
            late_output_ports,
            context,
            progress,
            metrics,
            entry_gate,
            entry_ack,
            data_gate,
            launch_cancel,
            checkpoint,
            restore,
        });
    }
}

#[cfg(test)]
pub(crate) fn spawn_operator_task(
    supervisor: &mut TaskSupervisor,
    inputs: OperatorTaskInputs,
) -> TaskId {
    let task_name = format!("operator:{}", inputs.node_id);
    supervisor.spawn_with_failure_signal(task_name, move |failure_signal| {
        run_retained_operator_task(inputs, failure_signal, OperatorCooperation::Disabled, None)
    })
}

#[cfg(test)]
pub(crate) fn spawn_fused_operator_task_pair(
    supervisor: &mut TaskSupervisor,
    first: OperatorTaskInputs,
    second: OperatorTaskInputs,
    proof: &super::runner::operator_fusion::FusionProof,
    local_edges: Vec<LocalEdgeOwner>,
) -> Result<[TaskId; 2]> {
    let pair = prepare_fused_operator_task_pair(supervisor, first, second, proof)?
        .with_local_edges(local_edges);
    Ok(supervisor.spawn_prepared_pair(pair))
}

#[cfg(test)]
type PreparedOperatorPairResult<F, G> = Result<PreparedPair<F, G>>;

#[cfg(test)]
pub(crate) fn prepare_fused_operator_task_pair(
    supervisor: &mut TaskSupervisor,
    first: OperatorTaskInputs,
    second: OperatorTaskInputs,
    proof: &super::runner::operator_fusion::FusionProof,
) -> PreparedOperatorPairResult<
    impl Future<Output = RetainedTaskResult<Option<RetainedOperatorInputs>>> + use<>,
    impl Future<Output = RetainedTaskResult<Option<RetainedOperatorInputs>>> + use<>,
> {
    if !proof.matches(&[&first.node_id, &second.node_id]) {
        return Err(CalcFlowError::Internal {
            message: "fusion proof does not match operator inputs".into(),
        });
    }
    Ok(prepare_pair(supervisor, first, second, OperatorCooperation::BoundedData).with_readiness())
}

#[cfg(test)]
pub(crate) fn spawn_operator_task_pair(
    supervisor: &mut TaskSupervisor,
    first: OperatorTaskInputs,
    second: OperatorTaskInputs,
) -> [TaskId; 2] {
    let pair = prepare_operator_task_pair(supervisor, first, second);
    supervisor.spawn_prepared_pair(pair)
}

#[cfg(test)]
pub(crate) fn prepare_operator_task_pair(
    supervisor: &mut TaskSupervisor,
    first: OperatorTaskInputs,
    second: OperatorTaskInputs,
) -> PreparedPair<
    impl Future<Output = RetainedTaskResult<Option<RetainedOperatorInputs>>> + use<>,
    impl Future<Output = RetainedTaskResult<Option<RetainedOperatorInputs>>> + use<>,
> {
    prepare_pair(supervisor, first, second, OperatorCooperation::EveryMessage)
}

#[cfg(test)]
fn prepare_pair(
    supervisor: &mut TaskSupervisor,
    first: OperatorTaskInputs,
    second: OperatorTaskInputs,
    cooperation: OperatorCooperation,
) -> PreparedPair<
    impl Future<Output = RetainedTaskResult<Option<RetainedOperatorInputs>>> + use<>,
    impl Future<Output = RetainedTaskResult<Option<RetainedOperatorInputs>>> + use<>,
> {
    let first_name = format!("operator:{}", first.node_id);
    let second_name = format!("operator:{}", second.node_id);
    supervisor.prepare_pair_with_failure_signals(
        &first_name,
        move |signal| run_retained_operator_task(first, signal, cooperation, None),
        &second_name,
        move |signal| run_retained_operator_task(second, signal, cooperation, None),
    )
}

pub(super) type PreparedExpressions = BTreeMap<String, Box<PreparedExpression>>;

pub(super) fn prepare_operator_task_group(
    members: Vec<(OperatorTaskInputs, PreparedLogicalTask)>,
    proof: Option<super::runner::operator_fusion::FusionProof>,
    local_edges: Vec<LocalEdgeOwner>,
    prepared_expressions: &mut PreparedExpressions,
) -> Result<PreparedTaskGroup> {
    let readiness = proof.is_some();
    let ids: Vec<_> = members
        .iter()
        .map(|(inputs, _)| inputs.node_id.as_str())
        .collect();
    if proof
        .as_ref()
        .map_or(members.len() != 1 || !local_edges.is_empty(), |proof| {
            !proof.matches(&ids)
        })
    {
        return Err(CalcFlowError::Internal {
            message: "fusion group does not match prepared operator inputs".into(),
        });
    }
    let cooperation = if readiness {
        OperatorCooperation::BoundedData
    } else {
        OperatorCooperation::Disabled
    };
    let members = members
        .into_iter()
        .map(|(inputs, token)| {
            let prepared = prepared_expressions.remove(&inputs.node_id);
            token.bind(move |signal| {
                run_retained_operator_task(inputs, signal, cooperation, prepared)
            })
        })
        .collect();
    Ok(PreparedTaskGroup::new(members, local_edges, proof))
}

pub(super) use direct_expression::register as register_direct_expression_chain;

#[derive(Clone, Copy, Eq, PartialEq)]
enum OperatorCooperation {
    Disabled,
    #[cfg(test)]
    EveryMessage,
    BoundedData,
}

impl OperatorCooperation {
    fn after_dispatch(self, kind: StreamMessageKind, skipped_data: &mut bool) -> bool {
        match self {
            Self::Disabled => false,
            #[cfg(test)]
            Self::EveryMessage => true,
            Self::BoundedData if kind == StreamMessageKind::Data && !*skipped_data => {
                *skipped_data = true;
                false
            }
            Self::BoundedData => {
                *skipped_data = false;
                true
            }
        }
    }
}

#[cfg(test)]
async fn run_operator_task(inputs: OperatorTaskInputs, task_id: TaskId) -> Result<()> {
    Box::pin(run_operator_task_with_cooperation(
        inputs,
        task_id,
        OperatorCooperation::Disabled,
    ))
    .await
}

#[cfg(test)]
async fn run_operator_task_with_cooperation(
    mut inputs: OperatorTaskInputs,
    task_id: TaskId,
    cooperation: OperatorCooperation,
) -> Result<()> {
    run_operator_task_body(&mut inputs, task_id, cooperation, None, None).await
}

async fn run_retained_operator_task(
    inputs: OperatorTaskInputs,
    failure_signal: TaskFailureSignal,
    cooperation: OperatorCooperation,
    prepared: Option<Box<PreparedExpression>>,
) -> RetainedTaskResult<Option<RetainedOperatorInputs>> {
    let task_id = failure_signal.task_id();
    let mut retained = RetainedOperatorInputs::new(inputs);
    let result = contain_task_panic(
        task_id,
        Box::pin(run_retained_body(
            &mut retained,
            &failure_signal,
            cooperation,
            prepared,
        )),
    )
    .await
    .and_then(std::convert::identity);
    let indicator_diagnostic = result.as_ref().err().and_then(|error| {
        retained
            .inputs
            .as_ref()
            .and_then(|inputs| indicator_error(&inputs.node_id, &inputs.operator, error))
    });
    let retained = result.is_err().then_some(retained);
    RetainedTaskResult {
        indicator_diagnostic,
        result,
        retained,
    }
}

fn indicator_error(
    node_id: &str,
    operator: &CompiledStreamOperator,
    error: &CalcFlowError,
) -> Option<SafeIndicatorDiagnostic> {
    let CompiledStreamOperator::Rolling(operator) = operator else {
        return None;
    };
    SafeIndicatorDiagnostic::from_rolling(node_id, operator, error)
}

async fn run_retained_body(
    retained: &mut RetainedOperatorInputs,
    failure_signal: &TaskFailureSignal,
    cooperation: OperatorCooperation,
    prepared: Option<Box<PreparedExpression>>,
) -> Result<()> {
    let task_id = failure_signal.task_id();
    if let Some(inputs) = &mut retained.inputs {
        return run_operator_task_body(
            inputs,
            task_id,
            cooperation,
            Some(failure_signal),
            prepared,
        )
        .await;
    }
    let frame = retained.frame.as_mut().expect("owned entry frame");
    if !wait_for_task_gate(
        &mut frame.entry_gate,
        &frame.launch_cancel,
        frame.context.job().cancellation(),
        "operator launch gate closed before release",
    )
    .await?
    {
        return Ok(());
    }
    let restored = frame.restore.as_mut().expect("SQL restore snapshot");
    let preparation = OperatorInputProgress::restore(
        frame.ingresses.keys(),
        &restored.progress,
        restored.output_frontier,
    );
    let preparation = match preparation {
        Ok(progress) => {
            let client = frame.sql_recovery.as_ref().expect("job SQL client");
            let operator = retained.operator.take().expect("actual SQL operator");
            let operator = CheckpointWorkOperator::from_compiled(operator);
            let request = SqlRestoreRequest {
                operator,
                snapshot: crate::state::PreloadedSnapshot::take_legacy(&mut restored.snapshot)?,
                identity: SqlWorkIdentity {
                    node_id: frame.node_id.clone(),
                    node_order: client.node_order,
                    task_id: Some(task_id),
                },
                context: SqlRecoveryContext::from(frame.context.job()),
                launch_cancel: frame.launch_cancel.clone(),
            };
            let submitted = client.owner.submit(request);
            let completion = match submitted.result {
                Ok(ticket) => ticket.join().await,
                Err(error) => {
                    retained.operator = submitted
                        .operator
                        .map(CheckpointWorkOperator::into_compiled);
                    Err(error)
                }
            };
            match completion {
                Ok(completion) => completion
                    .install_restore(&mut retained.operator)
                    .map(|()| progress),
                Err(error) => Err(error),
            }
        }
        Err(error) => Err(error),
    };
    let progress = match preparation {
        Ok(progress) => progress,
        Err(error) => {
            frame
                .entry_ack
                .send(OperatorEntryAck {
                    node_id: frame.node_id.clone(),
                    result: Err(error),
                })
                .map_err(|_| CalcFlowError::Internal {
                    message: "failed SQL entry ack was dropped".into(),
                })?;
            tokio::select! {
                () = frame.launch_cancel.cancelled() => {},
                () = frame.context.job().cancellation().cancelled() => {},
            }
            return Err(CalcFlowError::Cancelled {
                run_id: frame.context.job().job_id().to_string(),
            });
        }
    };
    retained.assemble();
    let inputs = retained
        .inputs
        .as_mut()
        .expect("reconstructed actual inputs");
    let Some(progress) = acknowledge_entry(inputs, Ok(progress))? else {
        return Ok(());
    };
    run_after_operator_entry(inputs, progress, task_id, cooperation, Some(failure_signal)).await
}

async fn run_operator_task_body(
    inputs: &mut OperatorTaskInputs,
    task_id: TaskId,
    cooperation: OperatorCooperation,
    failure_signal: Option<&TaskFailureSignal>,
    prepared: Option<Box<PreparedExpression>>,
) -> Result<()> {
    if !wait_for_task_gate(
        &mut inputs.entry_gate,
        &inputs.launch_cancel,
        inputs.context.job().cancellation(),
        "operator launch gate closed before release",
    )
    .await?
    {
        return Ok(());
    }
    let Some(input_progress) = reset_and_acknowledge(inputs, task_id, prepared).await? else {
        return Ok(());
    };
    run_after_operator_entry(inputs, input_progress, task_id, cooperation, failure_signal).await
}

async fn run_after_operator_entry(
    inputs: &mut OperatorTaskInputs,
    input_progress: OperatorInputProgress,
    task_id: TaskId,
    cooperation: OperatorCooperation,
    failure_signal: Option<&TaskFailureSignal>,
) -> Result<()> {
    if !wait_for_task_gate(
        &mut inputs.data_gate,
        &inputs.launch_cancel,
        inputs.context.job().cancellation(),
        "operator launch gate closed before release",
    )
    .await?
    {
        return Ok(());
    }
    inputs.context.bind_task_id(task_id);
    #[cfg(test)]
    if let Some(client) = &mut inputs.entity_work {
        client.activate(task_id);
    }
    if let Some(client) = &mut inputs.sql_recovery {
        client.activate(task_id);
    }
    let result = ingress_admission::run(inputs, input_progress, cooperation, failure_signal).await;
    normalize_cancelled_result(inputs, result)
}

async fn reset_and_acknowledge(
    inputs: &mut OperatorTaskInputs,
    task_id: TaskId,
    prepared: Option<Box<PreparedExpression>>,
) -> Result<Option<OperatorInputProgress>> {
    let preparation_result = prepare_operator_for_entry(inputs, task_id, prepared).await;
    acknowledge_entry(inputs, preparation_result)
}

async fn prepare_operator_for_entry(
    inputs: &mut OperatorTaskInputs,
    task_id: TaskId,
    prepared: Option<Box<PreparedExpression>>,
) -> Result<OperatorInputProgress> {
    reset_operator(inputs, task_id).await?;
    if let Some(prepared) = prepared {
        inputs.context.job().check_cancelled()?;
        sync_adapter::install_prepared_expression(inputs, *prepared);
    } else {
        sync_adapter::prepare(inputs).await?;
    }
    match &mut inputs.restore {
        Some(restore) => {
            if restore.snapshot.is_rolling_pages() {
                restore.snapshot = Arc::new(crate::state::PreloadedSnapshot::uncredited(
                    crate::OperatorStateSnapshot::default(),
                ));
            }
            OperatorInputProgress::restore(
                inputs.ingresses.keys(),
                &restore.progress,
                restore.output_frontier,
            )
        }
        None => Ok(OperatorInputProgress::new(inputs.ingresses.keys())),
    }
}

fn acknowledge_entry(
    inputs: &mut OperatorTaskInputs,
    preparation_result: Result<OperatorInputProgress>,
) -> Result<Option<OperatorInputProgress>> {
    let (ack_result, input_progress) = match preparation_result {
        Ok(input_progress) => (Ok(()), Some(input_progress)),
        Err(error) => (Err(error), None),
    };
    if let Some(progress) = &input_progress {
        observe_join_status(inputs, progress);
        observe_asof_status(inputs, progress.output_frontier);
    }
    restore_ingress_completion(inputs, input_progress.is_some());
    let dropped_message = dropped_ack_message(inputs, input_progress.is_some());
    inputs
        .entry_ack
        .send(OperatorEntryAck {
            node_id: inputs.node_id.clone(),
            result: ack_result,
        })
        .map_err(|_| CalcFlowError::Internal {
            message: dropped_message,
        })?;
    Ok(input_progress)
}

async fn reset_operator(inputs: &mut OperatorTaskInputs, task_id: TaskId) -> Result<()> {
    if inputs.restore.is_none() {
        return reset_legacy_operator(inputs, task_id);
    }
    match &inputs.operator {
        CompiledStreamOperator::StreamJoin(_) => reset_join_metadata(inputs, task_id).await,
        CompiledStreamOperator::StreamAsofJoin(_) => reset_managed_asof(inputs, task_id).await,
        CompiledStreamOperator::External(_)
        | CompiledStreamOperator::BoundedOrder(_)
        | CompiledStreamOperator::Distinct(_) => reset_async_operator(inputs, task_id).await,
        CompiledStreamOperator::Rolling(operator)
            if matches!(
                operator.state_layout_version(),
                crate::ROLLING_INDICATOR_STATE_LAYOUT_VERSION
                    | crate::ROLLING_MACD_STATE_LAYOUT_VERSION
            ) =>
        {
            reset_async_operator(inputs, task_id).await
        }
        _ => reset_legacy_operator(inputs, task_id),
    }
}

async fn reset_async_operator(inputs: &mut OperatorTaskInputs, task_id: TaskId) -> Result<()> {
    inputs.context.bind_task_id(task_id);
    let restore = inputs.restore.as_ref().expect("restore presence checked");
    let context = StreamOperatorContext::for_task(
        inputs.context.job(),
        &inputs.node_id,
        None,
        IngressProgressSnapshot::default(),
        inputs.progress.output_budget(&inputs.outputs),
        Arc::new(inputs.progress.clone()),
    );
    let operation = async {
        inputs.operator.reset()?;
        inputs
            .operator
            .restore_async(&restore.snapshot, &context)
            .await
    };
    match AssertUnwindSafe(operation).catch_unwind().await {
        Ok(result) => {
            result?;
            inputs.metrics.observe_window(&inputs.progress.snapshot());
            Ok(())
        }
        Err(payload) => Err(CalcFlowError::TaskPanicked {
            task_id: task_id.as_u64(),
            message: panic_message(payload.as_ref()),
        }),
    }
}

async fn reset_managed_asof(inputs: &mut OperatorTaskInputs, task_id: TaskId) -> Result<()> {
    inputs.context.bind_task_id(task_id);
    match catch_unwind(AssertUnwindSafe(|| inputs.operator.reset())) {
        Ok(result) => result?,
        Err(payload) => {
            return Err(CalcFlowError::TaskPanicked {
                task_id: task_id.as_u64(),
                message: panic_message(payload.as_ref()),
            });
        }
    }
    let restore = inputs.restore.as_mut().expect("restore presence checked");
    let progress = OperatorInputProgress::restore(
        inputs.ingresses.keys(),
        &restore.progress,
        restore.output_frontier,
    )?
    .snapshot();
    let snapshot = crate::state::PreloadedSnapshot::take_legacy(&mut restore.snapshot)?;
    restore_asof_managed(
        &mut inputs.operator,
        snapshot,
        progress,
        restore.output_frontier,
        inputs.context.job(),
        Some(task_id),
    )
    .await
}

fn reset_legacy_operator(inputs: &mut OperatorTaskInputs, task_id: TaskId) -> Result<()> {
    match catch_unwind(AssertUnwindSafe(|| {
        inputs.operator.reset()?;
        if let Some(restore) = &inputs.restore {
            restore_operator_state(&mut inputs.operator, &inputs.ingresses, restore)?;
        }
        Ok(())
    })) {
        Ok(result) => result,
        Err(payload) => Err(CalcFlowError::TaskPanicked {
            task_id: task_id.as_u64(),
            message: panic_message(payload.as_ref()),
        }),
    }
}

async fn reset_join_metadata(inputs: &mut OperatorTaskInputs, task_id: TaskId) -> Result<()> {
    inputs.context.bind_task_id(task_id);
    let restore = inputs.restore.as_mut().expect("restore presence checked");
    #[cfg(test)]
    let job = inputs.context.job();
    let operation = async {
        inputs.operator.reset()?;
        let CompiledStreamOperator::StreamJoin(operator) = &mut inputs.operator else {
            unreachable!("Join dispatch checked");
        };
        #[cfg(test)]
        return operator
            .restore_managed_snapshot(
                crate::state::PreloadedSnapshot::legacy_mut(&mut restore.snapshot)?,
                job,
                Some(task_id),
            )
            .await;
        #[cfg(not(test))]
        operator.restore_native(crate::state::PreloadedSnapshot::legacy_mut(
            &mut restore.snapshot,
        )?)
    };
    match AssertUnwindSafe(operation).catch_unwind().await {
        Ok(result) => result,
        Err(payload) => Err(CalcFlowError::TaskPanicked {
            task_id: task_id.as_u64(),
            message: panic_message(payload.as_ref()),
        }),
    }
}

fn restore_operator_state(
    operator: &mut CompiledStreamOperator,
    ingresses: &BTreeMap<String, OperatorIngress>,
    restore: &OperatorRestoreState,
) -> Result<()> {
    if restore.snapshot.is_rolling_pages() {
        return operator.restore_rolling_pages(&restore.snapshot);
    }
    if !matches!(operator, CompiledStreamOperator::StreamAsofJoin(_)) {
        return operator.restore(&restore.snapshot);
    }
    let progress = OperatorInputProgress::restore(
        ingresses.keys(),
        &restore.progress,
        restore.output_frontier,
    )?;
    operator.restore_with_progress(
        &restore.snapshot,
        &progress.snapshot(),
        restore.output_frontier,
    )
}

async fn restore_asof_managed(
    operator: &mut CompiledStreamOperator,
    snapshot: crate::OperatorStateSnapshot,
    progress: IngressProgressSnapshot,
    frontier: Option<EventTime>,
    job: &crate::StreamJobContext,
    task: Option<TaskId>,
) -> Result<()> {
    let owned = std::mem::replace(operator, CompiledStreamOperator::CheckpointLoan);
    let CompiledStreamOperator::StreamAsofJoin(owned) = owned else {
        *operator = owned;
        return Err(CalcFlowError::Internal {
            message: "managed ASOF restoration requires ASOF".into(),
        });
    };
    *operator = CompiledStreamOperator::StreamAsofJoin(
        owned
            .restore_managed(snapshot, progress, frontier, job, task)
            .await?,
    );
    Ok(())
}

pub(super) fn restored_ingress_progress<'a>(
    ingresses: impl IntoIterator<Item = &'a String>,
    progress: &BTreeMap<String, OperatorIngressManifestEntry>,
    frontier: Option<EventTime>,
) -> Result<IngressProgressSnapshot> {
    Ok(OperatorInputProgress::restore(ingresses, progress, frontier)?.snapshot())
}

pub(super) fn validate_sql_restore_progress<'a>(
    ingresses: impl IntoIterator<Item = &'a String>,
    progress: &BTreeMap<String, OperatorIngressManifestEntry>,
) -> Result<()> {
    OperatorInputProgress::restore(ingresses, progress, None)?;
    Ok(())
}

/// Validates terminal ASOF state through the same ingress contract as task entry.
pub(super) async fn restore_terminal_asof<'a>(
    operator: &mut CompiledStreamOperator,
    ingresses: impl IntoIterator<Item = &'a String>,
    restore: &mut OperatorRestoreState,
    job: &crate::StreamJobContext,
) -> Result<OperatorProgress> {
    let inputs =
        OperatorInputProgress::restore(ingresses, &restore.progress, restore.output_frontier)?;
    restore_asof_managed(
        operator,
        crate::state::PreloadedSnapshot::take_legacy(&mut restore.snapshot)?,
        inputs.snapshot(),
        restore.output_frontier,
        job,
        None,
    )
    .await?;
    let mut status = operator
        .stream_asof_join_status()
        .ok_or_else(|| CalcFlowError::Internal {
            message: "terminal ASOF recovery requires an ASOF operator".into(),
        })?;
    status.output_watermark_micros = restore.output_frontier;
    let progress = OperatorProgress::default();
    progress.observe_stream_asof_join(status);
    progress.mark_ended();
    Ok(progress)
}

pub(super) async fn restore_terminal_owned_join<'a>(
    operator: &mut CompiledStreamOperator,
    ingresses: impl IntoIterator<Item = &'a String>,
    restore: &mut OperatorRestoreState,
    job: &crate::StreamJobContext,
) -> Result<OperatorProgress> {
    let inputs =
        OperatorInputProgress::restore(ingresses, &restore.progress, restore.output_frontier)?;
    let restored_progress = inputs.snapshot();
    if restored_progress
        .by_ingress()
        .values()
        .any(|input| input.state() != IngressState::Ended)
    {
        return Err(CalcFlowError::CheckpointMismatch {
            message: "terminal Join recovery requires ended ingresses".into(),
        });
    }
    operator.reset()?;
    let CompiledStreamOperator::StreamJoin(operator) = operator else {
        return Err(CalcFlowError::Internal {
            message: "terminal Join recovery requires a Join operator".into(),
        });
    };
    #[cfg(test)]
    operator
        .restore_managed_snapshot(
            crate::state::PreloadedSnapshot::legacy_mut(&mut restore.snapshot)?,
            job,
            None,
        )
        .await?;
    #[cfg(not(test))]
    operator.restore_native(crate::state::PreloadedSnapshot::legacy_mut(
        &mut restore.snapshot,
    )?)?;
    operator.validate_terminal_recovery_state()?;
    job.check_cancelled()?;
    let status = operator.status().with_ingress_progress(&restored_progress);
    let progress = OperatorProgress::default();
    progress.observe_stream_join(status);
    progress.mark_ended();
    Ok(progress)
}

#[cfg(test)]
pub(super) async fn restore_terminal_join<'a>(
    operator: &mut CompiledStreamOperator,
    ingresses: impl IntoIterator<Item = &'a String>,
    restore: &OperatorRestoreState,
    job: &crate::StreamJobContext,
) -> Result<OperatorProgress> {
    let mut owned = OperatorRestoreState {
        snapshot: restore.snapshot.clone(),
        progress: restore.progress.clone(),
        output_frontier: restore.output_frontier,
        next_epoch: restore.next_epoch,
    };
    restore_terminal_owned_join(operator, ingresses, &mut owned, job).await
}

fn restore_ingress_completion(inputs: &mut OperatorTaskInputs, succeeded: bool) {
    let Some(restore) = inputs.restore.as_ref().filter(|_| succeeded) else {
        return;
    };
    for (ingress_name, ingress) in &mut inputs.ingresses {
        ingress.saw_explicit_eof = matches!(
            restore.progress[ingress_name].state,
            ManifestIngressState::Ended
        );
    }
}

fn dropped_ack_message(inputs: &OperatorTaskInputs, succeeded: bool) -> String {
    if succeeded {
        format!("operator {:?} entry ack was dropped", inputs.node_id)
    } else {
        format!(
            "operator {:?} failed reset after its ack was dropped",
            inputs.node_id
        )
    }
}

fn normalize_cancelled_result(inputs: &OperatorTaskInputs, result: Result<()>) -> Result<()> {
    if inputs.context.job().cancellation().is_cancelled()
        && matches!(result, Err(CalcFlowError::Cancelled { .. }))
    {
        Ok(())
    } else {
        result
    }
}

async fn run_operator_loop(
    inputs: &mut OperatorTaskInputs,
    mut input_progress: OperatorInputProgress,
    cooperation: OperatorCooperation,
) -> Result<()> {
    if inputs.ingresses.is_empty() {
        return Err(CalcFlowError::Internal {
            message: format!("operator {:?} has no runtime ingress", inputs.node_id),
        });
    }
    let mut barrier_alignment = OperatorBarrierAlignment::with_expected_epoch(
        inputs.restore.as_ref().map(|restore| restore.next_epoch),
    );
    let mut skipped_data = false;
    let mut handoff_due = false;
    let mut last_ingress = None;
    loop {
        if inputs
            .ingresses
            .values()
            .all(|ingress| ingress.saw_explicit_eof)
        {
            finish_operator(inputs, &input_progress, barrier_alignment.completed_epoch).await?;
            if cooperation != OperatorCooperation::Disabled {
                tokio::task::yield_now().await;
            }
            return Ok(());
        }
        let mut receive_suspended = false;
        let received = if cooperation == OperatorCooperation::BoundedData {
            receive_operator_message_observing_pending(
                inputs,
                &barrier_alignment,
                last_ingress.as_deref(),
                &mut receive_suspended,
            )
            .await?
        } else {
            receive_operator_message(inputs, &barrier_alignment, last_ingress.as_deref()).await?
        };
        let Some((ingress_name, message)) = received else {
            return Ok(());
        };
        last_ingress = Some(ingress_name.clone());
        if receive_suspended {
            skipped_data = false;
        } else if handoff_due {
            tokio::task::yield_now().await;
            if inputs.context.job().cancellation().is_cancelled() {
                return Ok(());
            }
        }
        let kind = message.kind();
        dispatch_or_cancel(
            inputs,
            &ingress_name,
            message,
            &mut input_progress,
            &mut barrier_alignment,
        )
        .await?;
        ingress_admission::acknowledge(inputs, &ingress_name, &input_progress);
        handoff_due = cooperation.after_dispatch(kind, &mut skipped_data);
        if handoff_due
            && (cooperation != OperatorCooperation::BoundedData
                || kind == StreamMessageKind::EndOfInput)
        {
            tokio::task::yield_now().await;
            handoff_due = false;
        }
    }
}

async fn finish_operator(
    inputs: &mut OperatorTaskInputs,
    input_progress: &OperatorInputProgress,
    completed_epoch: Option<Epoch>,
) -> Result<()> {
    if sync_adapter::is_sync(&inputs.operator) {
        return finish_sync_operator(inputs, input_progress, completed_epoch).await;
    }
    let input_watermark = input_progress.input_watermark();
    let cancellation = inputs.context.job().cancellation().clone();
    let output_budget = inputs.progress.output_budget(&inputs.outputs);
    let late_metrics: Arc<dyn LateMetricSink> = Arc::new(inputs.progress.clone());
    let context = StreamOperatorContext::for_task(
        inputs.context.job(),
        &inputs.node_id,
        input_watermark,
        input_progress.snapshot(),
        output_budget,
        late_metrics,
    )
    .with_task_id(inputs.context.task_id());
    inputs.progress.record_on_end()?;
    let callback = inputs
        .progress
        .begin_rolling(RollingCallback::End, &cancellation);
    let context = attach_rolling_context(context, callback.as_ref());
    #[cfg(test)]
    let context = attach_entity_context(context, inputs.entity_work.as_ref());
    let mut collector = ChannelStreamCollector::new(
        &inputs.node_id,
        inputs.context.job().job_id(),
        &inputs.output_ports,
        &mut inputs.outputs,
        inputs.context.job().cancellation(),
        &inputs.progress,
        &inputs.metrics,
    )
    .with_rolling_metrics(context.rolling_metrics());
    let result = tokio::select! {
        biased;
        result = inputs.operator.on_end(&context, &mut collector) => Some(result),
        () = cancellation.cancelled() => None,
    };
    if let Some(result) = result {
        if let Some(callback) = callback {
            callback.complete(&result);
        }
        #[cfg(test)]
        if let Some(task) = &inputs.entity_work {
            task.settle_current_scope().await;
        }
        result?;
    } else {
        drop(callback);
        #[cfg(test)]
        if let Some(task) = &inputs.entity_work {
            task.settle_current_scope().await;
        }
        return Ok(());
    }
    forward_control(
        &mut inputs.outputs,
        &inputs.late_output_ports,
        StreamMessage::end_of_input(),
        inputs.context.job(),
    )
    .await?;
    inputs.progress.mark_ended();
    complete_terminal_checkpoint(inputs, input_progress, completed_epoch).await
}

async fn finish_sync_operator(
    inputs: &mut OperatorTaskInputs,
    input_progress: &OperatorInputProgress,
    completed_epoch: Option<Epoch>,
) -> Result<()> {
    finish_sync_outputs(inputs, input_progress).await?;
    complete_terminal_checkpoint(inputs, input_progress, completed_epoch).await
}

async fn finish_sync_outputs(
    inputs: &mut OperatorTaskInputs,
    input_progress: &OperatorInputProgress,
) -> Result<()> {
    inputs.progress.record_on_end()?;
    let callback = inputs
        .progress
        .begin_rolling(RollingCallback::End, inputs.context.job().cancellation());
    let rolling = callback
        .as_ref()
        .map(|callback| callback.recorder().clone());
    let result = sync_adapter::end(inputs, input_progress.input_watermark(), rolling).await;
    if let Some(callback) = callback {
        callback.complete(&result);
    }
    #[cfg(test)]
    if let Some(task) = &inputs.entity_work {
        task.settle_current_scope().await;
    }
    result?;
    sync_adapter::forward_control(inputs, StreamMessage::end_of_input()).await?;
    inputs.progress.mark_ended();
    Ok(())
}

async fn complete_terminal_checkpoint(
    inputs: &mut OperatorTaskInputs,
    input_progress: &OperatorInputProgress,
    mut completed_epoch: Option<Epoch>,
) -> Result<()> {
    let Some(terminal) = inputs
        .checkpoint
        .as_mut()
        .and_then(|checkpoint| checkpoint.terminal.as_mut())
    else {
        return Ok(());
    };
    let cancellation = inputs.context.job().cancellation().clone();
    tokio::select! {
        biased;
        () = cancellation.cancelled() => return Ok(()),
        result = terminal.ready.send(inputs.node_id.clone()) => result.map_err(|_| {
            CalcFlowError::Internal {
                message: format!("operator {:?} terminal readiness channel closed", inputs.node_id),
            }
        })?,
    }
    while let Some(command) = receive_ended_checkpoint_command(inputs, &cancellation).await? {
        if capture_ended_checkpoint(inputs, input_progress, command, &mut completed_epoch).await? {
            return Ok(());
        }
    }
    Ok(())
}

async fn receive_ended_checkpoint_command(
    inputs: &mut OperatorTaskInputs,
    cancellation: &CancellationToken,
) -> Result<Option<OperatorCheckpointCommand>> {
    let terminal = inputs
        .checkpoint
        .as_mut()
        .and_then(|port| port.terminal.as_mut())
        .expect("ended checkpoint owns its terminal port");
    tokio::select! {
        biased;
        () = cancellation.cancelled() => Ok(None),
        command = terminal.commands.recv() => command.map(Some).ok_or_else(|| CalcFlowError::Internal {
            message: format!("operator {:?} terminal checkpoint command channel closed", inputs.node_id),
        }),
    }
}

async fn capture_ended_checkpoint(
    inputs: &mut OperatorTaskInputs,
    input_progress: &OperatorInputProgress,
    command: OperatorCheckpointCommand,
    completed_epoch: &mut Option<Epoch>,
) -> Result<bool> {
    let (epoch, terminal) = match command {
        // Readiness may overtake a real barrier ACK already in the bounded
        // channel. Keep that original cut instead of recapturing post-EOF state.
        OperatorCheckpointCommand::Capture(epoch) if *completed_epoch == Some(epoch) => {
            return Ok(false);
        }
        OperatorCheckpointCommand::Capture(epoch) => (epoch, false),
        OperatorCheckpointCommand::Terminal(epoch) => (epoch, true),
    };
    if completed_epoch.is_some_and(|completed| epoch <= completed) {
        return Err(CalcFlowError::CheckpointMismatch {
            message: format!(
                "operator {:?} ended checkpoint epoch regressed",
                inputs.node_id
            ),
        });
    }
    let ack = capture_operator_checkpoint(inputs, input_progress, epoch).await?;
    send_operator_checkpoint_ack(inputs, ack).await?;
    *completed_epoch = Some(epoch);
    Ok(terminal)
}

async fn receive_operator_message_observing_pending(
    inputs: &mut OperatorTaskInputs,
    barrier_alignment: &OperatorBarrierAlignment,
    last_ingress: Option<&str>,
    suspended: &mut bool,
) -> Result<Option<(Arc<str>, StreamMessage)>> {
    let mut receive = std::pin::pin!(receive_operator_message(
        inputs,
        barrier_alignment,
        last_ingress
    ));
    std::future::poll_fn(|context| {
        let result = receive.as_mut().poll(context);
        *suspended |= result.is_pending();
        result
    })
    .await
}

fn try_receive_pass<'a>(
    ingresses: impl Iterator<Item = (&'a String, &'a mut OperatorIngress)>,
    barrier_alignment: &OperatorBarrierAlignment,
) -> Result<Option<(Arc<str>, Option<StreamMessage>)>> {
    for (name, ingress) in ingresses {
        if !ingress_active(name, ingress, barrier_alignment) {
            continue;
        }
        match ingress.try_recv_nonblocking()? {
            TryRecvOutcome::Message(message) => {
                return Ok(Some((ingress_key(name, ingress), Some(message))));
            }
            TryRecvOutcome::Closed => {
                return Ok(Some((ingress_key(name, ingress), None)));
            }
            TryRecvOutcome::Empty => {}
        }
    }
    Ok(None)
}

fn try_receive_ready(
    ingresses: &mut BTreeMap<String, OperatorIngress>,
    barrier_alignment: &OperatorBarrierAlignment,
    last_ingress: Option<&str>,
) -> Result<Option<(Arc<str>, Option<StreamMessage>)>> {
    if let Some(last) = last_ingress {
        let after = ingresses
            .iter_mut()
            .filter(|(name, _)| name.as_str() > last);
        if let Some(found) = try_receive_pass(after, barrier_alignment)? {
            return Ok(Some(found));
        }
        let up_to = ingresses
            .iter_mut()
            .filter(|(name, _)| name.as_str() <= last);
        return try_receive_pass(up_to, barrier_alignment);
    }
    try_receive_pass(ingresses.iter_mut(), barrier_alignment)
}

fn finalize_received_message(
    inputs: &OperatorTaskInputs,
    (ingress_name, message): (Arc<str>, Option<StreamMessage>),
) -> Result<Option<(Arc<str>, StreamMessage)>> {
    match message {
        Some(message) => Ok(Some((ingress_name, message))),
        None if inputs.context.job().cancellation().is_cancelled() => Ok(None),
        None => Err(CalcFlowError::EdgeClosed {
            edge: inputs.ingresses[ingress_name.as_ref()].edge_id.clone(),
        }),
    }
}

async fn receive_operator_message(
    inputs: &mut OperatorTaskInputs,
    barrier_alignment: &OperatorBarrierAlignment,
    last_ingress: Option<&str>,
) -> Result<Option<(Arc<str>, StreamMessage)>> {
    let cancellation = inputs.context.job().cancellation();
    if cancellation.is_cancelled() {
        return Ok(None);
    }
    let received = if let Some(received) =
        try_receive_ready(&mut inputs.ingresses, barrier_alignment, last_ingress)?
    {
        received
    } else {
        tokio::select! {
            biased;
            () = cancellation.cancelled() => return Ok(None),
            received = receive_ready(&mut inputs.ingresses, barrier_alignment, last_ingress) => received?,
        }
    };
    finalize_received_message(inputs, received)
}

async fn dispatch_or_cancel(
    inputs: &mut OperatorTaskInputs,
    ingress_name: &str,
    message: StreamMessage,
    input_progress: &mut OperatorInputProgress,
    barrier_alignment: &mut OperatorBarrierAlignment,
) -> Result<()> {
    let cancellation = inputs.context.job().cancellation().clone();
    let can_complete_barrier = matches!(
        message.kind(),
        StreamMessageKind::Barrier | StreamMessageKind::EndOfInput
    );
    let result = tokio::select! {
        biased;
        result = dispatch_message(inputs, ingress_name, message, input_progress, barrier_alignment) => result,
        () = cancellation.cancelled() => Ok(()),
    };
    let result = if result.is_ok() && can_complete_barrier && !cancellation.is_cancelled() {
        let result = complete_barrier_if_ready(inputs, input_progress, barrier_alignment).await;
        observe_join_status(inputs, input_progress);
        observe_asof_status(inputs, input_progress.output_frontier);
        result
    } else {
        result
    };
    #[cfg(test)]
    if let Some(task) = &inputs.entity_work {
        task.settle_current_scope().await;
    }
    if cancellation.is_cancelled() && matches!(result, Err(CalcFlowError::Cancelled { .. })) {
        Ok(())
    } else {
        result
    }
}

type ReceiveFuture<'a> =
    Pin<Box<dyn Future<Output = (Arc<str>, Result<Option<StreamMessage>>)> + Send + 'a>>;

fn ingress_key(map_name: &str, ingress: &OperatorIngress) -> Arc<str> {
    if ingress.name.as_ref() == map_name {
        Arc::clone(&ingress.name)
    } else {
        Arc::from(map_name)
    }
}

fn ingress_active(
    name: &str,
    ingress: &OperatorIngress,
    barrier_alignment: &OperatorBarrierAlignment,
) -> bool {
    !ingress.saw_explicit_eof && !barrier_alignment.is_blocked(name)
}

async fn receive_ready_one(
    ingresses: &mut BTreeMap<String, OperatorIngress>,
    barrier_alignment: &OperatorBarrierAlignment,
) -> Result<(Arc<str>, Option<StreamMessage>)> {
    let (map_name, ingress) = ingresses
        .iter_mut()
        .find(|(name, ingress)| ingress_active(name, ingress, barrier_alignment))
        .expect("one active ingress");
    let key = ingress_key(map_name, ingress);
    Ok((key, ingress.recv().await?))
}

async fn receive_ready_two(
    ingresses: &mut BTreeMap<String, OperatorIngress>,
    barrier_alignment: &OperatorBarrierAlignment,
    last_ingress: Option<&str>,
) -> Result<(Arc<str>, Option<StreamMessage>)> {
    let mut active = ingresses
        .iter_mut()
        .filter(|(name, ingress)| ingress_active(name, ingress, barrier_alignment));
    let (name_a, ingress_a) = active.next().expect("first active ingress");
    let (name_b, ingress_b) = active.next().expect("second active ingress");
    let poll_b_first =
        last_ingress.is_some_and(|last| name_a.as_str() <= last && last < name_b.as_str());
    let (first_name, first_ingress, second_name, second_ingress) = if poll_b_first {
        (name_b.as_str(), ingress_b, name_a.as_str(), ingress_a)
    } else {
        (name_a.as_str(), ingress_a, name_b.as_str(), ingress_b)
    };
    tokio::select! {
        biased;
        result = first_ingress.recv() => {
            let message = result?;
            Ok((ingress_key(first_name, first_ingress), message))
        }
        result = second_ingress.recv() => {
            let message = result?;
            Ok((ingress_key(second_name, second_ingress), message))
        }
    }
}

async fn receive_ready_three(
    ingresses: &mut BTreeMap<String, OperatorIngress>,
    barrier_alignment: &OperatorBarrierAlignment,
    last_ingress: Option<&str>,
) -> Result<(Arc<str>, Option<StreamMessage>)> {
    let mut active = ingresses
        .iter_mut()
        .filter(|(name, ingress)| ingress_active(name, ingress, barrier_alignment));
    let (name_a, ingress_a) = active.next().expect("first active ingress");
    let (name_b, ingress_b) = active.next().expect("second active ingress");
    let (name_c, ingress_c) = active.next().expect("third active ingress");
    let mut entries = [
        (name_a.as_str(), ingress_a),
        (name_b.as_str(), ingress_b),
        (name_c.as_str(), ingress_c),
    ];
    let start = last_ingress
        .and_then(|last| entries.iter().position(|(name, _)| *name > last))
        .unwrap_or(0);
    entries.rotate_left(start);
    let [
        (name_a, ingress_a),
        (name_b, ingress_b),
        (name_c, ingress_c),
    ] = entries;
    tokio::select! {
        biased;
        result = ingress_a.recv() => {
            let message = result?;
            Ok((ingress_key(name_a, ingress_a), message))
        }
        result = ingress_b.recv() => {
            let message = result?;
            Ok((ingress_key(name_b, ingress_b), message))
        }
        result = ingress_c.recv() => {
            let message = result?;
            Ok((ingress_key(name_c, ingress_c), message))
        }
    }
}

async fn receive_ready_four(
    ingresses: &mut BTreeMap<String, OperatorIngress>,
    barrier_alignment: &OperatorBarrierAlignment,
    last_ingress: Option<&str>,
) -> Result<(Arc<str>, Option<StreamMessage>)> {
    let mut active = ingresses
        .iter_mut()
        .filter(|(name, ingress)| ingress_active(name, ingress, barrier_alignment));
    let (name_a, ingress_a) = active.next().expect("first active ingress");
    let (name_b, ingress_b) = active.next().expect("second active ingress");
    let (name_c, ingress_c) = active.next().expect("third active ingress");
    let (name_d, ingress_d) = active.next().expect("fourth active ingress");
    let mut entries = [
        (name_a.as_str(), ingress_a),
        (name_b.as_str(), ingress_b),
        (name_c.as_str(), ingress_c),
        (name_d.as_str(), ingress_d),
    ];
    let start = last_ingress
        .and_then(|last| entries.iter().position(|(name, _)| *name > last))
        .unwrap_or(0);
    entries.rotate_left(start);
    let [
        (name_a, ingress_a),
        (name_b, ingress_b),
        (name_c, ingress_c),
        (name_d, ingress_d),
    ] = entries;
    tokio::select! {
        biased;
        result = ingress_a.recv() => {
            let message = result?;
            Ok((ingress_key(name_a, ingress_a), message))
        }
        result = ingress_b.recv() => {
            let message = result?;
            Ok((ingress_key(name_b, ingress_b), message))
        }
        result = ingress_c.recv() => {
            let message = result?;
            Ok((ingress_key(name_c, ingress_c), message))
        }
        result = ingress_d.recv() => {
            let message = result?;
            Ok((ingress_key(name_d, ingress_d), message))
        }
    }
}

async fn receive_ready_many(
    ingresses: &mut BTreeMap<String, OperatorIngress>,
    barrier_alignment: &OperatorBarrierAlignment,
    last_ingress: Option<&str>,
) -> Result<(Arc<str>, Option<StreamMessage>)> {
    let start = last_ingress.map_or(0, |last| {
        ingresses
            .iter()
            .filter(|(name, ingress)| {
                name.as_str() <= last && ingress_active(name, ingress, barrier_alignment)
            })
            .count()
    });
    let mut receives = ingresses
        .iter_mut()
        .filter(|(name, ingress)| ingress_active(name, ingress, barrier_alignment))
        .map(|(name, ingress)| {
            let name = ingress_key(name, ingress);
            Box::pin(async move { (name, ingress.recv().await) }) as ReceiveFuture<'_>
        })
        .collect::<Vec<_>>();
    if start < receives.len() {
        receives.rotate_left(start);
    }
    let ((name, result), _, _) = select_all(receives).await;
    Ok((name, result?))
}

async fn receive_ready(
    ingresses: &mut BTreeMap<String, OperatorIngress>,
    barrier_alignment: &OperatorBarrierAlignment,
    last_ingress: Option<&str>,
) -> Result<(Arc<str>, Option<StreamMessage>)> {
    let active_count = ingresses
        .iter()
        .filter(|(name, ingress)| ingress_active(name, ingress, barrier_alignment))
        .take(5)
        .count();
    match active_count {
        1 => receive_ready_one(ingresses, barrier_alignment).await,
        2 => receive_ready_two(ingresses, barrier_alignment, last_ingress).await,
        3 => receive_ready_three(ingresses, barrier_alignment, last_ingress).await,
        4 => receive_ready_four(ingresses, barrier_alignment, last_ingress).await,
        _ => receive_ready_many(ingresses, barrier_alignment, last_ingress).await,
    }
}

async fn dispatch_message(
    inputs: &mut OperatorTaskInputs,
    ingress_name: &str,
    message: StreamMessage,
    input_progress: &mut OperatorInputProgress,
    barrier_alignment: &mut OperatorBarrierAlignment,
) -> Result<()> {
    #[cfg(feature = "benchmark-internals")]
    let benchmark_watermark = message.as_watermark();
    let result = dispatch_message_inner(
        inputs,
        ingress_name,
        message,
        input_progress,
        barrier_alignment,
    )
    .await;
    #[cfg(feature = "benchmark-internals")]
    if result.is_ok()
        && let Some(watermark) = benchmark_watermark
    {
        inputs
            .context
            .job()
            .dispatch_trace()
            .complete_watermark(&inputs.node_id, watermark.as_micros());
    }
    observe_join_status(inputs, input_progress);
    observe_asof_status(inputs, input_progress.output_frontier);
    result
}

fn observe_join_status(inputs: &OperatorTaskInputs, progress: &OperatorInputProgress) {
    if let Some(status) = inputs.operator.stream_join_status() {
        inputs
            .progress
            .observe_stream_join(status.with_ingress_progress(&progress.cached_snapshot));
    }
}

fn observe_asof_status(inputs: &OperatorTaskInputs, output_frontier: Option<EventTime>) {
    if let Some(mut status) = inputs.operator.stream_asof_join_status() {
        status.output_watermark_micros = output_frontier;
        inputs.progress.observe_stream_asof_join(status);
    }
}

/// Evaluates one watermark/idle input and forwards the resulting transitions.
async fn dispatch_progress(
    inputs: &mut OperatorTaskInputs,
    ingress_name: &str,
    input: AggregateInput,
    input_progress: &mut OperatorInputProgress,
) -> Result<()> {
    let transition = control::evaluate_progress(input_progress, ingress_name, input)?;
    dispatch_progress_transition(
        inputs,
        ingress_name,
        transition.emissions,
        transition.previous_watermark,
        transition.ingress_progress,
        transition.aggregate_input_frontier,
        &mut input_progress.output_frontier,
    )
    .await
}

async fn dispatch_message_inner(
    inputs: &mut OperatorTaskInputs,
    ingress_name: &str,
    message: StreamMessage,
    input_progress: &mut OperatorInputProgress,
    barrier_alignment: &mut OperatorBarrierAlignment,
) -> Result<()> {
    #[cfg(feature = "benchmark-internals")]
    if matches!(inputs.operator, CompiledStreamOperator::StreamAsofJoin(_)) {
        inputs
            .context
            .job()
            .dispatch_trace()
            .record(&inputs.node_id, ingress_name, &message)?;
    }
    match message.kind() {
        StreamMessageKind::Data => {
            let watermark = control::evaluate_data(input_progress, ingress_name)?;
            dispatch_data(
                inputs,
                ingress_name,
                message,
                watermark,
                &input_progress.cached_snapshot,
            )
            .await
        }
        StreamMessageKind::Watermark => {
            let watermark = message
                .as_watermark()
                .expect("watermark kind always carries event time");
            dispatch_progress(
                inputs,
                ingress_name,
                AggregateInput::Watermark(watermark),
                input_progress,
            )
            .await
        }
        StreamMessageKind::Idle => {
            dispatch_progress(inputs, ingress_name, AggregateInput::Idle, input_progress).await
        }
        StreamMessageKind::Barrier => {
            dispatch_barrier(inputs, ingress_name, &message, barrier_alignment)
        }
        StreamMessageKind::EndOfInput => {
            let transition =
                control::evaluate_progress(input_progress, ingress_name, AggregateInput::End)?;
            dispatch_progress_transition(
                inputs,
                ingress_name,
                transition.emissions,
                transition.previous_watermark,
                transition.ingress_progress,
                transition.aggregate_input_frontier,
                &mut input_progress.output_frontier,
            )
            .await?;
            inputs
                .ingresses
                .get_mut(ingress_name)
                .expect("selected ingress remains registered")
                .saw_explicit_eof = true;
            Ok(())
        }
    }
}

#[derive(Default)]
struct OperatorBarrierAlignment {
    active_epoch: Option<Epoch>,
    expected_epoch: Option<Epoch>,
    completed_epoch: Option<Epoch>,
    arrived: BTreeSet<String>,
}

impl OperatorBarrierAlignment {
    fn with_expected_epoch(expected_epoch: Option<Epoch>) -> Self {
        Self {
            expected_epoch,
            completed_epoch: expected_epoch.and_then(|epoch| {
                Epoch::new(epoch.as_u64().checked_sub(1).expect("epochs are non-zero"))
            }),
            ..Self::default()
        }
    }

    fn is_blocked(&self, ingress_name: &str) -> bool {
        self.arrived.contains(ingress_name)
    }

    fn accept(&mut self, node_id: &str, ingress_name: &str, epoch: Epoch) -> Result<bool> {
        if self.completed_epoch == Some(epoch) {
            return Ok(false);
        }
        if self
            .expected_epoch
            .is_some_and(|expected| expected != epoch)
        {
            return Err(operator_barrier_mismatch(
                node_id,
                ingress_name,
                epoch,
                "does not match the next expected epoch",
            ));
        }
        if self.active_epoch.is_some_and(|active| active != epoch) {
            return Err(operator_barrier_mismatch(
                node_id,
                ingress_name,
                epoch,
                "does not match the active alignment epoch",
            ));
        }
        if !self.arrived.insert(ingress_name.into()) {
            return Ok(false);
        }
        self.active_epoch = Some(epoch);
        Ok(true)
    }

    fn ready(&self, ingresses: &BTreeMap<String, OperatorIngress>) -> bool {
        self.active_epoch.is_some()
            && ingresses
                .iter()
                .all(|(name, ingress)| ingress.saw_explicit_eof || self.arrived.contains(name))
    }

    const fn active_epoch(&self) -> Option<Epoch> {
        self.active_epoch
    }

    fn complete(&mut self, epoch: Epoch, next_epoch: Epoch) {
        self.active_epoch = None;
        self.expected_epoch = Some(next_epoch);
        self.completed_epoch = Some(epoch);
        self.arrived.clear();
        debug_assert_ne!(epoch, next_epoch);
    }
}

fn dispatch_barrier(
    inputs: &mut OperatorTaskInputs,
    ingress_name: &str,
    message: &StreamMessage,
    alignment: &mut OperatorBarrierAlignment,
) -> Result<()> {
    if inputs.checkpoint.is_none() {
        return Err(unsupported_control(
            inputs,
            ingress_name,
            "barrier",
            "barrier control is unavailable before M5; no downstream control was emitted",
        ));
    }
    let epoch = message
        .as_barrier()
        .expect("barrier kind always carries an epoch");
    if !alignment.accept(&inputs.node_id, ingress_name, epoch)? {
        return Ok(());
    }
    #[cfg(test)]
    if !alignment.ready(&inputs.ingresses)
        && let Some(fault) = inputs
            .checkpoint
            .as_ref()
            .and_then(|checkpoint| checkpoint.alignment_fault.as_ref())
    {
        fault()?;
        if inputs.context.job().cancellation().is_cancelled() {
            return Ok(());
        }
    }
    Ok(())
}

async fn complete_barrier_if_ready(
    inputs: &mut OperatorTaskInputs,
    input_progress: &OperatorInputProgress,
    alignment: &mut OperatorBarrierAlignment,
) -> Result<()> {
    if !alignment.ready(&inputs.ingresses) {
        return Ok(());
    }
    let epoch = alignment
        .active_epoch()
        .expect("ready operator alignment always has an active epoch");
    let next_epoch = epoch.next()?;
    let ack = capture_operator_checkpoint(inputs, input_progress, epoch).await?;
    send_operator_checkpoint_ack(inputs, ack).await?;
    if sync_adapter::is_sync(&inputs.operator) {
        sync_adapter::forward_control(inputs, StreamMessage::barrier(epoch)).await?;
    } else {
        forward_control(
            &mut inputs.outputs,
            &inputs.late_output_ports,
            StreamMessage::barrier(epoch),
            inputs.context.job(),
        )
        .await?;
    }
    alignment.complete(epoch, next_epoch);
    Ok(())
}

async fn prepare_sql_checkpoint(
    inputs: &mut OperatorTaskInputs,
) -> Result<Option<crate::OperatorStateSnapshot>> {
    if !CheckpointWorkOperator::needs_checkpoint(&inputs.operator) {
        return Ok(None);
    }
    let client = inputs
        .sql_recovery
        .as_ref()
        .ok_or_else(|| CalcFlowError::Internal {
            message: "SQL checkpoint work has no job owner".into(),
        })?;
    let task_id = client.task_id.ok_or_else(|| CalcFlowError::Internal {
        message: "SQL checkpoint work has no registered task identity".into(),
    })?;
    let reservation =
        CheckpointWorkOperator::reserve_checkpoint(&mut inputs.operator, inputs.node_id.len())?;
    let operator = std::mem::replace(&mut inputs.operator, CompiledStreamOperator::CheckpointLoan);
    let operator = CheckpointWorkOperator::from_compiled(operator);
    let submitted = client.owner.submit_capture(SqlCaptureRequest {
        operator,
        identity: SqlWorkIdentity {
            node_id: inputs.node_id.clone(),
            node_order: client.node_order,
            task_id: Some(task_id),
        },
        context: SqlRecoveryContext::from(inputs.context.job()),
        launch_cancel: inputs.launch_cancel.clone(),
        reservation,
    });
    let ticket = match submitted.result {
        Ok(ticket) => ticket,
        Err(error) => {
            inputs.operator = submitted
                .operator
                .expect("refused work returns its operator")
                .into_compiled();
            return Err(error);
        }
    };
    let snapshot = ticket
        .join()
        .await?
        .install_checkpoint(&mut inputs.operator)?;
    Ok(Some(snapshot))
}

async fn capture_prepared_asof(
    operator: &mut CompiledStreamOperator,
    epoch: Epoch,
    job: &crate::StreamJobContext,
    task: Option<TaskId>,
) -> Result<(
    crate::OperatorStateSnapshot,
    Option<OperatorCheckpointCredit>,
)> {
    #[cfg(test)]
    if let CompiledStreamOperator::StreamJoin(join) = operator {
        if join.checkpoint_v1_test_producer() {
            return crate::StreamOperator::checkpoint(join.as_mut(), epoch)
                .map(|snapshot| (snapshot, None));
        }
        return join
            .capture_v2_checkpoint_owned(epoch)
            .map(|(snapshot, credit)| (snapshot, Some(credit)));
    }
    #[cfg(not(test))]
    if matches!(operator, CompiledStreamOperator::StreamJoin(_)) {
        return Err(CalcFlowError::CheckpointMismatch {
            message: "native Join capture is required before opaque checkpoint assembly".into(),
        });
    }
    if !matches!(operator, CompiledStreamOperator::StreamAsofJoin(_)) {
        return operator.checkpoint(epoch).map(|snapshot| (snapshot, None));
    }
    let owned = std::mem::replace(operator, CompiledStreamOperator::CheckpointLoan);
    let CompiledStreamOperator::StreamAsofJoin(owned) = owned else {
        unreachable!("ASOF capture routing checked variant");
    };
    let (restored, snapshot) = owned.capture_managed(epoch, job, task).await?;
    *operator = CompiledStreamOperator::StreamAsofJoin(restored);
    Ok((snapshot, None))
}

async fn capture_operator_checkpoint(
    inputs: &mut OperatorTaskInputs,
    input_progress: &OperatorInputProgress,
    epoch: Epoch,
) -> Result<OperatorCheckpointAck> {
    let result = capture_operator_checkpoint_inner(inputs, input_progress, epoch).await;
    if result.is_err() {
        inputs.operator.abort_native_checkpoint(epoch)?;
    }
    result
}

async fn capture_operator_checkpoint_inner(
    inputs: &mut OperatorTaskInputs,
    input_progress: &OperatorInputProgress,
    epoch: Epoch,
) -> Result<OperatorCheckpointAck> {
    let cancellation = inputs.context.job().cancellation().clone();
    inputs.context.job().check_cancelled()?;
    let native = inputs
        .operator
        .native_checkpoint(epoch, &inputs.node_id, inputs.context.job())?;
    inputs.context.job().check_cancelled()?;
    let (snapshot, capture_credit) = if let Some(capture) = &native {
        (
            crate::OperatorStateSnapshot {
                inline_metadata: capture.metadata(),
                segments: BTreeMap::new(),
            },
            None,
        )
    } else {
        tokio::select! {
            biased;
            result = prepare_operator_snapshot(inputs, input_progress, epoch) => result?,
            () = cancellation.cancelled() => return Err(CalcFlowError::Cancelled {
                run_id: inputs.context.job().job_id().to_string(),
            }),
        }
    };
    let snapshot =
        encode_operator_snapshot(inputs, input_progress, snapshot, capture_credit.as_ref())?;
    let (snapshot, native) = capture_sql_pages(&inputs.operator, snapshot, native)?;
    let (snapshot, native) = encode_native_checkpoint_metadata(snapshot, native)?;
    let native_bytes = native
        .as_ref()
        .map_or(Ok(0), ManagedOperatorCapture::reservation_bytes)?;
    let precharged = native
        .as_ref()
        .map_or(0, ManagedOperatorCapture::precharged_bytes);
    let reservation_bytes = opaque_capture_reservation(&snapshot)?
        .checked_add(native_bytes)
        .ok_or_else(|| CalcFlowError::CheckpointMismatch {
            message: "native checkpoint reservation overflow".into(),
        })?
        .saturating_sub(precharged);
    let reservation = inputs
        .context
        .job()
        .checkpoint_budget()
        .reserve(reservation_bytes)?;
    let state = crate::OperatorManifestEntry {
        progress: input_progress.manifest_entries()?,
        inline_metadata: snapshot.inline_metadata.clone(),
        segments: Vec::new(),
    };
    Ok(OperatorCheckpointAck {
        node_id: inputs.node_id.clone(),
        epoch,
        state,
        snapshot,
        native,
        output_frontier: inputs
            .operator
            .requires_output_frontier_state()
            .then_some(input_progress.output_frontier)
            .flatten(),
        working: None,
        capture_credit,
        reservation,
    })
}

fn capture_sql_pages(
    operator: &CompiledStreamOperator,
    mut snapshot: crate::OperatorStateSnapshot,
    native: Option<ManagedOperatorCapture>,
) -> Result<(crate::OperatorStateSnapshot, Option<ManagedOperatorCapture>)> {
    let (CompiledStreamOperator::Sql(sql), None) = (operator, native.as_ref()) else {
        return Ok((snapshot, native));
    };
    let Some(capture) = sql.capture_compact_pages(&snapshot)? else {
        return Ok((snapshot, None));
    };
    snapshot.segments.clear();
    Ok((snapshot, Some(ManagedOperatorCapture::CompactSql(capture))))
}

fn encode_native_checkpoint_metadata(
    snapshot: crate::OperatorStateSnapshot,
    native: Option<ManagedOperatorCapture>,
) -> Result<(crate::OperatorStateSnapshot, Option<ManagedOperatorCapture>)> {
    let Some(capture) = native else {
        return Ok((snapshot, None));
    };
    let mut metadata = capture.metadata();
    for key in [
        crate::pipeline::OPERATOR_STATE_VERSION_KEY,
        crate::pipeline::OUTPUT_FRONTIER_METADATA_KEY_V1,
    ] {
        if let Some(value) = snapshot.inline_metadata.get(key) {
            metadata.insert(key.into(), value.clone());
        }
    }
    let capture = capture.with_metadata(metadata)?;
    let snapshot = crate::OperatorStateSnapshot {
        inline_metadata: capture.metadata(),
        ..snapshot
    };
    Ok((snapshot, Some(capture)))
}

fn opaque_capture_reservation(snapshot: &crate::OperatorStateSnapshot) -> Result<u64> {
    let metadata =
        serde_json::to_value(&snapshot.inline_metadata).map_err(|error| CalcFlowError::Format {
            message: format!("operator checkpoint metadata is not JSON: {error}"),
        })?;
    let metadata_bytes = crate::canonical_json(&metadata)?.len() as u64;
    let segments = snapshot
        .segments
        .iter()
        .try_fold(0_u64, |total, (id, segment)| {
            let bytes = (segment.bytes().len() as u64)
                .checked_add(id.len() as u64)
                .and_then(|bytes| bytes.checked_add(segment.sha256().len() as u64))
                .ok_or_else(|| CalcFlowError::CheckpointMismatch {
                    message: "opaque checkpoint reservation overflow".into(),
                })?;
            total
                .checked_add(bytes)
                .ok_or_else(|| CalcFlowError::CheckpointMismatch {
                    message: "opaque checkpoint reservation overflow".into(),
                })
        })?;
    metadata_bytes
        .checked_add(segments)
        .and_then(|bytes| bytes.checked_mul(2))
        .ok_or_else(|| CalcFlowError::CheckpointMismatch {
            message: "opaque checkpoint reservation overflow".into(),
        })
}

async fn prepare_operator_snapshot(
    inputs: &mut OperatorTaskInputs,
    input_progress: &OperatorInputProgress,
    epoch: Epoch,
) -> Result<(
    crate::OperatorStateSnapshot,
    Option<OperatorCheckpointCredit>,
)> {
    let prepared = prepare_sql_checkpoint(inputs).await?;
    if let Some(snapshot) = prepared {
        Ok((snapshot, None))
    } else {
        let context = StreamOperatorContext::for_task(
            inputs.context.job(),
            &inputs.node_id,
            input_progress.input_watermark(),
            input_progress.snapshot(),
            inputs.progress.output_budget(&inputs.outputs),
            Arc::new(inputs.progress.clone()),
        )
        .with_task_id(inputs.context.task_id());
        inputs.operator.prepare_checkpoint_async(&context).await?;
        capture_prepared_asof(
            &mut inputs.operator,
            epoch,
            inputs.context.job(),
            inputs.context.task_id(),
        )
        .await
    }
}

fn encode_operator_snapshot(
    inputs: &OperatorTaskInputs,
    input_progress: &OperatorInputProgress,
    snapshot: crate::OperatorStateSnapshot,
    capture_credit: Option<&OperatorCheckpointCredit>,
) -> Result<crate::OperatorStateSnapshot> {
    if let Some(credit) = capture_credit {
        join_checkpoint_credit::admit_envelope(
            credit,
            &inputs.node_id,
            &snapshot,
            &input_progress.ordinal_by_ingress,
        )?;
    }
    let mut snapshot = inputs
        .checkpoint_capability
        .encode_snapshot(&inputs.node_id, snapshot)?;
    if inputs.operator.requires_output_frontier_state() {
        let value = input_progress
            .output_frontier
            .map_or(serde_json::Value::Null, |frontier| {
                serde_json::Value::from(frontier.as_micros())
            });
        if snapshot
            .inline_metadata
            .insert(
                crate::pipeline::OUTPUT_FRONTIER_METADATA_KEY_V1.into(),
                value,
            )
            .is_some()
        {
            return Err(CalcFlowError::CheckpointMismatch {
                message: format!(
                    "operator {:?} used the reserved output-frontier metadata key",
                    inputs.node_id
                ),
            });
        }
    }
    Ok(snapshot)
}

async fn send_operator_checkpoint_ack(
    inputs: &OperatorTaskInputs,
    ack: OperatorCheckpointAck,
) -> Result<()> {
    let acks = inputs
        .checkpoint
        .as_ref()
        .expect("checkpoint ack requires its task port")
        .acks
        .clone();
    tokio::select! {
        biased;
        () = inputs.context.job().cancellation().cancelled() => {
            return Err(CalcFlowError::Cancelled {
                run_id: inputs.context.job().job_id().to_string(),
            });
        }
        result = acks.send(ack) => result.map_err(|_| {
            CalcFlowError::Internal {
                message: format!(
                    "operator {:?} checkpoint ack channel closed",
                    inputs.node_id
                ),
            }
        })?,
    }
    #[cfg(test)]
    if let CompiledStreamOperator::Sql(operator) = &inputs.operator {
        operator.checkpoint_acknowledged_for_test();
    }
    Ok(())
}

fn operator_barrier_mismatch(
    node_id: &str,
    ingress_name: &str,
    epoch: Epoch,
    message: &str,
) -> CalcFlowError {
    CalcFlowError::CheckpointMismatch {
        message: format!(
            "operator {node_id:?} ingress {ingress_name:?} barrier epoch {} {message}",
            epoch.as_u64()
        ),
    }
}

fn take_data_ingress(
    inputs: &mut OperatorTaskInputs,
    ingress_name: &str,
) -> (usize, Option<crate::operator::ingress::Preparation>) {
    match inputs.ingresses.get_mut(ingress_name) {
        Some(ingress) => (
            ingress.sync_ingress_index,
            ingress
                .admission
                .as_mut()
                .and_then(ingress_admission::Receiver::take_preparation),
        ),
        None => (0, None),
    }
}

fn complete_data_dispatch(
    inputs: &OperatorTaskInputs,
    callback: Option<RollingCallbackGuard>,
    result: Result<()>,
    processing_timer: &super::metrics::MetricsTimer,
) -> Result<()> {
    if let Some(callback) = callback {
        callback.complete(&result);
    }
    inputs
        .progress
        .observe_datafusion_runtime(inputs.operator.datafusion_runtime_initialized());
    result?;
    #[cfg(feature = "benchmark-internals")]
    if matches!(inputs.operator, CompiledStreamOperator::StreamAsofJoin(_)) {
        inputs
            .context
            .job()
            .dispatch_trace()
            .callback(&inputs.node_id, "data")?;
    }
    inputs
        .metrics
        .record_data_completion(processing_timer, &inputs.progress.snapshot())
}

async fn dispatch_data(
    inputs: &mut OperatorTaskInputs,
    ingress_name: &str,
    message: StreamMessage,
    input_watermark: Option<EventTime>,
    ingress_progress: &IngressProgressSnapshot,
) -> Result<()> {
    let (ingress_index, preparation) = take_data_ingress(inputs, ingress_name);
    let cost = EnvelopeCost::of_message(&message)?;
    let batch = message
        .into_data()
        .expect("data kind always carries a batch");
    inputs.metrics.record_input(cost)?;
    inputs.progress.record_input()?;
    let processing_timer = inputs.metrics.timer();
    let callback = inputs
        .progress
        .begin_rolling(RollingCallback::Data, inputs.context.job().cancellation());
    if let Some(callback) = &callback {
        callback
            .recorder()
            .add(RollingWork::InputRows, batch.num_rows());
    }
    let result = if sync_adapter::is_sync(&inputs.operator) {
        let rolling = callback
            .as_ref()
            .map(|callback| callback.recorder().clone());
        sync_adapter::data(inputs, ingress_index, batch, input_watermark, rolling).await
    } else {
        dispatch_async_data(
            inputs,
            ingress_name,
            batch,
            input_watermark,
            ingress_progress,
            preparation.as_ref(),
            callback.as_ref(),
        )
        .await
    };
    complete_data_dispatch(inputs, callback, result, &processing_timer)
}

async fn dispatch_async_data(
    inputs: &mut OperatorTaskInputs,
    ingress_name: &str,
    batch: Batch,
    input_watermark: Option<EventTime>,
    ingress_progress: &IngressProgressSnapshot,
    preparation: Option<&crate::operator::ingress::Preparation>,
    callback: Option<&RollingCallbackGuard>,
) -> Result<()> {
    let output_budget = inputs.progress.output_budget(&inputs.outputs);
    let late_metrics: Arc<dyn LateMetricSink> = Arc::new(inputs.progress.clone());
    let context = StreamOperatorContext::for_task(
        inputs.context.job(),
        &inputs.node_id,
        input_watermark,
        ingress_progress.clone(),
        output_budget,
        late_metrics,
    )
    .with_task_id(inputs.context.task_id());
    let context = attach_rolling_context(context, callback);
    let context = context.with_ingress_preparation(preparation);
    #[cfg(test)]
    let context = attach_entity_context(context, inputs.entity_work.as_ref());
    let mut collector = ChannelStreamCollector::new(
        &inputs.node_id,
        inputs.context.job().job_id(),
        &inputs.output_ports,
        &mut inputs.outputs,
        inputs.context.job().cancellation(),
        &inputs.progress,
        &inputs.metrics,
    )
    .with_rolling_metrics(context.rolling_metrics());
    inputs
        .operator
        .process_data(ingress_name, batch, &context, &mut collector)
        .await
}

async fn dispatch_watermark_handler(
    inputs: &mut OperatorTaskInputs,
    _ingress_name: &str,
    watermark: EventTime,
    input_watermark: Option<EventTime>,
    ingress_progress: IngressProgressSnapshot,
) -> Result<()> {
    let processing_timer = inputs.metrics.timer();
    let output_budget = inputs.progress.output_budget(&inputs.outputs);
    let late_metrics: Arc<dyn LateMetricSink> = Arc::new(inputs.progress.clone());
    let callback = inputs.progress.begin_rolling(
        RollingCallback::Watermark,
        inputs.context.job().cancellation(),
    );
    let context = StreamOperatorContext::for_task(
        inputs.context.job(),
        &inputs.node_id,
        input_watermark,
        ingress_progress,
        output_budget,
        late_metrics,
    )
    .with_task_id(inputs.context.task_id());
    let context = attach_rolling_context(context, callback.as_ref());
    #[cfg(test)]
    let context = attach_entity_context(context, inputs.entity_work.as_ref());
    let mut collector = ChannelStreamCollector::new(
        &inputs.node_id,
        inputs.context.job().job_id(),
        &inputs.output_ports,
        &mut inputs.outputs,
        inputs.context.job().cancellation(),
        &inputs.progress,
        &inputs.metrics,
    )
    .with_rolling_metrics(context.rolling_metrics());
    let result = inputs
        .operator
        .on_watermark(watermark, &context, &mut collector)
        .await;
    if let Some(callback) = callback {
        callback.complete(&result);
    }
    result?;
    #[cfg(feature = "benchmark-internals")]
    if matches!(inputs.operator, CompiledStreamOperator::StreamAsofJoin(_)) {
        inputs
            .context
            .job()
            .dispatch_trace()
            .callback(&inputs.node_id, "watermark")?;
    }
    inputs.metrics.record_watermark(&processing_timer)
}

fn attach_rolling_context<'a>(
    context: StreamOperatorContext<'a>,
    callback: Option<&RollingCallbackGuard>,
) -> StreamOperatorContext<'a> {
    match callback {
        Some(callback) => context.with_rolling_metrics(callback.recorder()),
        None => context,
    }
}

#[cfg(test)]
fn attach_entity_context<'a>(
    context: StreamOperatorContext<'a>,
    task: Option<&'a TaskEntityWorkClient>,
) -> StreamOperatorContext<'a> {
    match task {
        Some(task) => context.with_entity_work_task(task),
        None => context,
    }
}

fn effective_output_budget(outputs: &BTreeMap<String, Vec<OperatorEdgeSender>>) -> EdgeBudget {
    outputs
        .values()
        .flatten()
        .map(OperatorEdgeSender::budget)
        .reduce(|left, right| EdgeBudget {
            max_rows: left.max_rows.min(right.max_rows),
            max_bytes: left.max_bytes.min(right.max_bytes),
        })
        .unwrap_or_default()
}

async fn dispatch_idle(
    inputs: &mut OperatorTaskInputs,
    _ingress_name: &str,
    message: StreamMessage,
) -> Result<()> {
    forward_control(
        &mut inputs.outputs,
        &inputs.late_output_ports,
        message,
        inputs.context.job(),
    )
    .await
}

async fn dispatch_progress_transition(
    inputs: &mut OperatorTaskInputs,
    ingress_name: &str,
    emissions: SmallVec<[ProgressEmissionKind; 2]>,
    mut previous_watermark: Option<EventTime>,
    ingress_progress: IngressProgressSnapshot,
    aggregate_input_frontier: Option<EventTime>,
    output_frontier: &mut Option<EventTime>,
) -> Result<()> {
    if sync_adapter::is_sync(&inputs.operator) {
        return sync_adapter::progress(
            inputs,
            emissions,
            previous_watermark,
            ingress_progress,
            aggregate_input_frontier,
            output_frontier,
        )
        .await;
    }
    let output_budget = inputs.progress.output_budget(&inputs.outputs);
    let late_metrics: Arc<dyn LateMetricSink> = Arc::new(inputs.progress.clone());
    let context = StreamOperatorContext::for_task(
        inputs.context.job(),
        &inputs.node_id,
        previous_watermark,
        ingress_progress.clone(),
        output_budget,
        late_metrics,
    )
    .with_task_id(inputs.context.task_id());
    let mut collector = ChannelStreamCollector::new(
        &inputs.node_id,
        inputs.context.job().job_id(),
        &inputs.output_ports,
        &mut inputs.outputs,
        inputs.context.job().cancellation(),
        &inputs.progress,
        &inputs.metrics,
    );
    let progress_result = inputs
        .operator
        .on_ingress_progress(ingress_name, &context, &mut collector)
        .await;
    inputs
        .progress
        .observe_datafusion_runtime(inputs.operator.datafusion_runtime_initialized());
    progress_result?;
    #[cfg(feature = "benchmark-internals")]
    if matches!(inputs.operator, CompiledStreamOperator::StreamAsofJoin(_)) {
        inputs
            .context
            .job()
            .dispatch_trace()
            .callback(&inputs.node_id, "ingress_progress")?;
    }
    let emit_idle = apply_progress_emissions(
        inputs,
        ingress_name,
        emissions,
        &mut previous_watermark,
        &ingress_progress,
    )
    .await?;
    forward_join_output_frontier(
        inputs,
        aggregate_input_frontier,
        &ingress_progress,
        output_frontier,
    )
    .await?;
    if emit_idle && !inputs.operator.suppresses_output_idle() {
        dispatch_idle(inputs, ingress_name, StreamMessage::idle()).await?;
    }
    Ok(())
}

/// Applies watermark/idle emissions in order; returns whether an idle forward remains.
async fn apply_progress_emissions(
    inputs: &mut OperatorTaskInputs,
    ingress_name: &str,
    emissions: SmallVec<[ProgressEmissionKind; 2]>,
    previous_watermark: &mut Option<EventTime>,
    ingress_progress: &IngressProgressSnapshot,
) -> Result<bool> {
    let mut emit_idle = false;
    for emission in emissions {
        match emission {
            ProgressEmissionKind::Watermark(watermark) => {
                dispatch_watermark_handler(
                    inputs,
                    ingress_name,
                    watermark,
                    *previous_watermark,
                    ingress_progress.clone(),
                )
                .await?;
                *previous_watermark = Some(watermark);
            }
            ProgressEmissionKind::Idle => {
                emit_idle = true;
            }
            ProgressEmissionKind::EndOfInput => {}
        }
    }
    Ok(emit_idle)
}

/// Forwards the operator's output-frontier candidate when it strictly advances.
async fn forward_join_output_frontier(
    inputs: &mut OperatorTaskInputs,
    aggregate_input_frontier: Option<EventTime>,
    ingress_progress: &IngressProgressSnapshot,
    output_frontier: &mut Option<EventTime>,
) -> Result<()> {
    let has_non_late_output = inputs
        .output_ports
        .keys()
        .any(|port| !inputs.late_output_ports.contains(port));
    if let Some(candidate) = control::advancing_output_frontier(
        &inputs.operator,
        has_non_late_output,
        aggregate_input_frontier,
        ingress_progress,
        *output_frontier,
    )? {
        forward_control(
            &mut inputs.outputs,
            &inputs.late_output_ports,
            StreamMessage::watermark(candidate),
            inputs.context.job(),
        )
        .await?;
        *output_frontier = Some(candidate);
    }
    Ok(())
}

fn ingress_progress(activity: IngressActivity) -> IngressProgress {
    match activity {
        IngressActivity::Active { watermark } => {
            IngressProgress::new(IngressState::Active, watermark)
        }
        IngressActivity::Idle { watermark } => IngressProgress::new(IngressState::Idle, watermark),
        IngressActivity::Ended { final_watermark } => {
            IngressProgress::new(IngressState::Ended, final_watermark)
        }
    }
}

/// Builds the initial progress snapshot from registered or restored activity.
fn build_ingress_snapshot(
    ordinal_by_ingress: &BTreeMap<String, BindingOrdinal>,
    aggregate: &MultiInputProgress,
) -> Result<IngressProgressSnapshot> {
    ordinal_by_ingress
        .iter()
        .map(|(ingress, ordinal)| {
            let activity = aggregate
                .activity(*ordinal)
                .ok_or_else(|| CalcFlowError::Internal {
                    message: format!("operator ingress {ingress:?} is missing aggregate progress"),
                })?;
            Ok((ingress.clone(), ingress_progress(activity)))
        })
        .collect::<Result<BTreeMap<_, _>>>()
        .map(IngressProgressSnapshot::new)
}

struct OperatorInputProgress {
    ordinal_by_ingress: BTreeMap<String, BindingOrdinal>,
    aggregate: MultiInputProgress,
    output_frontier: Option<EventTime>,
    cached_snapshot: IngressProgressSnapshot,
}

impl OperatorInputProgress {
    fn new<'a>(ingresses: impl IntoIterator<Item = &'a String>) -> Self {
        let ordinal_by_ingress = ingresses
            .into_iter()
            .enumerate()
            .map(|(index, ingress)| {
                (
                    ingress.clone(),
                    BindingOrdinal::new(
                        u64::try_from(index).expect("ingress count fits the binding ordinal"),
                    ),
                )
            })
            .collect::<BTreeMap<_, _>>();
        let aggregate = MultiInputProgress::new(ordinal_by_ingress.values().copied());
        Self {
            // Registration covers every ordinal, so the initial snapshot
            // always builds.
            cached_snapshot: build_ingress_snapshot(&ordinal_by_ingress, &aggregate)
                .expect("registered ingresses always snapshot"),
            aggregate,
            ordinal_by_ingress,
            output_frontier: None,
        }
    }

    fn restore<'a>(
        ingresses: impl IntoIterator<Item = &'a String>,
        persisted: &BTreeMap<String, OperatorIngressManifestEntry>,
        output_frontier: Option<EventTime>,
    ) -> Result<Self> {
        let ordinal_by_ingress = ingresses
            .into_iter()
            .enumerate()
            .map(|(index, ingress)| {
                (
                    ingress.clone(),
                    BindingOrdinal::new(
                        u64::try_from(index).expect("ingress count fits the binding ordinal"),
                    ),
                )
            })
            .collect::<BTreeMap<_, _>>();
        if ordinal_by_ingress.keys().ne(persisted.keys()) {
            return Err(CalcFlowError::CheckpointMismatch {
                message: "operator restore ingress set does not match runtime ingresses".into(),
            });
        }
        let activities = ordinal_by_ingress.iter().map(|(ingress, ordinal)| {
            let entry = &persisted[ingress];
            let activity = match entry.state {
                ManifestIngressState::Active => IngressActivity::Active {
                    watermark: entry.watermark,
                },
                ManifestIngressState::Idle => IngressActivity::Idle {
                    watermark: entry.watermark,
                },
                ManifestIngressState::Ended => IngressActivity::Ended {
                    final_watermark: entry.watermark,
                },
            };
            (*ordinal, activity)
        });
        let aggregate = MultiInputProgress::restore(activities);
        Ok(Self {
            cached_snapshot: build_ingress_snapshot(&ordinal_by_ingress, &aggregate)?,
            aggregate,
            ordinal_by_ingress,
            output_frontier,
        })
    }

    fn evaluate(
        &mut self,
        ingress: &str,
        input: AggregateInput,
    ) -> Result<SmallVec<[ProgressEmissionKind; 2]>> {
        let ordinal =
            *self
                .ordinal_by_ingress
                .get(ingress)
                .ok_or_else(|| CalcFlowError::Internal {
                    message: format!("unknown operator ingress {ingress:?}"),
                })?;
        let activity_before = self.aggregate.activity(ordinal);
        let emissions = self
            .aggregate
            .evaluate(ordinal, input)
            .map(|emissions| {
                emissions
                    .into_iter()
                    .map(|emission| emission.kind)
                    .collect::<SmallVec<[ProgressEmissionKind; 2]>>()
            })
            .map_err(super::progress::types::ProgressFailure::into_existing_error)?;
        let activity = self
            .aggregate
            .activity(ordinal)
            .expect("evaluated ingress is registered");
        if Some(activity) != activity_before {
            self.cached_snapshot
                .update(ingress, ingress_progress(activity));
        }
        Ok(emissions)
    }

    const fn input_watermark(&self) -> Option<EventTime> {
        self.aggregate.last_emitted_watermark()
    }

    fn snapshot(&self) -> IngressProgressSnapshot {
        self.cached_snapshot.clone()
    }

    fn manifest_entries(&self) -> Result<BTreeMap<String, OperatorIngressManifestEntry>> {
        self.ordinal_by_ingress
            .iter()
            .map(|(ingress, ordinal)| {
                let activity =
                    self.aggregate
                        .activity(*ordinal)
                        .ok_or_else(|| CalcFlowError::Internal {
                            message: format!(
                                "operator ingress {ingress:?} is missing aggregate progress"
                            ),
                        })?;
                let (state, watermark) = match activity {
                    IngressActivity::Active { watermark } => {
                        (ManifestIngressState::Active, watermark)
                    }
                    IngressActivity::Idle { watermark } => (ManifestIngressState::Idle, watermark),
                    IngressActivity::Ended { final_watermark } => {
                        (ManifestIngressState::Ended, final_watermark)
                    }
                };
                Ok((
                    ingress.clone(),
                    OperatorIngressManifestEntry { state, watermark },
                ))
            })
            .collect()
    }
}

fn unsupported_control(
    inputs: &OperatorTaskInputs,
    ingress_name: &str,
    kind: &str,
    message: &str,
) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: format!(
            "runtime.nodes.{}.ingress.{ingress_name}.{kind}",
            inputs.node_id
        ),
        message: message.into(),
    }
}

async fn forward_control(
    outputs: &mut BTreeMap<String, Vec<OperatorEdgeSender>>,
    late_output_ports: &BTreeSet<String>,
    message: StreamMessage,
    context: &super::StreamJobContext,
) -> Result<()> {
    let cost = EnvelopeCost::of_message(&message)?;
    let cancellation = context.cancellation();
    let job_id = context.job_id();
    for (port, senders) in outputs {
        if !control::forwards_control(late_output_ports.contains(port), &message) {
            continue;
        }
        send_emission_with_cost(senders, message.clone(), cost, cancellation, job_id, None).await?;
    }
    Ok(())
}

pub(crate) struct ChannelStreamCollector<'a> {
    node_id: &'a str,
    job_id: u64,
    output_ports: &'a BTreeMap<String, Port>,
    outputs: &'a mut BTreeMap<String, Vec<OperatorEdgeSender>>,
    cancellation: &'a CancellationToken,
    progress: &'a OperatorProgress,
    metrics: &'a OperatorMetricsHandle,
    rolling_metrics: Option<RollingMetricsRecorder>,
}

impl<'a> ChannelStreamCollector<'a> {
    fn new(
        node_id: &'a str,
        job_id: u64,
        output_ports: &'a BTreeMap<String, Port>,
        outputs: &'a mut BTreeMap<String, Vec<OperatorEdgeSender>>,
        cancellation: &'a CancellationToken,
        progress: &'a OperatorProgress,
        metrics: &'a OperatorMetricsHandle,
    ) -> Self {
        Self {
            node_id,
            job_id,
            output_ports,
            outputs,
            cancellation,
            progress,
            metrics,
            rolling_metrics: None,
        }
    }

    fn with_rolling_metrics(mut self, observation: Option<&RollingMetricsRecorder>) -> Self {
        self.rolling_metrics = observation.cloned();
        self
    }
}

#[async_trait]
impl StreamCollector for ChannelStreamCollector<'_> {
    async fn emit(&mut self, port: &str, batch: Batch) -> Result<()> {
        let validation = self
            .rolling_metrics
            .as_ref()
            .map(|recorder| recorder.stage(RollingStage::BudgetPreparation));
        let message = validate_emission(self.node_id, self.output_ports, port, batch)?;
        let cost = EnvelopeCost::of_message(&message)?;
        let senders = self
            .outputs
            .get_mut(port)
            .ok_or_else(|| runtime_routes_error(self.node_id, port))?;
        validate_senders(senders, &cost, self.node_id, port)?;
        drop(validation);
        send_emission_with_cost(
            senders,
            message,
            cost,
            self.cancellation,
            self.job_id,
            self.rolling_metrics.as_ref(),
        )
        .await?;
        self.metrics.record_output(cost)?;
        self.progress.record_output()
    }
}

fn validate_emission(
    node_id: &str,
    output_ports: &BTreeMap<String, Port>,
    port: &str,
    batch: Batch,
) -> Result<StreamMessage> {
    let declared = output_ports
        .get(port)
        .ok_or_else(|| CalcFlowError::Compile {
            message: format!("node.{node_id}.outputs.{port} is unknown"),
        })?;
    declared.validate(&batch, &format!("node.{node_id}.outputs.{port}"))?;
    Ok(StreamMessage::data(batch))
}

fn validate_senders(
    senders: &[OperatorEdgeSender],
    cost: &EnvelopeCost,
    node_id: &str,
    port: &str,
) -> Result<()> {
    if senders.is_empty() {
        return Err(runtime_routes_error(node_id, port));
    }
    for sender in senders {
        sender.validate_cost(cost)?;
    }
    Ok(())
}

#[cfg(test)]
async fn send_emission(
    senders: &mut [OperatorEdgeSender],
    message: StreamMessage,
    cancellation: &CancellationToken,
    job_id: u64,
    observation: Option<&RollingMetricsRecorder>,
) -> Result<()> {
    let cost = EnvelopeCost::of_message(&message)?;
    send_emission_with_cost(senders, message, cost, cancellation, job_id, observation).await
}

async fn send_emission_with_cost(
    senders: &mut [OperatorEdgeSender],
    message: StreamMessage,
    cost: EnvelopeCost,
    cancellation: &CancellationToken,
    job_id: u64,
    observation: Option<&RollingMetricsRecorder>,
) -> Result<()> {
    let Some((last, rest)) = senders.split_last_mut() else {
        return Ok(());
    };
    for sender in rest {
        send_observed_edge(
            sender,
            message.clone(),
            cost,
            cancellation,
            job_id,
            observation,
        )
        .await?;
    }
    send_observed_edge(last, message, cost, cancellation, job_id, observation).await
}

async fn send_observed_edge(
    sender: &mut OperatorEdgeSender,
    message: StreamMessage,
    cost: EnvelopeCost,
    cancellation: &CancellationToken,
    job_id: u64,
    observation: Option<&RollingMetricsRecorder>,
) -> Result<()> {
    if cancellation.is_cancelled() {
        return Err(CalcFlowError::Cancelled {
            run_id: job_id.to_string(),
        });
    }
    let message = match sender.try_send_with_cost(message, cost)? {
        TrySendOutcome::Sent => return Ok(()),
        TrySendOutcome::Full(message) => message,
    };
    tokio::select! {
        biased;
        () = cancellation.cancelled() => Err(CalcFlowError::Cancelled {
            run_id: job_id.to_string(),
        }),
        result = sender.send_observed_with_cost(message, cost, observation) => result,
    }
}

fn runtime_routes_error(node_id: &str, port: &str) -> CalcFlowError {
    CalcFlowError::Internal {
        message: format!("node {node_id:?} output {port:?} has no runtime routes"),
    }
}

#[cfg(test)]
pub(super) mod tests {
    mod asof_tests;
    #[cfg(feature = "benchmark-internals")]
    mod dispatch_trace_tests;
    mod ended_checkpoint_tests;
    mod error_propagation_tests;
    mod ingress_admission_tests;
    mod join_checkpoint_owner_tests;
    mod segment_publication_tests;

    use std::{
        any::Any,
        collections::BTreeMap,
        sync::{
            Arc,
            atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        },
        task::Poll,
        time::Duration,
    };

    use async_trait::async_trait;
    use datafusion::arrow::{array::Int64Array, record_batch::RecordBatch};
    use parking_lot::Mutex;
    use tokio::sync::{mpsc, watch};

    use super::{
        OperatorCheckpointAck, OperatorCheckpointPort, OperatorEntryAck, OperatorIngress,
        OperatorProgress, OperatorRestoreState, OperatorTaskInputs, run_operator_task,
        send_emission, spawn_operator_task,
    };
    use crate::{
        Batch, BatchKind, BatchMetadata, CalcFlowError, CancellationToken, EdgeBudget, EventTime,
        IngressProgressSnapshot, JsonMap, ManifestIngressState, OperatorMetadata, Port, Result,
        StreamCollector, StreamJobContext, StreamMessage, StreamMessageKind, StreamOperator,
        StreamOperatorContext,
        pipeline::{CompiledStreamOperator, OperatorCheckpointCapability},
        runtime::streaming::supervisor::{TaskId, TaskSupervisor},
    };

    fn job_morsels() -> crate::runtime::streaming::morsel_pool::JobMorselOwner {
        crate::runtime::streaming::morsel_pool::JobMorselOwner::new(
            7,
            2,
            Arc::new(AtomicU64::new(0)),
        )
    }

    fn batch(source: &str, sequence: u64) -> Batch {
        let record = RecordBatch::try_from_iter(vec![(
            "value",
            Arc::new(Int64Array::from(vec![i64::try_from(sequence).unwrap()])) as _,
        )])
        .unwrap();
        Batch::table(
            vec![record],
            BatchMetadata::new(source, sequence, BTreeMap::new()).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn test_watermark_updates_only_the_changed_ingress_snapshot() {
        use super::{AggregateInput, IngressProgress, IngressState, OperatorInputProgress};

        let names = (0..64).map(|n| format!("port-{n}")).collect::<Vec<_>>();
        let mut progress = OperatorInputProgress::new(&names);
        let at = EventTime::from_micros(1);
        // The other live inputs are unprimed, so no aggregate watermark is emitted.
        let allocated = allocation_counter::measure(|| {
            assert!(
                progress
                    .evaluate(&names[31], AggregateInput::Watermark(at))
                    .unwrap()
                    .is_empty()
            );
        });
        let retained = progress.snapshot();
        let active = IngressProgress::new(IngressState::Active, Some(at));
        assert_eq!(retained.get(&names[31]), Some(active));
        assert_eq!(
            retained.get(&names[32]),
            Some(IngressProgress::new(IngressState::Active, None))
        );
        progress.evaluate(&names[31], AggregateInput::Idle).unwrap();
        assert_eq!(retained.get(&names[31]), Some(active));
        assert_eq!(
            progress.snapshot().get(&names[31]),
            Some(IngressProgress::new(IngressState::Idle, Some(at)))
        );
        assert_eq!(
            allocated.count_total, 0,
            "unique snapshot allocated {allocated:?}"
        );
    }

    #[test]
    fn test_late_progress_prepare_is_invisible_checked_and_preserves_other_progress() {
        use crate::operator::{LateMetricDelta, LateMetricSink};
        let progress = Arc::new(OperatorProgress::default());
        let delta = LateMetricDelta {
            late_rows: 2,
            affected_batches: 1,
            max_lateness_micros: Some(7),
            ..Default::default()
        };
        let prepared = Arc::clone(&progress).prepare(delta).unwrap();
        assert_eq!(progress.snapshot().late_rows, 0);
        drop(prepared);
        assert_eq!(progress.snapshot().late_rows, 0);
        let prepared = Arc::clone(&progress).prepare(delta).unwrap();
        progress.record_output().unwrap();
        prepared.commit();
        assert_eq!(progress.snapshot().fully_fanned_out_batches, 1);
        assert_eq!(progress.snapshot().late_rows, 2);
        assert_eq!(progress.snapshot().max_lateness_micros, Some(7));
        let before = progress.snapshot();
        assert!(
            Arc::clone(&progress)
                .prepare(LateMetricDelta {
                    late_rows: u64::MAX,
                    ..Default::default()
                })
                .is_err()
        );
        assert_eq!(progress.snapshot(), before);
    }

    #[tokio::test]
    async fn watermark_processing_is_measured_without_a_data_message() {
        struct StepClock(AtomicUsize);
        impl crate::runtime::streaming::metrics::MetricsClock for StepClock {
            fn now(&self) -> Duration {
                Duration::from_nanos(u64::try_from(self.0.fetch_add(17, Ordering::SeqCst)).unwrap())
            }
        }
        let metrics = super::MetricsRecorder::with_clock(
            [],
            [],
            ["node".into()],
            [],
            Arc::new(StepClock(AtomicUsize::new(0))),
        );
        let watermarks = Arc::new(AtomicUsize::new(0));
        let operator = ProbeOperator {
            input_ports: vec![],
            output_ports: vec![],
            behavior: Behavior::Forward,
            watermarks: Arc::clone(&watermarks),
            ends: Arc::new(AtomicUsize::new(0)),
            observed: Arc::new(Mutex::new(Vec::new())),
        };
        let job = StreamJobContext::new(
            7,
            "fingerprint",
            JsonMap::new(),
            None,
            CancellationToken::new(),
        );
        let (_entry, entry_gate) = watch::channel(true);
        let (_data, data_gate) = watch::channel(true);
        let (entry_ack, _ack) = mpsc::unbounded_channel();
        let mut inputs = OperatorTaskInputs {
            late_output_ports: std::collections::BTreeSet::new(),
            entity_work: None,
            sql_recovery: None,
            node_id: "node".into(),
            operator: CompiledStreamOperator::External(Box::new(operator)),
            checkpoint_capability: OperatorCheckpointCapability::Stateless,
            ingresses: BTreeMap::new(),
            outputs: BTreeMap::new(),
            output_ports: BTreeMap::new(),
            context: job.for_node("node").unwrap(),
            progress: OperatorProgress::default(),
            metrics: metrics.operator("node").unwrap(),
            entry_gate,
            entry_ack,
            data_gate,
            launch_cancel: CancellationToken::new(),
            checkpoint: None,
            restore: None,
        };
        super::dispatch_watermark_handler(
            &mut inputs,
            "input",
            EventTime::from_micros(1),
            None,
            IngressProgressSnapshot::default(),
        )
        .await
        .unwrap();
        assert_eq!(watermarks.load(Ordering::SeqCst), 1);
        assert_eq!(
            metrics.snapshot().nodes["node"].processing_duration,
            Duration::from_nanos(17)
        );
        assert_eq!(
            metrics.snapshot().nodes["node"].watermark_processing_duration,
            Duration::from_nanos(17)
        );
    }

    #[test]
    fn window_metrics_accumulate_across_contexts_and_mirror_to_runtime_metrics() {
        let job = StreamJobContext::new(
            7,
            "fingerprint",
            JsonMap::new(),
            None,
            CancellationToken::new(),
        );
        let progress = OperatorProgress::default();
        let first = StreamOperatorContext::for_task(
            &job,
            "window",
            None,
            IngressProgressSnapshot::default(),
            EdgeBudget::default(),
            Arc::new(progress.clone()),
        );
        first
            .record_late_rows(2, Some(Duration::from_micros(5)))
            .unwrap();
        let second = StreamOperatorContext::for_task(
            &job,
            "window",
            Some(EventTime::from_micros(10)),
            IngressProgressSnapshot::default(),
            EdgeBudget::default(),
            Arc::new(progress.clone()),
        );
        second.record_window_metrics(3, Some(7), 4).unwrap();

        let snapshot = progress.snapshot();
        assert_eq!(snapshot.late_rows, 5);
        assert_eq!(snapshot.affected_batches, 2);
        assert_eq!(snapshot.max_lateness_micros, Some(7));
        assert_eq!(snapshot.null_event_time_rows, 4);
        assert_eq!(snapshot.null_event_time_batches, 1);

        let metrics =
            crate::runtime::streaming::metrics::MetricsRecorder::new([], [], ["window".into()], []);
        metrics
            .operator("window")
            .unwrap()
            .observe_window(&snapshot);
        let node = &metrics.snapshot().nodes["window"];
        assert_eq!(node.late_rows, 5);
        assert_eq!(node.affected_batches, 2);
        assert_eq!(node.max_lateness_micros, Some(7));
        assert_eq!(node.null_event_time_rows, 4);
        assert_eq!(node.null_event_time_batches, 1);
    }

    #[derive(Clone, Copy)]
    enum Behavior {
        Forward,
        Stateful,
        StatefulMany,
        PrepareError,
        PreparePending,
        BadPort,
        BadKind,
        EmitThenError,
        WatermarkError,
    }

    struct ProbeOperator {
        input_ports: Vec<Port>,
        output_ports: Vec<Port>,
        behavior: Behavior,
        watermarks: Arc<AtomicUsize>,
        ends: Arc<AtomicUsize>,
        observed: Arc<Mutex<Vec<(String, String, u64)>>>,
    }

    impl OperatorMetadata for ProbeOperator {
        fn name(&self) -> &'static str {
            "probe"
        }
        fn input_ports(&self) -> &[Port] {
            &self.input_ports
        }
        fn output_ports(&self) -> &[Port] {
            &self.output_ports
        }
        fn configuration(&self) -> JsonMap {
            JsonMap::new()
        }
    }

    #[async_trait]
    impl StreamOperator for ProbeOperator {
        async fn process_data(
            &mut self,
            ingress: &str,
            batch: Batch,
            _context: &StreamOperatorContext<'_>,
            output: &mut dyn StreamCollector,
        ) -> Result<()> {
            self.observed.lock().push((
                ingress.into(),
                batch.metadata().source().into(),
                batch.metadata().sequence(),
            ));
            let port = if matches!(self.behavior, Behavior::BadPort) {
                "missing"
            } else {
                "output"
            };
            let emitted = if matches!(self.behavior, Behavior::BadKind) {
                Batch::external(Arc::new(TestPayload), batch.metadata().clone()).unwrap()
            } else {
                batch
            };
            output.emit(port, emitted).await?;
            if matches!(self.behavior, Behavior::EmitThenError) {
                return Err(CalcFlowError::Operator {
                    node_id: "probe".into(),
                    message: "after emit".into(),
                });
            }
            Ok(())
        }

        async fn on_watermark(
            &mut self,
            _watermark: EventTime,
            _context: &StreamOperatorContext<'_>,
            _output: &mut dyn StreamCollector,
        ) -> Result<()> {
            self.watermarks.fetch_add(1, Ordering::SeqCst);
            if matches!(self.behavior, Behavior::WatermarkError) {
                Err(CalcFlowError::Operator {
                    node_id: "probe".into(),
                    message: "watermark".into(),
                })
            } else {
                Ok(())
            }
        }

        async fn on_end(
            &mut self,
            _context: &StreamOperatorContext<'_>,
            _output: &mut dyn StreamCollector,
        ) -> Result<()> {
            self.ends.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        async fn prepare_checkpoint_async(
            &mut self,
            context: &StreamOperatorContext<'_>,
        ) -> Result<()> {
            context.check_cancelled()?;
            if matches!(self.behavior, Behavior::PreparePending) {
                self.observed
                    .lock()
                    .push(("preparing".into(), String::new(), 0));
                return std::future::pending().await;
            }
            if matches!(self.behavior, Behavior::PrepareError) {
                return Err(CalcFlowError::Internal {
                    message: "checkpoint preparation failed".into(),
                });
            }
            if matches!(self.behavior, Behavior::Stateful | Behavior::StatefulMany) {
                self.observed
                    .lock()
                    .push(("checkpoint-prepared".into(), String::new(), 0));
            }
            Ok(())
        }

        fn checkpoint(&mut self, _epoch: crate::Epoch) -> Result<crate::OperatorStateSnapshot> {
            if matches!(self.behavior, Behavior::Stateful | Behavior::StatefulMany) {
                if !self
                    .observed
                    .lock()
                    .iter()
                    .any(|(event, _, _)| event == "checkpoint-prepared")
                {
                    return Err(CalcFlowError::Internal {
                        message: "checkpoint capture ran before async preparation".into(),
                    });
                }
                Ok(crate::OperatorStateSnapshot {
                    inline_metadata: BTreeMap::from([("layout".into(), serde_json::json!(1))]),
                    segments: if matches!(self.behavior, Behavior::StatefulMany) {
                        BTreeMap::from([
                            (
                                "delta-0001".into(),
                                crate::StateSegment::new(b"first".to_vec()),
                            ),
                            (
                                "delta-0002".into(),
                                crate::StateSegment::new(b"second".to_vec()),
                            ),
                        ])
                    } else {
                        BTreeMap::from([(
                            "delta-0001".into(),
                            crate::StateSegment::new(b"state".to_vec()),
                        )])
                    },
                })
            } else {
                Ok(crate::OperatorStateSnapshot::default())
            }
        }
    }

    struct RestoreProbeOperator {
        input_ports: Vec<Port>,
        output_ports: Vec<Port>,
        restored: Arc<AtomicBool>,
        observed_watermark: Arc<Mutex<Option<EventTime>>>,
    }

    impl OperatorMetadata for RestoreProbeOperator {
        fn name(&self) -> &'static str {
            "restore-probe"
        }

        fn input_ports(&self) -> &[Port] {
            &self.input_ports
        }

        fn output_ports(&self) -> &[Port] {
            &self.output_ports
        }

        fn configuration(&self) -> JsonMap {
            JsonMap::new()
        }
    }

    #[async_trait]
    impl StreamOperator for RestoreProbeOperator {
        async fn process_data(
            &mut self,
            _ingress: &str,
            batch: Batch,
            context: &StreamOperatorContext<'_>,
            output: &mut dyn StreamCollector,
        ) -> Result<()> {
            if !self.restored.load(Ordering::SeqCst) {
                return Err(CalcFlowError::Operator {
                    node_id: "node".into(),
                    message: "data was processed before operator restore".into(),
                });
            }
            *self.observed_watermark.lock() = context.input_watermark();
            output.emit("output", batch).await
        }

        async fn on_watermark(
            &mut self,
            _watermark: EventTime,
            _context: &StreamOperatorContext<'_>,
            _output: &mut dyn StreamCollector,
        ) -> Result<()> {
            Ok(())
        }

        async fn on_end(
            &mut self,
            _context: &StreamOperatorContext<'_>,
            _output: &mut dyn StreamCollector,
        ) -> Result<()> {
            Ok(())
        }

        fn restore(&mut self, snapshot: &crate::OperatorStateSnapshot) -> Result<()> {
            if snapshot.inline_metadata
                != BTreeMap::from([("restored".into(), serde_json::json!(true))])
                || !snapshot.segments.is_empty()
            {
                return Err(CalcFlowError::Format {
                    message: "unexpected restore snapshot".into(),
                });
            }
            self.restored.store(true, Ordering::SeqCst);
            Ok(())
        }
    }

    #[derive(Clone, Copy)]
    enum PendingHandler {
        Data,
        Watermark,
        End,
    }

    #[derive(Clone)]
    enum HandlerResolution {
        Pending,
        ErrorWhen(Arc<AtomicBool>),
        #[cfg(feature = "benchmark-internals")]
        Release(Arc<tokio::sync::Notify>),
    }

    struct PendingHandlerOperator {
        input_ports: Vec<Port>,
        output_ports: Vec<Port>,
        handler: PendingHandler,
        resolution: HandlerResolution,
        entered: Arc<AtomicBool>,
        poll_dropped: Arc<AtomicBool>,
    }

    impl OperatorMetadata for PendingHandlerOperator {
        fn name(&self) -> &'static str {
            "pending-handler"
        }

        fn input_ports(&self) -> &[Port] {
            &self.input_ports
        }

        fn output_ports(&self) -> &[Port] {
            &self.output_ports
        }

        fn configuration(&self) -> JsonMap {
            JsonMap::new()
        }
    }

    struct PollDrop(Arc<AtomicBool>);

    impl Drop for PollDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    impl PendingHandlerOperator {
        async fn remain_pending(&self) -> Result<()> {
            self.entered.store(true, Ordering::SeqCst);
            let _guard = PollDrop(Arc::clone(&self.poll_dropped));
            #[cfg(feature = "benchmark-internals")]
            if let HandlerResolution::Release(release) = &self.resolution {
                release.notified().await;
                return Ok(());
            }
            std::future::poll_fn(|_| match &self.resolution {
                #[cfg(feature = "benchmark-internals")]
                HandlerResolution::Release(_) => unreachable!("handled release"),
                HandlerResolution::Pending => Poll::Pending,
                HandlerResolution::ErrorWhen(ready) if !ready.load(Ordering::SeqCst) => {
                    Poll::Pending
                }
                HandlerResolution::ErrorWhen(_) => Poll::Ready(Err(CalcFlowError::Operator {
                    node_id: "node".into(),
                    message: "handler-ready-error".into(),
                })),
            })
            .await
        }
    }

    #[async_trait]
    impl StreamOperator for PendingHandlerOperator {
        async fn process_data(
            &mut self,
            _ingress: &str,
            _batch: Batch,
            _context: &StreamOperatorContext<'_>,
            _output: &mut dyn StreamCollector,
        ) -> Result<()> {
            if matches!(self.handler, PendingHandler::Data) {
                self.remain_pending().await
            } else {
                Ok(())
            }
        }

        async fn on_watermark(
            &mut self,
            _watermark: EventTime,
            _context: &StreamOperatorContext<'_>,
            _output: &mut dyn StreamCollector,
        ) -> Result<()> {
            if matches!(self.handler, PendingHandler::Watermark) {
                self.remain_pending().await
            } else {
                Ok(())
            }
        }

        async fn on_end(
            &mut self,
            _context: &StreamOperatorContext<'_>,
            _output: &mut dyn StreamCollector,
        ) -> Result<()> {
            if matches!(self.handler, PendingHandler::End) {
                self.remain_pending().await
            } else {
                Ok(())
            }
        }
    }

    type PendingTask = std::pin::Pin<Box<dyn Future<Output = Result<()>> + Send + 'static>>;

    async fn handler_task(
        handler: PendingHandler,
        resolution: HandlerResolution,
        message: StreamMessage,
    ) -> (
        CancellationToken,
        Arc<AtomicBool>,
        Arc<AtomicBool>,
        mpsc::UnboundedReceiver<OperatorEntryAck>,
        PendingTask,
    ) {
        let (cancellation, entered, dropped, ack, task, _) =
            handler_task_with_progress(handler, resolution, message).await;
        (cancellation, entered, dropped, ack, task)
    }

    async fn handler_task_with_progress(
        handler: PendingHandler,
        resolution: HandlerResolution,
        message: StreamMessage,
    ) -> (
        CancellationToken,
        Arc<AtomicBool>,
        Arc<AtomicBool>,
        mpsc::UnboundedReceiver<OperatorEntryAck>,
        PendingTask,
        OperatorProgress,
    ) {
        let cancellation = CancellationToken::new();
        let context =
            StreamJobContext::new(7, "fingerprint", JsonMap::new(), None, cancellation.clone());
        let metrics = super::MetricsRecorder::new(
            [
                (
                    "source->input".into(),
                    EdgeBudget {
                        max_rows: 64,
                        max_bytes: 1 << 20,
                    },
                ),
                (
                    "output->sink".into(),
                    EdgeBudget {
                        max_rows: 64,
                        max_bytes: 1 << 20,
                    },
                ),
            ],
            [],
            ["node".into()],
            [],
        );
        let (mut input_sender, input_receiver) =
            crate::runtime::streaming::channel::edge_channel_with_metrics(
                "source->input",
                EdgeBudget {
                    max_rows: 64,
                    max_bytes: 1 << 20,
                },
                &metrics,
            )
            .unwrap();
        input_sender.send(message).await.unwrap();
        let (output_sender, _output_receiver) =
            crate::runtime::streaming::channel::edge_channel_with_metrics(
                "output->sink",
                EdgeBudget {
                    max_rows: 64,
                    max_bytes: 1 << 20,
                },
                &metrics,
            )
            .unwrap();
        let output_port = Port::new("output", BatchKind::Table, false, None).unwrap();
        let entered = Arc::new(AtomicBool::new(false));
        let poll_dropped = Arc::new(AtomicBool::new(false));
        let operator = PendingHandlerOperator {
            input_ports: vec![Port::new("input", BatchKind::Table, true, None).unwrap()],
            output_ports: vec![output_port.clone()],
            handler,
            resolution,
            entered: Arc::clone(&entered),
            poll_dropped: Arc::clone(&poll_dropped),
        };
        let (_entry, entry_gate) = watch::channel(true);
        let (_data, data_gate) = watch::channel(true);
        let (entry_ack, ack) = mpsc::unbounded_channel();
        let progress = OperatorProgress::with_rolling_metrics();
        let task = Box::pin(run_operator_task(
            OperatorTaskInputs {
                late_output_ports: std::collections::BTreeSet::new(),
                entity_work: None,
                sql_recovery: None,
                node_id: "node".into(),
                operator: CompiledStreamOperator::External(Box::new(operator)),
                checkpoint_capability: OperatorCheckpointCapability::Stateless,
                ingresses: BTreeMap::from([(
                    "input".into(),
                    OperatorIngress::new("input", "source->input".into(), input_receiver),
                )]),
                outputs: BTreeMap::from([("output".into(), vec![output_sender.into()])]),
                output_ports: BTreeMap::from([("output".into(), output_port)]),
                context: context.for_node("node").unwrap(),
                progress: progress.clone(),
                metrics: metrics.operator("node").unwrap(),
                entry_gate,
                entry_ack,
                data_gate,
                launch_cancel: CancellationToken::new(),
                checkpoint: None,
                restore: None,
            },
            TaskId::new(0),
        ));
        (cancellation, entered, poll_dropped, ack, task, progress)
    }

    #[tokio::test]
    async fn rolling_metrics_finalize_cancelled_or_dropped_callbacks_before_task_returns() {
        for (handler, message) in [
            (PendingHandler::Data, StreamMessage::data(batch("S", 0))),
            (
                PendingHandler::Watermark,
                StreamMessage::watermark(EventTime::from_micros(9)),
            ),
            (PendingHandler::End, StreamMessage::end_of_input()),
        ] {
            for cancel in [false, true] {
                let (cancellation, entered, dropped, _ack, mut task, progress) =
                    handler_task_with_progress(
                        handler,
                        HandlerResolution::Pending,
                        message.clone(),
                    )
                    .await;
                assert!(matches!(futures::poll!(task.as_mut()), Poll::Pending));
                assert!(entered.load(Ordering::SeqCst));
                if cancel {
                    cancellation.cancel();
                    assert!(matches!(futures::poll!(task.as_mut()), Poll::Ready(Ok(()))));
                }
                drop(task);
                assert!(dropped.load(Ordering::SeqCst));
                let metrics = progress.rolling_metrics().unwrap();
                let callback = match handler {
                    PendingHandler::Data => metrics.data,
                    PendingHandler::Watermark => metrics.watermark,
                    PendingHandler::End => metrics.end,
                };
                assert_eq!(callback.started, 1);
                assert_eq!(callback.cancelled, u64::from(cancel));
                assert_eq!(callback.interrupted, u64::from(!cancel));
                assert_eq!(callback.succeeded + callback.failed, 0);
            }
        }
    }

    #[tokio::test]
    async fn rolling_metrics_dispatch_attaches_wait_observation_to_cancelled_emission() {
        use crate::operator::rolling_metrics::{RollingMetricsClock, RollingMetricsStore};

        struct StepClock(AtomicUsize);
        impl RollingMetricsClock for StepClock {
            fn now(&self) -> Duration {
                Duration::from_nanos(u64::try_from(self.0.fetch_add(17, Ordering::SeqCst)).unwrap())
            }
        }
        let cancellation = CancellationToken::new();
        let job =
            StreamJobContext::new(7, "fingerprint", JsonMap::new(), None, cancellation.clone());
        let store = RollingMetricsStore::with_clock(Arc::new(StepClock(AtomicUsize::new(0))));
        let progress = OperatorProgress::with_optional_rolling_metrics(Some(store));
        let output_port = Port::new("output", BatchKind::Table, false, None).unwrap();
        let (mut sender, receiver) = crate::edge_channel(
            "output->sink",
            EdgeBudget {
                max_rows: 1,
                max_bytes: 1024,
            },
        )
        .unwrap();
        sender
            .send(StreamMessage::data(batch("S", 0)))
            .await
            .unwrap();
        let operator = ProbeOperator {
            input_ports: vec![Port::new("input", BatchKind::Table, true, None).unwrap()],
            output_ports: vec![output_port.clone()],
            behavior: Behavior::Forward,
            watermarks: Arc::default(),
            ends: Arc::default(),
            observed: Arc::default(),
        };
        let (_entry, entry_gate) = watch::channel(true);
        let (_data, data_gate) = watch::channel(true);
        let (entry_ack, _ack) = mpsc::unbounded_channel();
        let mut inputs = OperatorTaskInputs {
            late_output_ports: std::collections::BTreeSet::new(),
            entity_work: None,
            sql_recovery: None,
            node_id: "node".into(),
            operator: CompiledStreamOperator::External(Box::new(operator)),
            checkpoint_capability: OperatorCheckpointCapability::Stateless,
            ingresses: BTreeMap::new(),
            outputs: BTreeMap::from([("output".into(), vec![sender.into()])]),
            output_ports: BTreeMap::from([("output".into(), output_port)]),
            context: job.for_node("node").unwrap(),
            progress: progress.clone(),
            metrics: super::MetricsRecorder::default().operator("node").unwrap(),
            entry_gate,
            entry_ack,
            data_gate,
            launch_cancel: CancellationToken::new(),
            checkpoint: None,
            restore: None,
        };
        let snapshot = IngressProgressSnapshot::default();
        let mut dispatch = Box::pin(super::dispatch_data(
            &mut inputs,
            "input",
            StreamMessage::data(batch("S", 1)),
            None,
            &snapshot,
        ));
        assert!(futures::poll!(dispatch.as_mut()).is_pending());
        cancellation.cancel();
        let result = dispatch.await;
        assert!(matches!(result, Err(CalcFlowError::Cancelled { .. })));
        let metrics = progress.rolling_metrics().unwrap();
        assert_eq!(metrics.data.started, 1);
        assert_eq!(metrics.data.cancelled, 1);
        assert!(metrics.data.send_wait_duration > Duration::ZERO);
        assert!(metrics.data.budget_preparation_duration > Duration::ZERO);
        assert_eq!(progress.snapshot().fully_fanned_out_batches, 0);
        assert_eq!(receiver.metrics().blocked_duration, Duration::ZERO);
        assert_eq!(receiver.metrics().charged_rows, 1);
    }

    #[tokio::test]
    async fn rolling_metrics_publish_interrupted_callbacks_when_tokio_aborts_task() {
        let (_, entered, dropped, _ack, task, progress) = handler_task_with_progress(
            PendingHandler::Data,
            HandlerResolution::Pending,
            StreamMessage::data(batch("S", 0)),
        )
        .await;
        let task = tokio::spawn(task);
        tokio::time::timeout(Duration::from_secs(1), async {
            while !entered.load(Ordering::SeqCst) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert!(dropped.load(Ordering::SeqCst));
        let metrics = progress.rolling_metrics().unwrap();
        assert_eq!(metrics.data.started, 1);
        assert_eq!(metrics.data.interrupted, 1);
        assert_eq!(metrics.data.cancelled, 0);
        assert_eq!(metrics.data.input_rows, 1);
    }

    #[tokio::test]
    async fn rolling_metrics_do_not_start_when_eof_entry_accounting_fails() {
        let (_, entered, _, _ack, mut task, progress) = handler_task_with_progress(
            PendingHandler::End,
            HandlerResolution::Pending,
            StreamMessage::end_of_input(),
        )
        .await;
        progress.0.lock().on_end_calls = u64::MAX;
        assert!(matches!(futures::poll!(task.as_mut()), Poll::Ready(Err(_))));
        assert!(!entered.load(Ordering::SeqCst));
        assert_eq!(progress.rolling_metrics().unwrap().end.started, 0);
    }

    #[tokio::test]
    async fn rolling_metrics_preserve_selected_error_when_cancellation_is_ready() {
        for (handler, message) in [
            (PendingHandler::Data, StreamMessage::data(batch("S", 0))),
            (
                PendingHandler::Watermark,
                StreamMessage::watermark(EventTime::from_micros(9)),
            ),
            (PendingHandler::End, StreamMessage::end_of_input()),
        ] {
            let ready = Arc::new(AtomicBool::new(false));
            let (cancellation, _, _, _ack, mut task, progress) = handler_task_with_progress(
                handler,
                HandlerResolution::ErrorWhen(ready.clone()),
                message,
            )
            .await;
            assert!(matches!(futures::poll!(task.as_mut()), Poll::Pending));
            ready.store(true, Ordering::SeqCst);
            cancellation.cancel();
            assert!(matches!(
                futures::poll!(task.as_mut()),
                Poll::Ready(Err(CalcFlowError::Operator { .. }))
            ));
            let metrics = progress.rolling_metrics().unwrap();
            let callback = match handler {
                PendingHandler::Data => metrics.data,
                PendingHandler::Watermark => metrics.watermark,
                PendingHandler::End => metrics.end,
            };
            assert_eq!(callback.started, 1);
            assert_eq!(callback.failed, 1);
            assert_eq!(callback.cancelled + callback.interrupted, 0);
        }
    }

    async fn pending_handler_task(
        handler: PendingHandler,
        message: StreamMessage,
    ) -> (
        CancellationToken,
        Arc<AtomicBool>,
        Arc<AtomicBool>,
        mpsc::UnboundedReceiver<OperatorEntryAck>,
        PendingTask,
    ) {
        handler_task(handler, HandlerResolution::Pending, message).await
    }

    struct Harness {
        #[cfg(feature = "benchmark-internals")]
        dispatch_trace: crate::benchmark_internals::DispatchTraceOwner,
        supervisor: TaskSupervisor,
        gather: crate::runtime::streaming::gather_work::JobGatherOwner,
        cancellation: CancellationToken,
        inputs: BTreeMap<String, crate::EdgeSender>,
        outputs: Vec<crate::EdgeReceiver>,
        entry: watch::Sender<bool>,
        data: watch::Sender<bool>,
        ack: mpsc::UnboundedReceiver<OperatorEntryAck>,
        progress: OperatorProgress,
        metrics: super::MetricsRecorder,
    }

    pub(crate) struct BenchmarkAlignmentFixture {
        harness: Harness,
        checkpoint: mpsc::Receiver<OperatorCheckpointAck>,
        batches: [Batch; 3],
    }

    #[derive(Debug, Eq, PartialEq)]
    pub(crate) struct BenchmarkAlignmentReport {
        pub(crate) data_before_barrier: usize,
        pub(crate) state_segments: usize,
        pub(crate) barriers: usize,
    }

    async fn send_benchmark_alignment_inputs(
        harness: &mut Harness,
        batches: [Batch; 3],
        epoch: crate::Epoch,
    ) -> Result<()> {
        let [left_before, right_before, left_after] = batches;
        let left = harness.inputs.get_mut("left").unwrap();
        left.send(StreamMessage::data(left_before)).await?;
        left.send(StreamMessage::barrier(epoch)).await?;
        left.send(StreamMessage::data(left_after)).await?;
        tokio::task::yield_now().await;
        let right = harness.inputs.get_mut("right").unwrap();
        right.send(StreamMessage::data(right_before)).await?;
        right.send(StreamMessage::barrier(epoch)).await
    }

    async fn receive_benchmark_alignment_ack(
        checkpoint: &mut mpsc::Receiver<OperatorCheckpointAck>,
    ) -> Result<OperatorCheckpointAck> {
        checkpoint
            .recv()
            .await
            .ok_or_else(|| CalcFlowError::Internal {
                message: "benchmark alignment omitted its checkpoint ack".into(),
            })
    }

    async fn collect_benchmark_alignment_output(
        output: &mut crate::EdgeReceiver,
        epoch: crate::Epoch,
    ) -> Result<(usize, usize)> {
        let mut data_before_barrier = 0;
        let mut barriers = 0;
        loop {
            let message = output
                .recv()
                .await?
                .ok_or_else(|| CalcFlowError::Internal {
                    message: "benchmark alignment output closed before its barrier".into(),
                })?;
            if message.as_barrier() == Some(epoch) {
                barriers += 1;
                break;
            }
            if message.as_data().is_some() {
                data_before_barrier += 1;
            }
        }
        Ok((data_before_barrier, barriers))
    }

    async fn finish_benchmark_alignment_harness(harness: &mut Harness) -> Result<()> {
        harness.cancellation.cancel();
        let report = harness.supervisor.join_all().await;
        if let Some(failure) = report.errors.first() {
            return Err(CalcFlowError::Internal {
                message: format!("benchmark alignment task failed: {}", failure.error),
            });
        }
        Ok(())
    }

    pub(crate) async fn prepare_benchmark_alignment_fixture(
        operator: Box<dyn StreamOperator>,
        checkpoint_capability: OperatorCheckpointCapability,
        transaction: Option<Arc<crate::state::ManifestTransaction>>,
        batches: [Batch; 3],
    ) -> BenchmarkAlignmentFixture {
        let output_port = operator.output_ports()[0].clone();
        let (checkpoint_tx, checkpoint) = mpsc::channel(1);
        let mut harness = harness_with_operator_capability(
            &["left", "right"],
            1,
            CompiledStreamOperator::External(operator),
            checkpoint_capability,
            output_port,
            Some(OperatorCheckpointPort {
                acks: checkpoint_tx,
                transaction,
                terminal: None,
                alignment_fault: None,
            }),
            None,
        );
        start(&mut harness).await;
        BenchmarkAlignmentFixture {
            harness,
            checkpoint,
            batches,
        }
    }

    impl BenchmarkAlignmentFixture {
        pub(crate) async fn measure(mut self) -> Result<BenchmarkAlignmentReport> {
            let epoch = crate::Epoch::INITIAL;
            send_benchmark_alignment_inputs(&mut self.harness, self.batches, epoch).await?;
            let ack = receive_benchmark_alignment_ack(&mut self.checkpoint).await?;
            let (data_before_barrier, barriers) =
                collect_benchmark_alignment_output(&mut self.harness.outputs[0], epoch).await?;
            finish_benchmark_alignment_harness(&mut self.harness).await?;
            Ok(BenchmarkAlignmentReport {
                data_before_barrier,
                state_segments: ack.snapshot.segments.len(),
                barriers,
            })
        }
    }

    #[derive(Debug)]
    struct TestPayload;

    impl crate::ExternalPayload for TestPayload {
        fn backend(&self) -> &'static str {
            "operator-task-test"
        }
        fn len(&self) -> usize {
            1
        }
        fn estimated_bytes(&self) -> usize {
            1
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    fn harness(input_names: &[&str], branch_count: usize, behavior: Behavior) -> Harness {
        let output_port = Port::new("output", BatchKind::Table, false, None).unwrap();
        let operator = ProbeOperator {
            input_ports: input_names
                .iter()
                .map(|name| Port::new(name, BatchKind::Table, true, None).unwrap())
                .collect(),
            output_ports: vec![output_port.clone()],
            behavior,
            watermarks: Arc::new(AtomicUsize::new(0)),
            ends: Arc::new(AtomicUsize::new(0)),
            observed: Arc::new(Mutex::new(Vec::new())),
        };
        harness_with_operator(
            input_names,
            branch_count,
            CompiledStreamOperator::External(Box::new(operator)),
            output_port,
            None,
            None,
        )
    }

    fn harness_with_operator(
        input_names: &[&str],
        branch_count: usize,
        operator: CompiledStreamOperator,
        output_port: Port,
        checkpoint: Option<OperatorCheckpointPort>,
        restore: Option<OperatorRestoreState>,
    ) -> Harness {
        harness_with_operator_capability(
            input_names,
            branch_count,
            operator,
            OperatorCheckpointCapability::Stateless,
            output_port,
            checkpoint,
            restore,
        )
    }

    fn harness_with_operator_capability(
        input_names: &[&str],
        branch_count: usize,
        operator: CompiledStreamOperator,
        checkpoint_capability: OperatorCheckpointCapability,
        output_port: Port,
        checkpoint: Option<OperatorCheckpointPort>,
        restore: Option<OperatorRestoreState>,
    ) -> Harness {
        let cancellation = CancellationToken::new();
        let context =
            StreamJobContext::new(7, "fingerprint", JsonMap::new(), None, cancellation.clone())
                .with_morsel_owner(job_morsels());
        let edge_ids = input_names
            .iter()
            .map(|name| format!("source->{name}"))
            .chain((0..branch_count).map(|branch| format!("output->{branch}")))
            .collect::<Vec<_>>();
        let metrics = super::MetricsRecorder::new(
            edge_ids.into_iter().map(|edge_id| {
                (
                    edge_id,
                    EdgeBudget {
                        max_rows: 64,
                        max_bytes: 1 << 20,
                    },
                )
            }),
            [],
            ["node".into()],
            [],
        );
        let mut inputs = BTreeMap::new();
        let mut ingresses = BTreeMap::new();
        for name in input_names {
            let edge_id = format!("source->{name}");
            let (sender, receiver) = crate::runtime::streaming::channel::edge_channel_with_metrics(
                edge_id.clone(),
                EdgeBudget {
                    max_rows: 64,
                    max_bytes: 1 << 20,
                },
                &metrics,
            )
            .unwrap();
            inputs.insert((*name).into(), sender);
            ingresses.insert(
                (*name).into(),
                OperatorIngress::new(*name, edge_id, receiver),
            );
        }
        let mut output_senders = Vec::new();
        let mut outputs = Vec::new();
        for branch in 0..branch_count {
            let (sender, receiver) = crate::runtime::streaming::channel::edge_channel_with_metrics(
                format!("output->{branch}"),
                EdgeBudget {
                    max_rows: 64,
                    max_bytes: 1 << 20,
                },
                &metrics,
            )
            .unwrap();
            output_senders.push(sender.into());
            outputs.push(receiver);
        }
        let (entry, entry_rx) = watch::channel(false);
        let (data, data_rx) = watch::channel(false);
        let (ack_tx, ack) = mpsc::unbounded_channel();
        let progress = OperatorProgress::default();
        let mut supervisor = TaskSupervisor::new(cancellation.clone());
        let task_context = context.for_node("node").unwrap();
        spawn_operator_task(
            &mut supervisor,
            OperatorTaskInputs {
                late_output_ports: std::collections::BTreeSet::new(),
                entity_work: None,
                sql_recovery: None,
                node_id: "node".into(),
                operator,
                checkpoint_capability,
                ingresses,
                outputs: BTreeMap::from([("output".into(), output_senders)]),
                output_ports: BTreeMap::from([("output".into(), output_port)]),
                context: task_context,
                progress: progress.clone(),
                metrics: metrics.operator("node").unwrap(),
                entry_gate: entry_rx,
                entry_ack: ack_tx,
                data_gate: data_rx,
                launch_cancel: CancellationToken::new(),
                checkpoint,
                restore,
            },
        );
        Harness {
            #[cfg(feature = "benchmark-internals")]
            dispatch_trace: context.dispatch_trace().clone(),
            supervisor,
            gather: context.gather_owner().clone(),
            cancellation,
            inputs,
            outputs,
            entry,
            data,
            ack,
            progress,
            metrics,
        }
    }

    async fn start(harness: &mut Harness) {
        harness.entry.send(true).unwrap();
        let ack = harness.ack.recv().await.unwrap();
        ack.result.unwrap();
        harness.data.send(true).unwrap();
    }

    #[tokio::test]
    async fn cancellation_interrupts_a_pending_process_data_handler() {
        let (cancellation, entered, poll_dropped, _ack, mut task) =
            pending_handler_task(PendingHandler::Data, StreamMessage::data(batch("S", 0))).await;

        assert!(matches!(futures::poll!(task.as_mut()), Poll::Pending));
        assert!(entered.load(Ordering::SeqCst));

        cancellation.cancel();

        assert!(
            matches!(futures::poll!(task.as_mut()), Poll::Ready(Ok(()))),
            "operator task must stop when cancellation interrupts a pending handler"
        );
        assert!(poll_dropped.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn cancelled_emission_uses_job_id_before_outer_normalization() {
        let cancellation = CancellationToken::new();
        cancellation.cancel();
        let (sender, _receiver) = crate::edge_channel(
            "node.output->sink.output",
            EdgeBudget {
                max_rows: 1,
                max_bytes: 1 << 20,
            },
        )
        .unwrap();

        let error = send_emission(
            &mut [sender.into()],
            StreamMessage::data(batch("S", 0)),
            &cancellation,
            47,
            None,
        )
        .await
        .unwrap_err();

        assert!(matches!(
            error,
            CalcFlowError::Cancelled { ref run_id } if run_id == "47"
        ));
    }

    #[tokio::test]
    async fn cancellation_interrupts_a_pending_on_watermark_handler() {
        let (cancellation, entered, poll_dropped, _ack, mut task) = pending_handler_task(
            PendingHandler::Watermark,
            StreamMessage::watermark(EventTime::from_micros(9)),
        )
        .await;

        assert!(matches!(futures::poll!(task.as_mut()), Poll::Pending));
        assert!(entered.load(Ordering::SeqCst));

        cancellation.cancel();

        assert!(matches!(futures::poll!(task.as_mut()), Poll::Ready(Ok(()))));
        assert!(poll_dropped.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn cancellation_interrupts_a_pending_on_end_handler() {
        let (cancellation, entered, poll_dropped, _ack, mut task) =
            pending_handler_task(PendingHandler::End, StreamMessage::end_of_input()).await;

        assert!(matches!(futures::poll!(task.as_mut()), Poll::Pending));
        assert!(entered.load(Ordering::SeqCst));

        cancellation.cancel();

        assert!(matches!(futures::poll!(task.as_mut()), Poll::Ready(Ok(()))));
        assert!(poll_dropped.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn ready_handler_error_wins_over_same_poll_cancellation() {
        let error_ready = Arc::new(AtomicBool::new(false));
        let (cancellation, entered, _poll_dropped, _ack, mut task) = handler_task(
            PendingHandler::Data,
            HandlerResolution::ErrorWhen(Arc::clone(&error_ready)),
            StreamMessage::data(batch("S", 0)),
        )
        .await;

        assert!(matches!(futures::poll!(task.as_mut()), Poll::Pending));
        assert!(entered.load(Ordering::SeqCst));

        error_ready.store(true, Ordering::SeqCst);
        cancellation.cancel();

        let Poll::Ready(Err(CalcFlowError::Operator { message, .. })) =
            futures::poll!(task.as_mut())
        else {
            panic!("ready handler failure must win over same-poll cancellation");
        };
        assert_eq!(message, "handler-ready-error");
    }

    #[test]
    fn single_ingress_ready_receive_does_not_allocate() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (mut sender, receiver) = crate::edge_channel("input", EdgeBudget::default()).unwrap();
        runtime
            .block_on(sender.send(StreamMessage::data(batch("S", 0))))
            .unwrap();
        let mut ingresses = BTreeMap::from([(
            "input".into(),
            OperatorIngress::new("input", "input".into(), receiver),
        )]);
        let alignment = super::OperatorBarrierAlignment::default();
        let measured = allocation_counter::measure(|| {
            let selected = runtime
                .block_on(super::receive_ready(&mut ingresses, &alignment, None))
                .unwrap();
            assert_eq!(selected.0.as_ref(), "input");
            assert!(selected.1.unwrap().as_data().is_some());
        });
        assert_eq!(measured.count_total, 0, "{measured:?}");
    }

    #[tokio::test]
    async fn ready_selection_does_not_starve_another_ingress_watermark() {
        let (mut left, left_receiver) = crate::edge_channel("left", EdgeBudget::default()).unwrap();
        let (mut right, right_receiver) =
            crate::edge_channel("right", EdgeBudget::default()).unwrap();
        for sequence in 0..3 {
            left.send(StreamMessage::data(batch("L", sequence)))
                .await
                .unwrap();
        }
        right
            .send(StreamMessage::watermark(EventTime::from_micros(10)))
            .await
            .unwrap();
        let mut ingresses = BTreeMap::from([
            (
                "left".into(),
                OperatorIngress::new("left", "left".into(), left_receiver),
            ),
            (
                "right".into(),
                OperatorIngress::new("right", "right".into(), right_receiver),
            ),
        ]);
        let alignment = super::OperatorBarrierAlignment::default();
        let first = super::receive_ready(&mut ingresses, &alignment, None)
            .await
            .unwrap();
        assert_eq!(first.0.as_ref(), "left");
        let second = super::receive_ready(&mut ingresses, &alignment, Some(first.0.as_ref()))
            .await
            .unwrap();
        assert_eq!(second.0.as_ref(), "right");
        assert_eq!(
            second.1.unwrap().as_watermark(),
            Some(EventTime::from_micros(10))
        );
    }

    #[test]
    fn two_active_ingresses_ready_receive_is_zero_alloc_and_alternates_fairly() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (mut left, left_receiver) = crate::edge_channel("left", EdgeBudget::default()).unwrap();
        let (mut right, right_receiver) =
            crate::edge_channel("right", EdgeBudget::default()).unwrap();
        for sequence in 0..2 {
            runtime
                .block_on(left.send(StreamMessage::data(batch("L", sequence))))
                .unwrap();
            runtime
                .block_on(right.send(StreamMessage::data(batch("R", sequence))))
                .unwrap();
        }
        let mut ingresses = BTreeMap::from([
            (
                "left".into(),
                OperatorIngress::new("left", "left".into(), left_receiver),
            ),
            (
                "right".into(),
                OperatorIngress::new("right", "right".into(), right_receiver),
            ),
        ]);
        let alignment = super::OperatorBarrierAlignment::default();
        let measured = allocation_counter::measure(|| {
            let first = runtime
                .block_on(super::receive_ready(&mut ingresses, &alignment, None))
                .unwrap();
            assert_eq!(first.0.as_ref(), "left");
            let second = runtime
                .block_on(super::receive_ready(
                    &mut ingresses,
                    &alignment,
                    Some(first.0.as_ref()),
                ))
                .unwrap();
            assert_eq!(second.0.as_ref(), "right");
            let third = runtime
                .block_on(super::receive_ready(
                    &mut ingresses,
                    &alignment,
                    Some(second.0.as_ref()),
                ))
                .unwrap();
            assert_eq!(third.0.as_ref(), "left");
        });
        assert_eq!(measured.count_total, 0, "{measured:?}");
    }

    #[test]
    fn three_active_ingresses_ready_receive_is_zero_alloc_and_rotates() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (mut a_tx, a_rx) = crate::edge_channel("a", EdgeBudget::default()).unwrap();
        let (mut b_tx, b_rx) = crate::edge_channel("b", EdgeBudget::default()).unwrap();
        let (mut c_tx, c_rx) = crate::edge_channel("c", EdgeBudget::default()).unwrap();
        for sequence in 0..2 {
            runtime
                .block_on(a_tx.send(StreamMessage::data(batch("A", sequence))))
                .unwrap();
            runtime
                .block_on(b_tx.send(StreamMessage::data(batch("B", sequence))))
                .unwrap();
            runtime
                .block_on(c_tx.send(StreamMessage::data(batch("C", sequence))))
                .unwrap();
        }
        let mut ingresses = BTreeMap::from([
            ("a".into(), OperatorIngress::new("a", "a".into(), a_rx)),
            ("b".into(), OperatorIngress::new("b", "b".into(), b_rx)),
            ("c".into(), OperatorIngress::new("c", "c".into(), c_rx)),
        ]);
        let alignment = super::OperatorBarrierAlignment::default();
        let measured = allocation_counter::measure(|| {
            let first = runtime
                .block_on(super::receive_ready(&mut ingresses, &alignment, None))
                .unwrap();
            assert_eq!(first.0.as_ref(), "a");
            let second = runtime
                .block_on(super::receive_ready(
                    &mut ingresses,
                    &alignment,
                    Some(first.0.as_ref()),
                ))
                .unwrap();
            assert_eq!(second.0.as_ref(), "b");
            let third = runtime
                .block_on(super::receive_ready(
                    &mut ingresses,
                    &alignment,
                    Some(second.0.as_ref()),
                ))
                .unwrap();
            assert_eq!(third.0.as_ref(), "c");
            let fourth = runtime
                .block_on(super::receive_ready(
                    &mut ingresses,
                    &alignment,
                    Some(third.0.as_ref()),
                ))
                .unwrap();
            assert_eq!(fourth.0.as_ref(), "a");
        });
        assert_eq!(measured.count_total, 0, "{measured:?}");
    }

    #[test]
    fn four_active_ingresses_ready_receive_is_zero_alloc_and_rotates() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (mut a_tx, a_rx) = crate::edge_channel("a", EdgeBudget::default()).unwrap();
        let (mut b_tx, b_rx) = crate::edge_channel("b", EdgeBudget::default()).unwrap();
        let (mut c_tx, c_rx) = crate::edge_channel("c", EdgeBudget::default()).unwrap();
        let (mut d_tx, d_rx) = crate::edge_channel("d", EdgeBudget::default()).unwrap();
        for sequence in 0..2 {
            runtime
                .block_on(a_tx.send(StreamMessage::data(batch("A", sequence))))
                .unwrap();
            runtime
                .block_on(b_tx.send(StreamMessage::data(batch("B", sequence))))
                .unwrap();
            runtime
                .block_on(c_tx.send(StreamMessage::data(batch("C", sequence))))
                .unwrap();
            runtime
                .block_on(d_tx.send(StreamMessage::data(batch("D", sequence))))
                .unwrap();
        }
        let mut ingresses = BTreeMap::from([
            ("a".into(), OperatorIngress::new("a", "a".into(), a_rx)),
            ("b".into(), OperatorIngress::new("b", "b".into(), b_rx)),
            ("c".into(), OperatorIngress::new("c", "c".into(), c_rx)),
            ("d".into(), OperatorIngress::new("d", "d".into(), d_rx)),
        ]);
        let alignment = super::OperatorBarrierAlignment::default();
        let measured = allocation_counter::measure(|| {
            let mut last: Option<Arc<str>> = None;
            for expected in ["a", "b", "c", "d", "a"] {
                let selected = runtime
                    .block_on(super::receive_ready(
                        &mut ingresses,
                        &alignment,
                        last.as_deref(),
                    ))
                    .unwrap();
                assert_eq!(selected.0.as_ref(), expected);
                last = Some(Arc::clone(&selected.0));
            }
        });
        assert_eq!(measured.count_total, 0, "{measured:?}");
    }

    #[test]
    fn three_ingresses_with_one_excluded_uses_two_active_zero_alloc_path() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (mut a_tx, a_rx) = crate::edge_channel("a", EdgeBudget::default()).unwrap();
        let (mut b_tx, b_rx) = crate::edge_channel("b", EdgeBudget::default()).unwrap();
        let (mut c_tx, c_rx) = crate::edge_channel("c", EdgeBudget::default()).unwrap();
        for sequence in 0..2 {
            runtime
                .block_on(a_tx.send(StreamMessage::data(batch("A", sequence))))
                .unwrap();
            runtime
                .block_on(b_tx.send(StreamMessage::data(batch("B", sequence))))
                .unwrap();
            runtime
                .block_on(c_tx.send(StreamMessage::data(batch("C", sequence))))
                .unwrap();
        }
        let mut ingresses = BTreeMap::from([
            ("a".into(), OperatorIngress::new("a", "a".into(), a_rx)),
            ("b".into(), OperatorIngress::new("b", "b".into(), b_rx)),
            ("c".into(), OperatorIngress::new("c", "c".into(), c_rx)),
        ]);
        let mut alignment = super::OperatorBarrierAlignment::default();
        alignment
            .accept("node", "b", crate::Epoch::INITIAL)
            .unwrap();
        let measured = allocation_counter::measure(|| {
            // With "b" blocked, last_ingress = Some("b") must rotate past "a" to "c".
            let first = runtime
                .block_on(super::receive_ready(&mut ingresses, &alignment, Some("b")))
                .unwrap();
            assert_eq!(first.0.as_ref(), "c");
            let second = runtime
                .block_on(super::receive_ready(
                    &mut ingresses,
                    &alignment,
                    Some(first.0.as_ref()),
                ))
                .unwrap();
            assert_eq!(second.0.as_ref(), "a");
        });
        assert_eq!(measured.count_total, 0, "{measured:?}");

        // Also verify EOF exclusion shrinks 3 -> 2 active ingresses cleanly.
        let empty_alignment = super::OperatorBarrierAlignment::default();
        ingresses.get_mut("b").unwrap().saw_explicit_eof = true;
        let measured_eof = allocation_counter::measure(|| {
            let next = runtime
                .block_on(super::receive_ready(&mut ingresses, &empty_alignment, None))
                .unwrap();
            assert_eq!(next.0.as_ref(), "a");
            let after = runtime
                .block_on(super::receive_ready(
                    &mut ingresses,
                    &empty_alignment,
                    Some(next.0.as_ref()),
                ))
                .unwrap();
            assert_eq!(after.0.as_ref(), "c");
        });
        assert_eq!(measured_eof.count_total, 0, "{measured_eof:?}");
    }

    #[tokio::test]
    async fn receive_ready_preserves_map_key_when_ingress_name_differs() {
        let (mut left_tx, left_rx) = crate::edge_channel("left", EdgeBudget::default()).unwrap();
        let (_right_tx, right_rx) = crate::edge_channel("right", EdgeBudget::default()).unwrap();
        left_tx
            .send(StreamMessage::data(batch("L", 0)))
            .await
            .unwrap();
        left_tx
            .send(StreamMessage::data(batch("L", 1)))
            .await
            .unwrap();

        let alignment = super::OperatorBarrierAlignment::default();
        // 1 active ingress with mismatched OperatorIngress.name
        let mut single = BTreeMap::from([(
            "left".into(),
            OperatorIngress::new("input", "left".into(), left_rx),
        )]);
        let (single_key, single_msg) = super::receive_ready(&mut single, &alignment, None)
            .await
            .unwrap();
        assert_eq!(single_key.as_ref(), "left");
        assert!(single_msg.unwrap().as_data().is_some());

        // 2 active ingresses where first has mismatched OperatorIngress.name
        let left_ingress = single.remove("left").unwrap();
        let mut pair = BTreeMap::from([
            ("left".into(), left_ingress),
            (
                "right".into(),
                OperatorIngress::new("right", "right".into(), right_rx),
            ),
        ]);
        let (pair_key, pair_msg) = super::receive_ready(&mut pair, &alignment, None)
            .await
            .unwrap();
        assert_eq!(pair_key.as_ref(), "left");
        assert!(pair_msg.unwrap().as_data().is_some());
    }

    #[tokio::test]
    async fn ready_selection_preserves_each_ingress_fifo_and_ends_once() {
        let mut harness = harness(&["left", "right"], 1, Behavior::Forward);
        start(&mut harness).await;
        for (name, source) in [("left", "L"), ("right", "R")] {
            let sender = harness.inputs.get_mut(name).unwrap();
            sender
                .send(StreamMessage::data(batch(source, 0)))
                .await
                .unwrap();
            sender
                .send(StreamMessage::data(batch(source, 1)))
                .await
                .unwrap();
            sender.send(StreamMessage::end_of_input()).await.unwrap();
        }
        let report = harness.supervisor.join_all().await;
        assert!(report.errors.is_empty());
        let receiver = &mut harness.outputs[0];
        let mut per_source = BTreeMap::<String, Vec<u64>>::new();
        loop {
            let message = receiver.recv().await.unwrap().unwrap();
            if message.is_end_of_input() {
                break;
            }
            let batch = message.as_data().unwrap();
            per_source
                .entry(batch.metadata().source().into())
                .or_default()
                .push(batch.metadata().sequence());
        }
        assert_eq!(per_source["L"], [0, 1]);
        assert_eq!(per_source["R"], [0, 1]);
        assert_eq!(harness.progress.snapshot().input_batches, 4);
        assert_eq!(harness.progress.snapshot().on_end_calls, 1);
        assert!(harness.progress.snapshot().ended);
    }

    async fn assert_barrier_alignment_order(first: &str, second: &str) {
        let output_port = Port::new("output", BatchKind::Table, false, None).unwrap();
        let operator = ProbeOperator {
            input_ports: ["left", "right"]
                .into_iter()
                .map(|name| Port::new(name, BatchKind::Table, true, None).unwrap())
                .collect(),
            output_ports: vec![output_port.clone()],
            behavior: Behavior::Forward,
            watermarks: Arc::new(AtomicUsize::new(0)),
            ends: Arc::new(AtomicUsize::new(0)),
            observed: Arc::new(Mutex::new(Vec::new())),
        };
        let (checkpoint_tx, mut checkpoint_rx) = mpsc::channel(1);
        let mut harness = harness_with_operator(
            &["left", "right"],
            1,
            CompiledStreamOperator::External(Box::new(operator)),
            output_port,
            Some(OperatorCheckpointPort {
                acks: checkpoint_tx,
                transaction: None,
                terminal: None,
                alignment_fault: None,
            }),
            None,
        );
        start(&mut harness).await;
        let epoch = crate::Epoch::INITIAL;
        let first_source = if first == "left" { "L" } else { "R" };
        let second_source = if second == "left" { "L" } else { "R" };
        let first_ingress = harness.inputs.get_mut(first).unwrap();
        first_ingress
            .send(StreamMessage::data(batch(first_source, 0)))
            .await
            .unwrap();
        first_ingress
            .send(StreamMessage::barrier(epoch))
            .await
            .unwrap();
        first_ingress
            .send(StreamMessage::data(batch(first_source, 1)))
            .await
            .unwrap();
        harness
            .inputs
            .get_mut(second)
            .unwrap()
            .send(StreamMessage::data(batch(second_source, 0)))
            .await
            .unwrap();

        let mut before_cut = BTreeMap::new();
        for _ in 0..2 {
            let message = harness.outputs[0].recv().await.unwrap().unwrap();
            let data = message.as_data().unwrap();
            before_cut.insert(
                data.metadata().source().to_owned(),
                data.metadata().sequence(),
            );
        }
        assert_eq!(
            before_cut,
            BTreeMap::from([("L".into(), 0), ("R".into(), 0)])
        );
        let mut no_overtake = Box::pin(harness.outputs[0].recv());
        assert!(matches!(
            futures::poll!(no_overtake.as_mut()),
            Poll::Pending
        ));
        drop(no_overtake);

        harness
            .inputs
            .get_mut(second)
            .unwrap()
            .send(StreamMessage::barrier(epoch))
            .await
            .unwrap();
        let ack = checkpoint_rx.recv().await.unwrap();
        assert_eq!(ack.node_id, "node");
        assert_eq!(ack.epoch, epoch);
        assert!(ack.state.inline_metadata.is_empty());
        assert!(ack.state.segments.is_empty());
        assert_eq!(
            harness.outputs[0]
                .recv()
                .await
                .unwrap()
                .unwrap()
                .as_barrier(),
            Some(epoch)
        );
        let after_cut = harness.outputs[0].recv().await.unwrap().unwrap();
        assert_eq!(
            after_cut.as_data().unwrap().metadata().source(),
            first_source
        );
        assert_eq!(after_cut.as_data().unwrap().metadata().sequence(), 1);

        harness.cancellation.cancel();
        assert!(harness.supervisor.join_all().await.errors.is_empty());
    }

    #[tokio::test]
    async fn barrier_alignment_blocks_only_arrived_ingress_until_snapshot_ack() {
        assert_barrier_alignment_order("left", "right").await;
    }

    #[tokio::test]
    async fn barrier_alignment_is_independent_of_ingress_arrival_order() {
        assert_barrier_alignment_order("right", "left").await;
    }

    #[tokio::test]
    async fn partial_alignment_fault_precedes_snapshot_ack_and_barrier_forwarding() {
        let output_port = Port::new("output", BatchKind::Table, false, None).unwrap();
        let operator = ProbeOperator {
            input_ports: ["left", "right"]
                .into_iter()
                .map(|name| Port::new(name, BatchKind::Table, true, None).unwrap())
                .collect(),
            output_ports: vec![output_port.clone()],
            behavior: Behavior::Forward,
            watermarks: Arc::new(AtomicUsize::new(0)),
            ends: Arc::new(AtomicUsize::new(0)),
            observed: Arc::new(Mutex::new(Vec::new())),
        };
        let (checkpoint_tx, mut checkpoint_rx) = mpsc::channel(1);
        let mut harness = harness_with_operator(
            &["left", "right"],
            1,
            CompiledStreamOperator::External(Box::new(operator)),
            output_port,
            Some(OperatorCheckpointPort {
                acks: checkpoint_tx,
                transaction: None,
                terminal: None,
                alignment_fault: Some(Arc::new(|| {
                    Err(CalcFlowError::Internal {
                        message: "partial alignment fault".into(),
                    })
                })),
            }),
            None,
        );
        start(&mut harness).await;
        harness
            .inputs
            .get_mut("left")
            .unwrap()
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();

        let report = harness.supervisor.join_all().await;

        assert_eq!(report.errors.len(), 1);
        assert!(
            report.errors[0]
                .error
                .to_string()
                .contains("partial alignment fault")
        );
        assert!(checkpoint_rx.recv().await.is_none());
        assert!(harness.outputs[0].recv().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn identical_retried_barrier_is_idempotent_after_alignment_completes() {
        let output_port = Port::new("output", BatchKind::Table, false, None).unwrap();
        let operator = ProbeOperator {
            input_ports: ["left", "right"]
                .into_iter()
                .map(|name| Port::new(name, BatchKind::Table, true, None).unwrap())
                .collect(),
            output_ports: vec![output_port.clone()],
            behavior: Behavior::Forward,
            watermarks: Arc::new(AtomicUsize::new(0)),
            ends: Arc::new(AtomicUsize::new(0)),
            observed: Arc::new(Mutex::new(Vec::new())),
        };
        let (checkpoint_tx, mut checkpoint_rx) = mpsc::channel(1);
        let mut harness = harness_with_operator(
            &["left", "right"],
            1,
            CompiledStreamOperator::External(Box::new(operator)),
            output_port,
            Some(OperatorCheckpointPort {
                acks: checkpoint_tx,
                transaction: None,
                terminal: None,
                alignment_fault: None,
            }),
            None,
        );
        start(&mut harness).await;
        let epoch = crate::Epoch::INITIAL;
        let left = harness.inputs.get_mut("left").unwrap();
        left.send(StreamMessage::barrier(epoch)).await.unwrap();
        left.send(StreamMessage::barrier(epoch)).await.unwrap();
        harness
            .inputs
            .get_mut("right")
            .unwrap()
            .send(StreamMessage::barrier(epoch))
            .await
            .unwrap();
        for ingress in harness.inputs.values_mut() {
            ingress.send(StreamMessage::end_of_input()).await.unwrap();
        }

        assert_eq!(checkpoint_rx.recv().await.unwrap().epoch, epoch);
        assert_eq!(
            harness.outputs[0]
                .recv()
                .await
                .unwrap()
                .unwrap()
                .as_barrier(),
            Some(epoch)
        );
        assert!(harness.supervisor.join_all().await.errors.is_empty());
        assert!(checkpoint_rx.recv().await.is_none());
    }

    #[test]
    fn barrier_alignment_rejects_conflicting_future_and_regressed_epochs() {
        let initial = crate::Epoch::INITIAL;
        let next = initial.next().unwrap();
        let future = next.next().unwrap();
        let mut active = super::OperatorBarrierAlignment::default();
        assert!(active.accept("node", "left", initial).unwrap());
        assert!(active.accept("node", "left", initial).is_ok_and(|new| !new));
        assert!(matches!(
            active.accept("node", "right", next),
            Err(CalcFlowError::CheckpointMismatch { .. })
        ));

        let mut restored = super::OperatorBarrierAlignment::with_expected_epoch(Some(next));
        assert!(
            restored
                .accept("node", "left", initial)
                .is_ok_and(|new| !new)
        );
        assert!(matches!(
            restored.accept("node", "left", future),
            Err(CalcFlowError::CheckpointMismatch { .. })
        ));
        let mut later_restore = super::OperatorBarrierAlignment::with_expected_epoch(Some(future));
        assert!(matches!(
            later_restore.accept("node", "left", initial),
            Err(CalcFlowError::CheckpointMismatch { .. })
        ));
    }

    #[tokio::test]
    async fn end_after_peer_barrier_contributes_the_terminal_ingress_cut() {
        let output_port = Port::new("output", BatchKind::Table, false, None).unwrap();
        let operator = ProbeOperator {
            input_ports: ["left", "right"]
                .into_iter()
                .map(|name| Port::new(name, BatchKind::Table, true, None).unwrap())
                .collect(),
            output_ports: vec![output_port.clone()],
            behavior: Behavior::Forward,
            watermarks: Arc::new(AtomicUsize::new(0)),
            ends: Arc::new(AtomicUsize::new(0)),
            observed: Arc::new(Mutex::new(Vec::new())),
        };
        let (checkpoint_tx, mut checkpoint_rx) = mpsc::channel(1);
        let mut harness = harness_with_operator(
            &["left", "right"],
            1,
            CompiledStreamOperator::External(Box::new(operator)),
            output_port,
            Some(OperatorCheckpointPort {
                acks: checkpoint_tx,
                transaction: None,
                terminal: None,
                alignment_fault: None,
            }),
            None,
        );
        start(&mut harness).await;
        let epoch = crate::Epoch::INITIAL;
        harness
            .inputs
            .get_mut("left")
            .unwrap()
            .send(StreamMessage::barrier(epoch))
            .await
            .unwrap();
        harness
            .inputs
            .get_mut("right")
            .unwrap()
            .send(StreamMessage::end_of_input())
            .await
            .unwrap();

        let ack = tokio::time::timeout(Duration::from_secs(1), checkpoint_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(ack.epoch, epoch);
        assert_eq!(
            ack.state.progress["left"].state,
            ManifestIngressState::Active
        );
        assert_eq!(
            ack.state.progress["right"].state,
            ManifestIngressState::Ended
        );
        assert_eq!(
            harness.outputs[0]
                .recv()
                .await
                .unwrap()
                .unwrap()
                .as_barrier(),
            Some(epoch)
        );

        harness.cancellation.cancel();
        assert!(harness.supervisor.join_all().await.errors.is_empty());
    }

    #[tokio::test]
    async fn opaque_capture_without_transaction_acks_and_forwards_barrier() {
        let output_port = Port::new("output", BatchKind::Table, false, None).unwrap();
        let operator = ProbeOperator {
            input_ports: vec![Port::new("input", BatchKind::Table, true, None).unwrap()],
            output_ports: vec![output_port.clone()],
            behavior: Behavior::Stateful,
            watermarks: Arc::new(AtomicUsize::new(0)),
            ends: Arc::new(AtomicUsize::new(0)),
            observed: Arc::new(Mutex::new(Vec::new())),
        };
        let (checkpoint_tx, mut checkpoint_rx) = mpsc::channel(1);
        let mut harness = harness_with_operator_capability(
            &["input"],
            1,
            CompiledStreamOperator::External(Box::new(operator)),
            OperatorCheckpointCapability::CheckpointedStateful { state_version: 1 },
            output_port,
            Some(OperatorCheckpointPort {
                acks: checkpoint_tx,
                transaction: None,
                terminal: None,
                alignment_fault: None,
            }),
            None,
        );
        start(&mut harness).await;
        let sender = harness.inputs.get_mut("input").unwrap();
        sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();

        let ack = checkpoint_rx.recv().await.unwrap();
        assert_eq!(ack.snapshot.segments.len(), 1);
        assert!(ack.state.segments.is_empty());
        assert_eq!(
            harness.outputs[0]
                .recv()
                .await
                .unwrap()
                .unwrap()
                .as_barrier(),
            Some(crate::Epoch::INITIAL)
        );

        harness.cancellation.cancel();
        assert!(harness.supervisor.join_all().await.errors.is_empty());
    }

    #[tokio::test]
    async fn failed_checkpoint_preparation_forwards_no_barrier_or_ack() {
        let output_port = Port::new("output", BatchKind::Table, false, None).unwrap();
        let operator = ProbeOperator {
            input_ports: vec![Port::new("input", BatchKind::Table, true, None).unwrap()],
            output_ports: vec![output_port.clone()],
            behavior: Behavior::PrepareError,
            watermarks: Arc::default(),
            ends: Arc::default(),
            observed: Arc::default(),
        };
        let (checkpoint_tx, mut checkpoint_rx) = mpsc::channel(1);
        let mut harness = harness_with_operator_capability(
            &["input"],
            1,
            CompiledStreamOperator::External(Box::new(operator)),
            OperatorCheckpointCapability::CheckpointedStateful { state_version: 1 },
            output_port,
            Some(OperatorCheckpointPort {
                acks: checkpoint_tx,
                transaction: None,
                terminal: None,
                alignment_fault: None,
            }),
            None,
        );
        start(&mut harness).await;
        let sender = harness.inputs.get_mut("input").unwrap();
        sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();
        sender.send(StreamMessage::end_of_input()).await.unwrap();
        let report = harness.supervisor.join_all().await;
        assert_eq!(report.errors.len(), 1);
        assert!(
            report.errors[0]
                .error
                .to_string()
                .contains("checkpoint preparation failed")
        );
        assert!(checkpoint_rx.recv().await.is_none());
        assert!(harness.outputs[0].recv().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn join_status_publishes_fresh_and_restored_progress_before_entry_ack() {
        use datafusion::arrow::datatypes::{DataType, Field, Schema, TimeUnit};

        for restored in [false, true] {
            let schema = Arc::new(Schema::new(vec![
                Field::new("key", DataType::Int64, false),
                Field::new(
                    "ts",
                    DataType::Timestamp(TimeUnit::Microsecond, None),
                    false,
                ),
            ]));
            let spec = crate::StreamJoinSpec::inner(
                ["key"],
                ["key"],
                "ts",
                "ts",
                crate::JoinTimeBounds::new(Duration::ZERO, Duration::ZERO).unwrap(),
                crate::JoinStateLimits::new(100, 1_000_000, 100).unwrap(),
            )
            .unwrap();
            let mut operator = crate::StreamJoinOperator::new(
                "node",
                Arc::clone(&schema),
                Arc::clone(&schema),
                spec,
            )
            .unwrap();
            let job = StreamJobContext::new(
                7,
                "fingerprint",
                JsonMap::new(),
                None,
                CancellationToken::new(),
            );
            let context = StreamOperatorContext::new(&job, "node", None);
            let mut collector = crate::EdgeCollector::new(operator.output_ports().to_vec());
            let retained = RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Int64Array::from(vec![1])),
                    Arc::new(datafusion::arrow::array::TimestampMicrosecondArray::from(
                        vec![0_i64],
                    )),
                ],
            )
            .unwrap();
            operator
                .process_data(
                    "right",
                    Batch::table(vec![retained], BatchMetadata::default()).unwrap(),
                    &context,
                    &mut collector,
                )
                .await
                .unwrap();
            let snapshot = operator.checkpoint(crate::Epoch::INITIAL).unwrap();
            let output_port = operator.output_ports()[0].clone();
            let restore = restored.then(|| OperatorRestoreState {
                snapshot: Arc::new(crate::state::PreloadedSnapshot::uncredited(snapshot)),
                progress: BTreeMap::from([
                    (
                        "left".into(),
                        crate::OperatorIngressManifestEntry {
                            state: ManifestIngressState::Idle,
                            watermark: Some(EventTime::from_micros(i64::MIN)),
                        },
                    ),
                    (
                        "right".into(),
                        crate::OperatorIngressManifestEntry {
                            state: ManifestIngressState::Active,
                            watermark: Some(EventTime::from_micros(i64::MAX)),
                        },
                    ),
                ]),
                output_frontier: None,
                next_epoch: crate::Epoch::INITIAL.next().unwrap(),
            });
            let mut harness = harness_with_operator(
                &["left", "right"],
                1,
                CompiledStreamOperator::StreamJoin(Box::new(operator)),
                output_port,
                None,
                restore,
            );
            start(&mut harness).await;
            let status = harness.progress.snapshot().stream_join.unwrap();
            assert_eq!(
                status.left.watermark_micros,
                restored.then(|| EventTime::from_micros(i64::MIN))
            );
            assert_eq!(
                status.right.watermark_micros,
                restored.then(|| EventTime::from_micros(i64::MAX))
            );
            assert_eq!(status.left.idle, restored);
            assert!(!status.left.ended && !status.right.ended);
            harness.cancellation.cancel();
            assert!(harness.supervisor.join_all().await.errors.is_empty());
        }
    }

    #[tokio::test]
    async fn operator_restore_precedes_entry_ack_and_recovers_input_progress() {
        let output_port = Port::new("output", BatchKind::Table, false, None).unwrap();
        let restored = Arc::new(AtomicBool::new(false));
        let observed_watermark = Arc::new(Mutex::new(None));
        let operator = RestoreProbeOperator {
            input_ports: vec![Port::new("input", BatchKind::Table, true, None).unwrap()],
            output_ports: vec![output_port.clone()],
            restored: Arc::clone(&restored),
            observed_watermark: Arc::clone(&observed_watermark),
        };
        let restore = OperatorRestoreState {
            snapshot: Arc::new(crate::state::PreloadedSnapshot::uncredited(
                crate::OperatorStateSnapshot {
                    inline_metadata: BTreeMap::from([("restored".into(), serde_json::json!(true))]),
                    segments: BTreeMap::new(),
                },
            )),
            progress: BTreeMap::from([(
                "input".into(),
                crate::OperatorIngressManifestEntry {
                    state: ManifestIngressState::Active,
                    watermark: Some(EventTime::from_micros(9)),
                },
            )]),
            output_frontier: None,
            next_epoch: crate::Epoch::INITIAL.next().unwrap(),
        };
        let mut harness = harness_with_operator(
            &["input"],
            1,
            CompiledStreamOperator::External(Box::new(operator)),
            output_port,
            None,
            Some(restore),
        );

        start(&mut harness).await;
        assert!(restored.load(Ordering::SeqCst));
        let sender = harness.inputs.get_mut("input").unwrap();
        sender
            .send(StreamMessage::data(batch("S", 1)))
            .await
            .unwrap();
        sender.send(StreamMessage::end_of_input()).await.unwrap();

        let report = harness.supervisor.join_all().await;
        assert!(report.errors.is_empty());
        assert_eq!(
            harness.outputs[0]
                .recv()
                .await
                .unwrap()
                .unwrap()
                .as_data()
                .unwrap()
                .metadata()
                .sequence(),
            1
        );
        assert_eq!(*observed_watermark.lock(), Some(EventTime::from_micros(9)));
    }

    #[tokio::test]
    async fn restored_operator_ignores_the_identical_completed_barrier_epoch() {
        let output_port = Port::new("output", BatchKind::Table, false, None).unwrap();
        let operator = ProbeOperator {
            input_ports: vec![Port::new("input", BatchKind::Table, true, None).unwrap()],
            output_ports: vec![output_port.clone()],
            behavior: Behavior::Forward,
            watermarks: Arc::new(AtomicUsize::new(0)),
            ends: Arc::new(AtomicUsize::new(0)),
            observed: Arc::new(Mutex::new(Vec::new())),
        };
        let (checkpoint_tx, mut checkpoint_rx) = mpsc::channel(1);
        let mut harness = harness_with_operator(
            &["input"],
            1,
            CompiledStreamOperator::External(Box::new(operator)),
            output_port,
            Some(OperatorCheckpointPort {
                acks: checkpoint_tx,
                transaction: None,
                terminal: None,
                alignment_fault: None,
            }),
            Some(OperatorRestoreState {
                snapshot: Arc::new(crate::state::PreloadedSnapshot::uncredited(
                    crate::OperatorStateSnapshot::default(),
                )),
                progress: BTreeMap::from([(
                    "input".into(),
                    crate::OperatorIngressManifestEntry {
                        state: ManifestIngressState::Active,
                        watermark: None,
                    },
                )]),
                output_frontier: None,
                next_epoch: crate::Epoch::INITIAL.next().unwrap(),
            }),
        );
        start(&mut harness).await;
        let sender = harness.inputs.get_mut("input").unwrap();
        sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();
        sender.send(StreamMessage::end_of_input()).await.unwrap();

        let report = harness.supervisor.join_all().await;

        assert!(report.errors.is_empty());
        assert!(checkpoint_rx.recv().await.is_none());
        assert_eq!(
            harness.outputs[0].recv().await.unwrap().unwrap().kind(),
            StreamMessageKind::EndOfInput
        );
    }

    #[tokio::test]
    async fn invalid_restored_ingress_set_fails_the_entry_ack_before_data_release() {
        let output_port = Port::new("output", BatchKind::Table, false, None).unwrap();
        let operator = ProbeOperator {
            input_ports: vec![Port::new("input", BatchKind::Table, true, None).unwrap()],
            output_ports: vec![output_port.clone()],
            behavior: Behavior::Forward,
            watermarks: Arc::new(AtomicUsize::new(0)),
            ends: Arc::new(AtomicUsize::new(0)),
            observed: Arc::new(Mutex::new(Vec::new())),
        };
        let mut harness = harness_with_operator(
            &["input"],
            1,
            CompiledStreamOperator::External(Box::new(operator)),
            output_port,
            None,
            Some(OperatorRestoreState {
                snapshot: Arc::new(crate::state::PreloadedSnapshot::uncredited(
                    crate::OperatorStateSnapshot::default(),
                )),
                progress: BTreeMap::from([(
                    "other".into(),
                    crate::OperatorIngressManifestEntry {
                        state: ManifestIngressState::Active,
                        watermark: None,
                    },
                )]),
                output_frontier: None,
                next_epoch: crate::Epoch::INITIAL.next().unwrap(),
            }),
        );

        harness.entry.send(true).unwrap();
        let ack = harness.ack.recv().await.unwrap();

        assert!(matches!(
            ack.result,
            Err(CalcFlowError::CheckpointMismatch { .. })
        ));
        assert!(harness.supervisor.join_all().await.errors.is_empty());
        assert!(harness.outputs[0].recv().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn unary_runtime_control_is_fifo_and_handler_precedes_watermark_forwarding() {
        let mut harness = harness(&["input"], 1, Behavior::Forward);
        start(&mut harness).await;
        let sender = harness.inputs.get_mut("input").unwrap();
        sender
            .send(StreamMessage::data(batch("S", 0)))
            .await
            .unwrap();
        sender
            .send(StreamMessage::watermark(EventTime::from_micros(9)))
            .await
            .unwrap();
        sender.send(StreamMessage::idle()).await.unwrap();
        sender.send(StreamMessage::end_of_input()).await.unwrap();
        let report = harness.supervisor.join_all().await;
        assert!(report.errors.is_empty());
        let receiver = &mut harness.outputs[0];
        let mut kinds = Vec::new();
        while let Some(message) = receiver.recv().await.unwrap() {
            kinds.push(message.kind());
            if message.is_end_of_input() {
                break;
            }
        }
        assert_eq!(
            kinds,
            [
                StreamMessageKind::Data,
                StreamMessageKind::Watermark,
                StreamMessageKind::Idle,
                StreamMessageKind::EndOfInput
            ]
        );
    }

    #[tokio::test]
    async fn watermark_error_and_barrier_fail_closed() {
        for (names, message, behavior) in [
            (
                &["input"][..],
                StreamMessage::watermark(EventTime::from_micros(1)),
                Behavior::WatermarkError,
            ),
            (
                &["input"][..],
                StreamMessage::barrier(crate::Epoch::INITIAL),
                Behavior::Forward,
            ),
        ] {
            let mut harness = harness(names, 1, behavior);
            start(&mut harness).await;
            harness
                .inputs
                .values_mut()
                .next()
                .unwrap()
                .send(message)
                .await
                .unwrap();
            let report = harness.supervisor.join_all().await;
            assert_eq!(report.errors.len(), 1);
            assert!(harness.outputs[0].recv().await.unwrap().is_none());
        }
    }

    #[tokio::test]
    async fn barrier_uses_exact_fail_closed_diagnostics() {
        for (names, ingress, message, expected_field, expected_message) in [(
            &["input"][..],
            "input",
            StreamMessage::barrier(crate::Epoch::INITIAL),
            "runtime.nodes.node.ingress.input.barrier",
            "barrier control is unavailable before M5; no downstream control was emitted",
        )] {
            let watermarks = Arc::new(AtomicUsize::new(0));
            let ends = Arc::new(AtomicUsize::new(0));
            let observed = Arc::new(Mutex::new(Vec::new()));
            let output_port = Port::new("output", BatchKind::Table, false, None).unwrap();
            let operator = ProbeOperator {
                input_ports: names
                    .iter()
                    .map(|name| Port::new(name, BatchKind::Table, true, None).unwrap())
                    .collect(),
                output_ports: vec![output_port.clone()],
                behavior: Behavior::Forward,
                watermarks: Arc::clone(&watermarks),
                ends: Arc::clone(&ends),
                observed: Arc::clone(&observed),
            };
            let mut harness = harness_with_operator(
                names,
                1,
                CompiledStreamOperator::External(Box::new(operator)),
                output_port,
                None,
                None,
            );
            start(&mut harness).await;
            harness
                .inputs
                .get_mut(ingress)
                .unwrap()
                .send(message)
                .await
                .unwrap();

            let report = harness.supervisor.join_all().await;

            assert_eq!(report.errors.len(), 1);
            assert!(matches!(
                &report.errors[0].error,
                CalcFlowError::InvalidArgument { field, message }
                    if field == expected_field && message == expected_message
            ));
            assert_eq!(watermarks.load(Ordering::SeqCst), 0);
            assert_eq!(ends.load(Ordering::SeqCst), 0);
            assert!(observed.lock().is_empty());
            assert!(harness.outputs[0].recv().await.unwrap().is_none());
        }
    }

    #[tokio::test]
    async fn multi_ingress_watermark_and_idle_are_aggregated_once() {
        let mut harness = harness(&["left", "right"], 2, Behavior::Forward);
        start(&mut harness).await;
        harness
            .inputs
            .get_mut("left")
            .unwrap()
            .send(StreamMessage::watermark(EventTime::from_micros(9)))
            .await
            .unwrap();
        harness
            .inputs
            .get_mut("right")
            .unwrap()
            .send(StreamMessage::watermark(EventTime::from_micros(7)))
            .await
            .unwrap();
        let watermark = harness.outputs[0].recv().await.unwrap().unwrap();
        assert_eq!(watermark.as_watermark(), Some(EventTime::from_micros(7)));

        for ingress in ["left", "right"] {
            harness
                .inputs
                .get_mut(ingress)
                .unwrap()
                .send(StreamMessage::idle())
                .await
                .unwrap();
        }
        assert!(harness.outputs[0].recv().await.unwrap().unwrap().is_idle());
        for ingress in ["left", "right"] {
            harness
                .inputs
                .get_mut(ingress)
                .unwrap()
                .send(StreamMessage::end_of_input())
                .await
                .unwrap();
        }
        let report = harness.supervisor.join_all().await;
        assert!(report.errors.is_empty());
        assert!(
            harness.outputs[0]
                .recv()
                .await
                .unwrap()
                .unwrap()
                .is_end_of_input()
        );
    }

    #[tokio::test]
    async fn validation_is_zero_output_but_late_branch_close_keeps_earlier_prefix() {
        for behavior in [Behavior::BadPort, Behavior::BadKind] {
            let mut invalid = harness(&["input"], 2, behavior);
            start(&mut invalid).await;
            invalid
                .inputs
                .get_mut("input")
                .unwrap()
                .send(StreamMessage::data(batch("S", 0)))
                .await
                .unwrap();
            let report = invalid.supervisor.join_all().await;
            assert_eq!(report.errors.len(), 1);
            for receiver in &mut invalid.outputs {
                assert!(receiver.recv().await.unwrap().is_none());
            }
        }

        let schema_port = Port::new(
            "output",
            BatchKind::Table,
            false,
            Some(vec![datafusion::arrow::datatypes::Field::new(
                "different",
                datafusion::arrow::datatypes::DataType::Int64,
                true,
            )]),
        )
        .unwrap();
        let schema_probe = ProbeOperator {
            input_ports: vec![Port::new("input", BatchKind::Table, true, None).unwrap()],
            output_ports: vec![schema_port.clone()],
            behavior: Behavior::Forward,
            watermarks: Arc::new(AtomicUsize::new(0)),
            ends: Arc::new(AtomicUsize::new(0)),
            observed: Arc::new(Mutex::new(Vec::new())),
        };
        let mut schema = harness_with_operator(
            &["input"],
            1,
            CompiledStreamOperator::External(Box::new(schema_probe)),
            schema_port,
            None,
            None,
        );
        start(&mut schema).await;
        schema
            .inputs
            .get_mut("input")
            .unwrap()
            .send(StreamMessage::data(batch("S", 0)))
            .await
            .unwrap();
        assert_eq!(schema.supervisor.join_all().await.errors.len(), 1);
        assert!(schema.outputs[0].recv().await.unwrap().is_none());

        let mut partial = harness(&["input"], 2, Behavior::EmitThenError);
        start(&mut partial).await;
        partial.outputs[1].close();
        partial
            .inputs
            .get_mut("input")
            .unwrap()
            .send(StreamMessage::data(batch("S", 0)))
            .await
            .unwrap();
        let report = partial.supervisor.join_all().await;
        assert_eq!(report.errors.len(), 1);
        let metrics = partial.metrics.snapshot();
        assert_eq!(metrics.edges["output->0"].input_batches, 1);
        assert_eq!(metrics.edges["output->1"].input_batches, 0);
        assert_eq!(metrics.nodes["node"].fully_fanned_out_batches, 0);
        let prefix = partial.outputs[0].recv().await.unwrap().unwrap();
        assert_eq!(prefix.kind(), StreamMessageKind::Data);
        assert_eq!(partial.progress.snapshot().fully_fanned_out_batches, 0);

        let mut emitted_then_failed = harness(&["input"], 2, Behavior::EmitThenError);
        start(&mut emitted_then_failed).await;
        emitted_then_failed
            .inputs
            .get_mut("input")
            .unwrap()
            .send(StreamMessage::data(batch("S", 0)))
            .await
            .unwrap();
        let report = emitted_then_failed.supervisor.join_all().await;
        assert_eq!(report.errors.len(), 1);
        assert!(
            matches!(report.errors[0].error, CalcFlowError::Operator { ref message, .. } if message == "after emit")
        );
        for receiver in &mut emitted_then_failed.outputs {
            assert_eq!(
                receiver.recv().await.unwrap().unwrap().kind(),
                StreamMessageKind::Data
            );
        }
        assert_eq!(
            emitted_then_failed
                .progress
                .snapshot()
                .fully_fanned_out_batches,
            1
        );
    }

    #[tokio::test]
    async fn premature_sender_drop_is_edge_closed_not_end_of_input() {
        let mut harness = harness(&["input"], 1, Behavior::Forward);
        start(&mut harness).await;
        drop(harness.inputs.remove("input"));
        let report = harness.supervisor.join_all().await;
        assert_eq!(report.errors.len(), 1);
        assert!(
            matches!(report.errors[0].error, CalcFlowError::EdgeClosed { ref edge } if edge == "source->input")
        );
        assert!(!harness.progress.snapshot().ended);
        assert!(harness.cancellation.is_cancelled());
    }

    #[tokio::test]
    async fn premature_union_ingress_close_fails_the_whole_task() {
        let mut harness = harness(&["left", "right"], 1, Behavior::Forward);
        start(&mut harness).await;
        drop(harness.inputs.remove("right"));
        let report = harness.supervisor.join_all().await;
        assert_eq!(report.errors.len(), 1);
        assert!(
            matches!(report.errors[0].error, CalcFlowError::EdgeClosed { ref edge } if edge == "source->right")
        );
        assert!(!harness.progress.snapshot().ended);
    }

    #[tokio::test]
    async fn convergence_marking_turns_closed_operator_ingress_into_a_wakeup() {
        let mut harness = harness(&["input"], 1, Behavior::Forward);
        start(&mut harness).await;

        harness.cancellation.cancel();
        drop(harness.inputs.remove("input"));

        let report = harness.supervisor.join_all().await;
        assert!(report.errors.is_empty(), "{report:?}");
        assert!(!harness.progress.snapshot().ended);
        assert!(harness.outputs[0].recv().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn expression_and_sql_reuse_one_lazy_task_owned_datafusion_runtime() {
        let operators = [
            (
                "input",
                CompiledStreamOperator::Expression(
                    crate::ExpressionOperator::new(
                        "calc",
                        "plus_one = value + 1",
                        Vec::new(),
                        None,
                        Vec::new(),
                    )
                    .unwrap(),
                ),
            ),
            (
                "events",
                CompiledStreamOperator::Sql(
                    crate::SqlOperator::new(
                        "project",
                        "SELECT value * 2 AS doubled FROM events",
                        vec!["events".into()],
                        Vec::new(),
                    )
                    .unwrap(),
                ),
            ),
        ];
        for (ingress, operator) in operators {
            assert!(!operator.datafusion_runtime_initialized());
            let output_port = Port::new("output", BatchKind::Table, false, None).unwrap();
            let mut harness =
                harness_with_operator(&[ingress], 1, operator, output_port, None, None);
            start(&mut harness).await;
            let sender = harness.inputs.get_mut(ingress).unwrap();
            sender
                .send(StreamMessage::data(batch("S", 0)))
                .await
                .unwrap();
            sender
                .send(StreamMessage::data(batch("S", 1)))
                .await
                .unwrap();
            sender.send(StreamMessage::end_of_input()).await.unwrap();
            let report = harness.supervisor.join_all().await;
            assert!(report.errors.is_empty(), "{report:?}");
            let mut data_count = 0;
            loop {
                let message = harness.outputs[0].recv().await.unwrap().unwrap();
                if message.is_end_of_input() {
                    break;
                }
                data_count += 1;
            }
            assert_eq!(data_count, 2);
            let progress = harness.progress.snapshot();
            assert_eq!(progress.input_batches, 2);
            assert_eq!(progress.fully_fanned_out_batches, 2);
            assert!(progress.datafusion_runtime_created);
        }

        let union = crate::UnionOperator::new(
            "union",
            vec![
                Port::new("left", BatchKind::Table, true, None).unwrap(),
                Port::new("right", BatchKind::Table, true, None).unwrap(),
            ],
        )
        .unwrap();
        assert!(!CompiledStreamOperator::Union(union).datafusion_runtime_initialized());
    }

    #[tokio::test]
    async fn array_only_external_graph_creates_zero_datafusion_runtimes() {
        let input_port = Port::new("input", BatchKind::Array, true, None).unwrap();
        let output_port = Port::new("output", BatchKind::Array, false, None).unwrap();
        let operator = CompiledStreamOperator::External(Box::new(ProbeOperator {
            input_ports: vec![input_port],
            output_ports: vec![output_port.clone()],
            behavior: Behavior::Forward,
            watermarks: Arc::new(AtomicUsize::new(0)),
            ends: Arc::new(AtomicUsize::new(0)),
            observed: Arc::new(Mutex::new(Vec::new())),
        }));
        assert!(!operator.datafusion_runtime_initialized());
        let mut harness = harness_with_operator(&["input"], 1, operator, output_port, None, None);
        start(&mut harness).await;
        let external = Batch::external(
            Arc::new(TestPayload),
            BatchMetadata::new("array", 0, BTreeMap::new()).unwrap(),
        )
        .unwrap();
        let sender = harness.inputs.get_mut("input").unwrap();
        sender.send(StreamMessage::data(external)).await.unwrap();
        sender.send(StreamMessage::end_of_input()).await.unwrap();

        let report = harness.supervisor.join_all().await;

        assert!(report.errors.is_empty(), "{report:?}");
        assert_eq!(
            harness.outputs[0].recv().await.unwrap().unwrap().kind(),
            StreamMessageKind::Data
        );
        assert_eq!(
            harness.outputs[0].recv().await.unwrap().unwrap().kind(),
            StreamMessageKind::EndOfInput
        );
        assert!(!harness.progress.snapshot().datafusion_runtime_created);
    }
}
#[cfg(feature = "benchmark-internals")]
#[path = "operator_task/benchmark_replay.rs"]
pub(crate) mod benchmark_replay;

#[cfg(test)]
mod indicator_error_tests {
    use super::{CompiledStreamOperator, indicator_error};
    use crate::{
        CalcFlowError, runtime::streaming::failure::indicator_diagnostic::tests::operator,
    };

    #[test]
    fn only_actual_builtin_indicator_tasks_receive_numerical_evidence() {
        let error = CalcFlowError::InvalidArgument {
            field: "high".into(),
            message: r#"rolling node "features", ordered position 0: must be greater than or equal to low"#.into(),
        };
        let builtin = CompiledStreamOperator::Rolling(operator(true));
        assert!(indicator_error("features", &builtin, &error).is_some());
        let external = CompiledStreamOperator::External(Box::new(operator(true)));
        assert!(indicator_error("features", &external, &error).is_none());
        let legacy = CompiledStreamOperator::Rolling(operator(false));
        assert!(indicator_error("features", &legacy, &error).is_none());
    }
}
