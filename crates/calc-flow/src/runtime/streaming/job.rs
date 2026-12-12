mod asof;
mod distinct;
mod finality;
mod order;

use std::{
    collections::{BTreeMap, BTreeSet, btree_map::Entry},
    fmt,
    future::Future,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

use async_trait::async_trait;
use futures::{FutureExt, future::BoxFuture};

#[cfg(test)]
use super::runner::{CheckpointMetrics, RunnerLifecycleProbe};
use super::{
    StreamJobContext,
    progress::{PreparedStreamJob, StreamProgressRuntimeConfig, prepare_stream_job},
    projection::JobStatus,
    runner::{
        ContinuousJob, ContinuousJobOutcome, ContinuousJobState, ContinuousRunner,
        runner_shutdown_failure,
    },
    source_task::{
        SourceBinding, SourceCapabilities, SourceDeliveryCapability, validate_source_capabilities,
    },
};
use crate::{
    Batch, BatchKind, CalcFlowError, CheckpointManifest, DeliveryGuarantee, EdgeBudget, Epoch,
    JsonMap, Result, RetentionClass, SinkDeliveryManifest, StreamExecutionPlan,
    json::validate_portable_identifier,
    pipeline::{RuntimeProducer, RuntimeStreamNode, StreamRuntimePlanParts},
};

pub(crate) struct NamedSourceBinding {
    pub(crate) binding_id: String,
    pub(crate) binding: SourceBinding,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct StableSinkId(String);

impl StableSinkId {
    pub(crate) fn new(value: impl Into<String>) -> Result<Self> {
        Self::new_at_field(value, "sink.id")
    }

    fn new_at_field(value: impl Into<String>, field: &str) -> Result<Self> {
        let value = value.into();
        validate_portable_identifier(field, &value)?;
        Ok(Self(value))
    }

    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for StableSinkId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[cfg(test)]
impl From<&str> for StableSinkId {
    fn from(value: &str) -> Self {
        Self::new(value).expect("test sink IDs must be portable")
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum SinkCapability {
    Ordinary,
    EpochIdempotent {
        mechanism: String,
        retention: RetentionClass,
    },
    Transactional,
}

impl SinkCapability {
    pub(crate) fn into_manifest(self) -> SinkDeliveryManifest {
        match self {
            Self::Ordinary => SinkDeliveryManifest::Ordinary,
            Self::EpochIdempotent {
                mechanism,
                retention,
            } => SinkDeliveryManifest::EpochIdempotent {
                mechanism,
                retention,
            },
            Self::Transactional => SinkDeliveryManifest::Transactional,
        }
    }
}

#[async_trait]
pub(crate) trait OrdinaryStreamSink: Send {
    async fn open(&mut self) -> Result<()>;
    async fn write(&mut self, batch: &Batch) -> Result<()>;
    async fn close(&mut self) -> Result<()>;
}

#[async_trait]
pub(crate) trait TransactionalStreamSink: Send {
    fn set_checkpoint_lineage(&mut self, _identity: [u8; 16]) {}
    async fn open(&mut self) -> Result<()>;
    async fn settle_open(&mut self) -> Result<()> {
        Ok(())
    }
    async fn begin_epoch(&mut self, epoch: Epoch) -> Result<()>;
    async fn write(&mut self, batch: &Batch) -> Result<()>;
    async fn pre_commit(&mut self, epoch: Epoch) -> Result<JsonMap>;
    async fn pre_commit_segments(&mut self, _epoch: Epoch) -> Result<BTreeMap<String, Vec<u8>>> {
        Ok(BTreeMap::new())
    }
    async fn commit(&mut self, epoch: Epoch, state: &JsonMap) -> Result<()>;
    async fn abort(&mut self, epoch: Epoch, state: Option<&JsonMap>) -> Result<()>;
    async fn recover(&mut self, manifest: &CheckpointManifest) -> Result<()>;
    async fn recover_with_segments(
        &mut self,
        manifest: &CheckpointManifest,
        segments: BTreeMap<String, Vec<u8>>,
    ) -> Result<()> {
        if !segments.is_empty() {
            return Err(CalcFlowError::CheckpointMismatch {
                message: "sink implementation does not accept committed state segments".into(),
            });
        }
        self.recover(manifest).await
    }
    async fn recover_scoped(&mut self, _recovery: crate::SinkRecovery) -> Result<()> {
        Err(CalcFlowError::CheckpointMismatch {
            message: "sink implementation does not accept scoped v4 recovery".into(),
        })
    }
    async fn close(&mut self) -> Result<()>;
}

enum SinkImplementation {
    Ordinary(Box<dyn OrdinaryStreamSink>),
    Transactional(Box<dyn TransactionalStreamSink>),
}

pub(crate) struct OrdinarySinkBinding {
    sink: SinkImplementation,
    capability: SinkCapability,
}

impl OrdinarySinkBinding {
    pub(super) fn set_checkpoint_lineage(&mut self, identity: [u8; 16]) {
        if let SinkImplementation::Transactional(sink) = &mut self.sink {
            sink.set_checkpoint_lineage(identity);
        }
    }

    pub(crate) fn new(sink: Box<dyn OrdinaryStreamSink>) -> Self {
        Self {
            sink: SinkImplementation::Ordinary(sink),
            capability: SinkCapability::Ordinary,
        }
    }

    pub(crate) fn new_transactional(sink: Box<dyn TransactionalStreamSink>) -> Self {
        Self {
            sink: SinkImplementation::Transactional(sink),
            capability: SinkCapability::Transactional,
        }
    }

    pub(crate) fn new_epoch_idempotent(
        sink: Box<dyn TransactionalStreamSink>,
        mechanism: &str,
        retention: RetentionClass,
    ) -> Result<Self> {
        validate_portable_identifier("sink.delivery.mechanism", mechanism)?;
        Ok(Self {
            sink: SinkImplementation::Transactional(sink),
            capability: SinkCapability::EpochIdempotent {
                mechanism: mechanism.into(),
                retention,
            },
        })
    }

    pub(crate) fn capability(&self) -> SinkCapability {
        self.capability.clone()
    }

    pub(crate) fn is_ordinary(&self) -> bool {
        matches!(self.capability, SinkCapability::Ordinary)
    }

    pub(crate) async fn open(&mut self) -> Result<()> {
        match &mut self.sink {
            SinkImplementation::Ordinary(sink) => sink.open().await,
            SinkImplementation::Transactional(sink) => sink.open().await,
        }
    }

    pub(crate) async fn settle_open(&mut self) -> Result<()> {
        match &mut self.sink {
            SinkImplementation::Ordinary(_) => Ok(()),
            SinkImplementation::Transactional(sink) => sink.settle_open().await,
        }
    }

    pub(crate) async fn write(&mut self, batch: &Batch) -> Result<()> {
        match &mut self.sink {
            SinkImplementation::Ordinary(sink) => sink.write(batch).await,
            SinkImplementation::Transactional(sink) => sink.write(batch).await,
        }
    }

    pub(crate) async fn close(&mut self) -> Result<()> {
        match &mut self.sink {
            SinkImplementation::Ordinary(sink) => sink.close().await,
            SinkImplementation::Transactional(sink) => sink.close().await,
        }
    }

    pub(crate) async fn begin_epoch(&mut self, epoch: Epoch) -> Result<()> {
        self.transactional_mut("begin_epoch")?
            .begin_epoch(epoch)
            .await
    }

    pub(crate) async fn pre_commit(&mut self, epoch: Epoch) -> Result<JsonMap> {
        self.transactional_mut("pre_commit")?
            .pre_commit(epoch)
            .await
    }

    pub(crate) async fn pre_commit_segments(
        &mut self,
        epoch: Epoch,
    ) -> Result<BTreeMap<String, Vec<u8>>> {
        self.transactional_mut("pre_commit_segments")?
            .pre_commit_segments(epoch)
            .await
    }

    pub(crate) async fn commit(&mut self, epoch: Epoch, state: &JsonMap) -> Result<()> {
        self.transactional_mut("commit")?.commit(epoch, state).await
    }

    pub(crate) async fn abort(&mut self, epoch: Epoch, state: Option<&JsonMap>) -> Result<()> {
        self.transactional_mut("abort")?.abort(epoch, state).await
    }

    pub(crate) async fn recover(&mut self, manifest: &CheckpointManifest) -> Result<()> {
        self.transactional_mut("recover")?.recover(manifest).await
    }

    pub(crate) async fn recover_with_segments(
        &mut self,
        manifest: &CheckpointManifest,
        segments: BTreeMap<String, Vec<u8>>,
    ) -> Result<()> {
        self.transactional_mut("recover")?
            .recover_with_segments(manifest, segments)
            .await
    }

    pub(crate) async fn recover_scoped(&mut self, recovery: crate::SinkRecovery) -> Result<()> {
        self.transactional_mut("recover")?
            .recover_scoped(recovery)
            .await
    }

    fn transactional_mut(&mut self, operation: &str) -> Result<&mut dyn TransactionalStreamSink> {
        match &mut self.sink {
            SinkImplementation::Transactional(sink) => Ok(sink.as_mut()),
            SinkImplementation::Ordinary(_) => Err(CalcFlowError::InvalidArgument {
                field: "sink.delivery".into(),
                message: format!("ordinary sink does not support {operation}"),
            }),
        }
    }
}

pub(crate) struct NamedSinkBinding {
    pub(crate) output_id: String,
    pub(crate) sink_id: String,
    pub(crate) binding: OrdinarySinkBinding,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum M2DeliveryMode {
    ProcessLocalOrdered,
}

pub(crate) struct ContinuousJobSpec {
    pub(crate) context: StreamJobContext,
    pub(crate) plan: StreamExecutionPlan,
    pub(crate) sources: Vec<NamedSourceBinding>,
    pub(crate) sinks: Vec<NamedSinkBinding>,
    pub(crate) edge_budget: EdgeBudget,
    pub(crate) delivery_mode: M2DeliveryMode,
    pub(crate) static_inputs: crate::static_input::PreparedStaticInputs,
}

type OwningJobCompletion = futures::future::Shared<BoxFuture<'static, Arc<ContinuousJobOutcome>>>;

struct OwningJobOwner {
    completion: OwningJobCompletion,
    #[cfg(test)]
    runner: RunnerLifecycleProbe,
}

impl OwningJobOwner {
    fn wait(&self) -> OwningJobCompletion {
        self.completion.clone()
    }

    #[cfg(test)]
    fn is_terminal(&self) -> bool {
        self.completion.peek().is_some()
    }
}

/// Crate-private owning handle for one continuous job and its runner reaper.
pub(crate) struct OwningContinuousJob {
    job: ContinuousJob,
    owner: Arc<OwningJobOwner>,
}

impl fmt::Debug for OwningContinuousJob {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OwningContinuousJob")
            .field("job_id", &self.id())
            .field("state", &self.state())
            .finish_non_exhaustive()
    }
}

impl OwningContinuousJob {
    pub(crate) fn new(job: ContinuousJob, mut runner: ContinuousRunner) -> Self {
        #[cfg(test)]
        let runner_probe = runner.lifecycle_probe();
        let terminal = job.wait();
        let completion = async move {
            let mut outcome = terminal.await;
            if let Err(error) = runner.shutdown().await {
                Arc::make_mut(&mut outcome)
                    .errors
                    .push(runner_shutdown_failure(error));
            }
            outcome
        }
        .boxed()
        .shared();
        let owner = Arc::new(OwningJobOwner {
            completion,
            #[cfg(test)]
            runner: runner_probe,
        });
        Self { job, owner }
    }

    pub(crate) fn id(&self) -> u64 {
        self.job.id()
    }

    pub(crate) fn status(&self) -> JobStatus {
        self.job.public_status()
    }

    #[cfg(test)]
    pub(crate) fn status_with_checkpoint_metrics_for_test(&self) -> (JobStatus, CheckpointMetrics) {
        self.job.status_with_checkpoint_metrics_for_test()
    }

    pub(crate) fn stream_join_status(&self) -> BTreeMap<String, crate::StreamJoinStatus> {
        self.job.stream_join_status()
    }

    pub(crate) fn stream_asof_join_status(&self) -> BTreeMap<String, crate::StreamAsofJoinStatus> {
        self.job.stream_asof_join_status()
    }

    pub(crate) fn rolling_metrics(&self) -> BTreeMap<String, crate::RollingMetrics> {
        self.job.rolling_metrics()
    }

    pub(crate) async fn trigger_checkpoint(&self) -> Result<Epoch> {
        match self.job.trigger_checkpoint().await {
            Ok(epoch) => Ok(epoch),
            Err(error) => {
                let status = self.job.status();
                Err(CalcFlowError::Streaming(
                    super::projection::project_manual_checkpoint_error(
                        self.id(),
                        &error,
                        status.checkpoint.as_ref(),
                    ),
                ))
            }
        }
    }

    pub(crate) fn public_outcome(
        &self,
        outcome: &ContinuousJobOutcome,
    ) -> super::projection::JobOutcome {
        let status = self.job.status();
        super::projection::project_job_outcome(self.id(), outcome, status.checkpoint.as_ref(), None)
    }

    pub(crate) fn state(&self) -> ContinuousJobState {
        self.job.state()
    }

    pub(crate) fn wait(&self) -> OwningOutcomeObserver {
        OwningOutcomeObserver::new(self.owner.wait())
    }

    pub(crate) fn shutdown(&self) -> OwningOutcomeObserver {
        drop(self.job.shutdown());
        self.wait()
    }

    pub(crate) fn cancel(&self) -> OwningOutcomeObserver {
        drop(self.job.cancel());
        self.wait()
    }

    #[cfg(test)]
    pub(crate) fn owner_settled_for_test(&self) -> bool {
        self.owner.is_terminal()
    }

    #[cfg(test)]
    pub(crate) fn runner_probe_for_test(&self) -> RunnerLifecycleProbe {
        self.owner.runner.clone()
    }

    #[cfg(test)]
    pub(crate) fn checkpoint_failure_count_for_test(&self) -> u64 {
        self.job.status().metrics.checkpoints.failed
    }
}

pub(crate) struct OwningOutcomeObserver {
    inner: Pin<Box<dyn Future<Output = Arc<ContinuousJobOutcome>> + Send>>,
}

impl OwningOutcomeObserver {
    fn new(completion: OwningJobCompletion) -> Self {
        Self {
            inner: Box::pin(completion),
        }
    }
}

impl Future for OwningOutcomeObserver {
    type Output = Arc<ContinuousJobOutcome>;

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        self.inner.as_mut().poll(context)
    }
}

pub(crate) struct ValidatedOrdinarySink {
    pub(crate) sink_id: StableSinkId,
    pub(crate) binding: OrdinarySinkBinding,
}

pub(crate) struct ValidatedContinuousJob {
    pub(crate) context: StreamJobContext,
    pub(crate) plan: StreamRuntimePlanParts,
    pub(crate) morsel_worker_limit: Option<usize>,
    pub(crate) sources: BTreeMap<String, SourceBinding>,
    pub(crate) sinks: BTreeMap<String, Vec<ValidatedOrdinarySink>>,
    pub(crate) progress: PreparedStreamJob,
    pub(crate) delivery_mode: M2DeliveryMode,
    pub(crate) delivery_proofs: BTreeMap<String, OutputDeliveryProof>,
    pub(crate) static_inputs: crate::static_input::PreparedStaticInputs,
}

pub(crate) struct OutputDeliveryProof {
    pub(crate) output_id: String,
    pub(crate) requested: DeliveryGuarantee,
    pub(crate) effective: DeliveryGuarantee,
    pub(crate) reachable_sources: BTreeSet<String>,
    pub(crate) reachable_operators: BTreeSet<String>,
    pub(crate) sink_mechanisms: BTreeMap<String, SinkDeliveryManifest>,
}

/// Consumes and validates the complete job before any lifecycle work begins.
pub(crate) fn preflight_job(spec: ContinuousJobSpec) -> Result<ValidatedContinuousJob> {
    let ContinuousJobSpec {
        context,
        plan,
        sources,
        sinks,
        edge_budget,
        delivery_mode,
        static_inputs,
    } = spec;
    let mut plan = plan.into_runtime_parts(edge_budget)?;
    let window_partitioning = validate_job_plan(&plan, &context, &sinks)?;
    let (validated_sources, progress) = validate_sources(&plan, sources)?;
    asof::validate_progress(&plan, &progress)?;
    {
        let mut window_columns = finality::WindowColumnMappings::new();
        distinct::validate_progress(&plan, &validated_sources, &progress, &mut window_columns)?;
        order::validate_progress(&plan, &validated_sources, &progress, &mut window_columns)?;
    }
    let validated_sinks = validate_sinks(&plan, sinks)?;
    validate_state_owner_ids(&plan, &validated_sinks)?;
    let delivery_proofs =
        validate_delivery_requirements(&plan, &validated_sources, &validated_sinks)?;
    let morsel_worker_limit = window_partitioning.and_then(|window| window.activate(&mut plan));

    Ok(ValidatedContinuousJob {
        context,
        plan,
        morsel_worker_limit,
        sources: validated_sources,
        sinks: validated_sinks,
        progress,
        delivery_mode,
        delivery_proofs,
        static_inputs,
    })
}

fn validate_job_plan(
    plan: &StreamRuntimePlanParts,
    context: &StreamJobContext,
    sinks: &[NamedSinkBinding],
) -> Result<Option<crate::operator::PreparedWindowPartitioning>> {
    validate_runtime_id(&plan.name, "plan.name")?;
    validate_context_fingerprint(context, plan)?;
    validate_runtime_topology(plan)?;
    crate::operator::configure_window_partitioning(
        plan,
        context,
        matches!(sinks, [sink] if sink.binding.is_ordinary()),
    )
}

fn validate_state_owner_ids(
    plan: &StreamRuntimePlanParts,
    sinks: &BTreeMap<String, Vec<ValidatedOrdinarySink>>,
) -> Result<()> {
    let operator_ids = plan
        .nodes
        .iter()
        .map(|node| node.operator_id.as_str())
        .collect::<BTreeSet<_>>();
    if let Some(sink_id) = sinks
        .values()
        .flatten()
        .map(|sink| sink.sink_id.as_str())
        .find(|sink_id| operator_ids.contains(sink_id))
    {
        return Err(CalcFlowError::InvalidArgument {
            field: format!("sinks.{sink_id}"),
            message: "sink ID must not share the state namespace of an operator".into(),
        });
    }
    Ok(())
}

fn validate_context_fingerprint(
    context: &StreamJobContext,
    plan: &StreamRuntimePlanParts,
) -> Result<()> {
    if context.fingerprint() == plan.fingerprint {
        return Ok(());
    }
    Err(CalcFlowError::InvalidArgument {
        field: "context.fingerprint".into(),
        message: "must match the consumed stream plan fingerprint".into(),
    })
}

fn validate_delivery_requirements(
    plan: &StreamRuntimePlanParts,
    sources: &BTreeMap<String, SourceBinding>,
    sinks: &BTreeMap<String, Vec<ValidatedOrdinarySink>>,
) -> Result<BTreeMap<String, OutputDeliveryProof>> {
    let mut proofs = BTreeMap::new();
    for output_id in plan.sink_routes.keys() {
        let requested = plan
            .requirements
            .delivery
            .get(output_id)
            .copied()
            .unwrap_or(DeliveryGuarantee::AtLeastOnce);
        let mut proof = output_delivery_proof(plan, output_id, requested, sinks)?;
        let source_is_best_effort = proof.reachable_sources.iter().any(|source_id| {
            sources[source_id].sampled_delivery() == SourceDeliveryCapability::Lossy
                || !sources[source_id].sampled_capabilities().replayable
        });
        if requested == DeliveryGuarantee::BestEffort || source_is_best_effort {
            proof.effective = DeliveryGuarantee::BestEffort;
        }
        if requested != DeliveryGuarantee::ExactlyOnce {
            proofs.insert(output_id.clone(), proof);
            continue;
        }
        let field = format!("requirements.delivery.{}", proof.output_id);
        if let Some(source_id) = proof.reachable_sources.iter().find(|source_id| {
            sources[*source_id].sampled_delivery() == SourceDeliveryCapability::Lossy
        }) {
            return Err(CalcFlowError::InvalidArgument {
                field,
                message: format!("source {source_id:?} has lossy delivery"),
            });
        }
        if let Some(source_id) = proof
            .reachable_sources
            .iter()
            .find(|source_id| !sources[*source_id].sampled_capabilities().replayable)
        {
            return Err(CalcFlowError::InvalidArgument {
                field,
                message: format!("source {source_id:?} cannot replay from an exact cursor"),
            });
        }
        if let Some(operator_id) = proof.reachable_operators.iter().find(|operator_id| {
            plan.nodes
                .iter()
                .find(|node| node.node_id.as_str() == operator_id.as_str())
                .is_none_or(|node| !node.checkpoint_capability.supports_deterministic_restore())
        }) {
            return Err(CalcFlowError::InvalidArgument {
                field,
                message: format!(
                    "operator {operator_id:?} has no proven deterministic checkpoint/restore capability"
                ),
            });
        }
        for (sink_id, mechanism) in &proof.sink_mechanisms {
            match mechanism {
                SinkDeliveryManifest::Transactional
                | SinkDeliveryManifest::EpochIdempotent {
                    retention: RetentionClass::Unbounded,
                    ..
                } => {}
                SinkDeliveryManifest::EpochIdempotent {
                    mechanism,
                    retention: RetentionClass::Bounded,
                } => {
                    return Err(CalcFlowError::InvalidArgument {
                        field,
                        message: format!(
                            "sink {sink_id:?} mechanism {mechanism:?} has bounded retention"
                        ),
                    });
                }
                SinkDeliveryManifest::Ordinary => {
                    return Err(CalcFlowError::InvalidArgument {
                        field,
                        message: format!("sink {sink_id:?} is not transactional"),
                    });
                }
            }
        }
        proofs.insert(output_id.clone(), proof);
    }
    Ok(proofs)
}

fn output_delivery_proof(
    plan: &StreamRuntimePlanParts,
    output_id: &str,
    requested: DeliveryGuarantee,
    sinks: &BTreeMap<String, Vec<ValidatedOrdinarySink>>,
) -> Result<OutputDeliveryProof> {
    let route = plan
        .sink_routes
        .get(output_id)
        .ok_or_else(|| CalcFlowError::Internal {
            message: format!("delivery proof output {output_id:?} has no runtime route"),
        })?;
    let nodes = plan
        .nodes
        .iter()
        .map(|node| (node.node_id.as_str(), node))
        .collect::<BTreeMap<_, _>>();
    let mut pending_edges = vec![route.edge_id.clone()];
    let mut visited_edges = BTreeSet::new();
    let mut reachable_sources = BTreeSet::new();
    let mut reachable_operators = BTreeSet::new();
    while let Some(edge_id) = pending_edges.pop() {
        if !visited_edges.insert(edge_id.clone()) {
            continue;
        }
        let edge = &plan.edges[&edge_id];
        match &edge.producer {
            RuntimeProducer::Source { binding_id } => {
                reachable_sources.insert(binding_id.clone());
            }
            RuntimeProducer::Node { node_id, .. } => {
                if reachable_operators.insert(node_id.clone()) {
                    pending_edges.extend(nodes[node_id.as_str()].ingress_edges.values().cloned());
                }
            }
        }
    }
    let sink_mechanisms = sinks[output_id]
        .iter()
        .map(|sink| {
            (
                sink.sink_id.to_string(),
                sink.binding.capability().into_manifest(),
            )
        })
        .collect();
    Ok(OutputDeliveryProof {
        output_id: output_id.into(),
        requested,
        effective: requested,
        reachable_sources,
        reachable_operators,
        sink_mechanisms,
    })
}

fn validate_sources(
    plan: &StreamRuntimePlanParts,
    sources: Vec<NamedSourceBinding>,
) -> Result<(BTreeMap<String, SourceBinding>, PreparedStreamJob)> {
    let mut validated = BTreeMap::new();
    for named in sources {
        let (binding_id, binding) = validate_source(plan, named)?;
        match validated.entry(binding_id) {
            Entry::Vacant(entry) => {
                entry.insert(binding);
            }
            Entry::Occupied(entry) => return Err(duplicate_source(entry.key())),
        }
    }
    if let Some(binding_id) = plan
        .source_routes
        .keys()
        .find(|binding_id| !validated.contains_key(*binding_id))
    {
        return Err(missing_source(binding_id));
    }
    let specs = plan
        .source_routes
        .keys()
        .map(|binding_id| {
            validated
                .get(binding_id)
                .expect("missing sources were rejected above")
                .progress_spec(binding_id)
        })
        .collect::<Result<Vec<_>>>()?;
    let distinct_fingerprint = distinct::fingerprint(plan, &validated)?;
    let distinct_fingerprint = order::fingerprint(plan, &validated, &distinct_fingerprint)?;
    let progress = prepare_stream_job(
        &distinct_fingerprint,
        &specs,
        StreamProgressRuntimeConfig::default(),
    )?;
    for prepared in progress.bindings.iter().cloned() {
        validated
            .get_mut(prepared.identity.as_str())
            .expect("prepared bindings were built from validated sources")
            .install_prepared_progress(prepared);
    }
    Ok((validated, progress))
}

fn validate_source(
    plan: &StreamRuntimePlanParts,
    mut named: NamedSourceBinding,
) -> Result<(String, SourceBinding)> {
    let field = format!("sources.{}", named.binding_id);
    validate_runtime_id(&named.binding_id, &field)?;
    let route = plan.source_routes.get(&named.binding_id).ok_or_else(|| {
        CalcFlowError::InvalidArgument {
            field,
            message: "binding does not match a compiled external input".into(),
        }
    })?;
    named.binding.bind_resume_cursor(&named.binding_id)?;
    let edge = &plan.edges[&route.edge_id];
    let capabilities = named.binding.sample_capabilities_once();
    if plan.nodes.iter().any(|node| {
        node.node_id == route.target.node_id
            && matches!(&node.operator, crate::pipeline::CompiledStreamOperator::SnapshotSql(operator) if operator.is_aligned())
    }) && (!capabilities.replayable || named.binding.sampled_delivery() == SourceDeliveryCapability::Lossy)
    {
        return Err(CalcFlowError::InvalidArgument {
            field: format!("sources.{}.capabilities", named.binding_id),
            message: "aligned_snapshot_sql requires a lossless source with exact replay".into(),
        });
    }
    validate_source_schema(
        &named.binding_id,
        named.binding.sampled_declared_schema(),
        route,
    )?;
    validate_source_budget(
        &named.binding_id,
        capabilities,
        edge.budget,
        &edge.stable_id,
    )?;
    Ok((named.binding_id, named.binding))
}

fn validate_source_schema(
    binding_id: &str,
    declared: &super::progress::DeclaredSchema,
    route: &crate::pipeline::RuntimeSourceRoute,
) -> Result<()> {
    let field = format!("sources.{binding_id}.capabilities.declared_schema");
    match (route.expected_kind, &route.expected_schema, declared) {
        (BatchKind::Array, _, super::progress::DeclaredSchema::Known(_)) => {
            Err(CalcFlowError::InvalidArgument {
                field,
                message: "array source cannot declare an Arrow schema".into(),
            })
        }
        (BatchKind::Table, Some(expected), super::progress::DeclaredSchema::Known(actual))
            if actual.as_ref() != expected.as_ref() =>
        {
            Err(CalcFlowError::InvalidArgument {
                field,
                message: "declared Arrow schema does not match the compiled ingress schema".into(),
            })
        }
        _ => Ok(()),
    }
}

fn validate_source_budget(
    binding_id: &str,
    capabilities: SourceCapabilities,
    budget: EdgeBudget,
    edge_id: &str,
) -> Result<()> {
    validate_source_capabilities(binding_id, capabilities)?;
    if capabilities.max_batch_rows <= budget.max_rows
        && capabilities.max_batch_bytes <= budget.max_bytes
    {
        return Ok(());
    }
    Err(CalcFlowError::SourceBudgetExceeded {
        source_id: binding_id.into(),
        edge: edge_id.into(),
        max_batch_rows: capabilities.max_batch_rows,
        max_batch_bytes: capabilities.max_batch_bytes,
        max_rows: budget.max_rows,
        max_bytes: budget.max_bytes,
    })
}

fn duplicate_source(binding_id: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: format!("sources.{binding_id}"),
        message: "binding is configured more than once".into(),
    }
}

fn missing_source(binding_id: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: format!("sources.{binding_id}"),
        message: format!("missing binding for external input {binding_id}"),
    }
}

fn validate_sinks(
    plan: &StreamRuntimePlanParts,
    sinks: Vec<NamedSinkBinding>,
) -> Result<BTreeMap<String, Vec<ValidatedOrdinarySink>>> {
    let mut validated = BTreeMap::<String, Vec<ValidatedOrdinarySink>>::new();
    let mut sink_outputs = BTreeMap::<StableSinkId, String>::new();
    for named in sinks {
        let (output_id, sink) = validate_sink(plan, named)?;
        match sink_outputs.entry(sink.sink_id.clone()) {
            Entry::Vacant(entry) => {
                entry.insert(output_id.clone());
            }
            Entry::Occupied(entry) if entry.get() == &output_id => {
                return Err(duplicate_sink(&output_id, sink.sink_id.as_str()));
            }
            Entry::Occupied(entry) => {
                return Err(sink_bound_to_multiple_outputs(
                    sink.sink_id.as_str(),
                    entry.get(),
                    &output_id,
                ));
            }
        }
        validated.entry(output_id).or_default().push(sink);
    }
    if let Some(output_id) = plan
        .sink_routes
        .keys()
        .find(|output_id| validated.get(*output_id).is_none_or(Vec::is_empty))
    {
        return Err(missing_sink(output_id));
    }
    Ok(validated)
}

fn validate_sink(
    plan: &StreamRuntimePlanParts,
    named: NamedSinkBinding,
) -> Result<(String, ValidatedOrdinarySink)> {
    validate_runtime_id(&named.output_id, &format!("sinks.{}", named.output_id))?;
    let sink_id =
        StableSinkId::new_at_field(named.sink_id, &format!("sinks.{}.id", named.output_id))?;
    if !plan.sink_routes.contains_key(&named.output_id) {
        return Err(CalcFlowError::InvalidArgument {
            field: format!("sinks.{}", named.output_id),
            message: "route does not match a compiled external output".into(),
        });
    }
    Ok((
        named.output_id,
        ValidatedOrdinarySink {
            sink_id,
            binding: named.binding,
        },
    ))
}

fn duplicate_sink(output_id: &str, sink_id: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: format!("sinks.{output_id}.{sink_id}"),
        message: "sink is configured more than once".into(),
    }
}

fn sink_bound_to_multiple_outputs(
    sink_id: &str,
    previous_output: &str,
    output_id: &str,
) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: format!("sinks.{sink_id}"),
        message: format!(
            "sink ID is bound to more than one output: {previous_output:?} and {output_id:?}"
        ),
    }
}

fn missing_sink(output_id: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: format!("sinks.{output_id}"),
        message: "external output requires at least one ordinary sink".into(),
    }
}

fn validate_runtime_topology(plan: &StreamRuntimePlanParts) -> Result<()> {
    let mut operator_ids = BTreeSet::new();
    for node in &plan.nodes {
        let operator_id = node.operator_id.as_str();
        validate_portable_identifier(&format!("operators.{operator_id}"), operator_id)?;
        if !operator_ids.insert(operator_id) {
            return Err(CalcFlowError::InvalidArgument {
                field: format!("operators.{operator_id}"),
                message: "operator ID is configured more than once".into(),
            });
        }
        if operator_id != node.node_id {
            return Err(CalcFlowError::InvalidArgument {
                field: format!("operators.{operator_id}"),
                message: format!("operator ID must match node ID {:?}", node.node_id),
            });
        }
        validate_node_ingresses(plan, node)?;
        validate_node_outputs(plan, node)?;
    }
    Ok(())
}

fn static_ingress(
    plan: &StreamRuntimePlanParts,
    node: &RuntimeStreamNode,
    port: &str,
) -> Result<bool> {
    let Some(name) = plan
        .static_input_ports
        .get(&node.node_id)
        .and_then(|ports| ports.get(port))
    else {
        return Ok(false);
    };
    if !plan.static_input_ids.contains(name) {
        return Err(CalcFlowError::Internal {
            message: "static ingress projection lacks its physical declaration".into(),
        });
    }
    Ok(true)
}

fn validate_node_ingresses(plan: &StreamRuntimePlanParts, node: &RuntimeStreamNode) -> Result<()> {
    for ingress in node.input_ports.keys() {
        if static_ingress(plan, node, ingress)? {
            continue;
        }
        let edge_id = node
            .ingress_edges
            .get(ingress)
            .ok_or_else(|| CalcFlowError::Internal {
                message: format!(
                    "runtime node {:?} ingress {:?} has no compiled edge",
                    node.node_id, ingress
                ),
            })?;
        if !plan.edges.contains_key(edge_id) {
            return Err(CalcFlowError::Internal {
                message: format!(
                    "runtime node {:?} ingress {:?} names missing edge {:?}",
                    node.node_id, ingress, edge_id
                ),
            });
        }
    }
    Ok(())
}

fn validate_node_outputs(plan: &StreamRuntimePlanParts, node: &RuntimeStreamNode) -> Result<()> {
    for output in node.output_ports.keys() {
        let edge_ids = node
            .output_edges
            .get(output)
            .ok_or_else(|| CalcFlowError::Internal {
                message: format!(
                    "runtime node {:?} output {:?} has no compiled edge",
                    node.node_id, output
                ),
            })?;
        if edge_ids.is_empty()
            || edge_ids
                .iter()
                .any(|edge_id| !plan.edges.contains_key(edge_id))
        {
            return Err(CalcFlowError::Internal {
                message: format!(
                    "runtime node {:?} output {:?} has invalid compiled routes",
                    node.node_id, output
                ),
            });
        }
    }
    Ok(())
}

fn validate_runtime_id(value: &str, field: &str) -> Result<()> {
    if value.trim().is_empty() || value.contains('\0') {
        return Err(CalcFlowError::InvalidArgument {
            field: field.into(),
            message: "must be non-empty, non-whitespace, and contain no NUL".into(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn source_budget_diagnostics_report_declared_limits() {
        let error = super::validate_source_budget(
            "warehouse.primary",
            SourceCapabilities {
                replayable: false,
                max_batch_rows: 2,
                max_batch_bytes: 17,
            },
            EdgeBudget::new(1, 16).unwrap(),
            "private://edge-diagnostic-sentinel",
        )
        .unwrap_err();
        let projected =
            crate::runtime::streaming::projection::project_public_error(Some(7), &error);
        assert_eq!(projected.component_id(), Some("warehouse.primary"));
        for detail in [
            "max_batch_rows=2",
            "max_batch_bytes=17",
            "edge_max_rows=1",
            "edge_max_bytes=16",
        ] {
            assert!(projected.message().contains(detail), "{projected:?}");
        }
        assert!(!format!("{projected:?}").contains("private://"));

        let invalid_identity = super::validate_source_budget(
            "private://source-diagnostic-sentinel",
            SourceCapabilities {
                replayable: false,
                max_batch_rows: 2,
                max_batch_bytes: 17,
            },
            EdgeBudget::new(1, 16).unwrap(),
            "private://edge-diagnostic-sentinel",
        )
        .unwrap_err();
        let projected =
            crate::runtime::streaming::projection::project_public_error(Some(7), &invalid_identity);
        assert_eq!(projected.component_id(), None);
        assert!(!format!("{projected:?}").contains("private://"));
    }

    use std::{
        collections::BTreeMap,
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
    };

    use async_trait::async_trait;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};

    use super::{
        ContinuousJobSpec, M2DeliveryMode, NamedSinkBinding, NamedSourceBinding,
        OrdinarySinkBinding, OrdinaryStreamSink, SinkCapability, StableSinkId,
        TransactionalStreamSink, preflight_job,
    };
    use crate::{
        Batch, BatchKind, CalcFlowError, CancellationToken, EdgeBudget, JsonMap, PipelineBuilder,
        Port, Result, RetentionClass, StreamJobContext, StreamOperator, StreamRequirements,
        UdfRegistry, UnionOperator,
        runtime::streaming::{
            context::StreamTaskKind,
            progress::DeclaredSchema,
            source_task::{
                Cursor, SourceBinding, SourceCapabilities, SourceDeliveryCapability, SourceEvent,
                StreamSource,
            },
        },
    };

    fn context(cancellation: CancellationToken) -> StreamJobContext {
        StreamJobContext::new(42, "fingerprint", JsonMap::new(), None, cancellation)
    }

    #[test]
    fn stable_sink_id_is_portable_and_round_trips_without_output_identity() {
        let sink_id = StableSinkId::new("warehouse.primary").unwrap();

        assert_eq!(sink_id.as_str(), "warehouse.primary");
        assert!(StableSinkId::new("warehouse primary").is_err());
        assert!(StableSinkId::new("").is_err());
    }

    #[test]
    fn sink_capability_is_fixed_by_the_binding_constructor() {
        let opened = Arc::new(AtomicBool::new(false));
        let ordinary = OrdinarySinkBinding::new(Box::new(ProbeSink {
            opened: Arc::clone(&opened),
        }));
        let transactional =
            OrdinarySinkBinding::new_transactional(Box::new(ProbeTransactionalSink {
                opened: Arc::clone(&opened),
            }));
        let epoch_idempotent = OrdinarySinkBinding::new_epoch_idempotent(
            Box::new(ProbeTransactionalSink { opened }),
            "epoch-ledger",
            RetentionClass::Unbounded,
        )
        .unwrap();

        assert_eq!(ordinary.capability(), SinkCapability::Ordinary);
        assert_eq!(transactional.capability(), SinkCapability::Transactional);
        assert_eq!(
            epoch_idempotent.capability(),
            SinkCapability::EpochIdempotent {
                mechanism: "epoch-ledger".into(),
                retention: RetentionClass::Unbounded,
            }
        );
    }

    struct ProbeSink {
        opened: Arc<AtomicBool>,
    }

    struct ProbeTransactionalSink {
        opened: Arc<AtomicBool>,
    }

    #[async_trait]
    impl TransactionalStreamSink for ProbeTransactionalSink {
        async fn open(&mut self) -> Result<()> {
            self.opened.store(true, Ordering::SeqCst);
            Ok(())
        }

        async fn begin_epoch(&mut self, _epoch: crate::Epoch) -> Result<()> {
            Ok(())
        }

        async fn write(&mut self, _batch: &Batch) -> Result<()> {
            Ok(())
        }

        async fn pre_commit(&mut self, _epoch: crate::Epoch) -> Result<JsonMap> {
            Ok(JsonMap::new())
        }

        async fn commit(&mut self, _epoch: crate::Epoch, _state: &JsonMap) -> Result<()> {
            Ok(())
        }

        async fn abort(&mut self, _epoch: crate::Epoch, _state: Option<&JsonMap>) -> Result<()> {
            Ok(())
        }

        async fn recover(&mut self, _manifest: &crate::CheckpointManifest) -> Result<()> {
            Ok(())
        }

        async fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    #[async_trait]
    impl OrdinaryStreamSink for ProbeSink {
        async fn open(&mut self) -> Result<()> {
            self.opened.store(true, Ordering::SeqCst);
            Ok(())
        }

        async fn write(&mut self, _batch: &Batch) -> Result<()> {
            Ok(())
        }

        async fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    struct CapabilityProbeSource {
        capability_calls: Arc<std::sync::atomic::AtomicUsize>,
        opened: Arc<AtomicBool>,
        capabilities: SourceCapabilities,
        delivery: SourceDeliveryCapability,
        declared_schema: DeclaredSchema,
    }

    #[async_trait]
    impl StreamSource for CapabilityProbeSource {
        async fn open(&mut self, _cursor: Option<Cursor>) -> Result<()> {
            self.opened.store(true, Ordering::SeqCst);
            Ok(())
        }

        async fn next(&mut self) -> Result<Option<SourceEvent>> {
            Ok(None)
        }

        async fn close(&mut self) -> Result<()> {
            Ok(())
        }

        fn capabilities(&self) -> SourceCapabilities {
            self.capability_calls.fetch_add(1, Ordering::SeqCst);
            self.capabilities
        }

        fn delivery_capability(&self) -> SourceDeliveryCapability {
            self.delivery
        }

        fn declared_schema(&self) -> DeclaredSchema {
            self.declared_schema.clone()
        }
    }

    fn union_plan_with(requirements: &StreamRequirements) -> crate::StreamExecutionPlan {
        let union = UnionOperator::new(
            "merge",
            vec![
                Port::new("left", BatchKind::Table, true, None).unwrap(),
                Port::new("right", BatchKind::Table, true, None).unwrap(),
            ],
        )
        .unwrap();
        PipelineBuilder::new("preflight")
            .unwrap()
            .add_node("merge", Box::new(union))
            .unwrap()
            .compile_stream(&UdfRegistry::new().snapshot(), requirements)
            .unwrap()
    }

    fn union_plan() -> crate::StreamExecutionPlan {
        union_plan_with(&StreamRequirements::default())
    }

    fn exact_schema_union_plan() -> crate::StreamExecutionPlan {
        let fields = || Some(vec![Field::new("value", DataType::Int64, false)]);
        let union = UnionOperator::new(
            "merge",
            vec![
                Port::new("left", BatchKind::Table, true, fields()).unwrap(),
                Port::new("right", BatchKind::Table, true, fields()).unwrap(),
            ],
        )
        .unwrap();
        PipelineBuilder::new("schema-preflight")
            .unwrap()
            .add_node("merge", Box::new(union))
            .unwrap()
            .compile_stream(
                &UdfRegistry::new().snapshot(),
                &StreamRequirements::default(),
            )
            .unwrap()
    }

    fn external_union_plan_with(requirements: &StreamRequirements) -> crate::StreamExecutionPlan {
        let union = UnionOperator::new(
            "merge",
            vec![
                Port::new("left", BatchKind::Table, true, None).unwrap(),
                Port::new("right", BatchKind::Table, true, None).unwrap(),
            ],
        )
        .unwrap();
        PipelineBuilder::new("external-preflight")
            .unwrap()
            .add_node("merge", Box::new(union) as Box<dyn StreamOperator>)
            .unwrap()
            .compile_stream(&UdfRegistry::new().snapshot(), requirements)
            .unwrap()
    }

    fn disjoint_union_plan_with(requirements: &StreamRequirements) -> crate::StreamExecutionPlan {
        let union = |name: &str| {
            UnionOperator::new(
                name,
                vec![
                    Port::new("left", BatchKind::Table, true, None).unwrap(),
                    Port::new("right", BatchKind::Table, true, None).unwrap(),
                ],
            )
            .unwrap()
        };
        PipelineBuilder::new("disjoint-preflight")
            .unwrap()
            .add_node("a", Box::new(union("a")))
            .unwrap()
            .add_node("b", Box::new(union("b")))
            .unwrap()
            .compile_stream(&UdfRegistry::new().snapshot(), requirements)
            .unwrap()
    }

    fn named_source(
        binding_id: &str,
        capabilities: SourceCapabilities,
        opened: &Arc<AtomicBool>,
    ) -> NamedSourceBinding {
        NamedSourceBinding {
            binding_id: binding_id.into(),
            binding: SourceBinding::new(
                Box::new(CapabilityProbeSource {
                    capability_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                    opened: Arc::clone(opened),
                    capabilities,
                    delivery: SourceDeliveryCapability::Lossless,
                    declared_schema: DeclaredSchema::DynamicOrUnknown,
                }),
                None,
                0,
            )
            .unwrap(),
        }
    }

    fn named_sink(output_id: &str, sink_id: &str, opened: &Arc<AtomicBool>) -> NamedSinkBinding {
        NamedSinkBinding {
            output_id: output_id.into(),
            sink_id: sink_id.into(),
            binding: OrdinarySinkBinding::new(Box::new(ProbeSink {
                opened: Arc::clone(opened),
            })),
        }
    }

    fn preflight_spec(
        plan: crate::StreamExecutionPlan,
        sources: Vec<NamedSourceBinding>,
        sinks: Vec<NamedSinkBinding>,
    ) -> ContinuousJobSpec {
        let fingerprint = plan.fingerprint().to_owned();
        ContinuousJobSpec {
            context: StreamJobContext::new(
                42,
                fingerprint,
                JsonMap::new(),
                None,
                CancellationToken::new(),
            ),
            plan,
            sources,
            sinks,
            edge_budget: EdgeBudget {
                max_rows: 1,
                max_bytes: 1,
            },
            delivery_mode: M2DeliveryMode::ProcessLocalOrdered,
            static_inputs: crate::static_input::PreparedStaticInputs::default(),
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_window_sharding_selects_private_physical_operator_only_when_requested() {
        use std::{sync::atomic::AtomicUsize, time::Duration};

        use datafusion::arrow::datatypes::TimeUnit;

        use crate::{
            AggregateFunction, WindowAggregateOperator, WindowSpec,
            continuous::window_sharding_tests::WINDOW_SHARD_WORK, pipeline::CompiledStreamOperator,
        };

        let build_spec = |enable_sharding| {
            let schema = Arc::new(Schema::new(vec![
                Field::new("ts", DataType::Timestamp(TimeUnit::Microsecond, None), true),
                Field::new("entity", DataType::Utf8, true),
                Field::new("value", DataType::Float64, true),
            ]));
            let window_spec = WindowSpec::tumbling("ts", Duration::from_micros(10))
                .unwrap()
                .group_by(["entity"])
                .unwrap()
                .aggregate(AggregateFunction::Sum, "value", "total")
                .unwrap();
            let plan = PipelineBuilder::new("window-preflight")
                .unwrap()
                .add_node(
                    "window",
                    WindowAggregateOperator::new("window", schema, window_spec).unwrap(),
                )
                .unwrap()
                .compile_stream(
                    &UdfRegistry::new().snapshot(),
                    &StreamRequirements::default(),
                )
                .unwrap();
            let opened = Arc::new(AtomicBool::new(false));
            let sources = vec![named_source(
                plan.source_binding_ids()[0],
                SourceCapabilities {
                    replayable: false,
                    max_batch_rows: 1,
                    max_batch_bytes: 1,
                },
                &opened,
            )];
            let sinks = vec![named_sink(plan.sink_binding_ids()[0], "sink", &opened)];
            let mut spec = preflight_spec(plan, sources, sinks);
            spec.context = spec
                .context
                .with_checkpointing(false)
                .with_window_key_sharding(enable_sharding);
            spec
        };

        let serial = preflight_job(build_spec(false)).unwrap();
        assert!(matches!(
            serial.plan.nodes[0].operator,
            CompiledStreamOperator::Window(_)
        ));
        assert_eq!(serial.morsel_worker_limit, None);

        let work = Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));
        let parallel = WINDOW_SHARD_WORK
            .scope(work, async { preflight_job(build_spec(true)).unwrap() })
            .await;
        assert!(matches!(
            parallel.plan.nodes[0].operator,
            CompiledStreamOperator::External(_)
        ));
        assert_eq!(parallel.morsel_worker_limit, Some(4));
        assert_eq!(parallel.plan.fingerprint, serial.plan.fingerprint);
        assert_eq!(
            parallel.plan.nodes[0].operator_id,
            serial.plan.nodes[0].operator_id
        );
    }

    fn preflight_error(spec: ContinuousJobSpec) -> CalcFlowError {
        match preflight_job(spec) {
            Ok(_) => panic!("invalid job unexpectedly passed preflight"),
            Err(error) => error,
        }
    }

    #[tokio::test]
    async fn test_prepared_fingerprint_applies_distinct_proof_before_order_proof() {
        use crate::{
            CompileMode, CompileOptions, DistinctSpec, EventTime, InputOptions, NullPlacement,
            Program, SortDirection, SortKey, SortSpec, SortWindow, StateBudget, table_input,
        };
        use datafusion::arrow::datatypes::TimeUnit;
        use sha2::{Digest, Sha256};

        let schema = Arc::new(Schema::new(vec![Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            true,
        )]));
        let input = table_input("events", Arc::clone(&schema), InputOptions::default()).unwrap();
        let start = EventTime::from_micros(0);
        let end = EventTime::from_micros(10);
        let budget = StateBudget::new(2, 8 << 20).unwrap();
        let distinct = input
            .distinct(
                vec!["ts".into()],
                DistinctSpec::closed_window("ts", start, end, budget).unwrap(),
            )
            .unwrap();
        let order = input
            .top_k(
                1,
                vec![SortKey::new("ts", SortDirection::Ascending, NullPlacement::Last).unwrap()],
                SortSpec::closed_window(SortWindow::new("ts", start, end).unwrap(), budget)
                    .unwrap(),
            )
            .unwrap();
        let program = Program::new(
            "finality-fingerprint",
            CompileMode::Stream,
            BTreeMap::from([("distinct".into(), distinct), ("order".into(), order)]),
        )
        .unwrap();
        let plan = program
            .compile_stream(
                &UdfRegistry::new().snapshot(),
                &StreamRequirements::default(),
                &CompileOptions::default(),
            )
            .await
            .unwrap()
            .into_runtime_parts(EdgeBudget::default())
            .unwrap();
        let source = NamedSourceBinding {
            binding_id: "events".into(),
            binding: SourceBinding::unconfigured(Box::new(CapabilityProbeSource {
                capability_calls: Arc::default(),
                opened: Arc::default(),
                capabilities: SourceCapabilities {
                    replayable: false,
                    max_batch_rows: 2,
                    max_batch_bytes: 1024,
                },
                delivery: SourceDeliveryCapability::Lossless,
                declared_schema: DeclaredSchema::Known(schema),
            })),
        };
        let (bindings, prepared) = super::validate_sources(&plan, vec![source]).unwrap();
        let hash = |base: &str, stage: &str| {
            let payload = serde_json::json!([base, stage, {"events": "unknown"}]);
            hex::encode(Sha256::digest(crate::canonical_json(&payload).unwrap()))
        };
        let distinct = hash(&plan.fingerprint, "distinct_v2");
        let combined = hash(&distinct, "bounded_order_v1");
        let expected = super::prepare_stream_job(
            &combined,
            &[bindings["events"].progress_spec("events").unwrap()],
            super::StreamProgressRuntimeConfig::default(),
        )
        .unwrap();
        assert_eq!(prepared.fingerprint, expected.fingerprint);
    }

    #[test]
    fn whole_job_preflight_freezes_capabilities_and_all_boundary_routes_before_open() {
        let left_capability_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let right_capability_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let opened = Arc::new(AtomicBool::new(false));
        let source = |binding_id: &str, capability_calls: &Arc<std::sync::atomic::AtomicUsize>| {
            NamedSourceBinding {
                binding_id: binding_id.into(),
                binding: SourceBinding::new(
                    Box::new(CapabilityProbeSource {
                        capability_calls: Arc::clone(capability_calls),
                        opened: Arc::clone(&opened),
                        capabilities: SourceCapabilities {
                            replayable: true,
                            max_batch_rows: 1,
                            max_batch_bytes: 1,
                        },
                        delivery: SourceDeliveryCapability::Lossless,
                        declared_schema: DeclaredSchema::DynamicOrUnknown,
                    }),
                    None,
                    0,
                )
                .unwrap(),
            }
        };
        let plan = union_plan();
        let spec = ContinuousJobSpec {
            context: StreamJobContext::new(
                42,
                plan.fingerprint(),
                JsonMap::new(),
                None,
                CancellationToken::new(),
            ),
            plan,
            sources: vec![
                source("left", &left_capability_calls),
                source("right", &right_capability_calls),
            ],
            sinks: ["sink-a", "sink-b"]
                .into_iter()
                .map(|sink_id| NamedSinkBinding {
                    output_id: "output".into(),
                    sink_id: sink_id.into(),
                    binding: OrdinarySinkBinding::new(Box::new(ProbeSink {
                        opened: Arc::clone(&opened),
                    })),
                })
                .collect(),
            edge_budget: EdgeBudget {
                max_rows: 1,
                max_bytes: 1,
            },
            delivery_mode: M2DeliveryMode::ProcessLocalOrdered,
            static_inputs: crate::static_input::PreparedStaticInputs::default(),
        };

        for calls in [&left_capability_calls, &right_capability_calls] {
            assert_eq!(calls.load(Ordering::SeqCst), 0);
        }

        let validated = preflight_job(spec).unwrap();

        assert_eq!(validated.sources.len(), 2);
        assert_eq!(validated.sinks["output"].len(), 2);
        assert_eq!(validated.plan.source_routes.len(), 2);
        assert_eq!(validated.plan.sink_routes.len(), 1);
        for calls in [&left_capability_calls, &right_capability_calls] {
            assert_eq!(calls.load(Ordering::SeqCst), 1);
        }
        assert!(!opened.load(Ordering::SeqCst));
    }

    #[test]
    fn failed_whole_job_preflight_opens_no_binding() {
        let failed_opened = Arc::new(AtomicBool::new(false));
        let capabilities = SourceCapabilities {
            replayable: true,
            max_batch_rows: 1,
            max_batch_bytes: 1,
        };
        let error = preflight_error(preflight_spec(
            union_plan(),
            vec![
                named_source("left", capabilities, &failed_opened),
                named_source("right", capabilities, &failed_opened),
            ],
            vec![named_sink(
                "unknown",
                "invalid-after-source-preflight",
                &failed_opened,
            )],
        ));
        assert!(matches!(
            error,
            CalcFlowError::InvalidArgument { ref field, .. } if field == "sinks.unknown"
        ));
        assert!(!failed_opened.load(Ordering::SeqCst));
    }

    #[test]
    fn preflight_rejects_duplicate_missing_unknown_and_oversize_sources_before_open() {
        let capabilities = SourceCapabilities {
            replayable: true,
            max_batch_rows: 1,
            max_batch_bytes: 1,
        };
        for (sources, expected_field) in [
            (
                {
                    let opened = Arc::new(AtomicBool::new(false));
                    vec![
                        named_source("left", capabilities, &opened),
                        named_source("left", capabilities, &opened),
                        named_source("right", capabilities, &opened),
                    ]
                },
                "sources.left",
            ),
            (
                {
                    let opened = Arc::new(AtomicBool::new(false));
                    vec![named_source("left", capabilities, &opened)]
                },
                "sources.right",
            ),
            (
                {
                    let opened = Arc::new(AtomicBool::new(false));
                    vec![named_source("unknown", capabilities, &opened)]
                },
                "sources.unknown",
            ),
            (
                {
                    let opened = Arc::new(AtomicBool::new(false));
                    vec![
                        named_source(
                            "left",
                            SourceCapabilities {
                                max_batch_rows: 2,
                                ..capabilities
                            },
                            &opened,
                        ),
                        named_source("right", capabilities, &opened),
                    ]
                },
                "sources.left.capabilities",
            ),
        ] {
            let opened = Arc::new(AtomicBool::new(false));
            let error = preflight_error(preflight_spec(
                union_plan(),
                sources,
                vec![named_sink("output", "sink", &opened)],
            ));
            match error {
                CalcFlowError::InvalidArgument { field, .. } => assert_eq!(field, expected_field),
                CalcFlowError::SourceBudgetExceeded { source_id, .. } => {
                    assert_eq!(format!("sources.{source_id}.capabilities"), expected_field);
                }
                error => panic!("unexpected preflight error: {error:?}"),
            }
            assert!(!opened.load(Ordering::SeqCst));
        }
    }

    #[test]
    fn preflight_rejects_missing_duplicate_and_unknown_sinks_before_open() {
        let capabilities = SourceCapabilities {
            replayable: true,
            max_batch_rows: 1,
            max_batch_bytes: 1,
        };
        for (sinks, expected_field) in [
            (Vec::new(), "sinks.output"),
            (
                {
                    let opened = Arc::new(AtomicBool::new(false));
                    vec![
                        named_sink("output", "sink", &opened),
                        named_sink("output", "sink", &opened),
                    ]
                },
                "sinks.output.sink",
            ),
            (
                {
                    let opened = Arc::new(AtomicBool::new(false));
                    vec![named_sink("unknown", "sink", &opened)]
                },
                "sinks.unknown",
            ),
        ] {
            let opened = Arc::new(AtomicBool::new(false));
            let error = preflight_error(preflight_spec(
                union_plan(),
                vec![
                    named_source("left", capabilities, &opened),
                    named_source("right", capabilities, &opened),
                ],
                sinks,
            ));
            match error {
                CalcFlowError::InvalidArgument { field, .. } => assert_eq!(field, expected_field),
                CalcFlowError::SourceBudgetExceeded { source_id, .. } => {
                    assert_eq!(format!("sources.{source_id}.capabilities"), expected_field);
                }
                error => panic!("unexpected preflight error: {error:?}"),
            }
            assert!(!opened.load(Ordering::SeqCst));
        }
    }

    #[test]
    fn preflight_rejects_sink_id_reused_across_outputs_before_open() {
        let opened = Arc::new(AtomicBool::new(false));
        let capabilities = SourceCapabilities {
            replayable: true,
            max_batch_rows: 1,
            max_batch_bytes: 1,
        };
        let sources = ["a.left", "a.right", "b.left", "b.right"]
            .into_iter()
            .map(|binding_id| named_source(binding_id, capabilities, &opened))
            .collect();
        let sinks = ["a.output", "b.output"]
            .into_iter()
            .map(|output_id| named_sink(output_id, "shared", &opened))
            .collect();

        let error = preflight_error(preflight_spec(
            disjoint_union_plan_with(&StreamRequirements::default()),
            sources,
            sinks,
        ));

        assert!(matches!(
            error,
            CalcFlowError::InvalidArgument { ref field, ref message }
                if field == "sinks.shared"
                    && message.contains("more than one output")
        ));
        assert!(!opened.load(Ordering::SeqCst));
    }

    #[test]
    fn preflight_rejects_exactly_once_before_open() {
        let opened = Arc::new(AtomicBool::new(false));
        let capabilities = SourceCapabilities {
            replayable: true,
            max_batch_rows: 1,
            max_batch_bytes: 1,
        };
        let requirements = StreamRequirements {
            delivery: BTreeMap::from([("output".into(), crate::DeliveryGuarantee::ExactlyOnce)]),
        };

        let error = preflight_error(preflight_spec(
            union_plan_with(&requirements),
            vec![
                named_source("left", capabilities, &opened),
                named_source("right", capabilities, &opened),
            ],
            vec![named_sink("output", "sink", &opened)],
        ));

        assert!(matches!(
            error,
            CalcFlowError::InvalidArgument { ref field, .. }
                if field == "requirements.delivery.output"
        ));
        assert!(!opened.load(Ordering::SeqCst));
    }

    #[test]
    fn preflight_accepts_replayable_sources_and_transactional_sink_for_exactly_once() {
        let opened = Arc::new(AtomicBool::new(false));
        let capabilities = SourceCapabilities {
            replayable: true,
            max_batch_rows: 1,
            max_batch_bytes: 1,
        };
        let requirements = StreamRequirements {
            delivery: BTreeMap::from([("output".into(), crate::DeliveryGuarantee::ExactlyOnce)]),
        };
        let plan = union_plan_with(&requirements);
        let spec = preflight_spec(
            plan,
            vec![
                named_source("left", capabilities, &opened),
                named_source("right", capabilities, &opened),
            ],
            vec![NamedSinkBinding {
                output_id: "output".into(),
                sink_id: "transactional".into(),
                binding: OrdinarySinkBinding::new_transactional(Box::new(ProbeTransactionalSink {
                    opened: Arc::clone(&opened),
                })),
            }],
        );

        let validated = preflight_job(spec).unwrap();

        assert_eq!(validated.sinks["output"].len(), 1);
        assert_eq!(
            validated.sinks["output"][0].binding.capability(),
            SinkCapability::Transactional
        );
        assert_eq!(
            validated.delivery_proofs["output"].requested,
            crate::DeliveryGuarantee::ExactlyOnce
        );
        assert_eq!(
            validated.delivery_proofs["output"].effective,
            crate::DeliveryGuarantee::ExactlyOnce
        );
        assert!(!opened.load(Ordering::SeqCst));
    }

    #[test]
    fn exactly_once_preflight_rejects_lossy_source_before_open() {
        let opened = Arc::new(AtomicBool::new(false));
        let capabilities = SourceCapabilities {
            replayable: true,
            max_batch_rows: 1,
            max_batch_bytes: 1,
        };
        let requirements = StreamRequirements {
            delivery: BTreeMap::from([("output".into(), crate::DeliveryGuarantee::ExactlyOnce)]),
        };
        let plan = union_plan_with(&requirements);
        let mut left = named_source("left", capabilities, &opened);
        left.binding = SourceBinding::new(
            Box::new(CapabilityProbeSource {
                capability_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                opened: Arc::clone(&opened),
                capabilities,
                delivery: SourceDeliveryCapability::Lossy,
                declared_schema: DeclaredSchema::DynamicOrUnknown,
            }),
            None,
            0,
        )
        .unwrap();
        let spec = preflight_spec(
            plan,
            vec![left, named_source("right", capabilities, &opened)],
            vec![NamedSinkBinding {
                output_id: "output".into(),
                sink_id: "transactional".into(),
                binding: OrdinarySinkBinding::new_transactional(Box::new(ProbeTransactionalSink {
                    opened: Arc::clone(&opened),
                })),
            }],
        );

        let error = preflight_error(spec);

        assert!(matches!(
            error,
            CalcFlowError::InvalidArgument { ref field, ref message }
                if field == "requirements.delivery.output" && message.contains("lossy")
        ));
        assert!(!opened.load(Ordering::SeqCst));
    }

    #[test]
    fn at_least_once_preflight_reports_best_effort_for_a_lossy_source() {
        let opened = Arc::new(AtomicBool::new(false));
        let capabilities = SourceCapabilities {
            replayable: false,
            max_batch_rows: 1,
            max_batch_bytes: 1,
        };
        let mut left = named_source("left", capabilities, &opened);
        left.binding = SourceBinding::new(
            Box::new(CapabilityProbeSource {
                capability_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                opened: Arc::clone(&opened),
                capabilities,
                delivery: SourceDeliveryCapability::Lossy,
                declared_schema: DeclaredSchema::DynamicOrUnknown,
            }),
            None,
            0,
        )
        .unwrap();
        let validated = preflight_job(preflight_spec(
            union_plan(),
            vec![left, named_source("right", capabilities, &opened)],
            vec![named_sink("output", "sink", &opened)],
        ))
        .unwrap();

        assert_eq!(
            validated.delivery_proofs["output"].requested,
            crate::DeliveryGuarantee::AtLeastOnce
        );
        assert_eq!(
            validated.delivery_proofs["output"].effective,
            crate::DeliveryGuarantee::BestEffort
        );
        assert!(!opened.load(Ordering::SeqCst));
    }

    #[test]
    fn declared_schema_mismatch_fails_before_open() {
        let opened = Arc::new(AtomicBool::new(false));
        let capabilities = SourceCapabilities {
            replayable: true,
            max_batch_rows: 1,
            max_batch_bytes: 1,
        };
        let source = |binding_id: &str, data_type: DataType| NamedSourceBinding {
            binding_id: binding_id.into(),
            binding: SourceBinding::new(
                Box::new(CapabilityProbeSource {
                    capability_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                    opened: Arc::clone(&opened),
                    capabilities,
                    delivery: SourceDeliveryCapability::Lossless,
                    declared_schema: DeclaredSchema::Known(Arc::new(Schema::new(vec![
                        Field::new("value", data_type, false),
                    ]))),
                }),
                None,
                0,
            )
            .unwrap(),
        };
        let error = preflight_error(preflight_spec(
            exact_schema_union_plan(),
            vec![
                source("left", DataType::Utf8),
                source("right", DataType::Int64),
            ],
            vec![named_sink("output", "sink", &opened)],
        ));

        assert!(matches!(
            error,
            CalcFlowError::InvalidArgument { ref field, .. }
                if field == "sources.left.capabilities.declared_schema"
        ));
        assert!(!opened.load(Ordering::SeqCst));
    }

    #[test]
    fn exactly_once_preflight_rejects_reachable_unproven_operator_before_open() {
        let opened = Arc::new(AtomicBool::new(false));
        let capabilities = SourceCapabilities {
            replayable: true,
            max_batch_rows: 1,
            max_batch_bytes: 1,
        };
        let requirements = StreamRequirements {
            delivery: BTreeMap::from([("output".into(), crate::DeliveryGuarantee::ExactlyOnce)]),
        };
        let error = preflight_error(preflight_spec(
            external_union_plan_with(&requirements),
            vec![
                named_source("left", capabilities, &opened),
                named_source("right", capabilities, &opened),
            ],
            vec![NamedSinkBinding {
                output_id: "output".into(),
                sink_id: "transactional".into(),
                binding: OrdinarySinkBinding::new_transactional(Box::new(ProbeTransactionalSink {
                    opened: Arc::clone(&opened),
                })),
            }],
        ));

        assert!(matches!(
            error,
            CalcFlowError::InvalidArgument { ref field, ref message }
                if field == "requirements.delivery.output"
                    && message.contains("operator \"merge\"")
                    && message.contains("deterministic checkpoint/restore")
        ));
        assert!(!opened.load(Ordering::SeqCst));
    }

    #[test]
    fn exactly_once_preflight_rejects_bounded_epoch_idempotent_sink_before_open() {
        let opened = Arc::new(AtomicBool::new(false));
        let capabilities = SourceCapabilities {
            replayable: true,
            max_batch_rows: 1,
            max_batch_bytes: 1,
        };
        let requirements = StreamRequirements {
            delivery: BTreeMap::from([("output".into(), crate::DeliveryGuarantee::ExactlyOnce)]),
        };
        let error = preflight_error(preflight_spec(
            union_plan_with(&requirements),
            vec![
                named_source("left", capabilities, &opened),
                named_source("right", capabilities, &opened),
            ],
            vec![NamedSinkBinding {
                output_id: "output".into(),
                sink_id: "idempotent".into(),
                binding: OrdinarySinkBinding::new_epoch_idempotent(
                    Box::new(ProbeTransactionalSink {
                        opened: Arc::clone(&opened),
                    }),
                    "epoch-ledger",
                    RetentionClass::Bounded,
                )
                .unwrap(),
            }],
        ));

        assert!(matches!(
            error,
            CalcFlowError::InvalidArgument { ref field, ref message }
                if field == "requirements.delivery.output"
                    && message.contains("sink \"idempotent\"")
                    && message.contains("epoch-ledger")
                    && message.contains("bounded retention")
        ));
        assert!(!opened.load(Ordering::SeqCst));
    }

    #[test]
    fn exactly_once_preflight_accepts_unbounded_epoch_idempotent_sink_evidence() {
        let opened = Arc::new(AtomicBool::new(false));
        let capabilities = SourceCapabilities {
            replayable: true,
            max_batch_rows: 1,
            max_batch_bytes: 1,
        };
        let requirements = StreamRequirements {
            delivery: BTreeMap::from([("output".into(), crate::DeliveryGuarantee::ExactlyOnce)]),
        };
        let validated = preflight_job(preflight_spec(
            union_plan_with(&requirements),
            vec![
                named_source("left", capabilities, &opened),
                named_source("right", capabilities, &opened),
            ],
            vec![NamedSinkBinding {
                output_id: "output".into(),
                sink_id: "idempotent".into(),
                binding: OrdinarySinkBinding::new_epoch_idempotent(
                    Box::new(ProbeTransactionalSink {
                        opened: Arc::clone(&opened),
                    }),
                    "epoch-ledger",
                    RetentionClass::Unbounded,
                )
                .unwrap(),
            }],
        ))
        .unwrap();

        assert_eq!(
            validated.sinks["output"][0].binding.capability(),
            SinkCapability::EpochIdempotent {
                mechanism: "epoch-ledger".into(),
                retention: RetentionClass::Unbounded,
            }
        );
        assert!(!opened.load(Ordering::SeqCst));
    }

    #[test]
    fn exactly_once_proof_ignores_incompatible_components_on_disjoint_output() {
        let opened = Arc::new(AtomicBool::new(false));
        let replayable = SourceCapabilities {
            replayable: true,
            max_batch_rows: 1,
            max_batch_bytes: 1,
        };
        let non_replayable = SourceCapabilities {
            replayable: false,
            ..replayable
        };
        let requirements = StreamRequirements {
            delivery: BTreeMap::from([("a.output".into(), crate::DeliveryGuarantee::ExactlyOnce)]),
        };
        let sources = [
            ("a.left", replayable),
            ("a.right", replayable),
            ("b.left", non_replayable),
            ("b.right", non_replayable),
        ]
        .into_iter()
        .map(|(id, capabilities)| named_source(id, capabilities, &opened))
        .collect();
        let sinks = vec![
            NamedSinkBinding {
                output_id: "a.output".into(),
                sink_id: "a-tx".into(),
                binding: OrdinarySinkBinding::new_transactional(Box::new(ProbeTransactionalSink {
                    opened: Arc::clone(&opened),
                })),
            },
            named_sink("b.output", "b-ordinary", &opened),
        ];

        let validated = preflight_job(preflight_spec(
            disjoint_union_plan_with(&requirements),
            sources,
            sinks,
        ))
        .unwrap();

        assert_eq!(validated.sources.len(), 4);
        assert_eq!(
            validated.delivery_proofs["a.output"].effective,
            crate::DeliveryGuarantee::ExactlyOnce
        );
        assert_eq!(
            validated.delivery_proofs["b.output"].requested,
            crate::DeliveryGuarantee::AtLeastOnce
        );
        assert_eq!(
            validated.delivery_proofs["b.output"].effective,
            crate::DeliveryGuarantee::BestEffort
        );
        assert!(!opened.load(Ordering::SeqCst));
    }

    #[test]
    fn runtime_preflight_rejects_duplicate_stable_operator_ids() {
        let mut plan = disjoint_union_plan_with(&StreamRequirements::default())
            .into_runtime_parts(EdgeBudget::default())
            .unwrap();
        plan.nodes[1].operator_id = plan.nodes[0].operator_id.clone();

        let error = super::validate_runtime_topology(&plan).unwrap_err();

        assert!(matches!(
            error,
            CalcFlowError::InvalidArgument { ref field, ref message }
                if field == "operators.a" && message.contains("configured more than once")
        ));
    }

    #[test]
    fn runtime_preflight_rejects_operator_id_that_differs_from_node_id() {
        let mut plan = disjoint_union_plan_with(&StreamRequirements::default())
            .into_runtime_parts(EdgeBudget::default())
            .unwrap();
        plan.nodes[0].node_id = "renamed-node".into();

        let error = super::validate_runtime_topology(&plan).unwrap_err();

        assert!(matches!(
            error,
            CalcFlowError::InvalidArgument { ref field, ref message }
                if field == "operators.a"
                    && message.contains("must match node ID")
        ));
    }

    #[test]
    fn job_context_derives_validated_source_node_and_sink_scopes() {
        let context = context(CancellationToken::new());

        let source = context.for_source("input").unwrap();
        let node = context.for_node("normalize").unwrap();
        let sink = context.for_sink("output").unwrap();

        assert_eq!(source.kind(), StreamTaskKind::Source);
        assert_eq!(node.kind(), StreamTaskKind::Node);
        assert_eq!(sink.kind(), StreamTaskKind::Sink);
        assert_eq!(source.scope_id(), "input");
        assert_eq!(source.job().job_id(), context.job_id());
        assert!(context.for_source("  ").is_err());
        assert!(matches!(
            context.for_sink("  "),
            Err(CalcFlowError::InvalidArgument { ref field, .. })
                if field == "sink.output_id"
        ));
    }
}
