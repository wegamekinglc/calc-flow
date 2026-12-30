use std::{collections::BTreeMap, fmt, sync::Arc};

use chrono::{DateTime, Utc};
use tokio::sync::watch;

use crate::{Batch, CalcFlowError, CancellationToken, JsonMap, Result};

/// The immutable, job-scoped context shared by every task of one streaming
/// job (plan task M2.1 derives per-task scopes from this value).
///
/// M1.1 introduces the type so `StreamOperatorContext` can expose the frozen
/// `job()` accessor (API note A2); the supervisor model of M2 owns
/// construction in production paths.
#[derive(Clone)]
pub struct StreamJobContext {
    job_id: u64,
    fingerprint: String,
    settings: JsonMap,
    deadline: Option<DateTime<Utc>>,
    #[cfg(test)]
    deadline_clock: Option<watch::Receiver<DateTime<Utc>>>,
    cancellation: CancellationToken,
    checkpointing: bool,
    window_key_sharding: bool,
    checkpoint_budget: crate::state::v4::V4InflightBudget,
    static_inputs: Arc<BTreeMap<String, Batch>>,
    native_statics: Option<Arc<crate::array::NativeScope>>,
    #[cfg(test)]
    gather: super::gather_work::JobGatherOwner,
    #[cfg(not(test))]
    available_parallelism: Arc<std::sync::OnceLock<usize>>,
    morsels: Arc<std::sync::OnceLock<super::morsel_pool::JobMorselOwner>>,
    #[cfg(feature = "benchmark-internals")]
    dispatch_trace: crate::benchmark_internals::DispatchTraceOwner,
    #[cfg(feature = "benchmark-internals")]
    join_cpu_trace: crate::benchmark_internals::JoinCpuTraceOwner,
}

#[derive(Clone)]
pub(crate) struct StreamJobControl {
    job_id: u64,
    deadline: Option<DateTime<Utc>>,
    cancellation: CancellationToken,
    #[cfg(test)]
    deadline_clock: Option<watch::Receiver<DateTime<Utc>>>,
}
impl StreamJobControl {
    pub(crate) const fn job_id(&self) -> u64 {
        self.job_id
    }
    pub(crate) fn check_cancelled(&self) -> Result<()> {
        check_job(
            self.job_id,
            &self.cancellation,
            self.deadline.as_ref(),
            #[cfg(test)]
            self.deadline_clock.as_ref(),
        )
    }
}
fn check_job(
    job_id: u64,
    cancellation: &CancellationToken,
    deadline: Option<&DateTime<Utc>>,
    #[cfg(test)] clock: Option<&watch::Receiver<DateTime<Utc>>>,
) -> Result<()> {
    if cancellation.is_cancelled()
        || deadline.is_some_and(|deadline| {
            #[cfg(test)]
            if let Some(clock) = clock {
                return *clock.borrow() >= *deadline;
            }
            Utc::now() >= *deadline
        })
    {
        return Err(CalcFlowError::Cancelled {
            run_id: job_id.to_string(),
        });
    }
    Ok(())
}

impl fmt::Debug for StreamJobContext {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StreamJobContext")
            .field("job_id", &self.job_id)
            .field("fingerprint", &self.fingerprint)
            .field("settings", &self.settings)
            .field("deadline", &self.deadline)
            .field("static_input_count", &self.static_inputs.len())
            .finish_non_exhaustive()
    }
}

impl StreamJobContext {
    /// Creates a job context. `deadline` is `DateTime<Utc>`, so UTC is
    /// guaranteed by the type and needs no runtime validation.
    pub fn new(
        job_id: u64,
        fingerprint: impl Into<String>,
        settings: JsonMap,
        deadline: Option<DateTime<Utc>>,
        cancellation: CancellationToken,
    ) -> Self {
        Self {
            job_id,
            fingerprint: fingerprint.into(),
            settings,
            deadline,
            #[cfg(test)]
            deadline_clock: None,
            cancellation,
            checkpointing: true,
            window_key_sharding: false,
            checkpoint_budget: crate::state::v4::V4InflightBudget::default(),
            static_inputs: Arc::new(BTreeMap::new()),
            native_statics: None,
            #[cfg(test)]
            gather: super::gather_work::JobGatherOwner::new(job_id.to_string().into()),
            #[cfg(not(test))]
            available_parallelism: Arc::new(std::sync::OnceLock::new()),
            morsels: Arc::new(std::sync::OnceLock::new()),
            #[cfg(feature = "benchmark-internals")]
            dispatch_trace: crate::benchmark_internals::DispatchTraceOwner::default(),
            #[cfg(feature = "benchmark-internals")]
            join_cpu_trace: crate::benchmark_internals::JoinCpuTraceOwner::default(),
        }
    }

    #[doc(hidden)]
    #[must_use]
    pub fn with_static_inputs(mut self, inputs: BTreeMap<String, Batch>) -> Self {
        self.static_inputs = Arc::new(inputs);
        self
    }

    pub(crate) fn with_settings(mut self, settings: JsonMap) -> Self {
        self.settings = settings;
        self
    }
    pub(crate) fn native_control(&self) -> StreamJobControl {
        StreamJobControl {
            job_id: self.job_id,
            deadline: self.deadline,
            cancellation: self.cancellation.clone(),
            #[cfg(test)]
            deadline_clock: self.deadline_clock.clone(),
        }
    }
    pub(crate) fn with_native_static_scope(
        mut self,
        scope: Arc<crate::array::NativeScope>,
    ) -> Self {
        self.native_statics = Some(scope);
        self
    }
    pub(crate) fn native_static_inputs(
        &self,
        node: &str,
        inputs: &BTreeMap<String, Batch>,
    ) -> Result<(BTreeMap<String, Batch>, usize)> {
        match &self.native_statics {
            Some(scope) => scope.resolve(node, inputs),
            None => Ok((inputs.clone(), 0)),
        }
    }
    pub(crate) fn native_static_input(&self, node: &str, port: &str) -> Option<&Batch> {
        self.native_statics.as_ref()?.input(node, port)
    }
    #[cfg(test)]
    pub(crate) fn gather_owner(&self) -> &super::gather_work::JobGatherOwner {
        &self.gather
    }

    #[cfg(feature = "benchmark-internals")]
    pub(crate) fn dispatch_trace(&self) -> &crate::benchmark_internals::DispatchTraceOwner {
        &self.dispatch_trace
    }

    #[cfg(feature = "benchmark-internals")]
    pub(crate) fn join_cpu_trace(&self) -> &crate::benchmark_internals::JoinCpuTraceOwner {
        &self.join_cpu_trace
    }

    #[cfg(test)]
    pub(crate) fn with_gather_owner(mut self, gather: super::gather_work::JobGatherOwner) -> Self {
        self.gather = gather;
        self
    }

    #[cfg(not(test))]
    pub(crate) fn with_available_parallelism(mut self, workers: usize) -> Self {
        self.available_parallelism = Arc::new(std::sync::OnceLock::from(workers));
        self
    }

    pub(crate) fn with_morsel_owner(mut self, morsels: super::morsel_pool::JobMorselOwner) -> Self {
        self.morsels = Arc::new(std::sync::OnceLock::from(morsels));
        self
    }

    pub(crate) fn morsel_owner(&self) -> Option<&super::morsel_pool::JobMorselOwner> {
        self.morsels.get()
    }

    pub(crate) fn morsel_worker_count(&self) -> usize {
        #[cfg(test)]
        let available = self.gather.parallelism();
        #[cfg(not(test))]
        let available = *self
            .available_parallelism
            .get_or_init(|| std::thread::available_parallelism().map_or(1, usize::from));
        self.morsels
            .get()
            .map_or(available, |owner| owner.parallelism(available))
    }

    pub(crate) fn runtime_morsel_worker_count(&self) -> usize {
        let workers = self.morsel_worker_count();
        #[cfg(test)]
        {
            workers
        }
        #[cfg(not(test))]
        {
            let tokio_workers = tokio::runtime::Handle::try_current()
                .ok()
                .map(|h| h.metrics().num_workers());
            effective_runtime_workers(workers, tokio_workers)
        }
    }

    pub(crate) fn managed_morsel_owner(&self) -> &super::morsel_pool::JobMorselOwner {
        self.morsels.get_or_init(|| {
            super::morsel_pool::JobMorselOwner::new(
                self.job_id,
                self.morsel_worker_count(),
                #[cfg(test)]
                Arc::new(std::sync::atomic::AtomicU64::new(0)),
            )
        })
    }

    pub(crate) fn static_input(&self, name: &str) -> Option<&Batch> {
        self.static_inputs.get(name)
    }

    pub const fn job_id(&self) -> u64 {
        self.job_id
    }

    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    pub const fn settings(&self) -> &JsonMap {
        &self.settings
    }

    pub const fn deadline(&self) -> Option<&DateTime<Utc>> {
        self.deadline.as_ref()
    }

    #[cfg(test)]
    pub(crate) fn with_deadline_clock_for_test(
        mut self,
        clock: watch::Receiver<DateTime<Utc>>,
    ) -> Self {
        self.deadline_clock = Some(clock);
        self
    }

    #[cfg(test)]
    pub(crate) fn deadline_clock_for_test(&self) -> Option<watch::Receiver<DateTime<Utc>>> {
        self.deadline_clock.clone()
    }

    pub const fn cancellation(&self) -> &CancellationToken {
        &self.cancellation
    }

    /// Whether this job maintains checkpoint state and can capture durable epochs.
    pub const fn checkpointing(&self) -> bool {
        self.checkpointing
    }

    pub(crate) const fn with_checkpointing(mut self, checkpointing: bool) -> Self {
        self.checkpointing = checkpointing;
        self
    }

    pub(crate) const fn with_window_key_sharding(mut self, window_key_sharding: bool) -> Self {
        self.window_key_sharding = window_key_sharding;
        self
    }

    pub(crate) const fn window_key_sharding(&self) -> bool {
        self.window_key_sharding
    }

    pub(crate) fn with_checkpoint_inflight_limit(mut self, limit: u64) -> Self {
        self.checkpoint_budget = crate::state::v4::V4InflightBudget::new(limit);
        self
    }

    pub(crate) fn checkpoint_budget(&self) -> &crate::state::v4::V4InflightBudget {
        &self.checkpoint_budget
    }

    #[allow(
        dead_code,
        reason = "the crate-private M2 runtime derives source scopes"
    )]
    pub(crate) fn for_source(&self, binding_id: &str) -> Result<StreamTaskContext> {
        self.scoped(StreamTaskKind::Source, binding_id)
    }

    #[allow(dead_code, reason = "the crate-private M2 runtime derives node scopes")]
    pub(crate) fn for_node(&self, node_id: &str) -> Result<StreamTaskContext> {
        self.scoped(StreamTaskKind::Node, node_id)
    }

    #[allow(dead_code, reason = "the crate-private M2 runtime derives sink scopes")]
    pub(crate) fn for_sink(&self, output_id: &str) -> Result<StreamTaskContext> {
        self.scoped(StreamTaskKind::Sink, output_id)
    }

    fn scoped(&self, kind: StreamTaskKind, scope_id: &str) -> Result<StreamTaskContext> {
        if scope_id.trim().is_empty() || scope_id.contains('\0') {
            return Err(CalcFlowError::InvalidArgument {
                field: kind.id_field().into(),
                message: "must be non-empty, non-whitespace, and contain no NUL".into(),
            });
        }
        Ok(StreamTaskContext {
            job: self.clone(),
            kind,
            scope_id: scope_id.into(),
            task_id: None,
        })
    }

    /// Verifies that the job remains active.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::Cancelled`] when cancellation was requested or
    /// the deadline has passed.
    pub fn check_cancelled(&self) -> Result<()> {
        check_job(
            self.job_id,
            &self.cancellation,
            self.deadline.as_ref(),
            #[cfg(test)]
            self.deadline_clock.as_ref(),
        )
    }
}

#[allow(
    dead_code,
    reason = "task-scope variants are retained for crate-owned connector diagnostics"
)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum StreamTaskKind {
    Source,
    Node,
    Sink,
}

impl StreamTaskKind {
    const fn id_field(self) -> &'static str {
        match self {
            Self::Source => "source.binding_id",
            Self::Node => "node_id",
            Self::Sink => "sink.output_id",
        }
    }
}

/// Immutable task scope derived from one job context.
#[allow(
    dead_code,
    reason = "task scopes preserve crate-owned cancellation and diagnostic identity"
)]
#[derive(Clone, Debug)]
pub(crate) struct StreamTaskContext {
    job: StreamJobContext,
    kind: StreamTaskKind,
    scope_id: Arc<str>,
    task_id: Option<super::supervisor::TaskId>,
}

#[allow(
    dead_code,
    reason = "task-scope accessors are reserved for crate-owned connector diagnostics"
)]
impl StreamTaskContext {
    pub(crate) const fn job(&self) -> &StreamJobContext {
        &self.job
    }

    pub(crate) const fn kind(&self) -> StreamTaskKind {
        self.kind
    }

    pub(crate) fn bind_task_id(&mut self, task_id: super::supervisor::TaskId) {
        self.task_id = Some(task_id);
    }

    pub(crate) const fn task_id(&self) -> Option<super::supervisor::TaskId> {
        self.task_id
    }

    pub(crate) fn scope_id(&self) -> &str {
        &self.scope_id
    }
}

pub(super) async fn wait_for_task_gate(
    gate: &mut watch::Receiver<bool>,
    launch_cancel: &CancellationToken,
    cancellation: &CancellationToken,
    closed_message: &str,
) -> Result<bool> {
    loop {
        if *gate.borrow() {
            return Ok(true);
        }
        tokio::select! {
            biased;
            () = launch_cancel.cancelled() => return Ok(false),
            () = cancellation.cancelled() => return Ok(false),
            result = gate.changed() => result.map_err(|_| CalcFlowError::Internal {
                message: closed_message.into(),
            })?,
        }
    }
}

fn effective_runtime_workers(morsel_workers: usize, tokio_workers: Option<usize>) -> usize {
    tokio_workers
        .map_or(1, |workers| workers.max(1))
        .min(morsel_workers)
}

#[cfg(test)]
mod tests {
    use super::effective_runtime_workers;

    #[test]
    fn p9_fix_effective_runtime_workers_clamps_to_tokio_width() {
        assert_eq!(effective_runtime_workers(4, Some(1)), 1);
        assert_eq!(effective_runtime_workers(4, Some(4)), 4);
        assert_eq!(effective_runtime_workers(2, Some(8)), 2);
        assert_eq!(effective_runtime_workers(4, Some(0)), 1);
        assert_eq!(effective_runtime_workers(4, None), 1);
    }
}
