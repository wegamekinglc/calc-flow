use std::sync::{Arc, Mutex, Weak};

use futures::future::BoxFuture;

#[cfg(test)]
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use super::{
    FilterBuffers, MorselClient, MorselCost, MorselLease, MorselPool, MorselPoolConfig,
    MorselTicket, lock,
};
use crate::runtime::streaming::{
    stop::GatherStop,
    supervisor::{TaskFailure, TaskId},
};
use crate::{CalcFlowError, Result, StreamJobContext};

const MAX_JOB_MORSEL_ROWS: usize = 64 * 1024 * 1024;
const MAX_JOB_MORSEL_BYTES: usize = 4 << 30;
const MAX_NUMERIC_SCRATCH_BYTES: usize = 16 << 20;
const MAX_NUMERIC_SCRATCH_BUFFERS: usize = 32;

#[derive(Clone)]
pub(crate) struct JobMorselOwner {
    inner: Arc<JobMorselInner>,
}

struct JobMorselInner {
    run_id: String,
    config: MorselPoolConfig,
    state: Mutex<JobMorselState>,
    #[cfg(test)]
    worker_limit: AtomicUsize,
    #[cfg(test)]
    launches: Arc<AtomicU64>,
    #[cfg(test)]
    hooks: Mutex<MorselTestHooks>,
}

/// Exclusive numeric group ownership extends beyond individual ticket refunds.
pub(crate) struct NumericReservation {
    pub(crate) bytes: usize,
}

struct JobMorselState {
    numeric: Weak<NumericReservation>,
    pool: Option<MorselPool>,
    filter_buffers: Option<FilterBuffers>,
    numeric_scratch: Vec<Vec<f64>>,
    abandoned: Vec<BoxFuture<'static, Vec<TaskFailure>>>,
    #[cfg(test)]
    client: Option<MorselClient>,
    closed: bool,
}

#[cfg(test)]
#[derive(Clone, Default)]
pub(crate) struct MorselTestHooks {
    pub(crate) before_run: Option<Arc<dyn Fn(usize) + Send + Sync>>,
    pub(crate) after_run: Option<Arc<dyn Fn(usize) + Send + Sync>>,
    pub(crate) panic_before_second_launch: bool,
}

impl JobMorselOwner {
    pub(crate) fn new(job_id: u64, workers: usize, #[cfg(test)] launches: Arc<AtomicU64>) -> Self {
        let workers = workers.max(2);
        Self {
            inner: Arc::new(JobMorselInner {
                run_id: job_id.to_string(),
                config: MorselPoolConfig {
                    workers,
                    max_morsels: workers.saturating_mul(2),
                    max_rows: MAX_JOB_MORSEL_ROWS,
                    max_bytes: MAX_JOB_MORSEL_BYTES,
                    inline_rows: 0,
                },
                state: Mutex::new(JobMorselState {
                    numeric: Weak::new(),
                    pool: None,
                    filter_buffers: None,
                    numeric_scratch: Vec::new(),
                    abandoned: Vec::new(),
                    #[cfg(test)]
                    client: None,
                    closed: false,
                }),
                #[cfg(test)]
                worker_limit: AtomicUsize::new(0),
                #[cfg(test)]
                launches,
                #[cfg(test)]
                hooks: Mutex::new(MorselTestHooks::default()),
            }),
        }
    }

    pub(crate) fn cap_workers_before_start(&mut self, limit: usize) {
        let inner = Arc::get_mut(&mut self.inner).expect("the job morsel owner is unpublished");
        debug_assert!(lock(&inner.state).pool.is_none(), "the morsel pool is idle");
        let config = &mut inner.config;
        config.workers = config.workers.min(limit);
        config.max_morsels = config.workers.saturating_mul(2);
    }

    #[cfg(test)]
    pub(crate) fn cap_bytes_before_start(&mut self, limit: usize) {
        let inner = Arc::get_mut(&mut self.inner).expect("the job morsel owner is unpublished");
        assert!(lock(&inner.state).pool.is_none());
        inner.config.max_bytes = inner.config.max_bytes.min(limit);
    }

    pub(crate) fn client(&self) -> Result<MorselClient> {
        self.client_with_limit(None)
    }

    fn client_with_limit(&self, limit: Option<usize>) -> Result<MorselClient> {
        let mut state = lock(&self.inner.state);
        if state.closed {
            return Err(CalcFlowError::Cancelled {
                run_id: self.inner.run_id.clone(),
            });
        }
        let config = self.inner.config;
        if let Some(pool) = &mut state.pool {
            // A narrow filter must not permanently reduce other operators' capacity.
            pool.ensure_workers(limit.unwrap_or(config.workers))?;
        } else {
            state.pool = Some(match limit {
                Some(workers) => {
                    MorselPool::with_initial_workers(&self.inner.run_id, config, workers)?
                }
                None => MorselPool::new(&self.inner.run_id, config)?,
            });
        }
        let client = state
            .pool
            .as_ref()
            .expect("the job pool was initialized")
            .client();
        #[cfg(test)]
        {
            state.client = Some(client.clone());
        }
        Ok(client)
    }

    pub(crate) fn admits(&self, rows: usize, bytes: usize) -> bool {
        rows <= self.inner.config.max_rows && bytes <= self.inner.config.max_bytes
    }

    pub(crate) fn filter_buffers(&self) -> Option<FilterBuffers> {
        let mut state = lock(&self.inner.state);
        if state.closed {
            return None;
        }
        Some(
            state
                .filter_buffers
                .get_or_insert_with(FilterBuffers::default)
                .clone(),
        )
    }

    pub(crate) fn reserve_numeric(
        &self,
        rows: usize,
        bytes: usize,
    ) -> Option<Arc<NumericReservation>> {
        if !self.admits(rows, bytes) {
            return None;
        }
        let mut state = lock(&self.inner.state);
        if state.closed || state.numeric.strong_count() != 0 {
            return None;
        }
        let reservation = Arc::new(NumericReservation { bytes });
        state.numeric = Arc::downgrade(&reservation);
        Some(reservation)
    }

    pub(crate) fn retain_abandoned<T, F>(
        &self,
        tickets: Vec<MorselTicket<T>>,
        task_id: TaskId,
        task_name: String,
        reservation: Option<Arc<NumericReservation>>,
        classify: F,
    ) where
        T: Send + 'static,
        F: Fn(Result<T>) -> Option<CalcFlowError> + Send + Sync + 'static,
    {
        if tickets.is_empty() {
            return;
        }
        let abandoned = async move {
            let mut failures = Vec::new();
            for ticket in tickets {
                if let Some(error) = classify(ticket.join_async().await) {
                    failures.push(TaskFailure {
                        indicator_diagnostic: None,
                        task_id,
                        task_name: task_name.clone(),
                        error,
                    });
                }
            }
            drop(reservation);
            failures
        };
        lock(&self.inner.state).abandoned.push(Box::pin(abandoned));
    }

    pub(crate) fn retain_results<T, F>(
        &self,
        results: Vec<Result<T>>,
        task_id: TaskId,
        task_name: &str,
        classify: F,
    ) where
        F: Fn(Result<T>) -> Option<CalcFlowError> + Send + Sync + 'static,
    {
        if results.is_empty() {
            return;
        }
        let failures = results
            .into_iter()
            .filter_map(classify)
            .map(|error| TaskFailure {
                indicator_diagnostic: None,
                task_id,
                task_name: task_name.to_owned(),
                error,
            })
            .collect::<Vec<_>>();
        if failures.is_empty() {
            return;
        }
        lock(&self.inner.state)
            .abandoned
            .push(Box::pin(async move { failures }));
    }

    pub(crate) async fn drain_failures(&self) -> Vec<TaskFailure> {
        let abandoned = {
            let mut state = lock(&self.inner.state);
            std::mem::take(&mut state.abandoned)
        };
        let mut failures = Vec::new();
        for abandoned in abandoned {
            failures.extend(abandoned.await);
        }
        failures
    }

    pub(crate) fn parallelism(&self, available: usize) -> usize {
        #[cfg(test)]
        {
            let configured = self.inner.worker_limit.load(Ordering::SeqCst);
            if configured > 0 {
                return configured;
            }
        }
        available.min(self.inner.config.workers)
    }

    pub(crate) fn take_numeric_scratch(&self, rows: usize) -> Vec<f64> {
        let mut state = lock(&self.inner.state);
        if !state.closed
            && let Some(index) = state
                .numeric_scratch
                .iter()
                .position(|buf| buf.capacity() >= rows && buf.capacity() <= rows.saturating_mul(2))
        {
            let mut buf = state.numeric_scratch.swap_remove(index);
            buf.clear();
            return buf;
        }
        drop(state);
        Vec::with_capacity(rows)
    }

    pub(crate) fn return_numeric_scratch(&self, mut buf: Vec<f64>) {
        let bytes = buf.capacity().saturating_mul(size_of::<f64>());
        if bytes == 0 || bytes > MAX_NUMERIC_SCRATCH_BYTES {
            return;
        }
        buf.clear();
        let mut state = lock(&self.inner.state);
        if state.closed || state.numeric_scratch.len() >= MAX_NUMERIC_SCRATCH_BUFFERS {
            drop(state);
            drop(buf);
            return;
        }
        let current_bytes: usize = state
            .numeric_scratch
            .iter()
            .map(|existing| existing.capacity().saturating_mul(size_of::<f64>()))
            .sum();
        if current_bytes.saturating_add(bytes) <= MAX_NUMERIC_SCRATCH_BYTES {
            state.numeric_scratch.push(buf);
        } else {
            drop(state);
            drop(buf);
        }
    }

    pub(crate) async fn close_and_drain(&self) -> Result<()> {
        let (pool, buffers, scratch) = {
            let mut state = lock(&self.inner.state);
            state.closed = true;
            (
                state.pool.take(),
                state.filter_buffers.take(),
                std::mem::take(&mut state.numeric_scratch),
            )
        };
        drop(buffers);
        drop(scratch);
        let Some(mut pool) = pool else {
            return Ok(());
        };
        tokio::task::spawn_blocking(move || pool.close_and_join())
            .await
            .map_err(|error| CalcFlowError::Internal {
                message: format!("morsel pool teardown join failed: {error}"),
            })?
    }

    #[cfg(test)]
    pub(crate) fn set_worker_limit_for_test(&self, workers: usize) {
        assert!(workers > 0);
        self.inner.worker_limit.store(workers, Ordering::SeqCst);
    }

    #[cfg(test)]
    pub(crate) fn set_hooks(&self, hooks: MorselTestHooks) {
        *lock(&self.inner.hooks) = hooks;
    }

    #[cfg(test)]
    pub(crate) fn hooks(&self) -> MorselTestHooks {
        lock(&self.inner.hooks).clone()
    }

    #[cfg(test)]
    pub(crate) fn record_launch(&self) {
        self.inner.launches.fetch_add(1, Ordering::SeqCst);
    }

    #[cfg(test)]
    pub(crate) fn started_workers(&self) -> usize {
        lock(&self.inner.state)
            .pool
            .as_ref()
            .map_or(0, |pool| pool.workers.len())
    }

    #[cfg(test)]
    pub(crate) fn active_bytes(&self) -> usize {
        lock(&self.inner.state)
            .client
            .as_ref()
            .map_or(0, |client| client.usage().bytes)
    }
}

pub(crate) struct ManagedMorsel<T, F> {
    input: T,
    cost: MorselCost,
    operation: F,
}

impl<T, F> ManagedMorsel<T, F> {
    pub(crate) fn new(input: T, cost: MorselCost, operation: F) -> Self {
        Self {
            input,
            cost,
            operation,
        }
    }
}

// Borrow the diagnostic name until a dropped future needs to transfer
// ownership of a pending ticket to the job.
struct CancelOnDrop<'a, T: Send + 'static> {
    ticket: Option<MorselTicket<Result<T>>>,
    owner: &'a JobMorselOwner,
    task: Option<TaskId>,
    task_name: &'a str,
}

impl<T: Send + 'static> CancelOnDrop<'_, T> {
    fn disarm(&mut self) {
        self.ticket = None;
    }
}

impl<T: Send + 'static> Drop for CancelOnDrop<'_, T> {
    fn drop(&mut self) {
        let Some(ticket) = self.ticket.take() else {
            return;
        };
        ticket.cancel();
        if let Some(task) = self.task {
            self.owner.retain_abandoned(
                vec![ticket],
                task,
                self.task_name.to_owned(),
                None,
                |result| match result {
                    Ok(Ok(_) | Err(CalcFlowError::Cancelled { .. }))
                    | Err(CalcFlowError::Cancelled { .. }) => None,
                    Ok(Err(error)) | Err(error) => Some(error),
                },
            );
        }
    }
}

pub(crate) async fn execute_managed<T, O, F, M>(
    job: &StreamJobContext,
    name: &str,
    task: Option<TaskId>,
    work: ManagedMorsel<T, F>,
    map_submission: M,
) -> Result<O>
where
    T: Send + 'static,
    O: Send + 'static,
    F: FnOnce(T, &MorselLease) -> Result<O> + Send + 'static,
    M: FnOnce(CalcFlowError) -> CalcFlowError + Send,
{
    ManagedMorselRunner::new(job, None)?
        .execute(name, task, work, map_submission)
        .await
}

// Resolve the pool and cancellation state once per input. Every block
// still acquires its own admission credits and owns a separate ticket.
pub(crate) struct ManagedMorselRunner<'a> {
    owner: &'a JobMorselOwner,
    client: MorselClient,
    stop: GatherStop,
    job_id: u64,
}

impl<'a> ManagedMorselRunner<'a> {
    pub(crate) fn new(job: &'a StreamJobContext, worker_limit: Option<usize>) -> Result<Self> {
        let owner = job.managed_morsel_owner();
        Ok(Self {
            owner,
            client: owner.client_with_limit(worker_limit)?,
            stop: GatherStop::from_job(job),
            job_id: job.job_id(),
        })
    }

    pub(crate) async fn execute<T, O, F, M>(
        &self,
        name: &str,
        task: Option<TaskId>,
        work: ManagedMorsel<T, F>,
        map_submission: M,
    ) -> Result<O>
    where
        T: Send + 'static,
        O: Send + 'static,
        F: FnOnce(T, &MorselLease) -> Result<O> + Send + 'static,
        M: FnOnce(CalcFlowError) -> CalcFlowError + Send,
    {
        let ManagedMorsel {
            input,
            cost,
            operation,
        } = work;
        let submission =
            self.client
                .submit_async(input, cost, move |input, lease: &MorselLease| {
                    Ok(operation(input, lease))
                });
        let stopped = self.stop.wait();
        tokio::pin!(stopped);
        let ticket = tokio::select! {
            biased;
            () = &mut stopped => {
                return Err(CalcFlowError::Cancelled { run_id: self.job_id.to_string() });
            }
            result = submission => result.map_err(map_submission)?,
        };
        let mut cancel = CancelOnDrop {
            ticket: Some(ticket.clone()),
            owner: self.owner,
            task,
            task_name: name,
        };
        let output = tokio::select! {
            biased;
            () = &mut stopped => {
                return Err(CalcFlowError::Cancelled { run_id: self.job_id.to_string() });
            }
            result = ticket.join_async() => result,
        };
        cancel.disarm();
        self.stop.check()?;
        output?
    }
}

impl Drop for JobMorselInner {
    fn drop(&mut self) {
        let pool = lock(&self.state).pool.take();
        if let Some(mut pool) = pool {
            let _ = pool.close_and_join();
        }
    }
}
