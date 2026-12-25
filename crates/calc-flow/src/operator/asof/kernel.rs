//! Cancellation and bounded output shared by finite calls and stream callbacks.
use crate::{
    CancellationToken, EdgeBudget, Result, RunContext, StreamJobContext, StreamOperatorContext,
    runtime::streaming::{TaskId, morsel_pool::JobMorselOwner},
};

const FINITE_PARALLEL_MIN_ROWS: usize = 32_768;
const FINITE_MAX_LANES: usize = 8;

pub(super) trait KernelContext: Sync {
    fn check_cancelled(&self) -> Result<()>;
    fn cancellation(&self) -> &CancellationToken;
    fn ingress_preparation(&self) -> Option<&crate::operator::ingress::Preparation>;
    fn output_budget(&self) -> EdgeBudget;
    fn morsel_context(&self) -> Option<(&StreamJobContext, Option<TaskId>)>;
}

impl KernelContext for StreamOperatorContext<'_> {
    fn check_cancelled(&self) -> Result<()> {
        self.check_cancelled()
    }

    fn cancellation(&self) -> &CancellationToken {
        self.job().cancellation()
    }

    fn ingress_preparation(&self) -> Option<&crate::operator::ingress::Preparation> {
        StreamOperatorContext::ingress_preparation(self)
    }

    fn output_budget(&self) -> EdgeBudget {
        self.output_budget()
    }

    fn morsel_context(&self) -> Option<(&StreamJobContext, Option<TaskId>)> {
        Some((self.job(), self.task_id()))
    }
}

pub(super) struct FiniteContext<'a> {
    run: &'a RunContext,
    output: EdgeBudget,
    job: Option<StreamJobContext>,
}

fn finite_morsel_job(run: &RunContext, left_rows: usize) -> Option<StreamJobContext> {
    if left_rows < FINITE_PARALLEL_MIN_ROWS {
        return None;
    }
    let workers =
        tokio::runtime::Handle::try_current().map_or(1, |handle| handle.metrics().num_workers());
    let lanes = workers.min(FINITE_MAX_LANES);
    if lanes < 2 {
        return None;
    }
    let morsels = JobMorselOwner::new(
        1,
        lanes,
        #[cfg(test)]
        std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
    );
    let job = StreamJobContext::new(
        1,
        run.run_id(),
        run.settings().clone(),
        run.deadline().copied(),
        run.cancellation().clone(),
    )
    .with_checkpointing(false)
    .with_morsel_owner(morsels);
    Some(job)
}

impl<'a> FiniteContext<'a> {
    pub(super) fn new(run: &'a RunContext, max_bytes: u64, left_rows: usize) -> Self {
        Self {
            run,
            output: EdgeBudget {
                max_rows: left_rows.max(8_192),
                max_bytes: usize::try_from(max_bytes)
                    .expect("constructor verified ASOF byte address domain"),
            },
            job: finite_morsel_job(run, left_rows),
        }
    }

    pub(super) async fn close(self) {
        if let Some(job) = self.job
            && let Some(morsels) = job.morsel_owner()
        {
            let _ = morsels.close_and_drain().await;
        }
    }
}

impl KernelContext for FiniteContext<'_> {
    fn check_cancelled(&self) -> Result<()> {
        self.run.check_cancelled()
    }

    fn cancellation(&self) -> &CancellationToken {
        self.run.cancellation()
    }

    fn ingress_preparation(&self) -> Option<&crate::operator::ingress::Preparation> {
        None
    }

    fn output_budget(&self) -> EdgeBudget {
        self.output
    }

    fn morsel_context(&self) -> Option<(&StreamJobContext, Option<TaskId>)> {
        self.job.as_ref().map(|job| (job, None))
    }
}
