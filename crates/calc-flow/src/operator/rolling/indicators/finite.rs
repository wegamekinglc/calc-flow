//! Fresh finite indicator calculation owned by a bounded computation worker.

use std::sync::Arc;

use tokio::sync::OwnedSemaphorePermit;

use super::{footprint::Footprint, math_requirements::bytes, resources::WorkCredit};
use crate::operator::rolling::{
    BufferedRow, CompiledRollingSpec, RollingOperator, RollingStreamState, ScalarValue, SchemaRef,
    StateBudget, kernel, operator_error, state_codec,
};
use crate::{
    Batch, BatchMetadata, BatchOperatorContext, CalcFlowError, CancellationToken, JsonMap, Result,
    RunContext, array::RollingScope,
};

mod input;
mod order;
mod output;
mod preparation;

type Check<'a> = &'a mut dyn FnMut() -> Result<()>;

fn owned_slots<T>(count: usize) -> Result<u64> {
    std::alloc::Layout::array::<T>(count).map_err(|_| bytes::invalid())?;
    bytes::slots::<T>(count)
}

struct Work {
    input: Batch,
    compiled: Arc<CompiledRollingSpec>,
    input_schema: SchemaRef,
    output_schema: SchemaRef,
    budget: StateBudget,
    workers: usize,
    run: RunContext,
    node: Arc<crate::array::RollingWorkerIdentity>,
    run_id: String,
    generation: CancellationToken,
    quote: Footprint,
    scratch: u64,
    credit: WorkCredit,
    guard: OwnedSemaphorePermit,
}

struct Evaluated {
    rows: Vec<BufferedRow>,
    columns: Vec<Vec<Option<ScalarValue>>>,
    _state: RollingStreamState,
}

struct Output {
    record: datafusion::arrow::record_batch::RecordBatch,
    footprint: Footprint,
    residual: u64,
}

struct Prepared {
    _identity: Arc<crate::array::RollingWorkerIdentity>,
    batch: Batch,
    generation: CancellationToken,
    _credit: WorkCredit,
    _guard: OwnedSemaphorePermit,
}

impl RollingOperator {
    pub(in super::super) async fn process_indicator_finite(
        &self,
        input: Batch,
        context: &BatchOperatorContext<'_>,
    ) -> Result<Batch> {
        let node = context.run.node_id().unwrap_or(&self.name);
        let work = self.finite_work(input, context, node)?;
        let prepared = self
            .native_checkpoint_workers()
            .run_rolling_credited(
                RollingScope::Batch(context.run.clone()),
                Arc::clone(&work.node),
                move |check| work.run(check),
            )
            .await
            .map_err(|error| operation_error(error, node))?;
        context.run.check_cancelled()?;
        check_generation(&prepared.generation, context.run.run_id())?;
        Ok(prepared.batch)
    }

    fn finite_work(
        &self,
        input: Batch,
        context: &BatchOperatorContext<'_>,
        node: &str,
    ) -> Result<Work> {
        let resources = self
            .indicator_resources
            .as_ref()
            .expect("indicator resources");
        let guard = self
            .try_native_checkpoint_guard(node)?
            .expect("indicator gate");
        let identity = super::work_identity::reserve(
            resources,
            node,
            context.run.run_id().len(),
            self.state_budget,
        )?;
        Ok(Work {
            input,
            compiled: Arc::clone(&self.compiled),
            input_schema: Arc::clone(self.input_ports[0].schema().expect("compiled input")),
            output_schema: Arc::clone(self.output_ports[0].schema().expect("compiled output")),
            budget: self.state_budget,
            workers: kernel::batch_periodic::runtime_workers(),
            run: context.run.clone(),
            node: identity,
            run_id: context.run.run_id().into(),
            generation: resources.work_control(),
            quote: Footprint::default(),
            scratch: 0,
            credit: resources.begin_work(),
            guard,
        })
    }
}

impl Work {
    fn run(self, check: Check<'_>) -> Result<Prepared> {
        let generation = self.generation.clone();
        let run_id = self.run_id.clone();
        self.run_checked(&mut || {
            check()?;
            check_generation(&generation, &run_id)
        })
    }

    fn run_checked(mut self, check: Check<'_>) -> Result<Prepared> {
        if self.budget == StateBudget::default()
            && self.compiled.kernel_plan.selection() == kernel::KernelSelection::OrderedPrimitive
        {
            return self.run_fast_typed(check);
        }
        let evaluated = self.evaluate(check)?;
        let output = self.materialize(&evaluated, check)?;
        drop(evaluated);
        self.finish(output, check)
    }

    fn run_fast_typed(self, check: Check<'_>) -> Result<Prepared> {
        let record = self.build_fast_typed_record(check)?;
        let metadata = BatchMetadata::new(self.node.as_str(), 0, JsonMap::new())?;
        let batch = Batch::table(vec![record], metadata)?;
        check()?;
        Ok(Prepared {
            _identity: self.node,
            batch,
            generation: self.generation,
            _credit: self.credit,
            _guard: self.guard,
        })
    }

    fn build_fast_typed_record(
        &self,
        check: Check<'_>,
    ) -> Result<datafusion::arrow::record_batch::RecordBatch> {
        check()?;
        let table = self.input.table_payload()?;
        super::validate_batches_input_order(
            &self.compiled.indicator_groups,
            table.batches(),
            &self.node,
            check,
        )?;
        let sync_check = || {
            self.run.check_cancelled()?;
            check_generation(&self.generation, self.run_id.as_str())
        };
        let (canonical, _) = state_codec::canonicalize_table_arrow(
            table,
            &self.compiled.kernel_plan,
            &self.node,
            self.workers,
            &sync_check,
        )?;
        self.eval_fast_record(&canonical, &sync_check)
    }

    fn eval_fast_record(
        &self,
        canonical: &datafusion::arrow::record_batch::RecordBatch,
        sync_check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<datafusion::arrow::record_batch::RecordBatch> {
        if canonical.num_rows() == 0 {
            return Ok(datafusion::arrow::record_batch::RecordBatch::new_empty(
                Arc::clone(&self.output_schema),
            ));
        }
        let options = kernel::BatchFillOptions {
            workers: self.workers,
            indicator_ordered_errors: true,
            cancel: Some(sync_check),
        };
        let execution = self
            .compiled
            .kernel_plan
            .open_and_fill_canonical(canonical, &self.node, &options)?;
        let mut columns = canonical.columns().to_vec();
        columns.extend(execution.columns);
        datafusion::arrow::record_batch::RecordBatch::try_new(
            Arc::clone(&self.output_schema),
            columns,
        )
        .map_err(|_| operator_error(&self.node, "finite output schema is invalid"))
    }

    fn reserve(&mut self, extra: u64) -> Result<()> {
        self.credit.adjust(
            self.quote.clone(),
            bytes::add(self.scratch, extra)?,
            self.budget,
            &self.node,
        )
    }
}

fn check_generation(token: &CancellationToken, run_id: &str) -> Result<()> {
    if token.is_cancelled() {
        return Err(CalcFlowError::Cancelled {
            run_id: run_id.into(),
        });
    }
    Ok(())
}

fn operation_error(error: CalcFlowError, node: &str) -> CalcFlowError {
    match error {
        CalcFlowError::Format { message } => operator_error(node, &message),
        CalcFlowError::InvalidArgument { field, message } => {
            operator_error(node, &format!("{field}: {message}"))
        }
        other => other,
    }
}

#[cfg(test)]
mod tests;
