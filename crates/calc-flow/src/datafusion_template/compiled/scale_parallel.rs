//! Bounded, ordered `morsel_pool` parallelism for `ScaledProjection`.

use std::{ops::Range, sync::Arc};

use datafusion::arrow::record_batch::RecordBatch;
use futures::future::try_join_all;

use super::{CompiledExpression, Projection, ScaledProjection, Step};
use crate::{
    Batch, CalcFlowError, Result, StreamJobContext,
    datafusion::datafusion_error,
    runtime::streaming::{
        TaskId,
        morsel_pool::{ManagedMorsel, ManagedMorselRunner, MorselCost, MorselLease},
    },
};

const MIN_PARALLEL_ROWS: usize = 131_072;
const MAX_LANES: usize = 8;

struct ScaleSliceWork {
    record: RecordBatch,
    range: Range<usize>,
    projection: ScaledProjection,
    node_id: Arc<str>,
}

impl ScaleSliceWork {
    fn run(self, lease: &MorselLease) -> Result<RecordBatch> {
        lease.check()?;
        self.projection
            .project_slice(&self.record, self.range)
            .map_err(|error| datafusion_error(Some(&self.node_id), error))
    }
}

fn projection_lanes(
    rows: usize,
    scaled_cols: usize,
    job: &StreamJobContext,
    task: Option<TaskId>,
) -> Option<usize> {
    if rows < MIN_PARALLEL_ROWS || task.is_none() {
        return None;
    }
    let owner = job.morsel_owner()?;
    let workers =
        tokio::runtime::Handle::try_current().map_or(1, |handle| handle.metrics().num_workers());
    let lanes = owner.parallelism(workers).min(workers).min(MAX_LANES);
    let chunk_rows = rows.div_ceil(lanes.max(1));
    let output_bytes = chunk_rows.saturating_mul(scaled_cols.saturating_mul(size_of::<f64>()));
    (lanes >= 2 && owner.admits(chunk_rows, output_bytes.saturating_add(4_096))).then_some(lanes)
}

fn map_worker_error(node_id: &str, error: CalcFlowError) -> CalcFlowError {
    match error {
        CalcFlowError::Cancelled { .. } => error,
        other => CalcFlowError::Operator {
            node_id: node_id.to_owned(),
            message: format!("scaled projection worker: {other}"),
        },
    }
}

impl CompiledExpression {
    pub(super) fn simple_scaled_projection(&self) -> Option<ScaledProjection> {
        match self.steps.as_slice() {
            [Step::Project(Projection::Scaled(scaled))] => Some(scaled.clone()),
            [
                Step::Columns(indices),
                Step::Project(Projection::Scaled(scaled)),
            ] => scaled.compose_leading_columns(indices),
            _ => None,
        }
    }

    fn admit_parallel_projection<'a>(
        &self,
        input: &'a Batch,
        job: &StreamJobContext,
        task: Option<TaskId>,
    ) -> Result<Option<(&'a RecordBatch, ScaledProjection, usize, usize)>> {
        let Some(projection) = self.simple_scaled_projection() else {
            return Ok(None);
        };
        let [record] = input.table_payload()?.batches() else {
            return Ok(None);
        };
        let scaled_cols = projection.scaled_column_count();
        let Some(lanes) = projection_lanes(record.num_rows(), scaled_cols, job, task) else {
            return Ok(None);
        };
        Ok(Some((record, projection, scaled_cols, lanes)))
    }

    pub(crate) async fn try_parallel_projection(
        &self,
        input: &Batch,
        node_id: &str,
        job: &StreamJobContext,
        task: Option<TaskId>,
    ) -> Result<Option<Batch>> {
        let Some((record, projection, scaled_cols, lanes)) =
            self.admit_parallel_projection(input, job, task)?
        else {
            return Ok(None);
        };
        job.check_cancelled()?;
        let records =
            run_parallel_slices(record, &projection, scaled_cols, lanes, node_id, job, task)
                .await?;
        Ok(Some(Batch::table(records, input.metadata().clone())?))
    }
}

async fn run_parallel_slices(
    record: &RecordBatch,
    projection: &ScaledProjection,
    scaled_cols: usize,
    lanes: usize,
    node_id: &str,
    job: &StreamJobContext,
    task: Option<TaskId>,
) -> Result<Vec<RecordBatch>> {
    let runner = ManagedMorselRunner::new(job, Some(lanes))?;
    let rows = record.num_rows();
    let per_lane = rows.div_ceil(lanes);
    let name: Arc<str> = node_id.into();
    let mut futures = Vec::with_capacity(lanes);
    for start in (0..rows).step_by(per_lane) {
        let end = (start + per_lane).min(rows);
        let len = end - start;
        let work = ScaleSliceWork {
            record: record.clone(),
            range: start..end,
            projection: projection.clone(),
            node_id: Arc::clone(&name),
        };
        let cost = MorselCost {
            rows: len,
            scratch_bytes: 4_096,
            output_bytes: len.saturating_mul(scaled_cols.saturating_mul(size_of::<f64>())),
        };
        let morsel = ManagedMorsel::new(work, cost, ScaleSliceWork::run);
        futures.push(runner.execute(node_id, task, morsel, |error| {
            map_worker_error(node_id, error)
        }));
    }
    try_join_all(futures).await
}
