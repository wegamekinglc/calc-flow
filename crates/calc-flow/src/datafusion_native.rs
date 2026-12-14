//! Leaf physical plans over immutable, run-local Arrow inputs.
use std::{fmt, sync::Arc};

use datafusion::{
    arrow::datatypes::SchemaRef,
    common::{
        DataFusionError, Result as DataFusionResult, runtime::SpawnedTask,
        tree_node::TreeNodeRecursion,
    },
    execution::TaskContext,
    logical_expr::LogicalPlan,
    physical_expr::{EquivalenceProperties, PhysicalExpr},
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
        SendableRecordBatchStream, Statistics,
        execution_plan::{Boundedness, EmissionType},
        metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet},
    },
};

use tokio_util::sync::CancellationToken;

use super::{
    DataFusionConfig, RollingRewriteAuditSnapshot,
    datafusion_join::{self, JoinSpec, ordered_asof::OrderedAsof},
};
use crate::{Batch, datafusion_rolling::ordered_avg::OrderedAvg, expression::ValidatedQuery};

#[derive(Debug)]
enum NativeQuery {
    Join(JoinSpec),
    Exact(OrderedAsof),
    Average(OrderedAvg),
}

impl NativeQuery {
    fn name(&self) -> &'static str {
        match self {
            Self::Join(join) => join.name(),
            Self::Exact(_) => "CalcFlowOrderedAsofExec",
            Self::Average(_) => "CalcFlowOrderedAvgExec",
        }
    }
}

// Keep scans off the executor for large inputs. Dropping a planning future
// cancels work between tiles, including a blocking job that already started.
async fn prepare<T: Send + 'static>(
    rows: usize,
    work: impl FnOnce(&CancellationToken) -> Option<T> + Send + 'static,
) -> Option<T> {
    tokio::runtime::Handle::try_current().ok()?;
    let stop = CancellationToken::new();
    if rows < 65_536 {
        return work(&stop);
    }
    let _guard = stop.clone().drop_guard();
    SpawnedTask::spawn_blocking(move || work(&stop))
        .join_unwind()
        .await
        .ok()?
}

// A block retains typed column handles. Avoid one allocation or blocking
// probe per tiny input slice, even if the visible output fits the byte cap.
fn suitable_blocks(table: &Batch, batch_size: usize) -> bool {
    let rows = table.num_rows();
    let Ok(payload) = table.table_payload() else {
        return false;
    };
    let blocks = payload.batches().len();
    if rows < 8192 {
        return blocks <= 8192;
    }
    batch_size >= 512 && blocks <= rows / 512
}

pub(super) async fn plan(
    query: &ValidatedQuery,
    tables: &std::collections::BTreeMap<String, Batch>,
    schema: SchemaRef,
    partitions: usize,
    single: Option<&LogicalPlan>,
    config: &DataFusionConfig,
) -> Option<(Arc<dyn ExecutionPlan>, RollingRewriteAuditSnapshot)> {
    let single = single.filter(|_| {
        tables
            .values()
            .all(|table| suitable_blocks(table, config.batch_size))
    });
    let spec = match datafusion_join::plan(query, tables) {
        Some(JoinSpec::Asof(spec)) if single.is_some() => {
            let input = spec.clone();
            let size = config.batch_size;
            let rows = tables
                .values()
                .map(Batch::num_rows)
                .fold(0usize, usize::saturating_add);
            let ordered = prepare(rows, move |stop| {
                OrderedAsof::try_new(input, partitions, size, stop)
            })
            .await;
            match ordered {
                Some(plan) => NativeQuery::Exact(plan),
                None => NativeQuery::Join(JoinSpec::Asof(spec)),
            }
        }
        Some(join) => NativeQuery::Join(join),
        None if config.enable_rolling_rewrite => {
            let (columns, table) = OrderedAvg::columns(single?, tables)?;
            let rows = table.num_rows();
            let input = table.clone();
            let avg = prepare(rows, move |stop| OrderedAvg::try_new(columns, &input, stop)).await?;
            NativeQuery::Average(avg)
        }
        None => return None,
    };
    let audit = match spec {
        NativeQuery::Average(_) => RollingRewriteAuditSnapshot::ordered_average(),
        _ => RollingRewriteAuditSnapshot::default(),
    };
    Some((Arc::new(NativeExec::new(spec, schema, partitions)), audit))
}

#[derive(Debug)]
struct NativeExec {
    spec: NativeQuery,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
    partitions: usize,
}

impl NativeExec {
    fn new(spec: NativeQuery, schema: SchemaRef, partitions: usize) -> Self {
        let partitions = match &spec {
            NativeQuery::Join(join) => join.partitions(partitions),
            NativeQuery::Average(_) | NativeQuery::Exact(_) => 1,
        };
        let properties = PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&schema)),
            Partitioning::UnknownPartitioning(partitions),
            EmissionType::Final,
            Boundedness::Bounded,
        );
        Self {
            spec,
            schema,
            properties: Arc::new(properties),
            metrics: ExecutionPlanMetricsSet::new(),
            partitions,
        }
    }
}

impl DisplayAs for NativeExec {
    fn fmt_as(&self, format: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match format {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(f, "{}: route=native_arrow", self.spec.name())?;
                if let NativeQuery::Exact(asof) = &self.spec {
                    write!(f, ", parallelism={}", asof.parallelism())?;
                }
                Ok(())
            }
            DisplayFormatType::TreeRender => write!(f, "route=native_arrow"),
        }
    }
}

impl ExecutionPlan for NativeExec {
    fn name(&self) -> &str {
        self.spec.name()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        Vec::new()
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        if children.is_empty() {
            return Ok(self);
        }
        Err(DataFusionError::Internal(format!(
            "{} requires no children",
            self.spec.name()
        )))
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DataFusionResult<TreeNodeRecursion>,
    ) -> DataFusionResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        if partition >= self.partitions {
            return Err(DataFusionError::Internal(format!(
                "{} has {} output partitions",
                self.spec.name(),
                self.partitions
            )));
        }
        let metrics = BaselineMetrics::new(&self.metrics, partition);
        let size = context.session_config().batch_size();
        let schema = Arc::clone(&self.schema);
        Ok(match &self.spec {
            NativeQuery::Join(join) => datafusion_join::execution::execute(
                join,
                schema,
                size,
                metrics,
                partition,
                self.partitions,
            ),
            NativeQuery::Average(avg) => avg.execute(schema, size, metrics),
            NativeQuery::Exact(asof) => asof.execute(schema, size, metrics),
        })
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn statistics_from_inputs(
        &self,
        _input_stats: &[Arc<Statistics>],
        _args: &datafusion::physical_plan::statistics::StatisticsArgs,
    ) -> DataFusionResult<Arc<Statistics>> {
        Ok(Arc::new(Statistics::new_unknown(&self.schema)))
    }
}
