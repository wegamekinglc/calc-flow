//! Leaf physical plans over immutable, run-local Arrow inputs.
use std::{collections::BTreeMap, fmt, sync::Arc};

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
    datafusion_join::{self, AsofSpec, JoinSpec, ordered_asof::OrderedAsof},
};
use crate::{
    Batch,
    datafusion_rolling::{
        ordered_avg::OrderedAvg, ordered_cs_mean::OrderedCsMean, ordered_rolling::OrderedRolling,
    },
    expression::ValidatedQuery,
};

#[path = "datafusion_native/projection.rs"]
mod projection;

use projection::NativeProjection;

#[derive(Debug)]
enum NativeQuery {
    Join(JoinSpec),
    Exact(OrderedAsof),
    Average(OrderedAvg),
    CsMean(OrderedCsMean),
    Rolling(OrderedRolling),
    Projection(NativeProjection),
}

impl NativeQuery {
    async fn asof(
        spec: AsofSpec,
        partitions: usize,
        size: usize,
        tables: &BTreeMap<String, Batch>,
    ) -> Self {
        let input = spec.clone();
        let rows = tables
            .values()
            .map(Batch::num_rows)
            .fold(0usize, usize::saturating_add);
        match prepare(rows, move |stop| {
            OrderedAsof::try_new(input, partitions, size, stop)
        })
        .await
        {
            Some(plan) => Self::Exact(plan),
            None => Self::Join(JoinSpec::Asof(spec)),
        }
    }

    async fn window(
        logical: &LogicalPlan,
        tables: &BTreeMap<String, Batch>,
        partitions: usize,
    ) -> Option<Self> {
        if let Some(plan) = Self::average(logical, tables, partitions).await {
            return Some(plan);
        }
        if let Some(plan) = Self::cs_mean(logical, tables, partitions).await {
            return Some(plan);
        }
        Self::rolling(logical, tables, partitions).await
    }

    async fn average(
        logical: &LogicalPlan,
        tables: &BTreeMap<String, Batch>,
        partitions: usize,
    ) -> Option<Self> {
        let (columns, table) = OrderedAvg::columns(logical, tables)?;
        let input = table.clone();
        prepare(input.num_rows(), move |stop| {
            OrderedAvg::try_new(columns, &input, partitions, stop)
        })
        .await
        .map(Self::Average)
    }

    async fn cs_mean(
        logical: &LogicalPlan,
        tables: &BTreeMap<String, Batch>,
        partitions: usize,
    ) -> Option<Self> {
        let (spec, table) = OrderedCsMean::spec(logical, tables)?;
        let input = table.clone();
        prepare(input.num_rows(), move |stop| {
            OrderedCsMean::try_new(spec, &input, partitions, stop)
        })
        .await
        .map(Self::CsMean)
    }

    async fn rolling(
        logical: &LogicalPlan,
        tables: &BTreeMap<String, Batch>,
        partitions: usize,
    ) -> Option<Self> {
        let (spec, table) = OrderedRolling::spec(logical, tables)?;
        let input = table.clone();
        prepare(input.num_rows(), move |stop| {
            OrderedRolling::try_new(spec, &input, partitions, stop)
        })
        .await
        .map(Self::Rolling)
    }

    fn audit(&self) -> RollingRewriteAuditSnapshot {
        match self {
            Self::Average(_) | Self::CsMean(_) => RollingRewriteAuditSnapshot::ordered_windows(1),
            Self::Rolling(rolling) => {
                RollingRewriteAuditSnapshot::ordered_windows(rolling.window_count())
            }
            Self::Exact(_) | Self::Join(_) | Self::Projection(_) => {
                RollingRewriteAuditSnapshot::default()
            }
        }
    }

    fn parallelism(&self) -> Option<usize> {
        match self {
            Self::Join(_) => None,
            Self::Exact(asof) => Some(asof.parallelism()),
            Self::Average(avg) => Some(avg.parallelism()),
            Self::CsMean(cs) => Some(cs.parallelism()),
            Self::Rolling(rolling) => Some(rolling.parallelism()),
            Self::Projection(proj) => Some(proj.parallelism()),
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Join(join) => join.name(),
            Self::Exact(_) => "CalcFlowOrderedAsofExec",
            Self::Average(_) => "CalcFlowOrderedAvgExec",
            Self::CsMean(_) => "CalcFlowOrderedCsMeanExec",
            Self::Rolling(_) => "CalcFlowOrderedRollingExec",
            Self::Projection(_) => "CalcFlowNativeProjectionExec",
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

async fn resolve_single_table(
    plan: &LogicalPlan,
    tables: &BTreeMap<String, Batch>,
    schema: &SchemaRef,
    partitions: usize,
    enable_rolling_rewrite: bool,
) -> Option<NativeQuery> {
    if enable_rolling_rewrite
        && let Some(window) = NativeQuery::window(plan, tables, partitions).await
    {
        return Some(window);
    }
    NativeProjection::try_new(plan, tables, schema, partitions).map(NativeQuery::Projection)
}

async fn resolve_spec(
    query: &ValidatedQuery,
    tables: &BTreeMap<String, Batch>,
    schema: &SchemaRef,
    partitions: usize,
    single: Option<&LogicalPlan>,
    config: &DataFusionConfig,
) -> Option<NativeQuery> {
    match datafusion_join::plan(query, tables) {
        Some(JoinSpec::Asof(spec)) if single.is_some() => {
            Some(NativeQuery::asof(spec, partitions, config.batch_size, tables).await)
        }
        Some(join) => Some(NativeQuery::Join(join)),
        None => {
            resolve_single_table(
                single?,
                tables,
                schema,
                partitions,
                config.enable_rolling_rewrite,
            )
            .await
        }
    }
}

pub(super) async fn plan(
    query: &ValidatedQuery,
    tables: &BTreeMap<String, Batch>,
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
    let spec = resolve_spec(query, tables, &schema, partitions, single, config).await?;
    let audit = spec.audit();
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
            NativeQuery::Average(_)
            | NativeQuery::CsMean(_)
            | NativeQuery::Rolling(_)
            | NativeQuery::Exact(_)
            | NativeQuery::Projection(_) => 1,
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
                if let Some(parallelism) = self.spec.parallelism() {
                    write!(f, ", parallelism={parallelism}")?;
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
            NativeQuery::CsMean(cs) => cs.execute(schema, size, metrics),
            NativeQuery::Rolling(rolling) => rolling.execute(schema, size, metrics),
            NativeQuery::Exact(asof) => asof.execute(schema, size, metrics),
            NativeQuery::Projection(proj) => proj.execute(schema, metrics),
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

#[cfg(test)]
mod projection_tests {
    use std::{collections::BTreeMap, sync::Arc};

    use datafusion::arrow::{
        array::{ArrayRef, Float64Array, UInt64Array},
        datatypes::{DataType, Field, Schema},
        record_batch::RecordBatch,
    };

    use crate::{
        Batch, BatchMetadata, DataFusionConfig, DataFusionParallelismMode, DataFusionRuntime,
        expression::parse_select_query,
    };

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn batch_sql_scaled_projection_uses_native_projection_exec_and_matches_bits() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("sequence", DataType::UInt64, false),
            Field::new("price", DataType::Float64, true),
        ]));
        let chunks: Vec<RecordBatch> = (0_u32..4)
            .map(|c| {
                let base = u64::from(c) * 16_384;
                let seq = UInt64Array::from_iter_values(base..base + 16_384);
                let price: Float64Array = (0_u32..16_384)
                    .map(|i| {
                        if i == 7 {
                            None
                        } else if i == 11 {
                            Some(-0.0)
                        } else {
                            Some(f64::from(i) * 0.5 + 1.0)
                        }
                    })
                    .collect();
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(seq) as ArrayRef, Arc::new(price)],
                )
                .unwrap()
            })
            .collect();
        let batch = Batch::table(chunks, BatchMetadata::default()).unwrap();
        let mut tables = BTreeMap::new();
        tables.insert("input".to_string(), batch);
        for (sql, target_partitions) in [
            ("SELECT sequence, price * 2 + 1 AS value FROM input", 4),
            ("SELECT sequence, 1 + 2 * price AS value FROM input", 1),
            ("SELECT sequence, price * 2 - 1 AS value FROM input", 2),
            ("SELECT sequence, price * 2 AS value FROM input", 1),
            ("SELECT sequence, price + 1 AS value FROM input", 1),
            ("SELECT sequence, price - 1 AS value FROM input", 1),
        ] {
            let query = parse_select_query(sql).unwrap();
            let config = DataFusionConfig {
                target_partitions,
                parallelism_mode: DataFusionParallelismMode::Fixed,
                collect_diagnostics: true,
                ..DataFusionConfig::default()
            };
            let runtime =
                DataFusionRuntime::with_batch_templates(config, Arc::default(), true).unwrap();
            let out = runtime.sql_validated(&query, &tables, None).await.unwrap();
            let metrics = runtime.metrics();
            let plan_text = metrics.last().map_or("", |m| m.physical_plan.as_str());
            assert!(
                plan_text.contains("CalcFlowNativeProjectionExec"),
                "expected CalcFlowNativeProjectionExec for `{sql}`, got:\n{plan_text}"
            );
            assert_eq!(out.num_rows(), 65_536);
        }
    }
}
