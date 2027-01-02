//! Leaf physical plans over immutable, run-local Arrow inputs.
use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, OnceLock},
};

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
    datafusion_join::{
        self, AsofSpec, JoinSpec, dimension::DimensionJoin, ordered_asof::OrderedAsof,
    },
};
use crate::{
    Batch,
    datafusion_rolling::{
        ordered_argmax::OrderedArgExtrema, ordered_avg::OrderedAvg, ordered_cs_mean::OrderedCsMean,
        ordered_rolling::OrderedRolling, ordered_unique::OrderedUnique,
    },
    expression::ValidatedQuery,
    runtime::streaming::morsel_pool::WindowBuffers,
};

#[path = "datafusion_native/group_by.rs"]
mod group_by;
#[path = "datafusion_native/projection.rs"]
mod projection;

use group_by::NativeGroupBy;
use projection::NativeProjection;

#[derive(Debug)]
enum WindowNativeQuery {
    Average(OrderedAvg),
    CsMean(OrderedCsMean),
    ArgExtrema(OrderedArgExtrema),
    Unique(OrderedUnique),
    Rolling(OrderedRolling),
}

impl WindowNativeQuery {
    fn audit(&self) -> RollingRewriteAuditSnapshot {
        match self {
            Self::Rolling(r) => RollingRewriteAuditSnapshot::ordered_windows(r.window_count()),
            Self::Average(_) | Self::CsMean(_) | Self::ArgExtrema(_) | Self::Unique(_) => {
                RollingRewriteAuditSnapshot::ordered_windows(1)
            }
        }
    }

    fn parallelism(&self) -> usize {
        match self {
            Self::Average(a) => a.parallelism(),
            Self::CsMean(c) => c.parallelism(),
            Self::ArgExtrema(a) => a.parallelism(),
            Self::Unique(u) => u.parallelism(),
            Self::Rolling(r) => r.parallelism(),
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Average(_) => "CalcFlowOrderedAvgExec",
            Self::CsMean(_) => "CalcFlowOrderedCsMeanExec",
            Self::ArgExtrema(_) => "CalcFlowOrderedArgExtremaExec",
            Self::Unique(_) => "CalcFlowOrderedUniqueExec",
            Self::Rolling(_) => "CalcFlowOrderedRollingExec",
        }
    }

    fn execute(
        &self,
        schema: SchemaRef,
        size: usize,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        match self {
            Self::Average(avg) => avg.execute(schema, size, metrics),
            Self::CsMean(cs) => cs.execute(schema, size, metrics),
            Self::ArgExtrema(arg) => arg.execute(schema, size, metrics),
            Self::Unique(unique) => unique.execute(schema, size, metrics),
            Self::Rolling(rolling) => rolling.execute(schema, size, metrics),
        }
    }
}

#[derive(Debug)]
enum NativeQuery {
    Join(JoinSpec),
    Exact(OrderedAsof),
    Window(WindowNativeQuery),
    GroupBy(NativeGroupBy),
    DimensionJoin(DimensionJoin),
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
        opts: NativePlanOptions<'_>,
    ) -> Option<Self> {
        let partitions = opts.partitions;
        if let Some(plan) = Self::average(logical, tables, partitions).await {
            return Some(plan);
        }
        if let Some(plan) = Self::cs_mean(logical, tables, partitions).await {
            return Some(plan);
        }
        if let Some(plan) = Self::arg_extrema(logical, tables, opts).await {
            return Some(plan);
        }
        if let Some(plan) = Self::unique(logical, tables, partitions).await {
            return Some(plan);
        }
        Self::rolling(logical, tables, opts).await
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
        .map(|p| Self::Window(WindowNativeQuery::Average(p)))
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
        .map(|p| Self::Window(WindowNativeQuery::CsMean(p)))
    }

    async fn arg_extrema(
        logical: &LogicalPlan,
        tables: &BTreeMap<String, Batch>,
        opts: NativePlanOptions<'_>,
    ) -> Option<Self> {
        let (spec, table) = OrderedArgExtrema::spec(logical, tables)?;
        let partitions = opts.partitions;
        let buffers = opts.serial_window_buffers();
        let input = table.clone();
        prepare(input.num_rows(), move |stop| {
            OrderedArgExtrema::try_new(spec, &input, partitions, buffers, stop)
        })
        .await
        .map(|p| Self::Window(WindowNativeQuery::ArgExtrema(p)))
    }

    async fn unique(
        logical: &LogicalPlan,
        tables: &BTreeMap<String, Batch>,
        partitions: usize,
    ) -> Option<Self> {
        let (spec, table) = OrderedUnique::spec(logical, tables)?;
        let input = table.clone();
        prepare(input.num_rows(), move |stop| {
            OrderedUnique::try_new(spec, &input, partitions, stop)
        })
        .await
        .map(|p| Self::Window(WindowNativeQuery::Unique(p)))
    }

    async fn rolling(
        logical: &LogicalPlan,
        tables: &BTreeMap<String, Batch>,
        opts: NativePlanOptions<'_>,
    ) -> Option<Self> {
        let (spec, table) = OrderedRolling::spec(logical, tables)?;
        let partitions = opts.partitions;
        let buffers = opts.serial_window_buffers();
        let input = table.clone();
        prepare(input.num_rows(), move |stop| {
            OrderedRolling::try_new(spec, &input, partitions, buffers, stop)
        })
        .await
        .map(|p| Self::Window(WindowNativeQuery::Rolling(p)))
    }

    async fn group_by(
        logical: &LogicalPlan,
        tables: &BTreeMap<String, Batch>,
        schema: &SchemaRef,
        partitions: usize,
    ) -> Option<Self> {
        let (spec, table) = NativeGroupBy::spec(logical, tables, schema.as_ref())?;
        let input = table.clone();
        prepare(input.num_rows(), move |stop| {
            NativeGroupBy::try_new(&spec, &input, partitions, stop)
        })
        .await
        .map(Self::GroupBy)
    }

    async fn dimension_join(
        logical: &LogicalPlan,
        tables: &BTreeMap<String, Batch>,
        schema: &SchemaRef,
        partitions: usize,
    ) -> Option<Self> {
        let (spec, left, right) = DimensionJoin::spec(logical, tables, schema.as_ref())?;
        let left = left.clone();
        let right = right.clone();
        let rows = left.num_rows().saturating_add(right.num_rows());
        prepare(rows, move |stop| {
            DimensionJoin::try_new(spec, &left, &right, partitions, stop)
        })
        .await
        .map(Self::DimensionJoin)
    }

    fn audit(&self) -> RollingRewriteAuditSnapshot {
        match self {
            Self::Window(w) => w.audit(),
            Self::Exact(_)
            | Self::Join(_)
            | Self::GroupBy(_)
            | Self::DimensionJoin(_)
            | Self::Projection(_) => RollingRewriteAuditSnapshot::default(),
        }
    }

    fn parallelism(&self) -> Option<usize> {
        match self {
            Self::Join(_) => None,
            Self::Exact(asof) => Some(asof.parallelism()),
            Self::Window(w) => Some(w.parallelism()),
            Self::GroupBy(gb) => Some(gb.parallelism()),
            Self::DimensionJoin(dim) => Some(dim.parallelism()),
            Self::Projection(proj) => Some(proj.parallelism()),
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Join(join) => join.name(),
            Self::Exact(_) => "CalcFlowOrderedAsofExec",
            Self::Window(w) => w.name(),
            Self::GroupBy(_) => "CalcFlowNativeGroupByExec",
            Self::DimensionJoin(_) => "CalcFlowDimensionJoinExec",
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

async fn resolve_logical_native(
    plan: &LogicalPlan,
    tables: &BTreeMap<String, Batch>,
    schema: &SchemaRef,
    opts: NativePlanOptions<'_>,
) -> Option<NativeQuery> {
    let partitions = opts.partitions;
    if opts.allow_unordered_native && opts.config.enable_rolling_rewrite {
        if let Some(window) = NativeQuery::window(plan, tables, opts).await {
            return Some(window);
        }
        if let Some(group_by) = NativeQuery::group_by(plan, tables, schema, partitions).await {
            return Some(group_by);
        }
        if let Some(dim) = NativeQuery::dimension_join(plan, tables, schema, partitions).await {
            return Some(dim);
        }
    }
    opts.allow_native_projection
        .then(|| NativeProjection::try_new(plan, tables, schema, partitions))
        .flatten()
        .map(NativeQuery::Projection)
}

#[derive(Clone, Copy)]
pub(super) struct NativePlanOptions<'a> {
    pub(super) partitions: usize,
    pub(super) allow_native_projection: bool,
    pub(super) allow_unordered_native: bool,
    pub(super) config: &'a DataFusionConfig,
    pub(super) window_buffers: &'a OnceLock<WindowBuffers>,
}

impl NativePlanOptions<'_> {
    fn serial_window_buffers(self) -> Option<WindowBuffers> {
        (self.partitions == 1).then(|| {
            self.window_buffers
                .get_or_init(WindowBuffers::default)
                .clone()
        })
    }
}

async fn resolve_spec(
    query: &ValidatedQuery,
    tables: &BTreeMap<String, Batch>,
    schema: &SchemaRef,
    logical: Option<&LogicalPlan>,
    opts: NativePlanOptions<'_>,
) -> Option<NativeQuery> {
    match datafusion_join::plan(query, tables) {
        Some(JoinSpec::Asof(spec)) if opts.allow_unordered_native && logical.is_some() => {
            Some(NativeQuery::asof(spec, opts.partitions, opts.config.batch_size, tables).await)
        }
        Some(join) => Some(NativeQuery::Join(join)),
        None => resolve_logical_native(logical?, tables, schema, opts).await,
    }
}

pub(super) async fn plan(
    query: &ValidatedQuery,
    tables: &BTreeMap<String, Batch>,
    schema: SchemaRef,
    logical: Option<&LogicalPlan>,
    opts: NativePlanOptions<'_>,
) -> Option<(Arc<dyn ExecutionPlan>, RollingRewriteAuditSnapshot)> {
    let logical = logical.filter(|_| {
        tables
            .values()
            .all(|table| suitable_blocks(table, opts.config.batch_size))
    });
    let spec = resolve_spec(query, tables, &schema, logical, opts).await?;
    let audit = spec.audit();
    Some((
        Arc::new(NativeExec::new(spec, schema, opts.partitions)),
        audit,
    ))
}

/// Only row-independent instructions survive a run. In particular, the
/// materialized columns in a native aggregate never enter the template cache.
pub(crate) struct NativeTemplate {
    schema: SchemaRef,
    operation: TemplateOperation,
}

enum TemplateOperation {
    Projection(NativeProjection),
    GroupBy(group_by::GroupBySpec),
}

impl NativeTemplate {
    pub(crate) fn capture(
        plan: &dyn ExecutionPlan,
        logical: &LogicalPlan,
        tables: &BTreeMap<String, Batch>,
    ) -> Option<Self> {
        let exec = plan.downcast_ref::<NativeExec>()?;
        let operation = match &exec.spec {
            NativeQuery::Projection(proj) => TemplateOperation::Projection(proj.without_rows()),
            NativeQuery::GroupBy(_) => {
                if tables.values().next()?.num_rows() > group_by::MAX_GROUPS {
                    return None;
                }
                let (spec, _) = NativeGroupBy::spec(logical, tables, &exec.schema)?;
                TemplateOperation::GroupBy(spec)
            }
            _ => return None,
        };
        Some(Self {
            schema: Arc::clone(&exec.schema),
            operation,
        })
    }

    pub(crate) fn bind(
        &self,
        tables: &BTreeMap<String, Batch>,
        allow_group_by: bool,
        batch_size: usize,
    ) -> Option<Arc<dyn ExecutionPlan>> {
        let spec = match &self.operation {
            TemplateOperation::Projection(proj) => NativeQuery::Projection(proj.rebind(tables)?),
            TemplateOperation::GroupBy(group) => {
                let table = tables.values().next()?;
                // At most one group per row. Keep synchronous rebinding bounded
                // and let the planner choose lanes for larger inputs.
                if !allow_group_by
                    || table.num_rows() > group_by::MAX_GROUPS
                    || !suitable_blocks(table, batch_size)
                {
                    return None;
                }
                NativeQuery::GroupBy(NativeGroupBy::try_new(
                    group,
                    table,
                    1,
                    &CancellationToken::new(),
                )?)
            }
        };
        Some(Arc::new(NativeExec::new(spec, Arc::clone(&self.schema), 1)))
    }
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
            NativeQuery::Window(_)
            | NativeQuery::GroupBy(_)
            | NativeQuery::DimensionJoin(_)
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
            NativeQuery::Window(w) => w.execute(schema, size, metrics),
            NativeQuery::GroupBy(gb) => gb.execute(schema, &metrics),
            NativeQuery::DimensionJoin(dim) => dim.execute(schema, metrics),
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
        array::{Array, ArrayRef, Float64Array, UInt64Array},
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

    fn general_float_projection_tables(rows: u32) -> BTreeMap<String, Batch> {
        use datafusion::arrow::array::Int64Array;

        let schema = Arc::new(Schema::new(vec![
            Field::new("sequence", DataType::UInt64, false),
            Field::new("high", DataType::Float64, true),
            Field::new("low", DataType::Float64, false),
            Field::new("close", DataType::Float64, false),
            Field::new("qty", DataType::Int64, false),
        ]));
        let record = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(UInt64Array::from_iter_values((0..rows).map(u64::from))) as ArrayRef,
                Arc::new(
                    (0..rows)
                        .map(|i| {
                            if i == 5 {
                                None
                            } else {
                                Some(105.0 + f64::from(i % 17))
                            }
                        })
                        .collect::<Float64Array>(),
                ),
                Arc::new(Float64Array::from_iter_values(
                    (0..rows).map(|i| 95.0 + f64::from(i % 13)),
                )),
                Arc::new(Float64Array::from_iter_values((0..rows).map(|i| {
                    if i == 9 {
                        0.0
                    } else {
                        100.0 + f64::from(i % 11)
                    }
                }))),
                Arc::new(Int64Array::from_iter_values(
                    (0..rows).map(|i| i64::from(i % 20) + 1),
                )),
            ],
        )
        .unwrap();
        let batch = Batch::table(vec![record], BatchMetadata::default()).unwrap();
        BTreeMap::from([("input".to_string(), batch)])
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn batch_sql_general_float_projection_uses_native_exec_and_matches_datafusion() {
        let rows = 8_192_u32;
        let tables = general_float_projection_tables(rows);
        let sql = "SELECT sequence, (high - low) / close AS spread, \
                   close * CAST(qty AS DOUBLE) AS notional, \
                   ABS(high - close) + EXP(low * 0.001) AS metric FROM input";
        let query = parse_select_query(sql).unwrap();
        let config = DataFusionConfig {
            target_partitions: 4,
            parallelism_mode: DataFusionParallelismMode::Fixed,
            collect_diagnostics: true,
            ..DataFusionConfig::default()
        };
        let native_rt =
            DataFusionRuntime::with_batch_templates(config, Arc::default(), true).unwrap();
        let native_out = native_rt
            .sql_validated(&query, &tables, None)
            .await
            .unwrap();
        let plan_text = native_rt
            .metrics()
            .last()
            .map_or("", |m| m.physical_plan.as_str())
            .to_owned();
        assert!(
            plan_text.contains("CalcFlowNativeProjectionExec"),
            "expected CalcFlowNativeProjectionExec, got:\n{plan_text}"
        );

        let ref_rt = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
        let ref_out = ref_rt.sql_ordered(&query, &tables, None).await.unwrap();
        let a = datafusion::arrow::compute::concat_batches(
            native_out.table_payload().unwrap().schema(),
            native_out.table_payload().unwrap().batches(),
        )
        .unwrap();
        let b = datafusion::arrow::compute::concat_batches(
            ref_out.table_payload().unwrap().schema(),
            ref_out.table_payload().unwrap().batches(),
        )
        .unwrap();
        assert_eq!(a.num_rows(), b.num_rows());
        for col_idx in 1..a.num_columns() {
            let fa = a
                .column(col_idx)
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap();
            let fb = b
                .column(col_idx)
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap();
            for row in 0..usize::try_from(rows).unwrap() {
                assert_eq!(fa.is_null(row), fb.is_null(row));
                if !fa.is_null(row) {
                    assert_eq!(fa.value(row).to_bits(), fb.value(row).to_bits());
                }
            }
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn batch_sql_fallible_and_int_projections_stay_outside_native_exec() {
        let tables = general_float_projection_tables(128);
        let config = DataFusionConfig {
            target_partitions: 4,
            parallelism_mode: DataFusionParallelismMode::Fixed,
            collect_diagnostics: true,
            ..DataFusionConfig::default()
        };
        for non_native_sql in [
            "SELECT sequence, SQRT(close) AS r FROM input",
            "SELECT sequence, qty + 1 AS q FROM input",
        ] {
            let q = parse_select_query(non_native_sql).unwrap();
            let rt = DataFusionRuntime::with_batch_templates(config, Arc::default(), true).unwrap();
            let _ = rt.sql_validated(&q, &tables, None).await.unwrap();
            let text = rt
                .metrics()
                .last()
                .map_or("", |m| m.physical_plan.as_str())
                .to_owned();
            assert!(
                !text.contains("CalcFlowNativeProjectionExec"),
                "did not expect CalcFlowNativeProjectionExec for `{non_native_sql}`, got:\n{text}"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn native_projection_captures_row_free_template_and_rebinds_without_session() {
        let sql = "SELECT sequence, close * 2.0 AS doubled, (high - low) / close AS sp FROM input";
        let query = parse_select_query(sql).unwrap();
        let templates = Arc::new(crate::datafusion_template::QueryTemplates::default());
        let config = DataFusionConfig {
            target_partitions: 2,
            parallelism_mode: DataFusionParallelismMode::Fixed,
            collect_diagnostics: true,
            ..DataFusionConfig::default()
        };
        let first_tables = general_float_projection_tables(128);
        let rt1 =
            DataFusionRuntime::with_batch_templates(config, Arc::clone(&templates), true).unwrap();
        let out1 = rt1
            .sql_validated(&query, &first_tables, None)
            .await
            .unwrap();
        assert_eq!(templates.len(), 1);
        assert_eq!(templates.retained_rows(), 0);

        let second_tables = general_float_projection_tables(256);
        let rt2 =
            DataFusionRuntime::with_batch_templates(config, Arc::clone(&templates), true).unwrap();
        let out2 = rt2
            .sql_validated(&query, &second_tables, None)
            .await
            .unwrap();
        let metrics = rt2.metrics();
        assert_eq!(metrics.len(), 1);
        assert_eq!(metrics[0].session_state_create_ns, 0);
        assert_eq!(metrics[0].physical_planning_count, 0);
        assert_eq!(out1.num_rows(), 128);
        assert_eq!(out2.num_rows(), 256);

        let ref_rt = DataFusionRuntime::new(config).unwrap();
        let ref_out = ref_rt
            .sql_ordered(&query, &second_tables, None)
            .await
            .unwrap();
        assert_eq!(
            out2.table_payload().unwrap().batches(),
            ref_out.table_payload().unwrap().batches()
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn native_projection_exec_handles_infallible_where_case_coalesce_and_rebind() {
        use datafusion::arrow::array::{Float32Array, Int32Array, Int64Array, StringArray};

        let rows = 8_192_u32;
        let schema = Arc::new(Schema::new(vec![
            Field::new("sequence", DataType::UInt64, false),
            Field::new("symbol", DataType::Utf8, false),
            Field::new("high", DataType::Float64, true),
            Field::new("low", DataType::Float64, false),
            Field::new("close", DataType::Float64, false),
            Field::new("qty", DataType::Int64, false),
            Field::new("f32_col", DataType::Float32, false),
            Field::new("i32_col", DataType::Int32, false),
        ]));
        let make_tables = |n: u32| {
            let rec = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(UInt64Array::from_iter_values((0..n).map(u64::from))) as ArrayRef,
                    Arc::new(StringArray::from_iter_values(
                        (0..n).map(|i| format!("S{}", i % 5)),
                    )),
                    Arc::new(
                        (0..n)
                            .map(|i| (!i.is_multiple_of(11)).then(|| 104.0 + f64::from(i % 15)))
                            .collect::<Float64Array>(),
                    ),
                    Arc::new(Float64Array::from_iter_values(
                        (0..n).map(|i| 94.0 + f64::from(i % 9)),
                    )),
                    Arc::new(Float64Array::from_iter_values(
                        (0..n).map(|i| 100.0 + f64::from(i % 10)),
                    )),
                    Arc::new(Int64Array::from_iter_values(
                        (0..n).map(|i| i64::from(i % 8) + 1),
                    )),
                    Arc::new(Float32Array::from_iter_values(
                        (0..n).map(|i| 2.0_f32 + f32::from(u16::try_from(i % 7).unwrap())),
                    )),
                    Arc::new(Int32Array::from_iter_values(
                        (0..n).map(|i| i32::try_from(i % 6).unwrap()),
                    )),
                ],
            )
            .unwrap();
            BTreeMap::from([(
                "input".to_string(),
                Batch::table(vec![rec], BatchMetadata::default()).unwrap(),
            )])
        };

        let templates = Arc::new(crate::datafusion_template::QueryTemplates::default());
        let config = DataFusionConfig {
            target_partitions: 4,
            parallelism_mode: DataFusionParallelismMode::Fixed,
            collect_diagnostics: true,
            ..DataFusionConfig::default()
        };
        for sql in [
            "SELECT sequence, symbol, (high - low) / close AS spread, \
             CASE WHEN close > 104.0 THEN close * 1.05 ELSE close * 0.95 END AS adj, \
             COALESCE(high, close, 0.0) AS filled, \
             f32_col * CAST(2.0 AS FLOAT) AS f32_scaled, \
             close > 105.0 AS is_hi \
             FROM input WHERE symbol IN ('S0', 'S1', 'S2') AND qty >= 3 AND high IS NOT NULL",
            "SELECT * FROM input WHERE close > 105.0 AND i32_col >= 2",
            "SELECT sequence, close * 2.0 AS d FROM input WHERE close > 1000000.0",
        ] {
            let query = parse_select_query(sql).unwrap();
            let t1 = make_tables(rows);
            let rt1 = DataFusionRuntime::with_batch_templates(config, Arc::clone(&templates), true)
                .unwrap();
            let out1 = rt1.sql_validated(&query, &t1, None).await.unwrap();
            let plan_text = rt1
                .metrics()
                .last()
                .map_or("", |m| m.physical_plan.as_str())
                .to_owned();
            assert!(
                plan_text.contains("CalcFlowNativeProjectionExec"),
                "expected CalcFlowNativeProjectionExec for `{sql}`, got:\n{plan_text}"
            );

            // Rebind without creating a SessionContext on second call.
            let t2 = make_tables(256);
            let rt2 = DataFusionRuntime::with_batch_templates(config, Arc::clone(&templates), true)
                .unwrap();
            let out2 = rt2.sql_validated(&query, &t2, None).await.unwrap();
            assert_eq!(rt2.metrics()[0].session_state_create_ns, 0);

            let ref_rt = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
            let ref1 = ref_rt.sql_ordered(&query, &t1, None).await.unwrap();
            let ref2 = ref_rt.sql_ordered(&query, &t2, None).await.unwrap();
            let cat = |b: &Batch| {
                datafusion::arrow::compute::concat_batches(
                    b.table_payload().unwrap().schema(),
                    b.table_payload().unwrap().batches(),
                )
                .unwrap()
            };
            assert_eq!(cat(&out1), cat(&ref1), "mismatch on `{sql}` (8192)");
            assert_eq!(cat(&out2), cat(&ref2), "mismatch on `{sql}` (256)");
        }
    }

    fn make_parallel_projection_tables(rows: u32) -> BTreeMap<String, Batch> {
        use datafusion::arrow::array::{
            ArrayRef, BooleanArray, Float32Array, Int32Array, Int64Array, StringArray, UInt64Array,
        };

        let schema = Arc::new(Schema::new(vec![
            Field::new("sequence", DataType::UInt64, false),
            Field::new("symbol", DataType::Utf8, true),
            Field::new("high", DataType::Float64, true),
            Field::new("low", DataType::Float64, false),
            Field::new("close", DataType::Float64, false),
            Field::new("qty", DataType::Int64, false),
            Field::new("f32_col", DataType::Float32, false),
            Field::new("i32_col", DataType::Int32, false),
            Field::new("flag", DataType::Boolean, true),
        ]));
        let rec = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(UInt64Array::from_iter_values((0..rows).map(u64::from))) as ArrayRef,
                Arc::new(
                    (0..rows)
                        .map(|i| (!i.is_multiple_of(13)).then(|| format!("S{}", i % 5)))
                        .collect::<StringArray>(),
                ),
                Arc::new(
                    (0..rows)
                        .map(|i| (!i.is_multiple_of(11)).then(|| 104.0 + f64::from(i % 15)))
                        .collect::<Float64Array>(),
                ),
                Arc::new(Float64Array::from_iter_values(
                    (0..rows).map(|i| 94.0 + f64::from(i % 9)),
                )),
                Arc::new(Float64Array::from_iter_values(
                    (0..rows).map(|i| 100.0 + f64::from(i % 10)),
                )),
                Arc::new(Int64Array::from_iter_values(
                    (0..rows).map(|i| i64::from(i % 8) + 1),
                )),
                Arc::new(Float32Array::from_iter_values(
                    (0..rows).map(|i| 2.0_f32 + f32::from(u16::try_from(i % 7).unwrap())),
                )),
                Arc::new(Int32Array::from_iter_values(
                    (0..rows).map(|i| i32::try_from(i % 6).unwrap()),
                )),
                Arc::new(
                    (0..rows)
                        .map(|i| (!i.is_multiple_of(7)).then(|| i.is_multiple_of(2)))
                        .collect::<BooleanArray>(),
                ),
            ],
        )
        .unwrap();
        BTreeMap::from([(
            "input".to_string(),
            Batch::table(vec![rec], BatchMetadata::default()).unwrap(),
        )])
    }

    #[tokio::test]
    async fn native_projection_exec_parallel_casts_and_filters_match_datafusion() {
        let tables = make_parallel_projection_tables(70_000);
        let config = DataFusionConfig {
            target_partitions: 4,
            parallelism_mode: DataFusionParallelismMode::Fixed,
            collect_diagnostics: true,
            ..DataFusionConfig::default()
        };
        let queries = [
            "SELECT close - 1.5 AS shifted, \
             CAST(f32_col AS DOUBLE) + CAST(i32_col AS DOUBLE) + CAST(qty AS DOUBLE) AS up, \
             CAST(close AS FLOAT) + CAST(i32_col AS FLOAT) + CAST(qty AS FLOAT) + CAST(1.5 AS FLOAT) AS down, \
             CASE WHEN close > 104.0 THEN close ELSE low END AS c_f64, \
             COALESCE(high, low, 0.0) AS f_coal, \
             'UNK' AS s_lit, \
             (qty = 3 OR i32_col != 1 OR f32_col <= CAST(4.0 AS FLOAT) OR NOT flag) AS cond_b \
             FROM input \
             WHERE qty IN (1, 2, 3, 4, NULL) AND close <= 108.0 AND close != 103.0 \
             AND f32_col < CAST(7.0 AS FLOAT) AND (high + 1.0) IS NOT NULL AND symbol IS NOT NULL",
            "SELECT * FROM input WHERE qty IN (1, 2, 3) AND i32_col >= 1 AND high IS NOT NULL",
            "SELECT sequence, CAST(close AS FLOAT) AS f32_c, 'X' AS u_c, \
             (close < 105.0 AND qty >= 2) AS b_c, close * 2.0 - 1.0 AS aff \
             FROM input",
        ];
        let templates = Arc::new(crate::datafusion_template::QueryTemplates::default());
        let ref_rt = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
        for sql in queries {
            let query = parse_select_query(sql).unwrap();
            let rt = DataFusionRuntime::with_batch_templates(config, Arc::clone(&templates), true)
                .unwrap();
            let actual = rt.sql_validated(&query, &tables, None).await.unwrap();
            let plan = rt
                .metrics()
                .last()
                .map_or("", |m| m.physical_plan.as_str())
                .to_owned();
            assert!(
                plan.contains("CalcFlowNativeProjectionExec"),
                "expected native projection for `{sql}`, got:\n{plan}"
            );
            let expected = ref_rt.sql_ordered(&query, &tables, None).await.unwrap();
            let cat = |b: &Batch| {
                datafusion::arrow::compute::concat_batches(
                    b.table_payload().unwrap().schema(),
                    b.table_payload().unwrap().batches(),
                )
                .unwrap()
            };
            assert_eq!(cat(&actual), cat(&expected), "mismatch on `{sql}`");
        }
    }

    #[tokio::test]
    async fn p9_s32_window_sum_multi_key_group_by_uses_native_exec() {
        use datafusion::arrow::array::{
            ArrayRef, Float64Array, Int64Array, StringArray, TimestampMicrosecondArray,
        };

        let rows: usize = 20_000;
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "event_time",
                DataType::Timestamp(
                    datafusion::arrow::datatypes::TimeUnit::Microsecond,
                    Some("UTC".into()),
                ),
                false,
            ),
            Field::new("symbol", DataType::Utf8, false),
            Field::new("price", DataType::Float64, false),
            Field::new("group_hi", DataType::Int64, true),
        ]));
        let base_us: i64 = 1_704_067_200_000_000;
        let make_batch = |shuffle: bool| {
            let mut times = Vec::with_capacity(rows);
            let mut syms = Vec::with_capacity(rows);
            let mut prices = Vec::with_capacity(rows);
            let mut hi = Vec::with_capacity(rows);
            for i in 0..rows {
                let idx = if shuffle { (i * 7919) % rows } else { i };
                let tick = i64::try_from(idx / 64).unwrap();
                times.push(base_us + tick * 1_000_000);
                syms.push(format!("S{:03}", idx % 64));
                prices.push(100.0 + f64::from(u32::try_from(idx % 257).unwrap()) / 8.0);
                hi.push((!idx.is_multiple_of(1009)).then(|| i64::try_from(idx % 5_000).unwrap()));
            }
            let rec = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(TimestampMicrosecondArray::from(times).with_timezone("UTC"))
                        as ArrayRef,
                    Arc::new(StringArray::from(syms)),
                    Arc::new(Float64Array::from(prices)),
                    Arc::new(Int64Array::from(hi)),
                ],
            )
            .unwrap();
            BTreeMap::from([(
                "input".to_string(),
                Batch::table(vec![rec], BatchMetadata::default()).unwrap(),
            )])
        };

        let config = DataFusionConfig {
            target_partitions: 4,
            parallelism_mode: DataFusionParallelismMode::Fixed,
            collect_diagnostics: true,
            ..DataFusionConfig::default()
        };
        let ref_rt = DataFusionRuntime::new(DataFusionConfig {
            enable_rolling_rewrite: false,
            ..DataFusionConfig::default()
        })
        .unwrap();

        let queries = [
            "SELECT symbol, arrow_cast(date_bin(INTERVAL '10 seconds', event_time, \
             TIMESTAMP '1970-01-01 00:00:00'), 'Timestamp(Microsecond, Some(\"UTC\"))') \
             AS window_start, SUM(price) AS value FROM input GROUP BY symbol, window_start",
            "SELECT group_hi, SUM(price) AS value, COUNT(*) AS cnt FROM input GROUP BY group_hi",
            "SELECT symbol, SUM(price) AS value FROM input WHERE price > 110.0 GROUP BY symbol",
        ];
        let templates = Arc::new(crate::datafusion_template::QueryTemplates::default());
        for shuffle in [false, true] {
            let tables = make_batch(shuffle);
            for sql in queries {
                let query = parse_select_query(sql).unwrap();
                let rt =
                    DataFusionRuntime::with_batch_templates(config, Arc::clone(&templates), true)
                        .unwrap();
                let actual = rt.sql_validated(&query, &tables, None).await.unwrap();
                let plan = rt
                    .metrics()
                    .last()
                    .map_or("", |m| m.physical_plan.as_str())
                    .to_owned();
                let lplan = rt
                    .metrics()
                    .last()
                    .map_or("", |m| m.logical_plan.as_str())
                    .to_owned();
                assert!(
                    plan.contains("CalcFlowNativeGroupByExec"),
                    "expected CalcFlowNativeGroupByExec (shuffle={shuffle}) for `{sql}`, got:\nPHYSICAL:\n{plan}\nLOGICAL:\n{lplan}"
                );
                let expected = ref_rt.sql_validated(&query, &tables, None).await.unwrap();
                let mut act_rows = batch_rows_sorted(&actual);
                let mut exp_rows = batch_rows_sorted(&expected);
                act_rows.sort();
                exp_rows.sort();
                assert_eq!(
                    act_rows, exp_rows,
                    "mismatch (shuffle={shuffle}) on `{sql}`"
                );
            }
        }
    }

    fn batch_rows_sorted(batch: &Batch) -> Vec<String> {
        let mut out = Vec::new();
        for rec in batch.table_payload().unwrap().batches() {
            for r in 0..rec.num_rows() {
                let mut parts = Vec::with_capacity(rec.num_columns());
                for c in 0..rec.num_columns() {
                    let s =
                        datafusion::common::ScalarValue::try_from_array(rec.column(c), r).unwrap();
                    parts.push(match s {
                        datafusion::common::ScalarValue::Float64(Some(v)) => format!("{v:.6}"),
                        other => format!("{other:?}"),
                    });
                }
                out.push(parts.join("|"));
            }
        }
        out
    }

    #[tokio::test]
    async fn p9_s32_filter_modulo_and_typed_projections_use_native_projection() {
        let tables = make_parallel_projection_tables(4096);
        let config = DataFusionConfig {
            target_partitions: 4,
            parallelism_mode: DataFusionParallelismMode::Fixed,
            collect_diagnostics: true,
            ..DataFusionConfig::default()
        };
        let templates = Arc::new(crate::datafusion_template::QueryTemplates::default());
        let ref_rt = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
        for sql in [
            "SELECT sequence, close AS value FROM input WHERE sequence % 4 = 0",
            "SELECT sequence, close AS value FROM input WHERE sequence % 3 = 1",
            "SELECT sequence, qty % 5 AS q2 FROM input WHERE qty % 4 = 1",
        ] {
            let query = parse_select_query(sql).unwrap();
            let rt = DataFusionRuntime::with_batch_templates(config, Arc::clone(&templates), true)
                .unwrap();
            let actual = rt.sql_validated(&query, &tables, None).await.unwrap();
            let plan = rt
                .metrics()
                .last()
                .map_or("", |m| m.physical_plan.as_str())
                .to_owned();
            let lplan = rt
                .metrics()
                .last()
                .map_or("", |m| m.logical_plan.as_str())
                .to_owned();
            assert!(
                plan.contains("CalcFlowNativeProjectionExec"),
                "expected CalcFlowNativeProjectionExec for `{sql}`, got:\nPHYSICAL:\n{plan}\nLOGICAL:\n{lplan}"
            );
            let expected = ref_rt.sql_ordered(&query, &tables, None).await.unwrap();
            let cat = |b: &Batch| {
                datafusion::arrow::compute::concat_batches(
                    b.table_payload().unwrap().schema(),
                    b.table_payload().unwrap().batches(),
                )
                .unwrap()
            };
            assert_eq!(cat(&actual), cat(&expected), "mismatch on `{sql}`");
        }
    }
}
