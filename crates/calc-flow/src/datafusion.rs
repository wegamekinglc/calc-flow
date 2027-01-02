use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use datafusion::{
    arrow::{datatypes::SchemaRef, record_batch::RecordBatch},
    dataframe::DataFrame,
    datasource::MemTable,
    execution::{
        TaskContext,
        context::{SessionConfig, SessionContext},
        memory_pool::UnboundedMemoryPool,
        runtime_env::{RuntimeEnv, RuntimeEnvBuilder},
        session_state::SessionStateBuilder,
    },
    logical_expr::ScalarUDF,
    physical_plan::{
        ExecutionPlanProperties, SendableRecordBatchStream, displayable, execute_stream,
    },
};
use futures::StreamExt;
use parking_lot::Mutex;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex as AsyncMutex;

use crate::{
    Batch, BatchMetadata, CalcFlowError, Result, UdfKind, UdfReference, UdfRegistrySnapshot,
    datafusion_interval::TimestampIntervalArithmetic,
    datafusion_predicate::UInt64ModuloPredicate,
    datafusion_rolling::{CalcFlowQueryPlanner, RollingRewriteAudit, RollingRewriteAuditSnapshot},
    datafusion_template::{
        CompiledExpression, QueryTemplate, QueryTemplates, TemplateCandidate, direct_scan,
    },
    datafusion_window_sort::SharedWindowSortRule,
    expression::{ValidatedQuery, parse_select_query, sql_projection},
    validate_selected_udfs,
};

pub(crate) const MAX_SQL_RESULT_ROWS: usize = 100_000_000;
pub(crate) const MAX_SQL_RESULT_BYTES: usize = 1 << 30;

#[path = "datafusion_join.rs"]
pub(crate) mod datafusion_join;
#[cfg(test)]
#[path = "datafusion_expression_prepare_observer.rs"]
pub(crate) mod expression_prepare_observer;
#[path = "datafusion_native.rs"]
pub(crate) mod native;
#[cfg(test)]
#[path = "datafusion_owned.rs"]
pub(crate) mod owned;

/// Selects the requested `DataFusion` partition policy.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DataFusionParallelismMode {
    /// Preserve the explicit `target_partitions` request, subject only to the
    /// configured minimum rows per partition.
    #[default]
    Fixed,
    /// Choose a partition count from host capacity and input work. Batch graphs
    /// containing multi-input SQL use the external table row count; other
    /// runtimes also require trusted input entity statistics.
    Auto,
    /// Choose a partition count from host capacity and input rows without
    /// requiring trusted active-entity statistics. A trusted entity count,
    /// when present, can only lower the row-based request. Multi-input batch
    /// SQL uses the same whole-run external-row policy as [`Self::Auto`].
    AutoRows,
    /// Use one partition for a graph proven to contain only simple row-local
    /// SQL projections; otherwise use the whole-run external-row policy.
    AutoPlan,
}

/// Batch metadata key carrying a trusted positive active-entity count.
///
/// Auto parallelism never scans the input to derive this value. Outside batch
/// graphs containing multi-input SQL, a missing, malformed, zero, or
/// row-count-exceeding value falls back to one partition and records the reason
/// in [`DataFusionQueryMetric`].
pub const DATAFUSION_ACTIVE_ENTITIES_METADATA_KEY: &str = "calc_flow.datafusion.active_entities";

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct DataFusionConfig {
    /// Target Arrow batch size used by the `DataFusion` session.
    pub batch_size: usize,
    /// Requested partitions in [`DataFusionParallelismMode::Fixed`] mode.
    pub target_partitions: usize,
    /// Fixed or conservative automatic partition selection.
    pub parallelism_mode: DataFusionParallelismMode,
    /// Maximum requested partitions in automatic mode.
    pub max_partitions: usize,
    /// Minimum input rows assigned to each useful partition.
    pub min_rows_per_partition: usize,
    /// Inputs below this row count remain single-partition in automatic mode.
    pub small_rows_threshold: usize,
    /// Enables supported bounded SQL rolling rewrites.
    pub enable_rolling_rewrite: bool,
    /// Collects plan strings and recursively traversed physical metrics.
    pub collect_diagnostics: bool,
}

impl Default for DataFusionConfig {
    fn default() -> Self {
        Self {
            batch_size: 8_192,
            target_partitions: 1,
            parallelism_mode: DataFusionParallelismMode::Fixed,
            max_partitions: 32,
            min_rows_per_partition: 65_536,
            small_rows_threshold: 10_001,
            enable_rolling_rewrite: true,
            collect_diagnostics: true,
        }
    }
}

impl DataFusionConfig {
    #[cfg(test)]
    pub(crate) const fn serial_owned_sql(self) -> bool {
        matches!(self.parallelism_mode, DataFusionParallelismMode::Fixed)
            && self.target_partitions == 1
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if self.batch_size == 0 {
            return Err(CalcFlowError::InvalidArgument {
                field: "datafusion.batch_size".into(),
                message: "must be positive".into(),
            });
        }
        if self.target_partitions == 0 {
            return Err(CalcFlowError::InvalidArgument {
                field: "datafusion.target_partitions".into(),
                message: "must be positive".into(),
            });
        }
        for (field, value) in [
            ("datafusion.max_partitions", self.max_partitions),
            (
                "datafusion.min_rows_per_partition",
                self.min_rows_per_partition,
            ),
            ("datafusion.small_rows_threshold", self.small_rows_threshold),
        ] {
            if value == 0 {
                return Err(CalcFlowError::InvalidArgument {
                    field: field.into(),
                    message: "must be positive".into(),
                });
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DataFusionQueryMetric {
    pub query_id: u64,
    pub node_id: Option<String>,
    pub runtime_acquire_ns: u64,
    pub session_state_create_ns: u64,
    pub input_adapter_ns: u64,
    pub table_register_ns: u64,
    pub sql_parse_ns: u64,
    pub logical_planning_ns: u64,
    pub physical_planning_ns: u64,
    pub physical_planning_count: u32,
    pub planning_ns: u64,
    pub stream_open_ns: u64,
    pub execution_to_first_batch_ns: u64,
    pub execution_remaining_ns: u64,
    pub execution_ns: u64,
    pub collect_ns: u64,
    pub output_arrow_wrap_ns: u64,
    pub audit_ns: u64,
    pub metrics_traversal_ns: u64,
    pub logical_plan_string_ns: u64,
    pub physical_plan_string_ns: u64,
    pub batch_envelope_ns: u64,
    pub run_result_ns: u64,
    pub physical_metric_count: usize,
    pub output_partition_count: usize,
    pub output_partition_rows: Vec<usize>,
    pub window_partition_count: usize,
    pub window_partition_rows: Vec<usize>,
    pub spill_bytes: usize,
    pub elapsed_compute_ns: usize,
    pub window_compute_ns: usize,
    pub repartition_sort_compute_ns: usize,
    pub window_operator_count: usize,
    pub repartition_operator_count: usize,
    pub sort_operator_count: usize,
    pub coalesce_operator_count: usize,
    pub output_rows: usize,
    pub configured_batch_size: usize,
    pub parallelism_mode: DataFusionParallelismMode,
    pub configured_target_partitions: usize,
    pub requested_target_partitions: usize,
    pub effective_target_partitions: usize,
    pub available_parallelism: usize,
    pub max_partitions: usize,
    pub min_rows_per_partition: usize,
    pub small_rows_threshold: usize,
    pub parallelism_decision_reused: bool,
    pub decision_input_rows: usize,
    pub decision_active_entities: Option<usize>,
    pub decision_active_entities_source: String,
    pub input_rows: usize,
    pub active_entities: Option<usize>,
    pub active_entities_source: String,
    pub partition_limit_reason: String,
    pub rolling_rewrite_enabled: bool,
    pub diagnostics_collected: bool,
    pub rolling_candidate_windows: usize,
    pub rolling_rewritten_windows: usize,
    pub rolling_fallback_reasons: Vec<String>,
    pub logical_plan: String,
    pub physical_plan: String,
}

pub struct DataFusionRuntime {
    // An unordered SQL result can have consumers that observe its physical
    // row order. Per-node overrides allow terminal or projection-only SQL
    // stages in multi-node graphs to opt in without affecting upstream nodes.
    single_batch_node: bool,
    allow_native_projection: bool,
    unordered_native_nodes: Option<BTreeSet<String>>,
    memory_pool: Arc<dyn datafusion::execution::memory_pool::MemoryPool>,
    compact_pool: OnceLock<Arc<crate::state_memory_pool::OwnedStatePool>>,
    config: DataFusionConfig,
    /// Experimental input-table partition count (benchmark-only).
    ///
    /// Production callers keep the default of one partition; the cached
    /// batch-input experiment sets this before the lazy session initializes.
    input_partitions: usize,
    runtime_env: OnceLock<Arc<RuntimeEnv>>,
    context: OnceLock<SessionContext>,
    selected_udfs: Vec<(UdfReference, Arc<ScalarUDF>)>,
    #[cfg(not(test))]
    query_lock: AsyncMutex<()>,
    #[cfg(test)]
    query_lock: Arc<AsyncMutex<()>>,
    stream_operator: bool,
    metrics: Mutex<Vec<DataFusionQueryMetric>>,
    next_query: AtomicU64,
    #[cfg(test)]
    pub(crate) incremental_sql_plan_calls: AtomicUsize,
    effective_target_partitions: AtomicUsize,
    parallelism_decision: OnceLock<DataFusionParallelismDecision>,
    rolling_rewrite_audit: Arc<RollingRewriteAudit>,
    templates: Arc<QueryTemplates>,
    runtime_acquire_ns: u64,
    closed: AtomicBool,
}

impl DataFusionRuntime {
    #[cfg(test)]
    pub(crate) const fn serial_owned_sql(&self) -> bool {
        self.config.serial_owned_sql()
    }

    /// Sets the experimental input-table partition count.
    ///
    /// Batch plans call this for every run; only benchmark/test builds can
    /// request a value above one. The value must be set before the session
    /// initializes; later calls fail closed instead of silently re-registering
    /// tables.
    pub(crate) fn set_input_partitions(&mut self, partitions: usize) -> Result<()> {
        self.ensure_open()?;
        if partitions == 0 {
            return Err(CalcFlowError::InvalidArgument {
                field: "input_partitions".into(),
                message: "must be positive".into(),
            });
        }
        if self.context.get().is_some() {
            return Err(CalcFlowError::Internal {
                message: "input partitions must be set before the DataFusion session initializes"
                    .into(),
            });
        }
        self.input_partitions = partitions;
        Ok(())
    }

    /// Creates a run-scoped runtime that owns a lazily initialized `DataFusion` session.
    ///
    /// Memory reservations are accounted per runtime without an implicit byte limit.
    /// SQL result collection and explicitly configured operator budgets remain bounded.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] when either configuration
    /// value is zero.
    pub fn new(config: DataFusionConfig) -> Result<Self> {
        let started = Instant::now();
        Self::new_with_pool(config, Arc::new(UnboundedMemoryPool::default()), started)
    }

    /// Private stream runtimes can outlive arbitrarily many input batches.
    /// Keep the configured policy intact for state compatibility checks.
    #[must_use]
    pub(crate) fn for_stream_operator(mut self) -> Self {
        self.stream_operator = true;
        self
    }

    #[cfg(test)]
    pub(crate) fn completed_queries(&self) -> u64 {
        self.next_query.load(Ordering::Relaxed) - 1
    }

    /// Reuses immutable preparation and empty output buffers owned by the batch graph.
    /// Each invocation still creates its own session, pool, metrics and tasks.
    pub(crate) fn with_batch_templates(
        config: DataFusionConfig,
        templates: Arc<QueryTemplates>,
        single_batch_node: bool,
    ) -> Result<Self> {
        let mut runtime = Self::new(config)?;
        runtime.single_batch_node = single_batch_node;
        runtime.allow_native_projection = true;
        // Template reuse is keyed by the effective partition count. Adaptive
        // policies may choose a different count between runs, but only a count
        // that matches the captured plan can bind it.
        runtime.templates = templates;
        Ok(runtime)
    }

    pub(crate) fn set_unordered_native_nodes(&mut self, nodes: BTreeSet<String>) {
        self.unordered_native_nodes = Some(nodes);
    }

    fn allow_unordered_native(&self, node_id: Option<&str>) -> bool {
        if let (Some(allowed), Some(id)) = (&self.unordered_native_nodes, node_id) {
            return allowed.contains(id);
        }
        self.single_batch_node
    }

    #[cfg(test)]
    pub(crate) fn with_benchmark_pool(
        config: DataFusionConfig,
        pool: Arc<dyn datafusion::execution::memory_pool::MemoryPool>,
    ) -> Result<Self> {
        Self::new_with_pool(config, pool, Instant::now())
    }

    pub(crate) fn new_with_pool(
        config: DataFusionConfig,
        pool: Arc<dyn datafusion::execution::memory_pool::MemoryPool>,
        started: Instant,
    ) -> Result<Self> {
        config.validate()?;
        let runtime_acquire_ns = nanos(started.elapsed());
        Ok(Self {
            config,
            input_partitions: 1,
            single_batch_node: false,
            allow_native_projection: false,
            unordered_native_nodes: None,
            memory_pool: pool,
            compact_pool: OnceLock::new(),
            runtime_env: OnceLock::new(),
            context: OnceLock::new(),
            selected_udfs: Vec::new(),
            #[cfg(not(test))]
            query_lock: AsyncMutex::new(()),
            #[cfg(test)]
            query_lock: Arc::new(AsyncMutex::new(())),
            stream_operator: false,
            metrics: Mutex::new(Vec::new()),
            next_query: AtomicU64::new(1),
            #[cfg(test)]
            incremental_sql_plan_calls: AtomicUsize::new(0),
            effective_target_partitions: AtomicUsize::new(0),
            parallelism_decision: OnceLock::new(),
            rolling_rewrite_audit: Arc::new(RollingRewriteAudit::default()),
            templates: Arc::default(),
            runtime_acquire_ns,
            closed: AtomicBool::new(false),
        })
    }

    fn runtime_env(&self) -> &Arc<RuntimeEnv> {
        self.runtime_env.get_or_init(|| {
            RuntimeEnvBuilder::new()
                .with_memory_pool(Arc::clone(&self.memory_pool))
                .build_arc()
                .expect("default RuntimeEnv with memory pool must construct")
        })
    }

    fn compact_pool(&self) -> &Arc<crate::state_memory_pool::OwnedStatePool> {
        self.compact_pool.get_or_init(|| {
            Arc::new(crate::state_memory_pool::OwnedStatePool::new(
                Arc::clone(&self.memory_pool),
                "SQL compact state budget",
                "SQL compact state exceeds the requested byte budget",
            ))
        })
    }

    /// Registers the selected native UDFs during runtime setup.
    ///
    /// This method intentionally requires exclusive runtime access. Call it
    /// before the run-scoped runtime is shared or any queries are started, so
    /// the session's function catalog remains stable throughout query awaits.
    /// External UDF references remain catalog metadata and are not registered
    /// with `DataFusion`.
    ///
    /// # Errors
    ///
    /// Returns an error when the runtime is closed, selected SQL names collide,
    /// or a selected native reference is absent from the snapshot. Resolution
    /// and namespace validation complete before the shared session is mutated.
    pub fn register_udfs(
        &mut self,
        snapshot: &UdfRegistrySnapshot,
        references: &[UdfReference],
    ) -> Result<()> {
        self.ensure_open()?;
        validate_selected_udfs(references)?;
        let selected = references
            .iter()
            .filter(|reference| reference.kind() == UdfKind::DataFusionScalar)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|reference| {
                snapshot
                    .resolve_native(reference)
                    .map(|udf| (reference.clone(), udf))
            })
            .collect::<Result<Vec<_>>>()?;
        validate_udf_sql_namespace(
            self.selected_udfs
                .iter()
                .chain(&selected)
                .map(|(reference, udf)| (reference, udf.as_ref())),
        )?;
        let selected = selected
            .into_iter()
            .filter(|(reference, _)| {
                !self
                    .selected_udfs
                    .iter()
                    .any(|(registered, _)| registered == reference)
            })
            .collect::<Vec<_>>();
        if let Some(context) = self.context.get() {
            for (_, udf) in &selected {
                context.register_udf(udf.as_ref().clone());
            }
        }
        self.selected_udfs.extend(selected);
        Ok(())
    }

    /// Evaluates an expression or assignment over one table batch.
    ///
    /// # Errors
    ///
    /// Returns an error when the expression is invalid, the input is not a
    /// table batch, the runtime is closed, or `DataFusion` cannot execute it.
    pub async fn evaluate(
        &self,
        expression: &str,
        input: &Batch,
        node_id: Option<&str>,
    ) -> Result<Batch> {
        let query = sql_projection(expression, "input")?;
        let tables = BTreeMap::from([("input".to_owned(), input.clone())]);
        self.sql(&query, &tables, node_id).await
    }

    pub(crate) async fn infer_input_query_schema(
        &self,
        query: &str,
        schema: SchemaRef,
        node_id: &str,
    ) -> Result<SchemaRef> {
        self.infer_query_schema(query, &BTreeMap::from([("input".into(), schema)]), node_id)
            .await
    }

    pub(crate) async fn infer_query_schema(
        &self,
        query: &str,
        schemas: &BTreeMap<String, SchemaRef>,
        node_id: &str,
    ) -> Result<SchemaRef> {
        self.ensure_open()?;
        let query = parse_select_query(query)?;
        let _query_guard = self.query_lock.lock().await;
        self.ensure_open()?;
        let context = self.context_for_rows(0, None, "not_evaluated");
        let mut registrations = TableRegistrations::new(context);
        for (alias, schema) in schemas {
            let input = Batch::table(
                vec![RecordBatch::new_empty(Arc::clone(schema))],
                BatchMetadata::new("schema", 0, BTreeMap::new())?,
            )?;
            // Schema-only planning keeps the existing single-partition shape.
            registrations.register(alias, &input, Some(node_id), 1)?;
        }
        physical_query_schema(context, &query, node_id).await
    }

    pub(crate) async fn incremental_sql_plan(
        &self,
        query: &ValidatedQuery,
        alias: &str,
        schema: SchemaRef,
        node_id: &str,
    ) -> Result<(
        datafusion::logical_expr::LogicalPlan,
        datafusion::logical_expr::LogicalPlan,
    )> {
        self.ensure_open()?;
        let _guard = self.query_lock.lock().await;
        let context = self.context_for_rows(0, None, "not_evaluated");
        let input = Batch::table(
            vec![RecordBatch::new_empty(schema)],
            BatchMetadata::default(),
        )?;
        #[cfg(test)]
        self.incremental_sql_plan_calls
            .fetch_add(1, Ordering::Relaxed);
        let mut registrations = TableRegistrations::new(context);
        // Schema-only planning keeps the existing single-partition shape.
        registrations.register(alias, &input, Some(node_id), 1)?;
        let state = context.state();
        let raw = state
            .statement_to_plan(query.statement())
            .await
            .map_err(|error| datafusion_error(Some(node_id), error))?;
        let analyzed = state
            .analyzer()
            .execute_and_check(raw.clone(), state.config_options(), |_, _| {})
            .map_err(|error| datafusion_error(Some(node_id), error))?;
        Ok((raw, analyzed))
    }

    pub(crate) const fn compact_runtime_config(&self) -> DataFusionConfig {
        self.config
    }

    pub(crate) fn incremental_sql_plan_sync(
        &self,
        query: &ValidatedQuery,
        alias: &str,
        schema: SchemaRef,
        node_id: &str,
        reservation: datafusion::execution::memory_pool::MemoryReservation,
    ) -> Result<compact::PaidSqlPlan> {
        compact::plan(self, query, alias, schema, node_id, reservation)
    }

    pub(crate) fn retained_sql_plan_sync(
        &self,
        query: &ValidatedQuery,
        alias: &str,
        schema: SchemaRef,
        node_id: &str,
        reservation: datafusion::execution::memory_pool::MemoryReservation,
    ) -> Result<compact::PaidSqlPlan> {
        compact::plan_retained(self, query, alias, schema, node_id, reservation)
    }

    #[cfg(test)]
    pub(crate) fn incremental_planner_context(&self, rows: usize) -> &SessionContext {
        self.context_for_rows(rows, None, "not_evaluated")
    }

    pub(crate) fn incremental_reservation(
        &self,
        node_id: &str,
    ) -> datafusion::execution::memory_pool::MemoryReservation {
        datafusion::execution::memory_pool::MemoryConsumer::new(format!(
            "sql-incremental:{node_id}"
        ))
        .register(&self.memory_pool)
    }

    pub(crate) fn compact_state_reservation(
        &self,
        node: &str,
    ) -> datafusion::execution::memory_pool::MemoryReservation {
        let pool: Arc<dyn datafusion::execution::memory_pool::MemoryPool> =
            self.compact_pool().clone();
        datafusion::execution::memory_pool::MemoryConsumer::new(format!("sql-compact:{node}"))
            .register(&pool)
    }

    pub(crate) fn set_compact_state_limit(&self, bytes: Option<u64>, node: &str) -> Result<()> {
        self.compact_pool()
            .set_limit(bytes)
            .map_err(|error| datafusion_error(Some(node), error))
    }

    #[cfg(test)]
    pub(crate) fn compact_state_bytes(&self) -> usize {
        datafusion::execution::memory_pool::MemoryPool::reserved(self.compact_pool().as_ref())
    }

    #[cfg(test)]
    pub(crate) fn take_compact_state_peak(&self) -> usize {
        self.compact_pool().take_peak()
    }

    #[cfg(test)]
    pub(crate) fn incremental_memory_pool(
        &self,
    ) -> Arc<dyn datafusion::execution::memory_pool::MemoryPool> {
        Arc::clone(&self.memory_pool)
    }

    pub(crate) fn incremental_output(
        &self,
        records: Vec<RecordBatch>,
        metadata: BatchMetadata,
    ) -> Result<Batch> {
        self.ensure_open()?;
        let mut batches = Vec::new();
        let mut rows = 0;
        let mut bytes = 0;
        for record in records {
            push_bounded_sql_batch(
                &mut batches,
                &mut rows,
                &mut bytes,
                record,
                MAX_SQL_RESULT_ROWS,
                MAX_SQL_RESULT_BYTES,
            )?;
        }
        Batch::table(batches, metadata)
    }

    /// Executes one read-only SQL query over run-scoped table aliases.
    ///
    /// # Errors
    ///
    /// Returns an error when the runtime is closed, the input map is empty, an
    /// alias or query is invalid, an input is not a table batch, or `DataFusion`
    /// cannot plan or execute the query.
    pub async fn sql(
        &self,
        query: &str,
        tables: &BTreeMap<String, Batch>,
        node_id: Option<&str>,
    ) -> Result<Batch> {
        self.ensure_open()?;
        require_tables(tables)?;
        let parse_start = Instant::now();
        let query = parse_select_query(query)?;
        let sql_parse_ns = nanos(parse_start.elapsed());
        self.execute_query(
            &query,
            sql_parse_ns,
            tables,
            node_id,
            QueryExecution::Standard,
        )
        .await
    }

    /// Executes one query that was validated and parsed when its operator was
    /// built, so the per-call parse phase is skipped.
    pub(crate) async fn sql_validated(
        &self,
        query: &ValidatedQuery,
        tables: &BTreeMap<String, Batch>,
        node_id: Option<&str>,
    ) -> Result<Batch> {
        self.ensure_open()?;
        require_tables(tables)?;
        #[cfg(test)]
        owned::note_legacy_inputs(tables);
        self.execute_query(query, 0, tables, node_id, QueryExecution::Standard)
            .await
    }

    pub(crate) async fn sql_ordered(
        &self,
        query: &ValidatedQuery,
        tables: &BTreeMap<String, Batch>,
        node_id: Option<&str>,
    ) -> Result<Batch> {
        self.ensure_open()?;
        let mut runtime = Self::new_with_pool(
            crate::pipeline::order::serial_config(self.config),
            Arc::clone(&self.memory_pool),
            Instant::now(),
        )?;
        if self.config.parallelism_mode == DataFusionParallelismMode::Fixed {
            runtime.templates = Arc::clone(&self.templates);
        }
        let output = runtime.sql_validated(query, tables, node_id).await?;
        self.metrics.lock().extend(runtime.metrics());
        Ok(output)
    }

    pub(crate) async fn snapshot_sql(
        &self,
        query: &ValidatedQuery,
        tables: &BTreeMap<String, Batch>,
        node: &str,
        budget: crate::EdgeBudget,
    ) -> Result<Batch> {
        self.ensure_open()?;
        require_tables(tables)?;
        self.execute_query(
            query,
            0,
            tables,
            Some(node),
            QueryExecution::Snapshot(budget),
        )
        .await
    }

    pub(crate) fn replacement_state_pool(&self) -> Arc<crate::state_memory_pool::OwnedStatePool> {
        Arc::new(crate::state_memory_pool::OwnedStatePool::new(
            Arc::clone(&self.memory_pool),
            "sql_replacement_state_budget.max_bytes",
            "SQL replacement state exceeds max_bytes",
        ))
    }
    pub(crate) fn snapshot_state_pool(&self) -> Arc<crate::state_memory_pool::OwnedStatePool> {
        Arc::new(crate::state_memory_pool::OwnedStatePool::new(
            Arc::clone(&self.memory_pool),
            "snapshot-sql-owned",
            "snapshot_sql owned state exceeds max_bytes",
        ))
    }

    /// Plans a row-local stream expression once from its exact input schema.
    pub(crate) async fn compile_stream_expression(
        &self,
        query: &ValidatedQuery,
        input: SchemaRef,
        node_id: &str,
    ) -> Result<Option<Arc<CompiledExpression>>> {
        self.compile_stream_expression_for_alias(query, "input", input, node_id)
            .await
    }

    /// Plans a row-local stream expression once for a named input alias.
    pub(crate) async fn compile_stream_expression_for_alias(
        &self,
        query: &ValidatedQuery,
        alias: &str,
        input: SchemaRef,
        node_id: &str,
    ) -> Result<Option<Arc<CompiledExpression>>> {
        self.ensure_open()?;
        #[cfg(test)]
        expression_prepare_observer::record(node_id);
        let input = Batch::table(
            vec![RecordBatch::new_empty(input)],
            BatchMetadata::default(),
        )?;
        let tables = BTreeMap::from([(alias.to_owned(), input)]);
        let context = self.context_for_rows(0, None, "not_evaluated");
        let planned = self
            .prepare_query(context, query, &tables, Some(node_id))
            .await?;
        let partitions = planned.task_ctx.session_config().target_partitions();
        Ok(self
            .templates
            .find(query.text(), &tables, partitions)
            .and_then(|template| template.compiled_expression()))
    }

    pub(crate) async fn stream_expression(
        &self,
        query: &ValidatedQuery,
        tables: &BTreeMap<String, Batch>,
        node_id: &str,
        context: &crate::operator::StreamOperatorContext<'_>,
    ) -> Result<Batch> {
        self.ensure_open()?;
        if self.selected_udfs.is_empty()
            && let Some(compiled) = self.cached_expression(query, tables)
        {
            let input = tables.values().next().expect("single-table template");
            return compiled.evaluate(input, node_id, context).await;
        }
        if !self.stream_operator || !self.selected_udfs.is_empty() {
            return self.sql_validated(query, tables, Some(node_id)).await;
        }
        require_tables(tables)?;
        #[cfg(test)]
        owned::note_legacy_inputs(tables);
        self.execute_query(
            query,
            0,
            tables,
            Some(node_id),
            QueryExecution::RowLocal(context),
        )
        .await
    }

    fn cached_expression(
        &self,
        query: &ValidatedQuery,
        tables: &BTreeMap<String, Batch>,
    ) -> Option<Arc<CompiledExpression>> {
        self.templates
            .find(query.text(), tables, self.active_partitions()?)?
            .compiled_expression()
    }

    /// The partition count the open session plans with; templates captured
    /// under one count are never bound under another.
    fn active_partitions(&self) -> Option<usize> {
        self.parallelism_decision
            .get()
            .map(|decision| decision.effective_partitions)
    }

    fn resolve_decision(
        &self,
        input_rows: usize,
        active_entities: Option<usize>,
        active_entities_source: &'static str,
    ) -> &DataFusionParallelismDecision {
        let decision = self.parallelism_decision.get_or_init(|| {
            let available_parallelism =
                std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
            let mut decision = parallelism_decision(
                &self.config,
                input_rows,
                active_entities,
                available_parallelism,
            );
            decision.active_entities_source = active_entities_source;
            decision
        });
        self.effective_target_partitions
            .store(decision.effective_partitions, Ordering::Release);
        decision
    }

    fn lightweight_task_ctx(&self, target_partitions: usize) -> Arc<TaskContext> {
        let session = SessionConfig::new()
            .with_batch_size(self.config.batch_size)
            .with_target_partitions(target_partitions);
        Arc::new(TaskContext::new(
            None,
            String::new(),
            session,
            std::collections::HashMap::new(),
            std::collections::HashMap::new(),
            std::collections::HashMap::new(),
            std::collections::HashMap::new(),
            Arc::clone(self.runtime_env()),
        ))
    }

    fn try_bind_template_sessionless<'a>(
        &self,
        query: &ValidatedQuery,
        tables: &BTreeMap<String, Batch>,
        node_id: Option<&str>,
        target_partitions: usize,
    ) -> Result<Option<PlannedQuery<'a>>> {
        if self.input_partitions != 1 || self.context.get().is_some() {
            return Ok(None);
        }
        let Some(template) = self.templates.find(query.text(), tables, target_partitions) else {
            return Ok(None);
        };
        let task_ctx = self.lightweight_task_ctx(target_partitions);
        self.bind_template(task_ctx, &template, tables, node_id)
    }

    async fn plan_or_bind_query<'a>(
        &'a self,
        query: &ValidatedQuery,
        tables: &BTreeMap<String, Batch>,
        node_id: Option<&str>,
        snapshot: bool,
        decision_inputs: (usize, Option<usize>, &'static str),
    ) -> Result<(PlannedQuery<'a>, u64)> {
        let (input_rows, active_entities, active_entities_source) = decision_inputs;
        if !snapshot {
            let decision =
                self.resolve_decision(input_rows, active_entities, active_entities_source);
            if let Some(planned) = self.try_bind_template_sessionless(
                query,
                tables,
                node_id,
                decision.effective_partitions,
            )? {
                return Ok((planned, 0));
            }
        }
        let context_preexisting = self.context.get().is_some();
        let session_state_create_start = Instant::now();
        let context = self.context_for_rows(input_rows, active_entities, active_entities_source);
        let session_state_create_ns =
            u64::from(!context_preexisting) * nanos(session_state_create_start.elapsed());
        let planned = if snapshot {
            self.prepare_snapshot(context, query, tables, node_id)
                .await?
        } else {
            self.prepare_query(context, query, tables, node_id).await?
        };
        Ok((planned, session_state_create_ns))
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the ordered phase boundaries are kept together so benchmark attribution cannot drift"
    )]
    async fn execute_query(
        &self,
        query: &ValidatedQuery,
        sql_parse_ns: u64,
        tables: &BTreeMap<String, Batch>,
        node_id: Option<&str>,
        execution: QueryExecution<'_>,
    ) -> Result<Batch> {
        // Declared before registrations so alias cleanup runs before unlock.
        let query_guard = self.query_lock.lock().await;
        self.ensure_open()?;
        let input_rows = tables.values().fold(0_usize, |total, batch| {
            total.saturating_add(batch.num_rows())
        });
        let (active_entities, active_entities_source) = active_entities(tables, input_rows);
        let snapshot_budget = match execution {
            QueryExecution::Snapshot(budget) => Some(budget),
            _ => None,
        };
        let context_preexisting = self.context.get().is_some();
        let (planned, session_state_create_ns) = self
            .plan_or_bind_query(
                query,
                tables,
                node_id,
                snapshot_budget.is_some(),
                (input_rows, active_entities, active_entities_source),
            )
            .await?;
        // Planning just captured the immutable template, including its empty
        // scan. Release the original plan and its registrations before awaiting
        // any worker. Unsupported shapes execute the plan we already built.
        if let (QueryExecution::RowLocal(stream), Some(node)) = (execution, node_id)
            && let Some(compiled) = self.cached_expression(query, tables)
            && compiled.supports_parallel()
        {
            drop(planned);
            drop(query_guard);
            let input = tables.values().next().expect("single-table template");
            return Box::pin(compiled.evaluate(input, node, stream)).await;
        }
        let planning_ns = sql_parse_ns
            .saturating_add(planned.logical_planning_ns)
            .saturating_add(planned.physical_planning_ns);

        let execution_start = Instant::now();
        let metrics_plan = Arc::clone(&planned.physical_plan);
        let stream = execute_stream(planned.physical_plan, Arc::clone(&planned.task_ctx))
            .map_err(|error| datafusion_error(node_id, error))?;
        let stream_open_ns = nanos(execution_start.elapsed());
        let collected = collect_bounded(
            stream,
            metrics_plan.schema(),
            execution_start,
            node_id,
            snapshot_budget,
        )
        .await?;
        let execution_ns = stream_open_ns.saturating_add(collected.collect_ns);
        let batch_envelope_start = Instant::now();
        let output = Batch::table(collected.batches, merged_metadata(tables))?;
        if self.stream_operator {
            // Tests distinguish generic SQL fallback from compiled evaluation.
            #[cfg(test)]
            self.next_query.fetch_add(1, Ordering::Relaxed);
            return Ok(output);
        }
        let batch_envelope_ns = nanos(batch_envelope_start.elapsed());
        let output_rows = output.num_rows();
        let (plan_statistics, metrics_traversal_ns) =
            self.plan_statistics(metrics_plan.as_ref(), output_rows);
        let decision = self.decision()?;
        let PlannedQuery {
            logical_plan,
            logical_plan_string_ns,
            logical_planning_ns,
            physical_plan_text,
            physical_plan_string_ns,
            physical_planning_ns,
            physical_planning_count,
            rolling_audit,
            audit_ns,
            input_adapter_ns,
            table_register_ns,
            ..
        } = planned;
        let CollectedOutput {
            execution_to_first_batch_ns,
            execution_remaining_ns,
            collect_ns,
            output_arrow_wrap_ns,
            ..
        } = collected;
        self.metrics.lock().push(DataFusionQueryMetric {
            query_id: self.next_query.fetch_add(1, Ordering::Relaxed),
            node_id: node_id.map(str::to_owned),
            runtime_acquire_ns: self.runtime_acquire_ns,
            session_state_create_ns,
            input_adapter_ns,
            table_register_ns,
            sql_parse_ns,
            logical_planning_ns,
            physical_planning_ns,
            physical_planning_count,
            planning_ns,
            stream_open_ns,
            execution_to_first_batch_ns,
            execution_remaining_ns,
            execution_ns,
            collect_ns,
            output_arrow_wrap_ns,
            audit_ns,
            metrics_traversal_ns,
            logical_plan_string_ns,
            physical_plan_string_ns,
            batch_envelope_ns,
            run_result_ns: 0,
            physical_metric_count: plan_statistics.metric_count,
            output_partition_count: plan_statistics.partition_rows.len(),
            output_partition_rows: plan_statistics.partition_rows,
            window_partition_count: plan_statistics.window_partition_rows.len(),
            window_partition_rows: plan_statistics.window_partition_rows,
            spill_bytes: plan_statistics.spill_bytes,
            elapsed_compute_ns: plan_statistics.elapsed_compute_ns,
            window_compute_ns: plan_statistics.window_compute_ns,
            repartition_sort_compute_ns: plan_statistics.repartition_sort_compute_ns,
            window_operator_count: plan_statistics.window_operator_count,
            repartition_operator_count: plan_statistics.repartition_operator_count,
            sort_operator_count: plan_statistics.sort_operator_count,
            coalesce_operator_count: plan_statistics.coalesce_operator_count,
            output_rows,
            configured_batch_size: self.config.batch_size,
            parallelism_mode: self.config.parallelism_mode,
            configured_target_partitions: self.config.target_partitions,
            requested_target_partitions: decision.requested_partitions,
            effective_target_partitions: self.effective_target_partitions.load(Ordering::Acquire),
            available_parallelism: decision.available_parallelism,
            max_partitions: self.config.max_partitions,
            min_rows_per_partition: self.config.min_rows_per_partition,
            small_rows_threshold: self.config.small_rows_threshold,
            parallelism_decision_reused: context_preexisting,
            decision_input_rows: decision.input_rows,
            decision_active_entities: decision.active_entities,
            decision_active_entities_source: decision.active_entities_source.into(),
            input_rows,
            active_entities,
            active_entities_source: active_entities_source.into(),
            partition_limit_reason: decision.limit_reason.into(),
            rolling_rewrite_enabled: self.config.enable_rolling_rewrite,
            diagnostics_collected: self.config.collect_diagnostics,
            rolling_candidate_windows: rolling_audit.candidate_windows,
            rolling_rewritten_windows: rolling_audit.rewritten_windows,
            rolling_fallback_reasons: rolling_audit.fallback_reasons,
            logical_plan,
            physical_plan: physical_plan_text,
        });
        Ok(output)
    }

    pub fn metrics(&self) -> Vec<DataFusionQueryMetric> {
        self.metrics.lock().clone()
    }

    pub(crate) fn metrics_len(&self) -> usize {
        self.metrics.lock().len()
    }

    pub(crate) fn reorder_metrics_since(&self, start: usize, wave_order: &[&str]) {
        let mut guard = self.metrics.lock();
        if start >= guard.len() {
            return;
        }
        guard[start..].sort_by_key(|metric| {
            let id = metric.node_id.as_deref();
            wave_order
                .iter()
                .position(|&name| Some(name) == id)
                .unwrap_or(usize::MAX)
        });
    }

    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
    }

    /// Binds a cached template when one matches; otherwise registers the
    /// tables and plans the query.
    async fn prepare_query<'a>(
        &self,
        context: &'a SessionContext,
        query: &ValidatedQuery,
        tables: &BTreeMap<String, Batch>,
        node_id: Option<&str>,
    ) -> Result<PlannedQuery<'a>> {
        if self.input_partitions == 1
            && let Some(partitions) = self.active_partitions()
            && let Some(template) = self.templates.find(query.text(), tables, partitions)
            && let Some(planned) =
                self.bind_template(context.task_ctx(), &template, tables, node_id)?
        {
            return Ok(planned);
        }
        self.plan_query(context, query, tables, node_id, false)
            .await
    }

    fn allow_snapshot_scan(&self, tables: &BTreeMap<String, Batch>) -> bool {
        self.stream_operator
            && self.selected_udfs.is_empty()
            && self.input_partitions == 1
            && self.active_partitions() == Some(1)
            && tables.len() == 1
    }

    fn can_capture_template(
        &self,
        projected_join: bool,
        snapshot: bool,
        tables: &BTreeMap<String, Batch>,
        plan: &dyn datafusion::physical_plan::ExecutionPlan,
    ) -> bool {
        // A projected join scan no longer identifies the full registered table.
        if projected_join {
            return false;
        }
        if snapshot {
            self.allow_snapshot_scan(tables) && direct_scan(plan)
        } else {
            self.input_partitions == 1
        }
    }

    /// Rebind only a bare scan. Collection still enforces the current
    /// snapshot's edge limits even when its schema matches an earlier input.
    async fn prepare_snapshot<'a>(
        &self,
        context: &'a SessionContext,
        query: &ValidatedQuery,
        tables: &BTreeMap<String, Batch>,
        node_id: Option<&str>,
    ) -> Result<PlannedQuery<'a>> {
        if self.allow_snapshot_scan(tables)
            && let Some(template) = self.templates.find(query.text(), tables, 1)
            && template.is_direct_scan()
            && let Some(planned) =
                self.bind_template(context.task_ctx(), &template, tables, node_id)?
        {
            return Ok(planned);
        }
        self.plan_query(context, query, tables, node_id, true).await
    }

    /// Plans one query, timing the logical and physical phases exactly as
    /// the benchmark attribution defines them.
    async fn plan_query<'a>(
        &self,
        context: &'a SessionContext,
        query: &ValidatedQuery,
        tables: &BTreeMap<String, Batch>,
        node_id: Option<&str>,
        snapshot: bool,
    ) -> Result<PlannedQuery<'a>> {
        let (registrations, input_adapter_ns, table_register_ns) =
            register_tables(context, tables, node_id, self.input_partitions, query)?;
        let diagnostics = !self.stream_operator && self.config.collect_diagnostics;
        let logical_planning_start = Instant::now();
        let dataframe = plan_statement(context, query)
            .await
            .map_err(|error| datafusion_error(node_id, error))?;
        let (logical_plan, logical_plan_string_ns) = diagnostic(diagnostics, || {
            dataframe.logical_plan().display_indent_schema().to_string()
        });
        let logical_planning_ns = nanos(logical_planning_start.elapsed());

        let physical_planning_start = Instant::now();
        let partitions = context.task_ctx().session_config().target_partitions();
        let can_use_logical = self.input_partitions == 1 && self.selected_udfs.is_empty();
        let allow_projection = can_use_logical && self.allow_native_projection;
        let allow_unordered = can_use_logical && self.allow_unordered_native(node_id);
        let native_plan = native::plan(
            query,
            tables,
            Arc::new(dataframe.schema().as_arrow().clone()),
            (allow_projection || allow_unordered).then_some(dataframe.logical_plan()),
            native::NativePlanOptions {
                partitions,
                allow_native_projection: allow_projection,
                allow_unordered_native: allow_unordered,
                window_buffers: &self.templates.window_buffers,
                config: &self.config,
            },
        )
        .await;
        let (physical_plan, native_audit) = match native_plan {
            Some((plan, audit)) => (plan, Some(audit)),
            None => (
                dataframe
                    .create_physical_plan()
                    .await
                    .map_err(|error| datafusion_error(node_id, error))?,
                None,
            ),
        };
        let (physical_plan_text, physical_plan_string_ns) = diagnostic(diagnostics, || {
            displayable(physical_plan.as_ref()).indent(true).to_string()
        });
        let audit_start = Instant::now();
        let rolling_audit = native_audit.unwrap_or_else(|| self.rolling_rewrite_audit.snapshot());
        let audit_ns = nanos(audit_start.elapsed());
        let physical_planning_ns = nanos(physical_planning_start.elapsed());
        if self.can_capture_template(
            registrations.projected_join,
            snapshot,
            tables,
            physical_plan.as_ref(),
        ) {
            self.templates.capture(&TemplateCandidate {
                allow_stream_topk: self.stream_operator && self.selected_udfs.is_empty(),
                query: query.text(),
                tables,
                partitions,
                logical: dataframe.logical_plan(),
                physical: &physical_plan,
                logical_plan: &logical_plan,
                physical_plan_text: &physical_plan_text,
            });
        }
        Ok(PlannedQuery {
            task_ctx: Arc::new(dataframe.task_ctx()),
            physical_plan,
            logical_plan,
            logical_plan_string_ns,
            logical_planning_ns,
            physical_plan_text,
            physical_plan_string_ns,
            physical_planning_ns,
            physical_planning_count: 1,
            rolling_audit,
            audit_ns,
            input_adapter_ns,
            table_register_ns,
            _registrations: Some(registrations),
        })
    }

    fn plan_statistics(
        &self,
        plan: &dyn datafusion::physical_plan::ExecutionPlan,
        output_rows: usize,
    ) -> (PhysicalPlanStatistics, u64) {
        diagnostic(self.config.collect_diagnostics, || {
            physical_plan_statistics(plan, output_rows)
        })
    }

    fn decision(&self) -> Result<&DataFusionParallelismDecision> {
        self.parallelism_decision
            .get()
            .ok_or_else(|| CalcFlowError::Internal {
                message: "DataFusion context initialized without a parallelism decision".into(),
            })
    }

    /// Resolves the effective worker count for native batch expression
    /// execution using the same parallelism policy as `DataFusion`.
    pub(crate) fn native_expression_workers(&self, input: &Batch) -> usize {
        self.native_expression_decision(input)
            .0
            .effective_partitions
            .max(1)
    }

    fn native_expression_decision(&self, input: &Batch) -> (DataFusionParallelismDecision, bool) {
        if let Some(decision) = self.parallelism_decision.get() {
            return (*decision, true);
        }
        let input_rows = input.num_rows();
        let available = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        let (entities, entities_source) = single_batch_active_entities(input, input_rows);
        let mut decision = parallelism_decision(&self.config, input_rows, entities, available);
        decision.active_entities_source = entities_source;
        (decision, false)
    }

    /// Records a query metric for a computed batch `ExpressionOperator` that
    /// executed directly on the native Arrow path without initializing a
    /// `DataFusion` session.
    pub(crate) fn record_native_expression_metric(
        &self,
        node_id: Option<&str>,
        input: &Batch,
        output_rows: usize,
        execution_ns: u64,
        lanes: usize,
    ) {
        self.record_native_expression_metric_stage(
            node_id,
            input,
            input.num_rows(),
            output_rows,
            execution_ns,
            lanes,
        );
    }

    pub(crate) fn record_native_expression_metric_stage(
        &self,
        node_id: Option<&str>,
        input: &Batch,
        input_rows: usize,
        output_rows: usize,
        execution_ns: u64,
        lanes: usize,
    ) {
        let (active_entities, active_entities_source) =
            single_batch_active_entities(input, input.num_rows());
        let (decision, reused) = self.native_expression_decision(input);
        let physical_plan = if self.config.collect_diagnostics {
            format!("CalcFlowNativeExpressionExec: route=native_arrow, parallelism={lanes}")
        } else {
            String::new()
        };
        self.metrics.lock().push(DataFusionQueryMetric {
            query_id: self.next_query.fetch_add(1, Ordering::Relaxed),
            node_id: node_id.map(str::to_owned),
            runtime_acquire_ns: self.runtime_acquire_ns,
            session_state_create_ns: 0,
            input_adapter_ns: 0,
            table_register_ns: 0,
            sql_parse_ns: 0,
            logical_planning_ns: 0,
            physical_planning_ns: 0,
            physical_planning_count: 0,
            planning_ns: 0,
            stream_open_ns: 0,
            execution_to_first_batch_ns: execution_ns,
            execution_remaining_ns: 0,
            execution_ns,
            collect_ns: 0,
            output_arrow_wrap_ns: 0,
            audit_ns: 0,
            metrics_traversal_ns: 0,
            logical_plan_string_ns: 0,
            physical_plan_string_ns: 0,
            batch_envelope_ns: 0,
            run_result_ns: 0,
            physical_metric_count: 0,
            output_partition_count: 1,
            output_partition_rows: vec![output_rows],
            window_partition_count: 0,
            window_partition_rows: Vec::new(),
            spill_bytes: 0,
            elapsed_compute_ns: usize::try_from(execution_ns).unwrap_or(usize::MAX),
            window_compute_ns: 0,
            repartition_sort_compute_ns: 0,
            window_operator_count: 0,
            repartition_operator_count: 0,
            sort_operator_count: 0,
            coalesce_operator_count: 0,
            output_rows,
            configured_batch_size: self.config.batch_size,
            parallelism_mode: self.config.parallelism_mode,
            configured_target_partitions: self.config.target_partitions,
            requested_target_partitions: decision.requested_partitions,
            effective_target_partitions: decision.effective_partitions,
            available_parallelism: decision.available_parallelism,
            max_partitions: self.config.max_partitions,
            min_rows_per_partition: self.config.min_rows_per_partition,
            small_rows_threshold: self.config.small_rows_threshold,
            parallelism_decision_reused: reused,
            decision_input_rows: decision.input_rows,
            decision_active_entities: decision.active_entities,
            decision_active_entities_source: decision.active_entities_source.into(),
            input_rows,
            active_entities,
            active_entities_source: active_entities_source.into(),
            partition_limit_reason: decision.limit_reason.into(),
            rolling_rewrite_enabled: self.config.enable_rolling_rewrite,
            diagnostics_collected: self.config.collect_diagnostics,
            rolling_candidate_windows: 0,
            rolling_rewritten_windows: 0,
            rolling_fallback_reasons: Vec::new(),
            logical_plan: String::new(),
            physical_plan,
        });
    }

    /// Freeze a whole-batch policy without eagerly creating the session.
    pub(crate) fn prepare_batch_sql_parallelism(
        &mut self,
        input_rows: usize,
        row_local_projection: bool,
    ) {
        if !matches!(
            self.config.parallelism_mode,
            DataFusionParallelismMode::Auto
                | DataFusionParallelismMode::AutoRows
                | DataFusionParallelismMode::AutoPlan
        ) {
            return;
        }
        self.parallelism_decision.get_or_init(|| {
            let available = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
            let mut decision = batch_sql_parallelism_decision(&self.config, input_rows, available);
            if row_local_projection
                && self.config.parallelism_mode == DataFusionParallelismMode::AutoPlan
            {
                decision.requested_partitions = 1;
                decision.effective_partitions = 1;
                decision.limit_reason = "row_local_projection";
            }
            decision
        });
    }

    #[cfg(test)]
    fn context(&self) -> &SessionContext {
        self.context_for_rows(0, None, "not_evaluated")
    }

    fn context_for_rows(
        &self,
        input_rows: usize,
        active_entities: Option<usize>,
        active_entities_source: &'static str,
    ) -> &SessionContext {
        self.context.get_or_init(|| {
            let decision =
                self.resolve_decision(input_rows, active_entities, active_entities_source);
            let target_partitions = decision.effective_partitions;
            let session = SessionConfig::new()
                .with_batch_size(self.config.batch_size)
                .with_target_partitions(target_partitions);
            let state = SessionStateBuilder::new()
                .with_runtime_env(Arc::clone(self.runtime_env()))
                .with_config(session)
                .with_default_features()
                .with_optimizer_rule(Arc::new(UInt64ModuloPredicate))
                .with_optimizer_rule(Arc::new(TimestampIntervalArithmetic))
                .with_optimizer_rule(Arc::new(SharedWindowSortRule));
            let state = if self.config.enable_rolling_rewrite {
                state
                    .with_query_planner(Arc::new(CalcFlowQueryPlanner::new(Arc::clone(
                        &self.rolling_rewrite_audit,
                    ))))
                    .build()
            } else {
                state.build()
            };
            let context = SessionContext::new_with_state(state);
            context.register_udf(
                datafusion_functions_nested::position::array_position_udf()
                    .as_ref()
                    .clone(),
            );
            for (_, udf) in &self.selected_udfs {
                context.register_udf(udf.as_ref().clone());
            }
            context
        })
    }

    fn ensure_open(&self) -> Result<()> {
        if self.closed.load(Ordering::Acquire) {
            Err(CalcFlowError::InvalidArgument {
                field: "runtime".into(),
                message: "is closed".into(),
            })
        } else {
            Ok(())
        }
    }
}

pub(crate) fn push_bounded_sql_batch(
    batches: &mut Vec<RecordBatch>,
    rows: &mut usize,
    bytes: &mut usize,
    batch: RecordBatch,
    max_rows: usize,
    max_bytes: usize,
) -> Result<()> {
    (*rows, *bytes) = bounded_sql_batch_size(*rows, *bytes, &batch, max_rows, max_bytes)?;
    batches.push(batch);
    Ok(())
}

pub(crate) fn bounded_sql_batch_size(
    rows: usize,
    bytes: usize,
    batch: &RecordBatch,
    max_rows: usize,
    max_bytes: usize,
) -> Result<(usize, usize)> {
    let next_rows = rows.checked_add(batch.num_rows());
    let next_bytes = batch
        .columns()
        .iter()
        .try_fold(Some(bytes), |total, array| {
            let size = array.to_data().get_slice_memory_size().map_err(|error| {
                CalcFlowError::InvalidArgument {
                    field: "query.result".into(),
                    message: format!("Arrow slice memory could not be measured: {error}"),
                }
            })?;
            Ok::<_, CalcFlowError>(total.and_then(|total| total.checked_add(size)))
        })?;
    if next_rows.is_none_or(|count| count > max_rows)
        || next_bytes.is_none_or(|count| count > max_bytes)
    {
        return Err(CalcFlowError::InvalidArgument {
            field: "query.result".into(),
            message: format!(
                "result exceeds {max_rows} rows or {max_bytes} bytes of visible Arrow slices"
            ),
        });
    }
    Ok((
        next_rows.expect("bounded row count is present"),
        next_bytes.expect("bounded byte count is present"),
    ))
}

#[derive(Default)]
struct PhysicalPlanStatistics {
    metric_count: usize,
    partition_rows: Vec<usize>,
    window_partition_rows: Vec<usize>,
    spill_bytes: usize,
    elapsed_compute_ns: usize,
    window_compute_ns: usize,
    repartition_sort_compute_ns: usize,
    window_operator_count: usize,
    repartition_operator_count: usize,
    sort_operator_count: usize,
    coalesce_operator_count: usize,
}

fn physical_plan_statistics(
    plan: &dyn datafusion::physical_plan::ExecutionPlan,
    output_rows: usize,
) -> PhysicalPlanStatistics {
    // The recursive accumulator keeps every physical metric on the same plan
    // traversal so operator and timing totals cannot observe different trees.
    // #lizard forgives
    use datafusion::physical_plan::metrics::MetricValue;

    let partition_count = plan.output_partitioning().partition_count().max(1);
    let mut statistics = PhysicalPlanStatistics {
        partition_rows: vec![0; partition_count],
        ..PhysicalPlanStatistics::default()
    };
    let name = plan.name();
    let is_window = name.contains("WindowAggExec")
        || name.contains("CalcFlowRollingExec")
        || matches!(
            name,
            "CalcFlowOrderedAvgExec"
                | "CalcFlowOrderedCsMeanExec"
                | "CalcFlowOrderedRollingExec"
                | "CalcFlowOrderedArgExtremaExec"
                | "CalcFlowOrderedUniqueExec"
        );
    let is_repartition = name.contains("RepartitionExec");
    let is_sort = name.contains("SortExec");
    statistics.window_operator_count = usize::from(is_window);
    statistics.repartition_operator_count = usize::from(is_repartition);
    statistics.sort_operator_count = usize::from(is_sort);
    statistics.coalesce_operator_count = usize::from(name.contains("Coalesce"));
    if let Some(metrics) = plan.metrics() {
        statistics.metric_count = metrics.iter().count();
        for metric in metrics.iter() {
            if matches!(metric.value(), MetricValue::OutputRows(_)) {
                if let Some(partition) = metric.partition() {
                    if let Some(rows) = statistics.partition_rows.get_mut(partition) {
                        *rows = rows.saturating_add(metric.value().as_usize());
                    }
                } else if partition_count == 1 {
                    statistics.partition_rows[0] =
                        statistics.partition_rows[0].saturating_add(metric.value().as_usize());
                }
            }
        }
    }
    if partition_count == 1 && statistics.partition_rows[0] == 0 {
        statistics.partition_rows[0] = output_rows;
    }
    if is_window {
        statistics
            .window_partition_rows
            .clone_from(&statistics.partition_rows);
    }
    for child in plan.children() {
        let child = physical_plan_statistics(child.as_ref(), 0);
        statistics.metric_count = statistics.metric_count.saturating_add(child.metric_count);
        statistics.spill_bytes = statistics.spill_bytes.saturating_add(child.spill_bytes);
        statistics.elapsed_compute_ns = statistics
            .elapsed_compute_ns
            .saturating_add(child.elapsed_compute_ns);
        statistics.window_compute_ns = statistics
            .window_compute_ns
            .saturating_add(child.window_compute_ns);
        statistics.repartition_sort_compute_ns = statistics
            .repartition_sort_compute_ns
            .saturating_add(child.repartition_sort_compute_ns);
        statistics.window_operator_count = statistics
            .window_operator_count
            .saturating_add(child.window_operator_count);
        statistics.repartition_operator_count = statistics
            .repartition_operator_count
            .saturating_add(child.repartition_operator_count);
        statistics.sort_operator_count = statistics
            .sort_operator_count
            .saturating_add(child.sort_operator_count);
        statistics.coalesce_operator_count = statistics
            .coalesce_operator_count
            .saturating_add(child.coalesce_operator_count);
        if statistics.window_partition_rows.is_empty() {
            statistics.window_partition_rows = child.window_partition_rows;
        }
    }
    if let Some(metrics) = plan.metrics() {
        let elapsed_compute_ns = metrics.elapsed_compute().unwrap_or(0);
        statistics.spill_bytes = statistics
            .spill_bytes
            .saturating_add(metrics.spilled_bytes().unwrap_or(0));
        statistics.elapsed_compute_ns = statistics
            .elapsed_compute_ns
            .saturating_add(elapsed_compute_ns);
        if is_window {
            statistics.window_compute_ns = statistics
                .window_compute_ns
                .saturating_add(elapsed_compute_ns);
        }
        if is_repartition || is_sort {
            statistics.repartition_sort_compute_ns = statistics
                .repartition_sort_compute_ns
                .saturating_add(elapsed_compute_ns);
        }
    }
    statistics
}

#[derive(Clone, Copy, Debug)]
struct DataFusionParallelismDecision {
    requested_partitions: usize,
    effective_partitions: usize,
    available_parallelism: usize,
    limit_reason: &'static str,
    input_rows: usize,
    active_entities: Option<usize>,
    active_entities_source: &'static str,
}

fn batch_sql_parallelism_decision(
    config: &DataFusionConfig,
    input_rows: usize,
    available_parallelism: usize,
) -> DataFusionParallelismDecision {
    let available_parallelism = available_parallelism.max(1);
    let requested_partitions = available_parallelism.min(config.max_partitions);
    let work_cap = input_rows.div_ceil(config.min_rows_per_partition).max(1);
    let effective_partitions = if input_rows < config.small_rows_threshold {
        1
    } else {
        requested_partitions.min(work_cap)
    };
    let limit_reason = if input_rows == 0 {
        "empty_input"
    } else if input_rows < config.small_rows_threshold {
        "small_input"
    } else if work_cap < requested_partitions {
        "minimum_rows_per_partition"
    } else if config.max_partitions <= available_parallelism {
        "configured_max_partitions"
    } else {
        "available_parallelism"
    };
    DataFusionParallelismDecision {
        requested_partitions,
        effective_partitions,
        available_parallelism,
        limit_reason,
        input_rows,
        active_entities: None,
        active_entities_source: "batch_multi_input_sql",
    }
}

fn parallelism_decision(
    config: &DataFusionConfig,
    input_rows: usize,
    active_entities: Option<usize>,
    available_parallelism: usize,
) -> DataFusionParallelismDecision {
    // The ordered early returns are the audit trail for every conservative
    // partition cap and intentionally remain in one decision function.
    // #lizard forgives
    let available_parallelism = available_parallelism.max(1);
    let requested_partitions = match config.parallelism_mode {
        DataFusionParallelismMode::Fixed => config.target_partitions,
        DataFusionParallelismMode::Auto
        | DataFusionParallelismMode::AutoRows
        | DataFusionParallelismMode::AutoPlan => available_parallelism.min(config.max_partitions),
    };
    let decision = |effective_partitions, limit_reason| DataFusionParallelismDecision {
        requested_partitions,
        effective_partitions,
        available_parallelism,
        limit_reason,
        input_rows,
        active_entities,
        active_entities_source: if active_entities.is_some() {
            "provided"
        } else {
            "missing"
        },
    };

    if input_rows == 0 {
        return decision(1, "empty_input");
    }
    if config.parallelism_mode == DataFusionParallelismMode::Auto {
        if input_rows < config.small_rows_threshold {
            return decision(1, "small_input");
        }
        let Some(active_entities) = active_entities else {
            return decision(1, "missing_active_entities");
        };
        if active_entities < 2 {
            return decision(1, "single_entity");
        }
        let work_cap = input_rows.div_ceil(config.min_rows_per_partition).max(1);
        let effective_partitions = requested_partitions.min(work_cap).min(active_entities);
        let reason = if effective_partitions == active_entities
            && active_entities < requested_partitions.min(work_cap)
        {
            "active_entities"
        } else if effective_partitions == work_cap && work_cap < requested_partitions {
            "minimum_rows_per_partition"
        } else if config.max_partitions <= available_parallelism {
            "configured_max_partitions"
        } else {
            "available_parallelism"
        };
        return decision(effective_partitions, reason);
    }
    if matches!(
        config.parallelism_mode,
        DataFusionParallelismMode::AutoRows | DataFusionParallelismMode::AutoPlan
    ) {
        if input_rows < config.small_rows_threshold {
            return decision(1, "small_input");
        }
        let work_cap = input_rows.div_ceil(config.min_rows_per_partition).max(1);
        let mut effective_partitions = requested_partitions.min(work_cap);
        let mut reason = if effective_partitions == work_cap && work_cap < requested_partitions {
            "minimum_rows_per_partition"
        } else if config.max_partitions <= available_parallelism {
            "configured_max_partitions"
        } else {
            "available_parallelism"
        };
        // Trusted entity statistics only tighten the row-based request. Unlike
        // `Auto`, their absence never pins the run to one partition.
        if let Some(entities) = active_entities {
            if entities < 2 {
                return decision(1, "single_entity");
            }
            if effective_partitions > entities {
                effective_partitions = entities;
                reason = "active_entities";
            }
        }
        return decision(effective_partitions, reason);
    }

    let work_cap = input_rows.div_ceil(config.min_rows_per_partition).max(1);
    let effective_partitions = requested_partitions.min(work_cap);
    decision(
        effective_partitions,
        if effective_partitions < requested_partitions {
            "minimum_rows_per_partition"
        } else {
            "configured_target_partitions"
        },
    )
}

fn single_batch_active_entities(batch: &Batch, input_rows: usize) -> (Option<usize>, &'static str) {
    let Some(value) = batch
        .metadata()
        .attributes()
        .get(DATAFUSION_ACTIVE_ENTITIES_METADATA_KEY)
    else {
        return (None, "missing");
    };
    let Some(active_entities) = value.as_u64().and_then(|value| usize::try_from(value).ok()) else {
        return (None, "invalid");
    };
    if active_entities == 0 || active_entities > input_rows {
        return (None, "invalid");
    }
    (Some(active_entities), "batch_metadata")
}

fn active_entities(
    tables: &BTreeMap<String, Batch>,
    input_rows: usize,
) -> (Option<usize>, &'static str) {
    let mut values = tables.values();
    let Some(batch) = values.next() else {
        return (None, "missing");
    };
    if values.next().is_some() {
        return (None, "multiple_inputs");
    }
    single_batch_active_entities(batch, input_rows)
}

fn validate_udf_sql_namespace<'a>(
    selected: impl IntoIterator<Item = (&'a UdfReference, &'a ScalarUDF)>,
) -> Result<()> {
    let mut owners: BTreeMap<&str, &UdfReference> = BTreeMap::new();
    for (reference, udf) in selected {
        for sql_name in std::iter::once(udf.name()).chain(udf.aliases().iter().map(String::as_str))
        {
            if let Some(&owner) = owners.get(sql_name) {
                if owner != reference {
                    return Err(CalcFlowError::Compile {
                        message: format!(
                            "DataFusion SQL name '{sql_name}' collides between {}:{}@{} ({:?}) and {}:{}@{} ({:?})",
                            owner.provider(),
                            owner.name(),
                            owner.version(),
                            owner.kind(),
                            reference.provider(),
                            reference.name(),
                            reference.version(),
                            reference.kind()
                        ),
                    });
                }
            } else {
                owners.insert(sql_name, reference);
            }
        }
    }
    Ok(())
}

/// Splits the record batches of one input table into contiguous, roughly equal
/// partitions for the benchmark-only input-partition experiment.
///
/// A single partition keeps the exact existing registration shape. Empty inputs
/// stay one empty partition, and a request larger than the batch count is
/// capped at the batch count so every partition holds at least one batch.
pub(crate) fn split_record_batches(
    batches: &[RecordBatch],
    partitions: usize,
) -> Vec<Vec<RecordBatch>> {
    if partitions <= 1 || batches.len() <= 1 {
        return vec![batches.to_vec()];
    }
    let count = partitions.min(batches.len());
    let base = batches.len() / count;
    let remainder = batches.len() % count;
    let mut result = Vec::with_capacity(count);
    let mut start = 0;
    for index in 0..count {
        let width = base + usize::from(index < remainder);
        result.push(batches[start..start + width].to_vec());
        start += width;
    }
    result
}

#[path = "datafusion_fragments.rs"]
mod fragments;

struct TableRegistrations<'a> {
    context: &'a SessionContext,
    aliases: Vec<String>,
    projected_join: bool,
}

struct TableRegistrationTiming {
    input_adapter_ns: u64,
    table_register_ns: u64,
}

impl<'a> TableRegistrations<'a> {
    fn new(context: &'a SessionContext) -> Self {
        Self {
            context,
            aliases: Vec::new(),
            projected_join: false,
        }
    }

    fn register(
        &mut self,
        alias: &str,
        batch: &Batch,
        node_id: Option<&str>,
        input_partitions: usize,
    ) -> Result<TableRegistrationTiming> {
        if !is_identifier(alias) {
            return Err(registration_error(
                alias,
                node_id,
                "alias must be a SQL identifier",
            ));
        }
        let input_adapter_start = Instant::now();
        let table = batch
            .table_payload()
            .map_err(|error| registration_error(alias, node_id, error))?;
        let provider: Arc<dyn datafusion::catalog::TableProvider> =
            if self.projected_join && table.batches().len() > 1 {
                Arc::new(fragments::FragmentedInput(table.clone()))
            } else {
                let partitions = split_record_batches(table.batches(), input_partitions);
                Arc::new(
                    MemTable::try_new(Arc::clone(table.schema()), partitions)
                        .map_err(|error| registration_error(alias, node_id, error))?,
                )
            };
        let input_adapter_ns = nanos(input_adapter_start.elapsed());
        let table_register_start = Instant::now();
        self.context
            .register_table(alias, provider)
            .map_err(|error| registration_error(alias, node_id, error))?;
        let table_register_ns = nanos(table_register_start.elapsed());
        self.aliases.push(alias.to_owned());
        Ok(TableRegistrationTiming {
            input_adapter_ns,
            table_register_ns,
        })
    }
}

impl Drop for TableRegistrations<'_> {
    fn drop(&mut self) {
        for alias in self.aliases.iter().rev() {
            let _ = self.context.deregister_table(alias.as_str());
        }
    }
}

#[derive(Clone, Copy)]
enum QueryExecution<'a> {
    Standard,
    Snapshot(crate::EdgeBudget),
    RowLocal(&'a crate::operator::StreamOperatorContext<'a>),
}

/// Planned query state carried from the planning phases to execution.
struct PlannedQuery<'a> {
    task_ctx: Arc<TaskContext>,
    physical_plan: Arc<dyn datafusion::physical_plan::ExecutionPlan>,
    logical_plan: String,
    logical_plan_string_ns: u64,
    logical_planning_ns: u64,
    physical_plan_text: String,
    physical_plan_string_ns: u64,
    physical_planning_ns: u64,
    physical_planning_count: u32,
    rolling_audit: RollingRewriteAuditSnapshot,
    audit_ns: u64,
    input_adapter_ns: u64,
    table_register_ns: u64,
    /// Registered aliases are deregistered when the planned query drops.
    _registrations: Option<TableRegistrations<'a>>,
}

/// Bounded query output with its collection-phase timings.
struct CollectedOutput {
    batches: Vec<RecordBatch>,
    execution_to_first_batch_ns: u64,
    execution_remaining_ns: u64,
    collect_ns: u64,
    output_arrow_wrap_ns: u64,
}

/// Runs an optional diagnostic phase, returning its value and duration, or
/// the default value and zero when diagnostics are disabled.
fn diagnostic<T: Default>(enabled: bool, render: impl FnOnce() -> T) -> (T, u64) {
    if !enabled {
        return (T::default(), 0);
    }
    let start = Instant::now();
    let value = render();
    (value, nanos(start.elapsed()))
}

fn register_tables<'a>(
    context: &'a SessionContext,
    tables: &BTreeMap<String, Batch>,
    node_id: Option<&str>,
    input_partitions: usize,
    query: &ValidatedQuery,
) -> Result<(TableRegistrations<'a>, u64, u64)> {
    let mut registrations = TableRegistrations::new(context);
    registrations.projected_join = input_partitions == 1 && fragments::direct_join(query, tables);
    let mut input_adapter_ns = 0_u64;
    let mut table_register_ns = 0_u64;
    for (alias, batch) in tables {
        let timing = registrations.register(alias, batch, node_id, input_partitions)?;
        input_adapter_ns = input_adapter_ns.saturating_add(timing.input_adapter_ns);
        table_register_ns = table_register_ns.saturating_add(timing.table_register_ns);
    }
    Ok((registrations, input_adapter_ns, table_register_ns))
}

/// Collects every result batch under the SQL row and byte bounds.
async fn collect_bounded(
    mut stream: SendableRecordBatchStream,
    result_schema: SchemaRef,
    execution_start: Instant,
    node_id: Option<&str>,
    budget: Option<crate::EdgeBudget>,
) -> Result<CollectedOutput> {
    let collect_start = Instant::now();
    let first_batch = stream
        .next()
        .await
        .transpose()
        .map_err(|error| datafusion_error(node_id, error))?;
    let execution_to_first_batch_ns = nanos(execution_start.elapsed());
    let mut batches = Vec::new();
    let mut output_rows = 0;
    let mut output_bytes = 0;
    if let Some(batch) = first_batch {
        push_bounded_sql_batch(
            &mut batches,
            &mut output_rows,
            &mut output_bytes,
            batch,
            budget.map_or(MAX_SQL_RESULT_ROWS, |b| b.max_rows.min(MAX_SQL_RESULT_ROWS)),
            budget.map_or(MAX_SQL_RESULT_BYTES, |b| {
                b.max_bytes.min(MAX_SQL_RESULT_BYTES)
            }),
        )?;
    }
    let remaining_start = Instant::now();
    while let Some(batch) = stream.next().await {
        push_bounded_sql_batch(
            &mut batches,
            &mut output_rows,
            &mut output_bytes,
            batch.map_err(|error| datafusion_error(node_id, error))?,
            budget.map_or(MAX_SQL_RESULT_ROWS, |b| b.max_rows.min(MAX_SQL_RESULT_ROWS)),
            budget.map_or(MAX_SQL_RESULT_BYTES, |b| {
                b.max_bytes.min(MAX_SQL_RESULT_BYTES)
            }),
        )?;
    }
    let execution_remaining_ns = nanos(remaining_start.elapsed());
    let collect_ns = nanos(collect_start.elapsed());
    // A zero-row result (for example an INNER JOIN with no key-equal pairs)
    // collects to zero RecordBatches; represent it as one zero-row batch,
    // exactly as the Batch::table contract prescribes.
    let output_arrow_wrap_start = Instant::now();
    let batches = if batches.is_empty() {
        vec![RecordBatch::new_empty(result_schema)]
    } else {
        batches
    };
    Ok(CollectedOutput {
        batches,
        execution_to_first_batch_ns,
        execution_remaining_ns,
        collect_ns,
        output_arrow_wrap_ns: nanos(output_arrow_wrap_start.elapsed()),
    })
}

impl DataFusionRuntime {
    fn bind_template<'a>(
        &self,
        task_ctx: Arc<TaskContext>,
        template: &QueryTemplate,
        tables: &BTreeMap<String, Batch>,
        node_id: Option<&str>,
    ) -> Result<Option<PlannedQuery<'a>>> {
        let physical_planning_start = Instant::now();
        let allow_group_by = self.config.enable_rolling_rewrite
            && self.selected_udfs.is_empty()
            && self.allow_unordered_native(node_id);
        let Some(physical_plan) = template
            .bind(tables, allow_group_by, self.config.batch_size)
            .map_err(|error| datafusion_error(node_id, error))?
        else {
            return Ok(None);
        };
        Ok(Some(PlannedQuery {
            task_ctx,
            physical_plan,
            logical_plan: template.logical_plan.clone(),
            logical_plan_string_ns: 0,
            logical_planning_ns: 0,
            physical_plan_text: template.physical_plan_text.clone(),
            physical_plan_string_ns: 0,
            physical_planning_ns: nanos(physical_planning_start.elapsed()),
            physical_planning_count: 0,
            // Reusable plans contain no window functions, so no rewrite ran.
            rolling_audit: RollingRewriteAuditSnapshot::default(),
            audit_ns: 0,
            input_adapter_ns: 0,
            table_register_ns: 0,
            _registrations: None,
        }))
    }
}

fn require_tables(tables: &BTreeMap<String, Batch>) -> Result<()> {
    if tables.is_empty() {
        return Err(CalcFlowError::InvalidArgument {
            field: "tables".into(),
            message: "must not be empty".into(),
        });
    }
    Ok(())
}

/// Plans a pre-parsed statement exactly as `SessionContext::sql` would after
/// its own parse; validation already rejected every non-query statement.
async fn plan_statement(
    context: &SessionContext,
    query: &ValidatedQuery,
) -> datafusion::error::Result<DataFrame> {
    let plan = context.state().statement_to_plan(query.statement()).await?;
    context.execute_logical_plan(plan).await
}

async fn physical_query_schema(
    context: &SessionContext,
    query: &ValidatedQuery,
    node_id: &str,
) -> Result<SchemaRef> {
    let dataframe = plan_statement(context, query)
        .await
        .map_err(|error| datafusion_error(Some(node_id), error))?;
    let plan = dataframe
        .create_physical_plan()
        .await
        .map_err(|error| datafusion_error(Some(node_id), error))?;
    Ok(plan.schema())
}

pub(crate) fn datafusion_error(
    node_id: Option<&str>,
    error: impl std::fmt::Display,
) -> CalcFlowError {
    CalcFlowError::DataFusion {
        node_id: node_id.map(str::to_owned),
        message: error.to_string(),
    }
}

fn registration_error(
    alias: &str,
    node_id: Option<&str>,
    error: impl std::fmt::Display,
) -> CalcFlowError {
    datafusion_error(
        node_id,
        format!("failed to register table alias {alias:?}: {error}"),
    )
}

fn merged_metadata(tables: &BTreeMap<String, Batch>) -> BatchMetadata {
    if tables.len() == 1 {
        tables
            .values()
            .next()
            .expect("length checked")
            .metadata()
            .clone()
    } else {
        BatchMetadata::default()
    }
}

fn nanos(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

fn is_identifier(value: &str) -> bool {
    let mut chars = value.chars();
    chars
        .next()
        .is_some_and(|ch| ch == '_' || ch.is_ascii_alphabetic())
        && chars.all(|ch| ch == '_' || ch.is_ascii_alphanumeric())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::UdfRegistry;

    fn one_row_input() -> BTreeMap<String, Batch> {
        let record =
            RecordBatch::try_from_iter(vec![("a", Arc::new(Int32Array::from(vec![1])) as _)])
                .unwrap();
        let input = Batch::table(vec![record], BatchMetadata::default()).unwrap();
        BTreeMap::from([("input".into(), input)])
    }

    #[tokio::test]
    async fn fragmented_join_preserves_nested_field_aliases() {
        use datafusion::arrow::{
            array::{ArrayRef, StructArray},
            datatypes::{DataType, Field, Schema},
            record_batch::RecordBatchOptions,
        };
        use datafusion::catalog::TableProvider;

        let values: ArrayRef = Arc::new(Int32Array::from(vec![1, 2]));
        let column = StructArray::from(vec![(
            Arc::new(Field::new("physical", DataType::Int32, false)),
            values,
        )]);
        let logical = DataType::Struct(vec![Field::new("alias", DataType::Int32, false)].into());
        let schema = Arc::new(Schema::new(vec![Field::new("nested", logical, false)]));
        let options = RecordBatchOptions::new().with_match_field_names(false);
        let record =
            RecordBatch::try_new_with_options(schema.clone(), vec![Arc::new(column)], &options)
                .unwrap();
        let batch = Batch::table(vec![record; 2], BatchMetadata::default()).unwrap();
        let provider = fragments::FragmentedInput(batch.table_payload().unwrap().clone());
        let context = SessionContext::new();
        let scan = provider
            .scan(&context.state(), Some(&[0]), &[], None)
            .await
            .unwrap();
        assert_eq!(scan.schema(), schema);
        let records = datafusion::physical_plan::collect(scan, context.task_ctx())
            .await
            .unwrap();
        assert_eq!(records, batch.table_payload().unwrap().batches());
    }

    #[tokio::test]
    async fn fragmented_join_registration_shares_inputs_until_scan() {
        let record = RecordBatch::try_from_iter(vec![
            ("key", Arc::new(Int32Array::from(vec![1, 2])) as _),
            ("value", Arc::new(Int32Array::from(vec![10, 20])) as _),
        ])
        .unwrap();
        let left = Batch::table(vec![record.clone(); 64], BatchMetadata::default()).unwrap();
        let right = Batch::table(vec![record.clone(); 2], BatchMetadata::default()).unwrap();
        let tables = BTreeMap::from([("facts".into(), left), ("dims".into(), right)]);
        let context = SessionContext::new();
        let owners = Arc::strong_count(record.column(0));
        let sql = "SELECT SUM(f.value) FROM facts f JOIN dims d ON f.key = d.key";
        let query = parse_select_query(sql).unwrap();
        let (registrations, _, _) = register_tables(&context, &tables, None, 1, &query).unwrap();
        assert_eq!(Arc::strong_count(record.column(0)), owners);
        let unused = Arc::strong_count(record.column(1));
        let provider = context.table_provider("dims").await.unwrap();
        let scan = provider
            .scan(&context.state(), Some(&[0]), &[], None)
            .await
            .unwrap();
        assert_eq!(scan.schema().fields().len(), 1);
        assert_eq!(Arc::strong_count(record.column(1)), unused);
        drop(scan);
        drop(provider);
        let output = context.sql(sql).await.unwrap().collect().await.unwrap();
        let sum = output[0]
            .column(0)
            .as_any()
            .downcast_ref::<datafusion::arrow::array::Int64Array>()
            .unwrap();
        assert_eq!(sum.value(0), 64 * 2 * 30);
        let counts = context
            .sql("SELECT COUNT(*) FROM facts")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let count = counts[0]
            .column(0)
            .as_any()
            .downcast_ref::<datafusion::arrow::array::Int64Array>()
            .unwrap();
        assert_eq!(count.value(0), 128);
        drop(registrations);
        assert!(!context.table_exist("facts").unwrap());
        assert!(!context.table_exist("dims").unwrap());
        assert_eq!(Arc::strong_count(record.column(0)), owners);
    }

    async fn check_stream_topk(query: &str) {
        use datafusion::physical_plan::sorts::sort::SortExec;

        let config = DataFusionConfig::default();
        let runtime = DataFusionRuntime::new(config)
            .unwrap()
            .for_stream_operator();
        let mut previous = None;
        for values in [
            vec![Some(1), Some(2), Some(0)],
            vec![Some(40), Some(50), Some(60)],
            vec![None, Some(7), Some(5)],
            vec![Some(-1), Some(1), Some(2), Some(3)],
            vec![Some(45), None, Some(43), Some(41)],
            vec![None, Some(-9)],
            vec![],
            vec![Some(8), Some(0), Some(4)],
        ] {
            // Keep the schema constant when later inputs contain nulls.
            let record = RecordBatch::try_from_iter_with_nullable([(
                "a",
                Arc::new(Int32Array::from(values)) as _,
                true,
            )])
            .unwrap();
            let input = Batch::table(vec![record], BatchMetadata::default()).unwrap();
            let tables = BTreeMap::from([("input".into(), input)]);
            let actual = runtime.sql(query, &tables, None).await.unwrap();
            let oracle = DataFusionRuntime::new(config).unwrap();
            let expected = oracle.sql(query, &tables, None).await.unwrap();
            assert_eq!(
                actual.table_payload().unwrap().batches(),
                expected.table_payload().unwrap().batches()
            );
            assert_eq!(oracle.templates.len(), 0);
            assert_eq!(runtime.templates.len(), 1);
            assert!(runtime.metrics().is_empty());
            assert_eq!(runtime.templates.retained_rows(), 0);
            let template = runtime
                .templates
                .find(query, &tables, 1)
                .expect("stream top-k template");
            assert!(template.compiled_expression().is_none());
            let plan = template.bind(&tables, false, 8192).unwrap().unwrap();
            assert_eq!(plan.downcast_ref::<SortExec>().unwrap().fetch(), Some(2));
            let filter = plan.dynamic_expressions_produced().pop().unwrap();
            if let Some(prior) = previous.replace(Arc::clone(&filter)) {
                assert!(!Arc::ptr_eq(&prior, &filter));
            }
        }
    }

    #[tokio::test]
    async fn stream_topk_rebuilds_the_sort_for_each_input() {
        check_stream_topk("SELECT a FROM input ORDER BY a NULLS FIRST LIMIT 2").await;
    }

    #[tokio::test]
    async fn stream_filtered_topk_keeps_only_the_static_predicate() {
        check_stream_topk("SELECT a FROM input WHERE a >= 0 ORDER BY a NULLS FIRST LIMIT 2").await;
    }

    #[tokio::test]
    async fn stream_topk_keeps_complex_plans_out_of_the_cache() {
        let runtime = DataFusionRuntime::new(DataFusionConfig::default())
            .unwrap()
            .for_stream_operator();
        let input = one_row_input();
        for query in [
            "SELECT a FROM input WHERE a % 3 = 1 ORDER BY a LIMIT 2",
            "SELECT a, COUNT(*) FROM input GROUP BY a ORDER BY a LIMIT 2",
        ] {
            runtime.sql(query, &input, None).await.unwrap();
            assert_eq!(runtime.templates.len(), 0);
        }
    }

    #[tokio::test]
    async fn stream_snapshot_scan_rebinds_current_rows_under_current_budget() {
        let runtime = DataFusionRuntime::new(DataFusionConfig::default())
            .unwrap()
            .for_stream_operator();
        let query = parse_select_query("SELECT * FROM input").unwrap();
        let tables = one_row_input();
        let budget = crate::EdgeBudget::new(2, 8).unwrap();
        runtime
            .snapshot_sql(&query, &tables, "snapshot", budget)
            .await
            .unwrap();
        let template = runtime
            .templates
            .find(query.text(), &tables, 1)
            .expect("an empty scan for the next replacement");
        assert_eq!(runtime.templates.retained_rows(), 0);

        let record =
            RecordBatch::try_from_iter(vec![("a", Arc::new(Int32Array::from(vec![42, 43])) as _)])
                .unwrap();
        let next = Batch::table(vec![record.clone()], BatchMetadata::default()).unwrap();
        let tables = BTreeMap::from([("input".into(), next)]);
        for limit in [(1, 8), (2, 7)] {
            let tight = crate::EdgeBudget::new(limit.0, limit.1).unwrap();
            let error = runtime
                .snapshot_sql(&query, &tables, "snapshot", tight)
                .await
                .unwrap_err();
            assert!(error.to_string().contains("result exceeds"));
        }
        let output = runtime
            .snapshot_sql(&query, &tables, "snapshot", budget)
            .await
            .unwrap();
        assert_eq!(output.table_payload().unwrap().batches(), &[record]);
        assert_eq!(runtime.templates.len(), 1);
        assert_eq!(runtime.templates.retained_rows(), 0);
        let reused = runtime.templates.find(query.text(), &tables, 1).unwrap();
        assert!(Arc::ptr_eq(&template, &reused));
        assert!(runtime.metrics().is_empty());
    }

    #[tokio::test]
    async fn stream_snapshot_does_not_cache_filters_or_sorts() {
        let runtime = DataFusionRuntime::new(DataFusionConfig::default())
            .unwrap()
            .for_stream_operator();
        let tables = one_row_input();
        for sql in [
            "SELECT a FROM input WHERE a >= 0",
            "SELECT a FROM input ORDER BY a LIMIT 1",
        ] {
            let query = parse_select_query(sql).unwrap();
            runtime
                .snapshot_sql(&query, &tables, "snapshot", crate::EdgeBudget::default())
                .await
                .unwrap();
            assert_eq!(runtime.templates.len(), 0);
        }
    }

    #[tokio::test]
    async fn snapshot_queries_skip_unused_templates() {
        let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
        let tables = one_row_input();
        let query = parse_select_query("SELECT * FROM input").unwrap();
        runtime
            .snapshot_sql(&query, &tables, "snapshot", crate::EdgeBudget::default())
            .await
            .unwrap();
        assert_eq!(runtime.templates.len(), 0);
    }

    #[tokio::test]
    async fn standalone_queries_keep_history_without_plan_diagnostics() {
        let runtime = DataFusionRuntime::new(DataFusionConfig {
            collect_diagnostics: false,
            ..DataFusionConfig::default()
        })
        .unwrap();
        let tables = one_row_input();
        for _ in 0..3 {
            runtime
                .sql("SELECT * FROM input", &tables, None)
                .await
                .unwrap();
        }
        let metrics = runtime.metrics();
        assert_eq!(metrics.len(), 3);
        for (metric, id) in metrics.iter().zip(1..) {
            assert_eq!(metric.query_id, id);
            assert!(!metric.diagnostics_collected);
            assert!(metric.logical_plan.is_empty());
            assert!(metric.physical_plan.is_empty());
        }
    }

    #[tokio::test]
    async fn ordered_sql_reuses_shared_query_templates() {
        let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
        let record = RecordBatch::try_from_iter(vec![(
            "a",
            Arc::new(datafusion::arrow::array::Int64Array::from(vec![1, 2, 3])) as _,
        )])
        .unwrap();
        let tables = BTreeMap::from([(
            "input".to_owned(),
            Batch::table(vec![record], BatchMetadata::default()).unwrap(),
        )]);
        let query = parse_select_query("SELECT a + 1 AS b FROM input WHERE a > 0").unwrap();

        runtime
            .sql_ordered(&query, &tables, Some("ordered"))
            .await
            .unwrap();
        assert_eq!(runtime.templates.len(), 1);
        runtime
            .sql_ordered(&query, &tables, Some("ordered"))
            .await
            .unwrap();
        let metrics = runtime.metrics();
        assert_eq!(metrics.len(), 2);
        assert_eq!(metrics[1].physical_planning_count, 0);
    }

    #[tokio::test]
    async fn query_template_cache_evicts_least_recently_used() {
        let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
        let record = RecordBatch::try_from_iter(vec![(
            "a",
            Arc::new(datafusion::arrow::array::Int64Array::from(vec![1, 2, 3])) as _,
        )])
        .unwrap();
        let tables = BTreeMap::from([(
            "input".to_owned(),
            Batch::table(vec![record], BatchMetadata::default()).unwrap(),
        )]);
        for offset in 0..8 {
            runtime
                .sql(
                    &format!("SELECT a + {offset} AS b FROM input"),
                    &tables,
                    None,
                )
                .await
                .unwrap();
        }
        runtime
            .sql("SELECT a + 0 AS b FROM input", &tables, None)
            .await
            .unwrap();
        runtime
            .sql("SELECT a + 8 AS b FROM input", &tables, None)
            .await
            .unwrap();
        runtime
            .sql("SELECT a + 0 AS b FROM input", &tables, None)
            .await
            .unwrap();
        assert_eq!(runtime.metrics().last().unwrap().physical_planning_count, 0);
        runtime
            .sql("SELECT a + 1 AS b FROM input", &tables, None)
            .await
            .unwrap();
        assert_eq!(runtime.metrics().last().unwrap().physical_planning_count, 1);
    }

    #[tokio::test]
    async fn cached_templates_do_not_retain_input_rows() {
        let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
        let record = RecordBatch::try_from_iter(vec![(
            "a",
            Arc::new(datafusion::arrow::array::Int64Array::from(vec![1, 2, 3])) as _,
        )])
        .unwrap();
        let tables = BTreeMap::from([(
            "input".to_owned(),
            Batch::table(vec![record], BatchMetadata::default()).unwrap(),
        )]);

        runtime
            .sql("SELECT a + 1 AS b FROM input", &tables, None)
            .await
            .unwrap();

        assert_eq!(runtime.templates.len(), 1);
        assert_eq!(runtime.templates.retained_rows(), 0);
    }
    use datafusion::{
        arrow::{array::Int32Array, datatypes::DataType, record_batch::RecordBatch},
        common::ScalarValue,
        execution::memory_pool::MemoryLimit,
        logical_expr::{ColumnarValue, Volatility, create_udf},
    };

    #[test]
    fn each_run_owns_an_unbounded_accounted_datafusion_memory_pool() {
        let left = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
        let right = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
        let left_environment = left.context().runtime_env();
        let right_environment = right.context().runtime_env();

        let reservation = datafusion::execution::memory_pool::MemoryConsumer::new("over-1gib")
            .register(&left_environment.memory_pool);
        let bytes = (1 << 30) + 1;
        reservation.try_grow(bytes).unwrap();
        assert_eq!(left_environment.memory_pool.reserved(), bytes);
        assert_eq!(right_environment.memory_pool.reserved(), 0);
        assert!(matches!(
            left_environment.memory_pool.memory_limit(),
            MemoryLimit::Infinite
        ));
        drop(reservation);
        assert_eq!(left_environment.memory_pool.reserved(), 0);
        assert!(!Arc::ptr_eq(
            &left_environment.memory_pool,
            &right_environment.memory_pool
        ));
    }

    #[test]
    fn sql_result_collection_rejects_excess_rows_and_bytes() {
        let batch = RecordBatch::try_from_iter(vec![(
            "value",
            Arc::new(Int32Array::from(vec![1, 2])) as _,
        )])
        .unwrap();
        let mut bounded = Vec::new();
        let mut bounded_rows = 0;
        let mut bounded_bytes = 0;
        for _ in 0..2 {
            push_bounded_sql_batch(
                &mut bounded,
                &mut bounded_rows,
                &mut bounded_bytes,
                batch.clone(),
                4,
                16,
            )
            .unwrap();
        }
        assert_eq!((bounded_rows, bounded_bytes, bounded.len()), (4, 16, 2));
        assert!(
            push_bounded_sql_batch(
                &mut bounded,
                &mut bounded_rows,
                &mut bounded_bytes,
                batch.clone(),
                4,
                16,
            )
            .is_err()
        );
        assert_eq!((bounded_rows, bounded_bytes, bounded.len()), (4, 16, 2));

        let mut collected = Vec::new();
        let mut rows = 0;
        let mut bytes = 0;
        assert!(
            push_bounded_sql_batch(
                &mut collected,
                &mut rows,
                &mut bytes,
                batch.clone(),
                1,
                usize::MAX,
            )
            .is_err()
        );
        assert!(
            push_bounded_sql_batch(&mut collected, &mut rows, &mut bytes, batch, usize::MAX, 1,)
                .is_err()
        );
        assert!(collected.is_empty());
    }

    fn constant_udf(name: &str, value: i64) -> Arc<ScalarUDF> {
        Arc::new(create_udf(
            name,
            vec![],
            DataType::Int64,
            Volatility::Immutable,
            Arc::new(move |_| Ok(ColumnarValue::Scalar(ScalarValue::Int64(Some(value))))),
        ))
    }

    #[tokio::test]
    async fn named_schema_planning_does_not_execute_or_invoke_selected_udfs() {
        use datafusion::arrow::datatypes::{Field, Schema};

        let calls = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&calls);
        let reference =
            UdfReference::new("rust", "observed", "1", UdfKind::DataFusionScalar).unwrap();
        let udf = Arc::new(create_udf(
            "observed",
            vec![DataType::Int64],
            DataType::Int64,
            Volatility::Volatile,
            Arc::new(move |_| {
                observed.fetch_add(1, Ordering::Relaxed);
                Ok(ColumnarValue::Scalar(ScalarValue::Int64(Some(1))))
            }),
        ));
        let mut registry = UdfRegistry::new();
        registry
            .register_datafusion(reference.clone(), udf, 1)
            .unwrap();
        let mut runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
        runtime
            .register_udfs(&registry.snapshot(), &[reference])
            .unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
        let result = runtime
            .infer_query_schema(
                "SELECT observed(x) AS value FROM declared",
                &BTreeMap::from([("declared".into(), schema)]),
                "schema",
            )
            .await
            .unwrap();
        assert_eq!(result.field(0).name(), "value");
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert!(runtime.metrics().is_empty());
        assert_eq!(runtime.next_query.load(Ordering::Relaxed), 1);
        assert!(!runtime.context().table_exist("declared").unwrap());
    }

    #[test]
    fn runtime_preparation_and_close_do_not_initialize_a_session() {
        let mut runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
        assert!(runtime.context.get().is_none());

        runtime
            .register_udfs(&UdfRegistrySnapshot::default(), &[])
            .unwrap();
        assert!(runtime.context.get().is_none());

        runtime.close();
        assert!(runtime.context.get().is_none());
    }

    #[test]
    fn context_initializes_once_and_reuses_the_same_session() {
        let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
        assert!(runtime.context.get().is_none());

        let first = std::ptr::from_ref(runtime.context());
        assert!(runtime.context.get().is_some());
        let second = std::ptr::from_ref(runtime.context());

        assert_eq!(first, second);
    }

    #[test]
    fn successful_udf_preparation_queues_native_udf_without_initializing_context() {
        let selected =
            UdfReference::new("rust", "prepared_value", "1", UdfKind::DataFusionScalar).unwrap();
        let udf = constant_udf("prepared_value", 11);
        let mut registry = UdfRegistry::new();
        registry
            .register_datafusion(selected.clone(), Arc::clone(&udf), 0)
            .unwrap();
        let mut runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();

        runtime
            .register_udfs(&registry.snapshot(), &[selected])
            .unwrap();

        assert!(runtime.context.get().is_none());
        assert_eq!(runtime.selected_udfs.len(), 1);
        assert!(Arc::ptr_eq(&runtime.selected_udfs[0].1, &udf));
    }

    #[test]
    fn failed_udf_preparation_preserves_uninitialized_context_and_queue() {
        let queued =
            UdfReference::new("rust", "queued_value", "1", UdfKind::DataFusionScalar).unwrap();
        let conflicting =
            UdfReference::new("rust", "queued_value", "2", UdfKind::DataFusionScalar).unwrap();
        let missing =
            UdfReference::new("rust", "missing_value", "1", UdfKind::DataFusionScalar).unwrap();
        let queued_udf = constant_udf("queued_value", 11);
        let mut registry = UdfRegistry::new();
        registry
            .register_datafusion(queued.clone(), Arc::clone(&queued_udf), 0)
            .unwrap();
        registry
            .register_datafusion(conflicting.clone(), constant_udf("queued_value", 22), 0)
            .unwrap();
        let snapshot = registry.snapshot();
        let mut runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
        runtime
            .register_udfs(&snapshot, std::slice::from_ref(&queued))
            .unwrap();
        assert!(runtime.context.get().is_none());
        assert_eq!(runtime.selected_udfs.len(), 1);
        assert!(Arc::ptr_eq(&runtime.selected_udfs[0].1, &queued_udf));

        assert!(
            runtime
                .register_udfs(&snapshot, &[queued, conflicting])
                .is_err()
        );
        assert!(runtime.context.get().is_none());
        assert_eq!(runtime.selected_udfs.len(), 1);
        assert!(Arc::ptr_eq(&runtime.selected_udfs[0].1, &queued_udf));

        assert!(runtime.register_udfs(&snapshot, &[missing]).is_err());
        assert!(runtime.context.get().is_none());
        assert_eq!(runtime.selected_udfs.len(), 1);
        assert!(Arc::ptr_eq(&runtime.selected_udfs[0].1, &queued_udf));
    }

    #[test]
    fn auto_parallelism_is_conservative_and_explainable() {
        let config = DataFusionConfig {
            parallelism_mode: DataFusionParallelismMode::Auto,
            max_partitions: 32,
            min_rows_per_partition: 65_536,
            small_rows_threshold: 10_001,
            ..DataFusionConfig::default()
        };

        let small = parallelism_decision(&config, 10_000, Some(64), 32);
        assert_eq!(small.effective_partitions, 1);
        assert_eq!(small.limit_reason, "small_input");

        let one_entity = parallelism_decision(&config, 1_000_000, Some(1), 32);
        assert_eq!(one_entity.effective_partitions, 1);
        assert_eq!(one_entity.limit_reason, "single_entity");

        let missing = parallelism_decision(&config, 1_000_000, None, 32);
        assert_eq!(missing.effective_partitions, 1);
        assert_eq!(missing.limit_reason, "missing_active_entities");

        let saturated = parallelism_decision(&config, 1_000_000, Some(64), 32);
        assert_eq!(saturated.requested_partitions, 32);
        assert_eq!(saturated.effective_partitions, 16);
        assert_eq!(saturated.limit_reason, "minimum_rows_per_partition");
    }

    #[test]
    fn fixed_parallelism_preserves_p1_and_reports_its_cap() {
        let config = DataFusionConfig {
            target_partitions: 32,
            ..DataFusionConfig::default()
        };

        let decision = parallelism_decision(&config, 1_000_000, None, 64);

        assert_eq!(decision.requested_partitions, 32);
        assert_eq!(decision.effective_partitions, 16);
        assert_eq!(decision.limit_reason, "minimum_rows_per_partition");
    }
}

#[cfg(test)]
#[path = "datafusion_compact_planner.rs"]
mod datafusion_compact_planner;

#[path = "datafusion_compact.rs"]
pub(crate) mod compact;

#[cfg(test)]
#[path = "datafusion_grouped_float_diagnostics.rs"]
mod datafusion_grouped_float_diagnostics;

#[cfg(test)]
#[path = "datafusion_grouped_float_seed_tests.rs"]
mod datafusion_grouped_float_seed_tests;

#[cfg(test)]
#[path = "datafusion_grouped_float_continuation_tests.rs"]
mod datafusion_grouped_float_continuation_tests;

#[path = "datafusion_grouped_float.rs"]
mod grouped_float;

#[path = "datafusion_global_record.rs"]
mod global_record;

#[path = "datafusion_eager_input.rs"]
mod eager_input;

#[cfg(test)]
#[path = "datafusion_ordered_last_proof_tests.rs"]
mod ordered_last_proof_tests;

#[cfg(test)]
#[path = "datafusion_global_float_plan_tests.rs"]
mod global_float_plan_tests;

#[path = "datafusion_ordered_last.rs"]
mod ordered_last;
