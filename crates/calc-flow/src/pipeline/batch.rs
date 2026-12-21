//! The finite one-shot execution plan and its state-lifecycle machinery.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex as StdMutex},
    time::Instant,
};

use serde_json::Value;

use crate::datafusion_template::QueryTemplates;

use crate::{
    Batch, BatchOperator, BatchOperatorContext, CalcFlowError, DataFusionConfig, DataFusionRuntime,
    ExecutionOptions, ExpressionOperator, NodeOperator, OperatorMetadata, PipelineBuilder, Port,
    PortEndpoint, Result, RunContext, RunMetadata, RunResult, SqlOperator, UdfRegistrySnapshot,
};

use super::{
    CompiledNode, NodeDefinition, NodeTiming, TablePlanResources, build_nodes, compile_graph,
    lifecycle_result, nanos, row_counts,
};

pub(crate) enum CompiledBatchOperator {
    External(Box<dyn BatchOperator>),
    BoundedOrder(crate::BoundedOrderOperator),
    Distinct(crate::DistinctOperator),
    Expression(ExpressionOperator),
    Sql(SqlOperator),
    Union(crate::UnionOperator),
    Window(crate::WindowAggregateOperator),
    Join(Box<crate::StreamJoinOperator>),
    Asof(Box<crate::StreamAsofJoinOperator>),
    Rolling(crate::RollingOperator),
    CrossSection(crate::CrossSectionOperator),
}

impl CompiledBatchOperator {
    fn try_convert(definition: NodeDefinition) -> Result<Self> {
        match definition.operator {
            NodeOperator::Expression(operator) => Ok(Self::Expression(operator)),
            NodeOperator::Sql(operator) => Ok(Self::Sql(operator)),
            NodeOperator::Union(operator) => {
                operator.validate_batch()?;
                Ok(Self::Union(operator))
            }
            NodeOperator::StreamAsofJoin(operator) => Ok(Self::Asof(operator)),
            NodeOperator::StreamJoin(operator) => Ok(Self::Join(operator)),
            NodeOperator::Window(operator) => Ok(Self::Window(operator)),
            NodeOperator::Rolling(operator) => Ok(Self::Rolling(operator)),
            NodeOperator::CrossSection(operator) => Ok(Self::CrossSection(operator)),
            NodeOperator::Batch(operator) => Ok(Self::External(operator)),
            NodeOperator::BoundedOrder(operator) => Ok(Self::BoundedOrder(operator)),
            NodeOperator::Distinct(operator) => Ok(Self::Distinct(operator)),
            NodeOperator::SnapshotSql(_) | NodeOperator::Stream(_) => Err(CalcFlowError::Compile {
                message: format!(
                    "node {:?} is stream-only; batch graphs compose multi-input logic through SQL aliases",
                    definition.node_id
                ),
            }),
        }
    }

    pub(crate) fn snapshot(&self) -> Result<Value> {
        match self {
            Self::External(operator) => operator.snapshot(),
            Self::Expression(_)
            | Self::Sql(_)
            | Self::Rolling(_)
            | Self::CrossSection(_)
            | Self::Asof(_)
            | Self::Join(_)
            | Self::BoundedOrder(_)
            | Self::Distinct(_)
            | Self::Window(_)
            | Self::Union(_) => Ok(Value::Null),
        }
    }

    pub(crate) fn restore(&mut self, state: &Value) -> Result<()> {
        match self {
            Self::External(operator) => operator.restore(state),
            Self::Expression(_)
            | Self::Sql(_)
            | Self::Rolling(_)
            | Self::CrossSection(_)
            | Self::Asof(_)
            | Self::Join(_)
            | Self::BoundedOrder(_)
            | Self::Distinct(_)
            | Self::Window(_)
            | Self::Union(_)
                if state.is_null() =>
            {
                Ok(())
            }
            Self::Expression(_)
            | Self::Sql(_)
            | Self::Rolling(_)
            | Self::CrossSection(_)
            | Self::Asof(_)
            | Self::Join(_)
            | Self::BoundedOrder(_)
            | Self::Distinct(_)
            | Self::Window(_)
            | Self::Union(_) => Err(CalcFlowError::Format {
                message: "stateless operator state must be null".into(),
            }),
        }
    }

    pub(crate) fn reset(&mut self) -> Result<()> {
        match self {
            Self::External(operator) => operator.reset(),
            Self::Expression(_)
            | Self::Sql(_)
            | Self::Rolling(_)
            | Self::CrossSection(_)
            | Self::Asof(_)
            | Self::Join(_)
            | Self::BoundedOrder(_)
            | Self::Distinct(_)
            | Self::Window(_)
            | Self::Union(_) => Ok(()),
        }
    }

    async fn process(
        &mut self,
        inputs: &BTreeMap<String, Batch>,
        run: &RunContext,
        datafusion: Option<&DataFusionRuntime>,
    ) -> Result<BTreeMap<String, Batch>> {
        match self {
            Self::External(operator) => {
                operator
                    .process(inputs, &BatchOperatorContext { run })
                    .await
            }
            Self::BoundedOrder(operator) => {
                operator.set_datafusion_config(
                    required_datafusion(datafusion, operator.name())?.compact_runtime_config(),
                );
                operator
                    .process(inputs, &BatchOperatorContext { run })
                    .await
            }
            Self::Distinct(operator) => {
                operator.set_datafusion_config(
                    required_datafusion(datafusion, operator.name())?.compact_runtime_config(),
                );
                operator
                    .process(inputs, &BatchOperatorContext { run })
                    .await
            }
            Self::Asof(operator) => {
                operator
                    .process(inputs, &BatchOperatorContext { run })
                    .await
            }
            Self::Join(operator) => operator.process_finite(inputs, run).await,
            Self::Window(operator) => {
                operator
                    .process(inputs, &BatchOperatorContext { run })
                    .await
            }
            Self::Union(operator) => {
                operator
                    .process(inputs, &BatchOperatorContext { run })
                    .await
            }
            Self::Rolling(operator) => {
                operator
                    .process(inputs, &BatchOperatorContext { run })
                    .await
            }
            Self::CrossSection(operator) => {
                operator
                    .process(inputs, &BatchOperatorContext { run })
                    .await
            }
            Self::Expression(operator) => {
                let datafusion = required_datafusion(datafusion, operator.name())?;
                operator
                    .process_validated_table(inputs, run, datafusion)
                    .await
            }
            Self::Sql(operator) => {
                let datafusion = required_datafusion(datafusion, operator.name())?;
                operator.process_table(inputs, run, datafusion).await
            }
        }
    }
}

fn required_datafusion<'a>(
    datafusion: Option<&'a DataFusionRuntime>,
    operator: &str,
) -> Result<&'a DataFusionRuntime> {
    datafusion.ok_or_else(|| CalcFlowError::Internal {
        message: format!("table operator {operator:?} has no run-scoped DataFusion runtime"),
    })
}

impl BatchExecutionPlan {
    pub(crate) fn with_static_input_specs(
        mut self,
        specs: Vec<crate::StaticInputSpec>,
    ) -> Result<Self> {
        let mut declarations = BTreeMap::new();
        for spec in specs {
            let name = spec.name().to_owned();
            if !self.external_inputs.contains_key(&name)
                || declarations.insert(name.clone(), spec).is_some()
            {
                return Err(CalcFlowError::Compile {
                    message: format!("invalid or duplicate static input binding {name:?}"),
                });
            }
        }
        self.native_statics
            .configure(&self.external_inputs, &declarations)?;
        if !declarations.is_empty() {
            self.fingerprint = static_fingerprint(&self.fingerprint, &declarations)?;
        }
        Ok(self)
    }
}
fn static_fingerprint(
    fingerprint: &str,
    declarations: &BTreeMap<String, crate::StaticInputSpec>,
) -> Result<String> {
    use sha2::{Digest, Sha256};
    let value = serde_json::json!({"graph_fingerprint":fingerprint,"static_inputs":declarations});
    Ok(hex::encode(Sha256::digest(
        crate::canonical_json(&value)?.as_bytes(),
    )))
}

impl std::fmt::Debug for BatchExecutionPlan {
    /// Diagnostics show the pipeline identity only; operator state never
    /// appears (invariant I4).
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("BatchExecutionPlan")
            .field("name", &self.name)
            .field("fingerprint", &self.fingerprint)
            .finish_non_exhaustive()
    }
}

pub struct BatchExecutionPlan {
    pub(crate) name: String,
    pub(crate) nodes: Vec<CompiledNode<CompiledBatchOperator>>,
    pub(crate) external_inputs: BTreeMap<String, PortEndpoint>,
    pub(crate) external_outputs: BTreeMap<String, PortEndpoint>,
    pub(crate) fingerprint: String,
    table: Option<TablePlanResources>,
    /// Graph, configuration and selected UDF snapshot are fixed for this owner.
    /// Templates match query, alias and exact schema and never contain input rows.
    query_templates: Arc<QueryTemplates>,
    native_statics: crate::array::NativeStaticPlan,
    /// Built-in batch operators hold no run state; only external ones can.
    has_operator_state: bool,
    row_parallel_sql: bool,
    row_local_projection: bool,
    ordered_sql_scope: OrderedSqlScope,
    /// Experimental benchmark-only input partition count; one in production.
    input_partitions: usize,
    pub(crate) run_lock: tokio::sync::Mutex<()>,
    operation_state: StdMutex<OperationState>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum OrderedSqlScope {
    Isolated,
    Shared,
}

#[derive(Default)]
struct OperationState {
    generation: u64,
    in_flight: Option<InFlightOperation>,
}

#[derive(Clone)]
struct InFlightOperation {
    token: u64,
    state: BTreeMap<String, Value>,
    clear_after_recovery: bool,
}

#[derive(Clone, Copy)]
struct OperationToken(u64);

/// Crate-internal state transaction that owns a plan's lifecycle lock.
///
/// The guard prevents concurrent callers from observing intermediate state.
struct PlanTransaction<'a> {
    plan: &'a BatchExecutionPlan,
    _guard: tokio::sync::MutexGuard<'a, ()>,
}

fn ordered_sql_scope(nodes: &BTreeMap<String, NodeDefinition>) -> OrderedSqlScope {
    if nodes.len() == 1 {
        return OrderedSqlScope::Isolated;
    }
    let mut sql_count = 0_usize;
    for node in nodes.values() {
        match &node.operator {
            NodeOperator::Sql(_) => sql_count += 1,
            NodeOperator::Expression(expr) if expr.is_pure_column_projection() => {}
            _ => return OrderedSqlScope::Shared,
        }
    }
    if sql_count == 1 {
        OrderedSqlScope::Isolated
    } else {
        OrderedSqlScope::Shared
    }
}

fn validate_finite_node(node_id: &str, operator: &NodeOperator) -> Result<()> {
    match operator {
        NodeOperator::Union(union) => union.validate_batch(),
        NodeOperator::SnapshotSql(_) | NodeOperator::Stream(_) => Err(CalcFlowError::Compile {
            message: format!(
                "node {node_id:?} is stream-only; batch graphs compose multi-input logic through SQL aliases"
            ),
        }),
        _ => Ok(()),
    }
}

impl PipelineBuilder {
    /// Validates and consumes this graph into an immutable batch execution
    /// topology (the v2 finite one-shot contract).
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::Compile`] for an invalid graph, a stream-only
    /// node, or a selected UDF catalog problem.
    ///
    /// # Panics
    ///
    /// Panics when a node that passed the stream-only rejection above still
    /// fails conversion; validation runs before conversion, so this is
    /// unreachable and guards the internal invariant only.
    pub fn compile_batch(mut self, udfs: &UdfRegistrySnapshot) -> Result<BatchExecutionPlan> {
        super::order::prepare(&mut self);
        for (node_id, node) in &self.nodes {
            validate_finite_node(node_id, &node.operator)?;
        }
        let graph = compile_graph(&self, "batch", udfs)?;
        let name = self.name.clone();
        let has_operator_state = self
            .nodes
            .values()
            .any(|node| matches!(node.operator, NodeOperator::Batch(_)));
        let row_parallel_sql = self.nodes.values().any(
            |node| matches!(&node.operator, NodeOperator::Sql(sql) if sql.input_ports().len() > 1),
        );
        let row_local_projection = graph.table.as_ref().is_some_and(|table| {
            table.config.parallelism_mode == crate::DataFusionParallelismMode::AutoPlan
        }) && !self.nodes.is_empty()
            && self.nodes.values().all(|node| match &node.operator {
                NodeOperator::Expression(expression) => expression.is_simple_projection(),
                NodeOperator::Sql(sql) => sql.is_simple_projection(),
                _ => false,
            });
        let ordered_sql_scope = ordered_sql_scope(&self.nodes);
        let mut native_statics = crate::array::NativeStaticPlan::default();
        native_statics.set_endpoints(&graph.external_inputs);
        for node in self.nodes.values() {
            native_statics.push(&node.node_id, node.operator.metadata());
        }
        let nodes = build_nodes(self, graph.order, |definition| {
            CompiledBatchOperator::try_convert(definition)
                .expect("batch-only nodes were validated before conversion")
        });
        Ok(BatchExecutionPlan {
            name,
            nodes,
            external_inputs: graph.external_inputs,
            external_outputs: graph.external_outputs,
            fingerprint: graph.fingerprint,
            table: graph.table,
            query_templates: Arc::default(),
            native_statics,
            has_operator_state,
            row_parallel_sql,
            row_local_projection,
            ordered_sql_scope,
            input_partitions: 1,
            run_lock: tokio::sync::Mutex::new(()),
            operation_state: StdMutex::new(OperationState::default()),
        })
    }
}

impl BatchExecutionPlan {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    /// Sets the experimental input-table partition count for this plan.
    ///
    /// Benchmark-only: the value is applied when each node registers its input
    /// tables, so every input alias is split into that many contiguous
    /// `MemTable` partitions. Production plans keep the default of one. The
    /// setting is not part of the project document, fingerprint, or public
    /// configuration contract.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] when `partitions` is zero.
    #[cfg(any(test, feature = "benchmark-internals"))]
    #[must_use = "the modified plan is the value to execute"]
    pub fn with_input_partitions(mut self, partitions: usize) -> Result<Self> {
        if partitions == 0 {
            return Err(CalcFlowError::InvalidArgument {
                field: "input_partitions".into(),
                message: "must be positive".into(),
            });
        }
        self.input_partitions = partitions;
        Ok(self)
    }

    pub const fn datafusion_config(&self) -> Option<DataFusionConfig> {
        match &self.table {
            Some(table) => Some(table.config),
            None => None,
        }
    }

    pub const fn requires_datafusion(&self) -> bool {
        self.table.is_some()
    }

    pub fn topological_order(&self) -> Vec<&str> {
        self.nodes
            .iter()
            .map(|node| node.node_id.as_str())
            .collect()
    }

    pub const fn external_inputs(&self) -> &BTreeMap<String, PortEndpoint> {
        &self.external_inputs
    }

    pub const fn external_outputs(&self) -> &BTreeMap<String, PortEndpoint> {
        &self.external_outputs
    }

    /// Returns the only external input name accepted by a runner.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] unless the compiled graph
    /// exposes exactly one external input.
    pub fn single_external_input(&self) -> Result<&str> {
        if self.external_inputs.len() != 1 {
            return Err(CalcFlowError::InvalidArgument {
                field: "plan.external_inputs".into(),
                message: "runners require exactly one external input".into(),
            });
        }
        self.external_inputs
            .keys()
            .next()
            .map(String::as_str)
            .ok_or_else(|| CalcFlowError::Internal {
                message: "single external input disappeared after validation".into(),
            })
    }

    /// Executes one run while owning the plan's state lifecycle lock.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid external inputs, cancellation, operator or
    /// runtime failures, invalid operator outputs, or a failed rollback.
    pub async fn execute(
        &self,
        inputs: BTreeMap<String, Batch>,
        options: ExecutionOptions,
    ) -> Result<RunResult> {
        let transaction = self.public_transaction().await?;
        transaction.validate_inputs(&inputs)?;
        if !self.has_operator_state {
            // Every built-in batch operator's state is null, so rollback is a no-op.
            return transaction.execute_validated(inputs, options).await;
        }
        let before = transaction.snapshot().await?;
        let operation = transaction.begin_rollback(before)?;
        let result = transaction.execute_validated(inputs, options).await;
        match result {
            Ok(result) => {
                transaction.commit_operation(operation)?;
                Ok(result)
            }
            Err(original) => Err(transaction.rollback_error(operation, original).await),
        }
    }

    /// Captures every node's JSON state under the plan's run lock.
    ///
    /// # Errors
    ///
    /// Returns an error when any operator cannot capture its state.
    pub async fn snapshot(&self) -> Result<BTreeMap<String, Value>> {
        self.public_transaction().await?.snapshot().await
    }

    /// Restores an exact node-keyed state map under the plan's run lock.
    ///
    /// Node IDs are validated before any operator is mutated. Once validated,
    /// every node is given its state even if another node rejects restoration.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::CheckpointMismatch`] for missing or extra node
    /// IDs, or an error summarizing operator restore failures.
    pub async fn restore(&self, state: &BTreeMap<String, Value>) -> Result<()> {
        let transaction = self.public_transaction().await?;
        transaction.validate_state(state)?;
        let before = transaction.snapshot().await?;
        let operation = transaction.begin_rollback(before)?;
        match transaction.restore(state).await {
            Ok(()) => transaction.commit_operation(operation),
            Err(original) => Err(transaction.rollback_error(operation, original).await),
        }
    }

    /// Resets every node under the plan's run lock.
    ///
    /// All nodes are attempted even if one reset fails.
    ///
    /// # Errors
    ///
    /// Returns an error summarizing operator reset failures.
    pub async fn reset(&self) -> Result<()> {
        let transaction = self.raw_public_transaction().await;
        if transaction.recover_in_flight().await.is_err() {
            let before = transaction.snapshot().await?;
            let operation = transaction.replace_for_direct_forced_reset(before)?;
            return match transaction.reset().await {
                Ok(()) => transaction.commit_operation(operation),
                Err(original) => Err(transaction.rollback_error(operation, original).await),
            };
        }
        let before = transaction.snapshot().await?;
        let operation = transaction.begin_rollback(before)?;
        match transaction.reset().await {
            Ok(()) => transaction.commit_operation(operation),
            Err(original) => Err(transaction.rollback_error(operation, original).await),
        }
    }

    async fn public_transaction(&self) -> Result<PlanTransaction<'_>> {
        let transaction = self.raw_public_transaction().await;
        transaction.recover_in_flight().await?;
        Ok(transaction)
    }

    async fn raw_public_transaction(&self) -> PlanTransaction<'_> {
        let guard = self.run_lock.lock().await;
        PlanTransaction {
            plan: self,
            _guard: guard,
        }
    }

    async fn reset_unlocked(&self) -> Result<()> {
        let mut failures = Vec::new();
        for node in &self.nodes {
            if let Err(error) = node.operator.lock().await.reset() {
                failures.push(format!("{}: {error}", node.node_id));
            }
        }
        lifecycle_result("reset", &failures)
    }

    fn prepare_parallelism(
        &self,
        config: DataFusionConfig,
        runtime: &mut DataFusionRuntime,
        inputs: &BTreeMap<String, Batch>,
    ) {
        if !self.row_parallel_sql
            && config.parallelism_mode != crate::DataFusionParallelismMode::AutoPlan
        {
            return;
        }
        let input_rows = inputs
            .values()
            .filter(|batch| batch.kind() == crate::BatchKind::Table)
            .fold(0usize, |total, batch| {
                total.saturating_add(batch.num_rows())
            });
        runtime.prepare_batch_sql_parallelism(input_rows, self.row_local_projection);
    }

    async fn execute_unlocked(
        &self,
        inputs: BTreeMap<String, Batch>,
        options: ExecutionOptions,
    ) -> Result<RunResult> {
        let context = RunContext::new(options.settings, options.deadline, options.cancellation)?;
        let inputs = Arc::new(inputs);
        let context = self
            .native_statics
            .prepare_batch(Arc::clone(&inputs), context)
            .await?;
        let mut runtime = self
            .table
            .as_ref()
            .map(|table| {
                let mut runtime = DataFusionRuntime::with_batch_templates(
                    table.config,
                    Arc::clone(&self.query_templates),
                    self.ordered_sql_scope == OrderedSqlScope::Isolated,
                )?;
                runtime.register_udfs(&table.udfs, &table.selected_udfs)?;
                runtime.set_input_partitions(self.input_partitions)?;
                self.prepare_parallelism(table.config, &mut runtime, &inputs);
                Ok::<DataFusionRuntime, CalcFlowError>(runtime)
            })
            .transpose()?;
        let execution = self
            .execute_nodes(&inputs, &context, runtime.as_ref())
            .await;
        if let Some(runtime) = &mut runtime {
            runtime.close();
        }
        let mut datafusion_metrics = runtime
            .as_ref()
            .map_or_else(Vec::new, DataFusionRuntime::metrics);
        let (outputs, node_timings) = execution?;
        let run_result_start = Instant::now();
        let metadata = RunMetadata {
            run_id: context.run_id().into(),
            pipeline_name: self.name.clone(),
            pipeline_fingerprint: self.fingerprint.clone(),
        };
        let run_result_ns = nanos(run_result_start.elapsed());
        if let Some(metric) = datafusion_metrics.last_mut() {
            metric.run_result_ns = run_result_ns;
        }
        Ok(RunResult {
            outputs,
            node_timings,
            datafusion_metrics,
            metadata,
            context,
        })
    }

    fn validate_external_inputs(&self, inputs: &BTreeMap<String, Batch>) -> Result<()> {
        let unknown = inputs
            .keys()
            .filter(|name| !self.external_inputs.contains_key(*name))
            .cloned()
            .collect::<Vec<_>>();
        if !unknown.is_empty() {
            return Err(CalcFlowError::InvalidArgument {
                field: "inputs".into(),
                message: format!("unknown graph inputs: {unknown:?}"),
            });
        }
        for (name, endpoint) in &self.external_inputs {
            let node = self.node(&endpoint.node_id)?;
            let port = node
                .input_ports
                .iter()
                .find(|port| port.name() == endpoint.port)
                .ok_or_else(|| CalcFlowError::Internal {
                    message: format!("compiled external input {name} has no matching port"),
                })?;
            match inputs.get(name) {
                Some(batch) => port.validate(
                    batch,
                    &format!(
                        "graph input {name:?} ({}.{})",
                        endpoint.node_id, endpoint.port
                    ),
                )?,
                None if port.required() => {
                    return Err(CalcFlowError::InvalidArgument {
                        field: "inputs".into(),
                        message: format!("missing required graph input {name:?}"),
                    });
                }
                None => {}
            }
        }
        Ok(())
    }

    async fn execute_nodes(
        &self,
        inputs: &BTreeMap<String, Batch>,
        context: &RunContext,
        runtime: Option<&DataFusionRuntime>,
    ) -> Result<(BTreeMap<String, Batch>, BTreeMap<String, NodeTiming>)> {
        let external_names = self
            .external_inputs
            .iter()
            .map(|(name, endpoint)| (endpoint.clone(), name.clone()))
            .collect::<BTreeMap<_, _>>();
        let external_values = self
            .external_inputs
            .iter()
            .filter_map(|(name, endpoint)| {
                inputs
                    .get(name)
                    .cloned()
                    .map(|batch| (endpoint.clone(), batch))
            })
            .collect::<BTreeMap<_, _>>();
        let mut produced_values = BTreeMap::new();
        let mut timings = BTreeMap::new();
        let mut remaining_consumers = BTreeMap::<PortEndpoint, usize>::new();
        for node in &self.nodes {
            for source in node.inbound.values() {
                *remaining_consumers.entry(source.clone()).or_default() += 1;
            }
        }
        for endpoint in self.external_outputs.values() {
            *remaining_consumers.entry(endpoint.clone()).or_default() += 1;
        }

        context.check_cancelled()?;
        for node in &self.nodes {
            let node_context = context.for_node(&node.node_id)?;
            let mut operator = node.operator.lock().await;
            let operator_inputs =
                gather_node_inputs(node, &produced_values, &external_values, &external_names)?;

            node_context.check_cancelled()?;
            let started = Instant::now();
            let process_result = operator
                .process(&operator_inputs, &node_context, runtime)
                .await;
            let duration_ns = nanos(started.elapsed());
            node_context.check_cancelled()?;
            let operator_outputs = process_result?;
            validate_and_store_outputs(node, &operator_outputs, &mut produced_values)?;
            for source in node.inbound.values() {
                let exhausted = {
                    let Some(count) = remaining_consumers.get_mut(source) else {
                        continue;
                    };
                    *count -= 1;
                    *count == 0
                };
                if exhausted {
                    remaining_consumers.remove(source);
                    produced_values.remove(source);
                }
            }
            for port in &node.output_ports {
                let endpoint = PortEndpoint {
                    node_id: node.node_id.clone(),
                    port: port.name().into(),
                };
                if !remaining_consumers.contains_key(&endpoint) {
                    produced_values.remove(&endpoint);
                }
            }
            timings.insert(
                node.node_id.clone(),
                NodeTiming {
                    duration_ns,
                    input_rows: row_counts(&operator_inputs),
                    output_rows: row_counts(&operator_outputs),
                },
            );
        }

        let outputs = self
            .external_outputs
            .iter()
            .filter_map(|(name, endpoint)| {
                produced_values
                    .get(endpoint)
                    .cloned()
                    .map(|batch| (name.clone(), batch))
            })
            .collect::<BTreeMap<_, _>>();
        Ok((outputs, timings))
    }

    async fn snapshot_unlocked(&self) -> Result<BTreeMap<String, Value>> {
        let mut state = BTreeMap::new();
        for node in &self.nodes {
            state.insert(node.node_id.clone(), node.operator.lock().await.snapshot()?);
        }
        Ok(state)
    }

    async fn restore_unlocked(&self, state: &BTreeMap<String, Value>) -> Result<()> {
        self.validate_state_map(state)?;
        let mut failures = Vec::new();
        for node in &self.nodes {
            if let Err(error) = node.operator.lock().await.restore(&state[&node.node_id]) {
                failures.push(format!("{}: {error}", node.node_id));
            }
        }
        lifecycle_result("restore", &failures)
    }

    fn validate_state_map(&self, state: &BTreeMap<String, Value>) -> Result<()> {
        let expected = self
            .nodes
            .iter()
            .map(|node| node.node_id.as_str())
            .collect::<BTreeSet<_>>();
        let actual = state.keys().map(String::as_str).collect::<BTreeSet<_>>();
        if actual != expected {
            let missing = expected.difference(&actual).copied().collect::<Vec<_>>();
            let extra = actual.difference(&expected).copied().collect::<Vec<_>>();
            return Err(CalcFlowError::CheckpointMismatch {
                message: format!(
                    "state node IDs do not match the plan; missing={missing:?}, extra={extra:?}"
                ),
            });
        }
        Ok(())
    }

    fn node(&self, node_id: &str) -> Result<&CompiledNode<CompiledBatchOperator>> {
        self.nodes
            .iter()
            .find(|node| node.node_id == node_id)
            .ok_or_else(|| CalcFlowError::Internal {
                message: format!("compiled plan has no node {node_id}"),
            })
    }
}

impl PlanTransaction<'_> {
    fn validate_inputs(&self, inputs: &BTreeMap<String, Batch>) -> Result<()> {
        self.plan.validate_external_inputs(inputs)
    }

    fn validate_state(&self, state: &BTreeMap<String, Value>) -> Result<()> {
        self.plan.validate_state_map(state)
    }

    async fn execute_validated(
        &self,
        inputs: BTreeMap<String, Batch>,
        options: ExecutionOptions,
    ) -> Result<RunResult> {
        self.plan.execute_unlocked(inputs, options).await
    }

    async fn snapshot(&self) -> Result<BTreeMap<String, Value>> {
        self.plan.snapshot_unlocked().await
    }

    async fn restore(&self, state: &BTreeMap<String, Value>) -> Result<()> {
        self.plan.restore_unlocked(state).await
    }

    async fn reset(&self) -> Result<()> {
        self.plan.reset_unlocked().await
    }

    fn begin_rollback(&self, state: BTreeMap<String, Value>) -> Result<OperationToken> {
        self.begin_operation(state, true)
    }

    fn replace_for_direct_forced_reset(
        &self,
        state_before_reset: BTreeMap<String, Value>,
    ) -> Result<OperationToken> {
        let mut state = self
            .plan
            .operation_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.in_flight.is_none() {
            return Err(self
                .recovery_error("only a direct rollback marker can be replaced by public reset"));
        }
        let token = state
            .generation
            .checked_add(1)
            .ok_or_else(|| CalcFlowError::Internal {
                message: format!(
                    "execution plan {:?} exhausted operation generations",
                    self.plan.name
                ),
            })?;
        state.generation = token;
        state.in_flight = Some(InFlightOperation {
            token,
            state: state_before_reset,
            clear_after_recovery: false,
        });
        Ok(OperationToken(token))
    }

    fn begin_operation(
        &self,
        rollback_state: BTreeMap<String, Value>,
        clear_after_recovery: bool,
    ) -> Result<OperationToken> {
        let mut state = self
            .plan
            .operation_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.in_flight.is_some() {
            return Err(self.recovery_error("another operation is still marked in flight"));
        }
        let token = state
            .generation
            .checked_add(1)
            .ok_or_else(|| CalcFlowError::Internal {
                message: format!(
                    "execution plan {:?} exhausted operation generations",
                    self.plan.name
                ),
            })?;
        state.generation = token;
        state.in_flight = Some(InFlightOperation {
            token,
            state: rollback_state,
            clear_after_recovery,
        });
        Ok(OperationToken(token))
    }

    fn commit_operation(&self, token: OperationToken) -> Result<()> {
        let mut state = self
            .plan
            .operation_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match &state.in_flight {
            Some(operation) if operation.token == token.0 => {
                state.in_flight = None;
                Ok(())
            }
            _ => Err(self.stale_operation_error(token)),
        }
    }

    async fn recover_in_flight(&self) -> Result<()> {
        let operation = self
            .plan
            .operation_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .in_flight
            .clone();
        let Some(operation) = operation else {
            return Ok(());
        };

        self.restore(&operation.state)
            .await
            .map_err(|error| self.recovery_error(&format!("plan restoration failed: {error}")))?;
        if !operation.clear_after_recovery {
            return Err(
                self.recovery_error("an interrupted forced reset must be explicitly reset again")
            );
        }
        self.commit_operation(OperationToken(operation.token))
    }

    async fn rollback_error(
        &self,
        token: OperationToken,
        original: CalcFlowError,
    ) -> CalcFlowError {
        if let Err(ownership) = self.ensure_operation_owner(token) {
            return CalcFlowError::Internal {
                message: format!(
                    "operation failed with {original}; rollback ownership also failed with {ownership}"
                ),
            };
        }
        match self.recover_in_flight().await {
            Ok(()) => original,
            Err(rollback) => CalcFlowError::Internal {
                message: format!(
                    "operation failed with {original}; rollback also failed with {rollback}"
                ),
            },
        }
    }

    fn ensure_operation_owner(&self, token: OperationToken) -> Result<()> {
        let state = self
            .plan
            .operation_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match &state.in_flight {
            Some(operation) if operation.token == token.0 => Ok(()),
            _ => Err(self.stale_operation_error(token)),
        }
    }

    fn stale_operation_error(&self, token: OperationToken) -> CalcFlowError {
        CalcFlowError::Internal {
            message: format!(
                "operation {} no longer owns execution plan {:?}'s recovery marker",
                token.0, self.plan.name
            ),
        }
    }

    fn recovery_error(&self, message: &str) -> CalcFlowError {
        CalcFlowError::RecoveryRequired {
            pipeline_name: self.plan.name.clone(),
            message: message.into(),
        }
    }
}

fn gather_node_inputs(
    node: &CompiledNode<CompiledBatchOperator>,
    produced_values: &BTreeMap<PortEndpoint, Batch>,
    external_values: &BTreeMap<PortEndpoint, Batch>,
    external_names: &BTreeMap<PortEndpoint, String>,
) -> Result<BTreeMap<String, Batch>> {
    let mut inputs = BTreeMap::new();
    for port in &node.input_ports {
        let target = PortEndpoint {
            node_id: node.node_id.clone(),
            port: port.name().into(),
        };
        let source = node.inbound.get(port.name());
        let batch = source
            .and_then(|endpoint| produced_values.get(endpoint))
            .or_else(|| {
                source
                    .is_none()
                    .then(|| external_values.get(&target))
                    .flatten()
            });
        match batch {
            Some(batch) => {
                // External inputs were validated before any operator lifecycle ran.
                if source.is_some() {
                    port.validate(batch, &format!("input {}.{}", node.node_id, port.name()))?;
                }
                inputs.insert(port.name().into(), batch.clone());
            }
            None if port.required() => {
                return Err(missing_node_input(
                    node,
                    port,
                    source,
                    external_names,
                    &target,
                ));
            }
            None => {}
        }
    }
    Ok(inputs)
}

fn missing_node_input(
    node: &CompiledNode<CompiledBatchOperator>,
    port: &Port,
    source: Option<&PortEndpoint>,
    external_names: &BTreeMap<PortEndpoint, String>,
    target: &PortEndpoint,
) -> CalcFlowError {
    let label = source.map_or_else(
        || {
            external_names.get(target).map_or_else(
                || format!("{target:?}"),
                |name| format!("graph input {name:?}"),
            )
        },
        |source| {
            format!(
                "required input {}.{} from optional output {}.{}",
                node.node_id,
                port.name(),
                source.node_id,
                source.port
            )
        },
    );
    CalcFlowError::Operator {
        node_id: node.node_id.clone(),
        message: format!("{label} is missing"),
    }
}

fn validate_and_store_outputs(
    node: &CompiledNode<CompiledBatchOperator>,
    outputs: &BTreeMap<String, Batch>,
    values: &mut BTreeMap<PortEndpoint, Batch>,
) -> Result<()> {
    let output_ports = node
        .output_ports
        .iter()
        .map(|port| (port.name(), port))
        .collect::<BTreeMap<_, _>>();
    let unknown = outputs
        .keys()
        .filter(|name| !output_ports.contains_key(name.as_str()))
        .cloned()
        .collect::<Vec<_>>();
    if !unknown.is_empty() {
        return Err(CalcFlowError::Operator {
            node_id: node.node_id.clone(),
            message: format!("returned unknown outputs: {unknown:?}"),
        });
    }
    let missing = output_ports
        .values()
        .filter(|port| port.required() && !outputs.contains_key(port.name()))
        .map(|port| port.name())
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(CalcFlowError::Operator {
            node_id: node.node_id.clone(),
            message: format!("omitted required outputs: {missing:?}"),
        });
    }
    for (name, batch) in outputs {
        output_ports[name.as_str()].validate(batch, &format!("output {}.{name}", node.node_id))?;
        values.insert(
            PortEndpoint {
                node_id: node.node_id.clone(),
                port: name.clone(),
            },
            batch.clone(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod lifecycle_tests {
    use std::{
        future::Future,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
        task::Poll,
    };

    use async_trait::async_trait;
    use chrono::Utc;
    use datafusion::arrow::{datatypes::Schema, record_batch::RecordBatch};
    use serde_json::json;

    use super::*;
    use crate::{
        BatchKind, BatchMetadata, BatchOperator, CancellationToken, JsonMap, OperatorMetadata,
        UdfRegistry,
    };

    struct LifecycleGate {
        started: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
        calls: Arc<AtomicUsize>,
        restores: Arc<AtomicUsize>,
        fail_snapshot: bool,
        fail_restore: bool,
        state: usize,
        inputs: Vec<Port>,
        outputs: Vec<Port>,
    }

    impl OperatorMetadata for LifecycleGate {
        fn name(&self) -> &'static str {
            "lifecycle_gate"
        }

        fn input_ports(&self) -> &[Port] {
            &self.inputs
        }

        fn output_ports(&self) -> &[Port] {
            &self.outputs
        }

        fn configuration(&self) -> JsonMap {
            BTreeMap::new()
        }
    }

    #[async_trait]
    impl BatchOperator for LifecycleGate {
        async fn process(
            &mut self,
            inputs: &BTreeMap<String, Batch>,
            _context: &BatchOperatorContext<'_>,
        ) -> Result<BTreeMap<String, Batch>> {
            self.state += 1;
            if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
                self.started.notify_one();
                self.release.notified().await;
            }
            Ok(BTreeMap::from([("output".into(), inputs["input"].clone())]))
        }

        fn snapshot(&self) -> Result<Value> {
            if self.fail_snapshot {
                return Err(CalcFlowError::Format {
                    message: "snapshot failure injected".into(),
                });
            }
            Ok(json!(self.state))
        }

        fn restore(&mut self, state: &Value) -> Result<()> {
            self.restores.fetch_add(1, Ordering::SeqCst);
            if self.fail_restore {
                return Err(CalcFlowError::Format {
                    message: "restore failure injected".into(),
                });
            }
            self.state = state
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| CalcFlowError::Format {
                    message: "lifecycle gate state is invalid".into(),
                })?;
            Ok(())
        }
    }

    fn lifecycle_plan(
        started: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
        calls: Arc<AtomicUsize>,
        restores: Arc<AtomicUsize>,
        fail_snapshot: bool,
        fail_restore: bool,
    ) -> Arc<BatchExecutionPlan> {
        let input = Port::new("input", BatchKind::Table, true, None).unwrap();
        let output = Port::new("output", BatchKind::Table, true, None).unwrap();
        Arc::new(
            PipelineBuilder::new("queued lifecycle")
                .unwrap()
                .add_node(
                    "gate",
                    Box::new(LifecycleGate {
                        started,
                        release,
                        calls,
                        restores,
                        fail_snapshot,
                        fail_restore,
                        state: 0,
                        inputs: vec![input],
                        outputs: vec![output],
                    }) as Box<dyn BatchOperator>,
                )
                .unwrap()
                .compile_batch(&UdfRegistry::new().snapshot())
                .unwrap(),
        )
    }

    fn inputs() -> BTreeMap<String, Batch> {
        let batch = RecordBatch::new_empty(Arc::new(Schema::empty()));
        BTreeMap::from([(
            "input".into(),
            Batch::table(vec![batch], BatchMetadata::default()).unwrap(),
        )])
    }

    async fn assert_pending_once(future: &mut (impl Future + Unpin)) {
        std::future::poll_fn(
            |context| match Future::poll(std::pin::Pin::new(future), context) {
                Poll::Pending => Poll::Ready(()),
                Poll::Ready(_) => panic!("queued execution unexpectedly completed"),
            },
        )
        .await;
    }

    fn marker(plan: &BatchExecutionPlan) -> Option<u64> {
        plan.operation_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .in_flight
            .as_ref()
            .map(|operation| operation.token)
    }

    #[tokio::test]
    async fn queued_cancellation_is_pending_before_any_second_marker_and_plan_recovers() {
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let calls = Arc::new(AtomicUsize::new(0));
        let restores = Arc::new(AtomicUsize::new(0));
        let plan = lifecycle_plan(
            Arc::clone(&started),
            Arc::clone(&release),
            Arc::clone(&calls),
            Arc::clone(&restores),
            false,
            false,
        );

        let mut first = Box::pin(plan.execute(inputs(), ExecutionOptions::default()));
        tokio::select! {
            () = started.notified() => {}
            result = &mut first => panic!("first execution did not hold the gate: {result:?}"),
        }
        let first_marker = marker(&plan).expect("the active run must own a rollback marker");

        let cancellation = CancellationToken::new();
        let mut second = Box::pin(plan.execute(
            inputs(),
            ExecutionOptions {
                cancellation: cancellation.clone(),
                ..ExecutionOptions::default()
            },
        ));
        assert_pending_once(&mut second).await;
        assert_eq!(marker(&plan), Some(first_marker));

        cancellation.cancel();
        assert_eq!(marker(&plan), Some(first_marker));
        release.notify_one();
        first.await.unwrap();
        assert!(matches!(
            second.await.unwrap_err(),
            CalcFlowError::Cancelled { .. }
        ));

        plan.execute(inputs(), ExecutionOptions::default())
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(restores.load(Ordering::SeqCst), 1);
        assert_eq!(marker(&plan), None);
    }

    #[test]
    fn only_external_operator_state_requires_an_execute_rollback_snapshot() {
        let stateless = PipelineBuilder::new("stateless")
            .unwrap()
            .add_node(
                "expression",
                Box::new(
                    ExpressionOperator::new(
                        "expression",
                        "copy = value",
                        Vec::new(),
                        None,
                        Vec::new(),
                    )
                    .unwrap(),
                ),
            )
            .unwrap()
            .compile_batch(&UdfRegistry::new().snapshot())
            .unwrap();
        let stateful = lifecycle_plan(
            Arc::new(tokio::sync::Notify::new()),
            Arc::new(tokio::sync::Notify::new()),
            Arc::new(AtomicUsize::new(1)),
            Arc::new(AtomicUsize::new(0)),
            false,
            false,
        );

        assert!(!stateless.has_operator_state);
        assert!(stateful.has_operator_state);
    }

    #[tokio::test]
    async fn queued_deadline_is_absolute_and_expires_before_second_provider_entry() {
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let calls = Arc::new(AtomicUsize::new(0));
        let restores = Arc::new(AtomicUsize::new(0));
        let plan = lifecycle_plan(
            Arc::clone(&started),
            Arc::clone(&release),
            Arc::clone(&calls),
            Arc::clone(&restores),
            false,
            false,
        );

        let mut first = Box::pin(plan.execute(inputs(), ExecutionOptions::default()));
        tokio::select! {
            () = started.notified() => {}
            result = &mut first => panic!("first execution did not hold the gate: {result:?}"),
        }

        let deadline = Utc::now() + chrono::Duration::milliseconds(50);
        let mut second = Box::pin(plan.execute(
            inputs(),
            ExecutionOptions {
                deadline: Some(deadline),
                ..ExecutionOptions::default()
            },
        ));
        assert_pending_once(&mut second).await;
        let wait = deadline
            .signed_duration_since(Utc::now())
            .to_std()
            .unwrap_or_default();
        tokio::time::sleep(wait + std::time::Duration::from_millis(10)).await;

        release.notify_one();
        first.await.unwrap();
        assert!(matches!(
            second.await.unwrap_err(),
            CalcFlowError::Cancelled { .. }
        ));
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        plan.execute(inputs(), ExecutionOptions::default())
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(restores.load(Ordering::SeqCst), 1);
        assert_eq!(marker(&plan), None);
    }

    #[tokio::test]
    async fn pre_checkpoint_input_snapshot_and_marker_failures_beat_expired_deadline() {
        let expired = Utc::now() - chrono::Duration::seconds(1);

        let input_calls = Arc::new(AtomicUsize::new(0));
        let input_restores = Arc::new(AtomicUsize::new(0));
        let input_plan = lifecycle_plan(
            Arc::new(tokio::sync::Notify::new()),
            Arc::new(tokio::sync::Notify::new()),
            Arc::clone(&input_calls),
            Arc::clone(&input_restores),
            false,
            false,
        );
        let input_error = input_plan
            .execute(
                BTreeMap::from([("wrong".into(), inputs().remove("input").unwrap())]),
                ExecutionOptions {
                    deadline: Some(expired),
                    ..ExecutionOptions::default()
                },
            )
            .await
            .unwrap_err();
        assert!(matches!(
            input_error,
            CalcFlowError::InvalidArgument { field, .. } if field == "inputs"
        ));
        assert_eq!(input_calls.load(Ordering::SeqCst), 0);
        assert_eq!(input_restores.load(Ordering::SeqCst), 0);

        let snapshot_calls = Arc::new(AtomicUsize::new(0));
        let snapshot_restores = Arc::new(AtomicUsize::new(0));
        let snapshot_plan = lifecycle_plan(
            Arc::new(tokio::sync::Notify::new()),
            Arc::new(tokio::sync::Notify::new()),
            Arc::clone(&snapshot_calls),
            Arc::clone(&snapshot_restores),
            true,
            false,
        );
        let snapshot_error = snapshot_plan
            .execute(
                inputs(),
                ExecutionOptions {
                    deadline: Some(expired),
                    ..ExecutionOptions::default()
                },
            )
            .await
            .unwrap_err();
        assert!(matches!(
            snapshot_error,
            CalcFlowError::Format { message } if message == "snapshot failure injected"
        ));
        assert_eq!(snapshot_calls.load(Ordering::SeqCst), 0);
        assert_eq!(snapshot_restores.load(Ordering::SeqCst), 0);

        let marker_calls = Arc::new(AtomicUsize::new(0));
        let marker_restores = Arc::new(AtomicUsize::new(0));
        let marker_plan = lifecycle_plan(
            Arc::new(tokio::sync::Notify::new()),
            Arc::new(tokio::sync::Notify::new()),
            Arc::clone(&marker_calls),
            Arc::clone(&marker_restores),
            false,
            false,
        );
        marker_plan
            .operation_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .generation = u64::MAX;
        let marker_error = marker_plan
            .execute(
                inputs(),
                ExecutionOptions {
                    deadline: Some(expired),
                    ..ExecutionOptions::default()
                },
            )
            .await
            .unwrap_err();
        assert!(matches!(
            marker_error,
            CalcFlowError::Internal { message }
                if message.contains("exhausted operation generations")
        ));
        assert_eq!(marker_calls.load(Ordering::SeqCst), 0);
        assert_eq!(marker_restores.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn abandoned_recovery_failure_beats_expired_deadline_and_provider_entry() {
        let started = Arc::new(tokio::sync::Notify::new());
        let calls = Arc::new(AtomicUsize::new(0));
        let restores = Arc::new(AtomicUsize::new(0));
        let plan = lifecycle_plan(
            Arc::clone(&started),
            Arc::new(tokio::sync::Notify::new()),
            Arc::clone(&calls),
            Arc::clone(&restores),
            false,
            true,
        );
        let mut abandoned = Box::pin(plan.execute(inputs(), ExecutionOptions::default()));
        tokio::select! {
            () = started.notified() => {}
            result = &mut abandoned => panic!("execution did not reach the gate: {result:?}"),
        }
        drop(abandoned);

        let error = plan
            .execute(
                inputs(),
                ExecutionOptions {
                    deadline: Some(Utc::now() - chrono::Duration::seconds(1)),
                    ..ExecutionOptions::default()
                },
            )
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            CalcFlowError::RecoveryRequired { message, .. }
                if message.contains("plan restoration failed")
                    && message.contains("restore failure injected")
        ));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(restores.load(Ordering::SeqCst), 1);
    }
}

#[cfg(test)]
#[path = "batch/parallelism_tests.rs"]
mod parallelism_tests;

#[cfg(test)]
#[path = "batch/template_tests.rs"]
mod template_tests;

#[cfg(test)]
#[path = "batch/input_partition_tests.rs"]
mod input_partition_tests;

#[cfg(test)]
mod data_tests {
    use std::{collections::BTreeMap, sync::Arc};

    use datafusion::arrow::{
        array::{Array, Int64Array},
        record_batch::RecordBatch,
    };

    use super::{gather_node_inputs, validate_and_store_outputs};
    use crate::{
        Batch, BatchMetadata, ExpressionOperator, PipelineBuilder, PortEndpoint, UdfRegistry,
    };

    #[test]
    fn endpoint_slots_preserve_batch_payload_identity() {
        let plan = PipelineBuilder::new("data slots")
            .unwrap()
            .add_node(
                "expression",
                Box::new(
                    ExpressionOperator::new(
                        "expression",
                        "plus_one = value + 1",
                        Vec::new(),
                        None,
                        Vec::new(),
                    )
                    .unwrap(),
                ),
            )
            .unwrap()
            .compile_batch(&UdfRegistry::new().snapshot())
            .unwrap();
        let node = &plan.nodes[0];
        let input_endpoint = plan.external_inputs["input"].clone();
        let record_batch = RecordBatch::try_from_iter(vec![(
            "value",
            Arc::new(Int64Array::from(vec![1, 2, 3])) as Arc<dyn Array>,
        )])
        .unwrap();
        let batch = Batch::table(vec![record_batch], BatchMetadata::default()).unwrap();
        let schema = Arc::clone(batch.table_payload().unwrap().schema());
        let external_names = BTreeMap::from([(input_endpoint.clone(), "input".to_owned())]);
        let external_values = BTreeMap::from([(input_endpoint, batch.clone())]);

        let inputs =
            gather_node_inputs(node, &BTreeMap::new(), &external_values, &external_names).unwrap();

        assert!(Arc::ptr_eq(
            inputs["input"].table_payload().unwrap().schema(),
            &schema
        ));

        let mut produced_values = BTreeMap::new();
        validate_and_store_outputs(
            node,
            &BTreeMap::from([("output".to_owned(), batch)]),
            &mut produced_values,
        )
        .unwrap();
        let output_endpoint = PortEndpoint {
            node_id: "expression".to_owned(),
            port: "output".to_owned(),
        };

        assert!(Arc::ptr_eq(
            produced_values[&output_endpoint]
                .table_payload()
                .unwrap()
                .schema(),
            &schema
        ));
    }
}

#[cfg(test)]
mod join_tests {
    use std::{collections::BTreeMap, sync::Arc, time::Duration};

    use datafusion::arrow::{
        array::{Int64Array, TimestampMicrosecondArray},
        datatypes::{DataType, Field, Schema, TimeUnit},
        record_batch::RecordBatch,
    };

    use super::CompiledBatchOperator;
    use crate::{
        Batch, BatchMetadata, CancellationToken, JoinStateLimits, JoinTimeBounds, RunContext,
        StreamJoinOperator, StreamJoinSpec,
    };

    #[tokio::test]
    async fn finite_join_does_not_require_datafusion() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int64, false),
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            ),
        ]));
        let record = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![7])),
                Arc::new(TimestampMicrosecondArray::from(vec![100])),
            ],
        )
        .unwrap();
        let input = || Batch::table(vec![record.clone()], BatchMetadata::default()).unwrap();
        let spec = StreamJoinSpec::inner(
            ["key"],
            ["key"],
            "ts",
            "ts",
            JoinTimeBounds::new(Duration::ZERO, Duration::from_micros(10)).unwrap(),
            JoinStateLimits::new(100, 1_000_000, 100).unwrap(),
        )
        .unwrap();
        let mut operator = CompiledBatchOperator::Join(Box::new(
            StreamJoinOperator::new("match", schema.clone(), schema, spec).unwrap(),
        ));
        let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
        let output = operator
            .process(
                &BTreeMap::from([("left".into(), input()), ("right".into(), input())]),
                &run,
                None,
            )
            .await
            .unwrap();
        assert_eq!(output["output"].num_rows(), 1);
    }

    fn identity_wrapper(
        name: &str,
        cols: &[&str],
        schema: &Arc<Schema>,
    ) -> crate::ExpressionOperator {
        use crate::{BatchKind, ExpressionOperator, Port};
        let select = cols.iter().map(|c| (*c).to_owned()).collect();
        ExpressionOperator::new(name, "", select, None, vec![])
            .unwrap()
            .with_ports(
                Port::with_schema_ref("input", BatchKind::Table, true, Some(Arc::clone(schema)))
                    .unwrap(),
                Port::with_schema_ref("output", BatchKind::Table, true, Some(Arc::clone(schema)))
                    .unwrap(),
            )
            .unwrap()
    }

    #[tokio::test]
    async fn batch_plan_enables_ordered_sql_through_identity_projection_wrappers() {
        use datafusion::arrow::array::{Float64Array, StringArray, UInt64Array};

        use crate::{
            BatchKind, Edge, ExecutionOptions, PipelineBuilder, Port, PortEndpoint, SqlOperator,
            UdfRegistry,
        };

        let input_schema = Arc::new(Schema::new(vec![
            Field::new(
                "event_time",
                DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC"))),
                false,
            ),
            Field::new("sequence", DataType::UInt64, false),
            Field::new("symbol", DataType::Utf8, false),
            Field::new("price", DataType::Float64, false),
        ]));
        let output_schema = Arc::new(Schema::new(vec![
            Field::new("sequence", DataType::UInt64, false),
            Field::new("value", DataType::Float64, true),
        ]));
        let input_wrap = identity_wrapper(
            "input",
            &["event_time", "sequence", "symbol", "price"],
            &input_schema,
        );
        let sql_node = SqlOperator::new(
            "cf_sql",
            "SELECT sequence, AVG(price) OVER (PARTITION BY symbol ORDER BY event_time, sequence ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS value FROM input",
            vec!["input".into()],
            vec![],
        )
        .unwrap()
        .with_ports(
            vec![
                Port::with_schema_ref(
                    "input",
                    BatchKind::Table,
                    true,
                    Some(Arc::clone(&input_schema)),
                )
                .unwrap(),
            ],
            Port::with_schema_ref(
                "output",
                BatchKind::Table,
                true,
                Some(Arc::clone(&output_schema)),
            )
            .unwrap(),
        )
        .unwrap();
        let output_wrap = identity_wrapper("out", &["sequence", "value"], &output_schema);
        let plan = PipelineBuilder::new("wrapped-sql")
            .unwrap()
            .add_node("input", Box::new(input_wrap))
            .unwrap()
            .add_node("cf_sql", Box::new(sql_node))
            .unwrap()
            .add_node("out", Box::new(output_wrap))
            .unwrap()
            .connect(Edge {
                source: PortEndpoint::new("input", "output").unwrap(),
                target: PortEndpoint::new("cf_sql", "input").unwrap(),
            })
            .unwrap()
            .connect(Edge {
                source: PortEndpoint::new("cf_sql", "output").unwrap(),
                target: PortEndpoint::new("out", "input").unwrap(),
            })
            .unwrap()
            .compile_batch(&UdfRegistry::new().snapshot())
            .unwrap();
        let record = RecordBatch::try_new(
            Arc::clone(&input_schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(vec![1, 1, 2, 2]).with_timezone("UTC")),
                Arc::new(UInt64Array::from(vec![0, 1, 2, 3])),
                Arc::new(StringArray::from(vec!["A", "B", "A", "B"])),
                Arc::new(Float64Array::from(vec![1.0, 3.0, 3.0, 7.0])),
            ],
        )
        .unwrap();
        let input_key = plan.external_inputs.keys().next().unwrap().clone();
        let result = plan
            .execute(
                BTreeMap::from([(
                    input_key,
                    Batch::table(vec![record], BatchMetadata::default()).unwrap(),
                )]),
                ExecutionOptions::default(),
            )
            .await
            .unwrap();
        let metric = &result.datafusion_metrics[0];
        assert!(
            metric.physical_plan.contains("CalcFlowOrderedAvgExec"),
            "{}",
            metric.physical_plan
        );
        assert_eq!(metric.sort_operator_count, 0);
    }
}
