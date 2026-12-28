//! The finite one-shot execution plan and its state-lifecycle machinery.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex as StdMutex},
    time::Instant,
};

use serde_json::Value;

use crate::datafusion_template::QueryTemplates;
use crate::operator::expression::native_batch::chain::{
    ChainStageSpec, ChainStageTemplate, FusedChainOutput, try_execute_fused_chain,
};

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

    fn uses_shared_datafusion_session(&self) -> bool {
        match self {
            Self::Sql(_) => true,
            Self::Expression(expr) => !expr.is_sessionless_batch(),
            _ => false,
        }
    }

    fn is_lock_free_stateless(&self) -> bool {
        matches!(self, Self::Expression(_) | Self::Sql(_))
            || matches!(
                self,
                Self::External(operator) if crate::array::is_stateless_native_operator(operator.as_ref())
            )
    }

    fn is_sql(&self) -> bool {
        matches!(self, Self::Sql(_))
    }

    fn is_pure_column_projection(&self) -> bool {
        matches!(self, Self::Expression(expr) if expr.is_pure_column_projection())
    }

    fn batch_fusion_stage(&self) -> Option<ChainStageSpec> {
        match self {
            Self::Expression(expr) => expr.batch_fusion_stage(),
            _ => None,
        }
    }

    async fn process_shared(
        &self,
        inputs: &BTreeMap<String, Batch>,
        run: &RunContext,
        datafusion: Option<&DataFusionRuntime>,
    ) -> Result<BTreeMap<String, Batch>> {
        match self {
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
            Self::External(operator) => {
                if let Some(result) = crate::array::process_stateless_native_operator(
                    operator.as_ref(),
                    inputs,
                    &BatchOperatorContext { run },
                )
                .await
                {
                    return result;
                }
                Err(CalcFlowError::Internal {
                    message: "lock-free batch operator slot held a stateful operator".into(),
                })
            }
            _ => Err(CalcFlowError::Internal {
                message: "lock-free batch operator slot held a stateful operator".into(),
            }),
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

#[derive(Clone)]
enum BatchOperatorSlot {
    Shared(Arc<CompiledBatchOperator>),
    Locked(Arc<tokio::sync::Mutex<CompiledBatchOperator>>),
}

impl BatchOperatorSlot {
    fn from_compiled(operator: Arc<tokio::sync::Mutex<CompiledBatchOperator>>) -> Self {
        match Arc::try_unwrap(operator) {
            Ok(mutex) => {
                let op = mutex.into_inner();
                if op.is_lock_free_stateless() {
                    Self::Shared(Arc::new(op))
                } else {
                    Self::Locked(Arc::new(tokio::sync::Mutex::new(op)))
                }
            }
            Err(shared) => Self::Locked(shared),
        }
    }

    fn batch_fusion_stage(&self) -> Option<ChainStageSpec> {
        match self {
            Self::Shared(op) => op.batch_fusion_stage(),
            Self::Locked(_) => None,
        }
    }

    fn is_sql(&self) -> bool {
        matches!(self, Self::Shared(op) if op.is_sql())
    }

    fn is_pure_column_projection(&self) -> bool {
        matches!(self, Self::Shared(op) if op.is_pure_column_projection())
    }

    async fn uses_shared_datafusion_session(&self) -> bool {
        match self {
            Self::Shared(op) => op.uses_shared_datafusion_session(),
            Self::Locked(mu) => mu.lock().await.uses_shared_datafusion_session(),
        }
    }

    async fn process(
        &self,
        inputs: &BTreeMap<String, Batch>,
        run: &RunContext,
        datafusion: Option<&DataFusionRuntime>,
    ) -> Result<BTreeMap<String, Batch>> {
        match self {
            Self::Shared(op) => op.process_shared(inputs, run, datafusion).await,
            Self::Locked(mu) => mu.lock().await.process(inputs, run, datafusion).await,
        }
    }

    async fn snapshot(&self) -> Result<Value> {
        match self {
            Self::Shared(op) => op.snapshot(),
            Self::Locked(mu) => mu.lock().await.snapshot(),
        }
    }

    async fn restore(&self, state: &Value) -> Result<()> {
        match self {
            Self::Shared(_) if state.is_null() => Ok(()),
            Self::Shared(_) => Err(CalcFlowError::Format {
                message: "stateless operator state must be null".into(),
            }),
            Self::Locked(mu) => mu.lock().await.restore(state),
        }
    }

    async fn reset(&self) -> Result<()> {
        match self {
            Self::Shared(_) => Ok(()),
            Self::Locked(mu) => mu.lock().await.reset(),
        }
    }
}

pub(crate) struct BatchNode {
    pub(crate) node_id: String,
    operator: BatchOperatorSlot,
    pub(crate) input_ports: Vec<Port>,
    pub(crate) output_ports: Vec<Port>,
    pub(crate) inbound: BTreeMap<String, PortEndpoint>,
}

impl From<CompiledNode<CompiledBatchOperator>> for BatchNode {
    fn from(node: CompiledNode<CompiledBatchOperator>) -> Self {
        Self {
            node_id: node.node_id,
            operator: BatchOperatorSlot::from_compiled(node.operator),
            input_ports: node.input_ports,
            output_ports: node.output_ports,
            inbound: node.inbound,
        }
    }
}

#[derive(Clone)]
enum WaveUnit {
    Single(usize),
    FusedExprChain {
        indices: Vec<usize>,
        stages: Arc<[ChainStageSpec]>,
    },
}

struct BatchPlanCore {
    name: String,
    nodes: Vec<BatchNode>,
    execution_waves: Vec<Vec<WaveUnit>>,
    external_inputs: BTreeMap<String, PortEndpoint>,
    external_names: BTreeMap<PortEndpoint, String>,
    external_outputs: BTreeMap<String, PortEndpoint>,
    initial_remaining_consumers: BTreeMap<PortEndpoint, usize>,
    fingerprint: String,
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
}

fn collect_static_declarations(
    external_inputs: &BTreeMap<String, PortEndpoint>,
    specs: Vec<crate::StaticInputSpec>,
) -> Result<BTreeMap<String, crate::StaticInputSpec>> {
    let mut declarations = BTreeMap::new();
    for spec in specs {
        let name = spec.name().to_owned();
        if !external_inputs.contains_key(&name) || declarations.insert(name.clone(), spec).is_some()
        {
            return Err(CalcFlowError::Compile {
                message: format!("invalid or duplicate static input binding {name:?}"),
            });
        }
    }
    Ok(declarations)
}

impl BatchExecutionPlan {
    pub(crate) fn with_static_input_specs(
        mut self,
        specs: Vec<crate::StaticInputSpec>,
    ) -> Result<Self> {
        let core = Arc::get_mut(&mut self.core).ok_or_else(|| CalcFlowError::Internal {
            message: "cannot attach static input specs to a forked batch plan".into(),
        })?;
        let declarations = collect_static_declarations(&core.external_inputs, specs)?;
        core.native_statics
            .configure(&core.external_inputs, &declarations)?;
        if !declarations.is_empty() {
            core.fingerprint = static_fingerprint(&core.fingerprint, &declarations)?;
        }
        Ok(self)
    }

    /// Forks a stateless batch execution plan in O(1) by sharing its immutable
    /// compiled graph and query templates across independent runs.
    ///
    /// Returns `None` when the plan contains stateful external batch operators
    /// so callers compile an isolated instance instead.
    pub fn fork_stateless(&self) -> Option<Self> {
        if self.core.has_operator_state {
            return None;
        }
        Some(Self {
            core: Arc::clone(&self.core),
            run_lock: tokio::sync::Mutex::new(()),
            operation_state: StdMutex::new(OperationState::default()),
        })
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
            .field("name", &self.core.name)
            .field("fingerprint", &self.core.fingerprint)
            .finish_non_exhaustive()
    }
}

pub struct BatchExecutionPlan {
    core: Arc<BatchPlanCore>,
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

/// Computes which SQL nodes may run unordered native physical plans.
///
/// Upstream nodes never block a downstream SQL node; only non-pure-projection
/// downstream consumers of a SQL node prevent unordered execution on that node.
fn unordered_native_sql_nodes(nodes: &[BatchNode]) -> BTreeSet<String> {
    let index_by_id: BTreeMap<&str, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.node_id.as_str(), i))
        .collect();
    let mut outbound: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    for (dst, node) in nodes.iter().enumerate() {
        for ep in node.inbound.values() {
            if let Some(&src) = index_by_id.get(ep.node_id.as_str()) {
                outbound[src].push(dst);
            }
        }
    }
    let mut allowed = BTreeSet::new();
    for (idx, node) in nodes.iter().enumerate() {
        if node.operator.is_sql() && downstream_are_pure_projections(idx, nodes, &outbound) {
            allowed.insert(node.node_id.clone());
        }
    }
    allowed
}

fn downstream_are_pure_projections(
    start: usize,
    nodes: &[BatchNode],
    outbound: &[Vec<usize>],
) -> bool {
    let mut stack = outbound[start].clone();
    let mut visited = vec![false; nodes.len()];
    while let Some(next) = stack.pop() {
        if visited[next] {
            continue;
        }
        visited[next] = true;
        if !nodes[next].operator.is_pure_column_projection() {
            return false;
        }
        stack.extend_from_slice(&outbound[next]);
    }
    true
}

enum WaveTaskOutcome {
    Single {
        idx: usize,
        inputs: BTreeMap<String, Batch>,
        outputs: BTreeMap<String, Batch>,
        duration_ns: u64,
    },
    FusedChain {
        indices: Vec<usize>,
        input_batch: Batch,
        fused: Option<FusedChainOutput>,
        duration_ns: u64,
    },
}
type WaveTaskHandle = tokio::task::JoinHandle<Result<WaveTaskOutcome>>;

fn build_wave_units(
    nodes: &[BatchNode],
    external_outputs: &BTreeMap<String, PortEndpoint>,
    remaining_consumers: &BTreeMap<PortEndpoint, usize>,
) -> Vec<WaveUnit> {
    let ext_out_set: BTreeSet<&PortEndpoint> = external_outputs.values().collect();
    let mut visited = vec![false; nodes.len()];
    let mut units = Vec::with_capacity(nodes.len());
    for idx in 0..nodes.len() {
        if visited[idx] {
            continue;
        }
        let Some(first_stage) = nodes[idx].operator.batch_fusion_stage() else {
            visited[idx] = true;
            units.push(WaveUnit::Single(idx));
            continue;
        };
        let (indices, stages) = collect_fusion_chain(
            idx,
            first_stage,
            nodes,
            &ext_out_set,
            remaining_consumers,
            &mut visited,
        );
        let has_native = stages
            .iter()
            .any(|s| matches!(s.stage, ChainStageTemplate::Native(_)));
        if indices.len() >= 2 && has_native {
            units.push(WaveUnit::FusedExprChain {
                indices,
                stages: Arc::from(stages),
            });
        } else {
            for node_idx in indices {
                units.push(WaveUnit::Single(node_idx));
            }
        }
    }
    units
}

fn collect_fusion_chain(
    start: usize,
    first_stage: ChainStageSpec,
    nodes: &[BatchNode],
    ext_out_set: &BTreeSet<&PortEndpoint>,
    remaining_consumers: &BTreeMap<PortEndpoint, usize>,
    visited: &mut [bool],
) -> (Vec<usize>, Vec<ChainStageSpec>) {
    visited[start] = true;
    let mut indices = vec![start];
    let mut stages = vec![first_stage];
    let mut cur = start;
    while let Some((next_idx, next_stage)) =
        find_next_chain_node(cur, nodes, ext_out_set, remaining_consumers, visited)
    {
        visited[next_idx] = true;
        indices.push(next_idx);
        stages.push(next_stage);
        cur = next_idx;
    }
    (indices, stages)
}

fn find_next_chain_node(
    cur: usize,
    nodes: &[BatchNode],
    ext_out_set: &BTreeSet<&PortEndpoint>,
    remaining_consumers: &BTreeMap<PortEndpoint, usize>,
    visited: &[bool],
) -> Option<(usize, ChainStageSpec)> {
    let cur_out = PortEndpoint {
        node_id: nodes[cur].node_id.clone(),
        port: "output".into(),
    };
    if ext_out_set.contains(&cur_out) || remaining_consumers.get(&cur_out) != Some(&1) {
        return None;
    }
    for (cand, node) in nodes.iter().enumerate().skip(cur + 1) {
        if visited[cand] || node.inbound.len() != 1 || node.inbound.get("input") != Some(&cur_out) {
            continue;
        }
        let stage = node.operator.batch_fusion_stage()?;
        return Some((cand, stage));
    }
    None
}

fn compute_execution_waves(
    nodes: &[BatchNode],
    external_outputs: &BTreeMap<String, PortEndpoint>,
    remaining_consumers: &BTreeMap<PortEndpoint, usize>,
) -> Vec<Vec<WaveUnit>> {
    let units = build_wave_units(nodes, external_outputs, remaining_consumers);
    let mut node_wave = BTreeMap::<&str, usize>::new();
    let mut waves = Vec::<Vec<WaveUnit>>::new();
    for unit in units {
        let entry_idx = match &unit {
            WaveUnit::Single(idx) => *idx,
            WaveUnit::FusedExprChain { indices, .. } => indices[0],
        };
        let wave = nodes[entry_idx]
            .inbound
            .values()
            .filter_map(|ep| node_wave.get(ep.node_id.as_str()).map(|&w| w + 1))
            .max()
            .unwrap_or(0);
        if wave >= waves.len() {
            waves.resize_with(wave + 1, Vec::new);
        }
        match &unit {
            WaveUnit::Single(idx) => {
                node_wave.insert(nodes[*idx].node_id.as_str(), wave);
            }
            WaveUnit::FusedExprChain { indices, .. } => {
                for &idx in indices {
                    node_wave.insert(nodes[idx].node_id.as_str(), wave);
                }
            }
        }
        waves[wave].push(unit);
    }
    waves
}

fn compute_remaining_consumers(
    nodes: &[BatchNode],
    external_outputs: &BTreeMap<String, PortEndpoint>,
) -> BTreeMap<PortEndpoint, usize> {
    let mut remaining_consumers = BTreeMap::<PortEndpoint, usize>::new();
    for node in nodes {
        for source in node.inbound.values() {
            *remaining_consumers.entry(source.clone()).or_default() += 1;
        }
    }
    for endpoint in external_outputs.values() {
        *remaining_consumers.entry(endpoint.clone()).or_default() += 1;
    }
    remaining_consumers
}

struct WaveRunEnv<'a> {
    external_values: &'a BTreeMap<PortEndpoint, Batch>,
    external_names: &'a BTreeMap<PortEndpoint, String>,
    context: &'a RunContext,
    runtime: Option<&'a Arc<DataFusionRuntime>>,
}

struct WaveExecutionState {
    produced_values: BTreeMap<PortEndpoint, Batch>,
    timings: BTreeMap<String, NodeTiming>,
    remaining_consumers: BTreeMap<PortEndpoint, usize>,
}

impl WaveExecutionState {
    fn new(core: &BatchPlanCore) -> Self {
        Self {
            produced_values: BTreeMap::new(),
            timings: BTreeMap::new(),
            remaining_consumers: core.initial_remaining_consumers.clone(),
        }
    }

    fn release_inputs(&mut self, node: &BatchNode) {
        for source in node.inbound.values() {
            let exhausted = self.remaining_consumers.get_mut(source).is_some_and(|c| {
                *c -= 1;
                *c == 0
            });
            if exhausted {
                self.remaining_consumers.remove(source);
                self.produced_values.remove(source);
            }
        }
    }

    fn drop_unused_outputs(&mut self, node: &BatchNode) {
        for port in &node.output_ports {
            let endpoint = PortEndpoint {
                node_id: node.node_id.clone(),
                port: port.name().into(),
            };
            if !self.remaining_consumers.contains_key(&endpoint) {
                self.produced_values.remove(&endpoint);
            }
        }
    }

    fn commit_node(
        &mut self,
        node: &BatchNode,
        operator_inputs: &BTreeMap<String, Batch>,
        operator_outputs: &BTreeMap<String, Batch>,
        duration_ns: u64,
    ) -> Result<()> {
        validate_and_store_outputs(node, operator_outputs, &mut self.produced_values)?;
        self.release_inputs(node);
        self.drop_unused_outputs(node);
        self.timings.insert(
            node.node_id.clone(),
            NodeTiming {
                duration_ns,
                input_rows: row_counts(operator_inputs),
                output_rows: row_counts(operator_outputs),
            },
        );
        Ok(())
    }
}

async fn join_wave_tasks(handles: Vec<WaveTaskHandle>) -> Result<Vec<WaveTaskOutcome>> {
    let mut outcomes = Vec::with_capacity(handles.len());
    let mut first_error = None;
    for handle in handles {
        let joined = handle.await.unwrap_or_else(|error| {
            Err(CalcFlowError::Internal {
                message: format!("batch DAG wave task failed: {error}"),
            })
        });
        match joined {
            Ok(outcome) => outcomes.push(outcome),
            Err(error) if first_error.is_none() => first_error = Some(error),
            Err(_) => {}
        }
    }
    if let Some(error) = first_error {
        return Err(error);
    }
    Ok(outcomes)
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
        let has_operator_state = self.nodes.values().any(|node| {
            matches!(
                &node.operator,
                NodeOperator::Batch(op) if !crate::array::is_stateless_native_operator(op.as_ref())
            )
        });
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
        let nodes: Vec<BatchNode> = build_nodes(self, graph.order, |definition| {
            CompiledBatchOperator::try_convert(definition)
                .expect("batch-only nodes were validated before conversion")
        })
        .into_iter()
        .map(BatchNode::from)
        .collect();
        let initial_remaining_consumers =
            compute_remaining_consumers(&nodes, &graph.external_outputs);
        let execution_waves = compute_execution_waves(
            &nodes,
            &graph.external_outputs,
            &initial_remaining_consumers,
        );
        let external_names = graph
            .external_inputs
            .iter()
            .map(|(name, endpoint)| (endpoint.clone(), name.clone()))
            .collect();
        Ok(BatchExecutionPlan {
            core: Arc::new(BatchPlanCore {
                name,
                nodes,
                execution_waves,
                external_inputs: graph.external_inputs,
                external_names,
                external_outputs: graph.external_outputs,
                initial_remaining_consumers,
                fingerprint: graph.fingerprint,
                table: graph.table,
                query_templates: Arc::default(),
                native_statics,
                has_operator_state,
                row_parallel_sql,
                row_local_projection,
                ordered_sql_scope,
                input_partitions: 1,
            }),
            run_lock: tokio::sync::Mutex::new(()),
            operation_state: StdMutex::new(OperationState::default()),
        })
    }
}

impl BatchExecutionPlan {
    pub fn name(&self) -> &str {
        &self.core.name
    }

    pub(crate) fn nodes(&self) -> &[BatchNode] {
        &self.core.nodes
    }

    pub fn fingerprint(&self) -> &str {
        &self.core.fingerprint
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
        let core = Arc::get_mut(&mut self.core).ok_or_else(|| CalcFlowError::Internal {
            message: "cannot set input_partitions on a forked batch plan".into(),
        })?;
        core.input_partitions = partitions;
        Ok(self)
    }

    pub fn datafusion_config(&self) -> Option<DataFusionConfig> {
        self.core.table.as_ref().map(|table| table.config)
    }

    pub fn requires_datafusion(&self) -> bool {
        self.core.table.is_some()
    }

    pub fn topological_order(&self) -> Vec<&str> {
        self.core
            .nodes
            .iter()
            .map(|node| node.node_id.as_str())
            .collect()
    }

    pub fn external_inputs(&self) -> &BTreeMap<String, PortEndpoint> {
        &self.core.external_inputs
    }

    pub fn external_outputs(&self) -> &BTreeMap<String, PortEndpoint> {
        &self.core.external_outputs
    }

    /// Returns the only external input name accepted by a runner.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] unless the compiled graph
    /// exposes exactly one external input.
    pub fn single_external_input(&self) -> Result<&str> {
        if self.core.external_inputs.len() != 1 {
            return Err(CalcFlowError::InvalidArgument {
                field: "plan.external_inputs".into(),
                message: "runners require exactly one external input".into(),
            });
        }
        self.core
            .external_inputs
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
        if !self.core.has_operator_state {
            // Built-in batch operators hold no run state; skip run_lock so
            // concurrent calls run lock-free across independent invocations.
            self.validate_external_inputs(&inputs)?;
            return self.execute_unlocked(inputs, options).await;
        }
        self.execute_stateful(inputs, options).await
    }

    async fn execute_stateful(
        &self,
        inputs: BTreeMap<String, Batch>,
        options: ExecutionOptions,
    ) -> Result<RunResult> {
        let transaction = self.public_transaction().await?;
        transaction.validate_inputs(&inputs)?;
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
        for node in &self.core.nodes {
            if let Err(error) = node.operator.reset().await {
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
        if !self.core.row_parallel_sql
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
        runtime.prepare_batch_sql_parallelism(input_rows, self.core.row_local_projection);
    }

    fn build_run_datafusion(
        &self,
        inputs: &BTreeMap<String, Batch>,
    ) -> Result<Option<Arc<DataFusionRuntime>>> {
        let Some(table) = &self.core.table else {
            return Ok(None);
        };
        let mut runtime = DataFusionRuntime::with_batch_templates(
            table.config,
            Arc::clone(&self.core.query_templates),
            self.core.ordered_sql_scope == OrderedSqlScope::Isolated,
        )?;
        runtime.set_unordered_native_nodes(unordered_native_sql_nodes(&self.core.nodes));
        if !table.selected_udfs.is_empty() {
            runtime.register_udfs(&table.udfs, &table.selected_udfs)?;
        }
        if self.core.input_partitions != 1 {
            runtime.set_input_partitions(self.core.input_partitions)?;
        }
        self.prepare_parallelism(table.config, &mut runtime, inputs);
        Ok(Some(Arc::new(runtime)))
    }

    async fn execute_unlocked(
        &self,
        inputs: BTreeMap<String, Batch>,
        options: ExecutionOptions,
    ) -> Result<RunResult> {
        let context = RunContext::new(options.settings, options.deadline, options.cancellation)?;
        let inputs = Arc::new(inputs);
        let context = self
            .core
            .native_statics
            .prepare_batch(Arc::clone(&inputs), context)
            .await?;
        let runtime = self.build_run_datafusion(&inputs)?;
        let execution = self
            .execute_nodes(&inputs, &context, runtime.as_ref())
            .await;
        if let Some(runtime) = &runtime {
            runtime.close();
        }
        let mut datafusion_metrics = runtime
            .as_deref()
            .map_or_else(Vec::new, DataFusionRuntime::metrics);
        let (outputs, node_timings) = execution?;
        let run_result_start = Instant::now();
        let metadata = RunMetadata {
            run_id: context.run_id().into(),
            pipeline_name: self.core.name.clone(),
            pipeline_fingerprint: self.core.fingerprint.clone(),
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
            .filter(|name| !self.core.external_inputs.contains_key(*name))
            .cloned()
            .collect::<Vec<_>>();
        if !unknown.is_empty() {
            return Err(CalcFlowError::InvalidArgument {
                field: "inputs".into(),
                message: format!("unknown graph inputs: {unknown:?}"),
            });
        }
        for (name, endpoint) in &self.core.external_inputs {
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
        runtime: Option<&Arc<DataFusionRuntime>>,
    ) -> Result<(BTreeMap<String, Batch>, BTreeMap<String, NodeTiming>)> {
        let external_values = self
            .core
            .external_inputs
            .iter()
            .filter_map(|(name, endpoint)| {
                inputs
                    .get(name)
                    .cloned()
                    .map(|batch| (endpoint.clone(), batch))
            })
            .collect::<BTreeMap<_, _>>();
        let mut state = WaveExecutionState::new(&self.core);
        let env = WaveRunEnv {
            external_values: &external_values,
            external_names: &self.core.external_names,
            context,
            runtime,
        };
        let workers = tokio::runtime::Handle::try_current()
            .map_or(1, |handle| handle.metrics().num_workers());

        context.check_cancelled()?;
        for wave in &self.core.execution_waves {
            self.execute_wave(wave, workers, &env, &mut state).await?;
        }

        let outputs = self
            .core
            .external_outputs
            .iter()
            .filter_map(|(name, endpoint)| {
                state
                    .produced_values
                    .get(endpoint)
                    .cloned()
                    .map(|batch| (name.clone(), batch))
            })
            .collect::<BTreeMap<_, _>>();
        Ok((outputs, state.timings))
    }

    async fn execute_wave(
        &self,
        wave: &[WaveUnit],
        workers: usize,
        env: &WaveRunEnv<'_>,
        state: &mut WaveExecutionState,
    ) -> Result<()> {
        if wave.len() < 2 || self.core.has_operator_state || workers < 2 {
            return self.execute_serial_units(wave, env, state).await;
        }
        self.execute_parallel_wave(wave, env, state).await
    }

    async fn execute_serial_units(
        &self,
        units: &[WaveUnit],
        env: &WaveRunEnv<'_>,
        state: &mut WaveExecutionState,
    ) -> Result<()> {
        for unit in units {
            match unit {
                WaveUnit::Single(idx) => self.execute_single_node(*idx, env, state).await?,
                WaveUnit::FusedExprChain { indices, stages } => {
                    self.execute_fused_chain(indices, stages, env, state)
                        .await?;
                }
            }
        }
        Ok(())
    }

    async fn execute_fused_chain(
        &self,
        indices: &[usize],
        stages: &[ChainStageSpec],
        env: &WaveRunEnv<'_>,
        state: &mut WaveExecutionState,
    ) -> Result<()> {
        let entry_node = &self.core.nodes[indices[0]];
        let operator_inputs = gather_node_inputs(
            entry_node,
            &state.produced_values,
            env.external_values,
            env.external_names,
        )?;
        let Some(input_batch) = operator_inputs.get("input") else {
            return self.execute_serial_indices(indices, env, state).await;
        };
        let Some(runtime) = env.runtime else {
            return self.execute_serial_indices(indices, env, state).await;
        };
        env.context.check_cancelled()?;
        let started = Instant::now();
        let workers = runtime.native_expression_workers(input_batch);
        let fused = try_execute_fused_chain(stages, input_batch, workers).await?;
        let duration_ns = nanos(started.elapsed());
        env.context.check_cancelled()?;
        let Some(fused) = fused else {
            return self.execute_serial_indices(indices, env, state).await;
        };
        self.commit_fused_chain(
            indices,
            input_batch,
            fused,
            duration_ns,
            Some(runtime),
            state,
        )
    }

    fn commit_fused_chain(
        &self,
        indices: &[usize],
        input_batch: &Batch,
        fused: FusedChainOutput,
        duration_ns: u64,
        runtime: Option<&Arc<DataFusionRuntime>>,
        state: &mut WaveExecutionState,
    ) -> Result<()> {
        let exit_node = &self.core.nodes[*indices.last().expect("non-empty chain")];
        let final_outputs = BTreeMap::from([("output".into(), fused.batch)]);
        validate_and_store_outputs(exit_node, &final_outputs, &mut state.produced_values)?;
        state.release_inputs(&self.core.nodes[indices[0]]);
        state.drop_unused_outputs(exit_node);
        let mut prev_rows = input_batch.num_rows();
        let last_pos = indices.len() - 1;
        for (pos, &idx) in indices.iter().enumerate() {
            let out_rows = fused.stage_output_rows[pos];
            let node_id = &self.core.nodes[idx].node_id;
            let stage_ns = if pos == last_pos { duration_ns } else { 0 };
            if fused.stage_is_native[pos]
                && let Some(rt) = runtime
            {
                rt.record_native_expression_metric_stage(
                    Some(node_id.as_str()),
                    input_batch,
                    prev_rows,
                    out_rows,
                    stage_ns,
                    fused.lanes,
                );
            }
            state.timings.insert(
                node_id.clone(),
                NodeTiming {
                    duration_ns: stage_ns,
                    input_rows: BTreeMap::from([("input".into(), prev_rows)]),
                    output_rows: BTreeMap::from([("output".into(), out_rows)]),
                },
            );
            prev_rows = out_rows;
        }
        Ok(())
    }

    async fn execute_single_node(
        &self,
        idx: usize,
        env: &WaveRunEnv<'_>,
        state: &mut WaveExecutionState,
    ) -> Result<()> {
        let node = &self.core.nodes[idx];
        let node_context = env.context.for_node(&node.node_id)?;
        let operator_inputs = gather_node_inputs(
            node,
            &state.produced_values,
            env.external_values,
            env.external_names,
        )?;
        node_context.check_cancelled()?;
        let started = Instant::now();
        let process_result = node
            .operator
            .process(
                &operator_inputs,
                &node_context,
                env.runtime.map(Arc::as_ref),
            )
            .await;
        let duration_ns = nanos(started.elapsed());
        node_context.check_cancelled()?;
        let operator_outputs = process_result?;
        state.commit_node(node, &operator_inputs, &operator_outputs, duration_ns)
    }

    async fn partition_wave<'a>(
        &self,
        wave: &'a [WaveUnit],
    ) -> (Vec<&'a WaveUnit>, Vec<&'a WaveUnit>) {
        let mut parallel = Vec::with_capacity(wave.len());
        let mut deferred = Vec::new();
        let mut seen_df_session = false;
        for unit in wave {
            let uses_df = match unit {
                WaveUnit::Single(idx) => {
                    self.core.nodes[*idx]
                        .operator
                        .uses_shared_datafusion_session()
                        .await
                }
                WaveUnit::FusedExprChain { .. } => false,
            };
            if uses_df && seen_df_session {
                deferred.push(unit);
            } else {
                seen_df_session |= uses_df;
                parallel.push(unit);
            }
        }
        (parallel, deferred)
    }

    async fn execute_serial_indices(
        &self,
        indices: &[usize],
        env: &WaveRunEnv<'_>,
        state: &mut WaveExecutionState,
    ) -> Result<()> {
        for &idx in indices {
            self.execute_single_node(idx, env, state).await?;
        }
        Ok(())
    }

    async fn commit_wave_outcomes(
        &self,
        outcomes: Vec<WaveTaskOutcome>,
        env: &WaveRunEnv<'_>,
        state: &mut WaveExecutionState,
    ) -> Result<()> {
        let mut fallback_indices = Vec::new();
        for outcome in outcomes {
            match outcome {
                WaveTaskOutcome::Single {
                    idx,
                    inputs,
                    outputs,
                    duration_ns,
                } => {
                    state.commit_node(&self.core.nodes[idx], &inputs, &outputs, duration_ns)?;
                }
                WaveTaskOutcome::FusedChain {
                    indices,
                    input_batch,
                    fused: Some(fused),
                    duration_ns,
                } => {
                    self.commit_fused_chain(
                        &indices,
                        &input_batch,
                        fused,
                        duration_ns,
                        env.runtime,
                        state,
                    )?;
                }
                WaveTaskOutcome::FusedChain {
                    indices,
                    fused: None,
                    ..
                } => fallback_indices.extend(indices),
            }
        }
        self.execute_serial_indices(&fallback_indices, env, state)
            .await
    }

    async fn execute_parallel_wave(
        &self,
        wave: &[WaveUnit],
        env: &WaveRunEnv<'_>,
        state: &mut WaveExecutionState,
    ) -> Result<()> {
        let (parallel, deferred) = self.partition_wave(wave).await;
        if parallel.len() < 2 {
            return self.execute_serial_units(wave, env, state).await;
        }
        let metrics_start = env.runtime.map_or(0, |rt| rt.metrics_len());
        let tasks = self.spawn_wave_tasks(&parallel, &state.produced_values, env)?;
        let outcomes = join_wave_tasks(tasks).await?;
        self.commit_wave_outcomes(outcomes, env, state).await?;
        if let Some(rt) = env.runtime {
            let mut order = Vec::new();
            for unit in &parallel {
                match unit {
                    WaveUnit::Single(idx) => order.push(self.core.nodes[*idx].node_id.as_str()),
                    WaveUnit::FusedExprChain { indices, .. } => {
                        for &idx in indices {
                            order.push(self.core.nodes[idx].node_id.as_str());
                        }
                    }
                }
            }
            rt.reorder_metrics_since(metrics_start, &order);
        }
        for unit in deferred {
            match unit {
                WaveUnit::Single(idx) => self.execute_single_node(*idx, env, state).await?,
                WaveUnit::FusedExprChain { indices, stages } => {
                    self.execute_fused_chain(indices, stages, env, state)
                        .await?;
                }
            }
        }
        Ok(())
    }

    fn spawn_wave_tasks(
        &self,
        units: &[&WaveUnit],
        produced_values: &BTreeMap<PortEndpoint, Batch>,
        env: &WaveRunEnv<'_>,
    ) -> Result<Vec<WaveTaskHandle>> {
        let mut handles = Vec::with_capacity(units.len());
        for &unit in units {
            match unit {
                WaveUnit::Single(idx) => {
                    handles.push(self.spawn_single_task(*idx, produced_values, env)?);
                }
                WaveUnit::FusedExprChain { indices, stages } => {
                    handles.push(self.spawn_chain_task(indices, stages, produced_values, env)?);
                }
            }
        }
        Ok(handles)
    }

    fn spawn_single_task(
        &self,
        idx: usize,
        produced_values: &BTreeMap<PortEndpoint, Batch>,
        env: &WaveRunEnv<'_>,
    ) -> Result<WaveTaskHandle> {
        let node = &self.core.nodes[idx];
        let node_context = env.context.for_node(&node.node_id)?;
        let operator_inputs = gather_node_inputs(
            node,
            produced_values,
            env.external_values,
            env.external_names,
        )?;
        node_context.check_cancelled()?;
        let operator = node.operator.clone();
        let runtime = env.runtime.cloned();
        Ok(tokio::task::spawn(async move {
            node_context.check_cancelled()?;
            let started = Instant::now();
            let process_result = operator
                .process(&operator_inputs, &node_context, runtime.as_deref())
                .await;
            let duration_ns = nanos(started.elapsed());
            node_context.check_cancelled()?;
            let outputs = process_result?;
            Ok(WaveTaskOutcome::Single {
                idx,
                inputs: operator_inputs,
                outputs,
                duration_ns,
            })
        }))
    }

    fn spawn_chain_task(
        &self,
        indices: &[usize],
        stages: &Arc<[ChainStageSpec]>,
        produced_values: &BTreeMap<PortEndpoint, Batch>,
        env: &WaveRunEnv<'_>,
    ) -> Result<WaveTaskHandle> {
        let entry_node = &self.core.nodes[indices[0]];
        let operator_inputs = gather_node_inputs(
            entry_node,
            produced_values,
            env.external_values,
            env.external_names,
        )?;
        let input_batch =
            operator_inputs
                .get("input")
                .cloned()
                .ok_or_else(|| CalcFlowError::Internal {
                    message: format!("fused chain entry {:?} missing input", entry_node.node_id),
                })?;
        let context = env.context.for_node(&entry_node.node_id)?;
        let stages = Arc::clone(stages);
        let indices = indices.to_vec();
        let workers = env
            .runtime
            .map_or(1, |rt| rt.native_expression_workers(&input_batch));
        let has_runtime = env.runtime.is_some();
        Ok(tokio::task::spawn(async move {
            context.check_cancelled()?;
            let started = Instant::now();
            let fused = if has_runtime {
                try_execute_fused_chain(&stages, &input_batch, workers).await?
            } else {
                None
            };
            let duration_ns = nanos(started.elapsed());
            context.check_cancelled()?;
            Ok(WaveTaskOutcome::FusedChain {
                indices,
                input_batch,
                fused,
                duration_ns,
            })
        }))
    }

    async fn snapshot_unlocked(&self) -> Result<BTreeMap<String, Value>> {
        let mut state = BTreeMap::new();
        for node in &self.core.nodes {
            state.insert(node.node_id.clone(), node.operator.snapshot().await?);
        }
        Ok(state)
    }

    async fn restore_unlocked(&self, state: &BTreeMap<String, Value>) -> Result<()> {
        self.validate_state_map(state)?;
        let mut failures = Vec::new();
        for node in &self.core.nodes {
            if let Err(error) = node.operator.restore(&state[&node.node_id]).await {
                failures.push(format!("{}: {error}", node.node_id));
            }
        }
        lifecycle_result("restore", &failures)
    }

    fn validate_state_map(&self, state: &BTreeMap<String, Value>) -> Result<()> {
        let expected = self
            .core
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

    fn node(&self, node_id: &str) -> Result<&BatchNode> {
        self.core
            .nodes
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
                    self.plan.core.name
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
                    self.plan.core.name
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
                token.0, self.plan.core.name
            ),
        }
    }

    fn recovery_error(&self, message: &str) -> CalcFlowError {
        CalcFlowError::RecoveryRequired {
            pipeline_name: self.plan.core.name.clone(),
            message: message.into(),
        }
    }
}

fn gather_node_inputs(
    node: &BatchNode,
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
    node: &BatchNode,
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
    node: &BatchNode,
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

        assert!(!stateless.core.has_operator_state);
        assert!(stateful.core.has_operator_state);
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

    #[tokio::test]
    async fn fork_stateless_returns_none_for_stateful_external_operator() {
        let external = LifecycleGate {
            started: Arc::new(tokio::sync::Notify::new()),
            release: Arc::new(tokio::sync::Notify::new()),
            calls: Arc::new(AtomicUsize::new(0)),
            restores: Arc::new(AtomicUsize::new(0)),
            fail_snapshot: false,
            fail_restore: false,
            state: 0,
            inputs: vec![Port::new("input", BatchKind::Table, true, None).unwrap()],
            outputs: vec![Port::new("output", BatchKind::Table, true, None).unwrap()],
        };
        let plan = PipelineBuilder::new("stateful-fork")
            .unwrap()
            .add_node("ext", Box::new(external) as Box<dyn BatchOperator>)
            .unwrap()
            .compile_batch(&UdfRegistry::new().snapshot())
            .unwrap();
        assert!(plan.fork_stateless().is_none());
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
        let node = &plan.core.nodes[0];
        let input_endpoint = plan.core.external_inputs["input"].clone();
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
        let input_key = plan.core.external_inputs.keys().next().unwrap().clone();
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

    fn make_fanout_expr(
        id: &str,
        exprs: Vec<String>,
        in_fields: Vec<Field>,
        out_fields: Vec<Field>,
    ) -> crate::ExpressionOperator {
        use crate::{BatchKind, ExpressionOperator, Port};
        ExpressionOperator::new(id, "", exprs, None, vec![])
            .unwrap()
            .with_ports(
                Port::new("input", BatchKind::Table, true, Some(in_fields)).unwrap(),
                Port::new("output", BatchKind::Table, true, Some(out_fields)).unwrap(),
            )
            .unwrap()
    }

    fn build_fanout_wave_batch(schema: Arc<Schema>) -> Batch {
        use datafusion::arrow::array::{Float64Array, StringArray, TimestampMicrosecondArray};
        use datafusion::arrow::record_batch::RecordBatch;
        let rows = 4_096_usize;
        let times = (0..rows)
            .map(|r| 1_700_000_000_000_000_i64 + i64::try_from(r / 32).unwrap() * 1_000_000)
            .collect::<Vec<_>>();
        let syms = (0..rows)
            .map(|r| format!("S{}", r % 16))
            .collect::<Vec<_>>();
        let vals = (0..rows)
            .map(|r| f64::from(u32::try_from(r).unwrap()) * 0.25)
            .collect::<Vec<_>>();
        let rec = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(TimestampMicrosecondArray::from(times).with_timezone("UTC")),
                Arc::new(StringArray::from(syms)),
                Arc::new(Float64Array::from(vals)),
            ],
        )
        .unwrap();
        Batch::table(vec![rec], BatchMetadata::default()).unwrap()
    }

    fn build_fanout_wave_plan() -> (crate::BatchExecutionPlan, Batch) {
        use crate::{
            AggregateFunction, Edge, NodeOperator, PipelineBuilder, PortEndpoint, UdfRegistry,
            WindowAggregateOperator, WindowSpec,
        };
        use datafusion::arrow::datatypes::{DataType, Field, Schema, TimeUnit};

        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "event_time",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("symbol", DataType::Utf8, false),
            Field::new("value", DataType::Float64, false),
        ]));
        let fields: Vec<Field> = schema.fields().iter().map(|f| (**f).clone()).collect();
        let root = make_fanout_expr(
            "root",
            vec!["event_time".into(), "symbol".into(), "value".into()],
            fields.clone(),
            fields.clone(),
        );
        let expr_a = make_fanout_expr(
            "expr_a",
            vec!["value * 2.0 + 1.0 AS doubled".into()],
            fields.clone(),
            vec![Field::new("doubled", DataType::Float64, false)],
        );
        let expr_b = make_fanout_expr(
            "expr_b",
            vec!["value * 3.0 - 2.0 AS tripled".into()],
            fields,
            vec![Field::new("tripled", DataType::Float64, false)],
        );
        let win_spec = WindowSpec::tumbling("event_time", Duration::from_mins(1))
            .unwrap()
            .group_by(["symbol"])
            .unwrap()
            .aggregate(AggregateFunction::Sum, "value", "v_sum")
            .unwrap();
        let win = WindowAggregateOperator::new("win", Arc::clone(&schema), win_spec).unwrap();
        let plan = PipelineBuilder::new("fanout-wave-test")
            .unwrap()
            .add_node("root", NodeOperator::Expression(root))
            .unwrap()
            .add_node("expr_a", NodeOperator::Expression(expr_a))
            .unwrap()
            .add_node("expr_b", NodeOperator::Expression(expr_b))
            .unwrap()
            .add_node("win", win)
            .unwrap()
            .connect(Edge::new(
                PortEndpoint::new("root", "output").unwrap(),
                PortEndpoint::new("expr_a", "input").unwrap(),
            ))
            .unwrap()
            .connect(Edge::new(
                PortEndpoint::new("root", "output").unwrap(),
                PortEndpoint::new("expr_b", "input").unwrap(),
            ))
            .unwrap()
            .connect(Edge::new(
                PortEndpoint::new("root", "output").unwrap(),
                PortEndpoint::new("win", "input").unwrap(),
            ))
            .unwrap()
            .compile_batch(&UdfRegistry::new().snapshot())
            .unwrap();
        let batch = build_fanout_wave_batch(schema);
        (plan, batch)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn parallel_wave_fanout_matches_serial_and_preserves_metric_order() {
        use crate::ExecutionOptions;
        let (plan, batch) = build_fanout_wave_plan();
        assert_eq!(plan.core.execution_waves.len(), 2);
        assert_eq!(plan.core.execution_waves[1].len(), 3);
        let in_key = plan.single_external_input().unwrap().to_owned();
        let inputs = BTreeMap::from([(in_key, batch)]);

        let parallel_res = plan
            .execute(inputs.clone(), ExecutionOptions::default())
            .await
            .unwrap();
        let serial_rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let serial_res = tokio::task::spawn_blocking(move || {
            serial_rt.block_on(plan.execute(inputs, ExecutionOptions::default()))
        })
        .await
        .unwrap()
        .unwrap();

        assert_eq!(
            parallel_res.outputs.keys().collect::<Vec<_>>(),
            serial_res.outputs.keys().collect::<Vec<_>>()
        );
        for (name, par_batch) in &parallel_res.outputs {
            let par_recs = par_batch.table_payload().unwrap().batches();
            let ser_recs = serial_res.outputs[name].table_payload().unwrap().batches();
            assert_eq!(par_recs, ser_recs, "output mismatch on {name}");
        }
        let par_metric_nodes: Vec<_> = parallel_res
            .datafusion_metrics
            .iter()
            .map(|m| m.node_id.clone())
            .collect();
        let ser_metric_nodes: Vec<_> = serial_res
            .datafusion_metrics
            .iter()
            .map(|m| m.node_id.clone())
            .collect();
        assert_eq!(par_metric_nodes, ser_metric_nodes);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn parallel_wave_cancellation_releases_locks_for_subsequent_run() {
        use crate::{CalcFlowError, ExecutionOptions};
        let (plan, batch) = build_fanout_wave_plan();
        let in_key = plan.single_external_input().unwrap().to_owned();
        let inputs = BTreeMap::from([(in_key, batch)]);
        let token = CancellationToken::new();
        token.cancel();
        let err = plan
            .execute(
                inputs.clone(),
                ExecutionOptions {
                    cancellation: token,
                    ..ExecutionOptions::default()
                },
            )
            .await
            .unwrap_err();
        assert!(matches!(err, CalcFlowError::Cancelled { .. }));
        let ok = plan
            .execute(inputs, ExecutionOptions::default())
            .await
            .unwrap();
        assert_eq!(ok.outputs.len(), 3);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn fork_stateless_shares_core_and_executes_concurrently_lock_free() {
        use crate::ExecutionOptions;
        let (plan, batch) = build_fanout_wave_plan();
        let in_key = plan.single_external_input().unwrap().to_owned();
        let inputs = BTreeMap::from([(in_key, batch)]);
        let expected = plan
            .execute(inputs.clone(), ExecutionOptions::default())
            .await
            .unwrap();

        let mut handles = Vec::new();
        for _ in 0..4 {
            let forked = plan.fork_stateless().expect("stateless plan must fork");
            assert_eq!(forked.name(), plan.name());
            assert_eq!(forked.fingerprint(), plan.fingerprint());
            let run_inputs = inputs.clone();
            handles.push(tokio::spawn(async move {
                forked
                    .execute(run_inputs, ExecutionOptions::default())
                    .await
                    .unwrap()
            }));
        }
        for handle in handles {
            let res = handle.await.unwrap();
            for (name, expected_batch) in &expected.outputs {
                assert_eq!(
                    res.outputs[name].table_payload().unwrap().batches(),
                    expected_batch.table_payload().unwrap().batches()
                );
            }
        }
        let snap = plan.snapshot().await.unwrap();
        assert!(snap.values().all(serde_json::Value::is_null));
        plan.restore(&snap).await.unwrap();
        plan.reset().await.unwrap();
        let mut invalid = snap;
        if let Some(first) = invalid.values_mut().next() {
            *first = serde_json::json!(1);
        }
        assert!(plan.restore(&invalid).await.is_err());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn native_array_plan_is_stateless_and_forks_for_concurrent_runs() {
        use crate::{
            Batch, BatchKind, BatchMetadata, BatchOperatorFactory, ExecutionOptions,
            ExternalOperatorSpec, JsonMap, PipelineBuilder, Port, UdfRegistry,
            array::{NativeArray, NativeArrayFactory},
        };

        let options: JsonMap = serde_json::from_value(serde_json::json!({
            "ir_version": 2,
            "inputs": [{"name": "x", "dtype": "float64", "shape": [null]}],
            "nodes": [
                {"id": "n0", "op": "input", "name": "x"},
                {"id": "n1", "op": "binary", "function": "multiply", "left": "n0", "right": "n0"}
            ],
            "outputs": [{"name": "output", "node": "n1", "dtype": "float64", "shape": [null]}]
        }))
        .unwrap();
        let spec = ExternalOperatorSpec::new("native", "array_expr", "1", options).unwrap();
        let op = NativeArrayFactory::default()
            .create(
                &spec,
                vec![Port::new("x", BatchKind::Array, true, None).unwrap()],
                vec![Port::new("output", BatchKind::Array, true, None).unwrap()],
            )
            .unwrap();
        let plan = PipelineBuilder::new("stateless-native-array")
            .unwrap()
            .add_node("sq", op)
            .unwrap()
            .compile_batch(&UdfRegistry::new().snapshot())
            .unwrap();
        assert!(!plan.core.has_operator_state);
        let in_key = plan.single_external_input().unwrap().to_owned();
        let input = Batch::external(
            Arc::new(NativeArray::from_f64(vec![2.0, -3.0, 4.0], vec![3], None).unwrap()),
            BatchMetadata::default(),
        )
        .unwrap();
        let mut handles = Vec::new();
        for _ in 0..4 {
            let forked = plan
                .fork_stateless()
                .expect("native array plan must fork as stateless");
            let map = BTreeMap::from([(in_key.clone(), input.clone())]);
            handles.push(tokio::spawn(async move {
                forked
                    .execute(map, ExecutionOptions::default())
                    .await
                    .unwrap()
            }));
        }
        for handle in handles {
            let res = handle.await.unwrap();
            let out = res
                .outputs
                .values()
                .next()
                .unwrap()
                .external_payload()
                .unwrap()
                .as_any()
                .downcast_ref::<NativeArray>()
                .unwrap();
            assert_eq!(
                out.as_arrow()
                    .as_any()
                    .downcast_ref::<datafusion::arrow::array::Float64Array>()
                    .unwrap()
                    .values()
                    .as_ref(),
                &[4.0, 9.0, 16.0]
            );
        }
    }
}
