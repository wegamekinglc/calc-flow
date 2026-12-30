use std::{collections::BTreeMap, ops::ControlFlow, sync::Arc, time::Duration};

use datafusion::{
    arrow::{
        array::RecordBatch,
        datatypes::{Schema, SchemaRef},
    },
    catalog::TableProvider,
    common::DataFusionError,
    dataframe::DataFrame,
    datasource::MemTable,
    execution::{
        context::SessionContext, memory_pool::GreedyMemoryPool, runtime_env::RuntimeEnvBuilder,
    },
    logical_expr::LogicalPlan,
    physical_plan::{SendableRecordBatchStream, stream::RecordBatchStreamAdapter},
    prelude::SessionConfig,
    sql::sqlparser::ast::{Query, TableFactor, Visit, Visitor},
};
use futures::{FutureExt, StreamExt};
use sha2::{Digest, Sha256};

use super::{
    OperatorSpec, ProjectBindingSecretResolver, ProjectSinkBinding, ProjectSourceBinding,
    ProjectSpec, RuntimeSpec, field_from_spec,
};
use crate::{
    Batch, BatchExecutionPlan, BatchMetadata, CalcFlowError, ConnectorIdentity,
    ConnectorRegistrySnapshot, ExecutionOptions, FiniteSinkFactory, FiniteSourceFactory,
    FiniteWriteContext, FiniteWriteReceipt, Result, canonical_json,
    datafusion::datafusion_error,
    expression::{ValidatedQuery, parse_select_query, validate_no_volatile_functions},
    operator::expression_query,
};

#[derive(Debug)]
struct QueryStage {
    node: String,
    alias: String,
    query: ValidatedQuery,
    input_schema: Option<SchemaRef>,
    output_schema: Option<SchemaRef>,
    node_index: usize,
}

/// Compiled finite connector bindings for a batch project.
pub struct BatchConnectorPlan {
    fingerprint: String,
    stages: Vec<QueryStage>,
    source: ProjectSourceBinding,
    source_factory: Arc<dyn FiniteSourceFactory>,
    sink: Option<(ProjectSinkBinding, Arc<dyn FiniteSinkFactory>)>,
    registry: ConnectorRegistrySnapshot,
    source_schema: SchemaRef,
    output: String,
    collect_max_rows: usize,
    memory_limit_bytes: usize,
    timeout: Duration,
    batch_size: usize,
}

impl std::fmt::Debug for BatchConnectorPlan {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("BatchConnectorPlan")
            .field("fingerprint", &self.fingerprint)
            .field("output", &self.output)
            .finish_non_exhaustive()
    }
}

impl BatchConnectorPlan {
    pub(super) fn compile(
        project: &ProjectSpec,
        graph: &BatchExecutionPlan,
        registry: &ConnectorRegistrySnapshot,
    ) -> Result<Self> {
        let (source, options) = plan_source(project, graph)?;
        let (output, endpoint) = graph.external_outputs().first_key_value().unwrap();
        let input = graph
            .external_inputs()
            .get(&source.binding)
            .ok_or_else(|| invalid("sources[0].binding", "unknown input binding"))?;
        let stages = query_stages(project, graph, &input.node_id, &endpoint.node_id)?;
        let source_schema = binding_schema(source)?;
        let source_factory = source_factory(source, registry)?;
        let sink = sink_factory(project, registry)?;
        if let Some((_, target)) = &sink
            && target.requires_local_snapshot()
            && !source_factory.provides_local_snapshot()
        {
            return Err(CalcFlowError::Compile {
                message: format!(
                    "sinks[0] requires a local file snapshot, which source {} cannot provide",
                    source_factory.descriptor().identity
                ),
            });
        }
        let plan = Self {
            fingerprint: plan_fingerprint(project, graph)?,
            stages,
            source: source.clone(),
            source_factory,
            sink,
            registry: registry.clone(),
            source_schema,
            output: output.clone(),
            collect_max_rows: options.max_rows,
            memory_limit_bytes: options.memory_limit_mb * 1024 * 1024,
            timeout: Duration::from_secs(options.timeout_seconds),
            batch_size: project.graph.datafusion.batch_size,
        };
        plan.validate_schema().map(|()| plan)
    }

    fn validate_schema(&self) -> Result<()> {
        let empty = MemTable::try_new(Arc::clone(&self.source_schema), vec![vec![]])
            .map_err(|error| datafusion_error(None, error))?;
        // The only registered relation is an empty in-memory schema. Planning
        // the supported SELECT subset here performs no connector I/O.
        self.query(Arc::new(empty))
            .now_or_never()
            .ok_or_else(|| {
                invalid(
                    "graph.nodes",
                    "finite schema planning unexpectedly needed asynchronous work",
                )
            })?
            .map(|_| ())
    }

    /// Returns the physical output name.
    pub fn output(&self) -> &str {
        &self.output
    }

    /// Returns the canonical fingerprint of the graph and its bindings.
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    /// Collects the sole output within the project's row and memory budgets.
    ///
    /// # Errors
    /// Returns an error for a bound sink, failed scan, cancellation, or a result
    /// that exceeds the collect budget.
    pub async fn collect(&self, options: ExecutionOptions) -> Result<Batch> {
        if self.sink.is_some() {
            return Err(invalid("sinks", "this plan has a sink; use write"));
        }
        let expires = self.expires(&options);
        let (mut stream, _) = self.stream_until(options, expires).await?;
        let schema = stream.schema();
        let mut batches = self.collect_bounded(&mut stream).await?;
        if batches.is_empty() {
            batches.push(RecordBatch::new_empty(schema));
        }
        Batch::table(
            batches,
            BatchMetadata::new(&self.output, 0, BTreeMap::new())?,
        )
    }

    async fn collect_bounded(
        &self,
        stream: &mut SendableRecordBatchStream,
    ) -> Result<Vec<RecordBatch>> {
        let mut rows = 0usize;
        let mut bytes = 0usize;
        let mut batches = Vec::new();
        while let Some(batch) = stream.next().await {
            let batch = batch.map_err(|error| datafusion_error(None, error))?;
            rows = rows.saturating_add(batch.num_rows());
            bytes = bytes.saturating_add(batch.get_array_memory_size());
            if rows > self.collect_max_rows || bytes > self.memory_limit_bytes {
                return Err(invalid(
                    "output",
                    "collect limit exceeded; use a bound sink",
                ));
            }
            batches.push(batch);
        }
        Ok(batches)
    }

    /// Runs the plan and publishes the output using a caller-supplied operation ID.
    ///
    /// # Errors
    /// Returns an error for invalid identity, a missing sink, scan or publication
    /// failure, or cancellation.
    pub async fn write(
        &self,
        operation_id: &str,
        options: ExecutionOptions,
    ) -> Result<FiniteWriteReceipt> {
        validate_operation_id(operation_id)?;
        let (binding, factory) = self
            .sink
            .as_ref()
            .ok_or_else(|| invalid("sinks", "write requires a bound sink"))?;
        let cancellation = options.cancellation.clone();
        let expires = self.expires(&options);
        let (stream, snapshot) = self.stream_until(options, expires).await?;
        let secrets = ProjectBindingSecretResolver::new(
            binding.secrets.clone(),
            self.registry.registered_secret_resolver(),
        );
        factory
            .write(
                binding,
                &secrets,
                stream,
                &FiniteWriteContext {
                    operation_id,
                    plan_fingerprint: &self.fingerprint,
                    source: &self.source,
                    source_snapshot: snapshot.as_deref(),
                    cancellation: &cancellation,
                    deadline: Some(expires),
                },
            )
            .await
    }

    /// Verifies a published result by operation ID without opening the source.
    ///
    /// # Errors
    /// Returns an error when the sink cannot verify a matching publication.
    pub async fn verify(&self, operation_id: &str) -> Result<FiniteWriteReceipt> {
        validate_operation_id(operation_id)?;
        let (binding, factory) = self
            .sink
            .as_ref()
            .ok_or_else(|| invalid("sinks", "verification requires a bound sink"))?;
        let secrets = ProjectBindingSecretResolver::new(
            binding.secrets.clone(),
            self.registry.registered_secret_resolver(),
        );
        factory
            .verify(binding, &secrets, operation_id, &self.fingerprint)
            .await
    }

    fn expires(&self, options: &ExecutionOptions) -> tokio::time::Instant {
        let timeout = options.deadline.map_or(self.timeout, |deadline| {
            (deadline - chrono::Utc::now())
                .to_std()
                .unwrap_or_default()
                .min(self.timeout)
        });
        tokio::time::Instant::now() + timeout
    }

    async fn stream_until(
        &self,
        options: ExecutionOptions,
        expires: tokio::time::Instant,
    ) -> Result<(SendableRecordBatchStream, Option<String>)> {
        let cancellation = options.cancellation;
        let prepare = async {
            let secrets = ProjectBindingSecretResolver::new(
                self.source.secrets.clone(),
                self.registry.registered_secret_resolver(),
            );
            let opened = self.source_factory.open(&self.source, &secrets).await?;
            let provider = opened.provider;
            if provider.schema().as_ref() != self.source_schema.as_ref() {
                return Err(invalid(
                    "sources[0].schema",
                    "opened source schema differs from the declared schema",
                ));
            }
            let stream = self
                .query(provider)
                .await?
                .execute_stream()
                .await
                .map_err(|error| datafusion_error(None, error))?;
            Ok::<_, CalcFlowError>((stream, opened.snapshot))
        };
        let (stream, snapshot) = tokio::select! {
            biased;
            () = cancellation.cancelled() => return Err(CalcFlowError::Cancelled { run_id: self.fingerprint.clone() }),
            () = tokio::time::sleep_until(expires) => return Err(invalid("runtime.options.timeout_seconds", "finite execution deadline expired")),
            result = prepare => result?,
        };
        let schema = stream.schema();
        let guarded = futures::stream::unfold(Some(stream), move |state| {
            let cancellation = cancellation.clone();
            async move {
                let mut stream = state?;
                tokio::select! {
                    biased;
                    () = cancellation.cancelled() => Some((Err(DataFusionError::Execution("finite execution cancelled".into())), None)),
                    () = tokio::time::sleep_until(expires) => Some((Err(DataFusionError::Execution("finite execution deadline expired".into())), None)),
                    item = stream.next() => item.map(|item| (item, Some(stream))),
                }
            }
        });
        Ok((
            Box::pin(RecordBatchStreamAdapter::new(schema, guarded)),
            snapshot,
        ))
    }

    async fn query(&self, mut provider: Arc<dyn TableProvider>) -> Result<DataFrame> {
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(GreedyMemoryPool::new(self.memory_limit_bytes)))
            .build_arc()
            .map_err(|error| datafusion_error(None, error))?;
        let target_partitions = std::env::var("TOKIO_WORKER_THREADS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|&count| count >= 1)
            .unwrap_or_else(|| {
                std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
            })
            .clamp(1, 8);
        let session = SessionContext::new_with_config_rt(
            SessionConfig::new()
                .with_target_partitions(target_partitions)
                .with_round_robin_repartition(false)
                .with_batch_size(self.batch_size),
            runtime,
        );
        for (index, stage) in self.stages.iter().enumerate() {
            let table = datafusion::common::TableReference::bare(stage.alias.clone());
            let frame = stage.plan(&session, &table, provider).await?;
            if index + 1 == self.stages.len() {
                return Ok(frame);
            }
            session
                .deregister_table(table)
                .map_err(|error| datafusion_error(Some(&stage.node), error))?;
            provider = frame.into_view();
        }
        Err(invalid(
            "graph.nodes",
            "finite execution requires a projection or filter",
        ))
    }
}

impl QueryStage {
    async fn plan(
        &self,
        session: &SessionContext,
        table: &datafusion::common::TableReference,
        provider: Arc<dyn TableProvider>,
    ) -> Result<DataFrame> {
        self.check_schema(
            self.input_schema.as_deref(),
            provider.schema().as_ref(),
            "input_ports",
        )?;
        session
            .register_table(table.clone(), provider)
            .map_err(|error| datafusion_error(Some(&self.node), error))?;
        let state = session.state();
        validate_no_volatile_functions(&self.node, self.query.text(), &state)?;
        let logical = state
            .statement_to_plan(self.query.statement())
            .await
            .map_err(|error| datafusion_error(Some(&self.node), error))?;
        validate_row_local(&logical, &self.node, table)?;
        let frame = session
            .execute_logical_plan(logical)
            .await
            .map_err(|error| datafusion_error(Some(&self.node), error))?;
        self.check_schema(
            self.output_schema.as_deref(),
            frame.schema().as_arrow(),
            "output_ports",
        )?;
        Ok(frame)
    }

    fn check_schema(
        &self,
        expected: Option<&Schema>,
        actual: &Schema,
        direction: &str,
    ) -> Result<()> {
        if expected.is_some_and(|expected| expected != actual) {
            return Err(invalid(
                &format!("graph.nodes[{}].{direction}[0].schema", self.node_index),
                "finite query schema differs from the declared port schema",
            ));
        }
        Ok(())
    }
}

fn plan_fingerprint(project: &ProjectSpec, graph: &BatchExecutionPlan) -> Result<String> {
    let value = serde_json::json!({
        "graph": graph.fingerprint(),
        "sources": project.sources,
        "sinks": project.sinks,
        "runtime": project.runtime,
    });
    Ok(hex::encode(Sha256::digest(
        canonical_json(&value)?.as_bytes(),
    )))
}

fn plan_source<'a>(
    project: &'a ProjectSpec,
    graph: &BatchExecutionPlan,
) -> Result<(&'a ProjectSourceBinding, &'a super::RunOptions)> {
    let (Some(source), 1, 1, RuntimeSpec::Batch(options)) = (
        project.sources.first(),
        project.sources.len(),
        graph.external_outputs().len(),
        &project.runtime,
    ) else {
        return Err(invalid(
            "sources",
            "finite execution needs one source and one output",
        ));
    };
    if graph.external_inputs().len() != 1
        || !project.data_sources.is_empty()
        || !project.static_inputs.is_empty()
    {
        return Err(invalid(
            "sources",
            "finite execution needs one connector input",
        ));
    }
    Ok((source, options))
}

fn binding_schema(source: &ProjectSourceBinding) -> Result<SchemaRef> {
    Ok(Arc::new(Schema::new(
        source
            .schema
            .iter()
            .map(field_from_spec)
            .collect::<Result<Vec<_>>>()?,
    )))
}

fn source_factory(
    source: &ProjectSourceBinding,
    registry: &ConnectorRegistrySnapshot,
) -> Result<Arc<dyn FiniteSourceFactory>> {
    registry.resolve_finite_source(&ConnectorIdentity::new(
        &source.connector.provider,
        &source.connector.name,
        &source.connector.version,
    )?)
}

fn sink_factory(
    project: &ProjectSpec,
    registry: &ConnectorRegistrySnapshot,
) -> Result<Option<(ProjectSinkBinding, Arc<dyn FiniteSinkFactory>)>> {
    project
        .sinks
        .first()
        .map(|binding| -> Result<_> {
            let identity = ConnectorIdentity::new(
                &binding.connector.provider,
                &binding.connector.name,
                &binding.connector.version,
            )?;
            Ok((binding.clone(), registry.resolve_finite_sink(&identity)?))
        })
        .transpose()
}

fn stage_query<'a>(operator: &'a OperatorSpec, field: &str) -> Result<(&'a str, ValidatedQuery)> {
    let (alias, query) = match operator {
        OperatorSpec::Expression {
            expression,
            select,
            filter,
            udfs,
        } if udfs.is_empty() => (
            "input",
            expression_query(
                (!expression.trim().is_empty()).then_some(expression.as_str()),
                select,
                filter.as_deref(),
            )?,
        ),
        OperatorSpec::Sql {
            query,
            aliases,
            udfs,
            ..
        } if aliases.len() == 1 && udfs.is_empty() => {
            (aliases[0].as_str(), parse_select_query(query)?)
        }
        _ => {
            return Err(invalid(
                field,
                "finite connector execution supports only row-local expression and SQL nodes",
            ));
        }
    };
    validate_single_select(&query, field).map(|()| (alias, query))
}

fn validate_single_select(query: &ValidatedQuery, field: &str) -> Result<()> {
    if query.sql_statement().is_none_or(|statement| {
        statement
            .visit(&mut FiniteSelect { saw_query: false })
            .is_break()
    }) {
        return Err(invalid(
            field,
            "finite connector execution requires a single SELECT over its input",
        ));
    }
    Ok(())
}

fn query_stages(
    project: &ProjectSpec,
    graph: &BatchExecutionPlan,
    first: &str,
    last: &str,
) -> Result<Vec<QueryStage>> {
    let mut current = first;
    let mut stages = Vec::with_capacity(project.graph.nodes.len());
    loop {
        let (index, node) = project
            .graph
            .nodes
            .iter()
            .enumerate()
            .find(|(_, node)| node.id == current)
            .ok_or_else(|| invalid("graph.nodes", "unrecognized node in finite execution"))?;
        let field = format!("graph.nodes[{index}].operator");
        let (alias, query) = stage_query(&node.operator, &field)?;
        let compiled = graph
            .nodes()
            .iter()
            .find(|item| item.node_id == current)
            .ok_or_else(|| invalid(&field, "compiled node is missing"))?;
        stages.push(QueryStage {
            node: current.into(),
            alias: alias.into(),
            query,
            input_schema: compiled
                .input_ports
                .first()
                .and_then(crate::Port::schema)
                .cloned(),
            output_schema: compiled
                .output_ports
                .first()
                .and_then(crate::Port::schema)
                .cloned(),
            node_index: index,
        });
        if current == last && stages.len() == project.graph.nodes.len() {
            return Ok(stages);
        }
        let mut next = project
            .graph
            .edges
            .iter()
            .filter(|edge| edge.source_node == current);
        current = next
            .next()
            .filter(|_| next.next().is_none())
            .map(|edge| edge.target_node.as_str())
            .ok_or_else(|| {
                invalid(
                    "graph.edges",
                    "finite execution supports one unbranched path",
                )
            })?;
    }
}

struct FiniteSelect {
    saw_query: bool,
}

impl Visitor for FiniteSelect {
    type Break = ();

    fn pre_visit_query(&mut self, _query: &Query) -> ControlFlow<()> {
        if std::mem::replace(&mut self.saw_query, true) {
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    }

    fn pre_visit_table_factor(&mut self, factor: &TableFactor) -> ControlFlow<()> {
        match factor {
            TableFactor::Table { args: None, .. } => ControlFlow::Continue(()),
            _ => ControlFlow::Break(()),
        }
    }
}

fn validate_row_local(
    plan: &LogicalPlan,
    node: &str,
    table: &datafusion::common::TableReference,
) -> Result<()> {
    match plan {
        LogicalPlan::TableScan(scan) if &scan.table_name == table => return Ok(()),
        LogicalPlan::Projection(_) | LogicalPlan::Filter(_) | LogicalPlan::SubqueryAlias(_) => {}
        _ => {
            return Err(invalid(
                node,
                "finite connector execution supports row-local projections and filters",
            ));
        }
    }
    if plan
        .expressions()
        .iter()
        .any(datafusion::prelude::Expr::is_volatile)
    {
        return Err(invalid(
            node,
            "finite connector execution requires non-volatile expressions",
        ));
    }
    for input in plan.inputs() {
        validate_row_local(input, node, table)?;
    }
    Ok(())
}

fn validate_operation_id(operation_id: &str) -> Result<()> {
    if operation_id.is_empty()
        || operation_id.len() > 128
        || operation_id.chars().any(char::is_control)
    {
        return Err(invalid(
            "operation_id",
            "expected 1 to 128 bytes without control characters",
        ));
    }
    Ok(())
}

fn invalid(field: &str, message: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: field.into(),
        message: message.into(),
    }
}
