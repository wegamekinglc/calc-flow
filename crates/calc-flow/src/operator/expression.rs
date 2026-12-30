use std::{collections::BTreeMap, fmt, sync::Arc};

use async_trait::async_trait;
use datafusion::arrow::datatypes::SchemaRef;
use serde_json::Value;

use crate::{
    Batch, CalcFlowError, DataFusionConfig, DataFusionRuntime, Epoch, EventTime, JsonMap,
    OperatorStateSnapshot, Port, Result, RunContext, UdfReference, UdfRegistrySnapshot,
    datafusion::{MAX_SQL_RESULT_BYTES, MAX_SQL_RESULT_ROWS, bounded_sql_batch_size},
    datafusion_template::{CompiledExpression, CompiledExpressionState},
    expression::{ValidatedQuery, parse_select_query, sql_projection},
};

use super::{
    BatchOperator, BatchOperatorContext, OperatorMetadata, StreamCollector, StreamOperator,
    StreamOperatorContext, StreamRuntimeState,
    sync_operator::{Emitter, PrepareContext, SyncContext, SyncStreamOperator},
    table_port, udf_configuration, validate_builtin_port, validate_operator_name,
    validate_required_input,
};

pub(crate) mod native_batch;
mod projection;

#[cfg(test)]
mod compiled_tests;

use native_batch::{NativeExprTemplate, ir::BoundNativeExpr};
use projection::{ColumnProjection, PreparedColumnProjection};

/// A `DataFusion` expression or projection operator.
///
/// Implements both [`BatchOperator`] and [`StreamOperator`] (API note A2.4):
/// one input batch produces zero or one output batch. The batch executor
/// drives it through the run-scoped `DataFusion` session (v2 invariant); the
/// stream task drives it through one lazy, operator-scoped session (plan
/// section 2.2).
pub struct ExpressionOperator {
    name: String,
    expression: Option<String>,
    select: Vec<String>,
    filter_expression: Option<String>,
    query: ValidatedQuery,
    column_projection: Option<ColumnProjection>,
    native_batch: Option<Arc<NativeExprTemplate>>,
    udfs: Vec<UdfReference>,
    input_ports: [Port; 1],
    output_ports: [Port; 1],
    ordered_input: bool,
    stream_state: StreamRuntimeState,
}

pub(crate) struct SyncExpressionOperator {
    inner: ExpressionOperator,
    projection: Option<PreparedColumnProjection>,
    compiled: Option<Arc<CompiledExpression>>,
    native: Option<Arc<BoundNativeExpr>>,
    state: Option<CompiledExpressionState>,
    input_endpoint: String,
}

pub(crate) enum PreparedExpression {
    Sync(SyncExpressionOperator),
    Async(ExpressionOperator),
}

impl SyncExpressionOperator {
    fn new(
        inner: ExpressionOperator,
        projection: Option<PreparedColumnProjection>,
        compiled: Option<Arc<CompiledExpression>>,
        native: Option<Arc<BoundNativeExpr>>,
    ) -> Self {
        let state = compiled.as_ref().map(|program| program.state());
        let input_endpoint = format!("{}.input", inner.name);
        Self {
            inner,
            projection,
            compiled,
            native,
            state,
            input_endpoint,
        }
    }

    #[cfg(test)]
    pub(crate) fn has_native_batch_for_test(&self) -> bool {
        self.native.is_some()
    }

    pub(crate) fn compiled_expression(&self) -> Option<&CompiledExpression> {
        self.compiled.as_deref()
    }

    pub(crate) const fn has_native_expression(&self) -> bool {
        self.native.is_some()
    }

    pub(crate) async fn try_execute_native_parallel(
        &self,
        batch: &Batch,
        job: &crate::StreamJobContext,
    ) -> Result<Option<Batch>> {
        let Some(native) = &self.native else {
            return Ok(None);
        };
        let Some(owner) = job.morsel_owner() else {
            return Ok(None);
        };
        let rt_workers =
            tokio::runtime::Handle::try_current().map_or(1, |h| h.metrics().num_workers());
        let workers = owner.parallelism(rt_workers).min(rt_workers);
        if workers < 2 {
            return Ok(None);
        }
        self.inner.input_ports[0].validate_fast(batch, &self.input_endpoint)?;
        native.try_execute_parallel_async(batch, workers).await
    }

    pub(crate) fn has_exact_computed_schema(&self) -> bool {
        self.compiled
            .as_ref()
            .is_some_and(|program| Some(program.schema()) == self.inner.output_ports[0].schema())
            || (self.native.is_some() && self.inner.output_ports[0].schema().is_some())
    }

    pub(crate) fn stream_runtime_initialized(&self) -> bool {
        self.inner.stream_runtime_initialized()
    }

    #[inline]
    fn evaluate_compiled_batch(
        &mut self,
        batch: &Batch,
        context: &SyncContext<'_>,
        missing_msg: &str,
    ) -> Result<Batch> {
        let Some(compiled) = &self.compiled else {
            return Err(CalcFlowError::Internal {
                message: missing_msg.into(),
            });
        };
        compiled.evaluate_sync(
            self.state.as_mut().expect("compiled expression state"),
            batch,
            context.operator_id(),
            context,
        )
    }

    fn evaluate_batch(
        &mut self,
        batch: &Batch,
        context: &SyncContext<'_>,
        out: &mut Emitter,
    ) -> Result<Batch> {
        if let Some(projection) = &self.projection {
            self.inner.input_ports[0].validate_fast(batch, &self.input_endpoint)?;
            let shell = (!projection.shares_input_schema(batch))
                .then(|| out.take_table_shell())
                .flatten();
            return projection.apply(batch, context.operator_id(), shell);
        }
        if let Some(native) = &self.native {
            self.inner.input_ports[0].validate_fast(batch, &self.input_endpoint)?;
            if let Some(output) = native.try_execute_sync(batch)? {
                return Ok(output);
            }
            return self.evaluate_compiled_batch(
                batch,
                context,
                "prepared sync expression has no fallback program",
            );
        }
        self.evaluate_compiled_batch(batch, context, "prepared sync expression has no program")
    }
}

impl Clone for ExpressionOperator {
    /// A clone carries the declaration but not the built runtime; the lazy
    /// operator-scoped session is rebuilt on first use.
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            expression: self.expression.clone(),
            select: self.select.clone(),
            filter_expression: self.filter_expression.clone(),
            query: self.query.clone(),
            column_projection: self.column_projection.clone(),
            native_batch: self.native_batch.clone(),
            udfs: self.udfs.clone(),
            input_ports: self.input_ports.clone(),
            output_ports: self.output_ports.clone(),
            ordered_input: self.ordered_input,
            stream_state: self.stream_state.clone(),
        }
    }
}

impl fmt::Debug for ExpressionOperator {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ExpressionOperator")
            .field("name", &self.name)
            .field("expression", &self.expression)
            .field("select", &self.select)
            .field("filter_expression", &self.filter_expression)
            .field("query", &self.query.text())
            .field("udfs", &self.udfs)
            .field("input_ports", &self.input_ports)
            .field("output_ports", &self.output_ports)
            .finish_non_exhaustive()
    }
}

impl ExpressionOperator {
    pub(crate) fn preserve_input_order(&mut self) {
        self.ordered_input = true;
    }

    /// Creates a `DataFusion` expression or projection operator.
    ///
    /// A non-empty `expression` and a non-empty `select` list are the two
    /// calculation modes. Exactly one must be supplied.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] when the name is empty,
    /// exactly one calculation mode is not supplied, a projection is empty,
    /// or the generated read-only query is malformed.
    pub fn new(
        name: &str,
        expression: &str,
        select: Vec<String>,
        filter_expression: Option<String>,
        udfs: Vec<UdfReference>,
    ) -> Result<Self> {
        validate_operator_name(name)?;
        let has_expression = !expression.trim().is_empty();
        let has_select = !select.is_empty();
        if has_expression == has_select {
            return Err(CalcFlowError::InvalidArgument {
                field: "operator.calculation".into(),
                message: "provide exactly one expression or non-empty select list".into(),
            });
        }
        if select.iter().any(|projection| projection.trim().is_empty()) {
            return Err(CalcFlowError::InvalidArgument {
                field: "operator.select".into(),
                message: "projection expressions must not be empty".into(),
            });
        }
        let expression = has_expression.then(|| expression.into());
        let query = expression_query(expression.as_deref(), &select, filter_expression.as_deref())?;
        let column_projection = (expression.is_none() && filter_expression.is_none())
            .then(|| ColumnProjection::from_query(&query))
            .flatten();
        let native_batch = (column_projection.is_none() && udfs.is_empty())
            .then(|| NativeExprTemplate::from_query(&query).map(Arc::new))
            .flatten();
        Ok(Self {
            name: name.into(),
            expression,
            select,
            filter_expression,
            query,
            column_projection,
            native_batch,
            udfs,
            input_ports: [table_port("input")?],
            output_ports: [table_port("output")?],
            ordered_input: false,
            stream_state: StreamRuntimeState::new(),
        })
    }

    /// Returns this operator with exact configuration-defined table ports.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] unless the ports are the
    /// built-in `input` and `output` table boundaries.
    pub fn with_ports(mut self, input: Port, output: Port) -> Result<Self> {
        validate_builtin_port(&input, "input", "operator.input_ports")?;
        validate_required_input(&input, "operator.input_ports")?;
        validate_builtin_port(&output, "output", "operator.output_ports")?;
        self.input_ports = [input];
        self.output_ports = [output];
        Ok(self)
    }

    /// The normalized read-only query executed by this operator.
    pub(crate) fn query_text(&self) -> &str {
        self.query.text()
    }

    pub(crate) fn validated_query(&self) -> &ValidatedQuery {
        &self.query
    }

    pub(crate) fn is_simple_projection(&self) -> bool {
        self.query.is_simple_projection()
    }

    pub(crate) fn is_exact_column_projection(
        &self,
        input: &SchemaRef,
        output: Option<&SchemaRef>,
    ) -> bool {
        !self.has_stream_udfs()
            && self.input_ports[0].schema() == Some(input)
            && self.output_ports[0].schema() == output
            && self
                .column_projection
                .as_ref()
                .and_then(|projection| projection.schema(input))
                .is_some_and(|(_, schema)| output.is_none_or(|output| schema == *output))
    }

    pub(crate) fn stream_projection_columns(&self) -> Option<Vec<usize>> {
        let input = self.input_ports[0].schema()?;
        if !self.is_exact_column_projection(input, self.output_ports[0].schema()) {
            return None;
        }
        self.column_projection
            .as_ref()?
            .schema(input)
            .map(|(indices, _)| indices)
    }

    pub(crate) fn stream_required_columns(&self) -> Option<Vec<usize>> {
        if let Some(columns) = self.stream_projection_columns() {
            return Some(columns);
        }
        if self.has_stream_udfs() {
            return None;
        }
        projection::required_columns(&self.query, self.input_ports[0].schema()?)
    }

    pub(crate) fn source_replay_projection(&self) -> Option<Self> {
        let input = self.input_ports[0].schema()?;
        if !self.is_exact_column_projection(input, self.output_ports[0].schema()) {
            return None;
        }
        let (_, schema) = self.column_projection.as_ref()?.schema(input)?;
        let output = Port::with_schema_ref(
            "output",
            crate::BatchKind::Table,
            self.output_ports[0].required(),
            Some(schema),
        )
        .ok()?;
        self.clone()
            .with_ports(self.input_ports[0].clone(), output)
            .ok()
    }

    pub(crate) fn project_replay_batch(&self, batch: &Batch) -> Result<Batch> {
        self.input_ports[0].validate(batch, &format!("{}.replay.input", self.name))?;
        self.column_projection
            .as_ref()
            .map(|projection| projection.apply(batch, &self.name))
            .transpose()?
            .flatten()
            .ok_or_else(|| CalcFlowError::CheckpointMismatch {
                message: format!("{}: source replay projection differs", self.name),
            })
    }

    pub(crate) fn matches_stream_product(
        &self,
        sequences: &[(&str, &str)],
        left: &str,
        right: &str,
    ) -> bool {
        projection::matches_product(&self.query, sequences, left, right)
    }

    pub(crate) fn replace_with_identity_projection(&mut self, schema: SchemaRef) -> Result<()> {
        let select = schema
            .fields()
            .iter()
            .map(|field| format!("\"{}\"", field.name().replace('"', "\"\"")))
            .collect();
        let mut replacement = Self::new(&self.name, "", select, None, Vec::new())?;
        if self.ordered_input {
            replacement.preserve_input_order();
        }
        *self = replacement.with_ports(
            Port::with_schema_ref(
                "input",
                crate::BatchKind::Table,
                true,
                Some(Arc::clone(&schema)),
            )?,
            Port::with_schema_ref("output", crate::BatchKind::Table, true, Some(schema))?,
        )?;
        Ok(())
    }

    pub(crate) fn set_projected_stream_input(&mut self, schema: SchemaRef) -> Result<()> {
        self.input_ports[0] =
            Port::with_schema_ref("input", crate::BatchKind::Table, true, Some(schema))?;
        Ok(())
    }

    /// Plans the exact stream output schema without processing any rows.
    ///
    /// This internal adapter seam is for expressions without selected UDFs.
    /// It preserves the stream column-projection path and otherwise reads the
    /// optimized `DataFusion` physical schema using the default configuration.
    ///
    /// # Errors
    ///
    /// Returns an error when the schema cannot resolve this expression.
    #[doc(hidden)]
    pub async fn infer_stream_schema(&self, input: SchemaRef) -> Result<SchemaRef> {
        if let Some(projection) = &self.column_projection
            && let Some((_, schema)) = projection.schema(&input)
        {
            return Ok(schema);
        }
        DataFusionRuntime::new(DataFusionConfig::default())?
            .infer_input_query_schema(self.query.text(), input, &self.name)
            .await
    }

    /// Attaches the plan's `DataFusion` resources for the stream path.
    pub(crate) fn set_stream_resources(
        &mut self,
        config: DataFusionConfig,
        udfs: UdfRegistrySnapshot,
        selected_udfs: Vec<UdfReference>,
    ) {
        let config = if self.ordered_input {
            crate::pipeline::order::serial_config(config)
        } else {
            config
        };
        self.stream_state.set_resources(config, udfs, selected_udfs);
    }

    pub(crate) const fn stream_runtime_initialized(&self) -> bool {
        self.stream_state.is_initialized()
    }

    async fn prepare_non_projection_sync(
        mut self,
        input: SchemaRef,
        context: &PrepareContext<'_>,
    ) -> Result<PreparedExpression> {
        let compiled = self
            .stream_state
            .runtime()?
            .compile_stream_expression(&self.query, Arc::clone(&input), &self.name)
            .await?;
        if let Some(compiled) = compiled {
            let expected = self.output_ports[0]
                .schema()
                .or_else(|| Some(compiled.schema()));
            let native = self
                .native_batch
                .as_deref()
                .and_then(|tpl| tpl.try_bind_sync(&input, expected))
                .map(Arc::new);
            return prepare_sync_expression(self, None, Some(compiled), native, context).await;
        }
        if let Some(expected) = self.output_ports[0].schema()
            && let Some(native) = self
                .native_batch
                .as_deref()
                .and_then(|tpl| tpl.try_bind_sync(&input, Some(expected)))
                .map(Arc::new)
        {
            return prepare_sync_expression(self, None, None, Some(native), context).await;
        }
        Ok(PreparedExpression::Async(self))
    }

    /// Compiles the stream program once, retaining the async operator when the
    /// physical plan is not a supported row-local expression.
    pub(crate) async fn prepare_sync(
        self,
        context: &PrepareContext<'_>,
    ) -> Result<PreparedExpression> {
        context.check_cancelled()?;
        if self.has_stream_udfs() {
            return Ok(PreparedExpression::Async(self));
        }
        let input = self.input_ports[0].schema().cloned();
        if let Some(projection) = self.prepared_column_projection(input.as_ref()) {
            return prepare_sync_expression(self, Some(projection), None, None, context).await;
        }
        let Some(input) = input else {
            return Ok(PreparedExpression::Async(self));
        };
        Box::pin(self.prepare_non_projection_sync(input, context)).await
    }

    pub(crate) fn is_pure_column_projection(&self) -> bool {
        self.input_ports[0].schema().is_some_and(|input| {
            self.is_exact_column_projection(input, self.output_ports[0].schema())
        })
    }

    /// True when finite batch evaluation never registers tables in the shared
    /// `DataFusion` `SessionContext`, making concurrent DAG wave execution safe.
    pub(crate) fn is_sessionless_batch(&self) -> bool {
        self.udfs.is_empty() && (self.native_batch.is_some() || self.is_pure_column_projection())
    }

    pub(crate) fn batch_fusion_stage(&self) -> Option<native_batch::chain::ChainStageSpec> {
        if !self.udfs.is_empty() {
            return None;
        }
        let stage = if let Some(proj) = &self.column_projection {
            native_batch::chain::ChainStageTemplate::Projection(proj.clone())
        } else if let Some(tpl) = &self.native_batch {
            native_batch::chain::ChainStageTemplate::Native(Arc::clone(tpl))
        } else {
            return None;
        };
        Some(native_batch::chain::ChainStageSpec {
            stage,
            input_schema: self.input_ports[0].schema().cloned(),
            output_schema: self.output_ports[0].schema().cloned(),
        })
    }

    pub(crate) fn can_prepare_computed_chain_stage(&self) -> bool {
        self.column_projection.is_none()
            && !self.has_stream_udfs()
            && self.input_ports[0].schema().is_some()
            && self.output_ports[0].schema().is_some()
    }

    fn prepared_column_projection(
        &self,
        input: Option<&SchemaRef>,
    ) -> Option<PreparedColumnProjection> {
        let input = input?;
        if !self.is_exact_column_projection(input, self.output_ports[0].schema()) {
            return None;
        }
        self.column_projection.as_ref().and_then(|projection| {
            PreparedColumnProjection::new(projection, input, self.output_ports[0].schema())
        })
    }

    fn has_stream_udfs(&self) -> bool {
        !self.udfs.is_empty()
            || self
                .stream_state
                .resources
                .as_ref()
                .is_some_and(|(_, _, selected)| !selected.is_empty())
    }

    /// Executes input already validated by the batch plan.
    pub(crate) async fn process_validated_table(
        &self,
        inputs: &BTreeMap<String, Batch>,
        run: &RunContext,
        datafusion: &DataFusionRuntime,
    ) -> Result<BTreeMap<String, Batch>> {
        run.check_cancelled()?;
        let input = required_input(inputs, "input", self.name(), run.node_id())?;
        if let Some(projection) = self.prepared_column_projection(self.input_ports[0].schema()) {
            let output = projection.apply(input, run.node_id().unwrap_or(&self.name), None)?;
            // DataFusion can coalesce record batches and change the visible
            // byte count. Keep its collection path when the projection is at risk.
            let within_limit = output.table_payload()?.batches().iter().try_fold(
                (0, 0),
                |(rows, bytes), record| {
                    bounded_sql_batch_size(
                        rows,
                        bytes,
                        record,
                        MAX_SQL_RESULT_ROWS,
                        MAX_SQL_RESULT_BYTES,
                    )
                },
            );
            if within_limit.is_ok() {
                run.check_cancelled()?;
                return Ok(BTreeMap::from([(
                    "output".into(),
                    output.with_source_cursor(None),
                )]));
            }
        }
        if self.udfs.is_empty()
            && let Some(native) = &self.native_batch
        {
            let started = std::time::Instant::now();
            let workers = datafusion.native_expression_workers(input);
            if let Some((output, lanes)) = native
                .try_execute_async(input, self.output_ports[0].schema(), workers)
                .await?
            {
                let elapsed_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                datafusion.record_native_expression_metric(
                    run.node_id(),
                    input,
                    output.num_rows(),
                    elapsed_ns,
                    lanes,
                );
                run.check_cancelled()?;
                return Ok(BTreeMap::from([("output".into(), output)]));
            }
        }
        let tables = BTreeMap::from([("input".into(), input.clone())]);
        let output = if self.ordered_input {
            datafusion
                .sql_ordered(&self.query, &tables, run.node_id())
                .await?
        } else {
            datafusion
                .sql_validated(&self.query, &tables, run.node_id())
                .await?
        };
        run.check_cancelled()?;
        Ok(BTreeMap::from([("output".into(), output)]))
    }

    async fn process_standalone(&mut self, batch: Batch) -> Result<Batch> {
        if let Some(projected) = self.project_columns(&batch)? {
            return Ok(projected);
        }
        let tables = BTreeMap::from([("input".into(), batch)]);
        let runtime = self.stream_state.runtime()?;
        runtime
            .sql_validated(&self.query, &tables, Some(&self.name))
            .await
    }

    fn project_columns(&self, batch: &Batch) -> Result<Option<Batch>> {
        self.input_ports[0].validate(batch, &format!("{}.input", self.name))?;
        if let Some(projection) = &self.column_projection
            && let Some(projected) = projection.apply(batch, &self.name)?
        {
            return Ok(Some(projected));
        }
        Ok(None)
    }

    async fn process_stream(
        &mut self,
        batch: Batch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<Batch> {
        if !self.udfs.is_empty() {
            return self.process_standalone(batch).await;
        }
        if let Some(projected) = self.project_columns(&batch)? {
            return Ok(projected);
        }
        let tables = BTreeMap::from([("input".into(), batch)]);
        let runtime = self.stream_state.runtime()?;
        runtime
            .stream_expression(&self.query, &tables, &self.name, context)
            .await
    }
}

impl OperatorMetadata for ExpressionOperator {
    fn name(&self) -> &str {
        &self.name
    }

    fn input_ports(&self) -> &[Port] {
        &self.input_ports
    }

    fn output_ports(&self) -> &[Port] {
        &self.output_ports
    }

    fn configuration(&self) -> JsonMap {
        BTreeMap::from([
            (
                "expression".into(),
                self.expression
                    .as_ref()
                    .map_or(Value::Null, |value| Value::String(value.clone())),
            ),
            (
                "filter_expression".into(),
                self.filter_expression
                    .as_ref()
                    .map_or(Value::Null, |value| Value::String(value.clone())),
            ),
            (
                "select".into(),
                Value::Array(self.select.iter().cloned().map(Value::String).collect()),
            ),
            (
                "udfs".into(),
                Value::Array(self.udfs.iter().map(udf_configuration).collect()),
            ),
        ])
    }

    fn udf_references(&self) -> Vec<UdfReference> {
        self.udfs.clone()
    }
}

async fn prepare_sync_expression(
    inner: ExpressionOperator,
    projection: Option<PreparedColumnProjection>,
    compiled: Option<Arc<CompiledExpression>>,
    native: Option<Arc<BoundNativeExpr>>,
    context: &PrepareContext<'_>,
) -> Result<PreparedExpression> {
    let mut operator = SyncExpressionOperator::new(inner, projection, compiled, native);
    operator.prepare(context).await?;
    Ok(PreparedExpression::Sync(operator))
}

impl OperatorMetadata for SyncExpressionOperator {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn input_ports(&self) -> &[Port] {
        self.inner.input_ports()
    }

    fn output_ports(&self) -> &[Port] {
        self.inner.output_ports()
    }

    fn configuration(&self) -> JsonMap {
        self.inner.configuration()
    }

    fn udf_references(&self) -> Vec<UdfReference> {
        self.inner.udf_references()
    }
}

#[async_trait]
impl SyncStreamOperator for SyncExpressionOperator {
    async fn prepare(&mut self, context: &PrepareContext<'_>) -> Result<()> {
        context.check_cancelled()
    }

    fn on_data(
        &mut self,
        ingress: usize,
        batch: Batch,
        context: &mut SyncContext<'_>,
        out: &mut Emitter,
    ) -> Result<()> {
        if ingress != 0 {
            return Err(CalcFlowError::Operator {
                node_id: self.inner.name.clone(),
                message: format!("unknown ingress index {ingress}; expected 0 (\"input\")"),
            });
        }
        context.check_cancelled()?;
        let produced = self.evaluate_batch(&batch, context, out)?;
        context.check_cancelled()?;
        out.emit(0, produced)
    }

    fn on_watermark(
        &mut self,
        _watermark: EventTime,
        _context: &mut SyncContext<'_>,
        _out: &mut Emitter,
    ) -> Result<()> {
        Ok(())
    }

    fn on_end(&mut self, _context: &mut SyncContext<'_>, _out: &mut Emitter) -> Result<()> {
        Ok(())
    }

    fn checkpoint(&mut self, epoch: Epoch) -> Result<OperatorStateSnapshot> {
        StreamOperator::checkpoint(&mut self.inner, epoch)
    }

    fn restore(&mut self, snapshot: &OperatorStateSnapshot) -> Result<()> {
        StreamOperator::restore(&mut self.inner, snapshot)
    }

    fn reset(&mut self) -> Result<()> {
        StreamOperator::reset(&mut self.inner)
    }
}

#[async_trait]
impl BatchOperator for ExpressionOperator {
    /// Standalone batch processing through the operator-scoped session. The
    /// batch executor instead drives this operator through the run-scoped
    /// session (v2 invariant), so this trait path is for direct use.
    async fn process(
        &mut self,
        inputs: &BTreeMap<String, Batch>,
        _context: &BatchOperatorContext<'_>,
    ) -> Result<BTreeMap<String, Batch>> {
        let input = required_input(inputs, "input", self.name(), None)?;
        let output = self.process_standalone(input.clone()).await?;
        Ok(BTreeMap::from([("output".into(), output)]))
    }
}

#[async_trait]
impl StreamOperator for ExpressionOperator {
    async fn process_data(
        &mut self,
        ingress: &str,
        batch: Batch,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        self.query.validate_stream_asof(&self.name)?;
        if ingress != "input" {
            return Err(CalcFlowError::Operator {
                node_id: self.name.clone(),
                message: format!("unknown ingress {ingress:?}; expected \"input\""),
            });
        }
        context.check_cancelled()?;
        let produced = self.process_stream(batch, context).await?;
        context.check_cancelled()?;
        output.emit("output", produced).await
    }

    async fn on_watermark(
        &mut self,
        _watermark: EventTime,
        _context: &StreamOperatorContext<'_>,
        _output: &mut dyn StreamCollector,
    ) -> Result<()> {
        Ok(())
    }

    async fn on_end(
        &mut self,
        _context: &StreamOperatorContext<'_>,
        _output: &mut dyn StreamCollector,
    ) -> Result<()> {
        Ok(())
    }
}

pub(crate) fn expression_query(
    expression: Option<&str>,
    select: &[String],
    filter_expression: Option<&str>,
) -> Result<ValidatedQuery> {
    let mut query = if let Some(expression) = expression {
        sql_projection(expression, "input")?
    } else {
        format!("SELECT {} FROM input", select.join(", "))
    };
    if let Some(filter) = filter_expression {
        query.push_str(" WHERE (");
        query.push_str(filter);
        query.push(')');
    }
    parse_select_query(&query)
}

pub(crate) fn required_input<'a>(
    inputs: &'a BTreeMap<String, Batch>,
    input: &str,
    operator: &str,
    node_id: Option<&str>,
) -> Result<&'a Batch> {
    inputs.get(input).ok_or_else(|| CalcFlowError::Operator {
        node_id: node_id.unwrap_or(operator).into(),
        message: format!("missing required input {input}"),
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::{
        array::{ArrayRef, Float64Array, StringArray},
        datatypes::{DataType, Field, Schema},
        record_batch::RecordBatch,
    };

    use super::*;
    use crate::BatchMetadata;

    pub(super) fn projection_input() -> Batch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("Price", DataType::Float64, true),
            Field::new("symbol", DataType::Utf8, false),
        ]));
        let record = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Float64Array::from(vec![Some(10.0), None])) as ArrayRef,
                Arc::new(StringArray::from(vec!["A", "B"])) as ArrayRef,
            ],
        )
        .unwrap();
        Batch::table(
            vec![record],
            BatchMetadata::new("quotes", 7, BTreeMap::new()).unwrap(),
        )
        .unwrap()
    }

    #[tokio::test]
    async fn exact_projection_preserves_shared_source_cursor() {
        let cursor = Arc::new(crate::Cursor::new("quotes", vec![1], JsonMap::new()).unwrap());
        let input = projection_input().with_source_cursor(Some(cursor.clone()));
        let mut operator = ExpressionOperator::new(
            "select",
            "",
            vec!["symbol AS ticker".into()],
            None,
            Vec::new(),
        )
        .unwrap();
        let projected = operator.process_standalone(input.clone()).await.unwrap();
        assert!(
            projected
                .source_cursor()
                .is_some_and(|actual| Arc::ptr_eq(&actual, &cursor))
        );
        assert_eq!(projected.num_rows(), input.num_rows());
        assert_eq!(projected.metadata(), input.metadata());
        assert!(Arc::ptr_eq(&input.source_cursor().unwrap(), &cursor));
    }

    #[test]
    fn replay_projection_keeps_exact_schema_buffers_and_empty_cursors() {
        let cursor = Arc::new(crate::Cursor::new("quotes", vec![7], JsonMap::new()).unwrap());
        let input = projection_input().with_source_cursor(Some(cursor.clone()));
        let schema = input.table_payload().unwrap().schema().clone();
        let operator = ExpressionOperator::new(
            "replay",
            "",
            vec!["symbol AS ticker".into(), r#""Price" AS last"#.into()],
            None,
            vec![],
        )
        .unwrap()
        .with_ports(
            Port::with_schema_ref("input", crate::BatchKind::Table, true, Some(schema.clone()))
                .unwrap(),
            table_port("output").unwrap(),
        )
        .unwrap();
        let replay = operator.source_replay_projection().unwrap();
        for input in [
            input.clone(),
            Batch::table(
                vec![RecordBatch::new_empty(schema.clone())],
                input.metadata().clone(),
            )
            .unwrap()
            .with_source_cursor(Some(cursor.clone())),
        ] {
            let output = replay.project_replay_batch(&input).unwrap();
            assert_eq!(output.num_rows(), input.num_rows());
            assert_eq!(output.metadata(), input.metadata());
            assert!(Arc::ptr_eq(&output.source_cursor().unwrap(), &cursor));
            let record = &output.table_payload().unwrap().batches()[0];
            let original = &input.table_payload().unwrap().batches()[0];
            assert_eq!(Some(record.schema_ref()), replay.output_ports()[0].schema());
            assert!(Arc::ptr_eq(record.column(0), original.column(1)));
            assert!(Arc::ptr_eq(record.column(1), original.column(0)));
            assert!(!replay.stream_runtime_initialized());
        }
        let wrong = Batch::table(
            vec![RecordBatch::new_empty(Arc::new(Schema::empty()))],
            input.metadata().clone(),
        )
        .unwrap();
        assert!(replay.project_replay_batch(&wrong).is_err());
    }

    #[test]
    fn replay_projection_rejects_unproven_declarations() {
        let schema = projection_input().table_payload().unwrap().schema().clone();
        let plain =
            ExpressionOperator::new("replay", "", vec!["symbol".into()], None, vec![]).unwrap();
        assert!(plain.source_replay_projection().is_none());
        let with_input = |operator: ExpressionOperator| {
            operator
                .with_ports(
                    Port::with_schema_ref(
                        "input",
                        crate::BatchKind::Table,
                        true,
                        Some(schema.clone()),
                    )
                    .unwrap(),
                    table_port("output").unwrap(),
                )
                .unwrap()
        };
        for (select, filter) in [
            (vec!["length(symbol) AS len".into()], None),
            (vec!["symbol".into()], Some("symbol = 'A'".into())),
            (vec!["missing".into()], None),
        ] {
            let operator =
                with_input(ExpressionOperator::new("replay", "", select, filter, vec![]).unwrap());
            assert!(operator.source_replay_projection().is_none());
        }
        let exact = with_input(plain);
        assert!(exact.source_replay_projection().is_some());
        let incompatible = exact
            .clone()
            .with_ports(
                exact.input_ports[0].clone(),
                Port::with_schema_ref("output", crate::BatchKind::Table, true, Some(schema))
                    .unwrap(),
            )
            .unwrap();
        assert!(incompatible.source_replay_projection().is_none());
        let udf =
            UdfReference::new("test", "custom", "1", crate::UdfKind::DataFusionScalar).unwrap();
        let mut declared = exact.clone();
        declared.udfs.push(udf.clone());
        assert!(declared.source_replay_projection().is_none());
        let mut selected = exact;
        selected.set_stream_resources(
            DataFusionConfig::default(),
            crate::UdfRegistry::new().snapshot(),
            vec![udf],
        );
        assert!(selected.source_replay_projection().is_none());
    }

    #[tokio::test]
    async fn infer_stream_schema_matches_optimized_computed_projection() {
        let input = projection_input();
        for (select, filter) in [
            (
                vec![r#"CASE WHEN "Price" IS NOT NULL THEN "Price" ELSE 0 END AS guarded"#.into()],
                None,
            ),
            (vec![r#"("Price" > 0) AND false AS flag"#.into()], None),
            (vec!["sqrt(length(symbol)) AS root".into()], None),
            (
                vec![r#"CASE WHEN "Price" IS NULL THEN 0 ELSE "Price" END AS guarded"#.into()],
                Some(r#""Price" IS NOT NULL"#.into()),
            ),
        ] {
            let mut operator =
                ExpressionOperator::new("inferred", "", select, filter, vec![]).unwrap();
            let inferred = operator
                .infer_stream_schema(Arc::clone(input.table_payload().unwrap().schema()))
                .await
                .unwrap();
            assert!(!operator.stream_runtime_initialized());
            let output = operator.process_standalone(input.clone()).await.unwrap();
            assert_eq!(&inferred, output.table_payload().unwrap().schema());
        }
    }

    #[tokio::test]
    async fn stream_column_projection_reuses_arrow_buffers_without_sql_runtime() {
        let input = projection_input();
        let mut operator = ExpressionOperator::new(
            "projection",
            "",
            vec![r#""symbol""#.into(), r#""Price" AS "last""#.into()],
            None,
            vec![],
        )
        .unwrap();
        let output = operator.process_standalone(input.clone()).await.unwrap();
        let record = &output.table_payload().unwrap().batches()[0];
        let original = &input.table_payload().unwrap().batches()[0];
        assert_eq!(record.schema().field(0).name(), "symbol");
        assert_eq!(record.schema().field(1).name(), "last");
        assert!(record.schema().field(1).is_nullable());
        assert_eq!(record.column(1).null_count(), 1);
        assert_eq!(output.metadata(), input.metadata());
        assert!(Arc::ptr_eq(record.column(0), original.column(1)));
        assert!(Arc::ptr_eq(record.column(1), original.column(0)));
        assert!(!operator.stream_runtime_initialized());
    }

    #[tokio::test]
    async fn stream_identity_projection_keeps_empty_batches_and_exact_schema() {
        let input = projection_input();
        let schema = input.table_payload().unwrap().schema().clone();
        let empty = Batch::table(
            vec![RecordBatch::new_empty(schema.clone())],
            input.metadata().clone(),
        )
        .unwrap();
        let mut operator = ExpressionOperator::new(
            "projection",
            "",
            vec![r#""Price""#.into(), r#""symbol""#.into()],
            None,
            vec![],
        )
        .unwrap();
        let output = operator.process_standalone(empty).await.unwrap();
        assert_eq!(output.num_rows(), 0);
        assert_eq!(output.table_payload().unwrap().schema(), &schema);
        assert!(!operator.stream_runtime_initialized());
    }

    #[tokio::test]
    async fn stream_computed_and_filtered_projections_keep_sql_semantics() {
        for (select, filter) in [
            (vec![r#""Price" + 1 AS next"#.into()], None),
            (vec![r#""Price""#.into()], Some(r#""Price" > 5"#.into())),
        ] {
            let mut operator =
                ExpressionOperator::new("projection", "", select, filter, vec![]).unwrap();
            let result = operator
                .process_standalone(projection_input())
                .await
                .unwrap();
            assert!(result.num_rows() > 0);
            assert!(operator.stream_runtime_initialized());
        }
        compiled_tests::repeated_stream_batches_skip_plan_rebinding().await;
    }

    #[tokio::test]
    async fn sync_expression_bits_match_standalone_sql_route() {
        use std::collections::BTreeSet;

        use crate::{CancellationToken, EdgeBudget, StreamJobContext};

        struct Metrics;
        impl crate::operator::LateMetricSink for Metrics {
            fn record(&self, _delta: crate::operator::LateMetricDelta) -> Result<()> {
                Ok(())
            }
        }

        let input = projection_input();
        let schema = input.table_payload().unwrap().schema().clone();
        let job = StreamJobContext::new(
            1,
            "sync-expression-test",
            JsonMap::new(),
            None,
            CancellationToken::new(),
        );
        for (select, filter) in [
            (vec!["symbol AS ticker".into()], None),
            (vec![r#""Price" + 1 AS next"#.into()], None),
            (
                vec!["symbol AS ticker".into(), r#""Price""#.into()],
                Some(r#""Price" > 5"#),
            ),
        ] {
            let operator =
                ExpressionOperator::new("sync", "", select, filter.map(str::to_owned), vec![])
                    .unwrap()
                    .with_ports(
                        Port::with_schema_ref(
                            "input",
                            crate::BatchKind::Table,
                            true,
                            Some(Arc::clone(&schema)),
                        )
                        .unwrap(),
                        table_port("output").unwrap(),
                    )
                    .unwrap();
            let mut reference = operator.clone();
            reference.column_projection = None;
            let prepared = operator
                .prepare_sync(&PrepareContext::new(&job))
                .await
                .unwrap();
            let PreparedExpression::Sync(mut sync) = prepared else {
                panic!("row-local expression should prepare synchronously")
            };
            let context = SyncContext::new(
                &job,
                Arc::from("sync"),
                EdgeBudget::default(),
                Arc::new(Metrics),
            );
            let mut emitter = Emitter::new(
                Arc::from("sync"),
                &BTreeMap::new(),
                BTreeMap::new(),
                &BTreeSet::new(),
            );
            for _ in 0..2 {
                let actual = sync.evaluate_batch(&input, &context, &mut emitter).unwrap();
                let expected = reference.process_standalone(input.clone()).await.unwrap();
                assert_eq!(actual.metadata(), expected.metadata());
                assert_eq!(
                    actual.table_payload().unwrap().schema(),
                    expected.table_payload().unwrap().schema()
                );
                assert_eq!(
                    actual.table_payload().unwrap().batches(),
                    expected.table_payload().unwrap().batches()
                );
            }
        }
    }

    #[tokio::test]
    async fn sync_preparation_keeps_non_row_local_plans_async() {
        use crate::{CancellationToken, StreamJobContext};

        let input = projection_input();
        let schema = input.table_payload().unwrap().schema().clone();
        let job = StreamJobContext::new(
            1,
            "sync-expression-admission",
            JsonMap::new(),
            None,
            CancellationToken::new(),
        );
        for select in [r#"SUM("Price") AS total"#, "now() AS stamp"] {
            let operator = ExpressionOperator::new("async", "", vec![select.into()], None, vec![])
                .unwrap()
                .with_ports(
                    Port::with_schema_ref(
                        "input",
                        crate::BatchKind::Table,
                        true,
                        Some(Arc::clone(&schema)),
                    )
                    .unwrap(),
                    table_port("output").unwrap(),
                )
                .unwrap();
            let prepared = operator
                .prepare_sync(&PrepareContext::new(&job))
                .await
                .unwrap();
            assert!(matches!(prepared, PreparedExpression::Async(_)), "{select}");
        }
    }

    #[tokio::test]
    async fn stream_projection_schema_metadata_matches_the_sql_reference() {
        let input = projection_input();
        let record = &input.table_payload().unwrap().batches()[0];
        let fields = record
            .schema()
            .fields()
            .iter()
            .map(|field| {
                field
                    .as_ref()
                    .clone()
                    .with_metadata(std::collections::HashMap::from([(
                        "unit".into(),
                        "test".into(),
                    )]))
            })
            .collect::<Vec<_>>();
        let schema = Arc::new(Schema::new_with_metadata(
            fields,
            std::collections::HashMap::from([("origin".into(), "quotes".into())]),
        ));
        let input = Batch::table(
            vec![RecordBatch::try_new(schema, record.columns().to_vec()).unwrap()],
            input.metadata().clone(),
        )
        .unwrap();
        for select in [
            vec![
                r#"input."Price" AS "quoted alias""#.into(),
                "SYMBOL AS ticker".into(),
            ],
            vec![r#""Price""#.into(), "symbol".into()],
        ] {
            let mut fast = ExpressionOperator::new("projection", "", select, None, vec![]).unwrap();
            let mut reference = fast.clone();
            reference.column_projection = None;
            let actual = fast.process_standalone(input.clone()).await.unwrap();
            let expected = reference.process_standalone(input.clone()).await.unwrap();
            assert_eq!(
                actual.table_payload().unwrap().schema(),
                expected.table_payload().unwrap().schema()
            );
            assert_eq!(
                actual.table_payload().unwrap().batches(),
                expected.table_payload().unwrap().batches()
            );
            assert_eq!(actual.metadata(), expected.metadata());
            assert!(!fast.stream_runtime_initialized());
        }
    }

    #[test]
    fn stream_column_projection_uses_sql_identifier_case() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("\u{212A}", DataType::Int64, false),
        ]));
        let query = parse_select_query("SELECT \u{212A} AS value FROM input").unwrap();
        let projection = ColumnProjection::from_query(&query).unwrap();
        let (columns, _) = projection.schema(&schema).unwrap();
        assert_eq!(columns, [1]);
    }

    #[tokio::test]
    async fn stream_projection_invalid_names_keep_sql_errors() {
        for select in [
            vec!["missing".into()],
            vec!["symbol AS dup".into(), r#""Price" AS dup"#.into()],
        ] {
            let mut fast = ExpressionOperator::new("projection", "", select, None, vec![]).unwrap();
            let mut reference = fast.clone();
            reference.column_projection = None;
            let actual = fast
                .process_standalone(projection_input())
                .await
                .unwrap_err();
            let expected = reference
                .process_standalone(projection_input())
                .await
                .unwrap_err();
            assert_eq!(actual.to_string(), expected.to_string());
            assert!(fast.stream_runtime_initialized());
        }
    }

    #[tokio::test]
    async fn p9_s32_sync_expression_uses_native_batch_for_computed_and_modulo() {
        use std::collections::BTreeSet;

        use datafusion::arrow::array::{Float64Array, UInt64Array};

        use crate::{CancellationToken, EdgeBudget, StreamJobContext};

        struct Metrics;
        impl crate::operator::LateMetricSink for Metrics {
            fn record(&self, _delta: crate::operator::LateMetricDelta) -> Result<()> {
                Ok(())
            }
        }

        let schema = Arc::new(Schema::new(vec![
            Field::new("seq", DataType::UInt64, false),
            Field::new("price", DataType::Float64, false),
        ]));
        let rec = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(UInt64Array::from_iter_values(0_u64..128)),
                Arc::new(Float64Array::from_iter_values(
                    (0..128).map(|i| 100.0 + f64::from(i)),
                )),
            ],
        )
        .unwrap();
        let input = Batch::table(vec![rec], BatchMetadata::default()).unwrap();
        let job = StreamJobContext::new(
            1,
            "p9-s32-sync-native",
            JsonMap::new(),
            None,
            CancellationToken::new(),
        );
        let operator = ExpressionOperator::new(
            "sync_native",
            "",
            vec!["seq".into(), "price * 2.0 + 1.0 AS v".into()],
            Some("seq % 4 = 0".into()),
            vec![],
        )
        .unwrap()
        .with_ports(
            Port::with_schema_ref("input", crate::BatchKind::Table, true, Some(schema)).unwrap(),
            table_port("output").unwrap(),
        )
        .unwrap();
        let mut reference = operator.clone();
        let PreparedExpression::Sync(mut sync) = operator
            .prepare_sync(&PrepareContext::new(&job))
            .await
            .unwrap()
        else {
            panic!("modulo expression must prepare synchronously");
        };
        assert!(
            sync.has_native_batch_for_test(),
            "SyncExpressionOperator must bind native_batch for streaming execution"
        );
        let context = SyncContext::new(
            &job,
            Arc::from("sync_native"),
            EdgeBudget::default(),
            Arc::new(Metrics),
        );
        let mut emitter = Emitter::new(
            Arc::from("sync_native"),
            &BTreeMap::new(),
            BTreeMap::new(),
            &BTreeSet::new(),
        );
        let actual = sync.evaluate_batch(&input, &context, &mut emitter).unwrap();
        let expected = reference.process_standalone(input).await.unwrap();
        assert_eq!(
            actual.table_payload().unwrap().batches(),
            expected.table_payload().unwrap().batches()
        );
    }

    #[tokio::test]
    async fn p9_fix_sync_scaled_projection_keeps_single_record_batch() {
        use std::collections::BTreeSet;

        use datafusion::arrow::array::{Float64Array, UInt64Array};

        use crate::{CancellationToken, EdgeBudget, StreamJobContext};

        struct Metrics;
        impl crate::operator::LateMetricSink for Metrics {
            fn record(&self, _delta: crate::operator::LateMetricDelta) -> Result<()> {
                Ok(())
            }
        }

        let rows = 32_768usize;
        let schema = Arc::new(Schema::new(vec![
            Field::new("seq", DataType::UInt64, false),
            Field::new("price", DataType::Float64, false),
        ]));
        let rec = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(UInt64Array::from_iter_values(0..rows as u64)),
                Arc::new(Float64Array::from_iter_values((0..rows).map(|i| {
                    100.0 + f64::from(u16::try_from(i % 257).unwrap()) / 8.0
                }))),
            ],
        )
        .unwrap();
        let input = Batch::table(vec![rec], BatchMetadata::default()).unwrap();
        let job = StreamJobContext::new(
            1,
            "p9-fix-scaled-proj",
            JsonMap::new(),
            None,
            CancellationToken::new(),
        );
        let operator = ExpressionOperator::new(
            "scaled_proj",
            "",
            vec!["seq".into(), "price * 2.0 + 1.0 AS value".into()],
            None,
            vec![],
        )
        .unwrap()
        .with_ports(
            Port::with_schema_ref("input", crate::BatchKind::Table, true, Some(schema)).unwrap(),
            table_port("output").unwrap(),
        )
        .unwrap();
        let mut reference = operator.clone();
        let PreparedExpression::Sync(mut sync) = operator
            .prepare_sync(&PrepareContext::new(&job))
            .await
            .unwrap()
        else {
            panic!("scaled projection must prepare synchronously");
        };
        let context = SyncContext::new(
            &job,
            Arc::from("scaled_proj"),
            EdgeBudget::default(),
            Arc::new(Metrics),
        );
        let mut emitter = Emitter::new(
            Arc::from("scaled_proj"),
            &BTreeMap::new(),
            BTreeMap::new(),
            &BTreeSet::new(),
        );
        let actual = sync.evaluate_batch(&input, &context, &mut emitter).unwrap();
        assert_eq!(
            actual.table_payload().unwrap().batches().len(),
            1,
            "serial 1T scaled projection should keep one contiguous RecordBatch instead of 8192-row chunks"
        );
        let expected = reference.process_standalone(input).await.unwrap();
        let expected_rows: usize = expected
            .table_payload()
            .unwrap()
            .batches()
            .iter()
            .map(RecordBatch::num_rows)
            .sum();
        assert_eq!(actual.num_rows(), expected_rows);
    }
}
