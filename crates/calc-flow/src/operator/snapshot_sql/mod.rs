//! Complete-relation replacement SQL. Every data message is one snapshot.
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, PoisonError},
};

use async_trait::async_trait;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};

use crate::{
    Batch, CalcFlowError, DataFusionConfig, Epoch, JsonMap, OperatorMetadata,
    OperatorStateSnapshot, Port, Result, SqlOperator, StateBudget, StreamCollector, StreamOperator,
    StreamOperatorContext, UdfReference, UdfRegistrySnapshot,
    datafusion_template::CompiledExpression,
    expression::{ValidatedQuery, parse_select_query},
    state_memory_pool::OwnedStatePool,
};

use super::{
    StreamRuntimeState,
    sql::{ipc, metadata},
};

mod aligned;
mod checkpoint;
use aligned::Alignment;
#[cfg(test)]
mod replacement_tests;
#[cfg(test)]
mod tests;
pub(crate) use checkpoint::{PreparedSnapshotCapture, PreparedSnapshotRestore};

enum LazySqlMetadata {
    Reserved(Arc<MemoryReservation>),
    Encoded(Arc<metadata::SqlMetadata>),
}

struct Relation {
    batch: Batch,
    metadata: Mutex<LazySqlMetadata>,
    backing: Arc<MemoryReservation>,
}

impl Relation {
    fn encoded_metadata(
        &self,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Arc<metadata::SqlMetadata>> {
        let mut guard = self.metadata.lock().unwrap_or_else(PoisonError::into_inner);
        match &*guard {
            LazySqlMetadata::Encoded(encoded) => Ok(Arc::clone(encoded)),
            LazySqlMetadata::Reserved(reservation) => {
                let encoded =
                    metadata::encode_shared(self.batch.metadata(), Arc::clone(reservation), check)?;
                *guard = LazySqlMetadata::Encoded(Arc::clone(&encoded));
                Ok(encoded)
            }
        }
    }

    #[cfg(test)]
    fn is_metadata_encoded_for_test(&self) -> bool {
        matches!(
            *self.metadata.lock().unwrap_or_else(PoisonError::into_inner),
            LazySqlMetadata::Encoded(_)
        )
    }
}

struct CompiledSnapshotProgram {
    compiled: Arc<CompiledExpression>,
    native: Option<Arc<super::expression::native_batch::ir::BoundNativeExpr>>,
}

enum CompiledSnapshot {
    Unchecked,
    Compiled(CompiledSnapshotProgram),
    Unsupported,
}

/// A stream-only SQL operator whose inputs replace complete named relations.
///
/// Every alias must have an exact schema before graph compilation. No result
/// is emitted until all aliases have received a batch (an empty table counts).
/// Each subsequent update emits a complete result using the latest relations.
/// Inputs and results must fit their edge budgets as whole batches. Outputs
/// must connect directly to sinks; exactly-once requests are unsupported.
///
/// # Examples
///
/// ```
/// use calc_flow::{BatchKind, Port, SnapshotSqlOperator};
/// use datafusion::arrow::datatypes::{DataType, Field};
/// let fields = vec![Field::new("value", DataType::Int64, false)];
/// let operator = SnapshotSqlOperator::new(
///     "latest", "SELECT * FROM p", vec!["p".into()], vec![],
/// )?.with_ports(
///     vec![Port::new("p", BatchKind::Table, true, Some(fields.clone()))?],
///     Port::new("output", BatchKind::Table, true, Some(fields))?,
/// )?;
/// # Ok::<(), calc_flow::CalcFlowError>(())
/// ```
pub struct SnapshotSqlOperator {
    single_alias_replacement: bool,
    alignment: Option<Alignment>,
    declaration: Box<SqlOperator>,
    validated: ValidatedQuery,
    runtime: StreamRuntimeState,
    pool: Option<Arc<OwnedStatePool>>,
    budget: Option<StateBudget>,
    latest_input_budget: Option<StateBudget>,
    relations: Vec<Option<Arc<Relation>>>,
    capture: Option<PreparedSnapshotCapture>,
    input_schema_bytes: Vec<usize>,
    output_schema_bytes: usize,
    compiled: CompiledSnapshot,
}

impl std::fmt::Debug for SnapshotSqlOperator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SnapshotSqlOperator")
            .field("declaration", &self.declaration)
            .finish_non_exhaustive()
    }
}

impl SnapshotSqlOperator {
    pub(crate) fn for_single_alias(declaration: SqlOperator) -> Result<Self> {
        if declaration.input_ports().len() != 1
            || declaration
                .input_ports()
                .iter()
                .chain(declaration.output_ports())
                .any(|p| p.schema().is_none())
        {
            return Err(state_error(
                "update_event_boundary_unproved: replacement requires exact single input and output schemas",
            ));
        }
        let input_schema_bytes = vec![ipc::schema_bytes(
            declaration.input_ports()[0]
                .schema()
                .expect("validated input schema"),
        )?];
        let output_schema_bytes = ipc::schema_bytes(
            declaration.output_ports()[0]
                .schema()
                .expect("validated output schema"),
        )?;
        Ok(Self {
            validated: parse_select_query(declaration.query_text())?,
            declaration: Box::new(declaration),
            single_alias_replacement: true,
            alignment: None,
            runtime: StreamRuntimeState::new(),
            pool: None,
            budget: None,
            latest_input_budget: None,
            relations: vec![None],
            capture: None,
            input_schema_bytes,
            output_schema_bytes,
            compiled: CompiledSnapshot::Unchecked,
        })
    }
    pub(crate) fn fresh(&self) -> Self {
        Self {
            declaration: self.declaration.clone(),
            validated: self.validated.clone(),
            single_alias_replacement: self.single_alias_replacement,
            alignment: self
                .alignment
                .as_ref()
                .map(|_| Alignment::new(self.relations.len())),
            runtime: self.runtime.clone(),
            pool: None,
            budget: self.budget,
            latest_input_budget: self.latest_input_budget,
            relations: vec![None; self.relations.len()],
            capture: None,
            input_schema_bytes: self.input_schema_bytes.clone(),
            output_schema_bytes: self.output_schema_bytes,
            compiled: CompiledSnapshot::Unchecked,
        }
    }
    pub(crate) fn set_latest_input_budget(&mut self, budget: Option<StateBudget>) -> Result<()> {
        for relation in self.relations.iter().flatten() {
            self.check_latest_input(&relation.batch, budget)?;
        }
        self.latest_input_budget = budget;
        Ok(())
    }
    fn check_latest_input(&self, batch: &Batch, budget: Option<StateBudget>) -> Result<()> {
        if let Some(budget) = budget {
            let bytes = batch.estimated_bytes()? as u64;
            for (field, required, limit) in [
                ("max_rows", batch.num_rows() as u64, budget.max_rows()),
                ("max_bytes", bytes, budget.max_bytes()),
            ] {
                if required > limit {
                    return Err(state_error(&format!(
                        "{}.{}: sql_state_budget.{field} required={required} limit={limit}",
                        self.name(),
                        self.input_ports()[0].name()
                    )));
                }
            }
        }
        Ok(())
    }
    fn state_format(&self) -> (&'static str, u32) {
        if self.single_alias_replacement {
            ("sql_replacement", 6)
        } else {
            (self.kind(), 1)
        }
    }

    /// Declares a read-only query over one or more complete replacement inputs.
    ///
    /// # Errors
    /// Returns an error for an invalid query/name or ambiguous SQL aliases.
    /// Alias names must start with an ASCII letter/underscore and contain only
    /// ASCII letters, digits and underscores; case-insensitive duplicates fail.
    pub fn new(
        name: &str,
        query: &str,
        aliases: Vec<String>,
        udfs: Vec<UdfReference>,
    ) -> Result<Self> {
        validate_snapshot_aliases(&aliases)?;
        let relations = (0..aliases.len()).map(|_| None).collect();
        Ok(Self {
            single_alias_replacement: false,
            alignment: None,
            declaration: Box::new(SqlOperator::new(name, query, aliases, udfs)?),
            validated: parse_select_query(query)?,
            runtime: StreamRuntimeState::new(),
            pool: None,
            budget: None,
            latest_input_budget: None,
            relations,
            capture: None,
            input_schema_bytes: Vec::new(),
            output_schema_bytes: 0,
            compiled: CompiledSnapshot::Unchecked,
        })
    }

    /// Declares read-only SQL over complete relations sharing a common cut.
    ///
    /// Direct replayable sources supply a strictly increasing unsigned
    /// integer `cut_id` in each batch's metadata. Results carry the same ID.
    ///
    /// # Errors
    /// Returns an error for an invalid query or alias declaration.
    pub fn new_aligned(
        name: &str,
        query: &str,
        aliases: Vec<String>,
        udfs: Vec<UdfReference>,
    ) -> Result<Self> {
        let mut operator = Self::new(name, query, aliases, udfs)?;
        operator.alignment = Some(Alignment::new(operator.relations.len()));
        operator.budget = Some(StateBudget::new(1_000_000, 64 * 1024 * 1024)?);
        Ok(operator)
    }

    pub(crate) const fn is_aligned(&self) -> bool {
        self.alignment.is_some()
    }

    pub(crate) const fn kind(&self) -> &'static str {
        if self.is_aligned() {
            "aligned_snapshot_sql"
        } else {
            "snapshot_sql"
        }
    }

    /// Supplies required, exact input and result schemas.
    ///
    /// # Errors
    /// Returns an error unless ports match the aliases and have exact schemas.
    pub fn with_ports(mut self, inputs: Vec<Port>, output: Port) -> Result<Self> {
        if inputs
            .iter()
            .chain(std::iter::once(&output))
            .any(|p| p.schema().is_none())
        {
            return Err(state_error(
                "snapshot_sql requires exact input and output schemas",
            ));
        }
        self.declaration = Box::new((*self.declaration).with_ports(inputs, output)?);
        self.cache_port_schema_bytes()?;
        self.compiled = CompiledSnapshot::Unchecked;
        Ok(self)
    }

    fn cache_port_schema_bytes(&mut self) -> Result<()> {
        self.input_schema_bytes = self
            .input_ports()
            .iter()
            .map(|port| {
                let schema = port.schema().ok_or_else(|| {
                    state_error("snapshot_sql requires exact input and output schemas")
                })?;
                ipc::schema_bytes(schema)
            })
            .collect::<Result<Vec<_>>>()?;
        let output_schema = self.output_ports()[0]
            .schema()
            .ok_or_else(|| state_error("snapshot_sql requires exact input and output schemas"))?;
        self.output_schema_bytes = ipc::schema_bytes(output_schema)?;
        Ok(())
    }

    /// Limits latest-relation rows and all owned state bytes for this node.
    ///
    /// Candidate replacements and cached encoded state pay while the old state
    /// remains live. Rows count all aliases after replacement, including shared
    /// relations. Byte accounting conservatively charges reachable Arrow backing,
    /// schema, metadata and handles. Reusing an owned relation shares its lease.
    /// Execution and serialization scratch use the engine pool separately.
    ///
    /// # Errors
    /// Returns an error if the existing state exceeds the new budget.
    pub fn set_state_budget(&mut self, budget: StateBudget) -> Result<()> {
        self.set_budget(Some(budget))
    }

    pub(crate) fn set_budget(&mut self, budget: Option<StateBudget>) -> Result<()> {
        if let Some(alignment) = &self.alignment {
            check_rows(
                alignment
                    .pending
                    .values()
                    .flat_map(|pending| &pending.slots),
                budget,
            )?;
        } else {
            check_rows(&self.relations, budget)?;
        }
        if let Some(pool) = &self.pool {
            pool.set_limit(budget.map(StateBudget::max_bytes))
                .map_err(engine_error)?;
        }
        self.budget = budget;
        Ok(())
    }

    pub(crate) fn query_text(&self) -> &str {
        self.declaration.query_text()
    }

    pub(crate) fn validated_query(&self) -> &ValidatedQuery {
        &self.validated
    }

    pub(crate) fn set_stream_resources(
        &mut self,
        config: DataFusionConfig,
        udfs: UdfRegistrySnapshot,
        selected: Vec<UdfReference>,
    ) {
        self.runtime.set_resources(config, udfs, selected);
        self.compiled = CompiledSnapshot::Unchecked;
    }

    pub(crate) const fn stream_runtime_initialized(&self) -> bool {
        self.runtime.is_initialized()
    }

    #[cfg(test)]
    pub(crate) fn state_pool_for_test(&self) -> Arc<OwnedStatePool> {
        self.pool.as_ref().unwrap().clone()
    }

    #[cfg(test)]
    pub(crate) fn input_rows_for_test(&self) -> usize {
        self.relations
            .iter()
            .flatten()
            .map(|r| r.batch.num_rows())
            .sum()
    }

    fn ensure_pool(&mut self) -> Result<()> {
        if self.pool.is_none() {
            let runtime = self.runtime.runtime()?;
            let pool = if self.single_alias_replacement {
                runtime.replacement_state_pool()
            } else {
                runtime.snapshot_state_pool()
            };
            pool.set_limit(self.budget.map(StateBudget::max_bytes))
                .map_err(engine_error)?;
            self.pool = Some(pool);
        }
        Ok(())
    }

    fn reservation(&self) -> MemoryReservation {
        let pool: Arc<dyn MemoryPool> = self.pool.as_ref().expect("initialized pool").clone();
        MemoryConsumer::new(format!("snapshot-sql:{}", self.name())).register(&pool)
    }

    fn scratch(&mut self, bound: usize) -> Result<MemoryReservation> {
        let name = self.name().to_owned();
        let reservation = self.runtime.runtime()?.incremental_reservation(&name);
        reservation.try_grow(bound).map_err(engine_error)?;
        Ok(reservation)
    }

    async fn resolve_compiled(
        &mut self,
    ) -> Result<
        Option<(
            Arc<CompiledExpression>,
            Option<Arc<super::expression::native_batch::ir::BoundNativeExpr>>,
        )>,
    > {
        match &self.compiled {
            CompiledSnapshot::Compiled(program) => Ok(Some((
                Arc::clone(&program.compiled),
                program.native.clone(),
            ))),
            CompiledSnapshot::Unsupported => Ok(None),
            CompiledSnapshot::Unchecked => self.compile_single_alias().await,
        }
    }

    async fn compile_single_alias(
        &mut self,
    ) -> Result<
        Option<(
            Arc<CompiledExpression>,
            Option<Arc<super::expression::native_batch::ir::BoundNativeExpr>>,
        )>,
    > {
        if self.input_ports().len() != 1 || !self.declaration.udf_references().is_empty() {
            self.compiled = CompiledSnapshot::Unsupported;
            return Ok(None);
        }
        let alias = self.input_ports()[0].name().to_owned();
        let schema = self.input_ports()[0]
            .schema()
            .expect("snapshot_sql requires exact input schema")
            .clone();
        let name = self.name().to_owned();
        let compiled = self
            .runtime
            .runtime()?
            .compile_stream_expression_for_alias(
                &self.validated,
                &alias,
                Arc::clone(&schema),
                &name,
            )
            .await?;
        let native = compiled.as_ref().and_then(|expr| {
            super::expression::native_batch::NativeExprTemplate::from_query_for_alias(
                &self.validated,
                &alias,
            )
            .and_then(|tpl| {
                let expected = self.output_ports()[0]
                    .schema()
                    .or_else(|| Some(expr.schema()));
                tpl.try_bind_sync(&schema, expected)
            })
            .map(Arc::new)
        });
        self.compiled = match &compiled {
            Some(expr) => CompiledSnapshot::Compiled(CompiledSnapshotProgram {
                compiled: Arc::clone(expr),
                native: native.clone(),
            }),
            None => CompiledSnapshot::Unsupported,
        };
        Ok(compiled.map(|expr| (expr, native)))
    }

    async fn query_compiled_relation(
        &self,
        compiled: &CompiledExpression,
        native: Option<&super::expression::native_batch::ir::BoundNativeExpr>,
        relation: &Relation,
        context: &StreamOperatorContext<'_>,
    ) -> Result<Batch> {
        let produced = if let Some(bound) = native
            && let Some(out) = bound.try_execute_sync(&relation.batch)?
        {
            out
        } else {
            compiled
                .evaluate(&relation.batch, self.name(), context)
                .await?
        };
        check_snapshot_output_budget(&produced, context.output_budget())?;
        context.check_cancelled()?;
        self.output_ports()[0].validate(&produced, "snapshot_sql.output")?;
        Ok(produced)
    }

    async fn query_datafusion_relations(
        &mut self,
        relations: &[Option<Arc<Relation>>],
        context: &StreamOperatorContext<'_>,
    ) -> Result<Batch> {
        let name = self.name().to_owned();
        let tables = self
            .input_ports()
            .iter()
            .zip(relations)
            .map(|(port, relation)| {
                (
                    port.name().to_owned(),
                    relation.as_ref().expect("initialized").batch.clone(),
                )
            })
            .collect::<BTreeMap<_, _>>();
        let produced = self
            .runtime
            .runtime()?
            .snapshot_sql(&self.validated, &tables, &name, context.output_budget())
            .await?;
        context.check_cancelled()?;
        self.output_ports()[0].validate(&produced, "snapshot_sql.output")?;
        Ok(produced)
    }

    async fn query_relations(
        &mut self,
        relations: &[Option<Arc<Relation>>],
        context: &StreamOperatorContext<'_>,
    ) -> Result<Batch> {
        if let Some((compiled, native)) = self.resolve_compiled().await? {
            let relation = relations[0].as_ref().expect("initialized");
            return self
                .query_compiled_relation(&compiled, native.as_deref(), relation, context)
                .await;
        }
        self.query_datafusion_relations(relations, context).await
    }

    fn schema_bytes_for_input(&self, index: usize, batch: &Batch) -> Result<usize> {
        if let Some(&cached) = self.input_schema_bytes.get(index) {
            return Ok(cached);
        }
        ipc::schema_bytes(batch.table_payload()?.schema())
    }

    fn schema_bytes_for_output(&self, batch: &Batch) -> Result<usize> {
        if self.output_schema_bytes != 0 {
            return Ok(self.output_schema_bytes);
        }
        ipc::schema_bytes(batch.table_payload()?.schema())
    }

    fn relation(
        &self,
        batch: Batch,
        schema_bytes: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Arc<Relation>> {
        check()?;
        if let Some(owned) = self.find_identical_relation(&batch) {
            return Ok(owned);
        }
        let backing = self.backing_for_relation(&batch, schema_bytes)?;
        let reservation =
            metadata::reserve_with(batch.metadata(), self.name(), self.reservation())?;
        check()?;
        Ok(Arc::new(Relation {
            batch,
            metadata: Mutex::new(LazySqlMetadata::Reserved(Arc::new(reservation))),
            backing,
        }))
    }

    fn find_identical_relation(&self, batch: &Batch) -> Option<Arc<Relation>> {
        if self.single_alias_replacement {
            return None;
        }
        let target = batch.table_payload().expect("validated table").batches();
        self.relations
            .iter()
            .flatten()
            .find(|owned| {
                std::ptr::eq(
                    owned.batch.table_payload().expect("table").batches(),
                    target,
                ) && owned.batch.metadata() == batch.metadata()
            })
            .cloned()
    }

    fn backing_for_relation(
        &self,
        batch: &Batch,
        schema_bytes: usize,
    ) -> Result<Arc<MemoryReservation>> {
        if !self.single_alias_replacement {
            let target = batch.table_payload().expect("table").batches();
            if let Some(owned) = self.relations.iter().flatten().find(|owned| {
                std::ptr::eq(
                    owned.batch.table_payload().expect("table").batches(),
                    target,
                )
            }) {
                return Ok(owned.backing.clone());
            }
        }
        let reservation = self.reservation();
        reservation
            .try_grow(backing_bytes_with_schema(batch, schema_bytes)?)
            .map_err(engine_error)?;
        Ok(Arc::new(reservation))
    }
    fn validate_ingress_data(
        &mut self,
        ingress: &str,
        batch: &Batch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<usize> {
        self.validated.validate_stream_asof(self.name())?;
        context.check_cancelled()?;
        let index = self
            .input_ports()
            .iter()
            .position(|p| p.name() == ingress)
            .ok_or_else(|| state_error("unknown snapshot_sql ingress"))?;
        self.input_ports()[index].validate(batch, ingress)?;
        self.check_latest_input(batch, self.latest_input_budget)?;
        self.ensure_pool()?;
        Ok(index)
    }

    fn check_replacement_input_rows(
        &self,
        index: usize,
        ingress: &str,
        batch: &Batch,
    ) -> Result<()> {
        let rows =
            self.relations
                .iter()
                .enumerate()
                .try_fold(batch.num_rows(), |rows, (i, r)| {
                    if i == index {
                        Ok(rows)
                    } else {
                        add(rows, r.as_ref().map_or(0, |r| r.batch.num_rows()))
                    }
                })?;
        if self.budget.is_some_and(|b| rows as u64 > b.max_rows()) {
            return Err(self.max_rows_error(Some(ingress), rows));
        }
        Ok(())
    }

    fn max_rows_error(&self, ingress: Option<&str>, rows: usize) -> CalcFlowError {
        if !self.single_alias_replacement {
            return state_error("snapshot_sql latest relations exceed max_rows");
        }
        let limit = self.budget.unwrap().max_rows();
        match ingress {
            Some(port) => state_error(&format!(
                "{}.{port}: sql_replacement_state_budget.max_rows required={rows} limit={limit}",
                self.name()
            )),
            None => state_error(&format!(
                "{}: sql_replacement_state_budget.max_rows required={rows} limit={limit}",
                self.name()
            )),
        }
    }

    fn charge_replacement_output(
        &self,
        produced: &Batch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<Option<Arc<Relation>>> {
        if !self.single_alias_replacement {
            return Ok(None);
        }
        if self
            .budget
            .is_some_and(|b| produced.num_rows() as u64 > b.max_rows())
        {
            return Err(self.max_rows_error(None, produced.num_rows()));
        }
        let output_schema_bytes = self.schema_bytes_for_output(produced)?;
        let relation = self.relation(produced.clone(), output_schema_bytes, &|| {
            context.check_cancelled()
        })?;
        Ok(Some(relation))
    }

    async fn emit_if_ready(
        &mut self,
        next: &[Option<Arc<Relation>>],
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        if !next.iter().all(Option::is_some) {
            return Ok(());
        }
        let produced = self.query_relations(next, context).await?;
        let _paid_output = self.charge_replacement_output(&produced, context)?;
        context.check_cancelled()?;
        output.emit("output", produced).await
    }
}

fn validate_snapshot_aliases(aliases: &[String]) -> Result<()> {
    let mut normalized = std::collections::BTreeSet::new();
    for alias in aliases {
        let valid_first = alias
            .as_bytes()
            .first()
            .is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_');
        let valid_rest = alias
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'_');
        if !valid_first || !valid_rest || !normalized.insert(alias.to_ascii_lowercase()) {
            return Err(CalcFlowError::InvalidArgument {
                field: "snapshot_sql.aliases".into(),
                message: "aliases must be unambiguous SQL identifiers".into(),
            });
        }
    }
    Ok(())
}

impl OperatorMetadata for SnapshotSqlOperator {
    fn name(&self) -> &str {
        self.declaration.name()
    }
    fn input_ports(&self) -> &[Port] {
        self.declaration.input_ports()
    }
    fn output_ports(&self) -> &[Port] {
        self.declaration.output_ports()
    }
    fn udf_references(&self) -> Vec<UdfReference> {
        self.declaration.udf_references()
    }
    fn configuration(&self) -> JsonMap {
        let mut configuration = self.declaration.configuration();
        if self.single_alias_replacement {
            configuration.insert("replacement_policy".into(), "single_alias_v1".into());
        } else {
            let policy = if self.is_aligned() {
                "aligned_cut_v1"
            } else {
                "replace_snapshot_v1"
            };
            configuration.insert("snapshot_policy".into(), policy.into());
        }
        configuration
    }
}

#[async_trait]
impl StreamOperator for SnapshotSqlOperator {
    async fn process_data(
        &mut self,
        ingress: &str,
        batch: Batch,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        let index = self.validate_ingress_data(ingress, &batch, context)?;
        if self.is_aligned() {
            return self.process_aligned(index, batch, context, output).await;
        }
        self.check_replacement_input_rows(index, ingress, &batch)?;
        let mut next = self.relations.clone();
        let input_schema_bytes = self.schema_bytes_for_input(index, &batch)?;
        next[index] =
            Some(self.relation(batch, input_schema_bytes, &|| context.check_cancelled())?);
        self.emit_if_ready(&next, context, output).await?;
        self.relations = next;
        self.capture = None;
        Ok(())
    }

    async fn on_watermark(
        &mut self,
        _watermark: crate::EventTime,
        context: &StreamOperatorContext<'_>,
        _output: &mut dyn StreamCollector,
    ) -> Result<()> {
        context.check_cancelled()
    }

    async fn on_ingress_progress(
        &mut self,
        ingress: &str,
        context: &StreamOperatorContext<'_>,
    ) -> Result<()> {
        context.check_cancelled()?;
        self.check_ended_ingress(ingress, context)
    }

    async fn on_end(
        &mut self,
        context: &StreamOperatorContext<'_>,
        _output: &mut dyn StreamCollector,
    ) -> Result<()> {
        context.check_cancelled()?;
        if self
            .alignment
            .as_ref()
            .is_some_and(|alignment| !alignment.pending.is_empty())
        {
            return Err(state_error(
                "aligned_snapshot_sql ended with incomplete cuts",
            ));
        }
        Ok(())
    }

    fn checkpoint(&mut self, _epoch: Epoch) -> Result<OperatorStateSnapshot> {
        let prepared = self.prepare_checkpoint_work(&|| Ok(()))?;
        let snapshot = prepared.snapshot.clone();
        self.capture = Some(prepared);
        Ok(snapshot)
    }

    fn restore(&mut self, snapshot: &OperatorStateSnapshot) -> Result<()> {
        let prepared = self.prepare_restore(snapshot, &|| Ok(()))?;
        self.install_restore(prepared);
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        self.relations.iter_mut().for_each(|r| *r = None);
        if let Some(alignment) = &mut self.alignment {
            *alignment = Alignment::new(self.relations.len());
        }
        self.capture = None;
        Ok(())
    }
}

fn backing_bytes(batch: &Batch) -> Result<usize> {
    let schema = ipc::schema_bytes(batch.table_payload()?.schema())?;
    backing_bytes_with_schema(batch, schema)
}

fn backing_bytes_with_schema(batch: &Batch, schema_bytes: usize) -> Result<usize> {
    let table = batch.table_payload()?;
    table
        .batches()
        .iter()
        .try_fold(add(512, schema_bytes)?, |bytes, record| {
            record
                .columns()
                .iter()
                .try_fold(add(bytes, 256)?, |bytes, array| {
                    add(bytes, array.get_array_memory_size())
                })
        })
}

fn check_snapshot_output_budget(batch: &Batch, budget: crate::EdgeBudget) -> Result<()> {
    let max_rows = budget.max_rows.min(crate::datafusion::MAX_SQL_RESULT_ROWS);
    let max_bytes = budget
        .max_bytes
        .min(crate::datafusion::MAX_SQL_RESULT_BYTES);
    let mut rows = 0;
    let mut bytes = 0;
    for record in batch.table_payload()?.batches() {
        (rows, bytes) =
            crate::datafusion::bounded_sql_batch_size(rows, bytes, record, max_rows, max_bytes)?;
    }
    Ok(())
}

fn check_rows<'a>(
    relations: impl IntoIterator<Item = &'a Option<Arc<Relation>>>,
    budget: Option<StateBudget>,
) -> Result<()> {
    let rows = relations
        .into_iter()
        .flatten()
        .try_fold(0, |rows, r| add(rows, r.batch.num_rows()))?;
    if budget.is_some_and(|b| rows as u64 > b.max_rows()) {
        return Err(state_error("snapshot_sql latest relations exceed max_rows"));
    }
    Ok(())
}

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| state_error("snapshot_sql accounting overflow"))
}
fn engine_error(error: impl std::fmt::Display) -> CalcFlowError {
    state_error(&error.to_string())
}
fn state_error(message: &str) -> CalcFlowError {
    CalcFlowError::Format {
        message: message.into(),
    }
}
