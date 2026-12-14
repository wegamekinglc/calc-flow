//! Final-only relations with mandatory owned input and output normalization.
use std::{collections::BTreeMap, sync::Arc, time::Instant};

use async_trait::async_trait;
use datafusion::{
    arrow::{
        array::{Array, Int64Array},
        datatypes::{DataType, SchemaRef},
    },
    execution::memory_pool::{MemoryPool, UnboundedMemoryPool},
};

use super::{BatchOperator, BatchOperatorContext, OperatorMetadata};
use crate::{
    Batch, BatchKind, BatchMetadata, DataFusionConfig, DataFusionRuntime, EventTime, JsonMap, Port,
    Result, StreamCollector, StreamOperator, StreamOperatorContext, StreamOperatorLifecycle,
    dataframe::{invalid, quote},
    state_memory_pool::OwnedStatePool,
};

mod budget;
mod checkpoint;
mod late;
pub(crate) mod owned;
mod spec;
pub use spec::{DistinctHistory, DistinctSpec};

/// Native final DISTINCT. Raw ingress is borrowed synchronously and copied.
///
/// `max_bytes` bounds this node's owned participating peak, including tracked
/// `DataFusion` workspace. Unknown external ingress backing during the temporary
/// borrow, other graph owners, sources, callers and process RSS are excluded.
pub struct DistinctOperator {
    name: String,
    columns: Vec<String>,
    spec: DistinctSpec,
    input: [Port; 1],
    output: [Port; 1],
    packed_key: Option<usize>,
    single_worker: Option<bool>,
    stream: Option<StreamState>,
    config: DataFusionConfig,
    pool: Arc<OwnedStatePool>,
    _declaration: datafusion::execution::memory_pool::MemoryReservation,
}

struct StreamState {
    pool: Arc<dyn MemoryPool>,
    history: Vec<Arc<owned::OwnedBatch>>,
    packed: Option<owned::PackedTail>,
    indexed: Option<Box<owned::IndexedHistory>>,
    accepted: usize,
    closed: bool,
    watermark: Option<EventTime>,
    _control: datafusion::execution::memory_pool::MemoryReservation,
    capture: Option<crate::OperatorStateSnapshot>,
    metrics: super::stream::LateMetricDelta,
}

fn qualify(name: &str, error: crate::CalcFlowError) -> crate::CalcFlowError {
    if let Some(message) = budget::detail(&error, name) {
        return crate::CalcFlowError::OperatorReason {
            node_id: name.into(),
            reason_code: crate::StreamingFailureReason::StateBudgetExceeded,
            message,
        };
    }
    match error {
        crate::CalcFlowError::OperatorReason {
            reason_code,
            message,
            ..
        } => crate::CalcFlowError::OperatorReason {
            node_id: name.into(),
            reason_code,
            message,
        },
        crate::CalcFlowError::InvalidArgument { field, message } => {
            crate::CalcFlowError::InvalidArgument {
                field: format!("operators.{name}.{field}"),
                message,
            }
        }
        crate::CalcFlowError::DataFusion { message, .. } => crate::CalcFlowError::DataFusion {
            node_id: Some(name.into()),
            message,
        },
        other => other,
    }
}

impl DistinctOperator {
    /// Declares exact-schema final DISTINCT over ordered keys.
    ///
    /// All admitted values are copied under `copy_visible_v2`. The budget covers
    /// node-owned peak storage; temporarily borrowed external ingress is excluded.
    ///
    /// # Errors
    /// Rejects empty/duplicate/unknown keys and unsupported key data types.
    pub fn new(
        name: &str,
        schema: SchemaRef,
        columns: Vec<String>,
        spec: DistinctSpec,
    ) -> Result<Self> {
        super::validate_operator_name(name)?;
        let (pool, declaration) = declaration_pool(name, &schema, &columns, &spec)?;
        let fresh_schema = owned::fresh_schema(&schema);
        drop(schema);
        let schema = fresh_schema;
        let fresh_columns = columns
            .iter()
            .map(|s| s.as_str().to_owned())
            .collect::<Vec<_>>();
        drop(columns);
        let columns = fresh_columns;
        validate_window_type(&schema, &spec)?;
        // The validated time name is covered by the declaration reservation;
        // cloning releases any excess capacity carried by a deserialized spec.
        let fresh_spec = spec.clone();
        drop(spec);
        let spec = fresh_spec;
        let output = owned::projected_schema(&schema, &columns)?;
        let packed_key = packed_key_index(&schema, &output, &columns, spec.history())?;
        Ok(Self {
            name: name.into(),
            columns,
            spec,
            packed_key,
            single_worker: None,
            stream: None,
            config: DataFusionConfig::default(),
            pool,
            _declaration: declaration,
            input: [Port::with_schema_ref(
                "input",
                BatchKind::Table,
                true,
                Some(schema),
            )?],
            output: [Port::with_schema_ref(
                "output",
                BatchKind::Table,
                true,
                Some(output),
            )?],
        })
    }

    pub(crate) fn set_datafusion_config(&mut self, config: DataFusionConfig) {
        self.config = config;
    }
    pub(crate) fn spec(&self) -> &DistinctSpec {
        &self.spec
    }

    async fn finite(&self, input: &Batch, context: &BatchOperatorContext<'_>) -> Result<Batch> {
        let check = || context.run.check_cancelled();
        check()?;
        self.input[0].validate(input, "distinct.input")?;
        let counts = owned::counts(input, Some(self.spec.history()), &check)?;
        let rows = owned::total(&counts)?;
        if rows as u64 > self.spec.state_budget().max_rows() {
            return Err(invalid(
                "distinct.spec.state_budget",
                "state_budget_exceeded",
                format!(
                    "history required={} rows limit={}; copy_visible_v2",
                    rows,
                    self.spec.state_budget().max_rows()
                ),
            ));
        }
        let pool: Arc<dyn MemoryPool> = self.pool.clone();
        // The borrowed input never enters this function's asynchronous query scope.
        let history = owned::normalize_with_counts(
            input,
            &self.columns,
            &pool,
            Some(self.spec.history()),
            &counts,
            &check,
        )?;
        Ok(self.finalize(&history, pool, &check).await?.batch)
    }

    async fn finalize(
        &self,
        history: &owned::OwnedBatch,
        pool: Arc<dyn MemoryPool>,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<owned::OwnedBatch> {
        let (runtime, lease) = self.prepare_query(history, &pool)?;
        check()?;
        let result = runtime
            .sql(
                &self.query_text(),
                &BTreeMap::from([("input".into(), history.batch.clone())]),
                Some(&self.name),
            )
            .await?;
        check()?;
        let compact = self.compact_result(&result, lease.size(), &pool, check)?;
        check()?;
        Ok(compact)
    }
    fn query_text(&self) -> String {
        format!(
            "SELECT DISTINCT {} FROM input",
            self.columns
                .iter()
                .map(|n| quote(n))
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
    fn prepare_query(
        &self,
        history: &owned::OwnedBatch,
        pool: &Arc<dyn MemoryPool>,
    ) -> Result<(
        DataFusionRuntime,
        datafusion::execution::memory_pool::MemoryReservation,
    )> {
        let partitions = match self.config.parallelism_mode {
            crate::DataFusionParallelismMode::Fixed => self.config.target_partitions,
            _ => self.config.max_partitions,
        };
        let bound = prepared_bound(history.charge(), self.columns.len(), partitions)?;
        let lease = owned::reserve(pool, bound, "prepared query result")?;
        let runtime = DataFusionRuntime::new_with_pool(self.config, pool.clone(), Instant::now())?;
        Ok((runtime, lease))
    }
    fn compact_result(
        &self,
        result: &Batch,
        bound: usize,
        pool: &Arc<dyn MemoryPool>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<owned::OwnedBatch> {
        self.output[0].validate(result, "distinct.output")?;
        if owned::backing(result)? > bound {
            return Err(owned::error("query result exceeded prepaid bound"));
        }
        let mut compact = owned::normalize(result, &self.columns, pool, None, check)?;
        compact.batch =
            compact
                .batch
                .with_metadata(BatchMetadata::new(&self.name, 0, JsonMap::new())?);
        Ok(compact)
    }

    fn ensure_stream(&mut self) -> Result<()> {
        if self.stream.is_none() {
            let pool: Arc<dyn MemoryPool> = self.pool.clone();
            let control = owned::reserve(&pool, 4096 + self.metric_storage(), "stream control")
                .map_err(|e| qualify(&self.name, e))?;
            self.stream = Some(StreamState {
                pool,
                history: vec![],
                packed: None,
                indexed: None,
                accepted: 0,
                closed: false,
                watermark: None,
                _control: control,
                capture: None,
                metrics: super::stream::LateMetricDelta::default(),
            });
        }
        Ok(())
    }

    async fn close(
        &mut self,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        context
            .check_cancelled()
            .and_then(|()| self.ensure_stream())?;
        let state = self.stream.as_ref().unwrap();
        if state.closed {
            return Ok(());
        }
        let result = self
            .final_stream_result(state, &|| context.check_cancelled())
            .await?;
        validate_final(&result.batch, context.output_budget())?;
        context.check_cancelled()?;
        output.emit("output", result.batch.clone()).await?;
        let state = self.stream.as_mut().unwrap();
        state.closed = true;
        state.history = Vec::new();
        state.packed = None;
        state.indexed = None;
        state.capture = None;
        Ok(())
    }
    async fn final_stream_result(
        &self,
        state: &StreamState,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<owned::OwnedBatch> {
        if let Some(indexed) = state.complete_index() {
            return indexed.final_result(
                &self.name,
                self.output[0].schema().unwrap(),
                &state.pool,
                check,
            );
        }
        let combined = self.combine_history(state, check)?;
        self.finalize(&combined, state.pool.clone(), check).await
    }
    fn combine_history(
        &self,
        state: &StreamState,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<owned::OwnedBatch> {
        let schema = self.output[0].schema().unwrap();
        if let Some(indexed) = &state.indexed {
            return indexed.history(state.packed.as_ref(), schema, &state.pool, check);
        }
        let Some(packed) = &state.packed else {
            return owned::combine(&state.history, schema, &self.columns, &state.pool, check);
        };
        let tail = packed.materialize(schema, &state.pool, check)?;
        if state.history.is_empty() {
            return Ok(tail);
        }
        owned::combine_with_tail(
            &state.history,
            Some(&tail),
            schema,
            &self.columns,
            &state.pool,
            check,
        )
    }
    fn accepted_rows(&self, rows: usize) -> Result<usize> {
        let old = self.stream.as_ref().map_or(0, |s| s.accepted);
        let accepted = owned::add(old, rows)?;
        if accepted as u64 > self.spec.state_budget().max_rows() {
            return Err(invalid(
                "distinct.spec.state_budget",
                "state_budget_exceeded",
                format!(
                    "copy_visible_v2 history required={accepted} rows limit={}",
                    self.spec.state_budget().max_rows()
                ),
            ));
        }
        Ok(accepted)
    }
    fn admit_data(&mut self, raw: Batch, context: &StreamOperatorContext<'_>) -> Result<()> {
        let check = || context.check_cancelled();
        if self
            .stream
            .as_ref()
            .and_then(StreamState::complete_index)
            .is_some()
        {
            return self.admit_indexed(raw, &check);
        }
        if let Some(array) = self.singleton_column(&raw)? {
            let value = array.is_valid(0).then(|| array.value(0));
            return self.admit_singleton(value, raw.metadata(), &check);
        }
        if self.try_start_index(&raw, &check)? {
            return Ok(());
        }
        self.admit_arrow(raw, &check)
    }

    #[inline(never)]
    fn try_start_index(&mut self, raw: &Batch, check: &dyn Fn() -> Result<()>) -> Result<bool> {
        let Some(key) = self.probe_index(raw)? else {
            return Ok(false);
        };
        let accepted = self.accepted_rows(raw.num_rows())?;
        self.ensure_stream()?;
        let Some(candidate) = self.index_candidate(raw, key, check)? else {
            return Ok(false);
        };
        let state = self.stream.as_mut().unwrap();
        state.indexed = Some(Box::new(candidate));
        state.accepted = accepted;
        state.capture = None;
        Ok(true)
    }

    fn probe_index(&self, raw: &Batch) -> Result<Option<usize>> {
        let Some(key) = self.packed_key.filter(|_| {
            raw.num_rows() >= owned::INDEX_PROBE_ROWS
                && self
                    .stream
                    .as_ref()
                    .is_none_or(|state| state.history.is_empty() && state.packed.is_none())
        }) else {
            return Ok(None);
        };
        owned::IndexedHistory::admitted_shape(raw, key).map(|admitted| admitted.then_some(key))
    }

    fn index_candidate(
        &self,
        raw: &Batch,
        key: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Option<owned::IndexedHistory>> {
        let pool = &self.stream.as_ref().unwrap().pool;
        match owned::IndexedHistory::first(raw, key, pool, check) {
            Err(error) if budget::exhausted(&error, &self.name) => Ok(None),
            candidate => candidate,
        }
    }

    fn admit_indexed(&mut self, raw: Batch, check: &dyn Fn() -> Result<()>) -> Result<()> {
        let accepted = self.accepted_rows(raw.num_rows())?;
        let key = self.packed_key.expect("indexed bounded Int64");
        let state = self.stream.as_mut().unwrap();
        let index = state.indexed.as_mut().unwrap();
        match index.append(&raw, key, &state.pool, check) {
            Ok(true) => {
                state.accepted = accepted;
                state.capture = None;
                Ok(())
            }
            Ok(false) => self.escape_indexed(raw, check, None),
            Err(error) if budget::exhausted(&error, &self.name) => {
                self.escape_indexed(raw, check, Some(error))
            }
            Err(error) => Err(error),
        }
    }

    fn escape_indexed(
        &mut self,
        raw: Batch,
        check: &dyn Fn() -> Result<()>,
        index_budget_error: Option<crate::CalcFlowError>,
    ) -> Result<()> {
        if let Some(array) = self.singleton_column(&raw)? {
            let value = array.is_valid(0).then(|| array.value(0));
            return self.admit_singleton(value, raw.metadata(), check);
        }
        index_budget_error.map_or_else(|| self.admit_arrow(raw, check), Err)
    }

    fn singleton_column<'a>(&mut self, raw: &'a Batch) -> Result<Option<&'a Int64Array>> {
        let Some(key) = self.packed_key else {
            return Ok(None);
        };
        if self.single_worker == Some(false) || raw.num_rows() != 1 {
            return Ok(None);
        }
        let [record] = raw.table_payload()?.batches() else {
            return Ok(None);
        };
        let Some(array) = record.column(key).as_any().downcast_ref::<Int64Array>() else {
            return Ok(None);
        };
        // Resolve the worker count when the first compatible record arrives.
        let single_worker = self.single_worker.get_or_insert_with(|| {
            tokio::runtime::Handle::try_current()
                .is_ok_and(|handle| handle.metrics().num_workers() == 1)
        });
        Ok((*single_worker).then_some(array))
    }

    fn admit_arrow(&mut self, raw: Batch, check: &dyn Fn() -> Result<()>) -> Result<()> {
        let counts = owned::counts(&raw, Some(self.spec.history()), check)?;
        let accepted = self.accepted_rows(owned::total(&counts)?)?;
        self.ensure_stream()?;
        let state = self.stream.as_ref().unwrap();
        let copy = owned::normalize_with_counts(
            &raw,
            &self.columns,
            &state.pool,
            Some(self.spec.history()),
            &counts,
            check,
        )?;
        drop(raw);
        let candidate =
            state.prepare_history_append(self.output[0].schema().unwrap(), copy, check)?;
        check()?;
        let state = self.stream.as_mut().unwrap();
        state.history = candidate.history;
        state.packed = None;
        state.indexed = None;
        state.accepted = accepted;
        state.capture = None;
        Ok(())
    }

    fn admit_singleton(
        &mut self,
        value: Option<i64>,
        metadata: &BatchMetadata,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        let accepted = self.accepted_rows(1)?;
        self.ensure_stream()?;
        let state = self.stream.as_mut().unwrap();
        if let Some(packed) = &mut state.packed {
            packed.push(value, metadata, &state.pool, check)?;
        } else {
            state.packed = Some(owned::PackedTail::new(value, metadata, &state.pool, check)?);
        }
        state.accepted = accepted;
        state.capture = None;
        Ok(())
    }
}

struct HistoryAppend {
    history: Vec<Arc<owned::OwnedBatch>>,
    _reservation: datafusion::execution::memory_pool::MemoryReservation,
}

impl StreamState {
    // A packed escape freezes the indexed prefix until the next Arrow append.
    fn complete_index(&self) -> Option<&owned::IndexedHistory> {
        self.indexed.as_deref().filter(|_| self.packed.is_none())
    }

    fn prepare_history_append(
        &self,
        schema: &SchemaRef,
        copy: owned::OwnedBatch,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<HistoryAppend> {
        let tail = if let Some(indexed) = &self.indexed {
            Some(indexed.history(self.packed.as_ref(), schema, &self.pool, check)?)
        } else {
            self.packed
                .as_ref()
                .map(|packed| packed.materialize(schema, &self.pool, check))
                .transpose()?
        };
        let capacity = owned::add(self.history.len(), 1 + usize::from(tail.is_some()))?;
        let reservation = history_candidate_lease(self, capacity)?;
        let mut history = Vec::with_capacity(capacity);
        history.extend(self.history.iter().cloned());
        history.extend(tail.map(Arc::new));
        history.push(Arc::new(copy));
        Ok(HistoryAppend {
            history,
            _reservation: reservation,
        })
    }
}

fn packed_key_index(
    input: &SchemaRef,
    output: &SchemaRef,
    columns: &[String],
    history: &DistinctHistory,
) -> Result<Option<usize>> {
    match (history, columns) {
        (DistinctHistory::BoundedSource, [key])
            if output.field(0).data_type() == &DataType::Int64 =>
        {
            input.index_of(key).map(Some).map_err(owned::error)
        }
        _ => Ok(None),
    }
}

impl OperatorMetadata for DistinctOperator {
    fn name(&self) -> &str {
        &self.name
    }
    fn input_ports(&self) -> &[Port] {
        &self.input
    }
    fn output_ports(&self) -> &[Port] {
        &self.output
    }
    fn configuration(&self) -> JsonMap {
        BTreeMap::from([
            ("kind".into(), serde_json::json!("distinct_v2")),
            ("columns".into(), serde_json::json!(self.columns)),
            ("spec".into(), serde_json::json!(self.spec)),
        ])
    }
}

#[async_trait]
impl BatchOperator for DistinctOperator {
    async fn process(
        &mut self,
        inputs: &BTreeMap<String, Batch>,
        context: &BatchOperatorContext<'_>,
    ) -> Result<BTreeMap<String, Batch>> {
        let input = inputs
            .get("input")
            .ok_or_else(|| invalid("distinct.input", "invalid_literal", "missing input"))?;
        self.finite(input, context)
            .await
            .map(|output| BTreeMap::from([("output".into(), output)]))
            .map_err(|e| qualify(&self.name, e))
    }
}

#[async_trait]
impl StreamOperator for DistinctOperator {
    fn lifecycle(&self) -> StreamOperatorLifecycle {
        StreamOperatorLifecycle::CheckpointedStateful {
            state_version: 1,
            microbatch_invariant: true,
            deterministic: true,
            replay_safe: true,
        }
    }
    async fn process_data(
        &mut self,
        ingress: &str,
        raw: Batch,
        context: &StreamOperatorContext<'_>,
        _output: &mut dyn StreamCollector,
    ) -> Result<()> {
        context.check_cancelled()?;
        if ingress != "input" {
            return Err(owned::error("unknown ingress"));
        }
        self.input[0].validate(&raw, "distinct.input")?;
        if self.stream.as_ref().is_some_and(|state| state.closed) {
            return self
                .closed_data(raw, context)
                .map_err(|e| qualify(&self.name, e));
        }
        self.admit_data(raw, context)
            .map_err(|e| qualify(&self.name, e))
    }

    async fn on_watermark(
        &mut self,
        watermark: EventTime,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        context.check_cancelled()?;
        if matches!(self.spec.history(),DistinctHistory::ClosedWindow {end_micros,..} if watermark.as_micros()>=*end_micros)
        {
            self.close(context, output)
                .await
                .map_err(|e| qualify(&self.name, e))?;
        }
        self.ensure_stream()?;
        self.stream.as_mut().unwrap().watermark = Some(watermark);
        self.stream.as_mut().unwrap().capture = None;
        Ok(())
    }
    async fn on_end(
        &mut self,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        self.close(context, output)
            .await
            .map_err(|e| qualify(&self.name, e))
    }
    fn reset(&mut self) -> Result<()> {
        self.stream = None;
        self.single_worker = None;
        Ok(())
    }
    async fn prepare_checkpoint_async(
        &mut self,
        context: &StreamOperatorContext<'_>,
    ) -> Result<()> {
        self.capture_checked(&|| context.check_cancelled())
            .map(|_| ())
            .map_err(|e| qualify(&self.name, e))
    }
    async fn restore_async(
        &mut self,
        snapshot: &crate::OperatorStateSnapshot,
        context: &StreamOperatorContext<'_>,
    ) -> Result<()> {
        self.restore_with_context(snapshot, context)
            .map_err(|e| qualify(&self.name, e))
    }
    fn checkpoint(&mut self, _epoch: crate::Epoch) -> Result<crate::OperatorStateSnapshot> {
        self.capture().map_err(|e| qualify(&self.name, e))
    }
    fn restore(&mut self, snapshot: &crate::OperatorStateSnapshot) -> Result<()> {
        self.restore_capture(snapshot)
            .map_err(|e| qualify(&self.name, e))
    }
}

fn declaration_pool(
    name: &str,
    schema: &SchemaRef,
    columns: &[String],
    spec: &DistinctSpec,
) -> Result<(
    Arc<OwnedStatePool>,
    datafusion::execution::memory_pool::MemoryReservation,
)> {
    let pool = Arc::new(OwnedStatePool::new(
        Arc::new(UnboundedMemoryPool::default()),
        "distinct copy_visible_v2 owned peak",
        "distinct max_bytes",
    ));
    pool.set_limit(Some(spec.state_budget().max_bytes()))
        .map_err(owned::error)?;
    let erased: Arc<dyn MemoryPool> = pool.clone();
    let policy = if spec.state_layout() == 3 { 64 } else { 0 };
    let bound = owned::add(declaration_bound(name, schema, columns)?, policy)?;
    let lease = owned::reserve(&erased, bound, "declaration schema/metadata")
        .map_err(|e| qualify(name, e))?;
    Ok((pool, lease))
}
fn declaration_bound(name: &str, schema: &SchemaRef, columns: &[String]) -> Result<usize> {
    let parts = [
        owned::mul(owned::schema_quote(schema)?, 4)?,
        column_names_bound(columns)?,
        owned::mul(name.len(), 4)?,
    ];
    parts.into_iter().try_fold(0, owned::add)
}
fn column_names_bound(columns: &[String]) -> Result<usize> {
    columns.iter().try_fold(0, |n, c| {
        owned::add(n, owned::add(256, owned::mul(c.len(), 4)?)?)
    })
}
fn validate_window_type(schema: &SchemaRef, spec: &DistinctSpec) -> Result<()> {
    if let DistinctHistory::ClosedWindow {
        event_time_column, ..
    } = spec.history()
    {
        let time = schema.field_with_name(event_time_column).map_err(|_| {
            invalid(
                "distinct.spec.history.event_time_column",
                "unresolved_type",
                event_time_column,
            )
        })?;
        if !window_time_type(time.data_type()) {
            return Err(invalid(
                "distinct.spec.history.event_time_column",
                "unsupported_type",
                "requires timestamp[ms] naive or timestamp[us] naive/UTC",
            ));
        }
    }
    Ok(())
}
pub(in crate::operator) fn window_time_type(dtype: &DataType) -> bool {
    use datafusion::arrow::datatypes::TimeUnit;
    matches!(dtype, DataType::Timestamp(TimeUnit::Millisecond, None))
        || matches!(dtype,DataType::Timestamp(TimeUnit::Microsecond,tz) if tz.as_deref().is_none_or(|tz|tz=="UTC"))
}
fn prepared_bound(history: usize, columns: usize, partitions: usize) -> Result<usize> {
    owned::add(
        owned::mul(history, 16)?,
        owned::mul(owned::mul(columns, partitions)?, 131_072)?,
    )
}
fn validate_final(batch: &Batch, budget: crate::EdgeBudget) -> Result<()> {
    if batch.num_rows() > budget.max_rows || batch.estimated_bytes()? > budget.max_bytes {
        return Err(owned::error(
            "final relation exceeds whole output edge budget",
        ));
    }
    Ok(())
}
fn history_candidate_lease(
    state: &StreamState,
    capacity: usize,
) -> Result<datafusion::execution::memory_pool::MemoryReservation> {
    let history = state
        .history
        .iter()
        .try_fold(0, |n, h| owned::add(n, h.charge()))?;
    let bound = owned::add(owned::mul(capacity, 64)?, history)?;
    owned::reserve(&state.pool, bound, "candidate history")
}
