use std::{array, mem, sync::Arc};

use async_trait::async_trait;
use futures::future::join_all;

use super::{
    AccumulatorRow, AggregateFunction, Array, BTreeMap, Batch, BatchScratch, CalcFlowError,
    DataType, EventTime, EventTimeColumn, InputBatchUpdate, ManagedMorsel, MorselCost, MorselLease,
    PendingEncodingKind, PreparedInputMetrics, RecordBatch, RecordColumns, Result, ScalarValue,
    StreamOperatorContext, StringArray, WindowAggregateOperator, WindowGeometry,
    WindowInputContext, WindowKey, WindowMap, WindowSlot, WindowState, WindowStateUsage,
    accumulate_late_metrics, checkpoint_mismatch, downcast_array, execute_managed, internal_error,
    invalid_argument, latest_window_start, logical_length, merge_accumulators, operator_error,
    plan_assignments, record_null_event_time, record_planned_late, window_entry_bytes,
};
use crate::{
    Epoch, JsonMap, OperatorMetadata, OperatorStateSnapshot, Port, StreamCollector,
    StreamJobContext, StreamOperator, UdfReference,
    operator::keyed::VARIABLE_STEP_BYTES,
    pipeline::{CompiledStreamOperator, RuntimeStreamNode, StreamRuntimePlanParts},
};

#[cfg(test)]
use crate::continuous::window_sharding_tests::WindowRouteProbe;

mod checkpoint;

const LANES: usize = 4;
const PILOT_MIN_ROWS: usize = 262_144;
const ROW_WORK_BYTES: usize = 512;
const UTF8_TILE_WORDS: usize = 8;
pub(super) const UTF8_TILE_ROWS: usize = UTF8_TILE_WORDS * u64::BITS as usize;

#[derive(Default)]
struct WindowPartitionRequest {
    pilot: bool,
    #[cfg(test)]
    work: Option<Arc<[std::sync::atomic::AtomicUsize; LANES]>>,
    #[cfg(test)]
    route_probe: Option<Arc<WindowRouteProbe>>,
}

fn request(pilot: bool) -> Option<WindowPartitionRequest> {
    #[cfg(test)]
    if let Ok(work) =
        crate::continuous::window_sharding_tests::WINDOW_SHARD_WORK.try_with(Arc::clone)
    {
        return Some(WindowPartitionRequest {
            pilot,
            work: Some(work),
            route_probe: crate::continuous::window_sharding_tests::WINDOW_ROUTE_PROBE
                .try_with(Arc::clone)
                .ok(),
        });
    }
    if pilot {
        return Some(WindowPartitionRequest {
            pilot,
            #[cfg(test)]
            work: None,
            #[cfg(test)]
            route_probe: None,
        });
    }
    None
}

#[cfg(feature = "benchmark-internals")]
fn benchmark_request(
    request: Option<WindowPartitionRequest>,
) -> Result<Option<WindowPartitionRequest>> {
    if request.is_some() {
        return Ok(request);
    }
    match std::env::var("CALC_FLOW_BENCHMARK_WINDOW_PARTITIONS").as_deref() {
        Ok("1") | Err(std::env::VarError::NotPresent) => Ok(None),
        Ok("4") => Ok(Some(WindowPartitionRequest::default())),
        _ => Err(invalid_argument(
            "benchmark.window_partitions",
            "expected 1 or 4",
        )),
    }
}

pub(crate) struct PreparedWindowPartitioning {
    index: usize,
    request: WindowPartitionRequest,
}

impl PreparedWindowPartitioning {
    pub(crate) fn activate(self, plan: &mut StreamRuntimePlanParts) -> Option<usize> {
        let physical = &mut plan.nodes[self.index].operator;
        let CompiledStreamOperator::Window(serial) =
            mem::replace(physical, CompiledStreamOperator::CheckpointLoan)
        else {
            unreachable!("Window location was validated");
        };
        let worker_limit = self.request.pilot.then_some(LANES);
        *physical = CompiledStreamOperator::External(Box::new(WindowKeySharding {
            serial,
            request: self.request,
            mode: WindowShardMode::Probe,
        }));
        worker_limit
    }
}

pub(crate) fn configure_window_partitioning(
    plan: &StreamRuntimePlanParts,
    context: &StreamJobContext,
    one_ordinary_sink: bool,
) -> Result<Option<PreparedWindowPartitioning>> {
    let request = request(context.window_key_sharding());
    #[cfg(feature = "benchmark-internals")]
    let request = benchmark_request(request)?;
    let Some(request) = request else {
        return Ok(None);
    };
    let index = request.validate_routes(plan, context, one_ordinary_sink)?;
    let CompiledStreamOperator::Window(operator) = &plan.nodes[index].operator else {
        unreachable!("Window location was validated");
    };
    validate_window_spec(operator, request.field())?;
    if request.pilot && !request.has_pilot_capacity(context) {
        return Ok(None);
    }
    Ok(Some(PreparedWindowPartitioning { index, request }))
}

fn validate_window_spec(operator: &WindowAggregateOperator, field: &str) -> Result<()> {
    if !matches!(operator.spec.geometry, WindowGeometry::Tumbling { .. })
        || operator.compiled.group_columns.len() != 1
        || operator.compiled.group_columns[0].data_type != DataType::Utf8
        || operator.spec.aggregates.len() != 1
        || operator.spec.aggregates[0].function != AggregateFunction::Sum
        || operator.compiled.aggregates[0].input_type != DataType::Float64
    {
        return Err(invalid_argument(
            field,
            "requires tumbling Window with one Utf8 group and one Float64 SUM",
        ));
    }
    Ok(())
}

impl WindowPartitionRequest {
    fn field(&self) -> &'static str {
        if self.pilot {
            "window_key_sharding"
        } else {
            "benchmark.window_partitions"
        }
    }

    fn validate_routes(
        &self,
        plan: &StreamRuntimePlanParts,
        context: &StreamJobContext,
        one_ordinary_sink: bool,
    ) -> Result<usize> {
        let field = self.field();
        if context.checkpointing() && !self.pilot {
            return Err(invalid_argument(
                field,
                "forced benchmark sharding requires disabled checkpoints",
            ));
        }
        if plan.source_routes.len() != 1 || plan.sink_routes.len() != 1 {
            return Err(invalid_argument(field, "requires one source and one sink"));
        }
        let index = window_index(plan, field)?;
        if self.pilot && !pilot_topology(plan, index, one_ordinary_sink) {
            return Err(invalid_argument(
                field,
                "requires one ordinary sink and a linear Window path with optional identity ingress and exact terminal projection",
            ));
        }
        Ok(index)
    }

    fn has_pilot_capacity(&self, context: &StreamJobContext) -> bool {
        if !tokio::runtime::Handle::try_current()
            .is_ok_and(|handle| handle.metrics().num_workers() >= LANES)
        {
            return false;
        }
        self.has_lane_capacity(context)
    }

    fn pilot_prefix(
        &self,
        records: &[RecordBatch],
        rows: usize,
        key_column: usize,
        context: &StreamOperatorContext<'_>,
    ) -> Result<Option<usize>> {
        let [record] = records else {
            return Ok(None);
        };
        if rows < PILOT_MIN_ROWS || !self.has_lane_capacity(context.job()) {
            return Ok(None);
        }
        let keys = downcast_array::<StringArray>(
            record.column(key_column).as_ref(),
            context.operator_id(),
            "window group key",
        )?;
        let prefix = repeated_utf8_prefix(
            keys,
            context,
            true,
            #[cfg(test)]
            self.route_probe.as_deref(),
        )?;
        Ok((prefix == rows / UTF8_TILE_ROWS * UTF8_TILE_ROWS).then_some(prefix))
    }

    fn has_lane_capacity(&self, context: &StreamJobContext) -> bool {
        #[cfg(test)]
        if self.work.is_some() {
            return true;
        }
        let _ = self;
        context.morsel_worker_count() >= LANES
    }
}

fn window_index(plan: &StreamRuntimePlanParts, field: &str) -> Result<usize> {
    let mut windows = plan
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, node)| matches!(node.operator, CompiledStreamOperator::Window(_)));
    let requires_one = || invalid_argument(field, "requires exactly one Window");
    let (index, _) = windows.next().ok_or_else(requires_one)?;
    if windows.next().is_some() {
        return Err(requires_one());
    }
    Ok(index)
}

fn pilot_topology(plan: &StreamRuntimePlanParts, index: usize, one_ordinary_sink: bool) -> bool {
    if !one_ordinary_sink || !plan.static_input_ids.is_empty() {
        return false;
    }
    let (Some(source), Some(sink)) = (
        plan.source_routes.values().next(),
        plan.sink_routes.values().next(),
    ) else {
        return false;
    };
    let (before, rest) = plan.nodes.split_at(index);
    let (window, after) = rest.split_first().expect("validated Window index");
    let (Some(ingress), Some(egress)) =
        (window.ingress_edges.get("input"), sole_output_edge(window))
    else {
        return false;
    };
    pilot_projection_link(before, &source.edge_id, ingress, true)
        && pilot_projection_link(after, egress, &sink.edge_id, false)
}

fn pilot_projection_link(
    nodes: &[RuntimeStreamNode],
    input_edge: &str,
    output_edge: &str,
    identity: bool,
) -> bool {
    match nodes {
        [] => input_edge == output_edge,
        [node] => {
            node.ingress_edges.get("input").map(String::as_str) == Some(input_edge)
                && sole_output_edge(node) == Some(output_edge)
                && pilot_projection(node, identity)
        }
        _ => false,
    }
}

fn pilot_projection(node: &RuntimeStreamNode, identity: bool) -> bool {
    let CompiledStreamOperator::Expression(expression) = &node.operator else {
        return false;
    };
    let Some(input) = node.input_ports.get("input").and_then(Port::schema) else {
        return false;
    };
    let output = node.output_ports.get("output").and_then(Port::schema);
    if identity {
        // Symbolic source bindings insert one projection with the same schema and column order.
        output == Some(input)
            && expression
                .stream_projection_columns()
                .is_some_and(|columns| columns.into_iter().eq(0..input.fields().len()))
    } else {
        expression.is_exact_column_projection(input, output)
    }
}

fn sole_output_edge(node: &RuntimeStreamNode) -> Option<&str> {
    match node.output_edges.get("output")?.as_slice() {
        [edge] => Some(edge),
        _ => None,
    }
}

type Updates = [Option<InputBatchUpdate>; LANES];

enum WindowShardMode {
    Probe,
    Sharded(PartitionedWindow),
    Serial,
}

struct WindowKeySharding {
    serial: WindowAggregateOperator,
    request: WindowPartitionRequest,
    mode: WindowShardMode,
}

impl OperatorMetadata for WindowKeySharding {
    fn name(&self) -> &str {
        self.serial.name()
    }

    fn input_ports(&self) -> &[Port] {
        self.serial.input_ports()
    }

    fn output_ports(&self) -> &[Port] {
        self.serial.output_ports()
    }

    fn configuration(&self) -> JsonMap {
        self.serial.configuration()
    }

    fn udf_references(&self) -> Vec<UdfReference> {
        self.serial.udf_references()
    }
}

#[async_trait]
impl StreamOperator for WindowKeySharding {
    async fn on_ingress_progress_with_output(
        &mut self,
        _ingress: &str,
        _context: &StreamOperatorContext<'_>,
        _output: &mut dyn StreamCollector,
    ) -> Result<()> {
        Ok(())
    }

    async fn process_data(
        &mut self,
        ingress: &str,
        batch: Batch,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        let serial = match self.mode {
            WindowShardMode::Probe => batch.num_rows() == 0,
            WindowShardMode::Sharded(_) => false,
            WindowShardMode::Serial => true,
        };
        if serial {
            return self
                .serial
                .process_data(ingress, batch, context, output)
                .await;
        }
        if self.try_sharded_input(ingress, &batch, context).await? {
            return Ok(());
        }
        self.replay_input(ingress, batch, context, output).await
    }

    async fn on_watermark(
        &mut self,
        watermark: EventTime,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        let WindowShardMode::Sharded(lanes) = &mut self.mode else {
            return self.serial.on_watermark(watermark, context, output).await;
        };
        self.serial.observe_context(context)?;
        if self
            .serial
            .state
            .last_input_watermark
            .is_some_and(|previous| watermark <= previous)
        {
            return Err(operator_error(
                context.operator_id(),
                "input watermark did not advance strictly",
            ));
        }
        lanes
            .close(&mut self.serial, Some(watermark), context, output)
            .await?;
        self.serial.install_context_identity(context);
        self.serial.state.last_input_watermark = Some(watermark);
        Ok(())
    }

    async fn on_end(
        &mut self,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        let WindowShardMode::Sharded(lanes) = &mut self.mode else {
            return self.serial.on_end(context, output).await;
        };
        self.serial.observe_context(context)?;
        if self.serial.state.ended {
            return Ok(());
        }
        lanes.close(&mut self.serial, None, context, output).await?;
        self.serial.install_context_identity(context);
        self.serial.state.ended = true;
        Ok(())
    }

    async fn prepare_checkpoint_async(
        &mut self,
        context: &StreamOperatorContext<'_>,
    ) -> Result<()> {
        context.check_cancelled()?;
        if !context.job().checkpointing() {
            return Ok(());
        }
        self.prepare_managed_checkpoint(context).await
    }

    fn checkpoint(&mut self, epoch: Epoch) -> Result<OperatorStateSnapshot> {
        if matches!(self.mode, WindowShardMode::Sharded(_))
            && !self.serial.state.replace_retained_on_checkpoint
        {
            return Err(checkpoint_mismatch("managed Window base was not prepared"));
        }
        self.serial.checkpoint(epoch)
    }

    fn restore(&mut self, snapshot: &OperatorStateSnapshot) -> Result<()> {
        self.serial.restore(snapshot)?;
        self.mode = WindowShardMode::Probe;
        Ok(())
    }

    async fn restore_async(
        &mut self,
        snapshot: &OperatorStateSnapshot,
        context: &StreamOperatorContext<'_>,
    ) -> Result<()> {
        self.restore_managed(snapshot, context).await
    }

    fn reset(&mut self) -> Result<()> {
        self.mode = WindowShardMode::Probe;
        self.serial.reset()
    }
}

impl WindowKeySharding {
    async fn try_sharded_input(
        &mut self,
        ingress: &str,
        batch: &Batch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<bool> {
        self.serial
            .validate_process_input(ingress, batch, context)?;
        if self.serial.state.ended {
            return Err(operator_error(
                context.operator_id(),
                "received data after end-of-input",
            ));
        }
        let candidate = self.prepare_candidate(batch, context).await?;
        context.check_cancelled()?;
        match candidate {
            Some(updates) => self.commit_candidate(updates, context),
            None => Ok(false),
        }
    }

    async fn prepare_candidate(
        &mut self,
        batch: &Batch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<Option<Updates>> {
        let records = batch.table_payload()?.batches();
        let rows = batch.num_rows();
        let pilot_prefix = if self.request.pilot && rows != 0 {
            let key_column = self.serial.compiled.group_columns[0].index;
            let Some(prefix) = self
                .request
                .pilot_prefix(records, rows, key_column, context)?
            else {
                return Ok(None);
            };
            Some(prefix)
        } else {
            None
        };
        // Establish the input geometry on borrowed arrays before creating replicas.
        if matches!(self.mode, WindowShardMode::Probe) {
            let mut lanes = PartitionedWindow::new(&self.serial, &self.request);
            if self.serial.live_row_count() > 0 {
                self.serial
                    .materialize_periodic_slab(context.job().checkpointing());
                lanes.restore_reference_map(mem::take(&mut self.serial.state.accumulators));
            }
            self.mode = WindowShardMode::Sharded(lanes);
        }
        let WindowShardMode::Sharded(lanes) = &self.mode else {
            unreachable!("serial Window skips sharded preparation");
        };
        lanes.prepare(batch, records, pilot_prefix, context).await
    }

    fn commit_candidate(
        &mut self,
        updates: Updates,
        context: &StreamOperatorContext<'_>,
    ) -> Result<bool> {
        let WindowShardMode::Sharded(lanes) = &mut self.mode else {
            unreachable!("only Window lanes prepare sharded candidates");
        };
        let usage = lanes.usage(&updates);
        let checkpointing = context.job().checkpointing();
        if !self.serial.state_budget.allows(usage.rows, usage.bytes)
            || (checkpointing && !checkpoint::workspace_fits(usage, context))
        {
            return Ok(false);
        }
        let combined = updates
            .iter()
            .flatten()
            .try_fold(super::LateMetricDelta::default(), |all, update| {
                accumulate_late_metrics(all, update.metrics)
            })?;
        let metrics = PreparedInputMetrics {
            late_rows: combined.late_rows,
            max_lateness_micros: combined.max_lateness_micros,
            null_event_time_rows: combined.null_event_time_rows,
        }
        .into_delta();
        let totals = accumulate_late_metrics(self.serial.state.metrics, metrics)?;
        context.record_window_metrics(
            metrics.late_rows,
            metrics.max_lateness_micros,
            metrics.null_event_time_rows,
        )?;
        if checkpointing {
            mark_shard_checkpoint_updates(&mut self.serial, &updates);
        }
        lanes.install(updates);
        self.serial.install_context_identity(context);
        self.serial.state.metrics = totals;
        self.serial.state.accumulator_bytes = usage.bytes;
        Ok(true)
    }

    async fn replay_input(
        &mut self,
        ingress: &str,
        batch: Batch,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        if self.request.pilot {
            self.demote(context.job().checkpointing());
            return self
                .serial
                .process_data(ingress, batch, context, output)
                .await;
        }
        let WindowShardMode::Sharded(lanes) = &mut self.mode else {
            unreachable!("forced sharding creates lanes before attempting work");
        };
        self.serial.state.accumulators = join_prefixes(lanes.take_prefixes(None));
        let result = self
            .serial
            .process_data(ingress, batch, context, output)
            .await;
        self.serial
            .materialize_periodic_slab(context.job().checkpointing());
        lanes.restore_reference_map(mem::take(&mut self.serial.state.accumulators));
        result
    }

    fn demote(&mut self, checkpointing: bool) {
        if let WindowShardMode::Sharded(mut lanes) =
            mem::replace(&mut self.mode, WindowShardMode::Serial)
        {
            self.serial.state.accumulators = lanes.take_committed_for_serial();
            if checkpointing && self.serial.state.accumulators.is_empty() {
                self.serial
                    .finish_pending_encoding(PendingEncodingKind::Base, None);
            }
        }
    }
}

fn mark_shard_checkpoint_updates(serial: &mut WindowAggregateOperator, updates: &Updates) {
    for update in updates.iter().flatten() {
        serial.mark_checkpoint_updates(&update.accumulators, &update.created);
    }
}

struct PartitionedWindow {
    replicas: [Arc<WindowAggregateOperator>; LANES],
    hash: ahash::RandomState,
    pilot: bool,
    #[cfg(test)]
    work: Option<Arc<[std::sync::atomic::AtomicUsize; LANES]>>,
    #[cfg(test)]
    route_probe: Option<Arc<WindowRouteProbe>>,
}

fn join_prefixes(prefixes: [WindowMap; LANES]) -> WindowMap {
    let mut closed = WindowMap::new();
    for mut prefix in prefixes {
        closed.append(&mut prefix);
    }
    closed
}

/// Each key belongs to one lane. Output and checkpoint capture read the
/// same canonical order without moving entries into another tree.
fn ordered_entries(
    maps: [&WindowMap; LANES],
) -> impl Iterator<Item = (&WindowKey, &AccumulatorRow)> {
    let mut lanes = maps.map(|map| map.iter().peekable());
    std::iter::from_fn(move || {
        let lane = lanes
            .iter_mut()
            .enumerate()
            .filter_map(|(lane, entries)| entries.peek().map(|(key, _)| (lane, *key)))
            .min_by(|(_, left), (_, right)| left.cmp(right))?
            .0;
        lanes[lane].next()
    })
}

impl PartitionedWindow {
    fn new(serial: &WindowAggregateOperator, request: &WindowPartitionRequest) -> Self {
        Self {
            replicas: array::from_fn(|_| Arc::new(serial.replica())),
            hash: ahash::RandomState::with_seeds(1, 2, 3, 4),
            pilot: request.pilot,
            #[cfg(test)]
            work: request.work.clone(),
            #[cfg(test)]
            route_probe: request.route_probe.clone(),
        }
    }

    fn replica_mut(&mut self, lane: usize) -> &mut WindowAggregateOperator {
        Arc::get_mut(&mut self.replicas[lane]).expect("window candidates have settled")
    }

    fn reset(&mut self) {
        for lane in 0..LANES {
            self.replica_mut(lane).state = WindowState::default();
        }
    }

    fn route(&self, key: Option<&str>) -> usize {
        #[cfg(test)]
        if let Some(probe) = &self.route_probe {
            probe
                .hashes
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        usize::from(self.hash.hash_one(key).to_le_bytes()[0]) & (LANES - 1)
    }

    fn route_row(&self, entry: &AccumulatorRow) -> usize {
        match entry.group_values[0].as_ref() {
            None => self.route(None),
            Some(ScalarValue::String(key)) => self.route(Some(key)),
            _ => unreachable!("partitioned Window uses Utf8 group values"),
        }
    }

    fn take_prefixes(&mut self, watermark: Option<EventTime>) -> [WindowMap; LANES] {
        array::from_fn(|lane| {
            let replica = self.replica_mut(lane);
            match watermark {
                Some(watermark) => replica.take_closed(watermark),
                None => mem::take(&mut replica.state.accumulators),
            }
        })
    }

    fn take_committed_for_serial(&mut self) -> BTreeMap<WindowKey, AccumulatorRow> {
        let base = (0..LANES)
            .max_by_key(|&lane| self.replicas[lane].state.accumulators.len())
            .expect("four Window lanes");
        let mut committed = mem::take(&mut self.replica_mut(base).state.accumulators);
        // Move one entry at a time instead of rebuilding and retaining whole trees.
        for lane in (0..LANES).filter(|&lane| lane != base) {
            let other = &mut self.replica_mut(lane).state.accumulators;
            while let Some((key, row)) = other.pop_first() {
                let replaced = committed.insert(key, row);
                debug_assert!(replaced.is_none(), "each key has one Window lane");
            }
        }
        committed
    }

    fn release_closed(&mut self, closed: &BTreeMap<WindowKey, AccumulatorRow>) {
        for (key, entry) in closed {
            let lane = self.route_row(entry);
            self.replica_mut(lane).state.accumulator_bytes -= entry_charge(key, entry);
        }
    }

    fn restore_closed(&mut self, closed: BTreeMap<WindowKey, AccumulatorRow>) {
        for (key, entry) in closed {
            let lane = self.route_row(&entry);
            self.replica_mut(lane).state.accumulators.insert(key, entry);
        }
    }

    async fn close(
        &mut self,
        serial: &mut WindowAggregateOperator,
        watermark: Option<EventTime>,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        let prefixes = self.take_prefixes(watermark);
        if prefixes.iter().all(WindowMap::is_empty) {
            return Ok(());
        }
        // Keep ownership in each lane until the entire delivery succeeds.
        // The same merge drives byte preflight and Arrow materialization.
        let entries = || ordered_entries(prefixes.each_ref());
        if let Some(plan) = super::sum_output::plan(serial, entries(), context.output_budget()) {
            if let Err(error) = serial
                .deliver_sum_chunks(plan.chunks, entries(), context.operator_id(), output)
                .await
            {
                for (lane, prefix) in prefixes.into_iter().enumerate() {
                    self.replica_mut(lane).restore_closed_prefix(prefix);
                }
                return Err(error);
            }
            self.release_prefixes(serial, &prefixes);
            if context.job().checkpointing() {
                super::mark_closed(
                    &mut serial.state.checkpoint_marks,
                    prefixes,
                    &self.live_maps(),
                );
            }
            return Ok(());
        }

        // Nullable sums and budget diagnostics use the general output builder.
        let closed = join_prefixes(prefixes);
        match serial.emit_closed(closed, context, output).await {
            Ok(removed) => {
                self.release_closed(&removed);
                if context.job().checkpointing() {
                    super::mark_closed(
                        &mut serial.state.checkpoint_marks,
                        [removed],
                        &self.live_maps(),
                    );
                }
                Ok(())
            }
            Err(error) => {
                self.restore_closed(mem::take(&mut serial.state.accumulators));
                Err(error)
            }
        }
    }

    // Count the smaller side of each split. The prefixes still have
    // their original lane ownership, so no closed key needs rehashing.
    fn release_prefixes(
        &mut self,
        serial: &mut WindowAggregateOperator,
        prefixes: &[WindowMap; LANES],
    ) {
        for (lane, prefix) in prefixes.iter().enumerate() {
            let state = &mut self.replica_mut(lane).state;
            state.accumulator_bytes = if state.accumulators.len() < prefix.len() {
                super::window_state_usage(&state.accumulators).bytes
            } else {
                state.accumulator_bytes - super::window_state_usage(prefix).bytes
            };
        }
        serial.state.accumulator_bytes = self.usage(&array::from_fn(|_| None)).bytes;
    }

    fn live_maps(&self) -> [&WindowMap; LANES] {
        self.replicas
            .each_ref()
            .map(|replica| &replica.state.accumulators)
    }

    fn restore_reference_map(&mut self, rows: BTreeMap<WindowKey, AccumulatorRow>) {
        self.reset();
        for (key, entry) in rows {
            let lane = self.route_row(&entry);
            let state = &mut self.replica_mut(lane).state;
            state.accumulator_bytes = state
                .accumulator_bytes
                .saturating_add(entry_charge(&key, &entry));
            state.accumulators.insert(key, entry);
        }
    }

    async fn prepare(
        &self,
        batch: &Batch,
        records: &[RecordBatch],
        pilot_prefix: Option<usize>,
        context: &StreamOperatorContext<'_>,
    ) -> Result<Option<Updates>> {
        let rows = batch.num_rows();
        if rows == 0 {
            return Ok(Some(array::from_fn(|_| None)));
        }
        let Some((routes, shared_bytes)) =
            self.prepare_routes(batch, records, pilot_prefix, context)?
        else {
            return Ok(None);
        };
        let active = routes.iter().filter(|route| route.rows != 0).count();
        match active {
            0 => Ok(Some(array::from_fn(|_| None))),
            1 => Ok(self.prepare_single_lane(batch, &routes, context)),
            _ => {
                self.prepare_parallel_lanes(batch, routes, shared_bytes, context)
                    .await
            }
        }
    }

    fn prepare_routes(
        &self,
        batch: &Batch,
        records: &[RecordBatch],
        pilot_prefix: Option<usize>,
        context: &StreamOperatorContext<'_>,
    ) -> Result<Option<([Route; LANES], usize)>> {
        let key_column = self.replicas[0].compiled.group_columns[0].index;
        let Some(shared_bytes) = self.admission_bytes(batch, records, context)? else {
            return Ok(None);
        };
        let routes = self.route_records(records, key_column, pilot_prefix, context)?;
        Ok((!self.pilot || balanced_routes(&routes, batch.num_rows()))
            .then_some((routes, shared_bytes)))
    }

    fn prepare_single_lane(
        &self,
        batch: &Batch,
        routes: &[Route; LANES],
        context: &StreamOperatorContext<'_>,
    ) -> Option<Updates> {
        let lane = routes
            .iter()
            .position(|route| route.rows != 0)
            .expect("one active lane");
        let candidate = self.replicas[lane]
            .prepare_input_batch(batch, context)
            .ok()?;
        let mut updates = array::from_fn(|_| None);
        updates[lane] = Some(candidate);
        Some(updates)
    }

    async fn prepare_parallel_lanes(
        &self,
        batch: &Batch,
        routes: [Route; LANES],
        mut shared_bytes: usize,
        context: &StreamOperatorContext<'_>,
    ) -> Result<Option<Updates>> {
        let candidates = routes.into_iter().enumerate().filter_map(|(lane, route)| {
            if route.rows == 0 {
                return None;
            }
            let cost = MorselCost {
                rows: route.rows,
                scratch_bytes: route.rows * ROW_WORK_BYTES + mem::take(&mut shared_bytes),
                output_bytes: 0,
            };
            let work = WindowShardWork {
                lane,
                batch: batch.clone(),
                route,
                operator: Arc::clone(&self.replicas[lane]),
                operator_id: context.operator_id().into(),
                watermark: context.input_watermark(),
                #[cfg(test)]
                work: self.work.clone(),
            };
            Some(execute_managed(
                context.job(),
                context.operator_id(),
                context.task_id(),
                ManagedMorsel::new(work, cost, WindowShardWork::run),
                |error| error,
            ))
        });
        let settled = join_all(candidates)
            .await
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        let mut updates = array::from_fn(|_| None);
        for (lane, result) in settled {
            let Ok(update) = result else {
                // Reproduce the first failure in the original logical row order.
                return Ok(None);
            };
            updates[lane] = Some(update);
        }
        Ok(Some(updates))
    }

    fn route_records(
        &self,
        records: &[RecordBatch],
        key_column: usize,
        pilot_prefix: Option<usize>,
        context: &StreamOperatorContext<'_>,
    ) -> Result<[Route; LANES]> {
        let repeated_tiles = Route::repeated_tiles(records, pilot_prefix);
        let mut routes: [Route; LANES] = array::from_fn(|_| Route {
            records: Vec::with_capacity(records.len()),
            rows: 0,
            repeated_tiles,
        });
        for record in records {
            context.check_cancelled()?;
            let keys = downcast_array::<StringArray>(
                record.column(key_column).as_ref(),
                context.operator_id(),
                "window group key",
            )?;
            let mut selected: [RecordRows; LANES] =
                array::from_fn(|_| RecordRows::new(record.num_rows()));
            #[cfg(test)]
            let hashes_before = self
                .route_probe
                .as_ref()
                .map(|probe| probe.hashes.load(std::sync::atomic::Ordering::Relaxed));
            self.route_string_keys(keys, &mut selected, pilot_prefix, context)?;
            #[cfg(test)]
            if let Some((probe, before)) = self.route_probe.as_ref().zip(hashes_before) {
                use crate::continuous::window_sharding_tests::RouteObservation;

                probe.records.lock().push(RouteObservation {
                    hashes: probe.hashes.load(std::sync::atomic::Ordering::Relaxed) - before,
                    ordinals: selected.each_ref().map(|rows| rows.ordinals().collect()),
                });
            }
            for (route, selection) in routes.iter_mut().zip(selected) {
                route.rows += selection.count;
                route.records.push(selection);
            }
        }
        Ok(routes)
    }

    fn admission_bytes(
        &self,
        batch: &Batch,
        records: &[RecordBatch],
        context: &StreamOperatorContext<'_>,
    ) -> Result<Option<usize>> {
        let route_bytes = records
            .iter()
            .map(|record| {
                let bits = record
                    .num_rows()
                    .div_ceil(u64::BITS as usize)
                    .saturating_mul(size_of::<u64>());
                size_of::<RecordRows>()
                    .saturating_add(bits)
                    .saturating_mul(LANES)
            })
            .fold(0, usize::saturating_add);
        let retained_bytes = if self.pilot {
            records
                .iter()
                .flat_map(RecordBatch::columns)
                .map(Array::get_buffer_memory_size)
                .fold(0, usize::saturating_add)
        } else {
            batch.estimated_bytes()?
        };
        let Some(bytes) = retained_bytes
            .checked_mul(3)
            .and_then(|bytes| bytes.checked_add(route_bytes))
        else {
            return Ok(None);
        };
        let rows = batch.num_rows();
        let Some(total_bytes) = rows
            .checked_mul(ROW_WORK_BYTES)
            .and_then(|row_bytes| row_bytes.checked_add(bytes))
        else {
            return Ok(None);
        };
        Ok(context
            .job()
            .managed_morsel_owner()
            .admits(rows, total_bytes)
            .then_some(bytes))
    }

    fn route_string_keys(
        &self,
        keys: &StringArray,
        selected: &mut [RecordRows; LANES],
        proven_prefix: Option<usize>,
        context: &StreamOperatorContext<'_>,
    ) -> Result<()> {
        let repeated = match proven_prefix {
            Some(prefix) => prefix,
            None => repeated_utf8_prefix(
                keys,
                context,
                false,
                #[cfg(test)]
                self.route_probe.as_deref(),
            )?,
        };
        if repeated != 0 {
            for (row, key) in keys.iter().take(UTF8_TILE_ROWS).enumerate() {
                selected[self.route(key)].insert(row);
            }
            for rows in selected.iter_mut() {
                rows.repeat_first_tile(repeated / UTF8_TILE_ROWS);
            }
        }
        for (row, key) in keys.iter().enumerate().skip(repeated) {
            selected[self.route(key)].insert(row);
        }
        Ok(())
    }

    fn usage(&self, updates: &Updates) -> WindowStateUsage {
        let mut total = WindowStateUsage { rows: 0, bytes: 0 };
        for (replica, candidate) in self.replicas.iter().zip(updates) {
            let usage = candidate.as_ref().map_or(
                WindowStateUsage {
                    rows: logical_length(replica.state.accumulators.len()),
                    bytes: replica.state.accumulator_bytes,
                },
                |update| update.usage,
            );
            total.rows = total.rows.saturating_add(usage.rows);
            total.bytes = total.bytes.saturating_add(usage.bytes);
        }
        total
    }

    fn install(&mut self, updates: Updates) {
        for (lane, update) in updates.into_iter().enumerate() {
            if let Some(update) = update {
                let state = &mut self.replica_mut(lane).state;
                merge_accumulators(&mut state.accumulators, update.accumulators);
                state.accumulator_bytes = update.usage.bytes;
            }
        }
    }
}

fn repeated_utf8_prefix(
    keys: &StringArray,
    context: &StreamOperatorContext<'_>,
    require_full_prefix: bool,
    #[cfg(test)] probe: Option<&WindowRouteProbe>,
) -> Result<usize> {
    let Some(tiles) = Utf8Tiles::new(
        keys,
        #[cfg(test)]
        probe,
    ) else {
        return Ok(0);
    };
    let complete_rows = keys.len() / UTF8_TILE_ROWS * UTF8_TILE_ROWS;
    let Some(scan_end) = tiles.scan_end(complete_rows, require_full_prefix, context)? else {
        return Ok(0);
    };
    let mismatch = tiles.first_mismatch(scan_end, context)?;
    Ok(match mismatch {
        Some(UTF8_TILE_ROWS) => 0,
        Some(row) => row,
        None => complete_rows,
    })
}

pub(super) struct Utf8Tiles<'a> {
    data: &'a [u8],
    offsets: &'a [i32],
    first_offsets: &'a [i32],
    first_bytes: &'a [u8],
    #[cfg(test)]
    probe: Option<&'a WindowRouteProbe>,
}

impl<'a> Utf8Tiles<'a> {
    pub(super) fn new(
        keys: &'a StringArray,
        #[cfg(test)] probe: Option<&'a WindowRouteProbe>,
    ) -> Option<Self> {
        if keys.len() < 2 * UTF8_TILE_ROWS || keys.null_count() != 0 {
            return None;
        }
        let data = keys.value_data();
        let offsets = keys.value_offsets();
        let first_offsets = &offsets[..=UTF8_TILE_ROWS];
        let first_bytes = utf8_tile_bytes(data, first_offsets);
        (first_bytes.len() <= VARIABLE_STEP_BYTES).then_some(Self {
            data,
            offsets,
            first_offsets,
            first_bytes,
            #[cfg(test)]
            probe,
        })
    }

    fn scan_end(
        &self,
        complete_rows: usize,
        require_full_prefix: bool,
        context: &StreamOperatorContext<'_>,
    ) -> Result<Option<usize>> {
        if !require_full_prefix {
            return Ok(Some(complete_rows));
        }
        context.check_cancelled()?;
        let last = complete_rows - UTF8_TILE_ROWS;
        // A mismatch at the end disqualifies the batch just like one at the start.
        Ok(self.matches(last).then_some(last))
    }

    fn first_mismatch(
        &self,
        scan_end: usize,
        context: &StreamOperatorContext<'_>,
    ) -> Result<Option<usize>> {
        for row in (UTF8_TILE_ROWS..scan_end).step_by(UTF8_TILE_ROWS) {
            context.check_cancelled()?;
            if !self.matches(row) {
                return Ok(Some(row));
            }
        }
        Ok(None)
    }

    #[inline]
    pub(super) fn matches(&self, row: usize) -> bool {
        let tile_offsets = &self.offsets[row..=row + UTF8_TILE_ROWS];
        let first_origin = self.first_offsets[0];
        let tile_origin = tile_offsets[0];
        #[cfg(test)]
        if let Some(probe) = self.probe {
            probe
                .tile_comparisons
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        // Equal bytes only prove equal keys when the relative row boundaries agree.
        utf8_tile_bytes(self.data, tile_offsets) == self.first_bytes
            && self
                .first_offsets
                .iter()
                .zip(tile_offsets)
                .all(|(&first_offset, &tile_offset)| {
                    first_offset - first_origin == tile_offset - tile_origin
                })
    }
}

fn utf8_tile_bytes<'a>(data: &'a [u8], offsets: &[i32]) -> &'a [u8] {
    let start = usize::try_from(offsets[0]).expect("valid UTF-8 offset");
    let end = usize::try_from(offsets[UTF8_TILE_ROWS]).expect("valid UTF-8 offset");
    &data[start..end]
}

fn entry_charge(key: &WindowKey, entry: &AccumulatorRow) -> u64 {
    window_entry_bytes(logical_length(key.stable_group_key.len()), entry)
}

fn balanced_routes(routes: &[Route; LANES], rows: usize) -> bool {
    routes
        .iter()
        .all(|route| route.rows != 0 && route.rows <= rows / 2)
}

struct Route {
    records: Vec<RecordRows>,
    rows: usize,
    repeated_tiles: usize,
}

impl Route {
    // Only a complete pilot proof covers every key and every selected ordinal.
    // A partial tail or an unverified route is one ordinary row scan.
    fn repeated_tiles(records: &[RecordBatch], pilot_prefix: Option<usize>) -> usize {
        match records {
            [record]
                if pilot_prefix == Some(record.num_rows())
                    && u32::try_from(record.num_rows()).is_ok() =>
            {
                record.num_rows() / UTF8_TILE_ROWS
            }
            _ => 1,
        }
    }
}

struct RecordRows {
    words: Vec<u64>,
    count: usize,
}

impl RecordRows {
    fn new(rows: usize) -> Self {
        Self {
            words: vec![0; rows.div_ceil(u64::BITS as usize)],
            count: 0,
        }
    }

    fn insert(&mut self, row: usize) {
        let width = u64::BITS as usize;
        self.words[row / width] |= 1 << (row % width);
        self.count += 1;
    }

    fn repeat_first_tile(&mut self, tiles: usize) {
        if self.count != 0 {
            for start in (UTF8_TILE_WORDS..tiles * UTF8_TILE_WORDS).step_by(UTF8_TILE_WORDS) {
                self.words.copy_within(..UTF8_TILE_WORDS, start);
            }
            self.count *= tiles;
        }
    }

    fn ordinals(&self) -> impl Iterator<Item = usize> + '_ {
        self.words
            .iter()
            .copied()
            .enumerate()
            .flat_map(|(index, mut word)| {
                std::iter::from_fn(move || {
                    if word == 0 {
                        return None;
                    }
                    let bit = word.trailing_zeros() as usize;
                    word &= word - 1;
                    Some(index * u64::BITS as usize + bit)
                })
            })
    }
}

struct WindowShardWork {
    lane: usize,
    batch: Batch,
    route: Route,
    operator: Arc<WindowAggregateOperator>,
    operator_id: String,
    watermark: Option<EventTime>,
    #[cfg(test)]
    work: Option<Arc<[std::sync::atomic::AtomicUsize; LANES]>>,
}

impl WindowShardWork {
    fn run(self, lease: &MorselLease) -> Result<(usize, Result<InputBatchUpdate>)> {
        #[cfg(test)]
        if let Some(work) = &self.work {
            work[self.lane].fetch_add(self.route.rows, std::sync::atomic::Ordering::Relaxed);
        }
        let context = WindowInputContext {
            operator_id: &self.operator_id,
            watermark: self.watermark,
            run: None,
        };
        let result = self.operator.prepare_selected(
            self.batch.table_payload()?.batches(),
            &self.route,
            &context,
            lease,
        );
        match result {
            Err(error @ CalcFlowError::Cancelled { .. }) => Err(error),
            result => Ok((self.lane, result)),
        }
    }
}

impl WindowAggregateOperator {
    fn replica(&self) -> Self {
        Self {
            name: self.name.clone(),
            spec: self.spec.clone(),
            input_ports: self.input_ports.clone(),
            output_ports: self.output_ports.clone(),
            compiled: self.compiled.clone(),
            state: WindowState::default(),
            state_budget: self.state_budget,
            max_delta_segments: self.max_delta_segments,
            #[cfg(test)]
            force_rowwise: false,
        }
    }

    fn prepare_selected(
        &self,
        records: &[RecordBatch],
        route: &Route,
        context: &WindowInputContext<'_>,
        lease: &MorselLease,
    ) -> Result<InputBatchUpdate> {
        let mut scratch = self.new_columnar_scratch();
        for (record, selection) in records.iter().zip(&route.records) {
            lease.check()?;
            if selection.count == 0 {
                continue;
            }
            self.prepare_selected_record(
                record,
                selection,
                selection.count / route.repeated_tiles,
                context,
                lease,
                &mut scratch,
            )?;
        }
        lease.check()?;
        Ok(scratch.into_update())
    }

    fn prepare_selected_record<'a>(
        &'a self,
        record: &'a RecordBatch,
        selection: &RecordRows,
        first_tile_rows: usize,
        context: &WindowInputContext<'_>,
        lease: &MorselLease,
        scratch: &mut BatchScratch<'a>,
    ) -> Result<()> {
        let columns =
            RecordColumns::new(record, &self.spec, &self.compiled, context.operator_id())?;
        let mut pairs = mem::take(&mut scratch.pairs);
        pairs.clear();
        pairs.reserve(selection.count);
        let mut rows = selection.ordinals();
        self.prepare_selected_slots(
            &columns,
            rows.by_ref().take(first_tile_rows),
            context,
            lease,
            scratch,
            &mut pairs,
        )?;
        if first_tile_rows < selection.count
            && !columns
                .event_time
                .repeat_open_slots(first_tile_rows, &mut pairs, lease)?
        {
            self.prepare_selected_slots(&columns, rows, context, lease, scratch, &mut pairs)?;
        }
        Self::update_record_slots(scratch, &columns, &pairs, context.operator_id())?;
        scratch.pairs = pairs;
        Ok(())
    }

    fn prepare_selected_slots<'a>(
        &self,
        columns: &RecordColumns<'a>,
        rows: impl Iterator<Item = usize>,
        context: &WindowInputContext<'_>,
        lease: &MorselLease,
        scratch: &mut BatchScratch<'a>,
        pairs: &mut Vec<(u32, u32)>,
    ) -> Result<()> {
        let mut previous = None;
        for (offset, row) in rows.enumerate() {
            if offset.is_multiple_of(4096) {
                lease.check()?;
            }
            self.prepare_selected_row_slots(columns, row, previous, context, scratch, pairs)?;
            previous = Some(row);
        }
        Ok(())
    }

    // Keep sparse predecessor tracking local to sharded input.
    fn prepare_selected_row_slots<'a>(
        &self,
        columns: &RecordColumns<'a>,
        row: usize,
        previous: Option<usize>,
        context: &WindowInputContext<'_>,
        scratch: &mut BatchScratch<'a>,
        pairs: &mut Vec<(u32, u32)>,
    ) -> Result<()> {
        let Some(group) = self.resolve_selected_row(columns, row, previous, context, scratch)?
        else {
            return Ok(());
        };
        let pair_row = u32::try_from(row)
            .map_err(|_| internal_error("window input row index does not fit u32"))?;
        for ordinal in 0..scratch.assignment_plan.open.len() {
            let (start, end) = scratch.assignment_plan.open[ordinal];
            let slot = WindowSlot { start, end, group };
            let index =
                self.slot_index_columnar(scratch, slot, columns, row, context.operator_id())?;
            let index = u32::try_from(index)
                .map_err(|_| internal_error("window slot index does not fit u32"))?;
            pairs.push((index, pair_row));
        }
        Ok(())
    }

    fn resolve_selected_row<'a>(
        &self,
        columns: &RecordColumns<'a>,
        row: usize,
        previous: Option<usize>,
        context: &WindowInputContext<'_>,
        scratch: &mut BatchScratch<'a>,
    ) -> Result<Option<usize>> {
        let operator_id = context.operator_id();
        let times = &columns.event_time;
        if !times.is_valid(row) {
            record_null_event_time(&mut scratch.metrics, operator_id)?;
            return Ok(None);
        }
        let raw_time = times.values[row];
        if !times.repeats_selected_timestamp(previous, raw_time) {
            let event_time =
                times.normalize(raw_time, operator_id, &self.spec.event_time_column)?;
            #[cfg(test)]
            super::kernel_tests::WINDOW_START_LOOKUPS.with(|calls| calls.set(calls.get() + 1));
            let latest_start = latest_window_start(
                event_time,
                self.compiled.geometry,
                &mut scratch.assignment_cache,
            );
            plan_assignments(
                &mut scratch.assignment_plan,
                latest_start,
                self.compiled.geometry,
                context.input_watermark(),
                operator_id,
            )?;
        }
        record_planned_late(&mut scratch.metrics, &scratch.assignment_plan, operator_id)?;
        if scratch.assignment_plan.open.is_empty() {
            return Ok(None);
        }
        scratch
            .intern_group(columns, row, operator_id, &self.spec.group_by)
            .map(Some)
    }
}

impl EventTimeColumn<'_> {
    // A tumbling window has at most one open slot per row. If any row is
    // late or null, keep accounting for those rows in the ordinary scan.
    fn repeat_open_slots(
        &self,
        first_tile_rows: usize,
        pairs: &mut Vec<(u32, u32)>,
        lease: &MorselLease,
    ) -> Result<bool> {
        if pairs.len() != first_tile_rows || !self.matching_time_tiles(lease)? {
            return Ok(false);
        }
        // Copy only slot identities. Read each value from its original row,
        // retaining the exact order of the floating-point updates.
        for start in (UTF8_TILE_ROWS..self.values.len()).step_by(UTF8_TILE_ROWS) {
            lease.check()?;
            let offset = u32::try_from(start)
                .map_err(|_| internal_error("window input row index does not fit u32"))?;
            let previous = pairs.len();
            pairs.extend_from_within(..first_tile_rows);
            for (_, row) in &mut pairs[previous..] {
                *row += offset;
            }
        }
        Ok(true)
    }

    fn matching_time_tiles(&self, lease: &MorselLease) -> Result<bool> {
        if self.nulls.is_some_and(|nulls| nulls.null_count() != 0) {
            return Ok(false);
        }
        let (first, rest) = self.values.split_at(UTF8_TILE_ROWS);
        for tile in rest.chunks(UTF8_TILE_ROWS) {
            lease.check()?;
            if tile != first {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn repeats_selected_timestamp(&self, previous: Option<usize>, raw_time: i64) -> bool {
        previous.is_some_and(|row| self.values[row] == raw_time && self.is_valid(row))
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use datafusion::arrow::{
        array::{Float64Array, TimestampMicrosecondArray},
        datatypes::{Field, Schema, TimeUnit},
    };

    use super::*;
    use crate::{BatchMetadata, CancellationToken, EdgeBudget, EdgeCollector, WindowSpec};

    fn window_and_record(pilot: bool) -> (WindowKeySharding, RecordBatch) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Timestamp(TimeUnit::Microsecond, None), true),
            Field::new("entity", DataType::Utf8, false),
            Field::new("value", DataType::Float64, false),
        ]));
        let spec = WindowSpec::tumbling("ts", Duration::from_micros(10))
            .unwrap()
            .group_by(["entity"])
            .unwrap()
            .aggregate(AggregateFunction::Sum, "value", "total")
            .unwrap();
        let serial = WindowAggregateOperator::new("window", schema.clone(), spec).unwrap();
        let record = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(TimestampMicrosecondArray::from(vec![1, 2])),
                Arc::new(StringArray::from(vec!["one", "one"])),
                Arc::new(Float64Array::from(vec![1.0, 2.0])),
            ],
        )
        .unwrap();
        let operator = WindowKeySharding {
            serial,
            request: WindowPartitionRequest {
                pilot,
                ..WindowPartitionRequest::default()
            },
            mode: WindowShardMode::Probe,
        };
        (operator, record)
    }

    fn batch(record: RecordBatch) -> Batch {
        Batch::table(
            vec![record],
            BatchMetadata::new("source", 0, JsonMap::new()).unwrap(),
        )
        .unwrap()
    }

    fn job() -> StreamJobContext {
        StreamJobContext::new(0, "window", JsonMap::new(), None, CancellationToken::new())
            .with_checkpointing(false)
    }

    fn managed_job(bytes: usize) -> StreamJobContext {
        use crate::runtime::streaming::morsel_pool::JobMorselOwner;
        let mut owner = JobMorselOwner::new(1, 4, Arc::default());
        owner.cap_bytes_before_start(bytes);
        StreamJobContext::new(
            1,
            "0".repeat(64),
            JsonMap::new(),
            None,
            CancellationToken::new(),
        )
        .with_morsel_owner(owner)
    }

    async fn managed_snapshot(
        operator: &mut dyn StreamOperator,
        context: &StreamOperatorContext<'_>,
        epoch: Epoch,
    ) -> OperatorStateSnapshot {
        operator.prepare_checkpoint_async(context).await.unwrap();
        operator.checkpoint(epoch).unwrap()
    }

    async fn managed_output(
        operator: &mut dyn StreamOperator,
        context: &StreamOperatorContext<'_>,
    ) -> Vec<Batch> {
        let mut output = EdgeCollector::new(operator.output_ports().to_vec());
        operator.on_end(context, &mut output).await.unwrap();
        output
            .drain("output")
            .into_iter()
            .map(|message| message.into_data().unwrap())
            .collect()
    }

    fn assert_managed_output(actual: &[Batch], expected: &[Batch]) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.metadata(), expected.metadata());
            assert_eq!(
                actual.table_payload().unwrap().batches(),
                expected.table_payload().unwrap().batches(),
            );
        }
    }

    #[tokio::test]
    async fn selected_window_tiles_resolve_only_the_first_matching_slot_pattern() {
        use super::super::kernel_tests::STRING_GROUP_LOOKUPS;

        let rows = 3 * UTF8_TILE_ROWS;
        let cost = MorselCost {
            rows,
            scratch_bytes: rows * ROW_WORK_BYTES,
            output_bytes: 0,
        };
        let work = ManagedMorsel::new(rows, cost, |rows: usize, lease: &MorselLease| {
            let (operator, template) = window_and_record(true);
            // The lane owns four of every eight rows. The irregular key order
            // misses the previous and next-key shortcuts inside each tile.
            let mut selection = RecordRows::new(rows);
            for row in (0..rows).filter(|row| row % 8 < 4) {
                selection.insert(row);
            }
            let keys = StringArray::from_iter_values(
                (0..rows).map(|row| ["a", "b", "c", "b", "d", "e", "f", "g"][row % 8]),
            );
            let record = RecordBatch::try_new(
                template.schema(),
                vec![
                    Arc::new(TimestampMicrosecondArray::from_value(1, rows)),
                    Arc::new(keys),
                    Arc::new(Float64Array::from_value(1.0, rows)),
                ],
            )
            .unwrap();
            let context = WindowInputContext {
                operator_id: "window",
                watermark: None,
                run: None,
            };
            let mut scratch = operator.serial.new_columnar_scratch();
            STRING_GROUP_LOOKUPS.set(0);
            operator.serial.prepare_selected_record(
                &record,
                &selection,
                selection.count / 3,
                &context,
                lease,
                &mut scratch,
            )?;
            let expected = selection
                .ordinals()
                .map(|row| ([0, 1, 2, 1][row % 8], u32::try_from(row).unwrap()));
            assert!(scratch.pairs.iter().copied().eq(expected));
            Ok(STRING_GROUP_LOOKUPS.get())
        });
        let lookups = execute_managed(&managed_job(8 << 20), "window", None, work, |error| error)
            .await
            .unwrap();
        assert!(lookups <= UTF8_TILE_ROWS / 2, "{lookups} group probes");
    }

    #[tokio::test]
    async fn repeated_window_tiles_preserve_value_order_and_account_for_late_and_null_rows() {
        let (mut operator, template) = window_and_record(true);
        let mut serial = operator.serial.replica();
        let job = managed_job(512 << 20);
        let context = StreamOperatorContext::new(&job, "window", Some(EventTime::from_micros(10)));
        let mut output = EdgeCollector::new(operator.output_ports().to_vec());
        let names: [String; 64] = array::from_fn(|key| format!("K{key:03}"));
        let rows = PILOT_MIN_ROWS;
        let keys = Arc::new(StringArray::from_iter_values(
            (0..rows).map(|row| names[row % names.len()].as_str()),
        ));
        let values = Arc::new(Float64Array::from_iter_values(
            (0..rows).map(|row| [1e16, 1.0, -1e16, 2.0][row / UTF8_TILE_ROWS % 4]),
        ));
        let open = vec![Some(11); rows];
        let mut changed = open.clone();
        changed[rows - 1] = Some(21);
        let mut nullable = open.clone();
        nullable[rows - 1] = None;
        for times in [open, changed, nullable, vec![Some(1); rows]] {
            let record = RecordBatch::try_new(
                template.schema(),
                vec![
                    Arc::new(TimestampMicrosecondArray::from(times)),
                    keys.clone(),
                    values.clone(),
                ],
            )
            .unwrap();
            let input = batch(record);
            operator
                .process_data("input", input.clone(), &context, &mut output)
                .await
                .unwrap();
            serial
                .process_data("input", input, &context, &mut output)
                .await
                .unwrap();
            assert!(matches!(operator.mode, WindowShardMode::Sharded(_)));
            assert_eq!(operator.serial.state.metrics, serial.state.metrics);
        }
        assert_eq!(serial.state.metrics.late_rows, logical_length(rows));
        assert_eq!(serial.state.metrics.null_event_time_rows, 1);
        assert_managed_output(
            &managed_output(&mut operator, &context).await,
            &managed_output(&mut serial, &context).await,
        );
    }

    #[tokio::test]
    async fn test_managed_window_declines_shards_without_checkpoint_workspace() {
        let (mut operator, record) = window_and_record(true);
        let job = managed_job(8 << 10);
        let context = StreamOperatorContext::new(&job, "window", None);
        let input = batch(record);
        let mut output = EdgeCollector::new(operator.output_ports().to_vec());
        let mut serial = operator.serial.replica();
        let lanes = PartitionedWindow::new(&operator.serial, &operator.request);
        let lane = lanes.route(Some("one"));
        operator.mode = WindowShardMode::Sharded(lanes);
        let mut update = array::from_fn(|_| None);
        update[lane] = Some(
            operator
                .serial
                .prepare_input_batch(&input, &context)
                .unwrap(),
        );
        if !operator.commit_candidate(update, &context).unwrap() {
            operator
                .replay_input("input", input.clone(), &context, &mut output)
                .await
                .unwrap();
        }
        serial
            .process_data("input", input, &context, &mut output)
            .await
            .unwrap();
        let actual = managed_snapshot(&mut operator, &context, Epoch::INITIAL).await;
        let expected = managed_snapshot(&mut serial, &context, Epoch::INITIAL).await;
        assert!(
            actual.segments == expected.segments,
            "actual segments {:?} differ from ordinary segments {:?}",
            actual.segments.keys().collect::<Vec<_>>(),
            expected.segments.keys().collect::<Vec<_>>()
        );
        assert_eq!(actual.inline_metadata, expected.inline_metadata);
        assert!(matches!(operator.mode, WindowShardMode::Serial));
    }

    #[tokio::test]
    async fn test_managed_window_demotion_keeps_existing_base_and_serial_delta() {
        let (mut operator, record) = window_and_record(false);
        let job = managed_job(80 << 10);
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut output = EdgeCollector::new(operator.output_ports().to_vec());
        let input = batch(record.clone());
        operator
            .process_data("input", input, &context, &mut output)
            .await
            .unwrap();
        let before = managed_snapshot(&mut operator, &context, Epoch::INITIAL).await;
        assert!(matches!(operator.mode, WindowShardMode::Sharded(_)));
        let (base, bytes) = before.segments.first_key_value().unwrap();
        assert!(base.starts_with("base-"));

        operator.request.pilot = true;
        let rows = 128;
        let suffix = RecordBatch::try_new(
            record.schema(),
            vec![
                Arc::new(TimestampMicrosecondArray::from_value(1, rows)),
                Arc::new(StringArray::from_iter_values(
                    (0..rows).map(|row| format!("key-{row:04}-{}", "x".repeat(96))),
                )),
                Arc::new(Float64Array::from_value(1.0, rows)),
            ],
        )
        .unwrap();
        operator
            .process_data("input", batch(suffix), &context, &mut output)
            .await
            .unwrap();
        assert!(matches!(operator.mode, WindowShardMode::Serial));
        let after = managed_snapshot(&mut operator, &context, Epoch::INITIAL.next().unwrap()).await;
        assert!(
            after.segments.get(base) == Some(bytes),
            "demotion must retain the previous base"
        );
        assert!(
            after
                .segments
                .keys()
                .any(|segment| segment.starts_with("delta-"))
        );
        let mut restored = operator.serial.replica();
        restored.restore(&after).unwrap();
        let expected = managed_output(&mut operator, &context).await;
        assert_eq!(expected[0].num_rows(), rows + 1);
        assert_managed_output(&managed_output(&mut restored, &context).await, &expected);
    }

    #[tokio::test]
    async fn test_managed_window_restores_existing_opaque_cut_over_shard_workspace() {
        let (mut operator, record) = window_and_record(true);
        let job = managed_job(8 << 10);
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut serial = operator.serial.replica();
        let mut output = EdgeCollector::new(serial.output_ports().to_vec());
        serial
            .process_data("input", batch(record), &context, &mut output)
            .await
            .unwrap();
        let before = managed_snapshot(&mut serial, &context, Epoch::INITIAL).await;
        assert!(!before.segments.is_empty());
        operator.restore_async(&before, &context).await.unwrap();
        assert!(matches!(operator.mode, WindowShardMode::Serial));
        assert_managed_output(
            &managed_output(&mut operator, &context).await,
            &managed_output(&mut serial, &context).await,
        );
    }

    #[tokio::test]
    async fn test_managed_window_empty_demotion_replaces_old_inventory() {
        let (mut operator, record) = window_and_record(false);
        let job = managed_job(80 << 10);
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut output = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("input", batch(record.clone()), &context, &mut output)
            .await
            .unwrap();
        let before = managed_snapshot(&mut operator, &context, Epoch::INITIAL).await;
        assert!(!before.segments.is_empty());
        assert!(matches!(operator.mode, WindowShardMode::Sharded(_)));
        let watermark = EventTime::from_micros(10);
        operator
            .on_watermark(watermark, &context, &mut output)
            .await
            .unwrap();
        assert_eq!(output.drain("output").len(), 1);

        operator.request.pilot = true;
        let late = StreamOperatorContext::new(&job, "window", Some(watermark));
        operator
            .process_data("input", batch(record), &late, &mut output)
            .await
            .unwrap();
        assert!(matches!(operator.mode, WindowShardMode::Serial));
        let after = managed_snapshot(&mut operator, &late, Epoch::INITIAL.next().unwrap()).await;
        assert!(after.segments.is_empty());
        let mut restored = operator.serial.replica();
        restored.restore(&after).unwrap();
        assert!(managed_output(&mut restored, &late).await.is_empty());
    }

    #[tokio::test]
    async fn test_window_sharding_empty_batch_leaves_the_probe_pending() {
        let (mut operator, record) = window_and_record(true);
        let job = job();
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut output = EdgeCollector::new(operator.output_ports().to_vec());

        operator
            .process_data("input", batch(record.slice(0, 0)), &context, &mut output)
            .await
            .unwrap();
        assert!(matches!(operator.mode, WindowShardMode::Probe));

        operator
            .process_data("input", batch(record), &context, &mut output)
            .await
            .unwrap();
        assert!(matches!(operator.mode, WindowShardMode::Serial));
    }

    #[tokio::test]
    async fn sharded_sum_merges_in_order_without_rerouting_closed_keys() {
        use super::super::{group_tests::RejectSecond, tests::CLOSE_MARK_PROBES};
        use std::sync::atomic::Ordering;

        let (mut operator, template) = window_and_record(false);
        let probe = Arc::new(WindowRouteProbe::default());
        operator.request.route_probe = Some(Arc::clone(&probe));
        let job = managed_job(16 << 20);
        let context = StreamOperatorContext::new(&job, "window", None)
            .with_output_budget(EdgeBudget::new(13, 240).unwrap());
        let rows = 32 * 11;
        let record = RecordBatch::try_new(
            template.schema(),
            vec![
                Arc::new(TimestampMicrosecondArray::from_iter_values(
                    (0..rows).map(|i| i / 32 * 10),
                )),
                Arc::new(StringArray::from_iter_values(
                    (0..rows).map(|i| format!("entity-{}", 31 - (i % 32))),
                )),
                Arc::new(Float64Array::from_iter_values(
                    (0..rows).map(|i| f64::from(i32::try_from(i).unwrap())),
                )),
            ],
        )
        .unwrap();
        let mut serial = operator.serial.replica();
        let mut output = EdgeCollector::new(operator.output_ports().to_vec());
        for worker in [&mut operator as &mut dyn StreamOperator, &mut serial] {
            worker
                .process_data("input", batch(record.clone()), &context, &mut output)
                .await
                .unwrap();
        }
        let watermark = EventTime::from_micros(100);
        let bytes = operator.serial.state.accumulator_bytes;
        let error = operator
            .on_watermark(watermark, &context, &mut RejectSecond::default())
            .await
            .unwrap_err();
        assert!(error.to_string().contains("second chunk rejected"));
        assert_eq!(operator.serial.state.next_output_sequence, 1);
        assert_eq!(operator.serial.state.accumulator_bytes, bytes);
        assert_eq!(operator.serial.state.checkpoint_marks.len(), 352);
        let WindowShardMode::Sharded(lanes) = &operator.mode else {
            panic!("sharded prefix must remain available for retry");
        };
        assert!(
            lanes
                .replicas
                .iter()
                .all(|lane| !lane.state.accumulators.is_empty())
        );
        assert_eq!(lanes.usage(&array::from_fn(|_| None)).bytes, bytes);
        serial.state.next_output_sequence = 1;
        probe.hashes.store(0, Ordering::Relaxed);
        CLOSE_MARK_PROBES.set(0);
        operator
            .on_watermark(watermark, &context, &mut output)
            .await
            .unwrap();
        let hashes = probe.hashes.load(Ordering::Relaxed);
        let probes = CLOSE_MARK_PROBES.get();
        let take = |o: &mut EdgeCollector| {
            o.drain("output")
                .into_iter()
                .map(|m| m.into_data().unwrap())
                .collect::<Vec<_>>()
        };
        let actual = take(&mut output);
        serial
            .on_watermark(watermark, &context, &mut output)
            .await
            .unwrap();
        assert_managed_output(&actual, &take(&mut output));
        let marks = &operator.serial.state.checkpoint_marks;
        assert_eq!(marks.len(), 32);
        assert!(
            serial
                .state
                .accumulators
                .keys()
                .all(|key| marks.contains_key(key))
        );
        assert_eq!(
            operator.serial.state.accumulator_bytes,
            serial.state.accumulator_bytes
        );
        assert_managed_output(
            &managed_output(&mut operator, &context).await,
            &managed_output(&mut serial, &context).await,
        );
        assert_eq!((hashes, probes), (0, 0));
    }

    #[tokio::test]
    async fn test_window_sharding_failed_close_restores_lane_state_without_debiting_budget() {
        let (mut operator, record) = window_and_record(false);
        let job = job();
        let context = StreamOperatorContext::new(&job, "window", None);
        let tiny = StreamOperatorContext::new(&job, "window", None)
            .with_output_budget(EdgeBudget::new(1, 8).unwrap());
        let mut output = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("input", batch(record), &context, &mut output)
            .await
            .unwrap();
        let bytes = operator.serial.state.accumulator_bytes;
        let watermark = EventTime::from_micros(10);
        let error = operator
            .on_watermark(watermark, &tiny, &mut output)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("byte budget"), "{error}");
        assert!(operator.serial.state.accumulators.is_empty());
        assert!(operator.serial.state.last_input_watermark.is_none());
        assert_eq!(operator.serial.state.accumulator_bytes, bytes);
        let WindowShardMode::Sharded(lanes) = &operator.mode else {
            panic!("a failed close must keep the current lanes");
        };
        let usage = lanes.usage(&array::from_fn(|_| None));
        assert_eq!(usage.rows, 1);
        assert_eq!(usage.bytes, bytes);
        assert!(output.drain("output").is_empty());

        operator
            .on_watermark(watermark, &context, &mut output)
            .await
            .unwrap();
        let delivered = output.drain("output");
        assert_eq!(delivered.len(), 1);
        let batch = delivered[0].as_data().unwrap();
        assert_eq!(batch.metadata().sequence(), 0);
        assert_eq!(batch.num_rows(), 1);
        assert_eq!(operator.serial.state.accumulator_bytes, 0);
        let WindowShardMode::Sharded(lanes) = &operator.mode else {
            panic!("a successful close must keep sharding enabled");
        };
        let usage = lanes.usage(&array::from_fn(|_| None));
        assert_eq!(usage.rows, 0);
        assert_eq!(usage.bytes, 0);
    }
}
