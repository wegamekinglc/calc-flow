//! Arrow buffering and bounded retained payloads for proven ordered streams.
//!
//! Finality remains watermark driven. Unsupported shapes, late envelopes, and
//! overlapping or unordered arrivals enter the existing general row path.

use datafusion::arrow::{
    array::{TimestampMicrosecondArray, UInt64Array},
    compute::take_record_batch,
    datatypes::DataType,
};

pub(super) use super::history::ColumnarHistory;
mod tail_gather;
use super::history::{
    RetainedHistoryAppend, RetainedRows, RetentionPolicy, SharedBatchRows, SharedRowIndex,
};
use super::kernel::{EntityRows, RecurrenceSeed, StreamKernelUpdate};
use crate::operator::rolling_metrics::{
    NumericWorkLease, RollingMetricsRecorder, RollingStage, RollingWork, RollingWorkBatch,
};
use crate::operator::sync_operator::{Emitter, SyncContext};
use crate::runtime::streaming::TaskId;
#[cfg(test)]
use crate::runtime::streaming::morsel_pool::MorselTestHooks;
use crate::runtime::streaming::morsel_pool::{
    JobMorselOwner, MorselCost, MorselLease, MorselTicket, NumericReservation,
};
use parking_lot::Mutex;

use super::{
    ActualNumericWork, Arc, Array, BTreeMap, Batch, BufferedRow, CompiledRollingSpec, EventTime,
    KeyValue, LaneProgress, LocatedPanic, NumericLaneExit, NumericLaneOutcome, NumericLaneRequest,
    NumericLaneStop, RecordBatch, Result, RollingHistories, RollingOperator, RollingStreamState,
    RowIdentity, ScalarValue, StreamCollector, StreamOperatorContext, TableBatch, VecDeque,
    chunk_output_record, closing_coordinate, concat_batches, internal_error, merge_numeric_results,
    operator_error, read_buffered_row, reconstruct_typed_state, run_numeric_lane,
};

#[derive(Clone, Default)]
pub(super) struct OrderedStreamBuffer {
    #[cfg(test)]
    pub(super) closing_coordinates_checked: usize,
    records: VecDeque<RecordBatch>,
    // Record ends checked against this operator's fixed allowed lateness.
    checked_records: usize,
    retry_records: Vec<RecordBatch>,
    last_identity: Option<Box<[u8]>>,
}

impl OrderedStreamBuffer {
    pub(super) fn records(&self) -> impl Iterator<Item = &RecordBatch> {
        self.records.iter()
    }

    pub(super) fn last_identity(&self) -> Option<Vec<u8>> {
        self.last_identity.as_deref().map(<[u8]>::to_vec)
    }

    pub(super) fn restore_pending(
        &mut self,
        records: Vec<RecordBatch>,
        last_identity: Option<Vec<u8>>,
    ) {
        self.checked_records = 0;
        for record in records.into_iter().rev() {
            self.records.push_front(record);
        }
        self.last_identity = last_identity.map(Vec::into_boxed_slice);
    }

    pub(super) fn restore_front(
        &mut self,
        records: Vec<RecordBatch>,
        last_identity: Option<Vec<u8>>,
    ) {
        for record in &records {
            if !self.retry_records.contains(record) {
                self.retry_records.push(record.clone());
            }
        }
        self.restore_pending(records, last_identity);
    }

    pub(super) fn clear(&mut self) {
        self.checked_records = 0;
        self.records.clear();
        self.retry_records.clear();
        self.last_identity = None;
    }

    pub(super) fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub(super) fn take_all(&mut self) -> Vec<RecordBatch> {
        self.checked_records = 0;
        self.last_identity = None;
        self.retry_records.clear();
        self.records.drain(..).collect()
    }

    pub(super) fn is_retry_record(&self, candidate: &RecordBatch) -> bool {
        self.retry_records.iter().any(|record| record == candidate)
    }

    pub(super) fn take_closed(
        &mut self,
        watermark: EventTime,
        compiled: &CompiledRollingSpec,
        allowed_lateness_micros: u64,
        node_id: &str,
    ) -> Result<Vec<RecordBatch>> {
        self.validate_closing_coordinates(compiled, allowed_lateness_micros, node_id)?;
        let mut closed = Vec::new();
        while let Some(record) = self.records.front() {
            let times = timestamps(record, compiled)?;
            let count = times.values().partition_point(|&time| {
                i128::from(time) + i128::from(allowed_lateness_micros)
                    <= i128::from(watermark.as_micros())
            });
            if count == 0 {
                break;
            }
            let record = self.records.pop_front().expect("front was present");
            if count == record.num_rows() {
                self.checked_records -= 1;
                closed.push(record);
            } else {
                closed.push(record.slice(0, count));
                self.records
                    .push_front(record.slice(count, record.num_rows() - count));
                break;
            }
        }
        if self.records.is_empty() {
            self.last_identity = None;
        }
        if !closed.is_empty() {
            self.retry_records.clear();
        }
        Ok(closed)
    }
    fn validate_closing_coordinates(
        &mut self,
        compiled: &CompiledRollingSpec,
        allowed_lateness_micros: u64,
        node_id: &str,
    ) -> Result<()> {
        // Check appended records before removing any part of the buffered prefix.
        for record in self.records.range(self.checked_records..) {
            #[cfg(test)]
            {
                self.closing_coordinates_checked += 1;
            }
            let times = timestamps(record, compiled)?;
            closing_coordinate(
                times.value(record.num_rows() - 1),
                allowed_lateness_micros,
                node_id,
            )?;
        }
        self.checked_records = self.records.len();
        Ok(())
    }
}

fn on_time_bounds(allowed_lateness_micros: u64, watermark: i64) -> Option<(i64, i64)> {
    let lateness = i128::from(allowed_lateness_micros);
    let max_time = i128::from(i64::MAX) - lateness;
    let min_excl = i128::from(watermark) - lateness;
    if max_time < i128::from(i64::MIN) || min_excl >= i128::from(i64::MAX) {
        return None;
    }
    let hi = i64::try_from(max_time).expect("upper bound fits i64");
    let lo = i64::try_from(min_excl + 1).unwrap_or(i64::MIN);
    (lo <= hi).then_some((lo, hi))
}

const PARALLEL_ON_TIME_MIN_ROWS: usize = 262_144;

#[allow(
    clippy::needless_bitwise_bool,
    reason = "branchless chunk checks enable SIMD vectorization across timestamps"
)]
fn slice_timestamps_in_span(times: &[i64], lo_bits: u64, span: u64) -> bool {
    let (chunks, tail) = times.as_chunks::<8>();
    for chunk in chunks {
        let ok = (chunk[0].cast_unsigned().wrapping_sub(lo_bits) <= span)
            & (chunk[1].cast_unsigned().wrapping_sub(lo_bits) <= span)
            & (chunk[2].cast_unsigned().wrapping_sub(lo_bits) <= span)
            & (chunk[3].cast_unsigned().wrapping_sub(lo_bits) <= span)
            & (chunk[4].cast_unsigned().wrapping_sub(lo_bits) <= span)
            & (chunk[5].cast_unsigned().wrapping_sub(lo_bits) <= span)
            & (chunk[6].cast_unsigned().wrapping_sub(lo_bits) <= span)
            & (chunk[7].cast_unsigned().wrapping_sub(lo_bits) <= span);
        if !ok {
            return false;
        }
    }
    tail.iter()
        .all(|&time| time.cast_unsigned().wrapping_sub(lo_bits) <= span)
}

fn timestamps_wholly_on_time(times: &[i64], allowed_lateness_micros: u64, watermark: i64) -> bool {
    if times.is_empty() {
        return true;
    }
    let Some((lo, hi)) = on_time_bounds(allowed_lateness_micros, watermark) else {
        return false;
    };
    let span = hi.abs_diff(lo);
    let lo_bits = lo.cast_unsigned();
    let workers = if times.len() >= PARALLEL_ON_TIME_MIN_ROWS {
        tokio::runtime::Handle::try_current()
            .map_or(1, |handle| handle.metrics().num_workers())
            .min(4)
    } else {
        1
    };
    if workers < 2 {
        return slice_timestamps_in_span(times, lo_bits, span);
    }
    let chunk_len = times.len().div_ceil(workers);
    std::thread::scope(|scope| {
        let mut iter = times.chunks(chunk_len);
        let first = iter.next().unwrap_or(&[]);
        let handles: Vec<_> = iter
            .map(|slice| scope.spawn(move || slice_timestamps_in_span(slice, lo_bits, span)))
            .collect();
        let first_ok = slice_timestamps_in_span(first, lo_bits, span);
        first_ok && handles.into_iter().all(|h| h.join().unwrap_or(false))
    })
}

fn timestamps<'a>(
    record: &'a RecordBatch,
    compiled: &CompiledRollingSpec,
) -> Result<&'a TimestampMicrosecondArray> {
    record
        .column(compiled.event_time_index)
        .as_any()
        .downcast_ref::<TimestampMicrosecondArray>()
        .ok_or_else(|| internal_error("validated rolling timestamp column changed type"))
}

impl RollingOperator {
    fn restore_ordered_failure(
        &mut self,
        records: Vec<RecordBatch>,
        last_identity: Option<Vec<u8>>,
        original_charge: super::budget::StateCharge,
        error: super::CalcFlowError,
        node: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<()> {
        self.state
            .owned_mut()?
            .ordered
            .restore_front(records, last_identity);
        if self.state.deferred_history {
            self.state.owned_mut()?.charge = original_charge;
            return Err(error);
        }
        if let Ok(charge) = super::budget::full_state_charge_observed(
            &self.state.buffer,
            &self.state.ordered,
            &self.state.histories,
            &self.compiled,
            node,
            observer,
        ) {
            self.state.owned_mut()?.charge = charge;
        }
        Err(error)
    }

    fn supports_ordered_buffer(&self) -> bool {
        self.compiled.kernel_plan.supports_typed_transition() && self.state.buffer.is_empty()
    }

    fn wholly_on_time(&self, record: &RecordBatch, watermark: Option<EventTime>) -> Result<bool> {
        let Some(watermark) = watermark else {
            return Ok(true);
        };
        let times = timestamps(record, &self.compiled)?;
        // Lateness precedes duplicate rejection, including duplicate late rows under Drop.
        Ok(timestamps_wholly_on_time(
            times.values(),
            self.spec.allowed_lateness_micros,
            watermark.as_micros(),
        ))
    }

    pub(super) fn buffered_order_bounds(
        &self,
        record: &RecordBatch,
        watermark: Option<EventTime>,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<Option<(Vec<u8>, Vec<u8>)>> {
        let validation = observer.map(|recorder| recorder.stage(RollingStage::InputValidation));
        let on_time = self.wholly_on_time(record, watermark)?;
        if !on_time {
            return Ok(None);
        }
        self.validate_indicator_record(record)?;
        drop(validation);
        self.compiled
            .kernel_plan
            .ordered_stream_bounds(record, &self.name, observer)
    }

    pub(super) fn try_buffer_ordered(
        &mut self,
        table: &TableBatch,
        watermark: Option<EventTime>,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<bool> {
        let _stage = observer.map(|recorder| recorder.stage(RollingStage::OrderingProof));
        if !self.supports_ordered_buffer() {
            return Ok(false);
        }
        let mut last = self.state.ordered.last_identity.clone();
        let mut prepared = Vec::new();
        for record in table
            .batches()
            .iter()
            .filter(|record| record.num_rows() != 0)
        {
            let Some((first, end)) = self.buffered_order_bounds(record, watermark, observer)?
            else {
                return Ok(false);
            };
            if self.state.ordered.is_retry_record(record) {
                // A rejected emission restores its records for retry. Reoffering
                // one of those exact records is idempotent; it is not new state.
                continue;
            }
            if last
                .as_deref()
                .is_some_and(|previous| previous >= first.as_slice())
            {
                return Ok(false);
            }
            prepared.push(record.clone());
            last = Some(end.into_boxed_slice());
        }
        let Some(incoming) =
            super::budget::ordered_buffer_charge(prepared.iter(), &self.compiled, &self.name)?
        else {
            return Ok(false);
        };
        let next_charge = self.state.charge.checked_add(incoming, &self.name)?;
        self.check_state_budget(next_charge, &self.name)?;
        self.state.owned_mut()?.ordered.records.extend(prepared);
        self.state.owned_mut()?.ordered.last_identity = last;
        self.state.owned_mut()?.charge = next_charge;
        Ok(true)
    }

    pub(super) fn materialize_ordered_buffer(
        &mut self,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<()> {
        let materialized = self.prepare_ordered_buffer(observer)?;
        let old_charge = super::budget::ordered_buffer_charge(
            self.state.ordered.records.iter(),
            &self.compiled,
            &self.name,
        )?
        .expect("ordered buffer contains chargeable records");
        let next_charge = self.state.charge.checked_sub(old_charge)?.checked_add(
            super::budget::buffered_charge(materialized.values(), &self.name)?,
            &self.name,
        )?;
        self.check_state_budget(next_charge, &self.name)?;
        self.state.owned_mut()?.buffer.extend(materialized);
        self.state.owned_mut()?.ordered.clear();
        self.state.owned_mut()?.charge = next_charge;
        Ok(())
    }

    pub(super) fn prepare_ordered_buffer(
        &self,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<BTreeMap<RowIdentity, BufferedRow>> {
        let _stage = observer.map(|recorder| recorder.stage(RollingStage::InputValidation));
        let mut work = RollingWorkBatch::new(observer);
        let mut materialized = BTreeMap::new();
        for record in &self.state.ordered.records {
            for index in 0..record.num_rows() {
                let row = read_buffered_row(record, index, &self.compiled, &self.name)?;
                work.add(RollingWork::ScalarValueConversions, record.num_columns());
                materialized.insert(row.identity.clone(), row);
            }
        }
        Ok(materialized)
    }

    fn ensure_ordered_kernel_state(
        &mut self,
        input: &RecordBatch,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
        can_defer: bool,
    ) -> Result<()> {
        if self.state.committed_kernel().is_none() {
            let _stage = observer.map(|recorder| recorder.stage(RollingStage::StatePreparation));
            self.materialize_histories_with_charge(node_id, observer)?;
            let mut restored = reconstruct_typed_state(
                &self.state.histories,
                &self.compiled,
                &input.schema(),
                node_id,
            )?;
            restored.configure_deferred_durations(&self.compiled.kernel_plan, can_defer);
            self.state.owned_mut()?.typed_kernel_state = Some(Box::new(restored));
        }
        Ok(())
    }

    fn assemble_chunked_output_batches(
        input: &RecordBatch,
        chunks: super::kernel::ChunkedColumns,
        schema: &Arc<datafusion::arrow::datatypes::Schema>,
        operator_id: &str,
        sequence: u64,
        budget: crate::EdgeBudget,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<(Vec<Batch>, u64)> {
        let arrow_stage = observer.map(|recorder| recorder.stage(RollingStage::ArrowOutput));
        let mut records = Vec::with_capacity(chunks.len());
        let mut total_rows = 0_usize;
        for (range, cols) in chunks {
            let len = range.len();
            total_rows += len;
            let columns: Vec<_> = input
                .columns()
                .iter()
                .map(|c| c.slice(range.start, len))
                .chain(cols)
                .collect();
            records.push(
                RecordBatch::try_new(Arc::clone(schema), columns)
                    .map_err(|error| operator_error(operator_id, &error.to_string()))?,
            );
        }
        if let Some(recorder) = observer {
            recorder.add(RollingWork::OutputRowsPrepared, total_rows);
        }
        drop(arrow_stage);
        let _stage = observer.map(|recorder| recorder.stage(RollingStage::BudgetPreparation));
        let batches =
            Self::pack_sliced_output_records(records, total_rows, operator_id, sequence, budget)?;
        let count = u64::try_from(batches.len())
            .map_err(|_| operator_error(operator_id, "output chunk count overflowed"))?;
        if let Some(recorder) = observer {
            recorder.add(RollingWork::OutputChunksPrepared, batches.len());
        }
        let next_sequence = sequence
            .checked_add(count)
            .ok_or_else(|| operator_error(operator_id, "output sequence overflowed"))?;
        Ok((batches, next_sequence))
    }

    fn pack_records_individually(
        records: Vec<RecordBatch>,
        operator_id: &str,
        mut seq: u64,
        budget: crate::EdgeBudget,
    ) -> Result<Vec<Batch>> {
        let mut out = Vec::new();
        for record in records {
            let part = chunk_output_record(&record, operator_id, seq, budget)?;
            let count = u64::try_from(part.len())
                .map_err(|_| operator_error(operator_id, "output chunk count overflowed"))?;
            seq = seq
                .checked_add(count)
                .ok_or_else(|| operator_error(operator_id, "output sequence overflowed"))?;
            out.extend(part);
        }
        Ok(out)
    }

    fn pack_sliced_output_records(
        records: Vec<RecordBatch>,
        total_rows: usize,
        operator_id: &str,
        sequence: u64,
        budget: crate::EdgeBudget,
    ) -> Result<Vec<Batch>> {
        if total_rows == 0 {
            return Ok(Vec::new());
        }
        if total_rows <= budget.max_rows {
            let metadata = crate::BatchMetadata::new(operator_id, sequence, BTreeMap::new())?;
            let combined = Batch::table(records.clone(), metadata)?;
            if combined.estimated_bytes()? <= budget.max_bytes {
                return Ok(vec![combined]);
            }
        }
        Self::pack_records_individually(records, operator_id, sequence, budget)
    }

    fn ordered_output_chunks(
        input: &RecordBatch,
        update: &mut StreamKernelUpdate,
        context: &StreamOperatorContext<'_>,
        output_ports: &[super::Port],
        sequence: u64,
    ) -> Result<(Vec<Batch>, u64)> {
        let observer = context.rolling_metrics();
        let schema = output_ports[0]
            .schema()
            .expect("rolling output has an exact schema");
        if let Some(chunks) = update.take_chunked_columns() {
            return Self::assemble_chunked_output_batches(
                input,
                chunks,
                schema,
                context.operator_id(),
                sequence,
                context.output_budget(),
                observer,
            );
        }
        let arrow_stage = observer.map(|recorder| recorder.stage(RollingStage::ArrowOutput));
        let columns = input
            .columns()
            .iter()
            .cloned()
            .chain(update.take_columns())
            .collect();
        let record = RecordBatch::try_new(Arc::clone(schema), columns)
            .map_err(|error| operator_error(context.operator_id(), &error.to_string()))?;
        if let Some(recorder) = observer {
            recorder.add(RollingWork::OutputRowsPrepared, record.num_rows());
        }
        drop(arrow_stage);
        let _stage = observer.map(|recorder| recorder.stage(RollingStage::BudgetPreparation));
        let batches = chunk_output_record(
            &record,
            context.operator_id(),
            sequence,
            context.output_budget(),
        )?;
        let count = u64::try_from(batches.len())
            .map_err(|_| operator_error(context.operator_id(), "output chunk count overflowed"))?;
        if let Some(recorder) = observer {
            recorder.add(RollingWork::OutputChunksPrepared, batches.len());
        }
        let next_sequence = sequence
            .checked_add(count)
            .ok_or_else(|| operator_error(context.operator_id(), "output sequence overflowed"))?;
        Ok((batches, next_sequence))
    }

    fn can_defer_ordered_history(&self, checkpointing: bool) -> bool {
        if self.compiled.kernel_plan.supports_slab() && self.state.histories.by_entity.is_empty() {
            return true;
        }
        self.state.committed_kernel().is_none()
            && self.state.histories.by_entity.is_empty()
            && !checkpointing
            && self.compiled.kernel_plan.supports_deferred_history()
    }

    async fn prepare_ordered_output<'a>(
        &'a mut self,
        input: &RecordBatch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<PreparedOrderedOutput<'a>> {
        let observer = context.rolling_metrics();
        let can_defer = self.can_defer_ordered_history(context.job().checkpointing());
        self.ensure_ordered_kernel_state(input, context.operator_id(), observer, can_defer)?;
        let defer_history = self.state.deferred_history || can_defer;
        let update = self
            .prepare_ordered_update(input, context, defer_history)
            .await?;
        let mut prepared =
            PreparedOrderedOutput::new(update, self.state.owned_mut()?, defer_history);
        prepared.prepare_history(input, &self.compiled, context.operator_id(), observer)?;
        let sequence = prepared.state.next_output_sequence;
        let (batches, next_sequence) = Self::ordered_output_chunks(
            input,
            prepared.update_mut(),
            context,
            &self.output_ports,
            sequence,
        )?;
        prepared.batches = batches;
        prepared.next_sequence = next_sequence;
        Ok(prepared)
    }

    fn prepare_ordered_update_in_place(
        &mut self,
        input: &RecordBatch,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
        allow_in_place: bool,
    ) -> Option<Result<StreamKernelUpdate>> {
        let plan = &self.compiled.kernel_plan;
        if !allow_in_place || !plan.supports_inplace_ordered_stream(input) {
            return None;
        }
        let state = match self.state.owned_mut() {
            Ok(state) => state,
            Err(error) => return Some(Err(error)),
        };
        let update = plan.prepare_ordered_stream_in_place(
            state
                .typed_kernel_state
                .as_deref_mut()
                .expect("state initialized above"),
            input,
            node_id,
            observer,
        );
        if matches!(&update, Ok(None)) {
            return None;
        }
        let mut work = RollingWorkBatch::new(observer);
        work.add(RollingWork::ParallelFallbackSmallBatch, 1);
        work.add(RollingWork::NumericSerialCalls, 1);
        drop(work);
        Some(update.map(|update| update.expect("in-place update was checked above")))
    }

    fn slab_state(
        &mut self,
    ) -> Result<
        Option<(
            &super::kernel::RollingKernelPlan,
            &mut super::kernel::RollingKernelState,
        )>,
    > {
        let plan = &self.compiled.kernel_plan;
        let prior = self
            .state
            .typed_kernel_state
            .as_deref()
            .expect("state initialized above");
        if !plan.can_use_slab(prior) {
            return Ok(None);
        }
        let state = self
            .state
            .owned_mut()?
            .typed_kernel_state
            .as_deref_mut()
            .expect("state initialized above");
        Ok(Some((plan, state)))
    }

    fn select_ordered_morsel_pool<'a>(
        &self,
        input: &RecordBatch,
        context: &'a StreamOperatorContext<'a>,
    ) -> std::result::Result<(&'a JobMorselOwner, usize), RollingWork> {
        let Some(owner) = context.job().morsel_owner() else {
            return Err(RollingWork::ParallelFallbackNoWorkClient);
        };
        if let Some(reason) = self.compiled.kernel_plan.entity_parallel_fallback(input) {
            return Err(reason);
        }
        let cpus = owner.parallelism(context.job().runtime_morsel_worker_count());
        if cpus < 2 {
            return Err(RollingWork::ParallelFallbackCpuLimit);
        }
        Ok((owner, cpus))
    }

    async fn run_parallel_ordered_update(
        &self,
        owner: &JobMorselOwner,
        cpus: usize,
        input: &RecordBatch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<StreamKernelUpdate> {
        let observer = context.rolling_metrics();
        let prior = self
            .state
            .typed_kernel_state
            .as_deref()
            .expect("state initialized above");
        let prepared = self.compiled.kernel_plan.prepare_ordered_stream_inputs(
            prior,
            input,
            context.operator_id(),
            observer,
        )?;
        let prepared = match prepared.qualify_parallel(cpus) {
            Ok(prepared) => prepared,
            Err((prepared, reason)) => {
                note_rolling_work(observer, reason);
                return prepared.finish_serial(observer);
            }
        };
        let Some(reservation) =
            reserve_ordered_morsels(owner, input.num_rows(), &prepared, observer)
        else {
            return prepared.finish_serial(observer);
        };
        dispatch_ordered_morsels(owner, prepared, reservation, context).await
    }

    async fn prepare_ordered_update(
        &mut self,
        input: &RecordBatch,
        context: &StreamOperatorContext<'_>,
        defer_history: bool,
    ) -> Result<StreamKernelUpdate> {
        let observer = context.rolling_metrics();
        let node_id = context.operator_id();
        if let Some((plan, state)) = self.slab_state()? {
            return plan.prepare_managed_slab(state, input, context).await;
        }
        if let Some(update) = self.prepare_ordered_update_in_place(
            input,
            node_id,
            observer,
            defer_history && !context.job().checkpointing(),
        ) {
            return update;
        }
        match self.select_ordered_morsel_pool(input, context) {
            Ok((owner, cpus)) => {
                self.run_parallel_ordered_update(owner, cpus, input, context)
                    .await
            }
            Err(reason) => self.serial_ordered_update(input, node_id, observer, reason),
        }
    }

    fn serial_ordered_update(
        &self,
        input: &RecordBatch,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
        reason: RollingWork,
    ) -> Result<StreamKernelUpdate> {
        let mut work = RollingWorkBatch::new(observer);
        work.add(reason, 1);
        work.add(RollingWork::NumericSerialCalls, 1);
        self.compiled
            .kernel_plan
            .prepare_ordered_stream_with_history(
                self.state
                    .typed_kernel_state
                    .as_deref()
                    .expect("state initialized above"),
                input,
                Some(&self.state.histories),
                node_id,
                observer,
            )
    }

    fn prepare_ordered_update_sync(
        &mut self,
        input: &RecordBatch,
        context: &SyncContext<'_>,
        defer_history: bool,
    ) -> Result<StreamKernelUpdate> {
        let node_id = context.operator_id();
        let observer = context.rolling_metrics();
        if let Some((plan, state)) = self.slab_state()? {
            return plan.prepare_slab_ordered_stream(state, input, node_id, observer);
        }
        if let Some(update) = self.prepare_ordered_update_in_place(
            input,
            node_id,
            observer,
            defer_history && !context.checkpointing(),
        ) {
            return update;
        }
        self.serial_ordered_update(
            input,
            node_id,
            observer,
            RollingWork::ParallelFallbackNoWorkClient,
        )
    }

    fn prepare_ordered_output_sync<'a>(
        &'a mut self,
        input: &RecordBatch,
        context: &SyncContext<'_>,
    ) -> Result<PreparedOrderedOutput<'a>> {
        let observer = context.rolling_metrics();
        let can_defer = self.can_defer_ordered_history(context.checkpointing());
        self.ensure_ordered_kernel_state(input, context.operator_id(), observer, can_defer)?;
        let defer_history = self.state.deferred_history || can_defer;
        let update = self.prepare_ordered_update_sync(input, context, defer_history)?;
        let mut prepared =
            PreparedOrderedOutput::new(update, self.state.owned_mut()?, defer_history);
        prepared.prepare_history(input, &self.compiled, context.operator_id(), observer)?;
        let sequence = prepared.state.next_output_sequence;
        let (batches, next_sequence) = Self::ordered_output_chunks_sync(
            input,
            prepared.update_mut(),
            context,
            &self.output_ports,
            sequence,
        )?;
        prepared.batches = batches;
        prepared.next_sequence = next_sequence;
        Ok(prepared)
    }

    fn ordered_output_chunks_sync(
        input: &RecordBatch,
        update: &mut StreamKernelUpdate,
        context: &SyncContext<'_>,
        output_ports: &[super::Port],
        sequence: u64,
    ) -> Result<(Vec<Batch>, u64)> {
        let observer = context.rolling_metrics();
        let schema = output_ports[0]
            .schema()
            .expect("rolling output has an exact schema");
        if let Some(chunks) = update.take_chunked_columns() {
            return Self::assemble_chunked_output_batches(
                input,
                chunks,
                schema,
                context.operator_id(),
                sequence,
                context.output_budget(),
                observer,
            );
        }
        let arrow_stage = observer.map(|recorder| recorder.stage(RollingStage::ArrowOutput));
        let columns = input
            .columns()
            .iter()
            .cloned()
            .chain(update.take_columns())
            .collect();
        let record = RecordBatch::try_new(Arc::clone(schema), columns)
            .map_err(|error| operator_error(context.operator_id(), &error.to_string()))?;
        if let Some(recorder) = observer {
            recorder.add(RollingWork::OutputRowsPrepared, record.num_rows());
        }
        drop(arrow_stage);
        let _stage = observer.map(|recorder| recorder.stage(RollingStage::BudgetPreparation));
        let batches = chunk_output_record(
            &record,
            context.operator_id(),
            sequence,
            context.output_budget(),
        )?;
        let count = u64::try_from(batches.len())
            .map_err(|_| operator_error(context.operator_id(), "output chunk count overflowed"))?;
        if let Some(recorder) = observer {
            recorder.add(RollingWork::OutputChunksPrepared, batches.len());
        }
        let next_sequence = sequence
            .checked_add(count)
            .ok_or_else(|| operator_error(context.operator_id(), "output sequence overflowed"))?;
        Ok((batches, next_sequence))
    }

    pub(super) fn emit_ordered_sync(
        &mut self,
        records: Vec<RecordBatch>,
        last_identity: Option<Vec<u8>>,
        context: &SyncContext<'_>,
        output: &mut Emitter,
    ) -> Result<()> {
        let removed = self.ordered_buffer_removal_charge(&records, context.operator_id())?;
        self.emit_ordered_with_removed_charge_sync(records, last_identity, removed, context, output)
    }

    fn emit_ordered_with_removed_charge_sync(
        &mut self,
        records: Vec<RecordBatch>,
        last_identity: Option<Vec<u8>>,
        removed: super::budget::StateCharge,
        context: &SyncContext<'_>,
        output: &mut Emitter,
    ) -> Result<()> {
        let original_charge = self.state.charge;
        let observer = context.rolling_metrics();
        match self.emit_ordered_inner_sync(&records, removed, context, output) {
            Ok(()) => Ok(()),
            Err(failure) if failure.restore => self.restore_ordered_failure(
                records,
                last_identity,
                original_charge,
                failure.error,
                context.operator_id(),
                observer,
            ),
            Err(failure) => Err(failure.error),
        }
    }

    fn emit_ordered_inner_sync(
        &mut self,
        records: &[RecordBatch],
        removed: super::budget::StateCharge,
        context: &SyncContext<'_>,
        output: &mut Emitter,
    ) -> std::result::Result<(), OrderedEmitError> {
        let observer = context.rolling_metrics();
        let input = {
            let _stage = observer.map(|recorder| recorder.stage(RollingStage::ArrowOutput));
            combine_ordered_records(records, context.operator_id())?
        };
        let Some(input) = input else {
            return Ok(());
        };
        let state_budget = self.state_budget;
        let mut prepared = self.prepare_ordered_output_sync(&input, context)?;
        let (current_charge, next_charge) =
            prepared.projected_charge(removed, &state_budget, context.operator_id(), observer)?;
        prepared.state.charge = current_charge;
        let defer_history = prepared.defer_history || prepared.state.deferred_history;
        if let Err(error) = Self::deliver_ordered_batches_sync(&mut prepared, output) {
            return Err(OrderedEmitError {
                error,
                restore: defer_history,
            });
        }
        let _stage = observer.map(|recorder| recorder.stage(RollingStage::HistoryMaintenance));
        prepared.commit(next_charge);
        Ok(())
    }

    fn deliver_ordered_batches_sync(
        prepared: &mut PreparedOrderedOutput<'_>,
        output: &mut Emitter,
    ) -> Result<()> {
        for batch in std::mem::take(&mut prepared.batches) {
            output.emit(0, batch)?;
        }
        Ok(())
    }

    pub(super) fn emit_slab_rows_sync(
        &mut self,
        rows: &[BufferedRow],
        context: &SyncContext<'_>,
        output: &mut Emitter,
    ) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let record = self.slab_input_record(rows, context.operator_id())?;
        let removed = super::budget::buffered_charge(rows.iter(), context.operator_id())?;
        self.emit_ordered_with_removed_charge_sync(vec![record], None, removed, context, output)
    }

    fn ordered_buffer_removal_charge(
        &self,
        records: &[RecordBatch],
        node: &str,
    ) -> Result<super::budget::StateCharge> {
        super::budget::ordered_buffer_charge(records.iter(), &self.compiled, node)?
            .ok_or_else(|| internal_error("ordered rolling state has unsupported state charge"))
    }

    pub(super) async fn emit_slab_rows(
        &mut self,
        rows: Vec<BufferedRow>,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        let record = self.slab_input_record(&rows, context.operator_id())?;
        let removed = super::budget::buffered_charge(rows.iter(), context.operator_id())?;
        self.emit_ordered_with_removed_charge(vec![record], None, removed, context, output)
            .await
    }

    pub(super) fn slab_input_record(
        &self,
        rows: &[BufferedRow],
        node_id: &str,
    ) -> Result<RecordBatch> {
        let schema = self.input_ports[0]
            .schema()
            .expect("rolling input has an exact schema");
        let columns = (0..rows[0].values.len())
            .map(|index| {
                ScalarValue::iter_to_array(rows.iter().map(|row| row.values[index].clone()))
                    .map_err(|error| operator_error(node_id, &error.to_string()))
            })
            .collect::<Result<Vec<_>>>()?;
        RecordBatch::try_new(Arc::clone(schema), columns)
            .map_err(|error| operator_error(node_id, &error.to_string()))
    }

    pub(super) async fn emit_ordered(
        &mut self,
        records: Vec<RecordBatch>,
        last_identity: Option<Vec<u8>>,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        let removed = self.ordered_buffer_removal_charge(&records, context.operator_id())?;
        self.emit_ordered_with_removed_charge(records, last_identity, removed, context, output)
            .await
    }

    async fn emit_ordered_with_removed_charge(
        &mut self,
        records: Vec<RecordBatch>,
        last_identity: Option<Vec<u8>>,
        removed: super::budget::StateCharge,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        let original_charge = self.state.charge;
        let observer = context.rolling_metrics();
        match self
            .emit_ordered_inner(&records, removed, context, output)
            .await
        {
            Ok(()) => Ok(()),
            Err(failure) if failure.restore => self.restore_ordered_failure(
                records,
                last_identity,
                original_charge,
                failure.error,
                context.operator_id(),
                observer,
            ),
            Err(failure) => Err(failure.error),
        }
    }

    async fn emit_ordered_inner(
        &mut self,
        records: &[RecordBatch],
        removed: super::budget::StateCharge,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> std::result::Result<(), OrderedEmitError> {
        let observer = context.rolling_metrics();
        let input = {
            let _stage = observer.map(|recorder| recorder.stage(RollingStage::ArrowOutput));
            combine_ordered_records(records, context.operator_id())?
        };
        let Some(input) = input else {
            return Ok(());
        };
        let state_budget = self.state_budget;
        let mut prepared = self.prepare_ordered_output(&input, context).await?;
        let (current_charge, next_charge) =
            prepared.projected_charge(removed, &state_budget, context.operator_id(), observer)?;
        prepared.state.charge = current_charge;
        let defer_history = prepared.defer_history || prepared.state.deferred_history;
        if let Err(error) = Self::deliver_ordered_batches(&mut prepared, output).await {
            return Err(OrderedEmitError {
                error,
                restore: defer_history,
            });
        }
        let _stage = observer.map(|recorder| recorder.stage(RollingStage::HistoryMaintenance));
        prepared.commit(next_charge);
        Ok(())
    }

    async fn deliver_ordered_batches(
        prepared: &mut PreparedOrderedOutput<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        for batch in std::mem::take(&mut prepared.batches) {
            output.emit("output", batch).await?;
        }
        Ok(())
    }
}

struct NumericMorselMetrics {
    state: Mutex<NumericMorselMetricState>,
}

struct NumericMorselMetricState {
    lease: Option<NumericWorkLease>,
    remaining: usize,
    launched: usize,
    sealed: bool,
    rows: u64,
    overflowed: bool,
}

impl NumericMorselMetrics {
    fn new(observer: Option<&RollingMetricsRecorder>, remaining: usize) -> Self {
        Self {
            state: Mutex::new(NumericMorselMetricState {
                lease: observer.and_then(|recorder| recorder.numeric_lease(1)),
                remaining,
                launched: 0,
                sealed: false,
                rows: 0,
                overflowed: false,
            }),
        }
    }

    fn launched(&self) {
        let mut state = self.state.lock();
        if let Some(launched) = state.launched.checked_add(1) {
            state.launched = launched;
        } else {
            state.overflowed = true;
        }
    }

    fn complete(&self, work: ActualNumericWork) {
        let mut state = self.state.lock();
        assert!(state.remaining > 0, "numeric morsel settled twice");
        state.remaining -= 1;
        if let Some(rows) = state.rows.checked_add(work.numeric_rows) {
            state.rows = rows;
        } else {
            state.rows = 0;
            state.overflowed = true;
        }
        state.overflowed |= work.overflowed;
        Self::settle(&mut state);
    }

    fn seal(&self) {
        let mut state = self.state.lock();
        state.sealed = true;
        Self::settle(&mut state);
    }

    fn settle(state: &mut NumericMorselMetricState) {
        if !state.sealed || state.remaining != 0 {
            return;
        }
        let Some(lease) = state.lease.take() else {
            return;
        };
        let lanes = u64::try_from(state.launched).ok();
        state.overflowed |= lanes.is_none();
        lease.settle(state.rows, lanes.unwrap_or(0), state.overflowed);
    }
}

pub(super) trait OrderedMorsel: Send + 'static {
    type Output: Send + 'static;

    fn row_count(&self) -> usize;

    fn run(
        self,
        lease: &MorselLease,
        progress: &mut LaneProgress,
    ) -> std::result::Result<Self::Output, NumericLaneStop>;
}

impl OrderedMorsel for NumericLaneRequest {
    type Output = super::kernel::entity_parallel::NumericLaneResult;

    fn row_count(&self) -> usize {
        self.row_count()
    }

    fn run(
        self,
        lease: &MorselLease,
        progress: &mut LaneProgress,
    ) -> std::result::Result<Self::Output, NumericLaneStop> {
        run_numeric_lane(self, lease, progress)
    }
}

struct NumericMorselInput<Q> {
    request: Option<Q>,
    cost: MorselCost,
    metrics: Arc<NumericMorselMetrics>,
    completed: bool,
    #[cfg(test)]
    lane: usize,
    #[cfg(test)]
    hooks: MorselTestHooks,
}

impl<Q: OrderedMorsel> NumericMorselInput<Q> {
    fn execute(mut self, lease: &MorselLease) -> NumericLaneExit<Q::Output> {
        let request = self
            .request
            .take()
            .expect("numeric morsel owns one request");
        let mut progress = LaneProgress::default();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            #[cfg(test)]
            if let Some(hook) = &self.hooks.before_run {
                hook(self.lane);
            }
            let result = request.run(lease, &mut progress);
            #[cfg(test)]
            if let Some(hook) = &self.hooks.after_run {
                hook(self.lane);
            }
            result
        }));
        let outcome = match result {
            Ok(Ok(result)) => NumericLaneOutcome::Complete(result),
            Ok(Err(NumericLaneStop::Ordinary(error))) => NumericLaneOutcome::OrdinaryError(error),
            Ok(Err(NumericLaneStop::Cancelled)) => NumericLaneOutcome::Cancelled,
            Err(payload) => NumericLaneOutcome::Panicked(LocatedPanic {
                site: progress.active_site,
                payload,
            }),
        };
        let exit = NumericLaneExit {
            outcome,
            work: progress.work,
        };
        self.completed = true;
        self.metrics.complete(exit.work);
        exit
    }
}

impl<Q> Drop for NumericMorselInput<Q> {
    fn drop(&mut self) {
        if !self.completed {
            self.completed = true;
            self.metrics.complete(ActualNumericWork::default());
        }
    }
}

struct NumericMorselGroup<Q: OrderedMorsel> {
    pending: VecDeque<NumericMorselInput<Q>>,
    tickets: VecDeque<MorselTicket<NumericLaneExit<Q::Output>>>,
    cancellations: VecDeque<MorselTicket<NumericLaneExit<Q::Output>>>,
    consumed: Vec<Result<NumericLaneExit<Q::Output>>>,
    metrics: Arc<NumericMorselMetrics>,
    owner: JobMorselOwner,
    task_id: TaskId,
    task_name: String,
    observed: bool,
    reservation: Arc<NumericReservation>,
}

impl<Q: OrderedMorsel> NumericMorselGroup<Q> {
    fn new(
        requests: Vec<Q>,
        reservation: Arc<NumericReservation>,
        observer: Option<&RollingMetricsRecorder>,
        owner: &JobMorselOwner,
        task_id: TaskId,
        task_name: String,
        #[cfg(test)] hooks: &MorselTestHooks,
    ) -> Self {
        let lanes = requests.len();
        let metrics = Arc::new(NumericMorselMetrics::new(observer, lanes));
        let base = reservation.bytes / lanes;
        let remainder = reservation.bytes % lanes;
        let pending = requests
            .into_iter()
            .enumerate()
            .map(|(lane, request)| NumericMorselInput {
                cost: MorselCost {
                    rows: request.row_count(),
                    scratch_bytes: base + usize::from(lane < remainder),
                    output_bytes: 0,
                },
                request: Some(request),
                metrics: Arc::clone(&metrics),
                completed: false,
                #[cfg(test)]
                lane,
                #[cfg(test)]
                hooks: hooks.clone(),
            })
            .collect();
        Self {
            pending,
            tickets: VecDeque::with_capacity(lanes),
            cancellations: VecDeque::with_capacity(lanes),
            consumed: Vec::with_capacity(lanes),
            metrics,
            owner: owner.clone(),
            task_id,
            task_name,
            observed: false,
            reservation,
        }
    }

    fn cancel(&self) {
        for ticket in &self.cancellations {
            ticket.cancel();
        }
    }

    async fn join_next(&mut self) -> Result<bool> {
        let Some(ticket) = self.tickets.pop_front() else {
            return Ok(false);
        };
        match ticket.join_async().await {
            Ok(exit) => {
                self.cancellations.pop_front();
                self.consumed.push(Ok(exit));
                Ok(true)
            }
            Err(error) => {
                self.cancellations.pop_front();
                let primary = self.consumed.len();
                self.consumed.push(Err(error));
                for ticket in std::mem::take(&mut self.tickets) {
                    ticket.cancel();
                    let result = ticket.join_async().await;
                    self.cancellations.pop_front();
                    self.consumed.push(result);
                }
                self.cancellations.clear();
                self.observed = true;
                let Err(error) = self.consumed.remove(primary) else {
                    unreachable!("the primary ticket error remains owned until return")
                };
                Err(error)
            }
        }
    }

    async fn join(&mut self) -> Result<NumericMorselExits<Q::Output>> {
        self.metrics.seal();
        while self.join_next().await? {}
        self.observed = true;
        Ok(NumericMorselExits {
            _reservation: Arc::clone(&self.reservation),
            exits: self
                .consumed
                .drain(..)
                .map(|result| result.expect("a successful join contains no ticket error"))
                .collect(),
            owner: self.owner.clone(),
            task_id: self.task_id,
            task_name: self.task_name.clone(),
        })
    }
}

impl<Q: OrderedMorsel> Drop for NumericMorselGroup<Q> {
    fn drop(&mut self) {
        self.cancel();
        self.metrics.seal();
        let task_id = self.task_id;
        let consumed = std::mem::take(&mut self.consumed);
        self.owner
            .retain_results(consumed, task_id, self.task_name.as_str(), move |result| {
                abandoned_lane_failure(result, task_id)
            });
        if self.observed {
            return;
        }
        let tickets = std::mem::take(&mut self.cancellations);
        self.tickets.clear();
        // Abandoned tickets can retain completed lane output until the job drains.
        self.owner.retain_abandoned(
            tickets.into(),
            task_id,
            self.task_name.clone(),
            Some(Arc::clone(&self.reservation)),
            move |result| abandoned_lane_failure(result, task_id),
        );
    }
}

pub(super) struct NumericMorselExits<T: Send + 'static> {
    exits: Vec<NumericLaneExit<T>>,
    _reservation: Arc<NumericReservation>,
    owner: JobMorselOwner,
    task_id: TaskId,
    task_name: String,
}

impl<T: Send + 'static> NumericMorselExits<T> {
    pub(super) fn as_mut_slice(&mut self) -> &mut [NumericLaneExit<T>] {
        &mut self.exits
    }
}

impl<T: Send + 'static> Drop for NumericMorselExits<T> {
    fn drop(&mut self) {
        let exits = std::mem::take(&mut self.exits);
        let task_id = self.task_id;
        self.owner.retain_results(
            exits.into_iter().map(Ok).collect(),
            task_id,
            self.task_name.as_str(),
            move |result| abandoned_lane_failure(result, task_id),
        );
    }
}

fn abandoned_lane_failure<T>(
    result: Result<NumericLaneExit<T>>,
    task_id: TaskId,
) -> Option<super::CalcFlowError> {
    let error = match result {
        Ok(exit) => match exit.outcome {
            NumericLaneOutcome::OrdinaryError(error) => error.error,
            NumericLaneOutcome::Panicked(panic) => super::CalcFlowError::TaskPanicked {
                task_id: task_id.as_u64(),
                message: crate::runtime::streaming::failure::panic_message(panic.payload.as_ref()),
            },
            NumericLaneOutcome::Complete(_)
            | NumericLaneOutcome::Cancelled
            | NumericLaneOutcome::Consumed => return None,
        },
        Err(super::CalcFlowError::Cancelled { .. }) => return None,
        Err(super::CalcFlowError::TaskPanicked { message, .. }) => {
            super::CalcFlowError::TaskPanicked {
                task_id: task_id.as_u64(),
                message,
            }
        }
        Err(error) => error,
    };
    Some(error)
}

fn note_rolling_work(observer: Option<&RollingMetricsRecorder>, reason: RollingWork) {
    if let Some(recorder) = observer {
        recorder.add(reason, 1);
    }
}

fn reserve_ordered_morsels(
    owner: &JobMorselOwner,
    rows: usize,
    prepared: &super::kernel::entity_parallel::EligibleOrderedKernel<'_>,
    observer: Option<&RollingMetricsRecorder>,
) -> Option<Arc<NumericReservation>> {
    let Some(bytes) = prepared
        .scratch()
        .accounted_bytes()
        .filter(|bytes| owner.admits(rows, *bytes))
    else {
        note_rolling_work(
            observer,
            RollingWork::ParallelFallbackScratchUnrepresentable,
        );
        return None;
    };
    let Some(reservation) = owner.reserve_numeric(rows, bytes) else {
        note_rolling_work(observer, RollingWork::ParallelFallbackOwnerBusy);
        return None;
    };
    Some(reservation)
}

async fn dispatch_ordered_morsels(
    owner: &JobMorselOwner,
    prepared: super::kernel::entity_parallel::EligibleOrderedKernel<'_>,
    reservation: Arc<NumericReservation>,
    context: &StreamOperatorContext<'_>,
) -> Result<StreamKernelUpdate> {
    let observer = context.rolling_metrics();
    let (seed, requests) = match prepared.split() {
        Ok(parts) => parts,
        Err(prepared) => {
            note_rolling_work(observer, RollingWork::ParallelFallbackLanePartitionRejected);
            return prepared.finish_serial(observer);
        }
    };
    let stage = observer.map(|recorder| recorder.stage(RollingStage::NumericUpdate));
    let Some(task_id) = context.task_id() else {
        return Err(internal_error(
            "managed rolling morsels require a supervised task identity",
        ));
    };
    let task_name = format!("operator:{}", context.operator_id());
    let mut exits =
        run_ordered_morsels(owner, requests, reservation, observer, task_id, task_name).await?;
    drop(stage);
    let _stage = observer.map(|recorder| recorder.stage(RollingStage::ArrowOutput));
    merge_numeric_results(
        seed,
        exits.as_mut_slice(),
        &context.job().job_id().to_string(),
    )
}

pub(super) async fn run_ordered_morsels<Q: OrderedMorsel>(
    owner: &JobMorselOwner,
    requests: Vec<Q>,
    reservation: Arc<NumericReservation>,
    observer: Option<&RollingMetricsRecorder>,
    task_id: TaskId,
    task_name: String,
) -> Result<NumericMorselExits<Q::Output>> {
    let client = owner.client()?;
    let mut group = NumericMorselGroup::new(
        requests,
        reservation,
        observer,
        owner,
        task_id,
        task_name,
        #[cfg(test)]
        &owner.hooks(),
    );
    while let Some(input) = group.pending.pop_front() {
        #[cfg(test)]
        assert!(
            input.lane != 1 || !input.hooks.panic_before_second_launch,
            "injected partial numeric launch"
        );
        let cost = input.cost;
        match client
            .submit_async(input, cost, |input, lease| Ok(input.execute(lease)))
            .await
        {
            Ok(ticket) => {
                #[cfg(test)]
                owner.record_launch();
                group.metrics.launched();
                group.cancellations.push_back(ticket.clone());
                group.tickets.push_back(ticket);
            }
            Err(error) => {
                group.cancel();
                let _ = group.join().await;
                return Err(error);
            }
        }
    }
    group.join().await
}

struct OrderedEmitError {
    error: super::CalcFlowError,
    restore: bool,
}

impl From<super::CalcFlowError> for OrderedEmitError {
    fn from(error: super::CalcFlowError) -> Self {
        Self {
            error,
            restore: true,
        }
    }
}

fn combine_ordered_records(records: &[RecordBatch], node_id: &str) -> Result<Option<RecordBatch>> {
    let Some(first) = records.first() else {
        return Ok(None);
    };
    if records.len() == 1 {
        return Ok(Some(first.clone()));
    }
    concat_batches(&first.schema(), records)
        .map(Some)
        .map_err(|error| operator_error(node_id, &error.to_string()))
}

struct PreparedOrderedOutput<'a> {
    state: &'a mut RollingStreamState,
    update: Option<StreamKernelUpdate>,
    touched: Vec<RetainedHistoryAppend>,
    deferred_charge: Option<(super::budget::StateCharge, super::budget::StateCharge)>,
    defer_history: bool,
    batches: Vec<Batch>,
    next_sequence: u64,
    active: bool,
}

impl<'a> PreparedOrderedOutput<'a> {
    fn new(
        update: StreamKernelUpdate,
        state: &'a mut RollingStreamState,
        defer_history: bool,
    ) -> Self {
        let next_sequence = state.next_output_sequence;
        Self {
            state,
            update: Some(update),
            touched: Vec::new(),
            deferred_charge: None,
            defer_history,
            batches: Vec::new(),
            next_sequence,
            active: true,
        }
    }

    fn update(&self) -> &StreamKernelUpdate {
        self.update.as_ref().expect("prepared update is present")
    }

    fn update_mut(&mut self) -> &mut StreamKernelUpdate {
        self.update.as_mut().expect("prepared update is present")
    }

    fn prepare_history(
        &mut self,
        input: &RecordBatch,
        compiled: &CompiledRollingSpec,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<()> {
        if self.defer_history {
            let charge = self.update().charge_change(
                self.state
                    .typed_kernel_state
                    .as_deref()
                    .expect("state initialized above"),
                node_id,
            )?;
            self.deferred_charge = Some(charge);
            return Ok(());
        }
        let _stage = observer.map(|recorder| recorder.stage(RollingStage::HistoryMaintenance));
        self.touched = retained_histories(
            input,
            self.update(),
            &self.state.histories,
            compiled,
            node_id,
            observer,
        )?;
        Ok(())
    }

    fn projected_charge(
        &mut self,
        removed: super::budget::StateCharge,
        budget: &super::StateBudget,
        node: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<(super::budget::StateCharge, super::budget::StateCharge)> {
        let current = self.state.charge.checked_sub(removed)?;
        let next = if let Some((old, new)) = self.deferred_charge {
            current.checked_sub(old)?.checked_add(new, node)?
        } else {
            let mut work = RollingWorkBatch::new(observer);
            let mut old = super::budget::StateCharge::default();
            let mut new = super::budget::StateCharge::default();
            for tail in &mut self.touched {
                let previous = self.state.histories.by_entity.get(&tail.entity);
                let (previous, projected) = tail.changed_charge(previous, node, &mut work)?;
                old = old.checked_add(previous, node)?;
                new = new.checked_add(projected, node)?;
            }
            current.checked_sub(old)?.checked_add(new, node)?
        };
        let projected = if self.deferred_charge.is_some() {
            next.checked_add(removed, node)?
        } else {
            next
        };
        if !budget.allows(projected.rows, projected.bytes) {
            return Err(operator_error(node, "rolling state budget exceeded"));
        }
        Ok((current, next))
    }

    fn commit(mut self, charge: super::budget::StateCharge) {
        for tail in std::mem::take(&mut self.touched) {
            tail.commit(&mut self.state.histories);
        }
        self.update
            .take()
            .expect("prepared update is present")
            .commit(
                self.state
                    .typed_kernel_state
                    .as_deref_mut()
                    .expect("state initialized above"),
            );
        self.state.next_output_sequence = self.next_sequence;
        self.state.deferred_history |= self.defer_history;
        self.state.charge = charge;
        self.active = false;
    }
}

impl Drop for PreparedOrderedOutput<'_> {
    fn drop(&mut self) {
        if self.active
            && let Some(update) = self.update.as_mut()
            && let Some(kernel) = self.state.typed_kernel_state.as_deref_mut()
        {
            update.rollback(kernel);
            if !self.state.deferred_history && kernel.unused_shared_durations() {
                self.state.typed_kernel_state = None;
            }
        }
    }
}

struct RetainedInput<'a> {
    record: &'a RecordBatch,
    costs: PayloadCosts,
    retention: RetentionPolicy,
    times: &'a [i64],
    node_id: &'a str,
}

struct PayloadCosts {
    columnar: Option<usize>,
    scalar_per_row: usize,
}

impl PayloadCosts {
    fn new(input: &RecordBatch) -> Self {
        let supported = input.columns().iter().all(|column| {
            column.data_type().primitive_width().is_some()
                || matches!(
                    column.data_type(),
                    DataType::Null
                        | DataType::Boolean
                        | DataType::Utf8
                        | DataType::LargeUtf8
                        | DataType::Binary
                        | DataType::LargeBinary
                )
        });
        let columnar = supported.then(|| {
            input.columns().iter().fold(
                size_of::<RecordBatch>().saturating_add(
                    input
                        .num_columns()
                        .saturating_mul(size_of::<super::ArrayRef>()),
                ),
                |cost, column| {
                    cost.saturating_add(
                        column
                            .get_array_memory_size()
                            .saturating_sub(column.get_buffer_memory_size()),
                    )
                },
            )
        });
        Self {
            columnar,
            scalar_per_row: size_of::<Vec<ScalarValue>>()
                .saturating_add(input.num_columns().saturating_mul(size_of::<ScalarValue>())),
        }
    }

    fn columnar(&self, rows: usize) -> bool {
        self.columnar
            .is_some_and(|cost| cost <= self.scalar_per_row.saturating_mul(rows))
    }
}

struct EntityTail {
    entity_id: usize,
    first: usize,
    transitions: u64,
    /// Rows this batch contributes to the retained history.
    retained: usize,
    rows: VecDeque<usize>,
    last: usize,
    input_count: usize,
    seen: usize,
    finished: bool,
}

/// Builds each touched entity's retained tail from its routed row count,
/// walking back from the batch end only until every tail is complete.
fn entity_tails(
    entity_ids: &[usize],
    rows: &EntityRows,
    retention: RetentionPolicy,
    times: &[i64],
    node_id: &str,
) -> Result<std::vec::IntoIter<EntityTail>> {
    if rows.iter().map(|row| row.count).sum::<usize>() != entity_ids.len() {
        return Err(inconsistent_entity_rows());
    }
    if retention.duration.is_some() && times.len() != entity_ids.len() {
        return Err(inconsistent_entity_rows());
    }
    let mut tails = rows
        .iter()
        .enumerate()
        .map(|(entity_id, row)| {
            EntityTail::new(entity_id, row.first, row.count, retention, node_id)
        })
        .collect::<Result<Vec<_>>>()?;
    collect_tail_rows(&mut tails, entity_ids, times, retention)?;
    Ok(tails.into_iter())
}

/// Fills every tail's newest retained rows in ascending row order.
fn collect_tail_rows(
    tails: &mut [EntityTail],
    entity_ids: &[usize],
    times: &[i64],
    retention: RetentionPolicy,
) -> Result<()> {
    let mut pending = tails.iter().filter(|tail| !tail.finished).count();
    for (row, &entity_id) in entity_ids.iter().enumerate().rev() {
        if pending == 0 {
            return Ok(());
        }
        let tail = tails
            .get_mut(entity_id)
            .ok_or_else(|| internal_error("prepared rolling entity IDs are not dense"))?;
        if tail.finished {
            continue;
        }
        if tail.seen == 0 {
            tail.last = row;
        }
        let time = times.get(row).copied().unwrap_or_default();
        let last = times.get(tail.last).copied().unwrap_or_default();
        let keep = retention.keeps_new(tail.rows.len(), time, last);
        tail.seen += 1;
        if keep {
            tail.rows.push_front(row);
        }
        if !keep
            || tail.seen == tail.input_count
            || (retention.duration.is_none() && tail.rows.len() == tail.retained)
        {
            tail.finished = true;
            pending -= 1;
        }
    }
    if pending == 0 {
        Ok(())
    } else {
        Err(inconsistent_entity_rows())
    }
}

fn inconsistent_entity_rows() -> super::CalcFlowError {
    internal_error("prepared rolling entity rows are inconsistent")
}

impl EntityTail {
    fn new(
        entity_id: usize,
        first: usize,
        count: usize,
        retention: RetentionPolicy,
        node_id: &str,
    ) -> Result<Self> {
        let transitions = u64::try_from(count)
            .map_err(|_| operator_error(node_id, "rolling entity transition count overflowed"))?;
        let retained = count.min(retention.rows);
        Ok(Self {
            entity_id,
            first,
            transitions,
            retained,
            rows: VecDeque::with_capacity(if retention.duration.is_some() {
                count.min(retained.max(1))
            } else {
                retained
            }),
            last: first,
            input_count: count,
            seen: 0,
            finished: count == 0 || (retention.duration.is_none() && retained == 0),
        })
    }

    fn entity_key(
        input: &RecordBatch,
        compiled: &CompiledRollingSpec,
        first: usize,
        node_id: &str,
        work: &mut RollingWorkBatch<'_>,
    ) -> Result<Vec<Option<KeyValue>>> {
        if let [column] = compiled.partition_columns.as_slice()
            && let Some(strings) = input
                .column(column.index)
                .as_any()
                .downcast_ref::<datafusion::arrow::array::StringArray>()
            && strings.null_count() == 0
        {
            return Ok(vec![Some(KeyValue::String(
                strings.value(first).to_owned(),
            ))]);
        }
        compiled
            .partition_columns
            .iter()
            .map(|column| {
                let value = ScalarValue::try_from_array(input.column(column.index), first)
                    .map_err(|error| operator_error(node_id, &error.to_string()))?;
                work.add(RollingWork::ScalarValueConversions, 1);
                KeyValue::from_nullable_scalar(&value, node_id, "rolling")
            })
            .collect()
    }

    fn materialize_rows(
        rows: VecDeque<usize>,
        source: &RetainedInput<'_>,
        pregathered: Option<RetainedRows>,
        node_id: &str,
        work: &mut RollingWorkBatch<'_>,
    ) -> Result<RetainedRows> {
        let input = source.record;
        if let Some(retained) = pregathered {
            return Ok(retained);
        }
        if rows.is_empty() {
            return Ok(RetainedRows::Scalar(VecDeque::new()));
        }
        if source.costs.columnar(rows.len()) {
            let indices = UInt64Array::from_iter_values(
                rows.into_iter()
                    .map(|index| u64::try_from(index).expect("Arrow row index fits u64")),
            );
            #[cfg(test)]
            RETAINED_FALLBACK_TAKES.with(|count| count.set(count.get() + 1));
            let record = take_record_batch(input, &indices)
                .map_err(|error| operator_error(node_id, &error.to_string()))?;
            return Ok(RetainedRows::Columnar(record));
        }
        let scalar_rows = rows
            .into_iter()
            .map(|index| {
                let values = input
                    .columns()
                    .iter()
                    .map(|column| {
                        ScalarValue::try_from_array(column, index)
                            .map_err(|error| operator_error(node_id, &error.to_string()))
                    })
                    .collect::<Result<Vec<_>>>()?;
                work.add(RollingWork::HistoryRowsMaterialized, 1);
                work.add(RollingWork::ScalarValueConversions, input.num_columns());
                Ok(values)
            })
            .collect::<Result<VecDeque<_>>>()?;
        Ok(RetainedRows::Scalar(scalar_rows))
    }

    fn prepare(
        self,
        input: &RetainedInput<'_>,
        histories: &RollingHistories,
        compiled: &CompiledRollingSpec,
        seeds: impl Iterator<Item = (usize, RecurrenceSeed)>,
        pregathered: Option<RetainedRows>,
        work: &mut RollingWorkBatch<'_>,
    ) -> Result<RetainedHistoryAppend> {
        let source = input;
        let node_id = source.node_id;
        let entity = Self::entity_key(source.record, compiled, self.first, node_id, work)?;
        let prior = histories.by_entity.get(&entity);
        let transition_count = prior
            .map_or(0, |state| state.transition_count)
            .checked_add(self.transitions)
            .ok_or_else(|| operator_error(node_id, "rolling entity transition count overflowed"))?;
        let rows = Self::materialize_rows(self.rows, source, pregathered, node_id, work)?;
        let discarded_rows = source.retention.discarded_history(
            prior,
            self.input_count,
            source.times[self.last],
            compiled,
            node_id,
        )?;
        let prepared_front = prior
            .map(|state| {
                state
                    .columnar
                    .prepare_discard_front(discarded_rows.saturating_sub(state.rows.len()), node_id)
            })
            .transpose()?
            .flatten();
        work.add(RollingWork::HistoryAppendRowsPrepared, rows.len());
        work.add(RollingWork::HistoryEvictRowsPrepared, discarded_rows);
        Ok(RetainedHistoryAppend {
            entity,
            rows,
            prepared_front,
            discarded_rows,
            windows: super::state_codec::recurrence_windows(compiled, seeds),
            transition_count,
            next_charge: None,
        })
    }
}

#[cfg(test)]
thread_local! {
    static RETAINED_FALLBACK_TAKES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn dense_tail_span(tails: &[EntityTail], positions: &[usize]) -> Option<(usize, usize)> {
    let mut total = 0_usize;
    let mut min_row = usize::MAX;
    let mut max_row = 0_usize;
    for &idx in positions {
        let rows = &tails[idx].rows;
        total += rows.len();
        min_row = min_row.min(*rows.front()?);
        max_row = max_row.max(*rows.back()?);
    }
    let span = max_row.checked_sub(min_row)?.checked_add(1)?;
    (span <= total.saturating_mul(2)).then_some((min_row, span))
}

fn collect_shared_tails(
    shared: &Arc<RecordBatch>,
    cost_spec: &super::budget::SharedBatchCostSpec<'_>,
    tails: &[EntityTail],
    positions: &[usize],
    min_row: usize,
    node_id: &str,
) -> Result<Option<Vec<RetainedRows>>> {
    let mut out = Vec::with_capacity(positions.len());
    for &idx in positions {
        let Some(rows) = SharedRowIndex::from_shifted(&tails[idx].rows, min_row) else {
            return Ok(None);
        };
        let charge = cost_spec.charge_for(&rows, node_id)?;
        out.push(RetainedRows::Shared(SharedBatchRows {
            batch: Arc::clone(shared),
            rows,
            charge,
        }));
    }
    Ok(Some(out))
}

fn try_build_shared_tails(
    input: &RecordBatch,
    tails: &[EntityTail],
    positions: &[usize],
    node_id: &str,
) -> Result<Option<Vec<RetainedRows>>> {
    let Some((min_row, span)) = (positions.len() >= 2)
        .then(|| dense_tail_span(tails, positions))
        .flatten()
    else {
        return Ok(None);
    };
    let Some(compact) = tail_gather::try_slice_compact_batch(input, min_row, span, node_id)? else {
        return Ok(None);
    };
    let shared = Arc::new(compact);
    let Some(cost_spec) = super::budget::SharedBatchCostSpec::new(&shared, node_id)? else {
        return Ok(None);
    };
    collect_shared_tails(&shared, &cost_spec, tails, positions, min_row, node_id)
}

fn pregather_columnar_tails(
    input: &RetainedInput<'_>,
    tails: &[EntityTail],
    node_id: &str,
) -> Result<Vec<Option<RetainedRows>>> {
    let columnar_pos: Vec<usize> = tails
        .iter()
        .enumerate()
        .filter_map(|(idx, tail)| {
            (!tail.rows.is_empty() && input.costs.columnar(tail.rows.len())).then_some(idx)
        })
        .collect();
    let mut pregathered: Vec<Option<RetainedRows>> = vec![None; tails.len()];
    if let Some(shared) = try_build_shared_tails(input.record, tails, &columnar_pos, node_id)? {
        for (idx, chunk) in columnar_pos.into_iter().zip(shared) {
            pregathered[idx] = Some(chunk);
        }
        return Ok(pregathered);
    }
    let columnar_rows: Vec<&VecDeque<usize>> =
        columnar_pos.iter().map(|&idx| &tails[idx].rows).collect();
    if let Some(records) =
        tail_gather::try_gather_entity_records(input.record, &columnar_rows, node_id)?
    {
        for (idx, record) in columnar_pos.into_iter().zip(records) {
            pregathered[idx] = Some(RetainedRows::Columnar(record));
        }
    }
    Ok(pregathered)
}

fn retained_histories(
    input: &RecordBatch,
    update: &StreamKernelUpdate,
    histories: &RollingHistories,
    compiled: &CompiledRollingSpec,
    node_id: &str,
    observer: Option<&RollingMetricsRecorder>,
) -> Result<Vec<RetainedHistoryAppend>> {
    let mut work = RollingWorkBatch::new(observer);
    let retention = RetentionPolicy::new(compiled);
    let times = timestamps(input, compiled)?;
    let input = RetainedInput {
        record: input,
        costs: PayloadCosts::new(input),
        retention,
        times: times.values(),
        node_id,
    };
    let tails: Vec<EntityTail> = entity_tails(
        update.entity_ids().as_ref(),
        update.entity_rows(),
        retention,
        input.times,
        node_id,
    )?
    .collect();
    let pregathered = pregather_columnar_tails(&input, &tails, node_id)?;
    tails
        .into_iter()
        .zip(pregathered)
        .map(|(tail, record)| {
            let seeds = update.recurrence_seeds(tail.entity_id);
            tail.prepare(&input, histories, compiled, seeds, record, &mut work)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::super::kernel::EntityRow;
    use super::{EntityRows, RetentionPolicy, entity_tails};

    /// Entity ID, first row, transitions, and retained rows of one tail.
    type Tail = (usize, usize, u64, Vec<usize>);

    /// The historical forward walk over every row.
    fn forward_tails(entity_ids: &[usize], retention: usize) -> Vec<Tail> {
        let mut tails = Vec::<(usize, usize, u64, VecDeque<usize>)>::new();
        for (row, &entity_id) in entity_ids.iter().enumerate() {
            if entity_id == tails.len() {
                tails.push((entity_id, row, 0, VecDeque::new()));
            }
            let tail = &mut tails[entity_id];
            tail.2 += 1;
            tail.3.push_back(row);
            if tail.3.len() > retention {
                tail.3.pop_front();
            }
        }
        tails
            .into_iter()
            .map(|(entity, first, transitions, rows)| (entity, first, transitions, rows.into()))
            .collect()
    }

    fn dense(keys: &[u8]) -> (Vec<usize>, EntityRows) {
        let mut distinct = Vec::new();
        let mut rows = EntityRows::default();
        let entity_ids = keys
            .iter()
            .enumerate()
            .map(|(row, key)| {
                let id = distinct
                    .iter()
                    .position(|seen| seen == key)
                    .unwrap_or_else(|| {
                        distinct.push(*key);
                        rows.push(EntityRow {
                            count: 0,
                            first: row,
                        });
                        distinct.len() - 1
                    });
                rows[id].count += 1;
                id
            })
            .collect();
        (entity_ids, rows)
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig {
            cases: 512,
            failure_persistence: None,
            ..proptest::prelude::ProptestConfig::default()
        })]

        #[test]
        fn routed_entity_tails_match_the_forward_walk(
            keys in proptest::collection::vec(0_u8..6, 0..48),
            retention in 0_usize..8,
        ) {
            let (entity_ids, rows) = dense(&keys);
            let tails = entity_tails(&entity_ids, &rows, RetentionPolicy { rows: retention, duration: None }, &[], "r")
                .unwrap()
                .map(|tail| (tail.entity_id, tail.first, tail.transitions, tail.rows.into()))
                .collect::<Vec<Tail>>();
            proptest::prop_assert_eq!(tails, forward_tails(&entity_ids, retention));
        }
    }

    #[test]
    fn test_duration_tail_counts_every_transition_before_the_retained_suffix() {
        let times = (1..=136).collect::<Vec<i64>>();
        let routing = smallvec::smallvec![EntityRow {
            count: 136,
            first: 0
        }];
        let policy = RetentionPolicy {
            rows: 2,
            duration: Some(100),
        };
        let tail = entity_tails(&vec![0; 136], &routing, policy, &times, "r")
            .unwrap()
            .next()
            .unwrap();
        assert_eq!(tail.transitions, 136);
        assert_eq!(tail.first, 0);
        assert_eq!(
            tail.rows.into_iter().collect::<Vec<_>>(),
            (36..136).collect::<Vec<_>>()
        );
    }

    #[test]
    fn routed_entity_tails_reject_inconsistent_routing() {
        let rows = smallvec::smallvec![EntityRow { count: 1, first: 0 }];
        assert!(
            entity_tails(
                &[0, 1],
                &rows,
                RetentionPolicy {
                    rows: 2,
                    duration: None
                },
                &[],
                "r"
            )
            .is_err()
        );
        assert!(
            entity_tails(
                &[0, 0],
                &rows,
                RetentionPolicy {
                    rows: 2,
                    duration: None
                },
                &[],
                "r"
            )
            .is_err()
        );
        let split = smallvec::smallvec![
            EntityRow { count: 1, first: 0 },
            EntityRow { count: 1, first: 1 }
        ];
        assert!(
            entity_tails(
                &[0, 0],
                &split,
                RetentionPolicy {
                    rows: 2,
                    duration: None
                },
                &[],
                "r"
            )
            .is_err()
        );
    }

    #[tokio::test]
    async fn abandoned_morsel_panic_is_secondary_and_settles_actual_work_once() {
        use std::{
            sync::{Arc, atomic::AtomicU64},
            time::Duration,
        };

        use crate::runtime::streaming::morsel_pool::{JobMorselOwner, MorselTestHooks};

        let launches = Arc::new(AtomicU64::new(0));
        let owner = JobMorselOwner::new(7, 2, Arc::clone(&launches));
        owner.set_worker_limit_for_test(2);
        owner.set_hooks(MorselTestHooks {
            after_run: Some(Arc::new(|lane| {
                assert!(lane != 0, "abandoned numeric lane panic");
            })),
            ..MorselTestHooks::default()
        });
        let (_seed, requests, scratch) =
            crate::operator::rolling::kernel::entity_parallel_tests::entity_parallel_test_pair();
        let client = owner.client().unwrap();
        let task_id = super::TaskId::new(11);
        let mut group = super::NumericMorselGroup::new(
            requests.into(),
            owner
                .reserve_numeric(1, scratch.accounted_bytes().unwrap())
                .unwrap(),
            None,
            &owner,
            task_id,
            "operator:rolling".into(),
            &owner.hooks(),
        );
        while let Some(input) = group.pending.pop_front() {
            let cost = input.cost;
            let ticket = client
                .submit_async(input, cost, |input, lease| Ok(input.execute(lease)))
                .await
                .unwrap();
            group.cancellations.push_back(ticket.clone());
            group.tickets.push_back(ticket);
        }
        tokio::time::timeout(Duration::from_secs(5), async {
            while group.metrics.state.lock().remaining != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        drop(group);
        owner.close_and_drain().await.unwrap();
        let failures = owner.drain_failures().await;
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].task_id, task_id);
        assert_eq!(failures[0].task_name, "operator:rolling");
        assert!(matches!(
            failures[0].error,
            crate::CalcFlowError::TaskPanicked { task_id: 11, ref message }
                if message == "abandoned numeric lane panic"
        ));
        assert!(owner.drain_failures().await.is_empty());
    }

    #[tokio::test]
    async fn abandoned_partial_join_only_drains_unobserved_failures() {
        use std::{
            sync::{
                Arc,
                atomic::{AtomicBool, AtomicU64, Ordering},
            },
            time::Duration,
        };

        use crate::runtime::streaming::morsel_pool::{JobMorselOwner, MorselTestHooks};

        let entered = Arc::new(AtomicBool::new(false));
        let release = Arc::new(AtomicBool::new(false));
        let owner = JobMorselOwner::new(7, 2, Arc::new(AtomicU64::new(0)));
        owner.set_worker_limit_for_test(2);
        owner.set_hooks(MorselTestHooks {
            before_run: Some({
                let entered = entered.clone();
                let release = release.clone();
                Arc::new(move |lane| {
                    if lane == 1 {
                        entered.store(true, Ordering::SeqCst);
                        while !release.load(Ordering::SeqCst) {
                            std::thread::yield_now();
                        }
                    }
                })
            }),
            after_run: Some(Arc::new(|lane| {
                assert!(lane != 1, "abandoned partial lane panic");
            })),
            ..MorselTestHooks::default()
        });
        let (_seed, requests, scratch) =
            crate::operator::rolling::kernel::entity_parallel_tests::entity_parallel_test_pair();
        let client = owner.client().unwrap();
        let task_id = super::TaskId::new(12);
        let mut group = super::NumericMorselGroup::new(
            requests.into(),
            owner
                .reserve_numeric(1, scratch.accounted_bytes().unwrap())
                .unwrap(),
            None,
            &owner,
            task_id,
            "operator:rolling".into(),
            &owner.hooks(),
        );
        while let Some(input) = group.pending.pop_front() {
            let cost = input.cost;
            let ticket = client
                .submit_async(input, cost, |input, lease| Ok(input.execute(lease)))
                .await
                .unwrap();
            group.cancellations.push_back(ticket.clone());
            group.tickets.push_back(ticket);
        }
        let first_ticket = group.cancellations[0].clone();
        let mut join = Box::pin(group.join());
        while !first_ticket.is_consumed() {
            assert!(futures::poll!(&mut join).is_pending());
            tokio::task::yield_now().await;
        }
        while !entered.load(Ordering::SeqCst) {
            assert!(futures::poll!(&mut join).is_pending());
            tokio::task::yield_now().await;
        }
        drop(join);
        drop(group);
        release.store(true, Ordering::SeqCst);
        let failures = tokio::time::timeout(Duration::from_secs(2), async {
            owner.close_and_drain().await.unwrap();
            owner.drain_failures().await
        })
        .await
        .expect("partial abandonment must settle within a bounded teardown");
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].task_id, task_id);
        assert!(matches!(
            failures[0].error,
            crate::CalcFlowError::TaskPanicked { task_id: 12, ref message }
                if message == "abandoned partial lane panic"
        ));
        assert_eq!(owner.active_bytes(), 0);
        assert!(owner.drain_failures().await.is_empty());
    }

    #[tokio::test]
    async fn abandoned_partial_join_retains_consumed_lane_failure() {
        use std::{
            sync::{
                Arc,
                atomic::{AtomicBool, AtomicU64, Ordering},
            },
            time::Duration,
        };

        use crate::runtime::streaming::morsel_pool::{JobMorselOwner, MorselTestHooks};

        let entered = Arc::new(AtomicBool::new(false));
        let release = Arc::new(AtomicBool::new(false));
        let owner = JobMorselOwner::new(7, 2, Arc::new(AtomicU64::new(0)));
        owner.set_worker_limit_for_test(2);
        owner.set_hooks(MorselTestHooks {
            before_run: Some({
                let entered = entered.clone();
                let release = release.clone();
                Arc::new(move |lane| {
                    if lane == 1 {
                        entered.store(true, Ordering::SeqCst);
                        while !release.load(Ordering::SeqCst) {
                            std::thread::yield_now();
                        }
                    }
                })
            }),
            after_run: Some(Arc::new(|lane| {
                assert!(lane != 0, "abandoned first lane panic");
            })),
            ..MorselTestHooks::default()
        });
        let (_seed, requests, scratch) =
            crate::operator::rolling::kernel::entity_parallel_tests::entity_parallel_test_pair();
        let client = owner.client().unwrap();
        let task_id = super::TaskId::new(13);
        let mut group = super::NumericMorselGroup::new(
            requests.into(),
            owner
                .reserve_numeric(1, scratch.accounted_bytes().unwrap())
                .unwrap(),
            None,
            &owner,
            task_id,
            "operator:rolling".into(),
            &owner.hooks(),
        );
        while let Some(input) = group.pending.pop_front() {
            let cost = input.cost;
            let ticket = client
                .submit_async(input, cost, |input, lease| Ok(input.execute(lease)))
                .await
                .unwrap();
            group.cancellations.push_back(ticket.clone());
            group.tickets.push_back(ticket);
        }
        let first_ticket = group.cancellations[0].clone();
        let mut join = Box::pin(group.join());
        while !first_ticket.is_consumed() {
            assert!(futures::poll!(&mut join).is_pending());
            tokio::task::yield_now().await;
        }
        drop(join);
        drop(group);
        release.store(true, Ordering::SeqCst);
        let failures = tokio::time::timeout(Duration::from_secs(2), async {
            owner.close_and_drain().await.unwrap();
            owner.drain_failures().await
        })
        .await
        .expect("consumed-lane abandonment must settle within a bounded teardown");
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].task_id, task_id);
        assert!(matches!(
            failures[0].error,
            crate::CalcFlowError::TaskPanicked { task_id: 13, ref message }
                if message == "abandoned first lane panic"
        ));
        assert_eq!(owner.active_bytes(), 0);
    }

    #[tokio::test]
    async fn merge_retains_unselected_lane_failures_as_secondary() {
        use std::{
            panic::{AssertUnwindSafe, catch_unwind},
            sync::{Arc, atomic::AtomicU64},
        };

        use crate::runtime::streaming::morsel_pool::JobMorselOwner;

        let owner = JobMorselOwner::new(7, 2, Arc::new(AtomicU64::new(0)));
        owner.set_worker_limit_for_test(2);
        owner.set_hooks(super::MorselTestHooks {
            after_run: Some(Arc::new(|lane| {
                panic!("abandoned merge lane {lane} panic");
            })),
            ..super::MorselTestHooks::default()
        });
        let (seed, requests, scratch) =
            crate::operator::rolling::kernel::entity_parallel_tests::entity_parallel_test_pair();
        let task_id = super::TaskId::new(14);
        let mut exits = super::run_ordered_morsels(
            &owner,
            requests.into(),
            owner
                .reserve_numeric(1, scratch.accounted_bytes().unwrap())
                .unwrap(),
            None,
            task_id,
            "operator:rolling".into(),
        )
        .await
        .unwrap();
        let merged = catch_unwind(AssertUnwindSafe(|| {
            super::merge_numeric_results(seed, exits.as_mut_slice(), "7")
        }));
        assert!(merged.is_err());
        drop(exits);
        owner.close_and_drain().await.unwrap();
        let failures = owner.drain_failures().await;
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].task_id, task_id);
        assert_eq!(failures[0].task_name, "operator:rolling");
        assert!(matches!(
            failures[0].error,
            crate::CalcFlowError::TaskPanicked { task_id: 14, ref message }
                if message == "abandoned merge lane 1 panic"
        ));
        assert_eq!(owner.active_bytes(), 0);
    }

    #[tokio::test]
    async fn abandoned_error_cleanup_retains_consumed_and_pending_failures() {
        use std::{
            sync::{
                Arc,
                atomic::{AtomicBool, AtomicU64, Ordering},
            },
            time::Duration,
        };

        use crate::runtime::streaming::morsel_pool::{JobMorselOwner, MorselTestHooks};

        let entered = Arc::new(AtomicBool::new(false));
        let release = Arc::new(AtomicBool::new(false));
        let owner = JobMorselOwner::new(7, 3, Arc::new(AtomicU64::new(0)));
        owner.set_worker_limit_for_test(3);
        owner.set_hooks(MorselTestHooks {
            before_run: Some({
                let entered = entered.clone();
                let release = release.clone();
                Arc::new(move |lane| {
                    if lane == 2 {
                        entered.store(true, Ordering::SeqCst);
                        while !release.load(Ordering::SeqCst) {
                            std::thread::yield_now();
                        }
                    }
                })
            }),
            after_run: Some(Arc::new(|lane| {
                assert!(lane != 2, "abandoned cleanup lane panic");
            })),
            ..MorselTestHooks::default()
        });
        let (_seed, requests, scratch) =
            crate::operator::rolling::kernel::entity_parallel_tests::entity_parallel_test_work(3);
        let client = owner.client().unwrap();
        let task_id = super::TaskId::new(15);
        let mut group = super::NumericMorselGroup::new(
            requests,
            owner
                .reserve_numeric(1, scratch.accounted_bytes().unwrap())
                .unwrap(),
            None,
            &owner,
            task_id,
            "operator:rolling".into(),
            &owner.hooks(),
        );
        while let Some(input) = group.pending.pop_front() {
            let cost = input.cost;
            #[cfg(test)]
            let lane = input.lane;
            let entered = entered.clone();
            let ticket = client
                .submit_async(input, cost, move |input, lease| {
                    if lane == 0 {
                        while !entered.load(Ordering::SeqCst) {
                            std::thread::yield_now();
                        }
                        return Err(crate::CalcFlowError::Internal {
                            message: "primary ticket failure".into(),
                        });
                    }
                    Ok(input.execute(lease))
                })
                .await
                .unwrap();
            group.cancellations.push_back(ticket.clone());
            group.tickets.push_back(ticket);
        }
        let second_ticket = group.cancellations[1].clone();
        let mut join = Box::pin(group.join_next());
        while !second_ticket.is_consumed() {
            assert!(futures::poll!(&mut join).is_pending());
            tokio::task::yield_now().await;
        }
        drop(join);
        drop(group);
        release.store(true, Ordering::SeqCst);
        let failures = tokio::time::timeout(Duration::from_secs(2), async {
            owner.close_and_drain().await.unwrap();
            owner.drain_failures().await
        })
        .await
        .expect("abandoned error cleanup must settle within a bounded teardown");
        assert_eq!(failures.len(), 2);
        assert!(matches!(
            failures[0].error,
            crate::CalcFlowError::Internal { ref message }
                if message == "primary ticket failure"
        ));
        assert!(matches!(
            failures[1].error,
            crate::CalcFlowError::TaskPanicked { task_id: 15, ref message }
                if message == "abandoned cleanup lane panic"
        ));
        assert!(failures.iter().all(|failure| failure.task_id == task_id));
        assert_eq!(owner.active_bytes(), 0);
    }

    #[test]
    fn wholly_on_time_matches_i128_across_extreme_bounds() {
        let samples: &[&[i64]] = &[
            &[],
            &[i64::MIN],
            &[i64::MAX],
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            &[-10, -1, 0, 1, 10, 100, 1_000, 10_000, i64::MAX - 5],
        ];
        let latenesses = [0_u64, 1, 5, i64::MAX as u64, u64::MAX];
        let watermarks = [i64::MIN, -10, 0, 5, i64::MAX - 1, i64::MAX];
        for &times in samples {
            for lateness in latenesses {
                for wm in watermarks {
                    let expected = times.iter().all(|&time| {
                        let closing = i128::from(time) + i128::from(lateness);
                        closing <= i128::from(i64::MAX) && closing > i128::from(wm)
                    });
                    assert_eq!(
                        super::timestamps_wholly_on_time(times, lateness, wm),
                        expected,
                        "times={times:?} lateness={lateness} wm={wm}"
                    );
                }
            }
        }
    }

    fn s41_typed_schema() -> std::sync::Arc<datafusion::arrow::datatypes::Schema> {
        use datafusion::arrow::datatypes::{DataType, Field, Schema, TimeUnit};
        std::sync::Arc::new(Schema::new(vec![
            Field::new(
                "event_time",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("sequence", DataType::UInt64, false),
            Field::new("symbol", DataType::Utf8, false),
            Field::new("x", DataType::Float64, false),
            Field::new("signed", DataType::Int64, true),
            Field::new("flag", DataType::Boolean, true),
            Field::new("fill", DataType::Float64, true),
        ]))
    }

    fn s41_typed_batch(
        schema: &std::sync::Arc<datafusion::arrow::datatypes::Schema>,
        entities: usize,
        start_tick: usize,
        ticks: usize,
    ) -> datafusion::arrow::record_batch::RecordBatch {
        use datafusion::arrow::array::{
            ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray,
            TimestampMicrosecondArray, UInt64Array,
        };
        use std::sync::Arc;
        let rows = entities * ticks;
        let base_seq = start_tick * entities;
        let times: Vec<i64> = (0..rows)
            .map(|i| i64::try_from(start_tick + i / entities + 1).unwrap() * 1_000_000)
            .collect();
        let seqs: Vec<u64> = (0..rows)
            .map(|i| u64::try_from(base_seq + i).unwrap())
            .collect();
        let syms: Vec<String> = (0..rows).map(|i| format!("S{:04}", i % entities)).collect();
        datafusion::arrow::record_batch::RecordBatch::try_new(
            Arc::clone(schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(times).with_timezone("UTC")) as ArrayRef,
                Arc::new(UInt64Array::from(seqs)) as ArrayRef,
                Arc::new(StringArray::from(syms)) as ArrayRef,
                Arc::new(Float64Array::from_iter_values((0..rows).map(|i| {
                    f64::from(u32::try_from((base_seq + i) * 37 % 97).unwrap()) + 0.5
                }))) as ArrayRef,
                Arc::new(Int64Array::from(
                    (0..rows)
                        .map(|i| {
                            (!(base_seq + i).is_multiple_of(5))
                                .then_some(i64::try_from((base_seq + i) % 7).unwrap() - 3)
                        })
                        .collect::<Vec<_>>(),
                )) as ArrayRef,
                Arc::new(BooleanArray::from(
                    (0..rows)
                        .map(|i| {
                            (!(base_seq + i).is_multiple_of(5))
                                .then_some((base_seq + i).is_multiple_of(2))
                        })
                        .collect::<Vec<_>>(),
                )) as ArrayRef,
                Arc::new(Float64Array::from(
                    (0..rows)
                        .map(|i| {
                            (!(base_seq + i).is_multiple_of(7))
                                .then_some(f64::from(u32::try_from((base_seq + i) % 13).unwrap()))
                        })
                        .collect::<Vec<_>>(),
                )) as ArrayRef,
            ],
        )
        .unwrap()
    }

    fn s41_rolling_spec(kind: &str) -> crate::RollingSpec {
        serde_json::from_value(serde_json::json!({
            "configuration_version": 1,
            "state_layout_version": 1,
            "value_policy": "stateful_numeric_v1",
            "partition_by": ["symbol"],
            "event_time": "event_time",
            "sequence_by": ["sequence"],
            "allowed_lateness_micros": 0,
            "late_policy": { "kind": "error", "scope": "envelope" },
            "outputs": [{
                "output": "value",
                "input": "x",
                "kind": kind,
                "frame": { "kind": "rows", "size": 20 },
                "min_periods": 1,
                "primitive_version": 1
            }]
        }))
        .unwrap()
    }

    async fn s41_feed(
        op: &mut crate::RollingOperator,
        rec: datafusion::arrow::record_batch::RecordBatch,
        end_tick: usize,
        ctx: &crate::StreamOperatorContext<'_>,
        out: &mut crate::EdgeCollector,
    ) {
        use crate::{Batch, BatchMetadata, StreamOperator};
        op.process_data(
            "input",
            Batch::table(vec![rec], BatchMetadata::default()).unwrap(),
            ctx,
            out,
        )
        .await
        .unwrap();
        op.on_watermark(
            crate::EventTime::from_micros(i64::try_from(end_tick).unwrap() * 1_000_000),
            ctx,
            out,
        )
        .await
        .unwrap();
    }

    fn s41_drain(c: &mut crate::EdgeCollector) -> datafusion::arrow::record_batch::RecordBatch {
        let recs: Vec<_> = c
            .drain("output")
            .into_iter()
            .flat_map(|m| {
                m.as_data()
                    .unwrap()
                    .table_payload()
                    .unwrap()
                    .batches()
                    .to_vec()
            })
            .collect();
        datafusion::arrow::compute::concat_batches(&recs[0].schema(), &recs).unwrap()
    }

    #[tokio::test]
    async fn p11_s41_retained_histories_avoids_arrow_take_on_typed_schema() {
        use crate::{
            CancellationToken, EdgeCollector, JsonMap, RollingOperator, StreamJobContext,
            StreamOperator, StreamOperatorContext,
        };
        use std::sync::Arc;

        let schema = s41_typed_schema();
        let entities = 8_usize;
        let ticks = 30_usize;
        let batch_rec = s41_typed_batch(&schema, entities, 0, ticks);
        let mut op =
            RollingOperator::new("roll", Arc::clone(&schema), s41_rolling_spec("max")).unwrap();
        let job = StreamJobContext::new(
            77,
            "0".repeat(64),
            JsonMap::new(),
            None,
            CancellationToken::new(),
        )
        .with_checkpointing(true);
        let ctx = StreamOperatorContext::new(&job, "roll", None);
        let mut out = EdgeCollector::new(op.output_ports.clone());
        super::RETAINED_FALLBACK_TAKES.with(|c| c.set(0));
        s41_feed(&mut op, batch_rec, ticks, &ctx, &mut out).await;
        assert_eq!(
            super::RETAINED_FALLBACK_TAKES.with(std::cell::Cell::get),
            0,
            "typed columnar tail gather should avoid per-entity arrow take_record_batch calls"
        );
        let snap = op.checkpoint(crate::Epoch::INITIAL).unwrap();
        assert_eq!(op.state.histories.by_entity.len(), entities);
        for state in op.state.histories.by_entity.values() {
            assert_eq!(state.columnar.rows + state.rows.len(), 20);
        }
        let mut restored = RollingOperator::new("roll", schema, s41_rolling_spec("max")).unwrap();
        restored.restore(&snap).unwrap();
        assert_eq!(restored.state.histories.by_entity.len(), entities);
    }

    #[tokio::test]
    async fn p11_s41_shared_retained_history_deduplicates_entity_batches_and_preserves_charge_and_checkpoint()
     {
        use crate::{
            CancellationToken, EdgeCollector, JsonMap, RollingOperator, StreamJobContext,
            StreamOperator, StreamOperatorContext,
            operator::rolling::{budget, history::HistoryChunkRef},
        };
        use datafusion::arrow::array::Array;
        use std::sync::Arc;

        let schema = s41_typed_schema();
        let entities = 4_usize;
        let mut op =
            RollingOperator::new("roll", Arc::clone(&schema), s41_rolling_spec("argmax")).unwrap();
        let mut reference =
            RollingOperator::new("roll", Arc::clone(&schema), s41_rolling_spec("argmax")).unwrap();
        let job = StreamJobContext::new(
            78,
            "0".repeat(64),
            JsonMap::new(),
            None,
            CancellationToken::new(),
        )
        .with_checkpointing(true);
        let ctx = StreamOperatorContext::new(&job, "roll", None);
        let mut out = EdgeCollector::new(op.output_ports.clone());
        let mut ref_out = EdgeCollector::new(reference.output_ports.clone());

        let b1 = s41_typed_batch(&schema, entities, 0, 60);
        s41_feed(&mut op, b1.clone(), 60, &ctx, &mut out).await;
        s41_feed(&mut reference, b1, 60, &ctx, &mut ref_out).await;
        let first_ptrs: Vec<usize> = op
            .state
            .histories
            .by_entity
            .values()
            .map(
                |state| match state.retained_chunks().find(|c| c.len() > 0).unwrap() {
                    HistoryChunkRef::Columnar(rec) => {
                        rec.column(3).to_data().buffers()[0].as_ptr() as usize
                    }
                    HistoryChunkRef::Shared(shared) => {
                        shared.batch.column(3).to_data().buffers()[0].as_ptr() as usize
                    }
                    HistoryChunkRef::Scalar(_) => 0,
                },
            )
            .collect();
        assert!(
            first_ptrs[0] != 0 && first_ptrs.iter().all(|&p| p == first_ptrs[0]),
            "all entities in a dense retained suffix must share one compact batch buffer, got {first_ptrs:?}"
        );
        for (start, ticks) in [(60, 10), (70, 30)] {
            let rec = s41_typed_batch(&schema, entities, start, ticks);
            s41_feed(&mut op, rec.clone(), start + ticks, &ctx, &mut out).await;
            s41_feed(&mut reference, rec, start + ticks, &ctx, &mut ref_out).await;
            let full = budget::full_state_charge(
                &op.state.buffer,
                &op.state.ordered,
                &op.state.histories,
                &op.compiled,
                "roll",
            )
            .unwrap();
            assert_eq!(op.state.charge, full);
        }

        let snap = op.checkpoint(crate::Epoch::INITIAL).unwrap();
        let mut restored =
            RollingOperator::new("roll", Arc::clone(&schema), s41_rolling_spec("argmax")).unwrap();
        restored.restore(&snap).unwrap();
        let mut restored_out = EdgeCollector::new(restored.output_ports.clone());
        let _ = ref_out.drain("output");
        let b4 = s41_typed_batch(&schema, entities, 100, 25);
        s41_feed(&mut restored, b4.clone(), 125, &ctx, &mut restored_out).await;
        s41_feed(&mut reference, b4, 125, &ctx, &mut ref_out).await;
        assert_eq!(s41_drain(&mut restored_out), s41_drain(&mut ref_out));
    }
}
