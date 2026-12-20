use std::{collections::VecDeque, mem::size_of, time::Instant};

use datafusion::arrow::{
    array::{
        Array, ArrayRef, Float64Array, Float64Builder, StringArray, TimestampMicrosecondArray,
    },
    compute::{concat_batches, sum as arrow_sum},
    datatypes::{DataType, Schema, TimeUnit},
    record_batch::RecordBatch,
};
use sha2::{Digest, Sha256};

use super::{DataFusionRollingMetrics, DataFusionRollingWindow, RollingExecutionBatch};

#[derive(Clone, Debug)]
pub(super) struct SqlSumRangeKernel {
    partition_index: usize,
    event_time_index: usize,
    input_index: usize,
    preceding_micros: u64,
    fingerprint: String,
}

#[derive(Clone, Debug, Default)]
pub(super) struct SqlSumRangeState {
    entity: Option<String>,
    samples: VecDeque<TimedValue>,
    sum: Option<f64>,
    count: u64,
    pending: Option<PendingPeers>,
}

// All fragments belong to one (entity, timestamp). Keep a running
// charge so appending a peer never scans the pending history.
#[derive(Clone, Debug)]
struct PendingPeers {
    first: RecordBatch,
    rest: Vec<RecordBatch>,
    bytes: usize,
}

impl PendingPeers {
    fn fragment_bytes(record: &RecordBatch) -> usize {
        record
            .get_array_memory_size()
            .saturating_add(size_of_val(record.columns()))
    }

    fn new(first: RecordBatch) -> Self {
        Self {
            bytes: Self::fragment_bytes(&first),
            first,
            rest: Vec::new(),
        }
    }

    fn append(&mut self, record: &RecordBatch) {
        self.bytes = self.bytes.saturating_add(Self::fragment_bytes(record));
        self.rest.push(record.clone());
    }

    fn complete(self, next: Option<&RecordBatch>) -> crate::Result<RecordBatch> {
        if self.rest.is_empty() && next.is_none() {
            return Ok(self.first);
        }
        let records = std::iter::once(&self.first).chain(&self.rest).chain(next);
        concat_batches(self.first.schema_ref(), records)
            .map_err(|error| internal(&format!("SQL range pending input failed: {error}")))
    }

    fn estimated_bytes(&self) -> usize {
        self.bytes
            .saturating_add(self.rest.capacity() * size_of::<RecordBatch>())
    }
}

#[derive(Clone, Copy, Debug)]
struct TimedValue {
    event_time: i64,
    value: Option<f64>,
}

#[derive(Clone, Copy)]
struct InputColumns<'a> {
    entities: &'a StringArray,
    times: &'a TimestampMicrosecondArray,
    values: &'a Float64Array,
}

fn supports_schema(
    schema: &Schema,
    partition_index: usize,
    event_time_index: usize,
    input_index: usize,
) -> bool {
    supports_partition(schema.field(partition_index))
        && supports_event_time(schema.field(event_time_index))
        && schema.field(input_index).data_type() == &DataType::Float64
}

fn supports_partition(field: &datafusion::arrow::datatypes::Field) -> bool {
    field.data_type() == &DataType::Utf8 && !field.is_nullable()
}

fn supports_event_time(field: &datafusion::arrow::datatypes::Field) -> bool {
    !field.is_nullable()
        && matches!(
            field.data_type(),
            DataType::Timestamp(TimeUnit::Microsecond, timezone)
                if timezone.as_deref().is_none_or(|timezone| timezone == "UTC")
        )
}

impl SqlSumRangeKernel {
    pub(super) fn compile(
        schema: &Schema,
        partition_indices: &[usize],
        order_indices: &[usize],
        windows: &[DataFusionRollingWindow],
    ) -> Option<Self> {
        let ([window], [partition_index], [event_time_index]) =
            (windows, partition_indices, order_indices)
        else {
            return None;
        };
        let preceding_micros = window.duration_micros.filter(|micros| *micros > 0)?;
        if !window.is_sum
            || window.is_count
            || !supports_schema(
                schema,
                *partition_index,
                *event_time_index,
                window.input_index,
            )
        {
            return None;
        }
        let fingerprint = format!(
            "sql-sum-range-v1:{:x}",
            Sha256::digest(format!(
                "{partition_indices:?}:{order_indices:?}:{windows:?}"
            ))
        );
        Some(Self {
            partition_index: *partition_index,
            event_time_index: *event_time_index,
            input_index: window.input_index,
            preceding_micros,
            fingerprint,
        })
    }

    pub(super) fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    pub(super) fn estimated_state_bytes_per_entity() -> usize {
        size_of::<SqlSumRangeState>() + size_of::<TimedValue>()
    }

    pub(super) fn update_and_fill(
        &self,
        state: SqlSumRangeState,
        input: &RecordBatch,
    ) -> crate::Result<RollingExecutionBatch> {
        self.transition(state, input, false)
    }

    pub(super) fn finish(
        &self,
        state: SqlSumRangeState,
        input: &RecordBatch,
    ) -> crate::Result<Option<RollingExecutionBatch>> {
        if state.pending.is_none() {
            return Ok(None);
        }
        self.transition(state, input, true).map(Some)
    }

    fn transition(
        &self,
        mut state: SqlSumRangeState,
        input: &RecordBatch,
        finish: bool,
    ) -> crate::Result<RollingExecutionBatch> {
        let started = Instant::now();
        let incoming = self.columns(input)?;
        let input_validation_ns = elapsed_ns(started);
        let started = Instant::now();
        let output_input = self.ready_rows(&mut state, input, incoming, finish)?;
        let columns = self.columns(&output_input)?;
        let processed = output_input.num_rows();
        let entity_encode_ns = elapsed_ns(started);
        let started = Instant::now();
        let mut output = Float64Builder::with_capacity(processed);
        self.fill_range(&mut state, columns, processed, &mut output)?;
        let kernel_ns = elapsed_ns(started);
        let started = Instant::now();
        let columns = vec![std::sync::Arc::new(output.finish()) as ArrayRef];
        let output_build_ns = elapsed_ns(started);
        let state_bytes = state.estimated_bytes();
        let entities = usize::from(state.entity.is_some());
        Ok(RollingExecutionBatch {
            input: output_input,
            columns,
            state: super::RollingExecutionState::SqlSumRange(state),
            metrics: DataFusionRollingMetrics {
                input_validation_ns,
                entity_encode_ns,
                kernel_ns,
                output_build_ns,
                input_rows: input.num_rows(),
                entities,
                state_bytes,
                ..DataFusionRollingMetrics::default()
            },
        })
    }

    fn ready_rows(
        &self,
        state: &mut SqlSumRangeState,
        input: &RecordBatch,
        incoming: InputColumns<'_>,
        finish: bool,
    ) -> crate::Result<RecordBatch> {
        if finish {
            return state
                .pending
                .take()
                .expect("finishing peers")
                .complete((input.num_rows() != 0).then_some(input));
        }
        if input.num_rows() == 0 {
            return Ok(input.clone());
        }
        let held = trailing_peer_rows(incoming.entities, incoming.times);
        if held == input.num_rows() {
            return self.whole_group(state, input, incoming);
        }
        // A mixed batch contains its entire trailing peer group.
        let combined = match state.pending.take() {
            Some(peers) => peers.complete(Some(input))?,
            None => input.clone(),
        };
        Ok(Self::split(state, &combined, held))
    }

    fn split(state: &mut SqlSumRangeState, combined: &RecordBatch, held: usize) -> RecordBatch {
        let processed = combined.num_rows() - held;
        state.pending = Some(PendingPeers::new(combined.slice(processed, held)));
        combined.slice(0, processed)
    }

    fn whole_group(
        &self,
        state: &mut SqlSumRangeState,
        input: &RecordBatch,
        incoming: InputColumns<'_>,
    ) -> crate::Result<RecordBatch> {
        let Some(mut peers) = state.pending.take() else {
            state.pending = Some(PendingPeers::new(input.clone()));
            return Ok(input.slice(0, 0));
        };
        let open = self.columns(&peers.first)?;
        let same = open.times.value(0) == incoming.times.value(0)
            && open.entities.value(0) == incoming.entities.value(0);
        if !can_defer(&peers, input) {
            let combined = peers.complete(Some(input))?;
            let held = if same {
                combined.num_rows()
            } else {
                input.num_rows()
            };
            return Ok(Self::split(state, &combined, held));
        }
        if !same {
            state.pending = Some(PendingPeers::new(input.clone()));
            return peers.complete(None);
        }
        peers.append(input);
        state.pending = Some(peers);
        Ok(input.slice(0, 0))
    }

    fn columns<'a>(&self, input: &'a RecordBatch) -> crate::Result<InputColumns<'a>> {
        let entities: &StringArray = typed_column(
            input,
            self.partition_index,
            "SQL range partition type changed",
        )?;
        let times: &TimestampMicrosecondArray = typed_column(
            input,
            self.event_time_index,
            "SQL range event-time type changed",
        )?;
        let values: &Float64Array =
            typed_column(input, self.input_index, "SQL range input type changed")?;
        if entities.null_count() != 0 || times.null_count() != 0 {
            return Err(internal("SQL range required input contains nulls"));
        }
        Ok(InputColumns {
            entities,
            times,
            values,
        })
    }

    fn fill_range(
        &self,
        state: &mut SqlSumRangeState,
        input: InputColumns<'_>,
        rows: usize,
        output: &mut Float64Builder,
    ) -> crate::Result<()> {
        let mut row = 0;
        while row < rows {
            let entity = input.entities.value(row);
            state.start_entity(entity);
            let event_time = input.times.value(row);
            let end = peer_group_end(input, row, rows, entity, event_time);
            state.add_group(input.values, row, end, event_time)?;
            state.expire(event_time, self.preceding_micros)?;
            let result = (state.count != 0).then_some(state.sum).flatten();
            for _ in row..end {
                output.append_option(result);
            }
            row = end;
        }
        Ok(())
    }
}

impl SqlSumRangeState {
    fn start_entity(&mut self, entity: &str) {
        if self.entity.as_deref() != Some(entity) {
            self.entity = Some(entity.to_owned());
            self.samples.clear();
            self.sum = None;
            self.count = 0;
        }
    }

    fn add_group(
        &mut self,
        values: &Float64Array,
        start: usize,
        end: usize,
        event_time: i64,
    ) -> crate::Result<()> {
        let group = values.slice(start, end - start);
        let valid = group.len() - group.null_count();
        self.count = self
            .count
            .checked_add(u64::try_from(valid).unwrap_or(u64::MAX))
            .ok_or_else(|| internal("SQL range count overflowed"))?;
        if let Some(total) = arrow_sum(&group) {
            *self.sum.get_or_insert(0.0) += total;
        }
        for row in start..end {
            let value = (!values.is_null(row)).then(|| values.value(row));
            self.samples.push_back(TimedValue { event_time, value });
        }
        Ok(())
    }

    fn expire(&mut self, event_time: i64, preceding_micros: u64) -> crate::Result<()> {
        let lower = i128::from(event_time) - i128::from(preceding_micros);
        let expired = self
            .samples
            .iter()
            .take_while(|sample| i128::from(sample.event_time) < lower)
            .count();
        if expired == 0 {
            return Ok(());
        }
        if expired == 1 {
            let sample = self
                .samples
                .pop_front()
                .expect("one expiring rolling sample has a front value");
            if let Some(value) = sample.value {
                self.sum = Some(self.sum.unwrap_or(0.0) - (0.0_f64 + value));
            }
            self.count = self
                .count
                .checked_sub(u64::from(sample.value.is_some()))
                .ok_or_else(|| internal("SQL range count underflowed"))?;
            return Ok(());
        }
        let values = self
            .samples
            .drain(..expired)
            .map(|sample| sample.value)
            .collect::<Float64Array>();
        if let Some(total) = arrow_sum(&values) {
            self.sum = Some(self.sum.unwrap_or(0.0) - total);
        }
        let valid = values.len() - values.null_count();
        self.count = self
            .count
            .checked_sub(u64::try_from(valid).unwrap_or(u64::MAX))
            .ok_or_else(|| internal("SQL range count underflowed"))?;
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        size_of::<Self>()
            + self.samples.capacity() * size_of::<TimedValue>()
            + self.entity.as_ref().map_or(0, String::capacity)
            + self
                .pending
                .as_ref()
                .map_or(0, PendingPeers::estimated_bytes)
    }
}

fn peer_group_end(
    input: InputColumns<'_>,
    row: usize,
    rows: usize,
    entity: &str,
    event_time: i64,
) -> usize {
    let mut end = row + 1;
    while end < rows && input.entities.value(end) == entity && input.times.value(end) == event_time
    {
        end += 1;
    }
    end
}

fn typed_column<'a, T: 'static>(
    input: &'a RecordBatch,
    index: usize,
    message: &'static str,
) -> crate::Result<&'a T> {
    input
        .column(index)
        .as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| internal(message))
}

fn can_defer(peers: &PendingPeers, input: &RecordBatch) -> bool {
    compact_fragment(input) && (!peers.rest.is_empty() || compact_fragment(&peers.first))
}

fn compact_fragment(input: &RecordBatch) -> bool {
    // A short view could otherwise pin a large parent for each fragment.
    input
        .columns()
        .iter()
        .all(|column| column.data_type().is_primitive() || column.data_type() == &DataType::Utf8)
        && crate::batch::record_estimated_bytes(input)
            .is_ok_and(|visible| input.get_array_memory_size() <= visible.saturating_mul(2))
}

fn trailing_peer_rows(entities: &StringArray, times: &TimestampMicrosecondArray) -> usize {
    let Some(last) = entities.len().checked_sub(1) else {
        return 0;
    };
    let entity = entities.value(last);
    let event_time = times.value(last);
    let mut first = last;
    while first != 0 && entities.value(first - 1) == entity && times.value(first - 1) == event_time
    {
        first -= 1;
    }
    entities.len() - first
}

fn elapsed_ns(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

fn internal(message: &str) -> crate::CalcFlowError {
    crate::CalcFlowError::Internal {
        message: message.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fragmented_peers_wait_without_recopying_the_prefix() {
        let kernel = SqlSumRangeKernel {
            partition_index: 0,
            event_time_index: 1,
            input_index: 2,
            preceding_micros: 10,
            fingerprint: String::new(),
        };
        let record = RecordBatch::try_from_iter([
            (
                "id",
                std::sync::Arc::new(StringArray::from(vec!["A"; 1024])) as ArrayRef,
            ),
            (
                "ts",
                std::sync::Arc::new(TimestampMicrosecondArray::from(vec![3; 1024])) as ArrayRef,
            ),
            (
                "v",
                std::sync::Arc::new(Float64Array::from(vec![1.0; 1024])) as ArrayRef,
            ),
        ])
        .unwrap();
        let mut state = SqlSumRangeState::default();
        let cost = allocation_counter::measure(|| {
            for _ in 0..16 {
                let batch = kernel
                    .update_and_fill(std::mem::take(&mut state), &record)
                    .unwrap();
                assert_eq!(batch.input.num_rows(), 0);
                let super::super::RollingExecutionState::SqlSumRange(next) = batch.state else {
                    panic!("unexpected range state")
                };
                state = next;
            }
        });
        eprintln!("Pending peers: {cost:?}");
        assert!(cost.bytes_total < 128 << 10, "{cost:?}");
        let empty = RecordBatch::new_empty(record.schema());
        let result = kernel.finish(state, &empty).unwrap().unwrap();
        assert_eq!(result.input.num_rows(), 16384);
        let sums = result.columns[0]
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert_eq!(sums, &Float64Array::from(vec![16384.0; 16384]));
    }

    #[test]
    fn pending_peers_charge_columns_and_close_on_entity_change() {
        let kernel = SqlSumRangeKernel {
            partition_index: 0,
            event_time_index: 1,
            input_index: 2,
            preceding_micros: 10,
            fingerprint: String::new(),
        };
        let group = |key: &str| {
            RecordBatch::try_from_iter([
                (
                    "id",
                    std::sync::Arc::new(StringArray::from(vec![key; 256])) as ArrayRef,
                ),
                (
                    "ts",
                    std::sync::Arc::new(TimestampMicrosecondArray::from(vec![3; 256])) as ArrayRef,
                ),
                (
                    "v",
                    std::sync::Arc::new(Float64Array::from(vec![1.0; 256])) as ArrayRef,
                ),
            ])
            .unwrap()
        };
        let first = group("A");
        let batch = kernel
            .update_and_fill(SqlSumRangeState::default(), &first)
            .unwrap();
        let charge = first.get_array_memory_size() + size_of_val(first.columns());
        assert_eq!(
            batch.metrics.state_bytes,
            size_of::<SqlSumRangeState>() + charge
        );
        let super::super::RollingExecutionState::SqlSumRange(state) = batch.state else {
            panic!("unexpected range state")
        };
        let next = kernel.update_and_fill(state, &group("B")).unwrap();
        assert_eq!(next.input, first);
    }

    #[test]
    fn fragmented_peers_close_on_mixed_input_after_empty_batches() {
        let kernel = SqlSumRangeKernel {
            partition_index: 0,
            event_time_index: 1,
            input_index: 2,
            preceding_micros: 10,
            fingerprint: String::new(),
        };
        let record = |times: Vec<i64>| {
            let n = times.len();
            RecordBatch::try_from_iter([
                (
                    "id",
                    std::sync::Arc::new(StringArray::from(vec!["A"; n])) as ArrayRef,
                ),
                (
                    "ts",
                    std::sync::Arc::new(TimestampMicrosecondArray::from(times)) as ArrayRef,
                ),
                (
                    "v",
                    std::sync::Arc::new(Float64Array::from(vec![1.0; n])) as ArrayRef,
                ),
            ])
            .unwrap()
        };
        let group = record(vec![1; 512]);
        let tiny = group.slice(0, 1);
        assert!(!compact_fragment(&tiny));
        let mut state = SqlSumRangeState::default();
        for input in [&tiny, &group, &record(vec![]), &group] {
            let result = kernel.update_and_fill(state, input).unwrap();
            assert_eq!(result.input.num_rows(), 0);
            let super::super::RollingExecutionState::SqlSumRange(next) = result.state else {
                panic!("unexpected range state")
            };
            state = next;
        }
        let result = kernel.update_and_fill(state, &record(vec![1, 2])).unwrap();
        assert_eq!(result.input.num_rows(), 1026);
        let sums = result.columns[0]
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert_eq!(sums, &Float64Array::from(vec![1026.0; 1026]));
    }

    #[test]
    fn single_value_expiration_does_not_allocate() {
        let mut state = SqlSumRangeState {
            samples: VecDeque::from([TimedValue {
                event_time: 0,
                value: Some(3.5),
            }]),
            sum: Some(3.5),
            count: 1,
            ..SqlSumRangeState::default()
        };

        let measured = allocation_counter::measure(|| state.expire(11, 10).unwrap());

        assert_eq!(measured.count_total, 0, "{measured:?}");
        assert_eq!(state.sum, Some(0.0));
        assert_eq!(state.count, 0);
        assert!(state.samples.is_empty());
    }

    #[test]
    fn single_signed_zero_expiration_matches_arrow_reduction() {
        let value = -0.0_f64;
        let expected = arrow_sum(&Float64Array::from(vec![Some(value)])).unwrap();
        let mut state = SqlSumRangeState {
            samples: VecDeque::from([TimedValue {
                event_time: 0,
                value: Some(value),
            }]),
            sum: Some(1.0),
            count: 1,
            ..SqlSumRangeState::default()
        };

        state.expire(11, 10).unwrap();

        assert_eq!(
            state.sum.map(f64::to_bits),
            Some((1.0 - expected).to_bits())
        );
    }
}
