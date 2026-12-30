use std::{borrow::Cow, cmp::Ordering, ops::Range, sync::Arc};

#[cfg(test)]
use datafusion::arrow::array::{BooleanBuilder, Float64Builder};
use datafusion::arrow::{
    array::{
        Array, ArrayRef, BooleanBufferBuilder, Float32Array, Float64Array, Int64Array, StringArray,
        TimestampMicrosecondArray, UInt32Array, UInt64Array,
    },
    buffer::{NullBuffer, ScalarBuffer},
    compute::{concat_batches, take_record_batch},
    datatypes::{DataType, Field, Schema, SchemaRef},
    record_batch::RecordBatch,
};

use crate::operator::periodic_utf8::{proves_periodic_order, repeated_utf8_period};

use super::{CompiledCrossSectionSpec, CompiledEvaluation, EventTime, Result, operator_error};
#[cfg(test)]
use super::{
    GroupColumn, Preparation, PreparedCrossSectionColumn, Sample, StatisticAccumulator, ValueOrder,
    regression_residual_pairs, statistic_transform,
};

mod fast_ops;
mod parallel;
#[cfg(test)]
mod tests;

pub(super) use parallel::{
    build_partitioned_records_async, build_records_async, build_records_batch,
};

#[allow(
    clippy::cast_precision_loss,
    reason = "matches classify_sample Int64-to-Float64 conversion"
)]
fn coerce_to_f64(col: &ArrayRef) -> Option<ArrayRef> {
    if let Some(arr) = col.as_any().downcast_ref::<Float32Array>() {
        let vals: Vec<f64> = arr.values().iter().map(|&v| f64::from(v)).collect();
        return Some(Arc::new(Float64Array::new(
            ScalarBuffer::from(vals),
            arr.nulls().cloned(),
        )));
    }
    if let Some(arr) = col.as_any().downcast_ref::<Int64Array>() {
        let vals: Vec<f64> = arr.values().iter().map(|&v| v as f64).collect();
        return Some(Arc::new(Float64Array::new(
            ScalarBuffer::from(vals),
            arr.nulls().cloned(),
        )));
    }
    None
}

/// Returns `input` borrowed zero-copy when every cross-section operand column
/// is already `Float64`; otherwise replaces only `Float32`/`Int64` operands
/// with `Float64Array` copies so `fast_ops` stays monomorphic on `f64`.
pub(super) fn prepare_f64_eval_record<'a>(
    input: &'a RecordBatch,
    compiled: &CompiledCrossSectionSpec,
) -> Cow<'a, RecordBatch> {
    let schema = input.schema_ref();
    let needs_coercion = compiled.outputs.iter().any(|out| {
        schema.field(out.input_index).data_type() != &DataType::Float64
            || out.independent_index.is_some_and(|idx| {
                matches!(
                    schema.field(idx).data_type(),
                    DataType::Float32 | DataType::Int64
                )
            })
    });
    if !needs_coercion {
        return Cow::Borrowed(input);
    }
    let mut fields: Vec<Arc<Field>> = schema.fields().iter().cloned().collect();
    let mut cols: Vec<ArrayRef> = input.columns().to_vec();
    for out in &compiled.outputs {
        for idx in std::iter::once(out.input_index).chain(out.independent_index) {
            if let Some(converted) = coerce_to_f64(&cols[idx]) {
                let f = fields[idx].as_ref();
                fields[idx] = Arc::new(Field::new(f.name(), DataType::Float64, f.is_nullable()));
                cols[idx] = converted;
            }
        }
    }
    let eval_schema = Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()));
    Cow::Owned(
        RecordBatch::try_new(eval_schema, cols).expect("coerced Float64 eval record is valid"),
    )
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "matches float_scalar_like Float64-to-Float32 conversion"
)]
fn narrow_f32_output(f64_arr: &Float64Array, orig: &Float32Array, start: usize) -> ArrayRef {
    let mut vals = Vec::with_capacity(f64_arr.len());
    let mut valid = BooleanBufferBuilder::new(f64_arr.len());
    let mut any_null = false;
    for row in 0..f64_arr.len() {
        let src_row = start + row;
        if orig.is_valid(src_row) && orig.value(src_row).is_nan() {
            vals.push(orig.value(src_row));
            valid.append(true);
        } else if f64_arr.is_valid(row) {
            vals.push(f64_arr.value(row) as f32);
            valid.append(true);
        } else {
            vals.push(0.0_f32);
            valid.append(false);
            any_null = true;
        }
    }
    let nulls = any_null.then(|| NullBuffer::new(valid.finish()));
    Arc::new(Float32Array::new(ScalarBuffer::from(vals), nulls))
}

/// Preserves `Float32` output types (including original `Float32` NaN payloads)
/// for `winsorize` and `mean_fill` after monomorphic `f64` kernel evaluation.
pub(super) fn finalize_derived_outputs(
    orig_input: &RecordBatch,
    range: &Range<usize>,
    compiled: &CompiledCrossSectionSpec,
    derived: Vec<ArrayRef>,
) -> Vec<ArrayRef> {
    if !compiled
        .outputs
        .iter()
        .any(|o| o.data_type == DataType::Float32)
    {
        return derived;
    }
    derived
        .into_iter()
        .zip(&compiled.outputs)
        .map(|(arr, out)| {
            if out.data_type != DataType::Float32 {
                return arr;
            }
            let f64_arr = arr
                .as_any()
                .downcast_ref::<Float64Array>()
                .expect("Float32 cross-section output originates as Float64");
            let orig = orig_input
                .column(out.input_index)
                .as_any()
                .downcast_ref::<Float32Array>()
                .expect("Float32 cross-section output has Float32 input");
            narrow_f32_output(f64_arr, orig, range.start)
        })
        .collect()
}

pub(super) fn supports_payload(schema: &Schema) -> bool {
    // Only flat scalar columns have a bounded future row representation
    // for checkpoints and transitions back to map-based stream state.
    schema.fields().iter().all(|field| {
        matches!(
            field.data_type(),
            DataType::Null
                | DataType::Boolean
                | DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64
                | DataType::Float16
                | DataType::Float32
                | DataType::Float64
                | DataType::Date32
                | DataType::Date64
                | DataType::Timestamp(_, _)
                | DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Binary
                | DataType::LargeBinary
        )
    })
}

struct Keys<'a> {
    times: &'a TimestampMicrosecondArray,
    entities: &'a StringArray,
    sequences: &'a UInt64Array,
}

#[cfg(test)]
thread_local! {
    pub(super) static ENTITY_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static FLOAT_PREPARATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl<'a> Keys<'a> {
    fn read(record: &'a RecordBatch, compiled: &CompiledCrossSectionSpec) -> Self {
        Self {
            times: times(record, compiled),
            entities: record
                .column(compiled.entity_columns[0].index)
                .as_any()
                .downcast_ref()
                .expect("columnar cross-section has a UTF-8 entity"),
            sequences: record
                .column(compiled.sequence_columns[0].index)
                .as_any()
                .downcast_ref()
                .expect("columnar cross-section has a UInt64 sequence"),
        }
    }

    fn at(&self, index: usize) -> (i64, Option<&'a str>, u64) {
        (
            self.times.value(index),
            self.entity(index),
            self.sequences.value(index),
        )
    }

    fn tie_at(&self, index: usize) -> (Option<&'a str>, u64) {
        (self.entity(index), self.sequences.value(index))
    }

    fn entity(&self, index: usize) -> Option<&'a str> {
        #[cfg(test)]
        ENTITY_READS.set(ENTITY_READS.get() + 1);
        self.entities
            .is_valid(index)
            .then(|| self.entities.value(index))
    }

    fn is_canonical(&self, watermark: Option<EventTime>) -> bool {
        let times = self.times.values();
        let sequences = self.sequences.values();
        if times.is_empty()
            || self.times.null_count() != 0
            || self.sequences.null_count() != 0
            || watermark.is_some_and(|value| times[0] <= value.as_micros())
        {
            return false;
        }
        proves_periodic_order(times, self.entities)
            || times.windows(2).enumerate().all(|(left, pair)| {
                let right = left + 1;
                match pair[0].cmp(&pair[1]) {
                    Ordering::Less => true,
                    Ordering::Equal => self
                        .entity(left)
                        .cmp(&self.entity(right))
                        .then_with(|| sequences[left].cmp(&sequences[right]))
                        .is_lt(),
                    Ordering::Greater => false,
                }
            })
    }

    fn is_time_ordered_after(&self, previous_time: i64) -> bool {
        self.times.null_count() == 0
            && self.sequences.null_count() == 0
            && previous_time <= self.times.value(0)
            && self.times.values().is_sorted()
    }
}

fn times<'a>(
    record: &'a RecordBatch,
    compiled: &CompiledCrossSectionSpec,
) -> &'a TimestampMicrosecondArray {
    record
        .column(compiled.event_time_index)
        .as_any()
        .downcast_ref()
        .expect("columnar cross-section has microsecond event time")
}

fn canonical_record(
    records: &[RecordBatch],
    compiled: &CompiledCrossSectionSpec,
    watermark: Option<EventTime>,
) -> Option<RecordBatch> {
    let mut nonempty = records.iter().filter(|record| record.num_rows() != 0);
    let first = nonempty.next()?;
    let first_keys = Keys::read(first, compiled);
    if !first_keys.is_canonical(watermark) {
        return None;
    }
    let mut last = first_keys.at(first.num_rows() - 1);
    let mut multiple = false;
    for record in nonempty {
        let keys = Keys::read(record, compiled);
        if !keys.is_canonical(None) || last >= keys.at(0) {
            return None;
        }
        last = keys.at(record.num_rows() - 1);
        multiple = true;
    }
    if multiple {
        concat_batches(first.schema_ref(), records).ok()
    } else {
        Some(first.clone())
    }
}

pub(super) async fn ordered_record_async(
    records: &[RecordBatch],
    compiled: &CompiledCrossSectionSpec,
    watermark: Option<EventTime>,
    context: &crate::StreamOperatorContext<'_>,
) -> Result<Option<RecordBatch>> {
    if let Some(canonical) =
        parallel::try_canonical_parallel(records, compiled, watermark, context).await?
    {
        return Ok(Some(canonical));
    }
    if let Some(reordered) =
        parallel::try_reorder_periodic_parallel(records, compiled, watermark, context).await?
    {
        return Ok(Some(reordered));
    }
    Ok(ordered_record(records, compiled, watermark))
}

pub(super) fn ordered_record_batch(
    records: &[RecordBatch],
    compiled: &CompiledCrossSectionSpec,
) -> Option<RecordBatch> {
    parallel::try_canonical_batch_parallel(records, compiled)
        .or_else(|| ordered_record(records, compiled, None))
}

pub(super) fn ordered_record(
    records: &[RecordBatch],
    compiled: &CompiledCrossSectionSpec,
    watermark: Option<EventTime>,
) -> Option<RecordBatch> {
    canonical_record(records, compiled, watermark)
        .or_else(|| reorder_time_ordered_records(records, compiled, watermark))
}

fn reorder_time_ordered_records(
    records: &[RecordBatch],
    compiled: &CompiledCrossSectionSpec,
    watermark: Option<EventTime>,
) -> Option<RecordBatch> {
    let mut nonempty = records.iter().filter(|record| record.num_rows() != 0);
    let first = nonempty.next()?;
    let first_time = times(first, compiled).value(0);
    if watermark.is_some_and(|watermark| first_time <= watermark.as_micros()) {
        return None;
    }
    let multiple = nonempty.clone().next().is_some();
    let mut last_time = first_time;
    for record in std::iter::once(first).chain(nonempty) {
        let keys = Keys::read(record, compiled);
        if !keys.is_time_ordered_after(last_time) {
            return None;
        }
        last_time = keys.times.value(record.num_rows() - 1);
    }

    if multiple {
        let joined = concat_batches(first.schema_ref(), records).ok()?;
        reorder_ties(&joined, compiled)
    } else {
        reorder_ties(first, compiled)
    }
}

// Times are nondecreasing. Equal endpoints and a new time at each wrap
// prove that each cycle spans exactly one complete timestamp.
fn complete_time_cycles(times: &[i64], period: usize) -> bool {
    if !times.len().is_multiple_of(period) {
        return false;
    }
    let mut previous = None;
    for group in times.chunks_exact(period) {
        if group[0] != group[period - 1] || previous == Some(group[0]) {
            return false;
        }
        previous = Some(group[0]);
    }
    true
}

// Unique keys make the permutation independent of the sequence column.
fn repeated_permutation_order(keys: &Keys<'_>) -> Option<Vec<usize>> {
    let period = repeated_utf8_period(keys.entities)?;
    let times = keys.times.values();
    if period < 2 || !complete_time_cycles(times, period) {
        return None;
    }

    let mut order = (0..period).collect::<Vec<_>>();
    order.sort_unstable_by_key(|&row| keys.entities.value(row));
    if order
        .windows(2)
        .any(|pair| keys.entities.value(pair[0]) == keys.entities.value(pair[1]))
    {
        return None;
    }
    Some(order)
}

fn reorder_ties(record: &RecordBatch, compiled: &CompiledCrossSectionSpec) -> Option<RecordBatch> {
    let keys = Keys::read(record, compiled);
    if let Some(order) = repeated_permutation_order(&keys) {
        return parallel::reorder_periodic_record(record, &keys, &order, compiled);
    }
    let indexed_tie = |&index: &u64| {
        keys.tie_at(usize::try_from(index).expect("permutation contains original row indices"))
    };
    let mut permutation = None;
    for group in groups(keys.times.values()) {
        if (group.start + 1..group.end).all(|row| keys.tie_at(row - 1) < keys.tie_at(row)) {
            continue;
        }
        let indices =
            permutation.get_or_insert_with(|| (0..record.num_rows() as u64).collect::<Vec<_>>());
        let indices = &mut indices[group];
        indices.sort_unstable_by_key(indexed_tie);
        if indices
            .windows(2)
            .any(|pair| indexed_tie(&pair[0]) == indexed_tie(&pair[1]))
        {
            // The original envelope must go through row validation so error precedence is intact.
            return None;
        }
    }
    permutation.map_or_else(
        || Some(record.clone()),
        |indices| take_record_batch(record, &UInt64Array::from(indices)).ok(),
    )
}

pub(super) fn join_advancing(
    pending: &RecordBatch,
    incoming: &RecordBatch,
    compiled: &CompiledCrossSectionSpec,
) -> Option<RecordBatch> {
    let previous = Keys::read(pending, compiled);
    let next = Keys::read(incoming, compiled);
    let last = previous.at(pending.num_rows() - 1);
    // Only carry one open group into an advancing input. Repeated
    // concatenation of a large open group would copy its rows quadratically.
    if pending.num_rows() > incoming.num_rows()
        || previous.times.value(0) != last.0
        || last.0 >= next.times.value(incoming.num_rows() - 1)
    {
        return None;
    }
    let first = next.at(0);
    if last < first {
        return concat_batches(incoming.schema_ref(), [pending, incoming]).ok();
    }
    if last.0 != first.0 {
        return None;
    }

    // Only the shared timestamp can be out of order across the boundary.
    let prefix_len = next.times.values().partition_point(|&time| time == last.0);
    let prefix = incoming.slice(0, prefix_len);
    let rest = incoming.slice(prefix_len, incoming.num_rows() - prefix_len);
    // Both runs are canonical. Strict separation proves that moving the
    // whole prefix ahead of pending cannot hide a duplicate identity.
    if next.tie_at(prefix_len - 1) < previous.tie_at(0)
        && [pending, &prefix].into_iter().all(preserves_null_widths)
    {
        return concat_batches(incoming.schema_ref(), [&prefix, pending, &rest]).ok();
    }
    reorder_boundary(pending, &prefix, &rest, compiled)
}

fn reorder_boundary(
    pending: &RecordBatch,
    prefix: &RecordBatch,
    rest: &RecordBatch,
    compiled: &CompiledCrossSectionSpec,
) -> Option<RecordBatch> {
    let shared = concat_batches(prefix.schema_ref(), [pending, prefix]).ok()?;
    let shared = reorder_ties(&shared, compiled)?;
    concat_batches(prefix.schema_ref(), [&shared, rest]).ok()
}

fn preserves_null_widths(record: &RecordBatch) -> bool {
    // Arrow take compacts hidden bytes in null string and binary slots.
    // Keep that path when concatenation might retain those bytes.
    record.columns().iter().all(|column| {
        column.null_count() == 0
            || crate::operator::row_cost::variable_offsets(column.as_ref())
                .is_none_or(|offsets| offsets.total_width() == 0)
    })
}

pub(super) fn first_time(record: &RecordBatch, compiled: &CompiledCrossSectionSpec) -> i64 {
    times(record, compiled).value(0)
}

pub(super) fn last_time(record: &RecordBatch, compiled: &CompiledCrossSectionSpec) -> i64 {
    let stamps = times(record, compiled);
    stamps.value(stamps.len() - 1)
}

pub(super) fn last_group_start(record: &RecordBatch, compiled: &CompiledCrossSectionSpec) -> usize {
    let stamps = times(record, compiled).values();
    let last = stamps[stamps.len() - 1];
    stamps.partition_point(|&time| time < last)
}

pub(super) fn closed_rows(
    input: &RecordBatch,
    compiled: &CompiledCrossSectionSpec,
    watermark: EventTime,
) -> usize {
    times(input, compiled)
        .values()
        .partition_point(|&time| time <= watermark.as_micros())
}

pub(super) fn compact_tail(
    input: &RecordBatch,
    first_open: usize,
    node_id: &str,
) -> Result<RecordBatch> {
    // Take releases the closed rows' backing buffers from retained state.
    let indices = UInt64Array::from_iter_values(first_open as u64..input.num_rows() as u64);
    take_record_batch(input, &indices).map_err(|error| operator_error(node_id, &error.to_string()))
}

pub(super) fn build_record(
    input: &RecordBatch,
    compiled: &CompiledCrossSectionSpec,
    output_schema: &SchemaRef,
    node_id: &str,
) -> Result<RecordBatch> {
    let eval_input = prepare_f64_eval_record(input, compiled);
    let times = times(input, compiled).values();
    let range = 0..times.len();
    let derived =
        fast_ops::eval_slice_columns(&eval_input, times, range.clone(), compiled, &|| Ok(()))?;
    let derived = finalize_derived_outputs(input, &range, compiled, derived);
    let columns = input.columns().iter().cloned().chain(derived).collect();
    RecordBatch::try_new(Arc::clone(output_schema), columns)
        .map_err(|error| operator_error(node_id, &error.to_string()))
}

fn partition_keys(input: &RecordBatch, index: usize) -> &StringArray {
    input
        .column(index)
        .as_any()
        .downcast_ref()
        .expect("validated Utf8 partition")
}

fn key_at(keys: &StringArray, index: usize) -> Option<&str> {
    keys.is_valid(index).then(|| keys.value(index))
}

/// Canonical input has already passed the global duplicate-identity check.
/// Sorting within a timestamp by (partition, original position) preserves
/// identity order even when the same industry occurs in disjoint runs.
fn partition_order(
    input: &RecordBatch,
    partition: usize,
    compiled: &CompiledCrossSectionSpec,
) -> Option<UInt64Array> {
    let keys = partition_keys(input, partition);
    let mut permutation = None;
    for group in groups(times(input, compiled).values()) {
        if group.clone().is_sorted_by_key(|row| key_at(keys, row)) {
            continue;
        }
        let indices =
            permutation.get_or_insert_with(|| (0..input.num_rows() as u64).collect::<Vec<_>>());
        indices[group].sort_unstable_by_key(|&row| {
            let index = usize::try_from(row).expect("row originated as usize");
            (key_at(keys, index), index)
        });
    }
    permutation.map(UInt64Array::from)
}

pub(super) fn partition_group_ids(stamps: &[i64], keys: &StringArray) -> Vec<i64> {
    let mut ids = Vec::with_capacity(stamps.len());
    if stamps.is_empty() {
        return ids;
    }
    let mut group_id = 0_i64;
    ids.push(group_id);
    for row in 1..stamps.len() {
        if stamps[row] != stamps[row - 1] || key_at(keys, row) != key_at(keys, row - 1) {
            group_id += 1;
        }
        ids.push(group_id);
    }
    ids
}

const COUNTING_SORT_MAX_PARTITIONS: usize = 4_096;
const COUNTING_SORT_MIN_ROWS: usize = 1_024;

fn resolve_partition_code<'a>(
    value: &'a str,
    map: &mut hashbrown::HashMap<&'a str, u32, ahash::RandomState>,
    unique: &mut Vec<&'a str>,
    last: &mut Option<(&'a str, u32)>,
) -> Option<u32> {
    if let Some((prev, cached)) = *last
        && prev == value
    {
        return Some(cached);
    }
    if let Some(&existing) = map.get(value) {
        *last = Some((value, existing));
        return Some(existing);
    }
    if unique.len() >= COUNTING_SORT_MAX_PARTITIONS {
        return None;
    }
    unique.push(value);
    let next = u32::try_from(unique.len()).ok()?;
    map.insert(value, next);
    *last = Some((value, next));
    Some(next)
}

fn collect_partition_codes(keys: &StringArray) -> Option<(Vec<u32>, Vec<&str>)> {
    let len = keys.len();
    if len < COUNTING_SORT_MIN_ROWS || u32::try_from(len).is_err() {
        return None;
    }
    let mut map = hashbrown::HashMap::<&str, u32, ahash::RandomState>::with_capacity_and_hasher(
        32,
        ahash::RandomState::new(),
    );
    let mut unique = Vec::<&str>::new();
    let mut codes = Vec::with_capacity(len);
    let mut last: Option<(&str, u32)> = None;
    for row in 0..len {
        let code = match key_at(keys, row) {
            None => 0,
            Some(value) => resolve_partition_code(value, &mut map, &mut unique, &mut last)?,
        };
        codes.push(code);
    }
    Some((codes, unique))
}

fn remap_lexicographical_ranks(codes: &mut [u32], unique: &[&str]) {
    let mut order: Vec<usize> = (0..unique.len()).collect();
    order.sort_unstable_by_key(|&idx| unique[idx]);
    let mut remap = vec![0_u32; unique.len() + 1];
    for (rank, &orig_idx) in order.iter().enumerate() {
        remap[orig_idx + 1] = u32::try_from(rank + 1).expect("partition rank fits u32");
    }
    for code in codes {
        *code = remap[*code as usize];
    }
}

fn counting_sort_group(ranks: &[u32], group: Range<usize>, counts: &mut [u32], out: &mut [u32]) {
    counts.fill(0);
    for &rank in &ranks[group.clone()] {
        counts[rank as usize] += 1;
    }
    let mut offset = group.start;
    for count in counts.iter_mut() {
        let len = *count as usize;
        *count = u32::try_from(offset).expect("group offset fits u32");
        offset += len;
    }
    for row in group {
        let rank = ranks[row] as usize;
        let dst = counts[rank] as usize;
        out[dst] = u32::try_from(row).expect("row fits u32");
        counts[rank] += 1;
    }
}

enum CountingOrder {
    Unsupported,
    AlreadyOrdered,
    Permute(UInt32Array),
}

fn partition_order_counting(
    input: &RecordBatch,
    partition: usize,
    compiled: &CompiledCrossSectionSpec,
) -> CountingOrder {
    let keys = partition_keys(input, partition);
    let Some((mut ranks, unique)) = collect_partition_codes(keys) else {
        return CountingOrder::Unsupported;
    };
    remap_lexicographical_ranks(&mut ranks, &unique);
    let num_ranks = unique.len() + 1;
    let mut permutation: Option<Vec<u32>> = None;
    let mut counts = Vec::new();
    for group in groups(times(input, compiled).values()) {
        if ranks[group.clone()].is_sorted() {
            continue;
        }
        if counts.is_empty() {
            counts.resize(num_ranks, 0);
        }
        let indices = permutation.get_or_insert_with(|| {
            (0..u32::try_from(input.num_rows()).expect("rows fit u32")).collect()
        });
        counting_sort_group(&ranks, group, &mut counts, indices);
    }
    match permutation {
        None => CountingOrder::AlreadyOrdered,
        Some(indices) => CountingOrder::Permute(UInt32Array::from(indices)),
    }
}

pub(super) fn reorder_for_partition(
    input: RecordBatch,
    partition: usize,
    compiled: &CompiledCrossSectionSpec,
    node_id: &str,
) -> Result<RecordBatch> {
    match partition_order_counting(&input, partition, compiled) {
        CountingOrder::AlreadyOrdered => return Ok(input),
        CountingOrder::Permute(indices) => {
            return take_record_batch(&input, &indices)
                .map_err(|error| operator_error(node_id, &error.to_string()));
        }
        CountingOrder::Unsupported => {}
    }
    match partition_order(&input, partition, compiled) {
        None => Ok(input),
        Some(indices) => take_record_batch(&input, &indices)
            .map_err(|error| operator_error(node_id, &error.to_string())),
    }
}

pub(super) fn eval_partitioned_slice(
    input: RecordBatch,
    partition: usize,
    compiled: &CompiledCrossSectionSpec,
    output_schema: &SchemaRef,
    node_id: &str,
) -> Result<RecordBatch> {
    let ordered = reorder_for_partition(input, partition, compiled, node_id)?;
    let eval_input = prepare_f64_eval_record(&ordered, compiled);
    let keys = partition_keys(&ordered, partition);
    let stamps = times(&ordered, compiled).values();
    let group_ids = partition_group_ids(stamps, keys);
    let range = 0..ordered.num_rows();
    let derived =
        fast_ops::eval_slice_columns(&eval_input, &group_ids, range.clone(), compiled, &|| Ok(()))?;
    let derived = finalize_derived_outputs(&ordered, &range, compiled, derived);
    let columns = ordered.columns().iter().cloned().chain(derived).collect();
    RecordBatch::try_new(Arc::clone(output_schema), columns)
        .map_err(|error| operator_error(node_id, &error.to_string()))
}

pub(super) fn build_partitioned_batch(
    input: RecordBatch,
    partition: usize,
    compiled: &CompiledCrossSectionSpec,
    output_schema: &SchemaRef,
    node_id: &str,
) -> Result<Vec<RecordBatch>> {
    parallel::build_partitioned_records_batch(input, partition, compiled, output_schema, node_id)
}

fn groups(times: &[i64]) -> impl Iterator<Item = Range<usize>> + '_ {
    times
        .chunk_by(|left, right| left == right)
        .scan(0, |start, group| {
            let end = *start + group.len();
            let range = *start..end;
            *start = end;
            Some(range)
        })
}

#[cfg(test)]
fn float_column(input: &RecordBatch, index: usize) -> &Float64Array {
    input
        .column(index)
        .as_any()
        .downcast_ref()
        .expect("columnar cross-section operands are Float64")
}

#[cfg(test)]
fn prepare_float_column(
    column: &Float64Array,
    rows: Range<usize>,
    needs: Preparation,
) -> PreparedCrossSectionColumn {
    #[cfg(test)]
    FLOAT_PREPARATIONS.set(FLOAT_PREPARATIONS.get() + 1);
    let values = &column.values()[rows.clone()];
    let samples = values
        .iter()
        .enumerate()
        .map(|(i, &value)| {
            if column.is_null(rows.start + i) {
                Sample::Null
            } else if value.is_nan() {
                Sample::Nan(value)
            } else {
                Sample::Valid(value)
            }
        })
        .collect::<Vec<_>>();
    let order = if needs.order {
        ValueOrder::new(&samples, |a, b| values[a].total_cmp(&values[b]))
    } else {
        ValueOrder::default()
    };
    PreparedCrossSectionColumn::new(samples, order, needs)
}

#[cfg(test)]
#[allow(
    clippy::cast_precision_loss,
    reason = "regression operands use the same Float64 conversion as classify_sample"
)]
fn residual_column(
    input: &RecordBatch,
    rows: Range<usize>,
    dependent: usize,
    independent: usize,
    min_samples: u64,
) -> Vec<Option<f64>> {
    let y = float_column(input, dependent).slice(rows.start, rows.len());
    let x = input.column(independent);
    let pairs = if let Some(sequence) = x.as_any().downcast_ref::<UInt64Array>() {
        sequence
            .slice(rows.start, rows.len())
            .iter()
            .zip(&y)
            .map(|(x, y)| {
                x.zip(y)
                    .filter(|(_, y)| !y.is_nan())
                    .map(|(x, y)| (x as f64, y))
            })
            .collect()
    } else {
        float_column(input, independent)
            .slice(rows.start, rows.len())
            .iter()
            .zip(&y)
            .map(|(x, y)| x.zip(y).filter(|(x, y)| !x.is_nan() && !y.is_nan()))
            .collect()
    };
    regression_residual_pairs(pairs, min_samples)
}

#[cfg(test)]
fn accumulate<const VARIANCE: bool>(values: &Float64Array) -> StatisticAccumulator {
    let mut stats = StatisticAccumulator::default();
    for (row, &value) in values.values().iter().enumerate() {
        if values.is_valid(row) && !value.is_nan() {
            stats.add::<VARIANCE>(value);
        }
    }
    stats
}

#[cfg(test)]
fn append_statistic(
    builder: &mut Float64Builder,
    values: &Float64Array,
    stats: StatisticAccumulator,
    evaluation: &CompiledEvaluation,
) {
    match *evaluation {
        CompiledEvaluation::Mean { min_samples } => {
            if stats.count >= min_samples {
                builder.append_value_n(stats.classified_mean(), values.len());
            } else {
                builder.append_nulls(values.len());
            }
        }
        CompiledEvaluation::MeanFill { min_samples } => {
            let fill = (stats.count >= min_samples).then(|| stats.classified_mean());
            builder.extend(values.iter().map(|value| value.or(fill)));
        }
        CompiledEvaluation::Moment { min_samples, ddof }
        | CompiledEvaluation::ZScore { min_samples, ddof } => {
            let zscore = matches!(evaluation, CompiledEvaluation::ZScore { .. });
            let transform = statistic_transform(stats, min_samples, ddof, zscore);
            builder.extend(values.iter().map(|value| {
                value.and_then(|v| {
                    if v.is_nan() {
                        Some(f64::NAN)
                    } else {
                        transform(v)
                    }
                })
            }));
        }
        _ => unreachable!("only univariate statistics skip order and regression"),
    }
}

#[cfg(test)]
fn grouped_columns(
    input: &RecordBatch,
    ranges: impl Iterator<Item = Range<usize>>,
    compiled: &CompiledCrossSectionSpec,
) -> Vec<ArrayRef> {
    let mut builders = compiled
        .outputs
        .iter()
        .map(|output| {
            if matches!(output.evaluation, CompiledEvaluation::MeanFill { .. })
                && input.column(output.input_index).null_count() == 0
            {
                OutputBuilder::Original(Arc::clone(input.column(output.input_index)))
            } else {
                OutputBuilder::new(&output.data_type, input.num_rows())
            }
        })
        .collect::<Vec<_>>();
    // Resolve operands once per record. Each group now needs at most one
    // accumulator or sorted sample per column, independent of output count.
    let mut inputs = std::collections::BTreeMap::<usize, Vec<usize>>::new();
    let mut regressions = Vec::new();
    for (ordinal, output) in compiled.outputs.iter().enumerate() {
        if matches!(builders[ordinal], OutputBuilder::Original(_)) {
            continue;
        }
        if let CompiledEvaluation::Residual { min_samples } = output.evaluation {
            regressions.push((
                ordinal,
                output.input_index,
                output.independent_index.expect("regression predictor"),
                min_samples,
            ));
        } else {
            inputs.entry(output.input_index).or_default().push(ordinal);
        }
    }
    let inputs = inputs
        .into_iter()
        .map(|(index, outputs)| {
            let variance = outputs.iter().any(|&i| {
                matches!(
                    compiled.outputs[i].evaluation,
                    CompiledEvaluation::ZScore { .. }
                )
            });
            (
                float_column(input, index),
                compiled.preparation[&index],
                variance,
                outputs,
            )
        })
        .collect::<Vec<_>>();
    for group in ranges {
        for (column, needs, variance, outputs) in &inputs {
            if needs.order {
                let prepared = prepare_float_column(column, group.clone(), *needs);
                for &ordinal in outputs {
                    builders[ordinal]
                        .append(prepared.evaluate(&compiled.outputs[ordinal].evaluation));
                }
            } else {
                let values = (*column).slice(group.start, group.len());
                let stats = if *variance {
                    accumulate::<true>(&values)
                } else {
                    accumulate::<false>(&values)
                };
                for &ordinal in outputs {
                    let OutputBuilder::Float(builder) = &mut builders[ordinal] else {
                        unreachable!("moment outputs are Float64")
                    };
                    append_statistic(
                        builder,
                        &values,
                        stats,
                        &compiled.outputs[ordinal].evaluation,
                    );
                }
            }
        }
        for &(ordinal, dependent, independent, minimum) in &regressions {
            let values = residual_column(input, group.clone(), dependent, independent, minimum);
            builders[ordinal].append(GroupColumn::Float(values));
        }
    }
    builders.into_iter().map(OutputBuilder::finish).collect()
}

#[cfg(test)]
enum OutputBuilder {
    Original(ArrayRef),
    Float(Float64Builder),
    Boolean(BooleanBuilder),
}

#[cfg(test)]
impl OutputBuilder {
    fn new(data_type: &DataType, capacity: usize) -> Self {
        match data_type {
            DataType::Float64 => Self::Float(Float64Builder::with_capacity(capacity)),
            DataType::Boolean => Self::Boolean(BooleanBuilder::with_capacity(capacity)),
            _ => unreachable!("columnar cross-section outputs are Float64 or Boolean"),
        }
    }

    fn append(&mut self, values: GroupColumn) {
        match (self, values) {
            (Self::Float(builder), GroupColumn::Float(values)) => builder.extend(values),
            (Self::Boolean(builder), GroupColumn::Boolean(values)) => builder.extend(values),
            (Self::Float(builder), GroupColumn::Mean(Some(mean), n)) => {
                builder.append_value_n(mean, n);
            }
            (Self::Float(builder), GroupColumn::Mean(None, n)) => builder.append_nulls(n),
            _ => unreachable!("compiled output and builder must have the same type"),
        }
    }

    fn finish(self) -> ArrayRef {
        match self {
            Self::Original(column) => column,
            Self::Float(mut builder) => Arc::new(builder.finish()),
            Self::Boolean(mut builder) => Arc::new(builder.finish()),
        }
    }
}
