//! Ordered zero-tolerance joins, after the ordinary native ASOF recognizer.
//! A task owns one contiguous slice of the left input. Its only mutable
//! index contains winners for the timestamp currently being probed.

use std::{cmp::Reverse, sync::Arc};

use ahash::RandomState;
use datafusion::{
    arrow::{
        array::{Array, Float64Array, StringArray, TimestampMicrosecondArray, UInt64Array},
        datatypes::{ArrowNativeType, DataType, SchemaRef},
        record_batch::RecordBatch,
    },
    common::{DataFusionError, Result, runtime::SpawnedTask},
    physical_plan::{
        SendableRecordBatchStream, metrics::BaselineMetrics, stream::RecordBatchStreamAdapter,
    },
};
use futures::{StreamExt, stream};
use hashbrown::{HashMap, HashSet};
use tokio_util::sync::CancellationToken;

use super::{AsofSpec, NativeInput};

// Bound both duplicate work at tile boundaries and per-worker scratch. Larger
// groups use the original per-key index instead of rebuilding a large map.
const MAX_TIME_ROWS: usize = 4096;
const TILE_ROWS: usize = 8192;
const MAX_PARALLELISM: usize = 4;

#[derive(Debug)]
struct Prices {
    times: TimestampMicrosecondArray,
    keys: StringArray,
    seq: UInt64Array,
    values: Float64Array,
}

#[derive(Debug)]
pub(in crate::datafusion) struct OrderedAsof {
    left: NativeInput,
    probe: Arc<Probe>,
    lanes: usize,
    offload: bool,
}

#[derive(Debug)]
struct Probe {
    time: usize,
    key: usize,
    output: usize,
    right: Vec<Prices>,
    share_prices: bool,
}

// Do not keep a large price allocation alive for a much smaller result.
// Consecutive slices can share an allocation. FFI slices can report a
// growing visible prefix, so charge the largest reported capacity per run.
fn price_buffers_fit(right: &[Prices], rows: usize) -> bool {
    let mut remaining = (rows * size_of::<f64>()).next_multiple_of(64);
    let mut previous = None;
    let mut charged = 0;
    for block in right {
        let buffer = block.values.values().inner();
        if previous != Some(buffer.data_ptr()) {
            previous = Some(buffer.data_ptr());
            charged = 0;
        }
        let extra = buffer.capacity().saturating_sub(charged);
        if extra > remaining {
            return false;
        }
        remaining -= extra;
        charged += extra;
    }
    true
}

impl Prices {
    fn read(batch: &RecordBatch, spec: &AsofSpec) -> Option<Self> {
        Some(Self {
            times: batch
                .column(spec.right_time)
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()?
                .clone(),
            keys: batch
                .column(spec.right_key)
                .as_any()
                .downcast_ref::<StringArray>()?
                .clone(),
            seq: batch
                .column(spec.right_sequence)
                .as_any()
                .downcast_ref::<UInt64Array>()?
                .clone(),
            values: batch
                .column(spec.right_output)
                .as_any()
                .downcast_ref::<Float64Array>()?
                .clone(),
        })
    }
}

// A timestamp may continue across both probe tiles and Arrow batches.
#[derive(Default)]
struct TimeRun {
    stamp: Option<i64>,
    width: usize,
    pieces: usize,
}

impl TimeRun {
    fn extend(&mut self, group: &[i64]) -> Option<()> {
        let stamp = group[0];
        if self.stamp.is_some_and(|previous| previous > stamp) {
            return None;
        }
        if self.stamp != Some(stamp) {
            self.stamp = Some(stamp);
            self.width = 0;
            self.pieces = 0;
        }
        self.width += group.len();
        self.pieces += 1;
        // Each left piece can rebuild the same right-side winners.
        (self.width <= MAX_TIME_ROWS && self.pieces <= 4).then_some(())
    }
}

// Compare entire blocks of equal timestamps at once. The first unequal
// block still needs a scalar scan, even if its endpoints match.
fn time_groups(mut times: &[i64]) -> impl Iterator<Item = &[i64]> {
    std::iter::from_fn(move || {
        let &stamp = times.first()?;
        if times.get(1) != Some(&stamp) {
            return times.split_off(..1);
        }
        let mut tail = times;
        while let Some((block, rest)) = tail.split_first_chunk::<8>()
            && block.iter().all(|&time| time == stamp)
        {
            tail = rest;
        }
        let width = times.len() - tail.len() + tail.iter().take_while(|&&t| t == stamp).count();
        times.split_off(..width)
    })
}

fn ordered_time(
    input: &NativeInput,
    index: usize,
    size: usize,
    stop: &CancellationToken,
) -> Option<usize> {
    let mut run = TimeRun::default();
    let mut rows = 0;
    for batch in input.batches.iter() {
        let times = batch
            .column(index)
            .as_any()
            .downcast_ref::<TimestampMicrosecondArray>()?;
        if times.null_count() != 0 {
            return None;
        }
        for tile in times.values().chunks(size) {
            if stop.is_cancelled() {
                return None;
            }
            for group in time_groups(tile) {
                run.extend(group)?;
            }
            rows += tile.len();
        }
    }
    Some(rows)
}

fn ordered_sizes(
    spec: &AsofSpec,
    batch_size: usize,
    stop: &CancellationToken,
) -> Option<(usize, usize)> {
    if spec.left.schema.field(spec.left_output).data_type() != &DataType::UInt64
        || spec.right.schema.field(spec.right_output).data_type() != &DataType::Float64
    {
        return None;
    }
    let size = batch_size.min(TILE_ROWS);
    let rows = ordered_time(&spec.left, spec.left_time, size, stop)?;
    // Preflight a conservative ceiling including two validity bitmaps.
    // Larger results must use the existing bounded serial collector.
    if rows == 0 || rows > crate::datafusion::MAX_SQL_RESULT_BYTES / 18 {
        return None;
    }
    // Identical timestamp arrays have the same nulls, slices and group
    // boundaries. Reuse admission only when the probe tile size also matches.
    let right_rows = if shared_times(spec, size) {
        rows
    } else {
        ordered_time(&spec.right, spec.right_time, TILE_ROWS, stop)?
    };
    Some((rows, right_rows))
}

fn shared_times(spec: &AsofSpec, size: usize) -> bool {
    let left = &spec.left.batches;
    let right = &spec.right.batches;
    size == TILE_ROWS
        && left.len() == right.len()
        && left
            .iter()
            .zip(right.iter())
            .all(|(a, b)| Arc::ptr_eq(a.column(spec.left_time), b.column(spec.right_time)))
}

impl OrderedAsof {
    pub(in crate::datafusion) fn try_new(
        spec: AsofSpec,
        partitions: usize,
        batch_size: usize,
        stop: &CancellationToken,
    ) -> Option<Self> {
        let (rows, right_rows) = ordered_sizes(&spec, batch_size, stop)?;
        let right = spec
            .right
            .batches
            .iter()
            .filter(|b| b.num_rows() != 0)
            .map(|batch| Prices::read(batch, &spec))
            .collect::<Option<Vec<_>>>()?;
        let lanes = partitions
            .clamp(1, MAX_PARALLELISM)
            .min(rows.div_ceil(TILE_ROWS));
        Some(Self {
            left: spec.left,
            probe: Arc::new(Probe {
                time: spec.left_time,
                key: spec.left_key,
                output: spec.left_output,
                share_prices: price_buffers_fit(&right, rows),
                right,
            }),
            lanes,
            offload: rows >= TILE_ROWS || right_rows >= TILE_ROWS,
        })
    }

    pub(in crate::datafusion) fn parallelism(&self) -> usize {
        self.lanes
    }

    pub(in crate::datafusion) fn execute(
        &self,
        schema: SchemaRef,
        size: usize,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let size = size.min(TILE_ROWS);
        let batches = Arc::clone(&self.left.batches);
        let chunks = (0..batches.len()).flat_map(move |index| {
            let batch = batches[index].clone();
            let rows = batch.num_rows();
            (0..rows)
                .step_by(size)
                .map(move |start| batch.slice(start, size.min(rows - start)))
        });
        let probe = Arc::clone(&self.probe);
        let output = Arc::clone(&schema);
        let lanes = self.lanes;
        let offload = self.offload;
        // A clone of BaselineMetrics records the partition end on drop.
        // The partition stays live until the last probe releases its handle.
        let metrics = Arc::new(metrics);
        let work = stream::iter(chunks)
            .map(move |chunk| {
                let probe = Arc::clone(&probe);
                let output = Arc::clone(&output);
                let metrics = Arc::clone(&metrics);
                async move {
                    if !offload {
                        return probe.run(&chunk, output, &metrics, None);
                    }
                    // Dropping the stream aborts queued jobs and asks running
                    // probes to stop. No task may publish directly to the caller.
                    let stop = CancellationToken::new();
                    let _guard = stop.clone().drop_guard();
                    SpawnedTask::spawn_blocking(move || {
                        probe.run(&chunk, output, &metrics, Some(&stop))
                    })
                    .await
                    .map_err(|error| DataFusionError::Execution(error.to_string()))?
                }
            })
            .buffered(lanes);
        Box::pin(RecordBatchStreamAdapter::new(schema, work))
    }
}

#[derive(Clone, Copy)]
struct Winner<'a> {
    block: &'a Prices,
    row: usize,
}

impl Winner<'_> {
    fn rank(self) -> Option<Reverse<u64>> {
        self.block
            .seq
            .is_valid(self.row)
            .then(|| Reverse(self.block.seq.value(self.row)))
    }

    fn value(&self) -> Option<f64> {
        self.block
            .values
            .is_valid(self.row)
            .then(|| self.block.values.value(self.row))
    }
}

type Winners<'a> = HashMap<&'a str, Winner<'a>, RandomState>;

fn check_cancelled(stop: Option<&CancellationToken>) -> Result<()> {
    if stop.is_some_and(CancellationToken::is_cancelled) {
        return Err(DataFusionError::Execution(
            "ordered ASOF probe cancelled".into(),
        ));
    }
    Ok(())
}

// Nulls have already been excluded. Equal bytes alone cannot distinguish
// different string boundaries. Compare offsets relative to each slice.
fn same_keys(
    left: &StringArray,
    left_row: usize,
    right: &StringArray,
    right_row: usize,
    count: usize,
) -> bool {
    let a = &left.value_offsets()[left_row..=left_row + count];
    let b = &right.value_offsets()[right_row..=right_row + count];
    if std::ptr::eq(a, b) && std::ptr::eq(left.value_data(), right.value_data()) {
        return true;
    }
    let lhs = &left.value_data()[a[0].as_usize()..a[count].as_usize()];
    let rhs = &right.value_data()[b[0].as_usize()..b[count].as_usize()];
    lhs == rhs && a.iter().zip(b).all(|(x, y)| x - a[0] == y - b[0])
}

fn distinct_keys<'a>(
    keys: &'a StringArray,
    rows: std::ops::Range<usize>,
    seen: &mut HashSet<&'a str, RandomState>,
) -> bool {
    let mut values = rows.map(|row| keys.value(row));
    if values.clone().is_sorted_by(|a, b| a < b) {
        return true;
    }
    seen.clear();
    values.all(|key| seen.insert(key))
}

fn matching_prefix(
    keys: &StringArray,
    times: &[i64],
    right: &StringArray,
    start: usize,
    stop: Option<&CancellationToken>,
) -> usize {
    let mut row = 0;
    let mut previous = 0;
    let mut seen = HashSet::with_hasher(RandomState::new());
    for group in times.chunk_by(|a, b| a == b) {
        let count = group.len();
        if stop.is_some_and(CancellationToken::is_cancelled)
            || !same_keys(keys, row, right, start + row, count)
        {
            break;
        }
        // A repeated sequence inherits the prior complete group's
        // uniqueness, even if the keys are in arbitrary order.
        let repeated = previous == count && same_keys(keys, row - count, keys, row, count);
        if !repeated && !distinct_keys(keys, row..row + count, &mut seen) {
            break;
        }
        previous = count;
        row += count;
    }
    row
}

impl Probe {
    fn complete_non_null_range(
        &self,
        first: usize,
        stamp: i64,
        last: i64,
        width: usize,
    ) -> Option<(&Prices, std::ops::Range<usize>)> {
        let block = self.right.get(first)?;
        if block.keys.null_count() != 0 || block.values.null_count() != 0 {
            return None;
        }
        let times = block.times.values();
        let start = times.partition_point(|&t| t < stamp);
        let end = start + width;
        if times.get(end - 1) != Some(&last)
            || times.get(end) == Some(&last)
            || (end == times.len()
                && self
                    .right
                    .get(first + 1)
                    .is_some_and(|next| next.times.value(0) == last))
        {
            return None;
        }
        Some((block, start..end))
    }

    // A complete timestamp group with identical strictly increasing keys
    // has exactly one right winner per row. Borrow its values during append.
    fn aligned_prices(
        &self,
        first: usize,
        stamp: i64,
        left: &StringArray,
        rows: std::ops::Range<usize>,
        stop: Option<&CancellationToken>,
    ) -> Option<&[f64]> {
        let (block, right) = self.complete_non_null_range(first, stamp, stamp, rows.len())?;
        Self::check_keys(left, rows, block, right.start, stop)?;
        Some(&block.values.values()[right])
    }

    fn check_keys(
        left: &StringArray,
        rows: std::ops::Range<usize>,
        block: &Prices,
        start: usize,
        stop: Option<&CancellationToken>,
    ) -> Option<()> {
        let mut previous = None;
        for (i, j) in rows.zip(start..) {
            if i.is_multiple_of(256) && stop.is_some_and(CancellationToken::is_cancelled) {
                return None;
            }
            let key = block.keys.value(j);
            if left.value(i) != key || previous.is_some_and(|prior| prior >= key) {
                return None;
            }
            previous = Some(key);
        }
        Some(())
    }

    // Preserve the verified prefix if keys diverge late in the tile.
    // Only a complete tile can return the slice directly to the caller.
    fn aligned_prefix(
        &self,
        keys: &StringArray,
        times: &[i64],
        stop: Option<&CancellationToken>,
    ) -> Option<Float64Array> {
        let stamp = *times.first()?;
        let first = self
            .right
            .partition_point(|b| b.times.value(b.times.len() - 1) < stamp);
        let last = *times.last()?;
        let (block, range) = self.complete_non_null_range(first, stamp, last, times.len())?;
        if &block.times.values()[range.clone()] != times {
            return None;
        }
        let row = matching_prefix(keys, times, &block.keys, range.start, stop);
        (row != 0).then(|| Float64Array::new(block.values.values().slice(range.start, row), None))
    }

    fn fill<'a>(&'a self, first: usize, stamp: i64, winners: &mut Winners<'a>) {
        winners.clear();
        for block in &self.right[first..] {
            if block.times.value(0) > stamp {
                break;
            }
            let start = block.times.values().partition_point(|&t| t < stamp);
            for i in start..block.times.len() {
                if block.times.value(i) != stamp {
                    return;
                }
                if block.keys.is_null(i) {
                    continue;
                }
                let candidate = Winner { block, row: i };
                // DESC NULLS FIRST. Equal sequences retain the first row,
                // even when the same timestamp spans two right batches.
                winners
                    .entry(block.keys.value(i))
                    .and_modify(|current| {
                        if candidate.rank() < current.rank() {
                            *current = candidate;
                        }
                    })
                    .or_insert(candidate);
            }
        }
    }

    fn run(
        &self,
        left: &RecordBatch,
        schema: SchemaRef,
        metrics: &BaselineMetrics,
        stop: Option<&CancellationToken>,
    ) -> Result<RecordBatch> {
        let elapsed = metrics.elapsed_compute().timer();
        let keys = left
            .column(self.key)
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("validated Utf8 key");
        let times = left
            .column(self.time)
            .as_any()
            .downcast_ref::<TimestampMicrosecondArray>()
            .expect("validated time");
        let prefix = if self.share_prices && keys.null_count() == 0 {
            self.aligned_prefix(keys, times.values(), stop)
        } else {
            None
        };
        let prices = match prefix {
            Some(values) if values.len() == keys.len() => values,
            partial => {
                let prefix = partial
                    .as_ref()
                    .map_or(&[][..], |array| array.values().as_ref());
                self.gather_prices(keys, times, prefix, stop)?
            }
        };
        let output = RecordBatch::try_new(
            schema,
            vec![Arc::clone(left.column(self.output)), Arc::new(prices)],
        )?;
        metrics.record_output(output.num_rows());
        elapsed.done();
        Ok(output)
    }

    fn gather_prices(
        &self,
        keys: &StringArray,
        times: &TimestampMicrosecondArray,
        prefix: &[f64],
        stop: Option<&CancellationToken>,
    ) -> Result<Float64Array> {
        let mut winners = Winners::with_hasher(RandomState::new());
        let mut prices = Float64Array::builder(keys.len());
        prices.append_slice(prefix);
        let mut row = prefix.len();
        for group in times.values()[row..].chunk_by(|a, b| a == b) {
            let stamp = group[0];
            let first = self
                .right
                .partition_point(|b| b.times.value(b.times.len() - 1) < stamp);
            let rows = row..row + group.len();
            if keys.null_count() == 0
                && let Some(values) = self.aligned_prices(first, stamp, keys, rows.clone(), stop)
            {
                prices.append_slice(values);
            } else {
                check_cancelled(stop)?;
                self.fill(first, stamp, &mut winners);
                for i in rows {
                    if i.is_multiple_of(256) {
                        check_cancelled(stop)?;
                    }
                    let winner = keys
                        .is_valid(i)
                        .then(|| winners.get(keys.value(i)))
                        .flatten();
                    prices.append_option(winner.and_then(Winner::value));
                }
            }
            row += group.len();
        }
        Ok(prices.finish())
    }
}

#[cfg(test)]
mod memory_tests {
    use super::*;
    use crate::datafusion::datafusion_join::tests::{batch, combined};
    use datafusion::arrow::datatypes::Schema;
    use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;

    #[test]
    fn timestamp_groups_preserve_every_boundary_inside_equal_runs() {
        let mut times = [i64::MIN; 35];
        for i in 0..times.len() {
            times[i] = i64::MAX;
            for start in 0..=times.len() {
                let slice = &times[start..];
                assert!(time_groups(slice).eq(slice.chunk_by(|a, b| a == b)));
            }
            times[i] = i64::MIN;
        }
    }

    fn plan(left: &RecordBatch, right: Vec<RecordBatch>) -> (Arc<Probe>, SchemaRef) {
        let spec = AsofSpec {
            left: NativeInput {
                schema: left.schema(),
                batches: Arc::from([left.clone()]),
            },
            right: NativeInput {
                schema: right[0].schema(),
                batches: right.into(),
            },
            left_time: 0,
            right_time: 0,
            left_key: 2,
            right_key: 2,
            left_output: 1,
            right_sequence: 1,
            right_output: 3,
        };
        let schema = Arc::new(Schema::new(vec![
            spec.left.schema.field(1).clone(),
            spec.right.schema.field(3).clone(),
        ]));
        let probe = OrderedAsof::try_new(spec, 1, TILE_ROWS, &CancellationToken::new())
            .unwrap()
            .probe;
        (probe, schema)
    }

    fn values(batch: &RecordBatch, column: usize) -> &Float64Array {
        batch.column(column).as_any().downcast_ref().unwrap()
    }

    #[test]
    fn ordered_memory_avoids_winner_map_for_aligned_unique_keys() {
        let keys = (0..2048).map(|i| format!("key-{i:04}")).collect::<Vec<_>>();
        let rows = keys
            .iter()
            .map(|key| (10, 1, key.as_str(), Some(2.0)))
            .collect::<Vec<_>>();
        let block = combined(&batch(&rows));
        let (probe, schema) = plan(&block, vec![block.clone()]);
        let metrics = BaselineMetrics::new(&ExecutionPlanMetricsSet::default(), 0);
        let cost = allocation_counter::measure(|| {
            let result = probe.run(&block, schema, &metrics, None).unwrap();
            assert_eq!(result.column(1), block.column(3));
            assert!(
                values(&result, 1)
                    .values()
                    .ptr_eq(values(&block, 3).values())
            );
        });
        assert!(cost.bytes_max < 4096, "{cost:?}");
    }

    #[test]
    fn distinct_inputs_reuse_aligned_slices_but_not_oversized_allocations() {
        let left = combined(&batch(&[
            (1, 8, "A", None),
            (1, 9, "B", None),
            (2, 10, "B", None),
            (2, 11, "D", None),
        ]));
        let right = combined(&batch(&[
            (1, 1, "A", Some(3.)),
            (1, 2, "B", Some(4.)),
            (2, 3, "B", Some(5.)),
            (2, 4, "D", Some(6.)),
        ]));
        let metrics = BaselineMetrics::new(&ExecutionPlanMetricsSet::default(), 0);
        let (probe, schema) = plan(&left, vec![right.slice(0, 2), right.slice(2, 2)]);
        let result = probe
            .run(&left.slice(2, 2), schema, &metrics, None)
            .unwrap();
        assert_eq!(values(&result, 1), &Float64Array::from(vec![5., 6.]));
        assert!(
            values(&result, 1)
                .values()
                .ptr_eq(&values(&right, 3).values().slice(2, 2))
        );
        let big = combined(&batch(&vec![(1, 1, "A", Some(7.)); 8192]));
        let tiny = left.slice(0, 1);
        let (probe, schema) = plan(&tiny, vec![big.slice(0, 1)]);
        let result = probe.run(&tiny, schema, &metrics, None).unwrap();
        assert_eq!(values(&result, 1), &Float64Array::from(vec![7.]));
        assert_ne!(
            values(&result, 1).values().inner().data_ptr(),
            values(&big, 3).values().inner().data_ptr()
        );
    }

    #[test]
    fn partial_tile_does_not_borrow_a_later_duplicate_or_skip_missing_prices() {
        let left = combined(&batch(&[(1, 9, "A", None), (2, 10, "B", None)]));
        let right = combined(&batch(&[
            (1, 1, "A", Some(3.)),
            (2, 1, "B", Some(4.)),
            (2, 2, "B", Some(5.)),
        ]));
        let metrics = BaselineMetrics::new(&ExecutionPlanMetricsSet::default(), 0);
        let (probe, schema) = plan(&left, vec![right.slice(0, 2), right.slice(2, 1)]);
        let result = probe.run(&left, schema, &metrics, None).unwrap();
        assert_eq!(values(&result, 1), &Float64Array::from(vec![3., 5.]));
        let (probe, schema) = plan(&left, vec![right.slice(0, 1)]);
        let result = probe.run(&left, schema, &metrics, None).unwrap();
        assert_eq!(
            values(&result, 1),
            &Float64Array::from(vec![Some(3.), None])
        );
    }

    #[test]
    fn matching_endpoints_still_require_equal_times_and_keys_inside_the_tile() {
        let left = combined(&batch(&[
            (1, 10, "A", None),
            (2, 11, "B", None),
            (3, 12, "C", None),
        ]));
        let metrics = BaselineMetrics::new(&ExecutionPlanMetricsSet::default(), 0);
        for (middle, key, expected) in [
            (2, "C", vec![Some(1.), Some(2.), Some(3.)]),
            (1, "C", vec![Some(1.), None, Some(3.)]),
            (2, "D", vec![Some(1.), Some(2.), None]),
        ] {
            let right = combined(&batch(&[
                (1, 1, "A", Some(1.)),
                (middle, 2, "B", Some(2.)),
                (3, 3, key, Some(3.)),
            ]));
            let (probe, schema) = plan(&left, vec![right.clone()]);
            let result = probe.run(&left, schema, &metrics, None).unwrap();
            let out = values(&result, 1);
            assert_eq!(out, &Float64Array::from(expected));
            assert_eq!(
                out.values().ptr_eq(values(&right, 3).values()),
                middle == 2 && key == "C"
            );
        }
    }

    #[test]
    fn reuse_repeated_unsorted_keys_only_when_string_boundaries_match() {
        let rows = [
            (1, 1, "ba", Some(1.)),
            (1, 2, "b", Some(2.)),
            (1, 3, "ab", Some(3.)),
            (2, 4, "ba", Some(4.)),
            (2, 5, "b", Some(5.)),
            (2, 6, "ab", Some(6.)),
        ];
        let left = combined(&batch(&rows));
        let metrics = BaselineMetrics::new(&ExecutionPlanMetricsSet::default(), 0);
        let right = combined(&batch(&rows));
        let (probe, schema) = plan(&left, vec![right.clone()]);
        let result = probe.run(&left, schema, &metrics, None).unwrap();
        assert!(
            values(&result, 1)
                .values()
                .ptr_eq(values(&right, 3).values())
        );

        // Both groups spell "babab". Moving the first boundary adds a duplicate.
        let mut changed = rows;
        changed[3].2 = "b";
        changed[4].2 = "ab";
        let right = combined(&batch(&changed));
        let (probe, schema) = plan(&left, vec![right.clone()]);
        let result = probe.run(&left, schema.clone(), &metrics, None).unwrap();
        assert_eq!(
            values(&result, 1),
            &Float64Array::from(vec![Some(1.), Some(2.), Some(3.), None, Some(4.), Some(6.)])
        );
        let result = probe.run(&right, schema, &metrics, None).unwrap();
        assert_eq!(
            values(&result, 1),
            &Float64Array::from(vec![1., 2., 3., 4., 6., 6.])
        );
    }
}
