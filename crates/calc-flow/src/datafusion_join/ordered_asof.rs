//! Ordered zero-tolerance joins, after the ordinary native ASOF recognizer.
//! A task owns one contiguous slice of the left input. Its only mutable
//! index contains winners for the timestamp currently being probed.

use std::{cmp::Reverse, sync::Arc};

use ahash::RandomState;
use datafusion::{
    arrow::{
        array::{Array, Float64Array, StringArray, TimestampMicrosecondArray, UInt64Array},
        datatypes::{DataType, SchemaRef},
        record_batch::RecordBatch,
    },
    common::{DataFusionError, Result, runtime::SpawnedTask},
    physical_plan::{
        SendableRecordBatchStream, metrics::BaselineMetrics, stream::RecordBatchStreamAdapter,
    },
};
use futures::{StreamExt, stream};
use hashbrown::HashMap;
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
            for group in tile.chunk_by(|a, b| a == b) {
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
    let right_rows = ordered_time(&spec.right, spec.right_time, TILE_ROWS, stop)?;
    Some((rows, right_rows))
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

type Winners<'a> = HashMap<&'a str, (Option<u64>, Option<f64>), RandomState>;

impl Probe {
    fn complete_non_null_group(
        &self,
        first: usize,
        stamp: i64,
        width: usize,
    ) -> Option<(&Prices, std::ops::Range<usize>)> {
        let block = self.right.get(first)?;
        if block.keys.null_count() != 0 || block.values.null_count() != 0 {
            return None;
        }
        let times = block.times.values();
        let start = times.partition_point(|&t| t < stamp);
        let end = start + width;
        if times.get(end - 1) != Some(&stamp)
            || times.get(end) == Some(&stamp)
            || (end == times.len()
                && self
                    .right
                    .get(first + 1)
                    .is_some_and(|next| next.times.value(0) == stamp))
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
        let (block, right) = self.complete_non_null_group(first, stamp, rows.len())?;
        let mut previous = None;
        for (i, j) in rows.zip(right.clone()) {
            if i.is_multiple_of(256) && stop.is_some_and(CancellationToken::is_cancelled) {
                return None;
            }
            let key = block.keys.value(j);
            if left.value(i) != key || previous.is_some_and(|prior| prior >= key) {
                return None;
            }
            previous = Some(key);
        }
        Some(&block.values.values()[right])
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
                let seq = block.seq.is_valid(i).then(|| block.seq.value(i));
                let value = block.values.is_valid(i).then(|| block.values.value(i));
                let current = winners.entry(block.keys.value(i)).or_insert((seq, value));
                // DESC NULLS FIRST. Equal sequences retain the first row,
                // even when the same timestamp spans two right batches.
                if seq.map(Reverse) < current.0.map(Reverse) {
                    *current = (seq, value);
                }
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
        let mut winners = Winners::with_hasher(RandomState::new());
        let mut prices = Float64Array::builder(left.num_rows());
        let check = || {
            if stop.is_some_and(CancellationToken::is_cancelled) {
                return Err(DataFusionError::Execution(
                    "ordered ASOF probe cancelled".into(),
                ));
            }
            Ok(())
        };
        let mut row = 0;
        for group in times.values().chunk_by(|a, b| a == b) {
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
                check()?;
                self.fill(first, stamp, &mut winners);
                for i in rows {
                    if i.is_multiple_of(256) {
                        check()?;
                    }
                    if keys.is_null(i) {
                        prices.append_null();
                    } else {
                        prices
                            .append_option(winners.get(keys.value(i)).and_then(|winner| winner.1));
                    }
                }
            }
            row += group.len();
        }
        let output = RecordBatch::try_new(
            schema,
            vec![
                Arc::clone(left.column(self.output)),
                Arc::new(prices.finish()),
            ],
        )?;
        metrics.record_output(output.num_rows());
        elapsed.done();
        Ok(output)
    }
}

#[cfg(test)]
#[test]
fn ordered_memory_avoids_winner_map_for_aligned_unique_keys() {
    use super::tests::batch;
    use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;

    let keys = (0..2048).map(|i| format!("key-{i:04}")).collect::<Vec<_>>();
    let rows = keys
        .iter()
        .map(|key| (10, 1, key.as_str(), Some(2.0)))
        .collect::<Vec<_>>();
    let data = batch(&rows);
    let mut input = NativeInput::new(&data).unwrap();
    let block = super::tests::combined(&data);
    input.batches = Arc::from([block.clone()]);
    let spec = AsofSpec {
        left: input.clone(),
        right: input,
        left_time: 0,
        right_time: 0,
        left_key: 2,
        right_key: 2,
        left_output: 1,
        right_sequence: 1,
        right_output: 3,
    };
    let schema = Arc::new(datafusion::arrow::datatypes::Schema::new(vec![
        spec.left.schema.field(1).clone(),
        spec.right.schema.field(3).clone(),
    ]));
    let probe = OrderedAsof::try_new(spec, 1, TILE_ROWS, &CancellationToken::new())
        .unwrap()
        .probe;
    let metrics = BaselineMetrics::new(&ExecutionPlanMetricsSet::default(), 0);
    let cost = allocation_counter::measure(|| {
        let result = probe
            .run(&block, Arc::clone(&schema), &metrics, None)
            .unwrap();
        assert_eq!(result.column(1), block.column(3));
    });
    assert!(cost.bytes_max < 32 * 1024, "{cost:?}");
}
