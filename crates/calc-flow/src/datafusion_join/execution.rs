use std::sync::Arc;

use ahash::RandomState;
use datafusion::{
    arrow::{
        array::{
            Array, ArrayRef, Float64Array, PrimitiveArray, StringArray, UInt64Array, UInt64Builder,
            cast::AsArray,
            types::{
                TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
                TimestampSecondType,
            },
        },
        compute::{concat, concat_batches, take},
        datatypes::{DataType, Schema, SchemaRef, TimeUnit},
        error::ArrowError,
        record_batch::RecordBatch,
    },
    common::{DataFusionError, Result as DataFusionResult},
    physical_plan::{
        SendableRecordBatchStream, metrics::BaselineMetrics, stream::RecordBatchStreamAdapter,
    },
};
use futures::stream;

use super::{AsofSpec, BandSpec, JoinSpec, NativeInput};

pub(in crate::datafusion) fn execute(
    spec: &JoinSpec,
    schema: SchemaRef,
    batch_size: usize,
    metrics: BaselineMetrics,
    partition: usize,
    partitions: usize,
) -> SendableRecordBatchStream {
    let state = StreamState::New(Box::new(NewState {
        spec: spec.clone(),
        schema: Arc::clone(&schema),
        batch_size,
        partition,
        partitions,
    }));
    let metrics = Arc::new(metrics);
    let output = stream::try_unfold(state, move |state| {
        let metrics = Arc::clone(&metrics);
        async move {
            let timer = metrics.elapsed_compute().timer();
            let (state, batch) = match state {
                StreamState::New(state) => {
                    let NewState {
                        spec,
                        schema,
                        batch_size,
                        partition,
                        partitions,
                    } = *state;
                    let mut state = State::new(&spec, schema, batch_size, partition, partitions)?;
                    let batch = state.next_batch()?;
                    (state, batch)
                }
                StreamState::Running(mut state) => {
                    let batch = state.next_batch()?;
                    (state, batch)
                }
            };
            if let Some(batch) = &batch {
                metrics.record_output(batch.num_rows());
            }
            timer.done();
            Ok(batch.map(|batch| (batch, StreamState::Running(state))))
        }
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, output))
}

struct NewState {
    spec: JoinSpec,
    schema: SchemaRef,
    batch_size: usize,
    partition: usize,
    partitions: usize,
}

enum StreamState {
    New(Box<NewState>),
    Running(State),
}

enum State {
    Asof(Box<AsofState>),
    Band(Box<BandState>),
}

impl State {
    fn new(
        spec: &JoinSpec,
        schema: SchemaRef,
        batch_size: usize,
        partition: usize,
        partitions: usize,
    ) -> DataFusionResult<Self> {
        let batch_size = batch_size.clamp(1, 65_536);
        Ok(match spec {
            JoinSpec::Asof(spec) => Self::Asof(Box::new(AsofState::new(spec, schema, batch_size)?)),
            JoinSpec::Band(spec) => Self::Band(Box::new(BandState::new(
                spec, schema, batch_size, partition, partitions,
            )?)),
        })
    }

    fn next_batch(&mut self) -> DataFusionResult<Option<RecordBatch>> {
        match self {
            Self::Asof(state) => state.next_batch(),
            Self::Band(state) => state.next_batch(),
        }
    }
}

fn arrow(error: ArrowError) -> DataFusionError {
    DataFusionError::ArrowError(Box::new(error), None)
}

fn project_columns(
    input: &NativeInput,
    columns: &[usize],
) -> DataFusionResult<(RecordBatch, Vec<usize>)> {
    let mut selected = Vec::new();
    let mut indices = Vec::with_capacity(columns.len());
    for &column in columns {
        let index = if let Some(index) = selected.iter().position(|existing| *existing == column) {
            index
        } else {
            selected.push(column);
            selected.len() - 1
        };
        indices.push(index);
    }
    let schema = Arc::new(Schema::new_with_metadata(
        selected
            .iter()
            .map(|&index| input.schema.field(index).clone())
            .collect::<Vec<_>>(),
        input.schema.metadata().clone(),
    ));
    let batches = input
        .batches
        .iter()
        .map(|batch| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                selected
                    .iter()
                    .map(|&index| batch.column(index).clone())
                    .collect(),
            )
            .map_err(arrow)
        })
        .collect::<DataFusionResult<Vec<_>>>()?;
    let projected = match batches.as_slice() {
        [] => RecordBatch::new_empty(schema),
        [single] => single.clone(),
        _ => concat_batches(&schema, &batches).map_err(arrow)?,
    };
    Ok((projected, indices))
}

#[derive(Clone, Debug)]
enum Timestamps {
    Second(PrimitiveArray<TimestampSecondType>),
    Millisecond(PrimitiveArray<TimestampMillisecondType>),
    Microsecond(PrimitiveArray<TimestampMicrosecondType>),
    Nanosecond(PrimitiveArray<TimestampNanosecondType>),
}

impl Timestamps {
    fn len(&self) -> usize {
        match self {
            Self::Second(values) => values.len(),
            Self::Millisecond(values) => values.len(),
            Self::Microsecond(values) => values.len(),
            Self::Nanosecond(values) => values.len(),
        }
    }

    fn get(&self, row: usize) -> Option<i64> {
        macro_rules! value {
            ($values:expr) => {
                (!$values.is_null(row)).then(|| $values.value(row))
            };
        }
        match self {
            Self::Second(values) => value!(values),
            Self::Millisecond(values) => value!(values),
            Self::Microsecond(values) => value!(values),
            Self::Nanosecond(values) => value!(values),
        }
    }
}

fn timestamps(array: &ArrayRef) -> DataFusionResult<Timestamps> {
    Ok(match array.data_type() {
        DataType::Timestamp(TimeUnit::Second, _) => {
            Timestamps::Second(array.as_primitive::<TimestampSecondType>().clone())
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            Timestamps::Millisecond(array.as_primitive::<TimestampMillisecondType>().clone())
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            Timestamps::Microsecond(array.as_primitive::<TimestampMicrosecondType>().clone())
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            Timestamps::Nanosecond(array.as_primitive::<TimestampNanosecondType>().clone())
        }
        other => {
            return Err(DataFusionError::Internal(format!(
                "native join expected a timestamp column, got {other}"
            )));
        }
    })
}

#[cfg(test)]
thread_local! {
    static ASOF_OUTPUT_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn take_asof_output_rows() -> usize {
    ASOF_OUTPUT_ROWS.with(|count| count.replace(0))
}

#[derive(Clone, Copy, Debug)]
struct AsofEntry {
    time: i64,
    row: usize,
}

type AsofEntries = Vec<AsofEntry>;
type AsofMap = hashbrown::HashMap<String, AsofEntries, RandomState>;

enum AsofLeftOutput {
    Primitive(usize),
    Projected(ArrayRef),
}

impl AsofLeftOutput {
    fn new(spec: &AsofSpec) -> DataFusionResult<Self> {
        let column = spec.left_output;
        let data_type = spec.left.schema.field(column).data_type();
        if data_type.primitive_width().is_some() {
            return Ok(Self::Primitive(column));
        }
        // Preserve the original concat-then-take layout and byte accounting
        // for variable-width values, dictionaries, views and nested arrays.
        let (projected, _) = project_columns(&spec.left, &[column])?;
        Ok(Self::Projected(Arc::clone(projected.column(0))))
    }
}

fn take_range(output: &ArrayRef, start: usize, count: usize) -> DataFusionResult<ArrayRef> {
    // A bare slice could keep a much larger input alive in the result.
    let indices = UInt64Array::from_iter_values(start as u64..(start + count) as u64);
    take(output, &indices, None).map_err(arrow)
}

struct AsofState {
    schema: SchemaRef,
    left: Arc<[RecordBatch]>,
    left_key: usize,
    left_time: usize,
    left_output: AsofLeftOutput,
    right_output: ArrayRef,
    latest: AsofMap,
    batch: usize,
    position: usize,
    remaining: usize,
    batch_size: usize,
}

fn asof_entries<'a>(latest: &'a mut AsofMap, key: &str) -> &'a mut AsofEntries {
    latest.entry_ref(key).or_default()
}

fn asof_right_inputs(
    right: &RecordBatch,
    key: usize,
    time: usize,
    sequence: usize,
) -> DataFusionResult<(&StringArray, Timestamps, &UInt64Array)> {
    let right_keys = right
        .column(key)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| DataFusionError::Internal("native ASOF key must be Utf8".into()))?;
    let right_times = timestamps(right.column(time))?;
    let right_sequences = right
        .column(sequence)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| DataFusionError::Internal("native ASOF sequence must be UInt64".into()))?;
    Ok((right_keys, right_times, right_sequences))
}

fn build_asof_latest(
    right: &RecordBatch,
    key: usize,
    time: usize,
    sequence: usize,
) -> DataFusionResult<AsofMap> {
    let (right_keys, right_times, right_sequences) = asof_right_inputs(right, key, time, sequence)?;
    let mut latest = AsofMap::with_hasher(RandomState::new());
    for row in 0..right_times.len() {
        if right_keys.is_null(row) {
            continue;
        }
        let Some(time) = right_times.get(row) else {
            continue;
        };
        asof_entries(&mut latest, right_keys.value(row)).push(AsofEntry { time, row });
    }
    // Sequence is needed only to choose a winner at equal timestamps.
    // NULLS FIRST, descending sequence, then the earliest original row.
    let priority = |row| {
        let sequence =
            (!right_sequences.is_null(row)).then(|| std::cmp::Reverse(right_sequences.value(row)));
        (sequence, row)
    };
    for entries in latest.values_mut() {
        entries.sort_unstable_by_key(|entry| entry.time);
        entries.dedup_by(|other, winner| {
            if other.time != winner.time {
                return false;
            }
            if priority(other.row) < priority(winner.row) {
                winner.row = other.row;
            }
            true
        });
    }
    Ok(latest)
}

impl AsofState {
    fn new(spec: &AsofSpec, schema: SchemaRef, batch_size: usize) -> DataFusionResult<Self> {
        let left_output = AsofLeftOutput::new(spec)?;
        let (right, right_columns) = project_columns(
            &spec.right,
            &[
                spec.right_key,
                spec.right_time,
                spec.right_sequence,
                spec.right_output,
            ],
        )?;
        let latest =
            build_asof_latest(&right, right_columns[0], right_columns[1], right_columns[2])?;
        Ok(Self {
            schema,
            left: Arc::clone(&spec.left.batches),
            left_key: spec.left_key,
            left_time: spec.left_time,
            left_output,
            right_output: Arc::clone(right.column(right_columns[3])),
            latest,
            batch: 0,
            position: 0,
            remaining: spec.left.batches.iter().map(RecordBatch::num_rows).sum(),
            batch_size,
        })
    }

    fn next_batch(&mut self) -> DataFusionResult<Option<RecordBatch>> {
        let rows = self.remaining.min(self.batch_size);
        if rows == 0 {
            return Ok(None);
        }
        let mut matches = UInt64Builder::with_capacity(rows);
        let left = self.probe(rows, &mut matches)?;
        let right = take(&self.right_output, &matches.finish(), None).map_err(arrow)?;
        let output =
            RecordBatch::try_new(Arc::clone(&self.schema), vec![left, right]).map_err(arrow)?;
        #[cfg(test)]
        ASOF_OUTPUT_ROWS.with(|count| count.set(count.get() + rows));
        self.remaining -= rows;
        Ok(Some(output))
    }

    /// Called only while the chunk still needs rows from the remaining input.
    fn next_piece(&mut self, needed: usize) -> (usize, usize, usize) {
        while self.position == self.left[self.batch].num_rows() {
            self.batch += 1;
            self.position = 0;
        }
        let start = self.position;
        let count = needed.min(self.left[self.batch].num_rows() - start);
        self.position += count;
        (self.batch, start, count)
    }

    fn match_rows(
        &self,
        input: &RecordBatch,
        rows: std::ops::Range<usize>,
        matches: &mut UInt64Builder,
    ) -> DataFusionResult<()> {
        let keys = input
            .column(self.left_key)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| DataFusionError::Internal("native ASOF key must be Utf8".into()))?;
        let times = timestamps(input.column(self.left_time))?;
        for row in rows {
            let index = if keys.is_null(row) {
                None
            } else {
                times.get(row).and_then(|time| {
                    let entries = self.latest.get(keys.value(row))?;
                    let index = entries
                        .binary_search_by_key(&time, |entry| entry.time)
                        .ok()?;
                    u64::try_from(entries[index].row).ok()
                })
            };
            matches.append_option(index);
        }
        Ok(())
    }

    /// Consume exactly one output chunk, even across empty or sliced inputs.
    fn probe(&mut self, rows: usize, matches: &mut UInt64Builder) -> DataFusionResult<ArrayRef> {
        let mut needed = rows;
        let mut parts = Vec::new();
        while needed > 0 {
            let (batch, start, count) = self.next_piece(needed);
            let input = &self.left[batch];
            self.match_rows(input, start..start + count, matches)?;
            if let AsofLeftOutput::Primitive(column) = self.left_output {
                let output = input.column(column);
                if count == rows {
                    return take_range(output, start, count);
                }
                parts.push(output.slice(start, count));
            }
            needed -= count;
        }
        if let AsofLeftOutput::Projected(output) = &self.left_output {
            return take_range(output, output.len() - self.remaining, rows);
        }
        let arrays = parts.iter().map(AsRef::as_ref).collect::<Vec<_>>();
        concat(&arrays).map_err(arrow)
    }
}

#[derive(Clone, Copy, Debug)]
struct BandEntry {
    time: i64,
    sequence: Option<u64>,
    price: Option<f64>,
}

#[derive(Debug)]
struct KeyBand {
    entries: Vec<BandEntry>,
    dense_step: Option<i64>,
    offset_indices: Vec<Option<i64>>,
}

fn band_step(entries: &[BandEntry]) -> Option<i64> {
    let step = entries.get(1)?.time.checked_sub(entries.first()?.time)?;
    (step > 0
        && entries
            .windows(2)
            .all(|pair| pair[1].time.checked_sub(pair[0].time) == Some(step)))
    .then_some(step)
}

#[derive(Debug)]
struct BandMap {
    indices: std::collections::HashMap<String, usize, RandomState>,
    entries: Vec<KeyBand>,
}

type BandGroups = std::collections::HashMap<String, Vec<BandEntry>, RandomState>;

fn push_band(groups: &mut BandGroups, key: &str, entry: BandEntry) {
    if let Some(entries) = groups.get_mut(key) {
        entries.push(entry);
    } else {
        groups.insert(key.to_owned(), vec![entry]);
    }
}

fn index_bands(groups: BandGroups, spec: &BandSpec) -> BandMap {
    let mut indices =
        std::collections::HashMap::with_capacity_and_hasher(groups.len(), RandomState::new());
    let entries = groups
        .into_iter()
        .map(|(key, mut entries)| {
            if !entries.is_sorted_by_key(|entry| entry.time) {
                entries.sort_by_key(|entry| entry.time);
            }
            let index = indices.len();
            indices.insert(key, index);
            let dense_step = band_step(&entries);
            let offset_indices = dense_step.map_or_else(Vec::new, |step| {
                spec.offsets
                    .iter()
                    .map(|offset| (offset % step == 0).then(|| offset / step))
                    .collect()
            });
            KeyBand {
                entries,
                dense_step,
                offset_indices,
            }
        })
        .collect();
    BandMap { indices, entries }
}

type BandRightInputs<'a> = (
    &'a StringArray,
    Timestamps,
    &'a UInt64Array,
    &'a Float64Array,
);

fn band_right_inputs(
    right: &RecordBatch,
    key: usize,
    time: usize,
    sequence: usize,
    price: usize,
) -> DataFusionResult<BandRightInputs<'_>> {
    let right_keys = right
        .column(key)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| DataFusionError::Internal("native band key must be Utf8".into()))?;
    let right_times = timestamps(right.column(time))?;
    let right_sequences = right
        .column(sequence)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| DataFusionError::Internal("native band sequence must be UInt64".into()))?;
    let right_prices = right
        .column(price)
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| DataFusionError::Internal("native band price must be Float64".into()))?;
    Ok((right_keys, right_times, right_sequences, right_prices))
}

fn band_entry(time: i64, row: usize, sequences: &UInt64Array, prices: &Float64Array) -> BandEntry {
    BandEntry {
        time,
        sequence: (!sequences.is_null(row)).then(|| sequences.value(row)),
        price: (!prices.is_null(row)).then(|| prices.value(row)),
    }
}

fn build_bands(
    right: &RecordBatch,
    spec: &BandSpec,
    key: usize,
    time: usize,
    sequence: usize,
    price: usize,
) -> DataFusionResult<BandMap> {
    let (right_keys, right_times, right_sequences, right_prices) =
        band_right_inputs(right, key, time, sequence, price)?;
    let mut groups = BandGroups::default();
    for row in 0..right_times.len() {
        if right_keys.is_null(row) {
            continue;
        }
        let Some(time) = right_times.get(row) else {
            continue;
        };
        let entry = band_entry(time, row, right_sequences, right_prices);
        push_band(&mut groups, right_keys.value(row), entry);
    }
    Ok(index_bands(groups, spec))
}

fn band_first(
    band: &KeyBand,
    cursors: &mut [usize],
    offset_index: usize,
    target: i64,
    next_match: Option<usize>,
    dense_base: Option<i128>,
) -> usize {
    if let Some(first) = next_match {
        return first;
    }
    if let Some(step) = band.dense_step {
        let index = if let Some(offset) = band.offset_indices[offset_index] {
            dense_base.map(|base| base + i128::from(offset))
        } else {
            let step = i128::from(step);
            let delta = i128::from(target) - i128::from(band.entries[0].time);
            (delta >= 0 && delta % step == 0).then(|| delta / step)
        };
        return index
            .and_then(|index| usize::try_from(index).ok())
            .filter(|index| {
                band.entries
                    .get(*index)
                    .is_some_and(|entry| entry.time == target)
            })
            .unwrap_or(band.entries.len());
    }
    let cursor = &mut cursors[offset_index];
    if band
        .entries
        .get(*cursor)
        .is_none_or(|entry| target < entry.time)
    {
        *cursor = band.entries.partition_point(|entry| entry.time < target);
    } else {
        while band
            .entries
            .get(*cursor)
            .is_some_and(|entry| entry.time < target)
        {
            *cursor += 1;
        }
    }
    *cursor
}

fn band_target(time: i64, offset: i64, bounds: (i64, i64)) -> DataFusionResult<i64> {
    if !(bounds.0..=bounds.1).contains(&time) {
        return Err(DataFusionError::Execution("Timestamp out of range".into()));
    }
    time.checked_add(offset)
        .filter(|target| (bounds.0..=bounds.1).contains(target))
        .ok_or_else(|| DataFusionError::Execution("Timestamp out of range".into()))
}

#[derive(Debug, Default)]
pub(super) struct BandShared {
    prepared: std::sync::OnceLock<Result<Arc<BandPrepared>, String>>,
}

#[derive(Debug)]
pub(super) struct BandPrepared {
    bands: Arc<BandMap>,
    left_keys: StringArray,
    left_times: Timestamps,
    left_sequences: UInt64Array,
    left_prices: Float64Array,
    time_bounds: (i64, i64),
}

type BandLeftInputs = (
    StringArray,
    Timestamps,
    UInt64Array,
    Float64Array,
    (i64, i64),
);

fn band_time_bounds(left: &RecordBatch, left_time: usize) -> DataFusionResult<(i64, i64)> {
    let DataType::Timestamp(unit, timezone) = left.column(left_time).data_type() else {
        return Err(DataFusionError::Internal(
            "native band time must be a timestamp".into(),
        ));
    };
    if let Some(zone) = timezone {
        zone.parse::<datafusion::arrow::array::timezone::Tz>()
            .map_err(|error| DataFusionError::Execution(error.to_string()))?;
    }
    Ok(crate::datafusion_interval::representable_bounds(*unit))
}

fn band_left_arrays(
    left: &RecordBatch,
    key: usize,
    sequence: usize,
    price: usize,
) -> DataFusionResult<(StringArray, UInt64Array, Float64Array)> {
    let left_keys = left
        .column(key)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| DataFusionError::Internal("native band key must be Utf8".into()))?
        .clone();
    let left_sequences = left
        .column(sequence)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| DataFusionError::Internal("native band sequence must be UInt64".into()))?
        .clone();
    let left_prices = left
        .column(price)
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| DataFusionError::Internal("native band price must be Float64".into()))?
        .clone();
    Ok((left_keys, left_sequences, left_prices))
}

fn band_left_inputs(
    left: &RecordBatch,
    key: usize,
    time: usize,
    sequence: usize,
    price: usize,
) -> DataFusionResult<BandLeftInputs> {
    let (left_keys, left_sequences, left_prices) = band_left_arrays(left, key, sequence, price)?;
    let left_times = timestamps(left.column(time))?;
    let time_bounds = band_time_bounds(left, time)?;
    Ok((
        left_keys,
        left_times,
        left_sequences,
        left_prices,
        time_bounds,
    ))
}

impl BandPrepared {
    fn new(spec: &BandSpec) -> DataFusionResult<Self> {
        let (left, left_columns) = project_columns(
            &spec.left,
            &[
                spec.left_key,
                spec.left_time,
                spec.left_sequence,
                spec.left_price,
            ],
        )?;
        let (right, right_columns) = project_columns(
            &spec.right,
            &[
                spec.right_key,
                spec.right_time,
                spec.right_sequence,
                spec.right_price,
            ],
        )?;
        let bands = Arc::new(build_bands(
            &right,
            spec,
            right_columns[0],
            right_columns[1],
            right_columns[2],
            right_columns[3],
        )?);
        let (left_keys, left_times, left_sequences, left_prices, time_bounds) = band_left_inputs(
            &left,
            left_columns[0],
            left_columns[1],
            left_columns[2],
            left_columns[3],
        )?;
        Ok(Self {
            bands,
            left_keys,
            left_times,
            left_sequences,
            left_prices,
            time_bounds,
        })
    }
}

struct BandRows {
    sequences: Vec<Option<u64>>,
    right_sequences: Vec<Option<u64>>,
    values: Vec<Option<f64>>,
}

impl BandRows {
    fn new(capacity: usize) -> Self {
        Self {
            sequences: Vec::with_capacity(capacity),
            right_sequences: Vec::with_capacity(capacity),
            values: Vec::with_capacity(capacity),
        }
    }
}

struct BandState {
    schema: SchemaRef,
    bands: Arc<BandMap>,
    cursors: Vec<Vec<usize>>,
    left_keys: StringArray,
    left_times: Timestamps,
    left_sequences: UInt64Array,
    left_prices: Float64Array,
    offsets: Arc<[i64]>,
    time_bounds: (i64, i64),
    batch_size: usize,
    partition_step: usize,
    row: usize,
    offset_index: usize,
    next_match: Option<usize>,
    band_row: usize,
    current_band: Option<usize>,
    dense_row: usize,
    dense_base: Option<i128>,
}

impl BandState {
    fn new(
        spec: &BandSpec,
        schema: SchemaRef,
        batch_size: usize,
        partition: usize,
        partitions: usize,
    ) -> DataFusionResult<Self> {
        let prepared = spec
            .shared
            .prepared
            .get_or_init(|| {
                BandPrepared::new(spec)
                    .map(Arc::new)
                    .map_err(|error| error.to_string())
            })
            .as_ref()
            .map_err(|error| DataFusionError::Execution(error.clone()))?;
        let cursors = prepared
            .bands
            .entries
            .iter()
            .map(|_| vec![0; spec.offsets.len()])
            .collect();
        Ok(Self {
            schema,
            bands: Arc::clone(&prepared.bands),
            cursors,
            left_keys: prepared.left_keys.clone(),
            left_times: prepared.left_times.clone(),
            left_sequences: prepared.left_sequences.clone(),
            left_prices: prepared.left_prices.clone(),
            offsets: Arc::clone(&spec.offsets),
            time_bounds: prepared.time_bounds,
            batch_size,
            partition_step: partitions.max(1),
            row: partition,
            offset_index: 0,
            next_match: None,
            band_row: usize::MAX,
            current_band: None,
            dense_row: usize::MAX,
            dense_base: None,
        })
    }

    fn advance_row(&mut self) {
        self.row += self.partition_step;
        self.offset_index = 0;
        self.next_match = None;
    }

    fn skip_offset(&mut self) {
        self.offset_index += 1;
        self.next_match = None;
    }

    fn band_index(&mut self) -> Option<usize> {
        if self.band_row == self.row {
            return self.current_band;
        }
        let index = self
            .bands
            .indices
            .get(self.left_keys.value(self.row))
            .copied();
        self.band_row = self.row;
        self.current_band = index;
        index
    }

    fn next_target(&mut self) -> DataFusionResult<Option<(usize, i64, i64)>> {
        loop {
            if self.row >= self.left_times.len() {
                return Ok(None);
            }
            if self.offset_index == self.offsets.len() {
                self.advance_row();
                continue;
            }
            let Some(time) = self.left_times.get(self.row) else {
                self.advance_row();
                continue;
            };
            let target = band_target(time, self.offsets[self.offset_index], self.time_bounds)?;
            if self.left_keys.is_null(self.row) {
                self.skip_offset();
                continue;
            }
            let Some(index) = self.band_index() else {
                self.skip_offset();
                continue;
            };
            return Ok(Some((index, time, target)));
        }
    }

    fn update_dense_base(&mut self, band_index: usize, time: i64) {
        if self.dense_row == self.row {
            return;
        }
        let band = &self.bands.entries[band_index];
        self.dense_row = self.row;
        self.dense_base = band.dense_step.and_then(|step| {
            let step = i128::from(step);
            let delta = i128::from(time) - i128::from(band.entries[0].time);
            (delta % step == 0).then(|| delta / step)
        });
    }

    fn append_matches(
        &mut self,
        band_index: usize,
        first: usize,
        target: i64,
        rows: &mut BandRows,
    ) {
        let entries = &self.bands.entries[band_index].entries;
        let mut next = first;
        while rows.values.len() < self.batch_size
            && entries.get(next).is_some_and(|entry| entry.time == target)
        {
            let entry = entries[next];
            rows.sequences.push(
                (!self.left_sequences.is_null(self.row))
                    .then(|| self.left_sequences.value(self.row)),
            );
            rows.right_sequences.push(entry.sequence);
            let left_price =
                (!self.left_prices.is_null(self.row)).then(|| self.left_prices.value(self.row));
            rows.values.push(match (left_price, entry.price) {
                (Some(left), Some(right)) => Some(left * right),
                _ => None,
            });
            next += 1;
        }
        self.next_match = Some(next);
        if entries.get(next).is_none_or(|entry| entry.time != target) {
            self.skip_offset();
        }
    }

    fn next_batch(&mut self) -> DataFusionResult<Option<RecordBatch>> {
        let mut rows = BandRows::new(self.batch_size);
        while rows.values.len() < self.batch_size {
            let Some((band_index, time, target)) = self.next_target()? else {
                break;
            };
            self.update_dense_base(band_index, time);
            let band = &self.bands.entries[band_index];
            let first = band_first(
                band,
                &mut self.cursors[band_index],
                self.offset_index,
                target,
                self.next_match,
                self.dense_base,
            );
            self.append_matches(band_index, first, target, &mut rows);
        }
        if rows.values.is_empty() {
            return Ok(None);
        }
        let columns: Vec<ArrayRef> = vec![
            Arc::new(UInt64Array::from_iter(rows.sequences)),
            Arc::new(UInt64Array::from_iter(rows.right_sequences)),
            Arc::new(Float64Array::from_iter(rows.values)),
        ];
        RecordBatch::try_new(Arc::clone(&self.schema), columns)
            .map(Some)
            .map_err(arrow)
    }
}

#[cfg(test)]
#[path = "asof_chunk_tests.rs"]
mod asof_chunk_tests;
