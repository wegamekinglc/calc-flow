use std::sync::Arc;

use ahash::RandomState;
use datafusion::{
    arrow::{
        array::{
            Array, ArrayBuilder, ArrayRef, Float64Array, Float64Builder, PrimitiveArray,
            StringArray, UInt64Array, UInt64Builder,
            cast::AsArray,
            types::{
                TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
                TimestampSecondType,
            },
        },
        buffer::NullBuffer,
        compute::{concat, concat_batches, take},
        datatypes::{ArrowPrimitiveType, DataType, Schema, SchemaRef, TimeUnit},
        downcast_primitive_array,
        error::ArrowError,
        record_batch::RecordBatch,
        util::bit_util::apply_bitwise_binary_op,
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

#[path = "asof_index.rs"]
mod asof_index;
use asof_index::AsofIndex;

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
    let column = output.as_ref();
    downcast_primitive_array!(
        column => Ok(copy_primitive_range(column, start, count)),
        _ => {
            let indices = UInt64Array::from_iter_values(start as u64..(start + count) as u64);
            take(output, &indices, None).map_err(arrow)
        }
    )
}

fn copy_primitive_range<T: ArrowPrimitiveType>(
    column: &PrimitiveArray<T>,
    start: usize,
    count: usize,
) -> ArrayRef {
    let nulls = column
        .nulls()
        .filter(|bits| bits.null_count() > 0 && count > 0)
        .and_then(|bits| {
            // Copy even byte-aligned bitmaps and match take's all-valid representation.
            let offset = bits.offset() + start;
            let mut validity = vec![0_u8; count.div_ceil(8)];
            apply_bitwise_binary_op(&mut validity, 0, bits.validity(), offset, count, |_, b| b);
            NullBuffer::from_unsliced_buffer(validity, count)
        });
    let values = column.values()[start..start + count].to_vec();
    Arc::new(
        PrimitiveArray::<T>::new(values.into(), nulls).with_data_type(column.data_type().clone()),
    )
}

struct AsofState {
    schema: SchemaRef,
    left: Arc<[RecordBatch]>,
    left_key: usize,
    left_time: usize,
    left_output: AsofLeftOutput,
    index: AsofIndex,
    batch: usize,
    position: usize,
    remaining: usize,
    batch_size: usize,
}

impl AsofState {
    fn new(spec: &AsofSpec, schema: SchemaRef, batch_size: usize) -> DataFusionResult<Self> {
        let left_output = AsofLeftOutput::new(spec)?;
        Ok(Self {
            schema,
            left: Arc::clone(&spec.left.batches),
            left_key: spec.left_key,
            left_time: spec.left_time,
            left_output,
            index: AsofIndex::build(spec, batch_size)?,
            batch: 0,
            position: 0,
            remaining: spec.left.batches.iter().map(RecordBatch::num_rows).sum(),
            batch_size,
        })
    }

    // Keep the generic ASOF probe out of the shared interval dispatch loop.
    #[inline(never)]
    fn next_batch(&mut self) -> DataFusionResult<Option<RecordBatch>> {
        let rows = self.remaining.min(self.batch_size);
        if rows == 0 {
            return Ok(None);
        }
        let mut matches = UInt64Builder::with_capacity(rows);
        let left = self.probe(rows, &mut matches)?;
        let right = self.index.gather(&matches.finish())?;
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
                times
                    .get(row)
                    .and_then(|time| self.index.lookup(keys.value(row), time))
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
    offsets: BandOffsets,
}

#[derive(Debug)]
enum BandOffsets {
    Consecutive(i64),
    Individual(Vec<Option<i64>>),
}

impl BandOffsets {
    fn new(step: Option<i64>, offsets: &[i64]) -> Self {
        let Some(step) = step else {
            return Self::Individual(Vec::new());
        };
        if offsets.len() > 1
            && offsets[0] % step == 0
            && offsets
                .windows(2)
                .all(|pair| pair[1].checked_sub(pair[0]) == Some(step))
        {
            return Self::Consecutive(offsets[0] / step);
        }
        Self::Individual(
            offsets
                .iter()
                .map(|offset| (offset % step == 0).then(|| offset / step))
                .collect(),
        )
    }

    fn index(&self, position: usize) -> Option<i128> {
        match self {
            Self::Consecutive(first) => Some(i128::from(*first) + position as i128),
            Self::Individual(indices) => indices[position].map(i128::from),
        }
    }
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
            KeyBand {
                entries,
                dense_step,
                offsets: BandOffsets::new(dense_step, &spec.offsets),
            }
        })
        .collect();
    BandMap { indices, entries }
}

struct BandInputs<'a> {
    keys: &'a StringArray,
    times: Timestamps,
    sequences: &'a UInt64Array,
    prices: &'a Float64Array,
}

fn band_inputs(
    batch: &RecordBatch,
    [key, time, sequence, price]: [usize; 4],
) -> DataFusionResult<BandInputs<'_>> {
    let keys = batch
        .column(key)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| DataFusionError::Internal("native band key must be Utf8".into()))?;
    let times = timestamps(batch.column(time))?;
    let sequences = batch
        .column(sequence)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| DataFusionError::Internal("native band sequence must be UInt64".into()))?;
    let prices = batch
        .column(price)
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| DataFusionError::Internal("native band price must be Float64".into()))?;
    Ok(BandInputs {
        keys,
        times,
        sequences,
        prices,
    })
}

fn band_entry(time: i64, row: usize, sequences: &UInt64Array, prices: &Float64Array) -> BandEntry {
    BandEntry {
        time,
        sequence: (!sequences.is_null(row)).then(|| sequences.value(row)),
        price: (!prices.is_null(row)).then(|| prices.value(row)),
    }
}

fn build_bands(spec: &BandSpec) -> DataFusionResult<BandMap> {
    let mut groups = BandGroups::default();
    // Visit the original batches in order so stable sorting preserves tied rows.
    for batch in spec.right.batches.iter() {
        let BandInputs {
            keys,
            times,
            sequences,
            prices,
        } = band_inputs(
            batch,
            [
                spec.right_key,
                spec.right_time,
                spec.right_sequence,
                spec.right_price,
            ],
        )?;
        for row in 0..times.len() {
            if keys.is_null(row) {
                continue;
            }
            if let Some(time) = times.get(row) {
                push_band(
                    &mut groups,
                    keys.value(row),
                    band_entry(time, row, sequences, prices),
                );
            }
        }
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
        let index = if let Some(offset) = band.offsets.index(offset_index) {
            dense_base.map(|base| base + offset)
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
    time_bounds: (i64, i64),
}

fn band_time_bounds(left: &Schema, left_time: usize) -> DataFusionResult<(i64, i64)> {
    let DataType::Timestamp(unit, timezone) = left.field(left_time).data_type() else {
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

impl BandPrepared {
    fn new(spec: &BandSpec) -> DataFusionResult<Self> {
        let bands = Arc::new(build_bands(spec)?);
        let time_bounds = band_time_bounds(&spec.left.schema, spec.left_time)?;
        Ok(Self { bands, time_bounds })
    }
}

struct BandRows {
    sequences: UInt64Builder,
    right_sequences: UInt64Builder,
    values: Float64Builder,
}

impl BandRows {
    fn new(capacity: usize) -> Self {
        Self {
            sequences: UInt64Builder::with_capacity(capacity),
            right_sequences: UInt64Builder::with_capacity(capacity),
            values: Float64Builder::with_capacity(capacity),
        }
    }

    fn append_window(&mut self, left: &BandInputs<'_>, row: usize, entries: &[BandEntry]) {
        if left.sequences.is_null(row) {
            self.sequences.append_nulls(entries.len());
        } else {
            self.sequences
                .append_value_n(left.sequences.value(row), entries.len());
        }
        let price = (!left.prices.is_null(row)).then(|| left.prices.value(row));
        for entry in entries {
            self.right_sequences.append_option(entry.sequence);
            self.values
                .append_option(price.zip(entry.price).map(|(a, b)| a * b));
        }
    }
}

struct BandState {
    schema: SchemaRef,
    bands: Arc<BandMap>,
    cursors: Vec<Vec<usize>>,
    left: Arc<[RecordBatch]>,
    left_columns: [usize; 4],
    batch: usize,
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
            .map(|band| match band.dense_step {
                Some(_) => Vec::new(),
                None => vec![0; spec.offsets.len()],
            })
            .collect();
        Ok(Self {
            schema,
            bands: Arc::clone(&prepared.bands),
            cursors,
            left: Arc::clone(&spec.left.batches),
            left_columns: [
                spec.left_key,
                spec.left_time,
                spec.left_sequence,
                spec.left_price,
            ],
            batch: 0,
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

    fn band_index(&mut self, keys: &StringArray) -> Option<usize> {
        if self.band_row == self.row {
            return self.current_band;
        }
        let index = self.bands.indices.get(keys.value(self.row)).copied();
        self.band_row = self.row;
        self.current_band = index;
        index
    }

    fn next_target(
        &mut self,
        left: &BandInputs<'_>,
    ) -> DataFusionResult<Option<(usize, i64, i64)>> {
        loop {
            if self.row >= left.times.len() {
                return Ok(None);
            }
            if self.offset_index == self.offsets.len() {
                self.advance_row();
                continue;
            }
            let Some(time) = left.times.get(self.row) else {
                self.advance_row();
                continue;
            };
            let target = band_target(time, self.offsets[self.offset_index], self.time_bounds)?;
            if left.keys.is_null(self.row) {
                self.skip_offset();
                continue;
            }
            let Some(index) = self.band_index(left.keys) else {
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

    // At an aligned probe, consecutive offsets select consecutive entries.
    // A dense band has exactly one row per step. The first target has already
    // passed band_target and the last bounds all intermediate timestamps.
    fn dense_window(&self, band_index: usize) -> Option<&[BandEntry]> {
        let band = &self.bands.entries[band_index];
        let BandOffsets::Consecutive(first) = band.offsets else {
            return None;
        };
        let start = usize::try_from(self.dense_base? + i128::from(first)).ok()?;
        let entries = band.entries.get(start..)?.get(..self.offsets.len())?;
        (entries.last()?.time <= self.time_bounds.1).then_some(entries)
    }

    fn append_matches(
        &mut self,
        left: &BandInputs<'_>,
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
            rows.sequences.append_option(
                (!left.sequences.is_null(self.row)).then(|| left.sequences.value(self.row)),
            );
            rows.right_sequences.append_option(entry.sequence);
            let left_price = (!left.prices.is_null(self.row)).then(|| left.prices.value(self.row));
            rows.values.append_option(match (left_price, entry.price) {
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

    fn append_batch(&mut self, left: &BandInputs<'_>, rows: &mut BandRows) -> DataFusionResult<()> {
        while rows.values.len() < self.batch_size {
            let Some((band_index, time, target)) = self.next_target(left)? else {
                break;
            };
            self.update_dense_base(band_index, time);
            if self.offset_index == 0
                && self.next_match.is_none()
                && self.offsets.len() <= self.batch_size - rows.values.len()
                && let Some(entries) = self.dense_window(band_index)
            {
                rows.append_window(left, self.row, entries);
                self.advance_row();
                continue;
            }
            let band = &self.bands.entries[band_index];
            let first = band_first(
                band,
                &mut self.cursors[band_index],
                self.offset_index,
                target,
                self.next_match,
                self.dense_base,
            );
            self.append_matches(left, band_index, first, target, rows);
        }
        Ok(())
    }

    fn next_batch(&mut self) -> DataFusionResult<Option<RecordBatch>> {
        let mut rows = BandRows::new(self.batch_size);
        let left = Arc::clone(&self.left);
        while rows.values.len() < self.batch_size {
            let Some(input) = left.get(self.batch) else {
                break;
            };
            if self.row >= input.num_rows() {
                // Carry the partition stride across empty and uneven batches.
                // Cached positions are local to the input that supplied them.
                self.row -= input.num_rows();
                self.batch += 1;
                self.band_row = usize::MAX;
                self.dense_row = usize::MAX;
                continue;
            }
            self.append_batch(&band_inputs(input, self.left_columns)?, &mut rows)?;
        }
        if rows.values.is_empty() {
            return Ok(None);
        }
        let mut sequences = rows.sequences.finish();
        let mut right_sequences = rows.right_sequences.finish();
        let mut values = rows.values.finish();
        // A short partition tail can outlive the executor in the result table.
        if values.len() < self.batch_size {
            sequences.shrink_to_fit();
            right_sequences.shrink_to_fit();
            values.shrink_to_fit();
        }
        let columns: Vec<ArrayRef> = vec![
            Arc::new(sequences),
            Arc::new(right_sequences),
            Arc::new(values),
        ];
        RecordBatch::try_new(Arc::clone(&self.schema), columns)
            .map(Some)
            .map_err(arrow)
    }
}

#[cfg(test)]
#[path = "asof_chunk_tests.rs"]
mod asof_chunk_tests;
