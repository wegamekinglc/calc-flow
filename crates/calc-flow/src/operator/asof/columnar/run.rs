use crate::Result;
use crate::operator::asof::{
    AsofJoinSide,
    admission::{self, AcceptedRows, ValidatedInput},
    arrow_error,
};
use crate::operator::keyed::GroupId;
use datafusion::arrow::array::AsArray;
use datafusion::arrow::{
    array::{
        Array, ArrayRef, BinaryArray, Int64Array, LargeBinaryArray, LargeBinaryBuilder,
        LargeStringArray, StringArray, UInt64Array,
    },
    buffer::{Buffer, OffsetBuffer, ScalarBuffer},
    datatypes::{DataType, Field, Schema, SchemaRef},
    record_batch::RecordBatch,
    row::{RowConverter, Rows, SortField},
};
use std::{
    cmp::Ordering,
    ops::Range,
    sync::{Arc, OnceLock},
};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(in crate::operator::asof) struct RowLocator {
    pub(super) run: u64,
    pub(super) row: u32,
}

#[derive(Clone)]
pub(super) enum SequenceColumn {
    // Only cache an encoding while the payload owns the typed buffer.
    Int64(ScalarBuffer<i64>, Option<OnceLock<Arc<BinaryArray>>>),
    UInt64(ScalarBuffer<u64>, OnceLock<Arc<BinaryArray>>),
    Binary(BinaryArray),
    LargeBinary(LargeBinaryArray),
}

pub(super) fn sequence_copy_count(encoded_extent: usize) -> usize {
    if encoded_extent > i32::MAX as usize {
        2
    } else {
        1
    }
}

pub(super) fn sequence_tuple_copy_count(extents: impl IntoIterator<Item = usize>) -> usize {
    sequence_copy_count(extents.into_iter().fold(0, usize::saturating_add))
}

const INTEGER_ROW_BYTES: usize = 1 + size_of::<u64>();

fn integer_row(value: u64) -> [u8; INTEGER_ROW_BYTES] {
    let mut row = [1; INTEGER_ROW_BYTES];
    row[1..].copy_from_slice(&value.to_be_bytes());
    row
}

#[cfg(test)]
thread_local! {
    pub(super) static ENCODED_UINT64_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// Arrow's ascending signed rows flip the sign bit before big-endian encoding.
fn signed_key(value: i64) -> u64 {
    value.cast_unsigned() ^ (1 << 63)
}

fn int64_binary(values: &[i64]) -> BinaryArray {
    // Match RowConverter's exact offset capacity.
    let offsets = OffsetBuffer::from_lengths(std::iter::repeat_n(INTEGER_ROW_BYTES, values.len()));
    integer_binary(offsets, values.iter().copied().map(signed_key))
}

fn uint64_binary(values: &[u64]) -> BinaryArray {
    #[cfg(test)]
    ENCODED_UINT64_ROWS.set(ENCODED_UINT64_ROWS.get() + values.len());
    let offsets = OffsetBuffer::from_repeated_length(INTEGER_ROW_BYTES, values.len());
    integer_binary(offsets, values.iter().copied())
}

fn integer_binary(
    offsets: OffsetBuffer<i32>,
    values: impl ExactSizeIterator<Item = u64>,
) -> BinaryArray {
    let rows = values.map(integer_row).collect::<Vec<_>>();
    BinaryArray::new(offsets, Buffer::from_vec(rows.into_flattened()), None)
}

fn integer_binary_bytes(rows: usize) -> usize {
    rows * INTEGER_ROW_BYTES + (rows + 1) * size_of::<i32>()
}

impl SequenceColumn {
    pub(super) fn from_names(record: &RecordBatch, names: &[String]) -> Result<Self> {
        let columns = names
            .iter()
            .map(|name| {
                record
                    .schema()
                    .index_of(name)
                    .map(|index| record.column(index).clone())
                    .map_err(|error| arrow_error(&error))
            })
            .collect::<Result<Vec<ArrayRef>>>()?;
        Self::from_columns(&columns)
    }

    fn single_integer(columns: &[ArrayRef]) -> Option<Self> {
        let [column] = columns else { return None };
        // Keep the same Binary/LargeBinary threshold as RowConverter's Rows::size().
        let max_rows = (i32::MAX as usize - size_of::<Rows>() - size_of::<usize>())
            / (INTEGER_ROW_BYTES + size_of::<usize>());
        if column.null_count() != 0 || column.len() > max_rows {
            return None;
        }
        if let Some(values) = column.as_any().downcast_ref::<UInt64Array>() {
            return Some(Self::UInt64(values.values().clone(), OnceLock::new()));
        }
        let signed = column.as_any().downcast_ref::<Int64Array>()?;
        Some(Self::Int64(signed.values().clone(), Some(OnceLock::new())))
    }

    fn from_columns(columns: &[ArrayRef]) -> Result<Self> {
        if let Some(values) = Self::single_integer(columns) {
            return Ok(values);
        }
        let fields = columns
            .iter()
            .map(|array| SortField::new(array.data_type().clone()))
            .collect();
        let converter = RowConverter::new(fields).map_err(|error| arrow_error(&error))?;
        let rows = converter
            .convert_columns(columns)
            .map_err(|error| arrow_error(&error))?;
        if i32::try_from(rows.size()).is_ok() {
            return rows
                .try_into_binary()
                .map(Self::Binary)
                .map_err(|error| arrow_error(&error));
        }
        let bytes = rows.lengths().sum();
        let mut builder = LargeBinaryBuilder::with_capacity(rows.num_rows(), bytes);
        for row in &rows {
            builder.append_value(row.data());
        }
        Ok(Self::LargeBinary(builder.finish()))
    }

    fn with_bytes<T>(&self, row: usize, use_value: impl FnOnce(&[u8]) -> T) -> T {
        match self {
            Self::Int64(values, _) => use_value(&integer_row(signed_key(values[row]))),
            Self::UInt64(values, _) => use_value(&integer_row(values[row])),
            Self::Binary(values) => use_value(values.value(row)),
            Self::LargeBinary(values) => use_value(values.value(row)),
        }
    }

    pub(super) fn compare(&self, row: usize, other: &Self, other_row: usize) -> Ordering {
        if let (Self::Int64(left, _), Self::Int64(right, _)) = (self, other) {
            return left[row].cmp(&right[other_row]);
        }
        if let (Self::UInt64(left, _), Self::UInt64(right, _)) = (self, other) {
            return left[row].cmp(&right[other_row]);
        }
        self.with_bytes(row, |left| {
            other.with_bytes(other_row, |right| left.cmp(right))
        })
    }

    fn logical_charge(&self) -> usize {
        match self {
            Self::Int64(values, _) => 128 + integer_binary_bytes(values.len()),
            Self::UInt64(values, _) => 128 + integer_binary_bytes(values.len()),
            _ => logical_array_charge(&self.array()),
        }
    }

    fn detach_from_payload(&mut self) {
        let binary = match self {
            Self::Int64(values, cache) => {
                // A cold eviction needs only the existing sequence buffer.
                // Retain one representation even after a later checkpoint.
                let Some(encoded) = cache.take().and_then(OnceLock::into_inner) else {
                    if values.inner().capacity() > values.inner().len() {
                        *values = values.to_vec().into();
                    }
                    return;
                };
                Arc::unwrap_or_clone(encoded)
            }
            Self::UInt64(values, encoded) => encoded
                .take()
                .map_or_else(|| uint64_binary(values), Arc::unwrap_or_clone),
            Self::Binary(_) | Self::LargeBinary(_) => return,
        };
        *self = Self::Binary(binary);
    }

    pub(super) fn array(&self) -> ArrayRef {
        match self {
            Self::Int64(values, None) => Arc::new(int64_binary(values)),
            Self::Int64(values, Some(encoded)) => encoded
                .get_or_init(|| Arc::new(int64_binary(values)))
                .clone(),
            Self::UInt64(values, encoded) => encoded
                .get_or_init(|| Arc::new(uint64_binary(values)))
                .clone(),
            Self::Binary(values) => Arc::new(values.clone()),
            Self::LargeBinary(values) => Arc::new(values.clone()),
        }
    }

    pub(super) fn from_array(array: &ArrayRef) -> Result<Self> {
        match array.data_type() {
            DataType::Binary => array
                .as_any()
                .downcast_ref::<BinaryArray>()
                .cloned()
                .map(Self::Binary),
            DataType::LargeBinary => array
                .as_any()
                .downcast_ref::<LargeBinaryArray>()
                .cloned()
                .map(Self::LargeBinary),
            _ => None,
        }
        .ok_or_else(|| {
            arrow_error(&datafusion::arrow::error::ArrowError::InvalidArgumentError(
                "ASOF restored sequence column is not binary".into(),
            ))
        })
    }

    pub(super) fn memory_size(&self) -> usize {
        match self {
            Self::Int64(values, _) => size_of::<BinaryArray>() + integer_binary_bytes(values.len()),
            Self::UInt64(values, _) => {
                size_of::<BinaryArray>() + integer_binary_bytes(values.len())
            }
            Self::Binary(values) => values.get_array_memory_size(),
            Self::LargeBinary(values) => values.get_array_memory_size(),
        }
    }
}

pub(super) fn identity_schema(large_sequence: bool) -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("group", DataType::UInt32, false),
        Field::new("time", DataType::Int64, false),
        Field::new(
            "sequence",
            if large_sequence {
                DataType::LargeBinary
            } else {
                DataType::Binary
            },
            false,
        ),
        Field::new("payload_live", DataType::Boolean, false),
        Field::new("identity_live", DataType::Boolean, false),
    ]))
}

fn ipc_schema_charge(schema: &SchemaRef) -> usize {
    let fields = schema.fields().iter().fold(256usize, |total, field| {
        let metadata = crate::state::arrow_metadata_overhead(field.metadata().len());
        total
            .saturating_add(field.size())
            .saturating_add(192)
            .saturating_add(metadata.unwrap_or(usize::MAX))
    });
    let metadata = crate::state::arrow_metadata_overhead(schema.metadata().len());
    schema.metadata().iter().fold(
        fields.saturating_add(metadata.unwrap_or(usize::MAX)),
        |total, (key, value)| total.saturating_add(key.len()).saturating_add(value.len()),
    )
}

pub(super) fn logical_array_charge(array: &ArrayRef) -> usize {
    macro_rules! variable {
        ($array_type:ty, $offset_width:expr) => {{
            let values = array
                .as_any()
                .downcast_ref::<$array_type>()
                .expect("typed array");
            let offsets = values.value_offsets();
            let start = values.offset();
            let bytes = offsets[start + values.len()] - offsets[start];
            (values.len() + 1) * $offset_width + usize::try_from(bytes).expect("nonnegative values")
        }};
    }
    let data = match array.data_type() {
        DataType::Null => 0,
        DataType::Boolean => array.len().div_ceil(8),
        DataType::Utf8 => variable!(StringArray, 4),
        DataType::LargeUtf8 => variable!(LargeStringArray, 8),
        DataType::Binary => variable!(BinaryArray, 4),
        DataType::LargeBinary => variable!(LargeBinaryArray, 8),
        DataType::FixedSizeBinary(width) => array
            .len()
            .saturating_mul(usize::try_from(*width).expect("positive fixed binary width")),
        data_type => array.len().saturating_mul(
            data_type
                .primitive_width()
                .expect("validated flat ASOF payload type"),
        ),
    };
    let validity = if array.null_count() == 0 {
        0
    } else {
        array.len().div_ceil(8)
    };
    128usize.saturating_add(data).saturating_add(validity)
}

#[cfg(test)]
thread_local! {
    pub(super) static MASKED_CHARGE_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn logical_array_selection_charge(array: &ArrayRef, rows: &AcceptedRows) -> usize {
    let Some(accepted) = rows.mask.as_deref() else {
        return logical_full_selection_charge(array);
    };
    debug_assert_eq!(array.len(), accepted.len());
    let indices = accepted.iter().enumerate().filter_map(|(row, keep)| {
        #[cfg(test)]
        MASKED_CHARGE_ROWS.set(MASKED_CHARGE_ROWS.get() + 1);
        keep.then_some(row)
    });
    logical_array_indices_charge(array, rows.count, indices)
}

/// Selection reservations include a validity bitmap even for all-valid arrays.
pub(super) fn logical_full_selection_charge(array: &ArrayRef) -> usize {
    let extra_validity = if array.null_count() == 0 {
        array.len().div_ceil(8)
    } else {
        0
    };
    logical_array_charge(array).saturating_add(extra_validity)
}

pub(super) fn logical_array_indices_charge(
    array: &ArrayRef,
    count: usize,
    indices: impl Iterator<Item = usize>,
) -> usize {
    macro_rules! variable {
        ($array_type:ty, $offset_width:expr) => {{
            let values = array
                .as_any()
                .downcast_ref::<$array_type>()
                .expect("typed array");
            indices.fold((count + 1) * $offset_width, |total, row| {
                total.saturating_add(
                    usize::try_from(values.value_length(row)).expect("nonnegative value"),
                )
            })
        }};
    }
    let data = match array.data_type() {
        DataType::Null => 0,
        DataType::Boolean => count.div_ceil(8),
        DataType::Utf8 => variable!(StringArray, 4),
        DataType::LargeUtf8 => variable!(LargeStringArray, 8),
        DataType::Binary => variable!(BinaryArray, 4),
        DataType::LargeBinary => variable!(LargeBinaryArray, 8),
        DataType::FixedSizeBinary(width) => {
            count.saturating_mul(usize::try_from(*width).expect("positive fixed binary width"))
        }
        data_type => count.saturating_mul(
            data_type
                .primitive_width()
                .expect("validated flat ASOF payload type"),
        ),
    };
    128usize
        .saturating_add(data)
        .saturating_add(count.div_ceil(8))
}

pub(super) fn logical_array_range_charge(array: &ArrayRef, rows: &Range<usize>) -> usize {
    let values = ValueOffsets::from_array(array).map_or(0, |offsets| offsets.range_bytes(rows));
    logical_array_indices_charge(array, rows.len(), std::iter::empty()).saturating_add(values)
}

pub(super) fn logical_null_charge(data_type: &DataType, rows: usize) -> usize {
    match data_type {
        DataType::Null => 0,
        DataType::Boolean => rows.div_ceil(8),
        DataType::Utf8 | DataType::Binary => (rows + 1) * 4,
        DataType::LargeUtf8 | DataType::LargeBinary => (rows + 1) * 8,
        DataType::FixedSizeBinary(width) => {
            rows.saturating_mul(usize::try_from(*width).expect("positive fixed binary width"))
        }
        data_type => rows.saturating_mul(
            data_type
                .primitive_width()
                .expect("validated flat ASOF payload type"),
        ),
    }
}

pub(in crate::operator::asof) fn logical_record_selection_charge(
    record: &RecordBatch,
    accepted: &AcceptedRows,
) -> usize {
    record_charge(record, accepted.count, |column| {
        logical_array_selection_charge(column, accepted)
    })
}

enum ValueOffsets<'a> {
    Narrow(&'a [i32]),
    Wide(&'a [i64]),
}

impl<'a> ValueOffsets<'a> {
    fn from_array(array: &'a ArrayRef) -> Option<Self> {
        match array.data_type() {
            DataType::Utf8 => Some(Self::Narrow(array.as_string::<i32>().value_offsets())),
            DataType::Binary => Some(Self::Narrow(array.as_binary::<i32>().value_offsets())),
            DataType::LargeUtf8 => Some(Self::Wide(array.as_string::<i64>().value_offsets())),
            DataType::LargeBinary => Some(Self::Wide(array.as_binary::<i64>().value_offsets())),
            _ => None,
        }
    }

    fn bytes(&self, row: usize) -> usize {
        match self {
            Self::Narrow(offsets) => {
                usize::try_from(offsets[row + 1] - offsets[row]).expect("nonnegative value length")
            }
            Self::Wide(offsets) => {
                usize::try_from(offsets[row + 1] - offsets[row]).expect("nonnegative value length")
            }
        }
    }

    fn range_bytes(&self, rows: &Range<usize>) -> usize {
        match self {
            Self::Narrow(offsets) => usize::try_from(offsets[rows.end] - offsets[rows.start])
                .expect("nonnegative value length"),
            Self::Wide(offsets) => usize::try_from(offsets[rows.end] - offsets[rows.start])
                .expect("nonnegative value length"),
        }
    }
}

pub(in crate::operator::asof) fn logical_filtered_record_charge(
    record: &RecordBatch,
    times: &[i64],
    input: ValidatedInput,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<usize> {
    use crate::operator::keyed::MORSEL_ROWS;
    let offsets = record
        .columns()
        .iter()
        .filter_map(ValueOffsets::from_array)
        .collect::<Vec<_>>();
    let mut count = 0;
    let mut value_bytes = 0usize;
    for (morsel, chunk) in times.chunks(MORSEL_ROWS).enumerate() {
        check()?;
        for relative in input.accepted_indices(chunk) {
            let row = morsel * MORSEL_ROWS + relative;
            count += 1;
            value_bytes = offsets.iter().fold(value_bytes, |bytes, column| {
                bytes.saturating_add(column.bytes(row))
            });
        }
    }
    let fixed = record_charge(record, count, |column| {
        logical_array_indices_charge(column, count, std::iter::empty())
    });
    Ok(fixed.saturating_add(value_bytes))
}

fn record_charge(
    record: &RecordBatch,
    count: usize,
    column_charge: impl Fn(&ArrayRef) -> usize,
) -> usize {
    record
        .columns()
        .iter()
        .fold(0usize, |total, column| {
            total.saturating_add(column_charge(column))
        })
        .saturating_add(ipc_schema_charge(&record.schema()))
        .saturating_add(256)
        .saturating_add(count.saturating_mul(384))
}

fn retained_payload_charge(record: &RecordBatch) -> usize {
    record
        .columns()
        .iter()
        .fold(0usize, |total, column| {
            total.saturating_add(logical_array_charge(column))
        })
        .saturating_add(ipc_schema_charge(&record.schema()))
        .saturating_add(256)
}

fn retained_identity_charge(
    groups: &[GroupId],
    times: &[i64],
    sequences: &SequenceColumn,
) -> usize {
    let rows = times.len();
    groups
        .len()
        .saturating_mul(size_of::<GroupId>())
        .saturating_add(times.len().saturating_mul(size_of::<i64>()))
        .saturating_add(sequences.logical_charge())
        .saturating_add(rows.div_ceil(8).saturating_mul(2))
        .saturating_add(256)
        .saturating_add(ipc_schema_charge(&identity_schema(matches!(
            sequences,
            SequenceColumn::LargeBinary(_)
        ))))
}

pub(super) struct Run {
    pub(super) payload: Option<Arc<RecordBatch>>,
    pub(super) groups: Vec<GroupId>,
    pub(super) times: ScalarBuffer<i64>,
    pub(super) sequences: SequenceColumn,
    payload_live: Vec<bool>,
    identity_live: Vec<bool>,
    payload_rows: usize,
    identity_rows: usize,
    payload_charge: usize,
    identity_charge: usize,
}

impl Run {
    pub(super) fn new(
        record: RecordBatch,
        groups: Vec<GroupId>,
        declaration: &AsofJoinSide,
        sequences: SequenceColumn,
    ) -> Self {
        let payload_rows = record.num_rows();
        debug_assert_ne!(payload_rows, 0);
        let values = admission::times(&record, declaration).values();
        let buffer = values.inner();
        // Times can outlive the retained payload.
        let times = if buffer.capacity() == buffer.len() {
            values.clone()
        } else {
            values.to_vec().into()
        };
        let payload_charge = retained_payload_charge(&record);
        let identity_charge = retained_identity_charge(&groups, &times, &sequences);
        Self {
            payload: Some(Arc::new(record)),
            groups,
            times,
            sequences,
            payload_live: vec![true; payload_rows],
            identity_live: vec![true; payload_rows],
            payload_rows,
            identity_rows: payload_rows,
            payload_charge,
            identity_charge,
        }
    }

    pub(super) fn locator(run: u64, row: usize) -> RowLocator {
        RowLocator {
            run,
            row: u32::try_from(row).expect("Arrow rows fit the ASOF locator domain"),
        }
    }

    pub(super) fn fresh_locators(
        run: u64,
        rows: usize,
    ) -> impl ExactSizeIterator<Item = RowLocator> + Clone {
        (0..rows).map(move |row| Self::locator(run, row))
    }

    pub(super) fn time(&self, locator: RowLocator) -> i64 {
        self.times[locator.row as usize]
    }

    pub(super) fn group(&self, locator: RowLocator) -> GroupId {
        self.groups[locator.row as usize]
    }

    pub(super) fn compare_sequence(
        &self,
        left: RowLocator,
        other: &Self,
        right: RowLocator,
    ) -> Ordering {
        self.sequences
            .compare(left.row as usize, &other.sequences, right.row as usize)
    }

    pub(super) fn compare_left_rows<K: Ord>(
        &self,
        left: usize,
        other: &Self,
        right: usize,
        key_order: impl Fn(GroupId) -> K,
    ) -> Ordering {
        self.times[left]
            .cmp(&other.times[right])
            .then_with(|| key_order(self.groups[left]).cmp(&key_order(other.groups[right])))
            .then_with(|| self.sequences.compare(left, &other.sequences, right))
    }

    pub(super) fn strictly_ordered_left<K: Ord>(&self, key_order: impl Fn(GroupId) -> K) -> bool {
        (1..self.rows()).all(|row| {
            self.compare_left_rows(row - 1, self, row, &key_order)
                .is_lt()
        })
    }

    pub(super) fn has_unique_aligned_times(&self, right: &Self, pending: &[RowLocator]) -> bool {
        if pending.len() != self.rows()
            || self.times() != right.times()
            || self.groups() != right.groups()
        {
            return false;
        }
        // Pending covers the whole run in time/key/sequence order, so equal key-time pairs are adjacent.
        !pending.windows(2).any(|pair| {
            self.group(pair[0]) == self.group(pair[1]) && self.time(pair[0]) == self.time(pair[1])
        })
    }

    pub(super) fn same_identity(&self, left: RowLocator, right: RowLocator) -> bool {
        self.group(left) == self.group(right)
            && self.time(left) == self.time(right)
            && self.compare_sequence(left, self, right).is_eq()
    }

    pub(super) fn has_payload(&self, locator: RowLocator) -> bool {
        self.payload_live[locator.row as usize]
    }

    pub(super) fn has_identity(&self, locator: RowLocator) -> bool {
        self.identity_live[locator.row as usize]
    }

    pub(super) fn is_live(&self) -> bool {
        self.payload_rows != 0 || self.identity_rows != 0
    }

    pub(super) fn charge(&self) -> usize {
        self.identity_charge
            + if self.payload.is_some() {
                self.payload_charge
            } else {
                0
            }
    }

    pub(super) fn restored(
        payload: Option<Arc<RecordBatch>>,
        groups: Vec<GroupId>,
        times: Vec<i64>,
        sequences: SequenceColumn,
        payload_live: Vec<bool>,
        identity_live: Vec<bool>,
        charges: (usize, usize),
    ) -> Result<Self> {
        let (payload_charge, identity_charge) = charges;
        let actual_payload_charge = payload
            .as_ref()
            .map_or(0, |record| retained_payload_charge(record));
        let actual_identity_charge = retained_identity_charge(&groups, &times, &sequences);
        if charges != (actual_payload_charge, actual_identity_charge) {
            return Err(crate::CalcFlowError::CheckpointMismatch {
                message: format!(
                    "ASOF columnar run charges differ from decoded state: payload stored={payload_charge} actual={actual_payload_charge}, identity stored={identity_charge} actual={actual_identity_charge}"
                ),
            });
        }
        let payload_rows = payload_live.iter().filter(|live| **live).count();
        let identity_rows = identity_live.iter().filter(|live| **live).count();
        Ok(Self {
            payload,
            groups,
            times: times.into(),
            sequences,
            payload_live,
            identity_live,
            payload_rows,
            identity_rows,
            payload_charge,
            identity_charge,
        })
    }

    pub(super) fn rows(&self) -> usize {
        self.times.len()
    }

    pub(super) fn payload_record(&self) -> Option<&RecordBatch> {
        self.payload.as_deref()
    }

    pub(super) fn payload_liveness(&self) -> &[bool] {
        &self.payload_live
    }

    pub(super) fn identity_liveness(&self) -> &[bool] {
        &self.identity_live
    }

    pub(super) fn groups(&self) -> &[GroupId] {
        &self.groups
    }

    pub(super) fn times(&self) -> &[i64] {
        &self.times
    }

    pub(super) fn sequences(&self) -> &SequenceColumn {
        &self.sequences
    }

    pub(super) fn charges(&self) -> (usize, usize) {
        (self.payload_charge, self.identity_charge)
    }

    pub(super) fn drop_payload(&mut self, locator: RowLocator) -> bool {
        let row = locator.row as usize;
        if !std::mem::take(&mut self.payload_live[row]) {
            return false;
        }
        self.payload_rows -= 1;
        if self.payload_rows == 0 {
            // An identity-only run must fit its reservation during subsequent checkpoint capture.
            if self.identity_rows != 0 {
                self.sequences.detach_from_payload();
            }
            self.payload = None;
        }
        true
    }

    pub(super) fn can_clear_identities_densely(&self) -> bool {
        self.identity_rows == 0 || self.identity_rows >= self.identity_live.len().div_ceil(2)
    }

    pub(super) fn clear_identities(&mut self) {
        if self.identity_rows != 0 {
            self.identity_live.fill(false);
            self.identity_rows = 0;
        }
    }

    pub(super) fn drop_identity(&mut self, locator: RowLocator) -> bool {
        let row = locator.row as usize;
        if !std::mem::take(&mut self.identity_live[row]) {
            return false;
        }
        self.identity_rows -= 1;
        true
    }
}
