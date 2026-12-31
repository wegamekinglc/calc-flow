//! Immutable columnar Join runs and selection-driven probe/materialization.

use super::{
    HotProjection, JoinSide, JoinStateLimits, JoinTimeBounds, PayloadRef, StreamJoinType,
    native_dictionary::{TimedEntry, WindowBounds, WindowCursor, ordered_window_bounds},
    operator_error, output_gather,
};
use crate::operator::keyed::{GroupId, KeyStore, MORSEL_ROWS};
use crate::operator::output_chunk::OutputChunkErrors;
use crate::{
    Batch, BatchMetadata, CalcFlowError, EdgeBudget, EventTime, Result, StreamingFailureReason,
};
use datafusion::arrow::{
    array::{Array, BooleanArray, GenericByteArray, StringArray, UInt64Array},
    buffer::NullBuffer,
    compute::take,
    datatypes::{
        ArrowNativeType, BinaryType, ByteArrayType, DataType, LargeBinaryType, LargeUtf8Type,
        SchemaRef, Utf8Type,
    },
    record_batch::{RecordBatch, RecordBatchOptions},
};
#[cfg(test)]
use sha2::{Digest, Sha256};
use std::{
    cell::LazyCell,
    collections::{BTreeMap, BTreeSet, VecDeque},
    mem::size_of,
    sync::Arc,
};

mod delivery;
mod finite_parallel;
mod projected;
mod stream_parallel;
use delivery::{ChunkRanges, PlannedOutput};
pub(super) use stream_parallel::can_prepare_async;

const OUTPUT_CHUNK_ROWS: usize = 64_000;
const RUN_OWNER_BYTES: usize = size_of::<Run>() + size_of::<LiveRun>() + 64;
const BUCKET_OWNER_BYTES: usize = size_of::<Bucket>() + 64;
const ROW_COLUMN_BYTES: usize =
    size_of::<GroupId>() + size_of::<i64>() + size_of::<u64>() + size_of::<RowLocator>();

#[cfg(test)]
thread_local! {
    pub(super) static IDENTITY_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static GLOBAL_LOCATOR_COPY_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static BUCKET_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static MERGE_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn reset_merge_visits() {
    MERGE_VISITS.set(0);
}

#[cfg(test)]
pub(super) fn merge_visits() -> usize {
    MERGE_VISITS.get()
}

#[cfg(test)]
thread_local! {
    static RUN_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn reset_run_lookups() {
    RUN_LOOKUPS.set(0);
}

#[cfg(test)]
pub(super) fn run_lookups() -> usize {
    RUN_LOOKUPS.get()
}

#[cfg(test)]
pub(super) use projected::{projected_operand_reads, reset_projected_operand_reads};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct RunId(u64);

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct RowLocator {
    run: RunId,
    row: u16,
    witnessed: bool,
}

// Probe spans store the exclusive end of a morsel-local input range.
const _: () = assert!(MORSEL_ROWS <= u16::MAX as usize);
const _: () = assert!(size_of::<RowLocator>() == size_of::<(RunId, u32)>());

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct LocatorEntry {
    time: EventTime,
    row_id: u64,
    locator: RowLocator,
    group: GroupId,
}

impl TimedEntry for LocatorEntry {
    fn event_time(&self) -> EventTime {
        self.time
    }
}

impl LocatorEntry {
    fn index_owner(&self) -> (GroupId, EventTime, u64, RunId, u16) {
        (
            self.group,
            self.time,
            self.row_id,
            self.locator.run,
            self.locator.row,
        )
    }

    fn identity(self) -> (EventTime, u64) {
        #[cfg(test)]
        IDENTITY_READS.set(IDENTITY_READS.get() + 1);
        (self.time, self.row_id)
    }
}

pub(super) struct RouteInput<'a> {
    payload: &'a RecordBatch,
    key_indices: &'a [usize],
    times: Vec<EventTime>,
    row_ids: Vec<u64>,
    retain: BooleanArray,
    next_row_id: u64,
}

impl<'a> RouteInput<'a> {
    pub(super) fn new(
        payload: &'a RecordBatch,
        key_indices: &'a [usize],
        times: Vec<EventTime>,
        row_ids: Vec<u64>,
        retain: BooleanArray,
        next_row_id: u64,
    ) -> Result<Self> {
        let rows = payload.num_rows();
        if rows > MORSEL_ROWS
            || times.len() != rows
            || row_ids.len() != rows
            || retain.len() != rows
            || retain.null_count() != 0
            || row_ids.windows(2).any(|pair| pair[0] >= pair[1])
            || row_ids.last().is_some_and(|last| next_row_id <= *last)
        {
            return Err(run_error("invalid admitted run columns or row-ID frontier"));
        }
        Ok(Self {
            payload,
            key_indices,
            times,
            row_ids,
            retain,
            next_row_id,
        })
    }
}

/// Payload and metadata use compact positions. Row IDs preserve source order.
pub(super) struct Incoming {
    payload: RecordBatch,
    groups: Vec<GroupId>,
    times: Vec<EventTime>,
    row_ids: Vec<u64>,
    retain: BooleanArray,
    next_row_id: u64,
}

impl Incoming {
    pub(super) fn groups_prefix(&self, len: usize) -> Vec<GroupId> {
        self.groups[..len].to_vec()
    }

    pub(super) fn new(input: RouteInput<'_>, groups: Vec<GroupId>) -> Result<Self> {
        if groups.len() != input.payload.num_rows() {
            return Err(run_error("invalid admitted run columns or row-ID frontier"));
        }
        Ok(Self {
            payload: input.payload.clone(),
            groups,
            times: input.times,
            row_ids: input.row_ids,
            retain: input.retain,
            next_row_id: input.next_row_id,
        })
    }

    pub(super) fn route(
        input: RouteInput<'_>,
        keys: &mut KeyStore,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Self> {
        let arrays = input
            .key_indices
            .iter()
            .map(|&index| input.payload.column(index).clone())
            .collect::<Vec<_>>();
        if arrays.iter().any(|array| array.null_count() != 0) {
            return Err(run_error("Join run routing received a null key"));
        }
        let cut = keys.cut();
        keys.route_with_limit_cached(&arrays, usize::MAX, check)
            .and_then(|groups| Self::new(input, groups))
            .inspect_err(|_| keys.rollback(cut))
    }

    fn len(&self) -> usize {
        self.payload.num_rows()
    }

    fn retained(&self, row: usize) -> bool {
        self.retain.value(row)
    }

    fn payload_at(&self, row: usize) -> PayloadRef<'_> {
        PayloadRef::Record(&self.payload, row)
    }
}

enum RunCharge {
    Fixed { row: usize },
    Variable { rows: Vec<usize> },
}

impl RunCharge {
    fn read(record: &RecordBatch) -> Result<Self> {
        let fixed = record.columns().iter().try_fold(0usize, |total, column| {
            if column.null_count() != 0 {
                return None;
            }
            let charge = usize::try_from(super::fixed_cell_charge(column.data_type())?).ok()?;
            total.checked_add(charge)
        });
        if let Some(row) = fixed {
            return Ok(Self::Fixed { row });
        }
        if let Some(rows) = flat_offset_run_charges(record) {
            return Ok(Self::Variable { rows });
        }
        let rows = (0..record.num_rows())
            .map(|row| {
                record.columns().iter().try_fold(0usize, |total, column| {
                    let charge = usize::try_from(super::logical_cell_charge(column.as_ref(), row)?)
                        .map_err(|_| run_error("run charge exceeds the address space"))?;
                    total
                        .checked_add(charge)
                        .ok_or_else(|| run_error("run charge overflowed"))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self::Variable { rows })
    }

    fn total(&self, rows: usize) -> Result<usize> {
        let payload = match self {
            Self::Fixed { row } => row
                .checked_mul(rows)
                .ok_or_else(|| run_error("fixed run charge overflowed"))?,
            Self::Variable { rows: charges } => {
                charges.iter().try_fold(0usize, |total, charge| {
                    total
                        .checked_add(*charge)
                        .ok_or_else(|| run_error("variable run charge overflowed"))
                })?
            }
        };
        let identity = rows
            .checked_mul(ROW_COLUMN_BYTES)
            .ok_or_else(|| run_error("run identity charge overflowed"))?;
        payload
            .checked_add(identity)
            .and_then(|bytes| bytes.checked_add(RUN_OWNER_BYTES))
            .ok_or_else(|| run_error("run owner charge overflowed"))
    }

    fn rows_charge(&self, mut ordinals: impl ExactSizeIterator<Item = usize>) -> Result<usize> {
        let count = ordinals.len();
        let overflow = || run_error("run prefix charge overflowed");
        let identity = count.checked_mul(ROW_COLUMN_BYTES).ok_or_else(overflow)?;
        match self {
            Self::Fixed { row } => row
                .checked_mul(count)
                .and_then(|bytes| bytes.checked_add(identity)),
            Self::Variable { rows } => {
                ordinals.try_fold(identity, |total, row| total.checked_add(rows[row]))
            }
        }
        .ok_or_else(overflow)
    }
}

fn flat_offset_run_charges(record: &RecordBatch) -> Option<Vec<usize>> {
    let (column, null_row_charge) = flat_offset_layout(record)?;
    match column.data_type() {
        DataType::Utf8 => flat_offset_row_charges::<Utf8Type>(column, null_row_charge),
        DataType::Binary => flat_offset_row_charges::<BinaryType>(column, null_row_charge),
        DataType::LargeUtf8 => flat_offset_row_charges::<LargeUtf8Type>(column, null_row_charge),
        DataType::LargeBinary => {
            flat_offset_row_charges::<LargeBinaryType>(column, null_row_charge)
        }
        _ => None,
    }
}

fn flat_offset_layout(record: &RecordBatch) -> Option<(&dyn Array, usize)> {
    let mut offset_column = None;
    // Mixed rows include one validity byte per column, including a null offset cell.
    let mut null_row_charge = record.num_columns();
    for column in record.columns() {
        if let Some(width) = super::fixed_cell_charge(column.data_type()) {
            if column.null_count() != 0 {
                return None;
            }
            null_row_charge = null_row_charge.checked_add(usize::try_from(width).ok()?)?;
        } else if offset_column.replace(column.as_ref()).is_some() {
            return None;
        }
    }
    offset_column.map(|column| (column, null_row_charge))
}

fn flat_offset_row_charges<T: ByteArrayType>(
    column: &dyn Array,
    null_row_charge: usize,
) -> Option<Vec<usize>> {
    let column = column.as_any().downcast_ref::<GenericByteArray<T>>()?;
    let valid_row_charge = null_row_charge.checked_add(size_of::<T::Offset>())?;
    let offsets = column.value_offsets();
    let mut rows = Vec::with_capacity(column.len());
    if let Some(nulls) = column.nulls().filter(|nulls| nulls.null_count() != 0) {
        append_nullable_offset_charges(
            &mut rows,
            offsets,
            nulls,
            valid_row_charge,
            null_row_charge,
        )?;
    } else {
        for pair in offsets.array_windows::<2>() {
            rows.push(flat_offset_pair_charge(pair, valid_row_charge)?);
        }
    }
    Some(rows)
}

fn append_nullable_offset_charges<O: ArrowNativeType>(
    rows: &mut Vec<usize>,
    offsets: &[O],
    nulls: &NullBuffer,
    valid_row_charge: usize,
    null_row_charge: usize,
) -> Option<()> {
    for (pair, valid) in offsets.array_windows::<2>().zip(nulls.iter()) {
        rows.push(if valid {
            flat_offset_pair_charge(pair, valid_row_charge)?
        } else {
            null_row_charge
        });
    }
    Some(())
}

#[inline]
fn flat_offset_pair_charge<O: ArrowNativeType>(
    [start, end]: &[O; 2],
    valid_row_charge: usize,
) -> Option<usize> {
    let bytes = end.to_usize()?.checked_sub(start.to_usize()?)?;
    valid_row_charge.checked_add(bytes)
}

struct Run {
    id: RunId,
    payload: RecordBatch,
    groups: Box<[GroupId]>,
    times: Box<[i64]>,
    row_ids: Box<[u64]>,
    order: Box<[usize]>,
    charge: RunCharge,
    bytes: usize,
}

impl Run {
    fn new(id: RunId, incoming: &Incoming) -> Result<Option<Arc<Self>>> {
        if incoming.retain.true_count() == 0 {
            return Ok(None);
        }
        let selected = (0..incoming.len())
            .filter(|&row| incoming.retained(row))
            .collect::<Vec<_>>();
        let columns = if selected.len() == incoming.len() {
            incoming.payload.columns().to_vec()
        } else {
            let source_rows = UInt64Array::from_iter_values(
                selected
                    .iter()
                    .map(|&row| u64::try_from(row).expect("validated morsel row fits u64")),
            );
            incoming
                .payload
                .columns()
                .iter()
                .map(|column| {
                    take(column.as_ref(), &source_rows, None).map_err(|error| {
                        operator_error("Join runs", &format!("retained take failed: {error}"))
                    })
                })
                .collect::<Result<Vec<_>>>()?
        };
        let payload = RecordBatch::try_new_with_options(
            incoming.payload.schema(),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(selected.len())),
        )
        .map_err(|error| operator_error("Join runs", &format!("retained batch failed: {error}")))?;
        let groups = selected
            .iter()
            .map(|&row| incoming.groups[row])
            .collect::<Vec<_>>();
        let times = selected
            .iter()
            .map(|&row| incoming.times[row].as_micros())
            .collect::<Vec<_>>();
        let row_ids = selected
            .iter()
            .map(|&row| incoming.row_ids[row])
            .collect::<Vec<_>>();
        let mut order = (0..selected.len()).collect::<Vec<_>>();
        order.sort_by_key(|&row| (times[row], row_ids[row]));
        let charge = RunCharge::read(&payload)?;
        let bytes = charge.total(selected.len())?;
        Ok(Some(Arc::new(Self {
            id,
            payload,
            groups: groups.into(),
            times: times.into(),
            row_ids: row_ids.into(),
            order: order.into(),
            charge,
            bytes,
        })))
    }

    fn len(&self) -> usize {
        self.row_ids.len()
    }

    fn identity(&self, row: usize) -> (EventTime, u64) {
        (EventTime::from_micros(self.times[row]), self.row_ids[row])
    }

    fn covers_left_times(&self, times: &[EventTime], bounds: JoinTimeBounds) -> bool {
        // The right run's order is chronological, independent of group order.
        let (Some(&first), Some(&last)) = (self.order.first(), self.order.last()) else {
            return false;
        };
        let earliest = EventTime::from_micros(self.times[first]);
        let latest = EventTime::from_micros(self.times[last]);
        let start = super::native_lookup::time_range(bounds, false, latest).0;
        let end = super::native_lookup::time_range(bounds, false, earliest).1;
        times.iter().all(|time| (start..=end).contains(time))
    }

    fn entry_at(&self, row: usize) -> LocatorEntry {
        LocatorEntry {
            time: EventTime::from_micros(self.times[row]),
            row_id: self.row_ids[row],
            locator: RowLocator {
                run: self.id,
                row: u16::try_from(row).expect("run morsel fits u16"),
                witnessed: false,
            },
            group: self.groups[row],
        }
    }

    fn entries(&self) -> impl Iterator<Item = LocatorEntry> + '_ {
        self.order.iter().map(|&row| self.entry_at(row))
    }
}

#[derive(Clone)]
struct LiveRun {
    run: Arc<Run>,
    head: usize,
    released_bytes: usize,
}

impl LiveRun {
    fn first_live_identity(&self) -> (EventTime, u64) {
        #[cfg(test)]
        RESTORE_MEMBERSHIP_READS.set(RESTORE_MEMBERSHIP_READS.get() + 1);
        self.run.identity(self.run.order[self.head])
    }
}

pub(super) fn count_hot_keys(
    record: &RecordBatch,
    key_indices: &[usize],
    keys: &mut KeyStore,
    counts: &mut BTreeMap<GroupId, usize>,
) -> Result<()> {
    if let [index] = key_indices
        && let Some(values) = record
            .column(*index)
            .as_any()
            .downcast_ref::<StringArray>()
            .filter(|values| values.null_count() == 0)
    {
        return count_string_keys(values, keys, counts);
    }
    let arrays = key_indices
        .iter()
        .map(|&index| record.column(index).clone())
        .collect::<Vec<_>>();
    let limit = keys.len().saturating_add(record.num_rows());
    for group in keys.route_with_limit(&arrays, limit, &mut || Ok(()))? {
        *counts.entry(group).or_default() += 1;
    }
    Ok(())
}

fn count_string_keys(
    values: &StringArray,
    keys: &mut KeyStore,
    counts: &mut BTreeMap<GroupId, usize>,
) -> Result<()> {
    if values.is_empty() {
        return Ok(());
    }
    let mut indices = hashbrown::HashMap::<&str, usize, ahash::RandomState>::default();
    let mut distinct = Vec::new();
    for row in 0..values.len() {
        let value = values.value(row);
        let index = *indices.entry(value).or_insert_with(|| {
            distinct.push((value, 0usize));
            distinct.len() - 1
        });
        distinct[index].1 += 1;
    }
    let limit = keys.len().saturating_add(distinct.len());
    let dictionary = StringArray::from_iter_values(distinct.iter().map(|&(value, _)| value));
    let groups = keys.route_with_limit(&[Arc::new(dictionary)], limit, &mut || Ok(()))?;
    for (group, (_, count)) in groups.into_iter().zip(distinct) {
        *counts.entry(group).or_default() += count;
    }
    Ok(())
}

pub(super) fn hot_batch_charge(
    batch: &Batch,
    key_indices: &[usize],
    keys: &mut KeyStore,
) -> Result<(usize, usize)> {
    let mut run_bytes = 0usize;
    let mut groups = BTreeMap::<GroupId, usize>::new();
    for record in batch.table_payload()?.batches() {
        for start in (0..record.num_rows()).step_by(MORSEL_ROWS) {
            let rows = (record.num_rows() - start).min(MORSEL_ROWS);
            let record = record.slice(start, rows);
            run_bytes = run_bytes
                .checked_add(RunCharge::read(&record)?.total(rows)?)
                .ok_or_else(|| run_error("hot state run charge overflowed"))?;
            count_hot_keys(&record, key_indices, keys, &mut groups)?;
        }
    }
    let rows = batch.num_rows();
    let bytes = groups
        .into_values()
        .try_fold(run_bytes, |total, count| {
            total
                .checked_add(BUCKET_OWNER_BYTES)?
                .checked_add(deferred_locator_bytes(count)?)
        })
        .and_then(|bytes| bytes.checked_add(deferred_locator_bytes(rows)?))
        .ok_or_else(|| run_error("hot state owner charge overflowed"))?;
    Ok((rows, bytes))
}

// Charge the same four-slot initial capacity and doubling used for deferred
// locator storage, without allocating row-sized indices just to read capacity.
fn deferred_locator_bytes(rows: usize) -> Option<usize> {
    if rows == 0 {
        return Some(0);
    }
    rows.max(4)
        .checked_next_power_of_two()?
        .checked_mul(size_of::<LocatorEntry>())
}

/// Reclaim a mostly expired locator array while keeping small watermark advances cheap.
fn compact_locator_prefix(
    entries: &mut Vec<LocatorEntry>,
    head: &mut usize,
    #[cfg(test)] global: bool,
) -> usize {
    let active = entries.len() - *head;
    if !should_reclaim_locators(*head, active) {
        return 0;
    }
    let old_capacity = entries.capacity();
    #[cfg(test)]
    if global {
        GLOBAL_LOCATOR_COPY_ROWS.set(GLOBAL_LOCATOR_COPY_ROWS.get() + active);
    }
    entries.copy_within(*head.., 0);
    entries.truncate(active);
    entries.shrink_to_fit();
    *head = 0;
    (old_capacity - entries.capacity()) * size_of::<LocatorEntry>()
}

fn should_reclaim_locators(expired: usize, active: usize) -> bool {
    expired >= 64 && active <= expired / 3
}

#[derive(Clone)]
pub(super) struct Bucket {
    entries: Vec<LocatorEntry>,
    head: usize,
}

impl Bucket {
    fn active(&self) -> &[LocatorEntry] {
        &self.entries[self.head..]
    }

    fn charge(&self) -> usize {
        BUCKET_OWNER_BYTES + self.entries.capacity() * size_of::<LocatorEntry>()
    }
}

#[derive(Clone)]
struct Side {
    runs: BTreeMap<RunId, LiveRun>,
    buckets: BTreeMap<GroupId, Bucket>,
    // Stored in chronological (oldest-first) order in a ring buffer so
    // monotonic appends push onto the back in O(incoming) and watermark
    // reclamation drains expired prefixes from the front with zero live copies.
    expiration: VecDeque<LocatorEntry>,
    expiration_head: usize,
    rows: usize,
    bytes: usize,
    next_row_id: u64,
}

impl Side {
    fn empty() -> Self {
        Self {
            runs: BTreeMap::new(),
            buckets: BTreeMap::new(),
            expiration: VecDeque::new(),
            expiration_head: 0,
            rows: 0,
            bytes: 0,
            next_row_id: 0,
        }
    }

    fn covered_incoming_times(
        &self,
        bounds: JoinTimeBounds,
        incoming_is_left: bool,
    ) -> Option<std::ops::RangeInclusive<EventTime>> {
        let start = super::native_lookup::time_range(
            bounds,
            !incoming_is_left,
            self.live_expiration_last()?.time,
        )
        .0;
        let end = super::native_lookup::time_range(
            bounds,
            !incoming_is_left,
            self.live_expiration_first()?.time,
        )
        .1;
        Some(start..=end)
    }

    fn uniform_bucket_width(&self) -> Option<usize> {
        let (last, bucket) = self.buckets.last_key_value()?;
        let width = bucket.active().len();
        if width < 2 {
            return None;
        }
        (last.index() == self.buckets.len() - 1
            && self.buckets.values().all(|b| b.active().len() == width))
        .then_some(width)
    }

    fn expiration_charge(&self) -> usize {
        self.expiration.capacity() * size_of::<LocatorEntry>()
    }

    fn live_expiration_len(&self) -> usize {
        self.expiration.len() - self.expiration_head
    }

    fn live_expiration_first(&self) -> Option<&LocatorEntry> {
        self.expiration.get(self.expiration_head)
    }

    fn live_expiration_last(&self) -> Option<&LocatorEntry> {
        (self.live_expiration_len() > 0)
            .then(|| self.expiration.back())
            .flatten()
    }

    fn live_expiration_iter(&self) -> std::collections::vec_deque::Iter<'_, LocatorEntry> {
        self.expiration.range(self.expiration_head..)
    }

    /// Returns a chronological subrange of the live expiration index.
    pub(super) fn expiring_range(
        &self,
        range: std::ops::Range<usize>,
    ) -> std::collections::vec_deque::Iter<'_, LocatorEntry> {
        self.expiration
            .range(self.expiration_head + range.start..self.expiration_head + range.end)
    }

    fn live_expiration_partition_point(
        &self,
        mut pred: impl FnMut(&LocatorEntry) -> bool,
    ) -> usize {
        let (front, back) = self.expiration.as_slices();
        if self.expiration_head < front.len() {
            let first = &front[self.expiration_head..];
            let pos = first.partition_point(&mut pred);
            if pos < first.len() {
                pos
            } else {
                first.len() + back.partition_point(pred)
            }
        } else {
            let offset = self.expiration_head - front.len();
            back[offset..].partition_point(pred)
        }
    }

    fn reclaim_expiration(&mut self) {
        let active = self.live_expiration_len();
        if should_reclaim_locators(self.expiration_head, active) {
            let old_charge = self.expiration_charge();
            self.expiration.drain(..self.expiration_head);
            self.expiration.shrink_to_fit();
            self.expiration_head = 0;
            self.bytes -= old_charge - self.expiration_charge();
        }
    }
}

const MAX_DENSE_BUCKET_LOOKUP: usize = 262_144;
const MAX_DENSE_INCOMING_GROUPS: usize = 65_536;

pub(super) struct BucketLookup<'a> {
    buckets: &'a BTreeMap<GroupId, Bucket>,
    dense: Vec<Option<&'a Bucket>>,
}

impl<'a> BucketLookup<'a> {
    pub(super) fn new(buckets: &'a BTreeMap<GroupId, Bucket>, visits: usize) -> Self {
        let mut dense = Vec::new();
        if let Some((last, _)) = buckets.last_key_value()
            && last.index() < visits.saturating_mul(2).min(MAX_DENSE_BUCKET_LOOKUP)
            && buckets.len().saturating_mul(4) > last.index()
        {
            dense.resize(last.index() + 1, None);
            for (&group, bucket) in buckets {
                dense[group.index()] = Some(bucket);
            }
        }
        Self { buckets, dense }
    }

    pub(super) fn get(&self, group: GroupId) -> Option<&'a Bucket> {
        #[cfg(test)]
        BUCKET_READS.set(BUCKET_READS.get() + 1);
        if self.dense.is_empty() {
            self.buckets.get(&group)
        } else {
            self.dense.get(group.index()).copied().flatten()
        }
    }

    #[cfg(test)]
    pub(super) fn is_dense(&self) -> bool {
        !self.dense.is_empty()
    }
}

enum ExpirationUpdate {
    Append {
        entries: Vec<LocatorEntry>,
        target_cap: usize,
        compact_in_place: bool,
    },
    Replace(VecDeque<LocatorEntry>),
}

struct SideUpdate {
    runs: Vec<Arc<Run>>,
    buckets: Vec<(GroupId, Bucket)>,
    expiration: ExpirationUpdate,
    rows: usize,
    bytes: usize,
}

fn incoming_expiration_capacity(side: &Side, added_rows: usize) -> Result<usize> {
    if side.live_expiration_len() == 0 && added_rows > side.expiration.capacity() {
        expiration_target_capacity(added_rows)
    } else {
        Ok(added_rows)
    }
}

fn count_dense_incoming_groups(runs: &[Arc<Run>], dense_limit: usize) -> (Vec<usize>, bool) {
    let mut counts = Vec::<usize>::new();
    let mut has_sparse = false;
    for run in runs {
        for &group in &run.groups {
            let index = group.index();
            if index < dense_limit {
                if index >= counts.len() {
                    counts.resize(index + 1, 0);
                }
                counts[index] += 1;
            } else {
                has_sparse = true;
            }
        }
    }
    (counts, has_sparse)
}

fn ensure_sorted_expiration(entries: &mut [LocatorEntry]) {
    if entries
        .windows(2)
        .any(|pair| pair[0].identity() >= pair[1].identity())
    {
        entries.sort_unstable_by_key(|entry| entry.identity());
    }
}

fn incoming_locators_with_counts(
    runs: &[Arc<Run>],
    counts: Vec<usize>,
    expiration_cap: usize,
) -> (
    impl Iterator<Item = (GroupId, Vec<LocatorEntry>)>,
    Vec<LocatorEntry>,
) {
    let mut dense: Vec<Vec<LocatorEntry>> = counts.into_iter().map(Vec::with_capacity).collect();
    let mut sparse = BTreeMap::<GroupId, Vec<LocatorEntry>>::new();
    let mut expiration = Vec::with_capacity(expiration_cap);
    for entry in runs.iter().flat_map(|run| run.entries()) {
        let index = entry.group.index();
        if index < dense.len() {
            dense[index].push(entry);
        } else {
            sparse.entry(entry.group).or_default().push(entry);
        }
        expiration.push(entry);
    }
    let grouped = dense
        .into_iter()
        .filter(|entries| !entries.is_empty())
        .map(|entries| (entries[0].group, entries))
        .chain(sparse);
    (grouped, expiration)
}

fn incoming_locators(
    runs: &[Arc<Run>],
    rows: usize,
    expiration_cap: usize,
) -> (
    impl Iterator<Item = (GroupId, Vec<LocatorEntry>)>,
    Vec<LocatorEntry>,
) {
    let dense_limit = rows.saturating_mul(2).min(MAX_DENSE_INCOMING_GROUPS);
    let (counts, _) = count_dense_incoming_groups(runs, dense_limit);
    incoming_locators_with_counts(runs, counts, expiration_cap)
}

fn merge_one_bucket(
    side: &Side,
    group: GroupId,
    mut entries: Vec<LocatorEntry>,
) -> (GroupId, Bucket) {
    if entries
        .windows(2)
        .any(|pair| pair[0].identity() >= pair[1].identity())
    {
        entries.sort_unstable_by_key(|entry| entry.identity());
    }
    let previous = side.buckets.get(&group).map_or(&[][..], Bucket::active);
    let merged = merge(previous, entries);
    (
        group,
        Bucket {
            entries: merged,
            head: 0,
        },
    )
}

fn prepare_side_buckets(
    side: &Side,
    grouped: impl Iterator<Item = (GroupId, Vec<LocatorEntry>)>,
    added_rows: usize,
    workers: usize,
) -> Vec<(GroupId, Bucket)> {
    if workers >= 2 && added_rows >= finite_parallel::MIN_PARALLEL_ROWS {
        finite_parallel::merge_buckets_parallel(side, grouped.collect(), workers)
    } else {
        grouped
            .map(|(group, entries)| merge_one_bucket(side, group, entries))
            .collect()
    }
}

impl SideUpdate {
    fn sum_bucket_charges(
        side: &Side,
        buckets: &[(GroupId, Bucket)],
        run_bytes: usize,
        new_exp_bytes: usize,
        replaced_exp_bytes: usize,
    ) -> Result<(usize, usize)> {
        let new_owner_bytes = buckets
            .iter()
            .try_fold(run_bytes, |total, (_, bucket)| {
                total.checked_add(bucket.charge())
            })
            .and_then(|bytes| bytes.checked_add(new_exp_bytes))
            .ok_or_else(|| run_error("state update charge overflowed"))?;
        let replaced_bytes = buckets
            .iter()
            .try_fold(replaced_exp_bytes, |total, (group, _)| {
                total.checked_add(side.buckets.get(group).map_or(0, Bucket::charge))
            })
            .ok_or_else(|| run_error("replaced state charge overflowed"))?;
        Ok((new_owner_bytes, replaced_bytes))
    }

    fn compute_update_bytes(
        side: &Side,
        buckets: &[(GroupId, Bucket)],
        new_exp_bytes: usize,
        replaced_exp_bytes: usize,
        run_bytes: usize,
    ) -> Result<(usize, usize)> {
        let (new_owner_bytes, replaced_bytes) =
            Self::sum_bucket_charges(side, buckets, run_bytes, new_exp_bytes, replaced_exp_bytes)?;
        let bytes = side
            .bytes
            .checked_add(new_owner_bytes)
            .and_then(|bytes| bytes.checked_sub(replaced_bytes))
            .ok_or_else(|| run_error("state byte count overflowed"))?;
        let prospective = side
            .bytes
            .checked_add(new_owner_bytes)
            .ok_or_else(|| run_error("prospective state charge overflowed"))?;
        Ok((bytes, prospective))
    }

    fn check_limits(
        rows: usize,
        bytes: usize,
        prospective: usize,
        limits: JoinStateLimits,
    ) -> Result<()> {
        let over_rows = u64::try_from(rows).unwrap_or(u64::MAX) > limits.max_state_rows_per_side();
        let over_bytes =
            u64::try_from(bytes).unwrap_or(u64::MAX) > limits.max_state_bytes_per_side();
        let over_peak =
            u64::try_from(prospective).unwrap_or(u64::MAX) > limits.max_state_bytes_per_side();
        if over_rows || over_bytes || over_peak {
            return Err(super::operator_reason(
                "Join runs",
                StreamingFailureReason::JoinStateLimitExceeded,
                "input batch state limit exceeded",
            ));
        }
        Ok(())
    }

    fn finalize_update(
        side: &Side,
        runs: Vec<Arc<Run>>,
        buckets: Vec<(GroupId, Bucket)>,
        expiration_entries: Vec<LocatorEntry>,
        rows: usize,
        run_bytes: usize,
        limits: JoinStateLimits,
    ) -> Result<Self> {
        let (expiration, new_exp_bytes, replaced_exp_bytes) =
            plan_expiration_update(side, expiration_entries)?;
        let (bytes, prospective) = Self::compute_update_bytes(
            side,
            &buckets,
            new_exp_bytes,
            replaced_exp_bytes,
            run_bytes,
        )?;
        Self::check_limits(rows, bytes, prospective, limits)?;
        Ok(Self {
            runs,
            buckets,
            expiration,
            rows,
            bytes,
        })
    }

    fn count_runs(side: &Side, runs: &[Arc<Run>]) -> Result<(usize, usize, usize)> {
        let mut rows = side.rows;
        let mut run_bytes = 0usize;
        for run in runs {
            rows = rows
                .checked_add(run.len())
                .ok_or_else(|| run_error("state row count overflowed"))?;
            run_bytes = run_bytes
                .checked_add(run.bytes)
                .ok_or_else(|| run_error("state run charge overflowed"))?;
        }
        Ok((rows, rows - side.rows, run_bytes))
    }

    fn prepare(
        side: &Side,
        runs: Vec<Arc<Run>>,
        limits: JoinStateLimits,
        workers: usize,
    ) -> Result<Self> {
        let (rows, added_rows, run_bytes) = Self::count_runs(side, &runs)?;
        let expiration_cap = incoming_expiration_capacity(side, added_rows)?;
        let (grouped, mut expiration_entries) =
            incoming_locators(&runs, added_rows, expiration_cap);
        ensure_sorted_expiration(&mut expiration_entries);
        let buckets = prepare_side_buckets(side, grouped, added_rows, workers);
        Self::finalize_update(
            side,
            runs,
            buckets,
            expiration_entries,
            rows,
            run_bytes,
            limits,
        )
    }

    async fn prepare_buckets_async(
        side: &Arc<Side>,
        grouped: impl Iterator<Item = (GroupId, Vec<LocatorEntry>)>,
        added_rows: usize,
        finite_workers: usize,
        context: &crate::StreamOperatorContext<'_>,
    ) -> Result<Vec<(GroupId, Bucket)>> {
        if added_rows < finite_parallel::MIN_PARALLEL_ROWS
            || !stream_parallel::has_stream_pool(context)
        {
            return Ok(prepare_side_buckets(
                side,
                grouped,
                added_rows,
                finite_workers,
            ));
        }
        let grouped_vec: Vec<_> = grouped.collect();
        let stream_lanes = stream_parallel::merge_lanes(context, &grouped_vec, added_rows);
        if stream_lanes >= 2 {
            return stream_parallel::merge_buckets_stream_parallel(
                side,
                grouped_vec,
                stream_lanes,
                context,
            )
            .await;
        }
        Ok(prepare_side_buckets(
            side,
            grouped_vec.into_iter(),
            added_rows,
            finite_workers,
        ))
    }

    async fn prepare_async(
        side: &Arc<Side>,
        runs: Vec<Arc<Run>>,
        limits: JoinStateLimits,
        finite_workers: usize,
        context: &crate::StreamOperatorContext<'_>,
    ) -> Result<Self> {
        let (rows, added_rows, run_bytes) = Self::count_runs(side, &runs)?;
        let expiration_cap = incoming_expiration_capacity(side, added_rows)?;
        let dense_limit = added_rows.saturating_mul(2).min(MAX_DENSE_INCOMING_GROUPS);
        let (counts, has_sparse) = count_dense_incoming_groups(&runs, dense_limit);
        if !has_sparse
            && added_rows >= finite_parallel::MIN_PARALLEL_ROWS
            && let Some((buckets, expiration_entries)) =
                stream_parallel::try_scatter_merge_side_update(
                    side,
                    &runs,
                    &counts,
                    added_rows,
                    expiration_cap,
                    context,
                )
                .await?
        {
            return Self::finalize_update(
                side,
                runs,
                buckets,
                expiration_entries,
                rows,
                run_bytes,
                limits,
            );
        }
        let (grouped, mut expiration_entries) =
            incoming_locators_with_counts(&runs, counts, expiration_cap);
        ensure_sorted_expiration(&mut expiration_entries);
        let buckets =
            Self::prepare_buckets_async(side, grouped, added_rows, finite_workers, context).await?;
        Self::finalize_update(
            side,
            runs,
            buckets,
            expiration_entries,
            rows,
            run_bytes,
            limits,
        )
    }

    fn install(self, side: &mut Side) {
        for run in self.runs {
            side.runs.insert(
                run.id,
                LiveRun {
                    run,
                    head: 0,
                    released_bytes: 0,
                },
            );
        }
        for (group, bucket) in self.buckets {
            side.buckets.insert(group, bucket);
        }
        let projected_exp = match self.expiration {
            ExpirationUpdate::Append {
                entries,
                target_cap,
                compact_in_place,
            } => {
                if !entries.is_empty() {
                    if target_cap > side.expiration.capacity() {
                        let mut next = VecDeque::with_capacity(target_cap);
                        next.extend(side.live_expiration_iter().copied());
                        next.extend(entries);
                        side.expiration = next;
                        side.expiration_head = 0;
                    } else {
                        if compact_in_place {
                            side.expiration.drain(..side.expiration_head);
                            side.expiration_head = 0;
                        }
                        side.expiration.extend(entries);
                    }
                }
                target_cap * size_of::<LocatorEntry>()
            }
            ExpirationUpdate::Replace(expiration) => {
                let cap = expiration.capacity() * size_of::<LocatorEntry>();
                side.expiration = expiration;
                side.expiration_head = 0;
                cap
            }
        };
        side.rows = self.rows;
        side.bytes = self.bytes - projected_exp + side.expiration_charge();
    }
}

struct ProbeSpan {
    first: usize,
    positions: std::ops::Range<u16>,
    window: std::ops::Range<usize>,
}

impl ProbeSpan {
    // Each position addresses its own key bucket at the same relative offsets.
    fn matches(&self) -> usize {
        self.window.len() * self.positions.len()
    }

    fn windows(
        &self,
        range: std::ops::Range<usize>,
    ) -> impl Iterator<Item = (usize, std::ops::Range<usize>)> + Clone {
        let start = range.start.saturating_sub(self.first);
        let end = (range.end - self.first).min(self.matches());
        let position = usize::from(self.positions.start);
        let width = self.window.len();
        let positions = if width == 1 {
            start..end
        } else if self.positions.len() == 1 {
            0..1
        } else {
            start / width..end.div_ceil(width)
        };
        positions.map(move |row| {
            let base = row * width;
            let first = self.window.start + start.saturating_sub(base);
            let last = self.window.start + (end - base).min(width);
            (position + row, first..last)
        })
    }
}

#[derive(Default)]
struct ProbeCursors {
    dense: Vec<Option<WindowCursor>>,
    sparse: Option<hashbrown::HashMap<GroupId, Option<WindowCursor>, ahash::RandomState>>,
}

impl ProbeCursors {
    fn window(
        &mut self,
        group: GroupId,
        dense_limit: usize,
        bucket: &Bucket,
        range: (EventTime, EventTime),
    ) -> WindowBounds {
        let cursor = if group.index() < dense_limit {
            if group.index() >= self.dense.len() {
                self.dense.resize(group.index() + 1, None);
            }
            &mut self.dense[group.index()]
        } else {
            self.sparse
                .get_or_insert_with(hashbrown::HashMap::default)
                .entry(group)
                .or_default()
        };
        let found = ordered_window_bounds(bucket.active(), range, *cursor);
        *cursor = Some(WindowCursor::new(range, found));
        found
    }
}

#[derive(Default)]
struct Probe {
    spans: Vec<ProbeSpan>,
    count: usize,
    dimension: Option<RunId>,
}

impl Probe {
    /// A single live right run in group-ID order can serve as a direct lookup
    /// table when every left row lies in the intersection of its time windows.
    fn dense_dimension(right: &Side, incoming: &Incoming, bounds: JoinTimeBounds) -> Option<Self> {
        if right.runs.len() != 1 || right.rows > incoming.len() {
            return None;
        }
        let (&id, live) = right.runs.first_key_value()?;
        let run = &live.run;
        if live.head != 0
            || run
                .groups
                .iter()
                .enumerate()
                .any(|(row, group)| group.index() != row)
            || incoming
                .groups
                .iter()
                .any(|group| group.index() >= run.len())
        {
            return None;
        }
        if !run.covers_left_times(&incoming.times, bounds) {
            return None;
        }
        let count = incoming.len();
        Some(Self {
            spans: vec![ProbeSpan {
                first: 0,
                positions: 0..u16::try_from(count).expect("input fits a Join morsel"),
                window: 0..1,
            }],
            count,
            dimension: Some(id),
        })
    }

    fn dense_matches(
        side: &Side,
        incoming: &Incoming,
        bounds: JoinTimeBounds,
        incoming_is_left: bool,
    ) -> Option<Self> {
        if incoming_is_left && let Some(dense) = Self::dense_dimension(side, incoming, bounds) {
            return Some(dense);
        }
        // Avoid the tree lookup and time proof for sparse or singleton inputs.
        if side.buckets.len() > incoming.len().min(side.rows / 2) {
            return None;
        }
        Self::uniform_fanout(side, incoming, bounds, incoming_is_left)
    }

    // All active buckets have the same non-singleton width and group IDs
    // cover a dense prefix. The newest and oldest retained times bound the
    // intersection of incoming times that match every row of every bucket.
    fn uniform_fanout(
        side: &Side,
        incoming: &Incoming,
        bounds: JoinTimeBounds,
        incoming_is_left: bool,
    ) -> Option<Self> {
        let groups = side.buckets.len();
        let covered = side.covered_incoming_times(bounds, incoming_is_left)?;
        if covered.is_empty() {
            return None;
        }
        let width = side.uniform_bucket_width()?;
        if incoming.times.iter().any(|t| !covered.contains(t))
            || incoming.groups.iter().any(|group| group.index() >= groups)
        {
            return None;
        }
        Some(Self {
            spans: vec![ProbeSpan {
                first: 0,
                positions: 0..u16::try_from(incoming.len()).expect("input fits a Join morsel"),
                window: 0..width,
            }],
            count: incoming.len().checked_mul(width)?,
            dimension: None,
        })
    }

    fn push(&mut self, position: usize, window: std::ops::Range<usize>) -> Result<()> {
        let first = self.count;
        self.count = self
            .count
            .checked_add(window.len())
            .ok_or_else(|| run_error("match count overflowed"))?;
        let position = u16::try_from(position).expect("input position fits a Join morsel");
        // Each position resolves the same relative window in its own key bucket.
        if let Some(span) = self.spans.last_mut()
            && span.positions.end == position
            && span.window == window
        {
            span.positions.end += 1;
        } else {
            self.spans.push(ProbeSpan {
                first,
                positions: position..position + 1,
                window,
            });
        }
        Ok(())
    }

    fn len(&self) -> usize {
        self.count
    }

    fn selected_spans(&self, range: &std::ops::Range<usize>) -> &[ProbeSpan] {
        if range.is_empty() {
            &self.spans[..0]
        } else if *range == (0..self.count) {
            &self.spans
        } else {
            let start = self
                .spans
                .partition_point(|span| span.first + span.matches() <= range.start);
            let end = self.spans.partition_point(|span| span.first < range.end);
            &self.spans[start..end]
        }
    }

    fn contiguous_input(&self, range: &std::ops::Range<usize>) -> Option<std::ops::Range<usize>> {
        let [span] = self.selected_spans(range) else {
            return None;
        };
        (span.window.len() == 1 && span.positions.len() > 1).then(|| {
            let start = usize::from(span.positions.start) + (range.start - span.first);
            start..start + range.len()
        })
    }

    fn windows(
        &self,
        range: std::ops::Range<usize>,
    ) -> impl Iterator<Item = (usize, std::ops::Range<usize>)> + Clone {
        self.selected_spans(&range)
            .iter()
            .flat_map(move |span| span.windows(range.clone()))
    }
}

struct RunPayloads<'a> {
    side: &'a Side,
    by_id: BTreeMap<RunId, &'a RecordBatch>,
    last: Option<(RunId, &'a RecordBatch)>,
}

impl<'a> RunPayloads<'a> {
    fn payload(&mut self, locator: RowLocator) -> PayloadRef<'a> {
        PayloadRef::Record(self.record(locator.run), usize::from(locator.row))
    }

    fn record(&mut self, run: RunId) -> &'a RecordBatch {
        if let Some((id, record)) = self.last
            && id == run
        {
            return record;
        }
        let record = *self.by_id.entry(run).or_insert_with(|| {
            #[cfg(test)]
            RUN_LOOKUPS.with(|count| count.set(count.get() + 1));
            &self.side.runs[&run].run.payload
        });
        self.last = Some((run, record));
        record
    }
}

struct Prepared {
    incoming_is_left: bool,
    incoming: Incoming,
    probe: Probe,
}

#[derive(Clone, Copy)]
pub(super) struct RunOutputContext<'a> {
    schema: &'a SchemaRef,
    projection: Option<&'a [usize]>,
    pub(super) product: Option<HotProjection>,
    pub(super) join_type: StreamJoinType,
    pub(super) pack_terminal_equi: bool,
    pub(super) defer_fanout: bool,
    pub(super) anti_left: Option<AntiInput<'a>>,
    left_width: usize,
    budget: EdgeBudget,
    #[cfg(feature = "benchmark-internals")]
    trace: Option<&'a crate::benchmark_internals::JoinCpuTraceOwner>,
}

impl<'a> RunOutputContext<'a> {
    pub(super) fn new(
        schema: &'a SchemaRef,
        projection: Option<&'a [usize]>,
        left_width: usize,
        budget: EdgeBudget,
    ) -> RunOutputContext<'a> {
        RunOutputContext {
            schema,
            projection,
            product: None,
            join_type: StreamJoinType::Inner,
            pack_terminal_equi: false,
            defer_fanout: false,
            anti_left: None,
            left_width,
            budget,
            #[cfg(feature = "benchmark-internals")]
            trace: None,
        }
    }

    #[cfg(feature = "benchmark-internals")]
    pub(super) fn with_trace(
        mut self,
        trace: &'a crate::benchmark_internals::JoinCpuTraceOwner,
    ) -> Self {
        self.trace = Some(trace);
        self
    }
}

pub(super) struct PreparedRuns {
    incoming_side: JoinSide,
    matched_rows: usize,
    witnesses: Witnesses,
    row_ids: std::ops::Range<u64>,
    output_sequences: std::ops::Range<u64>,
    outputs: Vec<Vec<Batch>>,
    planned: Option<Box<PlannedOutput>>,
    update: Option<SideUpdate>,
    next_run: u64,
}

impl PreparedRuns {
    pub(super) fn with_physical_row_frontier(mut self, next_row_id: u64) -> Result<Self> {
        if next_row_id < self.row_ids.end {
            return Err(run_error(
                "physical row-ID frontier precedes an admitted row",
            ));
        }
        self.row_ids.end = next_row_id;
        Ok(self)
    }

    pub(super) fn drain_outputs(&mut self) -> impl Iterator<Item = Batch> {
        self.outputs
            .iter_mut()
            .flat_map(|batches| batches.drain(..))
    }

    #[cfg(test)]
    pub(super) fn outputs(&self) -> &[Vec<Batch>] {
        &self.outputs
    }

    pub(super) fn matched_rows(&self) -> usize {
        self.matched_rows
    }

    fn install_side_update(
        state: &mut RunState,
        side: usize,
        update: SideUpdate,
        next_run: u64,
    ) -> Result<()> {
        let expected = u64::try_from(update.runs.len())
            .ok()
            .and_then(|count| state.next_run.checked_add(count));
        if update.runs.first().map(|run| run.id.0) != Some(state.next_run)
            || expected != Some(next_run)
        {
            return Err(run_error("prepared run identity is stale"));
        }
        let ids = update.runs.iter().map(|run| run.id).collect::<Vec<_>>();
        let groups = update
            .buckets
            .iter()
            .map(|(group, _)| *group)
            .collect::<Vec<_>>();
        update.install(Arc::make_mut(&mut state.sides[side]));
        state.dirty.runs[side].extend(ids);
        state.dirty.groups[side].extend(groups);
        state.dirty.expiration[side] = true;
        state.next_run = next_run;
        Ok(())
    }

    fn validate_commit_frontiers(&self, state: &RunState, side: usize) -> Result<()> {
        if state.next_output != self.output_sequences.start {
            return Err(run_error("prepared batch output sequence is stale"));
        }
        self.witnesses.validate(state)?;
        if state.sides[side].next_row_id != self.row_ids.start {
            return Err(run_error("prepared batch row-ID frontier is stale"));
        }
        Ok(())
    }

    pub(super) fn commit(self, state: &mut RunState) -> Result<Vec<Vec<Batch>>> {
        if self.planned.is_some() {
            return Err(run_error("cannot commit undelivered Join ranges"));
        }
        if self.outputs.is_empty() && self.row_ids.is_empty() {
            return Ok(self.outputs);
        }
        let side = self.incoming_side.index();
        self.validate_commit_frontiers(state, side)?;
        let Self {
            outputs,
            row_ids,
            output_sequences,
            update,
            next_run,
            witnesses,
            ..
        } = self;
        if let Some(update) = update {
            Self::install_side_update(state, side, update, next_run)?;
        }
        Arc::make_mut(&mut state.sides[side]).next_row_id = row_ids.end;
        state.next_output = output_sequences.end;
        witnesses.commit(state);
        Ok(outputs)
    }
}

type BuiltOutputs = (Vec<Vec<Batch>>, u64, Option<Box<PlannedOutput>>);

struct StreamPreparedState {
    matches: InputMatches,
    prepared: Vec<Prepared>,
    update: Option<SideUpdate>,
    next_run: u64,
    next_row_id: u64,
}

struct PreparedFinalize {
    incoming_side: JoinSide,
    matches: InputMatches,
    next_run: u64,
    next_row_id: u64,
    outputs: Vec<Vec<Batch>>,
    next_output: u64,
    planned: Option<Box<PlannedOutput>>,
    update: Option<SideUpdate>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Eviction {
    pub(super) expired_rows: usize,
    pub(super) retired_runs: usize,
}

struct EvictionPlan {
    cut: usize,
    run_cuts: BTreeMap<RunId, usize>,
    group_cuts: BTreeMap<GroupId, usize>,
    bytes: usize,
}

impl EvictionPlan {
    fn new(side: &Side, cut: usize) -> Result<Self> {
        let mut plan = Self::empty(cut);
        let live_len = side.live_expiration_len();
        let keep = live_len - cut;
        if keep + side.runs.len() + side.buckets.len() < cut {
            // For a large watermark advance, subtract the surviving suffix of
            // the chronological index from each owner's current live count.
            plan.run_cuts = side
                .runs
                .iter()
                .map(|(&id, live)| (id, live.run.len() - live.head))
                .collect();
            plan.group_cuts = side
                .buckets
                .iter()
                .map(|(&group, bucket)| (group, bucket.active().len()))
                .collect();
            for entry in side.expiring_range(cut..live_len) {
                Self::keep_one(plan.run_cuts.get_mut(&entry.locator.run))?;
                Self::keep_one(plan.group_cuts.get_mut(&entry.group))?;
            }
            plan.run_cuts.retain(|_, count| *count != 0);
            plan.group_cuts.retain(|_, count| *count != 0);
        } else {
            plan.count(side.expiring_range(0..cut));
        }
        plan.finish(side, &mut || Ok(()))
    }

    fn keep_one(count: Option<&mut usize>) -> Result<()> {
        let count = count.ok_or_else(|| run_error("expiration references a missing owner"))?;
        *count = count
            .checked_sub(1)
            .ok_or_else(|| run_error("expiration exceeds live rows"))?;
        Ok(())
    }

    fn empty(cut: usize) -> Self {
        Self {
            cut,
            run_cuts: BTreeMap::new(),
            group_cuts: BTreeMap::new(),
            bytes: 0,
        }
    }

    fn count<'a>(&mut self, expired: impl IntoIterator<Item = &'a LocatorEntry>) {
        for entry in expired {
            *self.run_cuts.entry(entry.locator.run).or_default() += 1;
            *self.group_cuts.entry(entry.group).or_default() += 1;
        }
    }

    fn finish(mut self, side: &Side, check: &mut impl FnMut() -> Result<()>) -> Result<Self> {
        let bytes = cut_charges(
            0,
            &self.run_cuts,
            check,
            "eviction byte charge overflowed",
            |id, count| side.evicted_run_charge(*id, count),
        )?;
        let mut bytes = cut_charges(
            bytes,
            &self.group_cuts,
            check,
            "evicted bucket charge overflowed",
            |group, count| side.evicted_bucket_charge(*group, count),
        )?;
        if self.cut == side.rows {
            bytes = bytes
                .checked_add(side.expiration_charge())
                .ok_or_else(|| run_error("evicted expiration charge overflowed"))?;
        }
        self.bytes = bytes;
        Ok(self)
    }
}

fn cut_charges<K>(
    mut bytes: usize,
    cuts: &BTreeMap<K, usize>,
    check: &mut impl FnMut() -> Result<()>,
    overflow: &'static str,
    charge: impl Fn(&K, usize) -> Result<usize>,
) -> Result<usize> {
    for (index, (owner, &count)) in cuts.iter().enumerate() {
        if index.is_multiple_of(MORSEL_ROWS) {
            check()?;
        }
        bytes = bytes
            .checked_add(charge(owner, count)?)
            .ok_or_else(|| run_error(overflow))?;
    }
    Ok(bytes)
}

impl Side {
    fn evicted_run_charge(&self, id: RunId, count: usize) -> Result<usize> {
        let live = self
            .runs
            .get(&id)
            .ok_or_else(|| run_error("eviction references a missing run"))?;
        let new_head = live
            .head
            .checked_add(count)
            .filter(|head| *head <= live.run.len())
            .ok_or_else(|| run_error("eviction run prefix exceeds live rows"))?;
        if new_head == live.run.len() {
            live.run
                .bytes
                .checked_sub(live.released_bytes)
                .ok_or_else(|| run_error("released run charge exceeds its owner"))
        } else {
            live.run
                .charge
                .rows_charge(live.run.order[live.head..new_head].iter().copied())
        }
    }

    fn evicted_bucket_charge(&self, group: GroupId, count: usize) -> Result<usize> {
        let bucket = self
            .buckets
            .get(&group)
            .ok_or_else(|| run_error("eviction references a missing key"))?;
        match count.cmp(&bucket.active().len()) {
            std::cmp::Ordering::Greater => {
                Err(run_error("eviction key prefix exceeds live locators"))
            }
            std::cmp::Ordering::Equal => Ok(bucket.charge()),
            std::cmp::Ordering::Less => Ok(0),
        }
    }
}

#[derive(Default)]
struct DirtyLineage {
    runs: [BTreeSet<RunId>; 2],
    groups: [BTreeSet<GroupId>; 2],
    expiration: [bool; 2],
}

/// Live run state for both Join sides.
pub(super) struct RunState {
    name: String,
    limits: JoinStateLimits,
    bounds: JoinTimeBounds,
    sides: [Arc<Side>; 2],
    next_run: u64,
    next_output: u64,
    match_limit_failures: u64,
    dirty: DirtyLineage,
    finite_parallel_workers: usize,
}

pub(super) struct DenseDimensionRun<'a> {
    pub(super) id: RunId,
    pub(super) payload: &'a RecordBatch,
    pub(super) min_covered: i64,
    pub(super) max_covered: i64,
}

fn is_dense_dimension_live_run(live: &LiveRun) -> bool {
    let run = &live.run;
    live.head == 0
        && (1..=4096).contains(&run.len())
        && run
            .groups
            .iter()
            .enumerate()
            .all(|(row, group)| group.index() == row)
}

impl RunState {
    pub(super) fn dense_dimension_right_run(&self) -> Option<DenseDimensionRun<'_>> {
        let right = &self.sides[JoinSide::Right.index()];
        if right.runs.len() != 1 {
            return None;
        }
        let (&id, live) = right.runs.first_key_value()?;
        if !is_dense_dimension_live_run(live) {
            return None;
        }
        let run = &live.run;
        let (&first, &last) = (run.order.first()?, run.order.last()?);
        let earliest = EventTime::from_micros(run.times[first]);
        let latest = EventTime::from_micros(run.times[last]);
        let start = super::native_lookup::time_range(self.bounds, false, latest).0;
        let end = super::native_lookup::time_range(self.bounds, false, earliest).1;
        Some(DenseDimensionRun {
            id,
            payload: &run.payload,
            min_covered: start.as_micros(),
            max_covered: end.as_micros(),
        })
    }

    pub(super) fn advance_transient_left(
        &mut self,
        rows: usize,
        emitted_batches: usize,
    ) -> Result<()> {
        let rows_u64 = u64::try_from(rows).map_err(|_| run_error("left row count overflowed"))?;
        let next_row_id = self.sides[JoinSide::Left.index()]
            .next_row_id
            .checked_add(rows_u64)
            .ok_or_else(|| run_error("left row-ID frontier overflowed"))?;
        let next_output = next_output_sequence(self.next_output, emitted_batches)?;
        Arc::make_mut(&mut self.sides[JoinSide::Left.index()]).next_row_id = next_row_id;
        self.next_output = next_output;
        Ok(())
    }

    pub(super) fn new(
        name: impl Into<String>,
        limits: JoinStateLimits,
        bounds: JoinTimeBounds,
    ) -> Result<Self> {
        let name = name.into();
        if name.is_empty() {
            return Err(run_error("Join run operator name is empty"));
        }
        Ok(Self {
            name,
            limits,
            bounds,
            sides: [Arc::new(Side::empty()), Arc::new(Side::empty())],
            next_run: 0,
            next_output: 0,
            match_limit_failures: 0,
            dirty: DirtyLineage::default(),
            finite_parallel_workers: 1,
        })
    }

    pub(super) fn set_finite_parallel_workers(&mut self, workers: usize) {
        self.finite_parallel_workers = workers.clamp(1, 8);
    }

    pub(super) fn rows(&self, side: JoinSide) -> usize {
        self.sides[side.index()].rows
    }

    pub(super) fn expiring_rows(
        &self,
        side: JoinSide,
        extension_micros: u64,
        opposite_watermark: EventTime,
    ) -> usize {
        self.sides[side.index()].live_expiration_partition_point(|entry| {
            i128::from(entry.time.as_micros()) + i128::from(extension_micros)
                < i128::from(opposite_watermark.as_micros())
        })
    }

    #[cfg(test)]
    pub(super) fn bucket_lookup_is_dense_for_test(&self, side: JoinSide, visits: usize) -> bool {
        BucketLookup::new(&self.sides[side.index()].buckets, visits).is_dense()
    }

    pub(super) fn bytes(&self, side: JoinSide) -> usize {
        self.sides[side.index()].bytes
    }

    pub(super) fn finish_native_capture(&mut self) {
        self.dirty = DirtyLineage::default();
    }

    #[cfg(test)]
    pub(super) fn retained(&self, side: JoinSide) -> Vec<(EventTime, u64, PayloadRef<'_>)> {
        self.sides[side.index()]
            .runs
            .values()
            .flat_map(|live| {
                live.run.order[live.head..].iter().map(|&row| {
                    (
                        EventTime::from_micros(live.run.times[row]),
                        live.run.row_ids[row],
                        PayloadRef::Record(&live.run.payload, row),
                    )
                })
            })
            .collect()
    }

    #[cfg(test)]
    pub(super) fn locators(&self, side: JoinSide) -> Vec<(usize, i64, u64, u64, u32)> {
        self.sides[side.index()]
            .buckets
            .iter()
            .flat_map(|(group, bucket)| {
                bucket.active().iter().map(|entry| {
                    (
                        group.index(),
                        entry.time.as_micros(),
                        entry.row_id,
                        entry.locator.run.0,
                        u32::from(entry.locator.row),
                    )
                })
            })
            .collect()
    }

    pub(super) fn restore_counters(
        &mut self,
        next_row_ids: [u64; 2],
        next_output: u64,
        match_limit_failures: u64,
    ) {
        Arc::make_mut(&mut self.sides[0]).next_row_id = next_row_ids[0];
        Arc::make_mut(&mut self.sides[1]).next_row_id = next_row_ids[1];
        self.next_output = next_output;
        self.match_limit_failures = match_limit_failures;
    }

    pub(super) fn next_row_id(&self, side: JoinSide) -> u64 {
        self.sides[side.index()].next_row_id
    }

    pub(super) fn next_output_sequence(&self) -> u64 {
        self.next_output
    }

    pub(super) fn match_limit_failures(&self) -> u64 {
        self.match_limit_failures
    }

    pub(super) fn evict(
        &mut self,
        side: JoinSide,
        extension_micros: u64,
        opposite_watermark: EventTime,
    ) -> Result<Eviction> {
        let cut = self.expiring_rows(side, extension_micros, opposite_watermark);
        let state = &self.sides[side.index()];
        let plan = EvictionPlan::new(state, cut)?;
        Ok(self.apply_eviction(side, plan))
    }

    pub(super) fn evict_end(&mut self, side: JoinSide) -> Result<Eviction> {
        let state = &self.sides[side.index()];
        let cut = state.live_expiration_len();
        let plan = EvictionPlan::new(state, cut)?;
        Ok(self.apply_eviction(side, plan))
    }

    fn apply_run_evictions(side: &mut Side, run_cuts: BTreeMap<RunId, usize>) -> usize {
        let mut retired = 0;
        for (id, cut) in run_cuts {
            let live = side.runs.get_mut(&id).expect("planned live run");
            let new_head = live.head + cut;
            if new_head == live.run.len() {
                side.runs.remove(&id);
                retired += 1;
            } else {
                let released = live
                    .run
                    .charge
                    .rows_charge(live.run.order[live.head..new_head].iter().copied())
                    .expect("planned run charge");
                live.head = new_head;
                live.released_bytes += released;
            }
        }
        retired
    }

    fn apply_bucket_evictions(side: &mut Side, group_cuts: BTreeMap<GroupId, usize>) {
        for (group, cut) in group_cuts {
            let bucket = side.buckets.get_mut(&group).expect("planned key bucket");
            bucket.head += cut;
            if bucket.head == bucket.entries.len() {
                side.buckets.remove(&group);
            } else {
                side.bytes -= compact_locator_prefix(
                    &mut bucket.entries,
                    &mut bucket.head,
                    #[cfg(test)]
                    false,
                );
            }
        }
    }

    fn apply_eviction(&mut self, side: JoinSide, plan: EvictionPlan) -> Eviction {
        let cut = plan.cut;
        let affected = plan.run_cuts.keys().copied().collect::<Vec<_>>();
        let groups = plan.group_cuts.keys().copied().collect::<Vec<_>>();
        let index = side.index();
        let side = Arc::make_mut(&mut self.sides[index]);
        let retired_runs = Self::apply_run_evictions(side, plan.run_cuts);
        Self::apply_bucket_evictions(side, plan.group_cuts);
        side.expiration_head += cut;
        side.rows -= cut;
        side.bytes -= plan.bytes;
        if side.rows == 0 {
            side.runs.clear();
            side.buckets.clear();
            side.expiration = VecDeque::new();
            side.expiration_head = 0;
            side.bytes = 0;
        } else if cut > 0 {
            side.reclaim_expiration();
        }
        if cut > 0 {
            self.dirty.runs[index].extend(affected);
            self.dirty.groups[index].extend(groups);
            self.dirty.expiration[index] = true;
        }
        Eviction {
            expired_rows: cut,
            retired_runs,
        }
    }

    #[cfg(test)]
    pub(super) fn apply(
        &mut self,
        incoming_side: JoinSide,
        incoming: Incoming,
        schema: &SchemaRef,
        projection: Option<&[usize]>,
        left_width: usize,
        budget: EdgeBudget,
    ) -> Result<Vec<Batch>> {
        self.apply_checked(
            incoming_side,
            incoming,
            RunOutputContext::new(schema, projection, left_width, budget),
            &mut || Ok(()),
        )
    }

    #[cfg(test)]
    pub(super) fn apply_checked(
        &mut self,
        incoming_side: JoinSide,
        incoming: Incoming,
        output: RunOutputContext<'_>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<Batch>> {
        let prepared = self.prepare_batch_sync(incoming_side, vec![incoming], output, check)?;
        let mut outputs = prepared.commit(self)?;
        Ok(outputs.remove(0))
    }

    pub(super) async fn prepare_batch(
        &mut self,
        incoming_side: JoinSide,
        incoming: Vec<Incoming>,
        output: RunOutputContext<'_>,
        context: &crate::StreamOperatorContext<'_>,
    ) -> Result<PreparedRuns> {
        if !can_prepare_async(context, output.product) {
            return self.prepare_batch_sync(incoming_side, incoming, output, &mut || {
                context.check_cancelled()
            });
        }
        self.prepare_batch_stream_async(incoming_side, incoming, output, context)
            .await
    }

    async fn prepare_stream_state_async(
        &mut self,
        incoming_side: JoinSide,
        incoming: Vec<Incoming>,
        output: &RunOutputContext<'_>,
        context: &crate::StreamOperatorContext<'_>,
    ) -> Result<StreamPreparedState> {
        context.check_cancelled()?;
        let mut matches = self.init_input_matches(output)?;
        let (prepared, runs, next_run, next_row_id) = self
            .prepare_morsels_async(incoming_side, incoming, output, context, &mut matches)
            .await?;
        let update = self
            .prepare_side_update_async(incoming_side, runs, output, context)
            .await?;
        Ok(StreamPreparedState {
            matches,
            prepared,
            update,
            next_run,
            next_row_id,
        })
    }

    async fn prepare_batch_stream_async(
        &mut self,
        incoming_side: JoinSide,
        incoming: Vec<Incoming>,
        output: RunOutputContext<'_>,
        context: &crate::StreamOperatorContext<'_>,
    ) -> Result<PreparedRuns> {
        let state = self
            .prepare_stream_state_async(incoming_side, incoming, &output, context)
            .await?;
        let (outputs, next_output, planned) = self
            .build_or_plan_outputs_async(
                state.prepared,
                incoming_side,
                state.update.is_none(),
                &output,
                state.matches.count,
                context,
            )
            .await?;
        self.finalize_prepared_runs(
            PreparedFinalize {
                incoming_side,
                matches: state.matches,
                next_run: state.next_run,
                next_row_id: state.next_row_id,
                outputs,
                next_output,
                planned,
                update: state.update,
            },
            &output,
            &mut || context.check_cancelled(),
        )
    }

    fn prepare_morsels_sync(
        &mut self,
        incoming_side: JoinSide,
        incoming: Vec<Incoming>,
        output: &RunOutputContext<'_>,
        check: &mut dyn FnMut() -> Result<()>,
        matches: &mut InputMatches,
    ) -> Result<finite_parallel::PreparedMorsels> {
        if self.can_parallel_prepare_inner(&incoming, output.join_type) {
            finite_parallel::prepare_inner_parallel(self, incoming_side, incoming, matches)
        } else {
            self.prepare_morsels_serial(incoming_side, incoming, output, check, matches)
        }
    }

    pub(super) fn prepare_batch_sync(
        &mut self,
        incoming_side: JoinSide,
        incoming: Vec<Incoming>,
        output: RunOutputContext<'_>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<PreparedRuns> {
        check()?;
        let mut matches = self.init_input_matches(&output)?;
        let (prepared, runs, next_run, next_row_id) =
            self.prepare_morsels_sync(incoming_side, incoming, &output, check, &mut matches)?;
        let update = self.prepare_side_update_sync(incoming_side, runs, &output)?;
        let (outputs, next_output, planned) = self.build_or_plan_outputs_sync(
            prepared,
            incoming_side,
            update.is_none(),
            &output,
            matches.count,
            check,
        )?;
        self.finalize_prepared_runs(
            PreparedFinalize {
                incoming_side,
                matches,
                next_run,
                next_row_id,
                outputs,
                next_output,
                planned,
                update,
            },
            &output,
            check,
        )
    }

    fn init_input_matches(&mut self, output: &RunOutputContext<'_>) -> Result<InputMatches> {
        let mut matches = InputMatches::default();
        if let Some(input) = output.anti_left {
            matches.count = input.null_ids.len();
            self.check_match_limit(matches.count)?;
        }
        Ok(matches)
    }

    async fn prepare_morsels_stream_parallel(
        &mut self,
        incoming_side: JoinSide,
        incoming: Vec<Incoming>,
        join_type: StreamJoinType,
        lanes: usize,
        context: &crate::StreamOperatorContext<'_>,
        matches: &mut InputMatches,
    ) -> Result<finite_parallel::PreparedMorsels> {
        match join_type {
            StreamJoinType::Inner => {
                stream_parallel::prepare_inner_stream_parallel(
                    self,
                    incoming_side,
                    incoming,
                    matches,
                    lanes,
                    context,
                )
                .await
            }
            StreamJoinType::LeftSemi => {
                stream_parallel::prepare_left_semi_stream_parallel(
                    self, incoming, matches, lanes, context,
                )
                .await
            }
            StreamJoinType::LeftAnti => {
                stream_parallel::prepare_left_anti_stream_parallel(
                    self, incoming, matches, lanes, context,
                )
                .await
            }
        }
    }

    async fn prepare_morsels_async(
        &mut self,
        incoming_side: JoinSide,
        incoming: Vec<Incoming>,
        output: &RunOutputContext<'_>,
        context: &crate::StreamOperatorContext<'_>,
        matches: &mut InputMatches,
    ) -> Result<finite_parallel::PreparedMorsels> {
        let can_stream_parallel = output.join_type == StreamJoinType::Inner
            || (incoming_side == JoinSide::Left
                && matches!(
                    output.join_type,
                    StreamJoinType::LeftSemi | StreamJoinType::LeftAnti
                ));
        let lanes = if can_stream_parallel {
            stream_parallel::probe_lanes(context, &incoming)
        } else {
            1
        };
        if lanes >= 2 {
            return self
                .prepare_morsels_stream_parallel(
                    incoming_side,
                    incoming,
                    output.join_type,
                    lanes,
                    context,
                    matches,
                )
                .await;
        }
        if self.can_parallel_prepare_inner(&incoming, output.join_type) {
            return finite_parallel::prepare_inner_parallel(self, incoming_side, incoming, matches);
        }
        self.prepare_morsels_serial(
            incoming_side,
            incoming,
            output,
            &mut || context.check_cancelled(),
            matches,
        )
    }

    async fn prepare_side_update_async(
        &self,
        incoming_side: JoinSide,
        runs: Vec<Arc<Run>>,
        #[cfg_attr(not(feature = "benchmark-internals"), allow(unused_variables))]
        output: &RunOutputContext<'_>,
        context: &crate::StreamOperatorContext<'_>,
    ) -> Result<Option<SideUpdate>> {
        if runs.is_empty() {
            return Ok(None);
        }
        #[cfg(feature = "benchmark-internals")]
        let _merge_span = output.trace.map(|trace| {
            trace.stage(
                &self.name,
                "run_merge",
                runs.iter().map(|run| run.len()).sum(),
            )
        });
        let update = SideUpdate::prepare_async(
            &self.sides[incoming_side.index()],
            runs,
            self.limits,
            self.finite_parallel_workers,
            context,
        )
        .await?;
        Ok(Some(update))
    }

    fn prepare_side_update_sync(
        &self,
        incoming_side: JoinSide,
        runs: Vec<Arc<Run>>,
        #[cfg_attr(not(feature = "benchmark-internals"), allow(unused_variables))]
        output: &RunOutputContext<'_>,
    ) -> Result<Option<SideUpdate>> {
        if runs.is_empty() {
            return Ok(None);
        }
        #[cfg(feature = "benchmark-internals")]
        let _merge_span = output.trace.map(|trace| {
            trace.stage(
                &self.name,
                "run_merge",
                runs.iter().map(|run| run.len()).sum(),
            )
        });
        let update = SideUpdate::prepare(
            &self.sides[incoming_side.index()],
            runs,
            self.limits,
            self.finite_parallel_workers,
        )?;
        Ok(Some(update))
    }

    async fn build_or_plan_outputs_async(
        &self,
        prepared: Vec<Prepared>,
        incoming_side: JoinSide,
        no_update: bool,
        output: &RunOutputContext<'_>,
        matched_rows: usize,
        context: &crate::StreamOperatorContext<'_>,
    ) -> Result<BuiltOutputs> {
        let pack = can_pack_hot_outputs(&prepared, incoming_side, no_update, output, matched_rows);
        if !pack
            && output.can_defer_fanout(matched_rows)
            && let Some(mut plan) =
                PlannedOutput::prepare(&prepared, self, output, &mut || context.check_cancelled())?
        {
            plan.pieces = Arc::from(prepared);
            return Ok((Vec::new(), plan.next_output, Some(plan)));
        }
        let (outputs, next) = self
            .materialize_outputs_async(prepared, output, pack, context)
            .await?;
        Ok((outputs, next, None))
    }

    fn build_or_plan_outputs_sync(
        &self,
        prepared: Vec<Prepared>,
        incoming_side: JoinSide,
        no_update: bool,
        output: &RunOutputContext<'_>,
        matched_rows: usize,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<BuiltOutputs> {
        let pack = can_pack_hot_outputs(&prepared, incoming_side, no_update, output, matched_rows);
        if !pack
            && output.can_defer_fanout(matched_rows)
            && let Some(mut plan) = PlannedOutput::prepare(&prepared, self, output, check)?
        {
            plan.pieces = Arc::from(prepared);
            return Ok((Vec::new(), plan.next_output, Some(plan)));
        }
        let (outputs, next) = self.materialize_outputs(prepared, output, pack, check)?;
        Ok((outputs, next, None))
    }

    fn finalize_prepared_runs(
        &self,
        mut data: PreparedFinalize,
        output: &RunOutputContext<'_>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<PreparedRuns> {
        if let Some(input) = output.anti_left {
            let batches = input.materialize(self, &data.matches.absent_ids, output, check)?;
            if !batches.is_empty() {
                data.next_output = next_output_sequence(data.next_output, batches.len())?;
                data.outputs.push(batches);
            }
        }
        check()?;
        data.matches.witnesses.seal(self);
        Ok(PreparedRuns {
            incoming_side: data.incoming_side,
            matched_rows: data.matches.count,
            witnesses: data.matches.witnesses,
            row_ids: self.next_row_id(data.incoming_side)..data.next_row_id,
            output_sequences: self.next_output..data.next_output,
            outputs: data.outputs,
            planned: data.planned,
            update: data.update,
            next_run: data.next_run,
        })
    }

    fn can_parallel_prepare_inner(&self, incoming: &[Incoming], join_type: StreamJoinType) -> bool {
        if self.finite_parallel_workers < 2
            || join_type != StreamJoinType::Inner
            || incoming.len() < 2
        {
            return false;
        }
        let rows: usize = incoming.iter().map(Incoming::len).sum();
        rows >= finite_parallel::MIN_PARALLEL_ROWS
    }

    #[inline]
    fn prepare_morsels_serial(
        &mut self,
        incoming_side: JoinSide,
        incoming: Vec<Incoming>,
        output: &RunOutputContext<'_>,
        check: &mut dyn FnMut() -> Result<()>,
        matches: &mut InputMatches,
    ) -> Result<finite_parallel::PreparedMorsels> {
        let mut next_run = self.next_run;
        let mut next_row_id = self.next_row_id(incoming_side);
        let mut prepared = Vec::with_capacity(incoming.len());
        let mut runs = Vec::new();
        for morsel in incoming {
            next_row_id = morsel.next_row_id;
            let (next, run) = self.prepare(
                incoming_side,
                morsel,
                RunId(next_run),
                output,
                check,
                matches,
            )?;
            if let Some(run) = run {
                next_run = next_run
                    .checked_add(1)
                    .ok_or_else(|| run_error("run-ID frontier overflowed"))?;
                runs.push(run);
            }
            prepared.push(next);
        }
        Ok((prepared, runs, next_run, next_row_id))
    }

    fn can_parallel_materialize(&self, prepared: &[Prepared]) -> bool {
        if self.finite_parallel_workers < 2 || prepared.len() < 2 {
            return false;
        }
        let total_matched: usize = prepared.iter().map(|p| p.probe.len()).sum();
        total_matched >= finite_parallel::MIN_PARALLEL_ROWS
    }

    async fn materialize_outputs_async(
        &self,
        prepared: Vec<Prepared>,
        output: &RunOutputContext<'_>,
        pack: bool,
        context: &crate::StreamOperatorContext<'_>,
    ) -> Result<(Vec<Vec<Batch>>, u64)> {
        let stream_lanes = stream_parallel::materialize_lanes(context, &prepared, output);
        if stream_lanes >= 2 {
            return stream_parallel::materialize_outputs_stream_parallel(
                self,
                prepared,
                output,
                pack,
                stream_lanes,
                context,
            )
            .await;
        }
        self.materialize_outputs(prepared, output, pack, &mut || context.check_cancelled())
    }

    fn materialize_outputs(
        &self,
        prepared: Vec<Prepared>,
        output: &RunOutputContext<'_>,
        pack: bool,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<(Vec<Vec<Batch>>, u64)> {
        if self.can_parallel_materialize(&prepared) {
            return finite_parallel::materialize_outputs_parallel(
                self, &prepared, output, pack, check,
            );
        }
        let mut sequence = (!pack).then_some(self.next_output);
        let mut metadata = None;
        let mut outputs = Vec::with_capacity(prepared.len());
        for prepared in prepared {
            let batches = {
                #[cfg(feature = "benchmark-internals")]
                let _span = output
                    .trace
                    .map(|trace| trace.stage(&self.name, "run_materialize", prepared.probe.len()));
                prepared.materialize(self, output, sequence, &mut metadata, check)?
            };
            sequence = sequence
                .map(|start| next_output_sequence(start, batches.len()))
                .transpose()?;
            outputs.push(batches);
        }
        if let Some(sequence) = sequence {
            return Ok((outputs, sequence));
        }
        let envelopes = pack_output_envelopes(
            outputs.into_iter().flatten(),
            metadata.as_ref().expect("dense matches produced output"),
            self.next_output,
            output.budget,
            check,
        )?;
        let next_output = next_output_sequence(self.next_output, envelopes.len())?;
        Ok((vec![envelopes], next_output))
    }

    fn prepare(
        &mut self,
        incoming_side: JoinSide,
        mut incoming: Incoming,
        id: RunId,
        output: &RunOutputContext<'_>,
        check: &mut dyn FnMut() -> Result<()>,
        matches: &mut InputMatches,
    ) -> Result<(Prepared, Option<Arc<Run>>)> {
        check()?;
        if incoming.next_row_id < self.next_row_id(incoming_side) {
            return Err(run_error("Join run row-ID frontier regressed"));
        }
        #[cfg(feature = "benchmark-internals")]
        let probe_span = output
            .trace
            .map(|trace| trace.stage(&self.name, "run_probe", incoming.len()));
        let probe = match output.join_type {
            StreamJoinType::Inner => {
                self.probe::<false>(incoming_side, &incoming, check, matches)?
            }
            StreamJoinType::LeftSemi => {
                self.probe::<true>(incoming_side, &incoming, check, matches)?
            }
            StreamJoinType::LeftAnti => {
                self.probe_anti(incoming_side, &mut incoming, matches, check)?;
                Probe::default()
            }
        };
        if output.join_type == StreamJoinType::LeftSemi && incoming_side == JoinSide::Left {
            witnesses::retain_unwitnessed(&mut incoming, &probe);
        }
        #[cfg(feature = "benchmark-internals")]
        drop(probe_span);
        #[cfg(feature = "benchmark-internals")]
        let build_span = output
            .trace
            .map(|trace| trace.stage(&self.name, "run_build", incoming.len()));
        let run = Run::new(id, &incoming)?;
        #[cfg(feature = "benchmark-internals")]
        drop(build_span);
        Ok((
            Prepared {
                incoming_is_left: incoming_side == JoinSide::Left,
                incoming,
                probe,
            },
            run,
        ))
    }

    fn probe<const EXISTENCE: bool>(
        &mut self,
        incoming_side: JoinSide,
        incoming: &Incoming,
        check: &mut dyn FnMut() -> Result<()>,
        matches: &mut InputMatches,
    ) -> Result<Probe> {
        check()?;
        let opposite_index = opposite(incoming_side).index();
        let opposite = &self.sides[opposite_index];
        let mut probe = Probe::default();
        if opposite.buckets.is_empty() {
            return self.check_match_limit(matches.count).map(|()| probe);
        }
        if !EXISTENCE
            && let Some(probe) = Probe::dense_matches(
                opposite,
                incoming,
                self.bounds,
                incoming_side == JoinSide::Left,
            )
        {
            return self.finish_probe(matches, probe);
        }
        let buckets = BucketLookup::new(&opposite.buckets, incoming.len());
        let mut cursors = ProbeCursors::default();
        let room = usize::try_from(self.limits.max_matches_per_input_batch())
            .unwrap_or(usize::MAX)
            .saturating_sub(matches.count);
        for row in 0..incoming.len() {
            let group = incoming.groups[row];
            let range = super::native_lookup::time_range(
                self.bounds,
                incoming_side == JoinSide::Left,
                incoming.times[row],
            );
            let Some(bucket) = buckets.get(group) else {
                continue;
            };
            if !EXISTENCE && let [match_row] = bucket.active() {
                if (range.0..=range.1).contains(&match_row.time) {
                    probe.push(row, 0..1)?;
                }
                continue;
            }
            let found = cursors.window(group, incoming.len(), bucket, range);
            if matches.record_window::<EXISTENCE>(
                &mut probe,
                (incoming_side, row),
                (group, bucket),
                found,
                room,
                check,
            )? {
                break;
            }
        }
        self.finish_probe(matches, probe)
    }

    fn finish_probe(&mut self, matches: &mut InputMatches, probe: Probe) -> Result<Probe> {
        matches.count = matches
            .count
            .checked_add(probe.count)
            .ok_or_else(|| run_error("input batch match count overflowed"))?;
        self.check_match_limit(matches.count).map(|()| probe)
    }

    fn check_match_limit(&mut self, count: usize) -> Result<()> {
        super::enforce_match_limit(
            count,
            &mut self.match_limit_failures,
            self.limits.max_matches_per_input_batch(),
            &self.name,
        )
    }
}

#[path = "run_anti.rs"]
mod anti;
pub(super) use anti::AntiInput;
#[cfg(test)]
pub(super) use anti::CLOSED_READS;

#[path = "run_witnesses.rs"]
mod witnesses;
use witnesses::{InputMatches, Witnesses};

fn next_output_sequence(start: u64, count: usize) -> Result<u64> {
    let count = u64::try_from(count).map_err(|_| run_error("output sequence overflowed"))?;
    start
        .checked_add(count)
        .ok_or_else(|| run_error("output sequence overflowed"))
}

fn is_dense_equi_pack(prepared: &[Prepared], incoming_side: JoinSide, transient: bool) -> bool {
    incoming_side == JoinSide::Left
        && transient
        && prepared.iter().all(|piece| {
            piece.probe.len() == piece.incoming.len()
                && piece.probe.spans.iter().all(|span| span.window.len() == 1)
        })
}

fn can_pack_hot_outputs(
    prepared: &[Prepared],
    incoming_side: JoinSide,
    transient: bool,
    output: &RunOutputContext<'_>,
    matched_rows: usize,
) -> bool {
    if !output.pack_terminal_equi || prepared.len() <= 1 || matched_rows == 0 {
        return false;
    }
    if output.product.is_some_and(|p| p.right_sequence.is_some()) {
        return true;
    }
    is_dense_equi_pack(prepared, incoming_side, transient)
}

#[derive(Default)]
struct OutputEnvelope {
    records: Vec<RecordBatch>,
    rows: usize,
    bytes: usize,
}

impl OutputEnvelope {
    fn fits(&self, rows: usize, bytes: usize, budget: EdgeBudget) -> bool {
        rows <= budget.max_rows - self.rows && bytes <= budget.max_bytes - self.bytes
    }

    fn flush(
        &mut self,
        template: &BatchMetadata,
        first_sequence: u64,
        envelopes: &mut Vec<Batch>,
    ) -> Result<()> {
        if self.records.is_empty() {
            return Ok(());
        }
        let sequence = next_output_sequence(first_sequence, envelopes.len())?;
        let envelope = std::mem::take(self);
        envelopes.push(Batch::table(
            envelope.records,
            template.with_sequence(sequence),
        )?);
        Ok(())
    }
}

// The pieces already fit the edge individually. Keep their immutable Arrow
// records and apply the same visible row and byte charges to each envelope.
fn pack_output_envelopes(
    pieces: impl Iterator<Item = Batch>,
    template: &BatchMetadata,
    first_sequence: u64,
    budget: EdgeBudget,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<Batch>> {
    let mut envelopes = Vec::new();
    let mut current = OutputEnvelope::default();
    for piece in pieces {
        check()?;
        let rows = piece.num_rows();
        let bytes = piece.estimated_bytes()?;
        if !current.fits(rows, bytes, budget) {
            current.flush(template, first_sequence, &mut envelopes)?;
        }
        current
            .records
            .extend_from_slice(piece.table_payload()?.batches());
        current.rows += rows;
        current.bytes += bytes;
    }
    current.flush(template, first_sequence, &mut envelopes)?;
    Ok(envelopes)
}

fn chunk_output_metadata(
    template: &BatchMetadata,
    first_sequence: Option<u64>,
    index: usize,
) -> Result<BatchMetadata> {
    match first_sequence {
        Some(start) => next_output_sequence(start, index).map(|seq| template.with_sequence(seq)),
        None => Ok(template.clone()),
    }
}

impl Prepared {
    fn materialize(
        &self,
        state: &RunState,
        output: &RunOutputContext<'_>,
        first_sequence: Option<u64>,
        metadata: &mut Option<BatchMetadata>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<Batch>> {
        let opposite = if self.incoming_is_left {
            JoinSide::Right
        } else {
            JoinSide::Left
        };
        self.materialize_with_side(
            &state.sides[opposite.index()],
            &state.name,
            output,
            first_sequence,
            metadata,
            check,
        )
    }

    fn ensure_output_metadata<'a>(
        metadata: &'a mut Option<BatchMetadata>,
        name: &str,
        first_sequence: Option<u64>,
    ) -> Result<&'a BatchMetadata> {
        if let Some(template) = metadata {
            return Ok(template);
        }
        Ok(metadata.insert(BatchMetadata::new(
            name,
            first_sequence.unwrap_or_default(),
            BTreeMap::new(),
        )?))
    }

    fn materialize_with_side(
        &self,
        opposite: &Side,
        name: &str,
        output: &RunOutputContext<'_>,
        first_sequence: Option<u64>,
        metadata: &mut Option<BatchMetadata>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<Batch>> {
        check()?;
        if self.probe.len() == 0 {
            return Ok(Vec::new());
        }
        let mut payloads = RunPayloads {
            side: opposite,
            by_id: BTreeMap::new(),
            last: None,
        };
        let (ranges, _) = self.ranges(output, &mut payloads, check)?;
        // Check planned ranges here; byte-budget splits are counted after materialization.
        first_sequence
            .map(|start| next_output_sequence(start, ranges.len()))
            .transpose()?;
        let template = Self::ensure_output_metadata(metadata, name, first_sequence)?;
        self.materialize_ranges(
            template,
            output,
            &mut payloads,
            &ranges,
            first_sequence,
            check,
        )
    }

    fn materialize_ranges(
        &self,
        metadata: &BatchMetadata,
        output: &RunOutputContext<'_>,
        payloads: &mut RunPayloads<'_>,
        ranges: &ChunkRanges,
        first_sequence: Option<u64>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<Batch>> {
        let mut batches = Vec::with_capacity(ranges.len());
        for range in ranges.iter() {
            check()?;
            self.materialize_range(
                metadata,
                output,
                payloads,
                range,
                first_sequence,
                &mut batches,
            )?;
        }
        Ok(batches)
    }

    fn ranges(
        &self,
        output: &RunOutputContext<'_>,
        payloads: &mut RunPayloads<'_>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<(ChunkRanges, bool)> {
        let schema = output.schema;
        let budget = output.budget;
        // Final Arrow measurement includes validity buffers for nullable product columns.
        if let Some(row_bytes) = fixed_output_row_bytes(schema, output.product.is_some()) {
            let per_chunk = budget
                .max_bytes
                .checked_div(row_bytes)
                .unwrap_or(budget.max_rows)
                .min(budget.max_rows)
                .min(OUTPUT_CHUNK_ROWS);
            if per_chunk == 0 {
                return Err(
                    OutputChunkErrors::STREAM_JOIN.over_budget_row(row_bytes, budget.max_bytes)
                );
            }
            return Ok((
                ChunkRanges::Fixed {
                    total: self.probe.len(),
                    stride: per_chunk,
                },
                true,
            ));
        }
        let terminal = schema.fields().iter().try_fold(0usize, |total, field| {
            total.checked_add(crate::operator::row_cost::terminal_offset_width(
                field.data_type(),
            ))
        });
        let terminal = terminal.ok_or_else(|| run_error("output terminal charge overflowed"))?;
        let mut ranges = Vec::new();
        let mut fits = true;
        let mut start = 0usize;
        let mut bytes = terminal;
        let side = payloads.side;
        let pairs = self
            .probe
            .windows(0..self.probe.len())
            .flat_map(|(position, window)| {
                let entries = &side.buckets[&self.incoming.groups[position]].active()[window];
                entries.iter().map(move |entry| (position, entry.locator))
            });
        for (index, (position, locator)) in pairs.enumerate() {
            if index % MORSEL_ROWS == 0 {
                check()?;
            }
            let row = self.pair_charge(position, payloads.payload(locator), output)?;
            let rows = index - start;
            let full = rows == budget.max_rows.min(OUTPUT_CHUNK_ROWS)
                || bytes
                    .checked_add(row)
                    .is_none_or(|candidate| candidate > budget.max_bytes);
            if rows != 0 && full {
                ranges.push(start..index);
                start = index;
                bytes = terminal;
            }
            bytes = bytes
                .checked_add(row)
                .ok_or_else(|| run_error("output chunk charge overflowed"))?;
            fits &= bytes <= budget.max_bytes && i32::try_from(bytes).is_ok();
        }
        if start < self.probe.len() {
            ranges.push(start..self.probe.len());
        }
        Ok((ChunkRanges::Variable(ranges), fits))
    }

    fn pair_charge(
        &self,
        position: usize,
        retained: PayloadRef<'_>,
        output: &RunOutputContext<'_>,
    ) -> Result<usize> {
        let schema = output.schema;
        let projection = output.projection;
        let left_width = output.left_width;
        let incoming = self.incoming.payload_at(position);
        let (left, right) = if self.incoming_is_left {
            (incoming, retained)
        } else {
            (retained, incoming)
        };
        schema
            .fields()
            .iter()
            .enumerate()
            .try_fold(0usize, |total, (ordinal, _field)| {
                let logical = projection.map_or(ordinal, |columns| columns[ordinal]);
                let (payload, column) = if logical < left_width {
                    (left, logical)
                } else {
                    (right, logical - left_width)
                };
                let bytes = usize::try_from(super::logical_cell_charge(
                    payload.column(column).as_ref(),
                    payload.offset(),
                )?)
                .map_err(|_| run_error("output row charge exceeds the address space"))?;
                total
                    .checked_add(bytes)
                    .ok_or_else(|| run_error("output row charge overflowed"))
            })
    }

    fn materialize_range(
        &self,
        template: &BatchMetadata,
        output: &RunOutputContext<'_>,
        payloads: &mut RunPayloads<'_>,
        range: std::ops::Range<usize>,
        first_sequence: Option<u64>,
        batches: &mut Vec<Batch>,
    ) -> Result<()> {
        let record = self.record_range(template.source(), output, payloads, range.clone())?;
        let metadata = chunk_output_metadata(template, first_sequence, batches.len())?;
        let batch = Batch::table(vec![record], metadata)?;
        let bytes = batch.estimated_bytes()?;
        if range.len() <= output.budget.max_rows && bytes <= output.budget.max_bytes {
            batches.push(batch);
            return Ok(());
        }
        drop(batch);
        if range.len() == 1 {
            return Err(
                OutputChunkErrors::STREAM_JOIN.over_budget_row(bytes, output.budget.max_bytes)
            );
        }
        let middle = range.start + range.len() / 2;
        self.materialize_range(
            template,
            output,
            payloads,
            range.start..middle,
            first_sequence,
            batches,
        )?;
        self.materialize_range(
            template,
            output,
            payloads,
            middle..range.end,
            first_sequence,
            batches,
        )
    }

    fn record_range(
        &self,
        name: &str,
        output: &RunOutputContext<'_>,
        payloads: &mut RunPayloads<'_>,
        range: std::ops::Range<usize>,
    ) -> Result<RecordBatch> {
        if let Some(product) = output.product
            && let Some(columns) =
                self.gather_projected(product, output.left_width, payloads, &range)
        {
            return RecordBatch::try_new(Arc::clone(output.schema), columns)
                .map_err(|error| operator_error(name, &format!("run output failed: {error}")));
        }
        let schema = output.schema;
        let projection = output.projection;
        let left_width = output.left_width;
        let count = range.len();
        let contiguous = output.product.and_then(|product| {
            self.probe
                .contiguous_input(&range)
                .map(|positions| (product, positions))
        });
        let windows = self.probe.windows(range);
        let incoming_windows = windows.clone();
        let incoming = LazyCell::new(|| {
            output_gather::SideGather::repeated(
                self.incoming.payload.columns(),
                incoming_windows.map(|(position, window)| (position, window.len())),
                count,
            )
        });
        let side = payloads.side;
        let opposite = LazyCell::new(|| {
            output_gather::SideGather::with_capacity(
                windows
                    .flat_map(|(position, window)| {
                        side.buckets[&self.incoming.groups[position]].active()[window].iter()
                    })
                    .map(|entry| payloads.payload(entry.locator)),
                count,
            )
        });
        let column = |logical: usize, data_type: &DataType| {
            let left = logical < left_width;
            let index = if left { logical } else { logical - left_width };
            let gather = if left == self.incoming_is_left {
                if let Some((product, positions)) = &contiguous {
                    let slice = self
                        .incoming
                        .payload
                        .column(index)
                        .slice(positions.start, count);
                    return Ok(product.contiguous_column(logical, slice));
                }
                incoming.as_ref()
            } else {
                opposite.as_ref()
            };
            output_gather::column(gather, index, data_type)
        };
        let columns = if let Some(product) = output.product {
            product.gather(column)?
        } else {
            schema
                .fields()
                .iter()
                .enumerate()
                .map(|(ordinal, field)| {
                    column(
                        projection.map_or(ordinal, |indices| indices[ordinal]),
                        field.data_type(),
                    )
                })
                .collect::<Result<Vec<_>>>()?
        };
        RecordBatch::try_new_with_options(
            Arc::clone(schema),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(count)),
        )
        .map_err(|error| operator_error(name, &format!("run output failed: {error}")))
    }
}

#[derive(Clone)]
pub(super) struct RunStateSnapshot {
    name: String,
    limits: JoinStateLimits,
    bounds: JoinTimeBounds,
    sides: [Arc<Side>; 2],
    next_run: u64,
    next_output: u64,
    match_limit_failures: u64,
}

impl RunStateSnapshot {
    #[cfg(test)]
    pub(super) fn fingerprint(&self) -> [u8; 32] {
        let mut digest = Sha256::new();
        digest.update(b"join-columnar-runs-v1");
        digest.update(self.next_run.to_le_bytes());
        digest.update(self.next_output.to_le_bytes());
        for side in &self.sides {
            digest.update(side.rows.to_le_bytes());
            digest.update(side.bytes.to_le_bytes());
            digest.update(side.next_row_id.to_le_bytes());
            for (group, bucket) in &side.buckets {
                digest.update(
                    u64::try_from(group.index())
                        .expect("group index fits u64")
                        .to_le_bytes(),
                );
                for entry in bucket.active() {
                    digest.update(entry.time.as_micros().to_le_bytes());
                    digest.update(entry.row_id.to_le_bytes());
                    digest.update(entry.locator.run.0.to_le_bytes());
                    digest.update(u32::from(entry.locator.row).to_le_bytes());
                }
            }
        }
        digest.finalize().into()
    }
}

impl RunState {
    #[cfg(test)]
    pub(super) fn snapshot(&self) -> RunStateSnapshot {
        RunStateSnapshot {
            name: self.name.clone(),
            limits: self.limits,
            bounds: self.bounds,
            sides: self.sides.clone(),
            next_run: self.next_run,
            next_output: self.next_output,
            match_limit_failures: self.match_limit_failures,
        }
    }

    pub(super) fn restore(snapshot: RunStateSnapshot) -> Result<Self> {
        validate_snapshot(&snapshot)?;
        Ok(Self {
            name: snapshot.name,
            limits: snapshot.limits,
            bounds: snapshot.bounds,
            sides: snapshot.sides,
            next_run: snapshot.next_run,
            next_output: snapshot.next_output,
            match_limit_failures: snapshot.match_limit_failures,
            dirty: DirtyLineage::default(),
            finite_parallel_workers: 1,
        })
    }
}

#[path = "run_pages.rs"]
mod pages;
pub(super) use pages::NativePageCache;

impl RunState {
    pub(super) fn native_pages(
        &mut self,
        epoch: crate::Epoch,
        cache: &mut NativePageCache,
    ) -> Result<crate::state::v4::native::NativePageSet> {
        pages::capture(self, epoch, cache)
    }

    pub(super) fn restore_native(
        name: &str,
        spec: &super::StreamJoinSpec,
        segments: &BTreeMap<String, crate::StateSegment>,
        keys: &mut KeyStore,
    ) -> Result<Self> {
        pages::restore(name, spec, segments, keys)
    }
}

#[cfg(test)]
#[path = "run_restore_tests.rs"]
mod restore_tests;

#[cfg(test)]
thread_local! {
    static RESTORE_MEMBERSHIP_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn validate_snapshot(snapshot: &RunStateSnapshot) -> Result<()> {
    for side in &snapshot.sides {
        let mut identities = BTreeSet::new();
        let mut live_rows = 0usize;
        let mut bytes = side.expiration_charge();
        for (&id, live) in &side.runs {
            pages::validate_run_order(&live.run)?;
            if id != live.run.id
                || live.head >= live.run.len()
                || live
                    .run
                    .row_ids
                    .iter()
                    .any(|row_id| *row_id >= side.next_row_id)
            {
                return Err(run_error(
                    "restored run identity, prefix, or frontier is invalid",
                ));
            }
            let released = live
                .run
                .charge
                .rows_charge(live.run.order[..live.head].iter().copied())?;
            if live.released_bytes != released {
                return Err(run_error(
                    "restored released charge differs from its run prefix",
                ));
            }
            live_rows += live.run.len() - live.head;
            bytes = bytes
                .checked_add(live.run.bytes - live.released_bytes)
                .ok_or_else(|| run_error("restored run charge overflowed"))?;
            for &row in &live.run.order[live.head..] {
                if !identities.insert(live.run.row_ids[row]) {
                    return Err(run_error("restored row IDs are not unique"));
                }
            }
        }
        let mut indexed = BTreeSet::new();
        for (&group, bucket) in &side.buckets {
            if bucket.head > bucket.entries.len()
                || bucket
                    .active()
                    .windows(2)
                    .any(|pair| pair[0].identity() >= pair[1].identity())
            {
                return Err(run_error("restored key locators are not strictly ordered"));
            }
            bytes = bytes
                .checked_add(bucket.charge())
                .ok_or_else(|| run_error("restored bucket charge overflowed"))?;
            for entry in bucket.active() {
                let live = side
                    .runs
                    .get(&entry.locator.run)
                    .ok_or_else(|| run_error("restored locator references a missing run"))?;
                let row = usize::from(entry.locator.row);
                if row >= live.run.len()
                    || entry.group != group
                    || live.run.groups[row] != group
                    || live.run.identity(row) != entry.identity()
                    || entry.identity() < live.first_live_identity()
                    || !indexed.insert(entry.index_owner())
                {
                    return Err(run_error("restored key locator differs from its run"));
                }
            }
        }
        validate_side_expiration(side, live_rows, bytes, &indexed)?;
    }
    if snapshot
        .sides
        .iter()
        .flat_map(|side| side.runs.keys())
        .max()
        .is_some_and(|id| id.0 >= snapshot.next_run)
    {
        return Err(run_error("restored run-ID frontier regressed"));
    }
    Ok(())
}

fn validate_side_expiration(
    side: &Side,
    live_rows: usize,
    bytes: usize,
    indexed: &BTreeSet<(GroupId, EventTime, u64, RunId, u16)>,
) -> Result<()> {
    if side.expiration_head > side.expiration.len() {
        return Err(run_error(
            "restored expiration locators are not strictly ordered",
        ));
    }
    let mut prev_identity = None;
    for entry in side.live_expiration_iter() {
        let identity = entry.identity();
        if prev_identity.is_some_and(|prev| prev >= identity) {
            return Err(run_error(
                "restored expiration locators are not strictly ordered",
            ));
        }
        prev_identity = Some(identity);
    }
    let expiration = side
        .live_expiration_iter()
        .map(LocatorEntry::index_owner)
        .collect::<BTreeSet<_>>();
    if live_rows != side.rows
        || indexed.len() != side.rows
        || expiration != *indexed
        || bytes != side.bytes
    {
        return Err(run_error("restored run accounting or coverage differs"));
    }
    Ok(())
}

fn expiration_target_capacity(rows: usize) -> Result<usize> {
    if rows <= 4 {
        return Ok(rows);
    }
    rows.checked_next_power_of_two()
        .ok_or_else(|| run_error("state expiration capacity overflowed"))
}

fn adopt_empty_expiration(
    side: &Side,
    incoming: Vec<LocatorEntry>,
) -> Result<(ExpirationUpdate, usize, usize)> {
    let adopted = VecDeque::from(incoming);
    let new_bytes = adopted
        .capacity()
        .checked_mul(size_of::<LocatorEntry>())
        .ok_or_else(|| run_error("state expiration charge overflowed"))?;
    Ok((
        ExpirationUpdate::Replace(adopted),
        new_bytes,
        side.expiration_charge(),
    ))
}

fn grow_append_expiration(
    side: &Side,
    incoming: Vec<LocatorEntry>,
    needed_active: usize,
) -> Result<(ExpirationUpdate, usize, usize)> {
    let target_cap = expiration_target_capacity(needed_active)?;
    let new_bytes = target_cap
        .checked_mul(size_of::<LocatorEntry>())
        .ok_or_else(|| run_error("state expiration charge overflowed"))?;
    Ok((
        ExpirationUpdate::Append {
            entries: incoming,
            target_cap,
            compact_in_place: false,
        },
        new_bytes,
        side.expiration_charge(),
    ))
}

fn plan_append_expiration(
    side: &Side,
    incoming: Vec<LocatorEntry>,
) -> Result<(ExpirationUpdate, usize, usize)> {
    #[cfg(test)]
    MERGE_VISITS.with(|count| count.set(count.get() + incoming.len()));
    let cap = side.expiration.capacity();
    if side.live_expiration_len() == 0 && incoming.len() > cap {
        return adopt_empty_expiration(side, incoming);
    }
    let needed_active = side
        .live_expiration_len()
        .checked_add(incoming.len())
        .ok_or_else(|| run_error("state expiration length overflowed"))?;
    let compact_in_place = side.expiration.len().saturating_add(incoming.len()) > cap;
    if !compact_in_place || (side.expiration_head > 0 && needed_active <= cap) {
        let update = ExpirationUpdate::Append {
            entries: incoming,
            target_cap: cap,
            compact_in_place,
        };
        return Ok((update, 0, 0));
    }
    grow_append_expiration(side, incoming, needed_active)
}

fn plan_expiration_update(
    side: &Side,
    incoming: Vec<LocatorEntry>,
) -> Result<(ExpirationUpdate, usize, usize)> {
    if incoming.is_empty() {
        return Ok((
            ExpirationUpdate::Append {
                entries: incoming,
                target_cap: side.expiration.capacity(),
                compact_in_place: false,
            },
            0,
            0,
        ));
    }
    if side
        .live_expiration_last()
        .is_none_or(|old| old.identity() <= incoming[0].identity())
    {
        return plan_append_expiration(side, incoming);
    }
    let merged = merge_expiration(side, incoming)?;
    let new_bytes = merged
        .capacity()
        .checked_mul(size_of::<LocatorEntry>())
        .ok_or_else(|| run_error("state expiration charge overflowed"))?;
    Ok((
        ExpirationUpdate::Replace(merged),
        new_bytes,
        side.expiration_charge(),
    ))
}

fn merge_expiration(side: &Side, incoming: Vec<LocatorEntry>) -> Result<VecDeque<LocatorEntry>> {
    let previous_len = side.live_expiration_len();
    #[cfg(test)]
    MERGE_VISITS.with(|count| count.set(count.get() + previous_len + incoming.len()));
    let target_cap = expiration_target_capacity(
        previous_len
            .checked_add(incoming.len())
            .ok_or_else(|| run_error("state expiration length overflowed"))?,
    )?;
    let mut merged = VecDeque::with_capacity(target_cap);
    let mut older = side.live_expiration_iter().copied().peekable();
    let mut newer = incoming.into_iter().peekable();
    while let (Some(&old), Some(&new)) = (older.peek(), newer.peek()) {
        if old.identity() <= new.identity() {
            merged.push_back(older.next().expect("peeked entry"));
        } else {
            merged.push_back(newer.next().expect("peeked entry"));
        }
    }
    merged.extend(older);
    merged.extend(newer);
    Ok(merged)
}

fn merge(left: &[LocatorEntry], right: Vec<LocatorEntry>) -> Vec<LocatorEntry> {
    #[cfg(test)]
    MERGE_VISITS.with(|count| count.set(count.get() + left.len() + right.len()));
    if left.is_empty() {
        // Reuse the sorted incoming bucket while keeping its exact capacity charge.
        return right.into_boxed_slice().into_vec();
    }
    let Some((first, mut newer)) = right.split_first() else {
        return left.to_vec();
    };
    let first_key = first.identity();
    let split = if left.last().is_some_and(|last| last.identity() <= first_key) {
        left.len()
    } else {
        left.partition_point(|old| old.identity() <= first_key)
    };
    let (prefix, mut older) = left.split_at(split);
    let mut merged = Vec::with_capacity(left.len() + right.len());
    merged.extend_from_slice(prefix);
    merged.push(*first);

    while let (Some((old, old_tail)), Some((new, new_tail))) =
        (older.split_first(), newer.split_first())
    {
        if old.identity() <= new.identity() {
            merged.push(*old);
            older = old_tail;
        } else {
            merged.push(*new);
            newer = new_tail;
        }
    }
    merged.extend_from_slice(older);
    merged.extend_from_slice(newer);
    merged
}

pub(super) fn fixed_output_row_bytes(schema: &SchemaRef, allow_nullable: bool) -> Option<usize> {
    schema.fields().iter().try_fold(0usize, |total, field| {
        if (field.is_nullable() && !allow_nullable)
            || crate::operator::row_cost::terminal_offset_width(field.data_type()) != 0
        {
            return None;
        }
        total.checked_add(crate::operator::row_cost::fixed_width(field.data_type())?)
    })
}

fn opposite(side: JoinSide) -> JoinSide {
    match side {
        JoinSide::Left => JoinSide::Right,
        JoinSide::Right => JoinSide::Left,
    }
}

fn run_error(message: impl Into<String>) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: "join.runs".into(),
        message: message.into(),
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static ELIGIBILITY_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
#[test]
fn test_left_semi_repeated_right_windows_scan_eligibility_once_per_batch() {
    use super::run_tests::fanout_input;
    let mut state = RunState::new(
        "witness",
        JoinStateLimits::new(128, 4_000_000, 64).unwrap(),
        JoinTimeBounds::from_micros(0, 0).unwrap(),
    )
    .unwrap();
    let left = fanout_input(64, 0, true);
    let schema = left.payload.schema();
    state
        .apply(
            JoinSide::Left,
            left,
            &schema,
            Some(&[0, 1]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    let mut output = RunOutputContext::new(&schema, None, 2, EdgeBudget::default());
    output.join_type = StreamJoinType::LeftSemi;
    ELIGIBILITY_READS.set(0);
    let prepared = state
        .prepare_batch_sync(
            JoinSide::Right,
            vec![fanout_input(64, 99, true)],
            output,
            &mut || Ok(()),
        )
        .unwrap();
    assert_eq!(prepared.matched_rows(), 64);
    let emitted = prepared.commit(&mut state).unwrap();
    let values: Vec<_> = emitted
        .iter()
        .flatten()
        .flat_map(|batch| {
            batch
                .table_payload()
                .unwrap()
                .batches()
                .iter()
                .flat_map(|record| {
                    record
                        .column(1)
                        .as_any()
                        .downcast_ref::<datafusion::arrow::array::Int64Array>()
                        .unwrap()
                        .values()
                        .iter()
                        .copied()
                })
        })
        .collect();
    assert_eq!(values, (0..64).collect::<Vec<i64>>());
    assert_eq!(ELIGIBILITY_READS.get(), 64);
}

#[cfg(test)]
#[test]
fn test_probe_compacts_consecutive_single_matches() {
    let mut probe = Probe::default();
    let cost = allocation_counter::measure(|| {
        for position in 0..MORSEL_ROWS {
            probe.push(position, 0..1).unwrap();
        }
    });
    assert_eq!(probe.len(), MORSEL_ROWS);
    assert!(
        probe
            .windows(513..2_715)
            .eq((513..2_715).map(|position| (position, 0..1)))
    );
    assert_eq!(
        probe.windows(MORSEL_ROWS - 1..MORSEL_ROWS).next(),
        Some((MORSEL_ROWS - 1, 0..1))
    );
    assert_eq!(probe.windows(MORSEL_ROWS..MORSEL_ROWS).next(), None);
    println!("{} probe spans; {cost:?}", probe.spans.len());
    assert_eq!(probe.spans.len(), 1);
}

#[cfg(test)]
#[test]
fn packed_output_checks_only_final_envelope_sequences() {
    use super::run_tests::fanout_input;

    let mut state = RunState::new(
        "static",
        JoinStateLimits::new(8, 100_000, 8).unwrap(),
        JoinTimeBounds::from_micros(0, 0).unwrap(),
    )
    .unwrap();
    let right = fanout_input(1, 100, true);
    let schema = right.payload.schema();
    let budget = EdgeBudget::new(2, 4096).unwrap();
    state
        .apply(JoinSide::Right, right, &schema, Some(&[1, 3]), 2, budget)
        .unwrap();
    state.restore_counters([0, 1], u64::MAX - 1, 0);
    let mut output = RunOutputContext::new(&schema, Some(&[1, 3]), 2, budget);
    output.pack_terminal_equi = true;
    let morsels = |start| {
        (start..start + 2)
            .map(|row| {
                let mut input = fanout_input(1, 0, false);
                input.row_ids[0] = row;
                input.next_row_id = row + 1;
                input
            })
            .collect()
    };
    let prepared = state
        .prepare_batch_sync(JoinSide::Left, morsels(0), output, &mut || Ok(()))
        .unwrap();
    let envelopes = prepared.commit(&mut state).unwrap();
    let [envelope] = envelopes[0].as_slice() else {
        panic!("two morsels should produce one envelope")
    };
    assert_eq!(envelope.metadata().sequence(), u64::MAX - 1);
    assert_eq!(envelope.table_payload().unwrap().batches().len(), 2);
    assert_eq!(state.next_output_sequence(), u64::MAX);

    let fingerprint = state.snapshot().fingerprint();
    let error = state
        .prepare_batch_sync(JoinSide::Left, morsels(2), output, &mut || Ok(()))
        .err()
        .expect("the next output frontier cannot advance");
    assert!(error.to_string().contains("output sequence overflowed"));
    assert_eq!(state.snapshot().fingerprint(), fingerprint);
}

#[cfg(test)]
#[test]
fn test_probe_clips_sparse_fanout_and_singleton_runs_at_output_boundaries() {
    let rows = [
        (1, 2..3),
        (2, 2..3),
        (5, 2..3),
        (5, 7..8),
        (6, 8..11),
        (7, 4..5),
        (8, 4..5),
        (9, 4..5),
    ];
    let mut probe = Probe::default();
    let mut expected = Vec::new();
    for (position, window) in rows {
        probe.push(position, window.clone()).unwrap();
        expected.extend(window.map(|entry| (position, entry)));
    }
    for start in 0..=expected.len() {
        for end in start..=expected.len() {
            let result = probe
                .windows(start..end)
                .flat_map(|(position, window)| window.map(move |entry| (position, entry)))
                .collect::<Vec<_>>();
            assert_eq!(result, expected[start..end]);
        }
    }
    assert_eq!(probe.spans.len(), 5);
    assert_eq!(probe.contiguous_input(&(0..2)), Some(1..3));
    assert_eq!(probe.contiguous_input(&(1..3)), None);
    assert_eq!(probe.contiguous_input(&(2..2)), None);
    assert_eq!(probe.contiguous_input(&(2..3)), None);
    assert_eq!(probe.contiguous_input(&(5..6)), None);
    assert_eq!(probe.contiguous_input(&(8..10)), Some(8..10));
}

#[cfg(test)]
#[test]
fn test_probe_compacts_equal_fanout_windows_and_clips_partial_groups() {
    let mut probe = Probe::default();
    let mut expected = Vec::new();
    for (position, window) in [(0, 1..4), (1, 1..4), (2, 1..4), (3, 2..5), (5, 2..5)] {
        probe.push(position, window.clone()).unwrap();
        expected.extend(window.map(|entry| (position, entry)));
    }
    for start in 0..=expected.len() {
        for end in start..=expected.len() {
            let actual = probe
                .windows(start..end)
                .flat_map(|(position, window)| window.map(move |entry| (position, entry)))
                .collect::<Vec<_>>();
            assert_eq!(actual, expected[start..end]);
        }
    }
    assert_eq!(probe.spans.len(), 3);
}

#[cfg(test)]
#[test]
fn test_fanout_probe_compresses_uniform_windows() {
    use super::run_tests::fanout_input;
    let mut state = RunState::new(
        "fanout-probe",
        JoinStateLimits::new(256, 4_000_000, 20_000).unwrap(),
        JoinTimeBounds::from_micros(0, 0).unwrap(),
    )
    .unwrap();
    let retained = fanout_input(128, 0, true);
    let schema = retained.payload.schema();
    state
        .apply(
            JoinSide::Left,
            retained,
            &schema,
            Some(&[0, 1]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    let input = fanout_input(128, 500, false);
    let mut matches = InputMatches::default();
    let mut result = None;
    let cost = allocation_counter::measure(|| {
        result = Some(
            state
                .probe::<false>(JoinSide::Right, &input, &mut || Ok(()), &mut matches)
                .unwrap(),
        );
    });
    assert_eq!(matches.count, 16_384);
    let probe = result.unwrap();
    assert_eq!(probe.len(), matches.count);
    assert_eq!(probe.spans.len(), 1, "{cost:?}");
    assert_eq!(probe.contiguous_input(&(20..40)), None);
    let samples = probe.windows(126..258).collect::<Vec<_>>();
    assert_eq!(samples, [(0, 126..128), (1, 0..128), (2, 0..2)]);
    println!("128 by 128 probe peak allocation {} bytes", cost.bytes_max);
    assert!(cost.bytes_max < 32 * 1024, "{cost:?}");
}

#[cfg(test)]
#[test]
fn test_run_charge_reads_flat_offsets_without_scalar_cells() {
    use datafusion::arrow::{
        array::{BinaryArray, Int32Array, LargeBinaryArray, LargeStringArray, make_array},
        buffer::NullBuffer,
    };

    let strings = ["outside", "a", "hidden", "", "é", "outside"];
    let bytes = strings.map(str::as_bytes);
    let columns = [
        Arc::new(StringArray::from(strings.to_vec())) as Arc<dyn Array>,
        Arc::new(LargeStringArray::from(strings.to_vec())),
        Arc::new(BinaryArray::from(bytes.to_vec())),
        Arc::new(LargeBinaryArray::from(bytes.to_vec())),
    ];
    for variable in columns {
        for nullable in [false, true] {
            let variable = if nullable {
                // The null at row 2 still spans the bytes for "hidden".
                make_array(
                    variable
                        .to_data()
                        .into_builder()
                        .nulls(Some(NullBuffer::from(vec![
                            true, true, false, true, true, true,
                        ])))
                        .build()
                        .unwrap(),
                )
            } else {
                Arc::clone(&variable)
            };
            let record = RecordBatch::try_from_iter([
                (
                    "number",
                    Arc::new(Int32Array::from(vec![1; 6])) as Arc<dyn Array>,
                ),
                ("value", variable),
                ("flag", Arc::new(BooleanArray::from(vec![true; 6]))),
            ])
            .unwrap()
            .slice(1, 4);
            let expected = (0..record.num_rows())
                .map(|row| {
                    record
                        .columns()
                        .iter()
                        .map(|column| {
                            usize::try_from(
                                super::logical_cell_charge(column.as_ref(), row).unwrap(),
                            )
                            .unwrap()
                        })
                        .sum::<usize>()
                })
                .collect::<Vec<_>>();
            let prefix_width = match record.column(1).data_type() {
                DataType::Utf8 | DataType::Binary => 4,
                DataType::LargeUtf8 | DataType::LargeBinary => 8,
                kind => panic!("unexpected fixture type {kind:?}"),
            };
            assert_eq!(expected[0], 8 + prefix_width + 1);
            assert_eq!(expected[1], if nullable { 8 } else { 8 + prefix_width + 6 });
            assert_eq!(expected[2], 8 + prefix_width);
            assert_eq!(expected[3], 8 + prefix_width + 2);

            super::reset_join_work();
            let charge = RunCharge::read(&record).unwrap();
            let RunCharge::Variable { ref rows } = charge else {
                panic!("variable payload requires row charges");
            };
            assert_eq!(rows, &expected);
            assert_eq!(
                charge.total(record.num_rows()).unwrap(),
                expected.iter().sum::<usize>()
                    + record.num_rows() * ROW_COLUMN_BYTES
                    + RUN_OWNER_BYTES
            );
            assert_eq!(
                charge.rows_charge([3, 1].into_iter()).unwrap(),
                expected[3] + expected[1] + 2 * ROW_COLUMN_BYTES
            );
            assert_eq!(
                super::join_work().scalar_charge_cells,
                0,
                "{:?} with nullable={nullable}",
                record.column(1).data_type()
            );
        }
    }
}

#[cfg(test)]
#[test]
fn test_run_charge_preserves_fixed_and_mixed_fallback_accounting() {
    use datafusion::arrow::array::Int32Array;

    let fixed = RecordBatch::try_from_iter([
        (
            "number",
            Arc::new(Int32Array::from(vec![7])) as Arc<dyn Array>,
        ),
        ("flag", Arc::new(BooleanArray::from(vec![true]))),
    ])
    .unwrap();
    super::reset_join_work();
    let RunCharge::Fixed { row } = RunCharge::read(&fixed).unwrap() else {
        panic!("null-free fixed payload requires a constant charge");
    };
    assert_eq!(row, 5);
    assert_eq!(super::join_work().scalar_charge_cells, 0);

    let nullable_fixed = RecordBatch::try_from_iter([
        (
            "value",
            Arc::new(StringArray::from(vec!["alpha", "beta"])) as Arc<dyn Array>,
        ),
        ("number", Arc::new(Int32Array::from(vec![Some(7), None]))),
    ])
    .unwrap();
    let multiple_variables = RecordBatch::try_from_iter([
        (
            "value",
            Arc::new(StringArray::from(vec!["alpha", "beta"])) as Arc<dyn Array>,
        ),
        ("next", Arc::new(StringArray::from(vec![Some("x"), None]))),
    ])
    .unwrap();
    for (record, expected) in [(nullable_fixed, [15, 10]), (multiple_variables, [16, 10])] {
        super::reset_join_work();
        let RunCharge::Variable { rows } = RunCharge::read(&record).unwrap() else {
            panic!("mixed payload requires row charges");
        };
        assert_eq!(rows, expected);
        assert_eq!(super::join_work().scalar_charge_cells, 4);
    }
}

#[cfg(test)]
#[test]
fn test_run_charge_enforces_the_variable_payload_byte_limit() {
    use datafusion::arrow::array::Int64Array;

    let payload = RecordBatch::try_from_iter([
        (
            "number",
            Arc::new(Int64Array::from(vec![7, 8])) as Arc<dyn Array>,
        ),
        (
            "value",
            Arc::new(StringArray::from(vec![Some("entry"), None])),
        ),
    ])
    .unwrap();
    let incoming = Incoming {
        payload,
        ..super::run_tests::fanout_input(2, 0, true)
    };
    let run = Run::new(RunId(0), &incoming).unwrap().unwrap();
    let payload_bytes = 2 * (8 + 1) + (5 + 4 + 1) + 1;
    let expected_bytes = RUN_OWNER_BYTES
        + 2 * ROW_COLUMN_BYTES
        + payload_bytes
        + BUCKET_OWNER_BYTES
        + 4 * size_of::<LocatorEntry>();
    let limit = u64::try_from(expected_bytes).unwrap();
    let side = Side::empty();
    let admitted = SideUpdate::prepare(
        &side,
        vec![Arc::clone(&run)],
        JoinStateLimits::new(2, limit, 100).unwrap(),
        1,
    )
    .unwrap();
    assert_eq!(admitted.bytes, expected_bytes);
    assert!(matches!(
        SideUpdate::prepare(
            &side,
            vec![run],
            JoinStateLimits::new(2, limit - 1, 100).unwrap(),
            1,
        ),
        Err(CalcFlowError::OperatorReason {
            reason_code: StreamingFailureReason::JoinStateLimitExceeded,
            ..
        })
    ));
}

#[cfg(test)]
#[test]
fn test_eviction_cuts_match_chronological_counts_after_partial_expiry() {
    use super::run_tests::{fanout_input, output_schema};
    let mut state = RunState::new(
        "eviction",
        JoinStateLimits::new(128, 1_000_000, 128).unwrap(),
        JoinTimeBounds::from_micros(0, 0).unwrap(),
    )
    .unwrap();
    // Two interleaved runs, then an independent key and run that survive both cuts.
    for (start, len, key) in [(0, 48, 0), (48, 48, 1), (96, 4, 2)] {
        let mut input = fanout_input(len, 0, true);
        input.groups.fill(GroupId::new(key).unwrap());
        input.row_ids = (start..start + len as u64).collect();
        input.next_row_id = start + len as u64;
        input.times = (0..len)
            .map(|i| {
                EventTime::from_micros(if key == 2 {
                    100
                } else {
                    i64::try_from(i).unwrap()
                })
            })
            .collect();
        state
            .apply(
                JoinSide::Left,
                input,
                &output_schema(),
                Some(&[1, 3]),
                2,
                EdgeBudget::default(),
            )
            .unwrap();
    }
    state
        .evict(JoinSide::Left, 0, EventTime::from_micros(3))
        .unwrap();
    let side = &state.sides[JoinSide::Left.index()];
    for cut in [0, 1, 80, 90, 94] {
        let mut reference = EvictionPlan::empty(cut);
        reference.count(side.expiring_range(0..cut));
        let reference = reference.finish(side, &mut || Ok(())).unwrap();
        let plan = EvictionPlan::new(side, cut).unwrap();
        assert_eq!(plan.run_cuts, reference.run_cuts);
        assert_eq!(plan.group_cuts, reference.group_cuts);
        assert_eq!(plan.bytes, reference.bytes);
    }
    state
        .evict(JoinSide::Left, 0, EventTime::from_micros(48))
        .unwrap();
    let saved = state.snapshot();
    let restored = RunState::restore(saved.clone()).unwrap();
    assert_eq!(restored.rows(JoinSide::Left), 4);
    assert_eq!(restored.snapshot().fingerprint(), saved.fingerprint());
}

#[cfg(test)]
#[test]
fn test_fixed_prefix_charge_uses_only_the_number_of_expired_rows() {
    let visits = std::cell::Cell::new(0);
    let charge = RunCharge::Fixed { row: 17 };
    let count = 1_024;
    let order = (0..count).rev().inspect(|_| visits.set(visits.get() + 1));
    assert_eq!(
        charge.rows_charge(order).unwrap(),
        count * (17 + ROW_COLUMN_BYTES)
    );
    assert_eq!(visits.get(), 0, "fixed prefix ordinal reads");

    let variable = RunCharge::Variable {
        rows: vec![31, 7, 13],
    };
    assert_eq!(
        variable.rows_charge([2, 0].into_iter()).unwrap(),
        44 + 2 * ROW_COLUMN_BYTES
    );
    let excessive = RunCharge::Fixed { row: usize::MAX };
    assert_eq!(excessive.rows_charge(std::iter::empty()).unwrap(), 0);
    assert!(excessive.rows_charge(std::iter::once(0)).is_err());
    let large = RunCharge::Fixed {
        row: usize::MAX / 2 + 1,
    };
    assert!(large.rows_charge([1, 0].into_iter()).is_err());
}

#[cfg(test)]
#[test]
fn retained_run_identity_columns_fit_in_one_set_of_allocations() {
    const ROWS: usize = 1024;
    let incoming = super::run_tests::fanout_input(ROWS, 0, true);
    let mut run = None;
    let allocations = allocation_counter::measure(|| {
        run = Run::new(RunId(0), &incoming).unwrap();
    });
    let run = run.unwrap();
    assert_eq!(run.len(), ROWS);
    assert!(run.order.iter().copied().eq(0..ROWS));
    eprintln!("retained Join run allocation: {allocations:?}");
    // Includes the retained identity columns, row selection and sorting workspace.
    assert!(allocations.bytes_total <= 64 * 1024, "{allocations:?}");
}

#[cfg(test)]
#[test]
fn test_deferred_locator_charge_matches_capacity_at_growth_boundaries() {
    let mut entries = Vec::<usize>::new();
    for rows in 0..=MORSEL_ROWS + 1 {
        assert_eq!(
            deferred_locator_bytes(rows),
            entries.capacity().checked_mul(size_of::<LocatorEntry>())
        );
        entries.push(rows);
    }
    assert_eq!(deferred_locator_bytes(usize::MAX), None);
}

#[cfg(test)]
#[test]
fn test_deferred_charge_avoids_per_row_locator_placeholders() {
    use crate::operator::keyed::KeySchema;
    use crate::{DataFusionConfig, DataFusionRuntime};
    use datafusion::arrow::array::ArrayRef;

    let values =
        StringArray::from_iter_values(["aa", "bb", "cc", "dd"].into_iter().cycle().take(4096));
    let record = RecordBatch::try_from_iter([("key", Arc::new(values) as ArrayRef)]).unwrap();
    let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
    let mut keys = KeyStore::new(
        KeySchema::groupable(record.schema().fields().to_vec()).unwrap(),
        runtime.incremental_reservation("deferred-charge"),
    );
    let expected_bytes = RUN_OWNER_BYTES
        + 4096 * (2 + 4 + 1 + ROW_COLUMN_BYTES)
        + 4 * BUCKET_OWNER_BYTES
        + 8192 * size_of::<LocatorEntry>();
    let batch = Batch::table(vec![record], BatchMetadata::default()).unwrap();
    let mut charge = (0, 0);
    let costs = allocation_counter::measure(|| {
        charge = hot_batch_charge(&batch, &[0], &mut keys).unwrap();
    });
    println!("deferred charge {charge:?}, {costs:?}");
    assert_eq!(charge, (4096, expected_bytes));
    assert_eq!(keys.len(), 4);
    assert!(costs.bytes_total < 110_000, "{costs:?}");
}

#[cfg(test)]
#[test]
fn uniform_windows_clip_every_position_and_check_time_coverage() {
    use super::run_tests::{fanout_input, output_schema};
    let bounds = JoinTimeBounds::from_micros(2, 5).unwrap();
    let mut state = RunState::new(
        "window-coverage",
        JoinStateLimits::new(32, 1_000_000, 100).unwrap(),
        bounds,
    )
    .unwrap();
    let mut seed = fanout_input(6, 1, true);
    let a = GroupId::new(0).unwrap();
    let b = GroupId::new(1).unwrap();
    seed.groups = vec![a, b, a, b, a, b];
    state
        .apply(
            JoinSide::Left,
            seed,
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    let side = &state.sides[JoinSide::Left.index()];
    let mut incoming = fanout_input(4, 10, false);
    incoming.groups = vec![b, a, b, a];
    incoming.times = [8, 15, 9, 14].map(EventTime::from_micros).into();
    let probe = Probe::uniform_fanout(side, &incoming, bounds, false).unwrap();
    assert_eq!(probe.len(), 12);
    for start in 0..=12 {
        for end in start..=12 {
            let pairs = probe
                .windows(start..end)
                .flat_map(|(row, offsets)| offsets.map(move |offset| (row, offset)));
            assert!(pairs.eq((start..end).map(|i| (i / 3, i % 3))));
        }
    }
    assert!(Probe::uniform_fanout(side, &incoming, bounds, true).is_none());
    incoming.times[2] = EventTime::from_micros(16);
    assert!(Probe::uniform_fanout(side, &incoming, bounds, false).is_none());
    incoming.times[2] = EventTime::from_micros(10);
    incoming.groups[0] = GroupId::new(3).unwrap();
    assert!(Probe::uniform_fanout(side, &incoming, bounds, false).is_none());
}

#[test]
fn p9_fix_empty_side_adopts_expiration_vec_without_copy() {
    let side = Side::empty();
    let cap = incoming_expiration_capacity(&side, 10_000).unwrap();
    assert_eq!(cap, 16_384);
    let mut incoming = Vec::with_capacity(cap);
    for i in 0..10_000u64 {
        incoming.push(LocatorEntry {
            group: GroupId::new(usize::try_from(i % 64).unwrap()).unwrap(),
            time: EventTime::from_micros(i64::try_from(i).unwrap()),
            row_id: i,
            locator: RowLocator {
                run: RunId(0),
                row: u16::try_from(i % 4_096).unwrap(),
                witnessed: false,
            },
        });
    }
    let original_ptr = incoming.as_ptr();
    let original_cap = incoming.capacity();
    let (update, new_bytes, replaced_bytes) = plan_append_expiration(&side, incoming).unwrap();
    assert_eq!(replaced_bytes, 0);
    assert_eq!(new_bytes, original_cap * size_of::<LocatorEntry>());
    match update {
        ExpirationUpdate::Replace(deque) => {
            assert_eq!(deque.len(), 10_000);
            assert_eq!(deque.capacity(), original_cap);
            assert_eq!(deque.as_slices().0.as_ptr(), original_ptr);
        }
        ExpirationUpdate::Append { .. } => {
            panic!(
                "empty side must adopt incoming Vec directly without copying into a new VecDeque"
            )
        }
    }
}
