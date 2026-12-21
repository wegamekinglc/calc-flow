#[cfg(test)]
use super::{AdmittedRow, columnar::RowPayload};
use super::{StreamJoinOperator, operator_error};
use crate::{Batch, EventTime, Result, batch::TableBatch};
use datafusion::arrow::{
    array::{ArrayRef, BooleanArray},
    datatypes::SchemaRef,
    record_batch::RecordBatch,
};
use datafusion::execution::memory_pool::MemoryReservation;
use std::ops::Range;
#[cfg(test)]
use std::sync::Arc;

#[cfg(test)]
thread_local! {
    static SPARSE_PROMOTION_OBSERVER: std::cell::RefCell<Option<Arc<tokio::sync::Notify>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) struct PromotionObservation(Option<Arc<tokio::sync::Notify>>);
#[cfg(test)]
impl Drop for PromotionObservation {
    fn drop(&mut self) {
        SPARSE_PROMOTION_OBSERVER.with(|observer| {
            observer.replace(self.0.take());
        });
    }
}
#[cfg(test)]
pub(super) fn observe_sparse_promotion(observer: Arc<tokio::sync::Notify>) -> PromotionObservation {
    PromotionObservation(SPARSE_PROMOTION_OBSERVER.with(|current| current.replace(Some(observer))))
}

const INLINE_ROWS: usize = 64;
const INLINE_RECORDS: usize = 4;

mod metadata;
use metadata::{RetainBits, SparseIndices, Values};

struct Segment {
    record: usize,
    #[cfg(test)]
    source_base: usize,
    row_id_base: u64,
    range: Range<usize>,
    first: usize,
    sparse_start: Option<usize>,
    #[cfg(test)]
    payload: Option<RowPayload>,
    #[cfg(test)]
    payload_base: Option<usize>,
}

impl Segment {
    fn new(record: usize, source_base: usize) -> Self {
        #[cfg(not(test))]
        let _ = source_base;
        Self {
            record,
            #[cfg(test)]
            source_base,
            row_id_base: 0,
            range: 0..0,
            first: 0,
            sparse_start: None,
            #[cfg(test)]
            payload: None,
            #[cfg(test)]
            payload_base: None,
        }
    }
}

struct Segments {
    inline: [Option<Segment>; INLINE_RECORDS],
    heap: Option<Vec<Segment>>,
    len: usize,
}
impl Segments {
    fn new(capacity: usize) -> Self {
        Self {
            inline: std::array::from_fn(|_| None),
            heap: (capacity > INLINE_RECORDS).then(|| Vec::with_capacity(capacity)),
            len: 0,
        }
    }
    fn push(&mut self, value: Segment) {
        if let Some(values) = &mut self.heap {
            assert!(values.len() < values.capacity(), "prepaid segment capacity");
            values.push(value);
        } else {
            self.inline[self.len] = Some(value);
        }
        self.len += 1;
    }
    #[cfg(test)]
    fn len(&self) -> usize {
        self.len
    }
    fn get(&self, index: usize) -> &Segment {
        self.heap.as_ref().map_or_else(
            || self.inline[index].as_ref().expect("record segment"),
            |values| &values[index],
        )
    }
    fn get_mut(&mut self, index: usize) -> &mut Segment {
        self.heap.as_mut().map_or_else(
            || self.inline[index].as_mut().expect("record segment"),
            |values| &mut values[index],
        )
    }
}

/// One bound segment, shared by all row/selection reads in a group.
#[derive(Clone, Copy)]
pub(super) struct GroupView<'a> {
    batch: &'a AdmittedBatch,
    segment: &'a Segment,
}
impl<'a> GroupView<'a> {
    fn contains(self, position: usize) -> bool {
        self.segment.range.contains(&position)
    }
    #[cfg(test)]
    fn source_index(self, position: usize) -> usize {
        self.segment.source_base + self.batch.physical(self.segment, position)
    }
    #[cfg(test)]
    fn payload(self, position: usize) -> PayloadRef<'a> {
        let offset = self.segment.payload_base.map_or_else(
            || self.batch.physical(self.segment, position),
            |base| base + position - self.segment.range.start,
        );
        self.payload_at(offset)
    }
    fn row(self, position: usize) -> AdmittedRef<'a> {
        let physical = self.batch.physical(self.segment, position);
        #[cfg(not(test))]
        let offset = physical;
        #[cfg(test)]
        let offset = self
            .segment
            .payload_base
            .map_or(physical, |base| base + position - self.segment.range.start);
        AdmittedRef {
            record: self.payload_at(offset),
            row_id: self.segment.row_id_base + physical as u64,
            #[cfg(test)]
            event_time: EventTime::from_micros(self.batch.times.get(position)),
            retain: self.batch.retained.get(position),
        }
    }
    fn payload_at(self, offset: usize) -> PayloadRef<'a> {
        #[cfg(test)]
        if let Some(payload) = &self.segment.payload {
            return PayloadRef::Payload(payload, offset);
        }
        PayloadRef::Record(
            &self
                .batch
                .table
                .as_ref()
                .expect("borrowed admission table")
                .batches()[self.segment.record],
            offset,
        )
    }
}

pub(super) struct AdmittedBatch {
    table: Option<TableBatch>,
    segments: Segments,
    indices: SparseIndices,
    times: Values<i64, INLINE_ROWS>,
    retained: RetainBits,
    len: usize,
    current: usize,
    total_records: usize,
    workspace: Option<MemoryReservation>,
    #[cfg(test)]
    parents: Option<MemoryReservation>,
}

impl Default for AdmittedBatch {
    fn default() -> Self {
        Self {
            table: None,
            segments: Segments::new(0),
            indices: SparseIndices::new(0, true),
            times: Values::new(0, true),
            retained: RetainBits::new(0, true),
            len: 0,
            current: 0,
            total_records: 0,
            workspace: None,
            #[cfg(test)]
            parents: None,
        }
    }
}

impl AdmittedBatch {
    pub(super) fn reserve(operator: &mut StreamJoinOperator, batch: &Batch) -> Result<Self> {
        let table = batch.table_payload()?;
        let rows = batch.num_rows();
        let records = table.batches().len();
        let inline = rows <= INLINE_ROWS && records <= INLINE_RECORDS;
        let workspace = reserve_metadata(operator, rows, records, inline)?;
        let value = Self {
            table: Some(table.clone()),
            segments: Segments::new(records),
            indices: SparseIndices::new(rows, inline),
            times: Values::new(rows, inline),
            retained: RetainBits::new(rows, inline),
            workspace,
            total_records: records,
            ..Self::default()
        };
        Ok(value)
    }

    #[cfg(test)]
    pub(super) fn sparse_index_capacity(&self) -> usize {
        self.indices.capacity()
    }
    #[cfg(test)]
    pub(super) fn sparse_index_len(&self) -> usize {
        self.indices.len()
    }
    #[cfg(test)]
    pub(super) fn retention_metadata_bytes(&self) -> usize {
        self.retained.allocated_bytes()
    }
    #[cfg(test)]
    pub(super) fn workspace_bytes(&self) -> usize {
        self.workspace.as_ref().map_or(0, MemoryReservation::size)
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(super) fn iter(&self) -> RowIter<'_> {
        self.iter_range(0..self.len)
    }

    pub(super) fn iter_range(&self, range: Range<usize>) -> RowIter<'_> {
        RowIter::new(self, range)
    }

    pub(super) fn dense_record(&self, range: &Range<usize>) -> Option<(RecordBatch, u64)> {
        let segment = self.segments.get(self.segment_index(range.start));
        if segment.sparse_start.is_some() || range.end > segment.range.end {
            return None;
        }
        #[cfg(test)]
        if segment.payload.is_some() {
            return None;
        }
        let record = &self.table.as_ref()?.batches()[segment.record];
        if record
            .columns()
            .iter()
            .zip(record.schema_ref().fields())
            .any(|(column, field)| column.data_type() != field.data_type())
        {
            return None;
        }
        let offset = self.physical(segment, range.start);
        let payload = if range.len() == record.num_rows() {
            record.clone()
        } else {
            record.slice(offset, range.len())
        };
        Some((payload, segment.row_id_base + offset as u64))
    }

    pub(super) fn event_times(&self, range: Range<usize>) -> Vec<EventTime> {
        self.times.as_slice()[range]
            .iter()
            .copied()
            .map(EventTime::from_micros)
            .collect()
    }

    pub(super) fn retain_mask(&self, range: Range<usize>) -> BooleanArray {
        self.retained.array(range)
    }

    pub(super) fn begin_record(&mut self, row_id: u64, source_base: usize) -> usize {
        let index = self.current;
        let mut segment = Segment::new(index, source_base);
        segment.row_id_base = row_id;
        segment.range = self.len..self.len;
        self.segments.push(segment);
        self.current += 1;
        index
    }

    pub(super) async fn ensure_selection(
        &mut self,
        index: usize,
        physical: usize,
        context: &crate::StreamOperatorContext<'_>,
        quantum: &mut super::columnar_quantum::Quantum,
    ) -> Result<()> {
        debug_assert!(
            matches!(self.times, Values::Inline { .. }) || self.workspace.is_some(),
            "prepaid admission metadata"
        );
        let segment = self.segments.get(index);
        if segment.range.is_empty()
            || segment.sparse_start.is_some()
            || physical == segment.first + segment.range.len()
        {
            return Ok(());
        }
        let start = self
            .indices
            .promote(segment.first, segment.range.len(), context, quantum)
            .await?;
        self.segments.get_mut(index).sparse_start = Some(start);
        Ok(())
    }

    pub(super) fn push_ready(
        &mut self,
        index: usize,
        physical: usize,
        time: EventTime,
        retain: bool,
    ) {
        let segment = self.segments.get_mut(index);
        if segment.range.is_empty() {
            segment.first = physical;
        }
        if segment.sparse_start.is_some() {
            self.indices.push(physical);
        } else {
            assert_eq!(
                physical,
                segment.first + segment.range.len(),
                "prepared dense selection"
            );
        }
        segment.range.end += 1;
        self.times.push(time.as_micros());
        self.retained.push(retain);
        self.len += 1;
    }

    pub(super) fn push_block(
        &mut self,
        index: usize,
        start: usize,
        offsets: Range<usize>,
        masks: &super::admission_masks::AdmissionMasks,
    ) {
        let segment = self.segments.get_mut(index);
        let physical = start + offsets.start;
        if segment.range.is_empty() {
            segment.first = physical;
        }
        if segment.sparse_start.is_some() {
            for offset in offsets.clone() {
                self.indices.push(start + offset);
            }
        } else {
            assert_eq!(
                physical,
                segment.first + segment.range.len(),
                "prepared dense selection"
            );
        }
        let length = offsets.len();
        segment.range.end += length;
        self.retained
            .extend_bits(masks.retained_bits(offsets.clone()), length);
        self.times
            .extend(offsets.map(|offset| masks.admitted_time(offset).as_micros()));
        self.len += length;
    }

    pub(super) fn push_clean_bulk(&mut self, index: usize, times: &[i64], retain: bool) {
        let length = times.len();
        if length == 0 {
            return;
        }
        let segment = self.segments.get_mut(index);
        assert!(segment.range.is_empty() && segment.sparse_start.is_none());
        segment.first = 0;
        segment.range.end += length;
        self.retained.extend_constant(retain, length);
        self.times.extend_from_slice(times);
        self.len += length;
    }

    #[inline]
    fn segment_index(&self, position: usize) -> usize {
        assert!(position < self.len);
        if self.current == 1 {
            #[cfg(test)]
            super::note_join_work(|work| work.admission_segment_lookups += 1);
            return 0;
        }
        let mut start = 0;
        let mut end = self.current;
        while start < end {
            #[cfg(test)]
            super::note_join_work(|work| work.admission_segment_lookups += 1);
            let middle = start + (end - start) / 2;
            if self.segments.get(middle).range.end <= position {
                start = middle + 1;
            } else {
                end = middle;
            }
        }
        start
    }

    fn physical(&self, segment: &Segment, ordinal: usize) -> usize {
        segment.sparse_start.map_or_else(
            || segment.first + ordinal - segment.range.start,
            |start| self.indices.get(start + ordinal - segment.range.start),
        )
    }

    #[inline]
    pub(super) fn row(&self, position: usize) -> AdmittedRef<'_> {
        self.view(position).row(position)
    }

    fn view(&self, position: usize) -> GroupView<'_> {
        GroupView {
            batch: self,
            segment: self.segments.get(self.segment_index(position)),
        }
    }

    #[inline]
    #[cfg(test)]
    fn cursor_view(&self, index: usize, cursor: &mut Option<usize>) -> GroupView<'_> {
        assert!(index < self.len);
        let segment = match *cursor {
            Some(mut segment) if index >= self.segments.get(segment).range.start => {
                while self.segments.get(segment).range.end <= index {
                    segment += 1;
                    #[cfg(test)]
                    super::note_join_work(|work| work.admission_segment_lookups += 1);
                }
                segment
            }
            _ => self.segment_index(index),
        };
        *cursor = Some(segment);
        GroupView {
            batch: self,
            segment: self.segments.get(segment),
        }
    }

    #[cfg(test)]
    pub(super) fn group_range(&self, index: usize) -> Range<usize> {
        self.segments.get(index).range.clone()
    }

    #[cfg(test)]
    pub(super) fn record_count(&self) -> usize {
        self.segments.len()
    }

    #[cfg(test)]
    pub(super) fn replace(&mut self, index: usize, payload: RowPayload) {
        let segment = self.segments.get_mut(index);
        segment.payload_base = Some(payload.offset());
        segment.payload = Some(payload);
        self.release_table();
    }

    /// Installs a zero-copy projected parent indexed by physical row. The
    /// group keeps no retained row, so nothing enters state from it and the
    /// projected columns can share the incoming buffers.
    #[cfg(test)]
    pub(super) fn replace_view(&mut self, index: usize, parent: Arc<RecordBatch>) {
        let segment = self.segments.get_mut(index);
        segment.payload_base = None;
        segment.payload = Some(RowPayload::Rowed { parent, row: 0 });
        self.release_table();
    }

    #[cfg(test)]
    pub(super) fn projection_is_view(&self, index: usize) -> bool {
        let segment = self.segments.get(index);
        segment.payload_base.is_none()
            && matches!(segment.payload.as_ref(), Some(RowPayload::Rowed { .. }))
    }

    pub(super) fn complete_record(&mut self) {
        self.release_table();
    }

    fn release_table(&mut self) {
        if self.current < self.total_records {
            return;
        }
        #[cfg(test)]
        let borrowed = (0..self.segments.len()).any(|index| {
            let segment = self.segments.get(index);
            !segment.range.is_empty() && segment.payload.is_none()
        });
        #[cfg(not(test))]
        let borrowed = true;
        if !borrowed {
            self.table = None;
        }
    }

    #[cfg(test)]
    pub(super) fn prepare_retained_parents(&mut self) {
        for index in 0..self.segments.len() {
            let segment = self.segments.get_mut(index);
            let retained = self.retained.any(segment.range.clone());
            if !retained || segment.payload.is_some() {
                continue;
            }
            let record = &self
                .table
                .as_ref()
                .expect("temporary admission table")
                .batches()[segment.record];
            segment.payload = Some(RowPayload::Rowed {
                parent: Arc::new(record.clone()),
                row: 0,
            });
        }
        self.release_table();
    }

    #[cfg(test)]
    fn parent_bytes(&self) -> Result<usize> {
        let mut bytes = 0_usize;
        for index in 0..self.segments.len() {
            let segment = self.segments.get(index);
            if segment.range.is_empty() || segment.payload.is_some() {
                continue;
            }
            let record = &self.table.as_ref().expect("temporary table").batches()[segment.record];
            bytes = bytes
                .checked_add(record_parent_bytes(record)?)
                .ok_or_else(|| super::charge_overflow("Join parents"))?;
        }
        if bytes == 0 {
            return Ok(0);
        }
        parent_workspace_bytes(bytes)
    }

    #[cfg(test)]
    pub(super) fn detach(&mut self, operator: &mut StreamJoinOperator) -> Result<bool> {
        let bytes = self.parent_bytes()?;
        if bytes == 0 {
            self.release_table();
            return Ok(true);
        }
        let Some(credit) = operator.optional_credit(bytes)? else {
            return Ok(false);
        };
        for index in 0..self.segments.len() {
            let segment = self.segments.get_mut(index);
            if segment.range.is_empty() || segment.payload.is_some() {
                continue;
            }
            let record = &self.table.as_ref().expect("temporary table").batches()[segment.record];
            segment.payload = Some(RowPayload::Rowed {
                parent: Arc::new(record.clone()),
                row: 0,
            });
        }
        self.parents = Some(credit);
        self.release_table();
        Ok(true)
    }
}

#[cfg(test)]
fn record_parent_bytes(record: &RecordBatch) -> Result<usize> {
    record
        .num_columns()
        .checked_mul(size_of::<ArrayRef>())
        .and_then(|columns| columns.checked_add(size_of::<RecordBatch>() + 2 * size_of::<usize>()))
        .ok_or_else(|| super::charge_overflow("Join parents"))
}

#[cfg(test)]
fn parent_workspace_bytes(bytes: usize) -> Result<usize> {
    let control = super::columnar_quantum::reservation_control()
        .ok_or_else(|| super::charge_overflow("Join parents"))?;
    bytes
        .checked_add(control)
        .ok_or_else(|| super::charge_overflow("Join parents"))
}

fn reserve_metadata(
    operator: &mut StreamJoinOperator,
    rows: usize,
    records: usize,
    inline: bool,
) -> Result<Option<MemoryReservation>> {
    if inline {
        return Ok(None);
    }
    let bytes = workspace_bytes(rows, records)
        .ok_or_else(|| operator_error(&operator.name, "Join admission workspace size overflow"))?;
    operator.optional_credit(bytes)?.map(Some).ok_or_else(|| {
        operator_error(
            &operator.name,
            "Join admission workspace credit admission failed",
        )
    })
}

fn workspace_bytes(rows: usize, records: usize) -> Option<usize> {
    let segments = if records > INLINE_RECORDS {
        records.checked_mul(size_of::<Segment>())?
    } else {
        0
    };
    metadata::metadata_bytes(rows)?
        .checked_add(segments)?
        .checked_add(super::columnar_quantum::reservation_control()?)
}

#[derive(Clone, Copy)]
pub(super) enum PayloadRef<'a> {
    Record(&'a RecordBatch, usize),
    #[cfg(test)]
    Payload(&'a RowPayload, usize),
}

impl<'a> PayloadRef<'a> {
    pub(super) fn columns(self) -> &'a [ArrayRef] {
        match self {
            Self::Record(record, _) => record.columns(),
            #[cfg(test)]
            Self::Payload(payload, _) => payload.columns(),
        }
    }
    #[cfg(test)]
    pub(super) fn shared_columns(self) -> Option<&'a [ArrayRef]> {
        match self {
            Self::Record(record, _) => Some(record.columns()),
            Self::Payload(payload, _) => payload.shared_columns(),
        }
    }
    pub(super) fn schema_ref(self) -> &'a SchemaRef {
        match self {
            Self::Record(record, _) => record.schema_ref(),
            #[cfg(test)]
            Self::Payload(payload, _) => payload.schema_ref(),
        }
    }
    pub(super) fn offset(self) -> usize {
        match self {
            Self::Record(_, row) => row,
            #[cfg(test)]
            Self::Payload(_, row) => row,
        }
    }
    pub(super) fn column(self, index: usize) -> &'a ArrayRef {
        &self.columns()[index]
    }
    #[cfg(test)]
    pub(super) fn num_columns(self) -> usize {
        self.columns().len()
    }
    #[cfg(test)]
    pub(super) fn view(self) -> RecordBatch {
        #[cfg(test)]
        super::note_join_work(|work| work.output_row_batch_views += 1);
        RecordBatch::try_new_with_options(
            Arc::clone(self.schema_ref()),
            self.columns()
                .iter()
                .map(|column| column.slice(self.offset(), 1))
                .collect(),
            &datafusion::arrow::record_batch::RecordBatchOptions::new().with_row_count(Some(1)),
        )
        .expect("validated payload position")
    }
    #[cfg(test)]
    pub(super) fn mark_live(self, dense: usize) {
        if let Self::Payload(payload, offset) = self {
            payload.mark_live_at(offset, dense);
        }
    }
    #[cfg(test)]
    pub(super) fn owned(self) -> RowPayload {
        self.owner()
            .expect("prepared admission parent")
            .with_offset(self.offset())
    }
    #[cfg(test)]
    pub(super) fn owner(self) -> Option<&'a RowPayload> {
        match self {
            Self::Record(..) => None,
            Self::Payload(payload, _) => Some(payload),
        }
    }
    #[cfg(test)]
    pub(super) fn funded_owner(self) -> Option<(usize, usize)> {
        self.owner().and_then(RowPayload::funded_owner)
    }
    #[cfg(test)]
    pub(super) fn owner_count(self) -> usize {
        match self.owner() {
            Some(RowPayload::Rowed { parent, .. }) => Arc::strong_count(parent),
            Some(RowPayload::Shared { chunk, .. }) => Arc::strong_count(chunk),
            Some(RowPayload::RestoredV2 { chunk, .. }) => Arc::strong_count(chunk),
            _ => 0,
        }
    }
}

#[cfg(test)]
impl<'a> From<&'a RowPayload> for PayloadRef<'a> {
    fn from(payload: &'a RowPayload) -> Self {
        Self::Payload(payload, payload.offset())
    }
}

pub(super) struct AdmittedRef<'a> {
    pub(super) record: PayloadRef<'a>,
    #[cfg(test)]
    pub(super) event_time: EventTime,
    pub(super) row_id: u64,
    pub(super) retain: bool,
}

pub(super) trait AdmittedRows: Sync {
    fn group_view(&self, _position: usize) -> Option<GroupView<'_>> {
        None
    }
    fn len(&self) -> usize;
    fn row(&self, index: usize) -> AdmittedRef<'_>;
    #[cfg(test)]
    fn cursor_row(&self, index: usize, _segment: &mut Option<usize>) -> AdmittedRef<'_> {
        self.row(index)
    }
    /// Payload at a logical admitted position, without requiring row metadata.
    #[cfg(test)]
    fn payload(&self, index: usize) -> PayloadRef<'_> {
        self.row(index).record
    }
    #[cfg(test)]
    fn cursor_payload(&self, index: usize, _segment: &mut Option<usize>) -> PayloadRef<'_> {
        self.payload(index)
    }
    /// Event time at a logical admitted position, independent of payload offsets.
    #[cfg(test)]
    fn event_time(&self, index: usize) -> EventTime {
        self.row(index).event_time
    }
    #[cfg(test)]
    fn group_end(&self, start: usize) -> usize;
    #[cfg(test)]
    fn source_index(&self, index: usize) -> usize;
    /// Retained bits for a window of at most 64 rows starting at `start`;
    /// bit `i` marks the row at `start + i`.
    #[cfg(test)]
    fn retained_bits(&self, start: usize, length: usize) -> u64 {
        debug_assert!(length <= 64);
        (0..length).fold(0, |bits, offset| {
            bits | (u64::from(self.row(start + offset).retain) << offset)
        })
    }
    #[cfg(test)]
    fn any_retained(&self, range: Range<usize>) -> bool {
        (range.start..range.end).any(|index| self.row(index).retain)
    }
    #[cfg(test)]
    fn dense_key_range(&self, _range: Range<usize>) -> Option<Range<usize>> {
        None
    }
    /// why: key identity reads only (offset, retain), so a group can resolve
    /// its segment once instead of re-walking `row` per row
    #[cfg(test)]
    fn key_offsets(
        &self,
        range: Range<usize>,
    ) -> Box<dyn Iterator<Item = (usize, bool)> + Send + '_> {
        Box::new(range.map(|index| {
            let row = self.row(index);
            (row.record.offset(), row.retain)
        }))
    }
}

impl AdmittedRows for AdmittedBatch {
    fn group_view(&self, position: usize) -> Option<GroupView<'_>> {
        Some(self.view(position))
    }
    fn len(&self) -> usize {
        self.len
    }
    fn row(&self, index: usize) -> AdmittedRef<'_> {
        self.row(index)
    }
    #[cfg(test)]
    fn cursor_row(&self, index: usize, cursor: &mut Option<usize>) -> AdmittedRef<'_> {
        self.cursor_view(index, cursor).row(index)
    }
    #[cfg(test)]
    fn payload(&self, index: usize) -> PayloadRef<'_> {
        self.view(index).payload(index)
    }
    #[cfg(test)]
    fn cursor_payload(&self, index: usize, cursor: &mut Option<usize>) -> PayloadRef<'_> {
        self.cursor_view(index, cursor).payload(index)
    }
    #[cfg(test)]
    fn event_time(&self, index: usize) -> EventTime {
        assert!(index < self.len);
        EventTime::from_micros(self.times.get(index))
    }
    #[cfg(test)]
    fn group_end(&self, start: usize) -> usize {
        self.segments.get(self.segment_index(start)).range.end
    }
    #[cfg(test)]
    fn source_index(&self, index: usize) -> usize {
        let segment = self.segments.get(self.segment_index(index));
        segment.source_base + self.physical(segment, index)
    }
    #[cfg(test)]
    fn retained_bits(&self, start: usize, length: usize) -> u64 {
        self.retained.bits(start, length)
    }
    #[cfg(test)]
    fn any_retained(&self, range: Range<usize>) -> bool {
        self.retained.any(range)
    }
    #[cfg(test)]
    fn dense_key_range(&self, range: Range<usize>) -> Option<Range<usize>> {
        if range.is_empty() {
            return None;
        }
        let segment = self.segments.get(self.segment_index(range.start));
        if range.end > segment.range.end {
            return None;
        }
        let first = match segment.payload_base {
            Some(base) => base,
            None if segment.sparse_start.is_none() => segment.first,
            None => return None,
        };
        let start = first.checked_add(range.start - segment.range.start)?;
        Some(start..start.checked_add(range.len())?)
    }
    #[cfg(test)]
    fn key_offsets(
        &self,
        range: Range<usize>,
    ) -> Box<dyn Iterator<Item = (usize, bool)> + Send + '_> {
        if range.is_empty() {
            return Box::new(std::iter::empty());
        }
        let segment = self.segments.get(self.segment_index(range.start));
        let base = segment.range.start;
        let dense = segment.first;
        let sparse = segment.sparse_start;
        let payload = segment.payload_base;
        Box::new(range.map(move |position| {
            let ordinal = position - base;
            let physical = sparse.map_or_else(
                || dense + ordinal,
                |start| self.indices.get(start + ordinal),
            );
            let offset = payload.map_or(physical, |origin| origin + ordinal);
            (offset, self.retained.get(position))
        }))
    }
}

impl dyn AdmittedRows + '_ {
    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub(super) fn iter(&self) -> RowIter<'_> {
        RowIter::new(self, 0..self.len())
    }
    #[cfg(test)]
    pub(super) fn cursor(&self) -> AdmittedCursor<'_> {
        AdmittedCursor {
            rows: self,
            segment: None,
        }
    }
    #[cfg(test)]
    pub(super) fn groups(&self) -> GroupIter<'_> {
        GroupIter {
            rows: self,
            next: 0,
        }
    }
}

#[cfg(test)]
pub(super) struct AdmittedCursor<'a> {
    rows: &'a dyn AdmittedRows,
    segment: Option<usize>,
}

#[cfg(test)]
impl<'a> AdmittedCursor<'a> {
    pub(super) fn row(&mut self, index: usize) -> AdmittedRef<'a> {
        self.rows.cursor_row(index, &mut self.segment)
    }
    pub(super) fn payload(&mut self, index: usize) -> PayloadRef<'a> {
        self.rows.cursor_payload(index, &mut self.segment)
    }
}

pub(super) struct RowIter<'a> {
    rows: &'a dyn AdmittedRows,
    #[cfg(feature = "benchmark-internals")]
    visits: Option<&'a mut usize>,
    range: Range<usize>,
    view: Option<GroupView<'a>>,
}
impl<'a> RowIter<'a> {
    fn new(rows: &'a dyn AdmittedRows, range: Range<usize>) -> Self {
        Self {
            rows,
            #[cfg(feature = "benchmark-internals")]
            visits: None,
            range,
            view: None,
        }
    }
    #[cfg(feature = "benchmark-internals")]
    pub(super) fn count_visits(mut self, visits: Option<&'a mut usize>) -> Self {
        self.visits = visits;
        self
    }

    fn row(&mut self, position: usize) -> AdmittedRef<'a> {
        #[cfg(feature = "benchmark-internals")]
        if let Some(visits) = self.visits.as_deref_mut() {
            *visits = visits.saturating_add(1);
        }
        if !self.view.is_some_and(|view| view.contains(position)) {
            self.view = self.rows.group_view(position);
        }
        self.view
            .map_or_else(|| self.rows.row(position), |view| view.row(position))
    }
}
impl<'a> Iterator for RowIter<'a> {
    type Item = AdmittedRef<'a>;
    fn next(&mut self) -> Option<Self::Item> {
        self.range.next().map(|index| self.row(index))
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.range.size_hint()
    }
}
impl ExactSizeIterator for RowIter<'_> {}
impl DoubleEndedIterator for RowIter<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.range.next_back().map(|index| self.row(index))
    }
}
impl<'a> IntoIterator for &'a AdmittedBatch {
    type Item = AdmittedRef<'a>;
    type IntoIter = RowIter<'a>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
impl<'a> IntoIterator for &'a dyn AdmittedRows {
    type Item = AdmittedRef<'a>;
    type IntoIter = RowIter<'a>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[cfg(test)]
#[derive(Clone, Copy)]
pub(super) struct AdmittedGroup<'a> {
    rows: &'a dyn AdmittedRows,
    start: usize,
    end: usize,
    #[cfg(test)]
    view: Option<GroupView<'a>>,
}
#[cfg(test)]
impl<'a> AdmittedGroup<'a> {
    pub(super) fn new(rows: &'a dyn AdmittedRows, range: Range<usize>) -> Self {
        Self {
            rows,
            start: range.start,
            end: range.end,
            view: (!range.is_empty())
                .then(|| rows.group_view(range.start))
                .flatten(),
        }
    }
    pub(super) fn len(&self) -> usize {
        self.end - self.start
    }
    pub(super) fn row(&self, index: usize) -> AdmittedRef<'a> {
        self.view.map_or_else(
            || self.rows.row(self.start + index),
            |view| view.row(self.start + index),
        )
    }
    pub(super) fn source_indices(&self) -> impl Iterator<Item = usize> + '_ {
        (self.start..self.end).map(|position| {
            self.view.map_or_else(
                || self.rows.source_index(position),
                |view| view.source_index(position),
            )
        })
    }
    pub(super) fn iter(&self) -> RowIter<'a> {
        RowIter {
            view: self.view,
            ..RowIter::new(self.rows, self.start..self.end)
        }
    }
    pub(super) fn key_offsets(&self) -> Box<dyn Iterator<Item = (usize, bool)> + Send + '_> {
        self.rows.key_offsets(self.start..self.end)
    }
    pub(super) fn block(&self, start: usize, end: usize) -> AdmittedGroup<'a> {
        Self {
            rows: self.rows,
            start: self.start + start,
            end: self.start + end,
            view: self.view,
        }
    }
    pub(super) fn retained_bits(&self, start: usize, length: usize) -> u64 {
        self.rows.retained_bits(self.start + start, length)
    }
    pub(super) fn any_retained(&self) -> bool {
        self.rows.any_retained(self.start..self.end)
    }
    pub(super) fn dense_key_range(&self) -> Option<Range<usize>> {
        self.rows.dense_key_range(self.start..self.end)
    }
}
#[cfg(test)]
pub(super) struct GroupIter<'a> {
    rows: &'a dyn AdmittedRows,
    next: usize,
}
#[cfg(test)]
impl<'a> Iterator for GroupIter<'a> {
    type Item = AdmittedGroup<'a>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.next == self.rows.len() {
            return None;
        }
        let view = self.rows.group_view(self.next);
        let end = view.map_or_else(
            || self.rows.group_end(self.next),
            |view| view.segment.range.end,
        );
        let group = AdmittedGroup {
            rows: self.rows,
            start: self.next,
            end,
            view,
        };
        self.next = end;
        Some(group)
    }
}

#[cfg(test)]
impl AdmittedRows for Vec<AdmittedRow> {
    fn len(&self) -> usize {
        Vec::len(self)
    }
    fn row(&self, index: usize) -> AdmittedRef<'_> {
        let row = &self[index];
        AdmittedRef {
            record: (&row.record).into(),
            event_time: row.event_time,
            row_id: row.row_id,
            retain: row.retain,
        }
    }
    #[cfg(test)]
    fn group_end(&self, start: usize) -> usize {
        let columns = self[start].record.columns();
        (start + 1..self.len())
            .find(|&index| !std::ptr::eq(columns, self[index].record.columns()))
            .unwrap_or(self.len())
    }
    #[cfg(test)]
    fn source_index(&self, index: usize) -> usize {
        index
    }
}

#[cfg(test)]
mod fixtures {
    use super::super::AdmittedRow;
    use super::*;
    impl<const N: usize> AdmittedRows for [AdmittedRow; N] {
        fn len(&self) -> usize {
            N
        }
        fn row(&self, index: usize) -> AdmittedRef<'_> {
            let row = &self[index];
            AdmittedRef {
                record: (&row.record).into(),
                event_time: row.event_time,
                row_id: row.row_id,
                retain: row.retain,
            }
        }
        #[cfg(test)]
        fn group_end(&self, start: usize) -> usize {
            start + 1
        }
        #[cfg(test)]
        fn source_index(&self, index: usize) -> usize {
            index
        }
    }
    impl AdmittedBatch {
        pub(in crate::operator::join) fn push_fixture(&mut self, row: AdmittedRow) {
            let mut rows = self
                .iter()
                .map(|row| AdmittedRow {
                    record: row.record.owned(),
                    event_time: row.event_time,
                    row_id: row.row_id,
                    retain: row.retain,
                })
                .collect::<Vec<_>>();
            rows.push(row);
            *self = rows.into();
        }
    }
    impl From<Vec<AdmittedRow>> for AdmittedBatch {
        fn from(rows: Vec<AdmittedRow>) -> Self {
            let count = rows.len();
            let mut batch = Self {
                segments: Segments::new(count),
                indices: SparseIndices::new(count, count <= INLINE_ROWS),
                times: Values::new(count, count <= INLINE_ROWS),
                retained: RetainBits::new(count, count <= INLINE_ROWS),
                ..Self::default()
            };
            for (index, row) in rows.into_iter().enumerate() {
                let offset = row.record.offset();
                let mut segment = Segment::new(index, index);
                segment.row_id_base = row.row_id;
                segment.range = index..index;
                segment.payload = Some(row.record);
                segment.payload_base = Some(offset);
                batch.segments.push(segment);
                batch.push_ready(index, 0, row.event_time, row.retain);
            }
            batch.current = batch.segments.len();
            batch.total_records = batch.current;
            batch
        }
    }
}
