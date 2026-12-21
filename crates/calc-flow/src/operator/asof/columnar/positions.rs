//! Compact owned, shared, and zero-allocation strided row-locator columns.

use super::RowLocator;
use std::{cmp::Ordering, ops::Range, sync::Arc};

/// Arithmetic progression of row locators within one run: `start + i * stride`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct StridedRun {
    pub(super) run: u64,
    pub(super) start: u32,
    pub(super) stride: u32,
    pub(super) len: u32,
}

impl StridedRun {
    pub(super) fn new(run: u64, start: usize, stride: usize, len: usize) -> Self {
        Self {
            run,
            start: u32::try_from(start).expect("ASOF strided start fits u32"),
            stride: u32::try_from(stride).expect("ASOF strided stride fits u32"),
            len: u32::try_from(len).expect("ASOF strided len fits u32"),
        }
    }

    #[inline]
    pub(super) const fn len(self) -> usize {
        self.len as usize
    }

    #[inline]
    pub(super) fn index(self, offset: usize) -> RowLocator {
        let offset = u32::try_from(offset).expect("ASOF strided offset fits u32");
        RowLocator {
            run: self.run,
            row: self.start + offset * self.stride,
        }
    }

    #[inline]
    pub(super) fn slice(self, range: Range<usize>) -> Self {
        debug_assert!(range.end <= self.len as usize);
        let start_offset = u32::try_from(range.start).expect("ASOF strided start fits u32");
        Self {
            run: self.run,
            start: self.start + start_offset * self.stride,
            stride: self.stride,
            len: u32::try_from(range.len()).expect("ASOF strided slice fits u32"),
        }
    }

    pub(super) fn to_vec(self) -> Vec<RowLocator> {
        (0..self.len)
            .map(|offset| RowLocator {
                run: self.run,
                row: self.start + offset * self.stride,
            })
            .collect()
    }
}

/// Borrowed view over a contiguous slice or a virtual strided run.
#[derive(Clone, Copy)]
pub(super) enum LocatorSlice<'a> {
    Slice(&'a [RowLocator]),
    Strided(StridedRun),
}

impl<'a> LocatorSlice<'a> {
    #[inline]
    pub(super) const fn len(self) -> usize {
        match self {
            Self::Slice(rows) => rows.len(),
            Self::Strided(run) => run.len(),
        }
    }

    #[inline]
    pub(super) const fn is_empty(self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub(super) fn get(self, index: usize) -> Option<RowLocator> {
        if index >= self.len() {
            return None;
        }
        Some(self.index(index))
    }

    #[inline]
    pub(super) fn index(self, index: usize) -> RowLocator {
        match self {
            Self::Slice(rows) => rows[index],
            Self::Strided(run) => run.index(index),
        }
    }

    #[inline]
    pub(super) fn first(self) -> Option<RowLocator> {
        self.get(0)
    }

    #[inline]
    pub(super) fn last(self) -> Option<RowLocator> {
        self.len().checked_sub(1).map(|idx| self.index(idx))
    }

    #[inline]
    pub(super) fn slice(self, range: Range<usize>) -> Self {
        match self {
            Self::Slice(rows) => Self::Slice(&rows[range]),
            Self::Strided(run) => Self::Strided(run.slice(range)),
        }
    }

    pub(super) fn partition_point(self, mut pred: impl FnMut(RowLocator) -> bool) -> usize {
        match self {
            Self::Slice(rows) => rows.partition_point(|&locator| pred(locator)),
            Self::Strided(run) => strided_partition_point(run, pred),
        }
    }

    pub(super) fn binary_search_by(
        self,
        mut compare: impl FnMut(RowLocator) -> Ordering,
    ) -> Result<usize, usize> {
        match self {
            Self::Slice(rows) => rows.binary_search_by(|&locator| compare(locator)),
            Self::Strided(run) => strided_binary_search(run, compare),
        }
    }

    pub(super) fn starts_with(self, prefix: &[RowLocator]) -> bool {
        match self {
            Self::Slice(rows) => rows.starts_with(prefix),
            Self::Strided(run) => {
                prefix.len() <= run.len()
                    && prefix
                        .iter()
                        .enumerate()
                        .all(|(idx, &locator)| run.index(idx) == locator)
            }
        }
    }

    pub(super) fn is_contiguous_from_zero(self, run_id: u64, count: usize) -> bool {
        match self {
            Self::Strided(run) => {
                run.run == run_id && run.start == 0 && run.stride == 1 && run.len() == count
            }
            Self::Slice(rows) => slice_is_contiguous_from_zero(rows, run_id, count),
        }
    }

    pub(super) fn to_vec(self) -> Vec<RowLocator> {
        match self {
            Self::Slice(rows) => rows.to_vec(),
            Self::Strided(run) => run.to_vec(),
        }
    }

    pub(super) fn iter(self) -> LocatorIter<'a> {
        LocatorIter {
            slice: self,
            cursor: 0,
        }
    }
}

#[derive(Clone)]
pub(super) struct LocatorIter<'a> {
    slice: LocatorSlice<'a>,
    cursor: usize,
}

impl Iterator for LocatorIter<'_> {
    type Item = RowLocator;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let item = self.slice.get(self.cursor)?;
        self.cursor += 1;
        Some(item)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.slice.len() - self.cursor;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for LocatorIter<'_> {}

fn slice_is_contiguous_from_zero(rows: &[RowLocator], run_id: u64, count: usize) -> bool {
    rows.len() == count
        && rows
            .iter()
            .enumerate()
            .all(|(row, locator)| locator.run == run_id && locator.row as usize == row)
}

fn strided_partition_point(run: StridedRun, mut pred: impl FnMut(RowLocator) -> bool) -> usize {
    let mut left = 0usize;
    let mut size = run.len();
    while size > 0 {
        let half = size / 2;
        let mid = left + half;
        if pred(run.index(mid)) {
            left = mid + 1;
            size -= half + 1;
        } else {
            size = half;
        }
    }
    left
}

fn strided_binary_search(
    run: StridedRun,
    mut compare: impl FnMut(RowLocator) -> Ordering,
) -> Result<usize, usize> {
    let mut left = 0usize;
    let mut size = run.len();
    while size > 0 {
        let half = size / 2;
        let mid = left + half;
        match compare(run.index(mid)) {
            Ordering::Equal => return Ok(mid),
            Ordering::Less => {
                left = mid + 1;
                size -= half + 1;
            }
            Ordering::Greater => size = half,
        }
    }
    Err(left)
}

/// Owned, shared, or strided storage for one per-key or pending locator column.
pub(super) enum Positions {
    Owned(Vec<RowLocator>),
    Shared(Arc<Vec<RowLocator>>),
    Strided(StridedRun),
}

impl Default for Positions {
    fn default() -> Self {
        Self::Owned(Vec::new())
    }
}

impl Positions {
    fn len(&self) -> usize {
        match self {
            Self::Owned(values) => values.len(),
            Self::Shared(values) => values.len(),
            Self::Strided(run) => run.len(),
        }
    }

    fn capacity(&self) -> usize {
        match self {
            Self::Owned(values) => values.capacity(),
            Self::Shared(values) => values.capacity(),
            Self::Strided(run) => run.len(),
        }
    }

    pub(super) fn into_owned(self) -> Vec<RowLocator> {
        match self {
            Self::Owned(values) => values,
            Self::Shared(values) => Arc::unwrap_or_clone(values),
            Self::Strided(run) => run.to_vec(),
        }
    }
}

/// Read-only owned snapshot of a locator column for parallel probing.
pub(super) enum ProbePositions {
    Shared {
        values: Arc<Vec<RowLocator>>,
        head: usize,
    },
    Strided(StridedRun),
}

impl ProbePositions {
    #[inline]
    pub(super) fn view(&self) -> LocatorSlice<'_> {
        match self {
            Self::Shared { values, head } => LocatorSlice::Slice(&values[*head..]),
            Self::Strided(run) => LocatorSlice::Strided(*run),
        }
    }
}

#[derive(Default)]
pub(super) struct LocatorColumn {
    pub(super) positions: Positions,
    pub(super) head: usize,
}

impl LocatorColumn {
    pub(super) fn len(&self) -> usize {
        self.positions.len() - self.head
    }

    pub(super) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(super) fn view(&self) -> LocatorSlice<'_> {
        match &self.positions {
            Positions::Owned(values) => LocatorSlice::Slice(&values[self.head..]),
            Positions::Shared(values) => LocatorSlice::Slice(&values[self.head..]),
            Positions::Strided(run) => LocatorSlice::Strided(run.slice(self.head..run.len())),
        }
    }

    #[cfg(test)]
    pub(super) fn rows(&self) -> &[RowLocator] {
        match &self.positions {
            Positions::Owned(values) => &values[self.head..],
            Positions::Shared(values) => &values[self.head..],
            Positions::Strided(_) => panic!("strided locator column has no backing slice"),
        }
    }

    pub(super) fn first(&self) -> Option<RowLocator> {
        self.view().first()
    }

    pub(super) fn capacity_bytes(&self) -> usize {
        self.positions.capacity() * size_of::<RowLocator>()
    }

    pub(super) fn spare_bytes(&self) -> usize {
        (self.positions.capacity() - self.len()) * size_of::<RowLocator>()
    }

    pub(super) fn shares_storage(&self, other: &Self) -> bool {
        match (&self.positions, &other.positions) {
            (Positions::Shared(left), Positions::Shared(right)) => {
                Arc::ptr_eq(left, right) && self.head == other.head
            }
            (Positions::Strided(left), Positions::Strided(right)) => {
                left == right && self.head == other.head
            }
            _ => false,
        }
    }

    pub(super) fn probe_snapshot(&self) -> ProbePositions {
        match &self.positions {
            Positions::Shared(values) => ProbePositions::Shared {
                values: Arc::clone(values),
                head: self.head,
            },
            Positions::Strided(run) => ProbePositions::Strided(run.slice(self.head..run.len())),
            Positions::Owned(values) => ProbePositions::Shared {
                values: Arc::new(values[self.head..].to_vec()),
                head: 0,
            },
        }
    }

    pub(super) fn set_strided(&mut self, run: StridedRun) -> (usize, usize) {
        debug_assert!(self.is_empty());
        let before = self.capacity_bytes();
        self.positions = Positions::Strided(run);
        self.head = 0;
        (before, self.capacity_bytes())
    }

    pub(super) fn drop_prefix(&mut self, count: usize) -> (usize, usize) {
        let before = self.capacity_bytes();
        assert!(count <= self.len());
        self.head += count;
        if self.is_empty() {
            self.positions = Positions::default();
            self.head = 0;
        }
        (before, self.capacity_bytes())
    }

    pub(super) fn retain(&mut self, mut keep: impl FnMut(RowLocator) -> bool) -> (usize, usize) {
        let before = self.capacity_bytes();
        let mut values = std::mem::take(&mut self.positions).into_owned();
        values.drain(..self.head);
        values.retain(|&locator| keep(locator));
        self.positions = Positions::Owned(values.into_boxed_slice().into_vec());
        self.head = 0;
        (before, self.capacity_bytes())
    }

    pub(super) fn merge(
        &mut self,
        mut incoming: Vec<RowLocator>,
        incoming_sorted: bool,
        mut compare: impl FnMut(RowLocator, RowLocator) -> Ordering,
    ) -> (usize, usize) {
        let before = self.capacity_bytes();
        if incoming.is_empty() {
            return (before, before);
        }
        if !incoming_sorted {
            incoming.sort_unstable_by(|left, right| compare(*left, *right));
        }
        if self.is_empty() {
            // Projection charges the live length, excluding staging vector spare capacity.
            self.positions = Positions::Owned(incoming.into_boxed_slice().into_vec());
            self.head = 0;
            return (before, self.capacity_bytes());
        }
        let merged = merge_sorted_views(self.view(), &incoming, compare);
        self.positions = Positions::Owned(merged);
        self.head = 0;
        (before, self.capacity_bytes())
    }

    pub(super) fn restore_capacity(&mut self, bytes: u64) -> Option<()> {
        let capacity = usize::try_from(bytes).ok()?;
        if !capacity.is_multiple_of(size_of::<RowLocator>()) {
            return None;
        }
        let capacity = capacity / size_of::<RowLocator>();
        if capacity < self.len() {
            return None;
        }
        let mut values = Vec::with_capacity(capacity);
        values.extend(self.view().iter());
        self.positions = Positions::Owned(values);
        self.head = 0;
        Some(())
    }
}

fn merge_sorted_views(
    existing: LocatorSlice<'_>,
    incoming: &[RowLocator],
    mut compare: impl FnMut(RowLocator, RowLocator) -> Ordering,
) -> Vec<RowLocator> {
    let existing_len = existing.len();
    let mut merged = Vec::with_capacity(existing_len + incoming.len());
    let mut left = 0usize;
    let mut right = 0usize;
    if compare(existing.index(existing_len - 1), incoming[0]) != Ordering::Greater {
        merged.extend(existing.iter());
        left = existing_len;
    }
    while left < existing_len && right < incoming.len() {
        let existing_item = existing.index(left);
        if compare(existing_item, incoming[right]) == Ordering::Greater {
            merged.push(incoming[right]);
            right += 1;
        } else {
            merged.push(existing_item);
            left += 1;
        }
    }
    while left < existing_len {
        merged.push(existing.index(left));
        left += 1;
    }
    merged.extend_from_slice(&incoming[right..]);
    merged
}
