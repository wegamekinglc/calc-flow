use super::{
    AlignedRuns, RowLocator, Selection,
    compact::compact_accepted,
    parallel::{LeftProbeRun, ProbeSnapshot},
    positions::{LocatorColumn, LocatorSlice, Positions, StridedRun},
    run::{Run, RunGroups, SequenceColumn},
};
use crate::operator::asof::{
    AsofJoinSide, StreamAsofJoinSpec,
    admission::{self, PeriodicHint},
    arrow_error, reason,
};
use crate::operator::keyed::{GroupId, KeySchema, KeyStore, MORSEL_ROWS, VARIABLE_STEP_BYTES};
use crate::{Result, StreamingFailureReason};
use datafusion::arrow::{
    array::{Array, ArrayRef, StringArray},
    buffer::BooleanBuffer,
    compute::{SortColumn, lexsort_to_indices},
    datatypes::SchemaRef,
    record_batch::RecordBatch,
};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use std::{
    borrow::Cow,
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

#[cfg(test)]
thread_local! {
    pub(super) static PENDING_COMPARISONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static INDEX_IDENTITY_COMPARISONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static ADMISSION_IDENTITY_COMPARISONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static PROJECTED_GROUP_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static PROJECTED_COUNT_UPDATES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static COMMITTED_ROW_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static RETIRE_RUN_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static RETIRED_IDENTITY_LOCATORS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static BULK_IDENTITY_RUN_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static PREFIX_BUCKET_VISITS: std::cell::Cell<[usize; 2]> = const { std::cell::Cell::new([0; 2]) };
    static FINALITY_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SELECTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static LATEST_BINARY_SEARCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static CANDIDATE_TIME_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn count_prefix_bucket_visit(axis: usize) {
    let mut visits = PREFIX_BUCKET_VISITS.get();
    visits[axis] += 1;
    PREFIX_BUCKET_VISITS.set(visits);
}

#[cfg(test)]
pub(in crate::operator::asof) fn take_finality_probes() -> usize {
    FINALITY_PROBES.with(|count| count.replace(0))
}

#[cfg(test)]
pub(in crate::operator::asof) fn take_selections() -> usize {
    SELECTIONS.with(|count| count.replace(0))
}

#[cfg(test)]
pub(super) fn record_selection() {
    SELECTIONS.with(|count| count.set(count.get() + 1));
}

#[cfg(test)]
pub(in crate::operator::asof) fn take_latest_binary_searches() -> usize {
    LATEST_BINARY_SEARCHES.with(|count| count.replace(0))
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(in crate::operator::asof) struct EvictionSummary {
    pub(in crate::operator::asof) payloads: u64,
    pub(in crate::operator::asof) identities: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub(in crate::operator::asof) struct Progress {
    pub(in crate::operator::asof) left_watermark: Option<i64>,
    pub(in crate::operator::asof) right_watermark: Option<i64>,
    pub(in crate::operator::asof) left_ended: bool,
    pub(in crate::operator::asof) right_ended: bool,
}

#[derive(Clone, Copy)]
struct RightExpiry {
    identity_next: i128,
    payload_next: i128,
}

impl RightExpiry {
    const UNKNOWN: Self = Self {
        identity_next: i128::MIN,
        payload_next: i128::MIN,
    };
    const EMPTY: Self = Self {
        identity_next: i128::MAX,
        payload_next: i128::MAX,
    };
}

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct IndexCapacities {
    pub(super) pending: u64,
    pub(super) left: Vec<u64>,
    pub(super) right_payloads: Vec<u64>,
    pub(super) right_identities: Vec<u64>,
}

enum IncomingIndexRows<'a> {
    Fresh,
    Restored {
        payloads: &'a [RowLocator],
        identities: &'a [RowLocator],
    },
}

impl IncomingIndexRows<'_> {
    fn group_counts(&self, run: &Run) -> BTreeMap<usize, [usize; 2]> {
        let mut counts = BTreeMap::<usize, [usize; 2]>::new();
        let mut count = |group: GroupId, column: usize| {
            #[cfg(test)]
            PROJECTED_GROUP_VISITS.set(PROJECTED_GROUP_VISITS.get() + 1);
            let entry = counts.entry(group.index()).or_default();
            #[cfg(test)]
            PROJECTED_COUNT_UPDATES.set(PROJECTED_COUNT_UPDATES.get() + 1);
            entry[column] += 1;
        };
        match self {
            Self::Fresh => {
                for group in run.groups().iter() {
                    count(group, 0);
                }
            }
            Self::Restored {
                payloads,
                identities,
            } => {
                for &locator in *payloads {
                    count(run.group(locator), 0);
                }
                for &locator in *identities {
                    count(run.group(locator), 1);
                }
            }
        }
        counts
    }
}

enum LeftKeyOrder {
    TypedRank,
    GroupId,
}

impl LeftKeyOrder {
    fn matches_ranks(self, ranks: &[u32]) -> bool {
        matches!(self, Self::TypedRank) || ranks.is_sorted()
    }
}

struct PreparedRun {
    run: Run,
    workspace: MemoryReservation,
    run_id: u64,
    next_run: u64,
}

#[derive(Default)]
struct RightBucket {
    payloads: LocatorColumn,
    identities: LocatorColumn,
}

impl RightBucket {
    fn can_share(&self, incoming: usize) -> bool {
        // A few rows would save less than the Arc and Vec headers cost.
        if self.payloads.is_empty() && self.identities.is_empty() {
            return incoming >= 4;
        }
        // A watermark may have retired different prefixes of the same array.
        self.payloads.shares_storage(&self.identities)
    }

    fn set_strided(&mut self, run: StridedRun) -> (usize, usize) {
        debug_assert!(self.payloads.is_empty() && self.identities.is_empty());
        let (before_p, after_p) = self.payloads.set_strided(run);
        let (before_i, after_i) = self.identities.set_strided(run);
        (before_p + before_i, after_p + after_i)
    }

    fn merge_fresh(
        &mut self,
        rows: Vec<RowLocator>,
        ordered: bool,
        mut compare: impl FnMut(RowLocator, RowLocator) -> Ordering,
    ) -> (usize, usize) {
        // Charge both logical capacities even when their storage is shared.
        let before = self.payloads.capacity_bytes() + self.identities.capacity_bytes();
        if self.can_share(rows.len()) {
            self.payloads.merge(rows, ordered, compare);
            let merged = std::mem::take(&mut self.payloads.positions).into_owned();
            let shared = Arc::new(merged);
            self.payloads.positions = Positions::Shared(Arc::clone(&shared));
            self.identities.positions = Positions::Shared(shared);
            self.identities.head = 0;
        } else {
            self.payloads.merge(rows.clone(), ordered, &mut compare);
            self.identities.merge(rows, ordered, compare);
        }
        let after = self.payloads.capacity_bytes() + self.identities.capacity_bytes();
        (before, after)
    }
}

const SELECTION_ROW_BYTES: usize = 72;
pub(super) const MIN_PROBES_PER_GROUP: usize = 4;
// While probing, only the two locator columns, validity bytes, and group bounds are live.
const _: () = assert!(
    2 * size_of::<RowLocator>()
        + size_of::<bool>()
        + size_of::<Option<ProbeBounds>>().div_ceil(MIN_PROBES_PER_GROUP)
        <= SELECTION_ROW_BYTES
);

#[derive(Clone, Copy)]
struct ProbeBounds {
    end: usize,
    winner_time: Option<i64>,
    next_time: Option<i64>,
}

impl ProbeBounds {
    fn winner(self, rows: LocatorSlice<'_>) -> Option<(RowLocator, i64)> {
        self.winner_time
            .map(|time| (rows.index(self.end - 1), time))
    }

    fn advance(
        &mut self,
        rows: LocatorSlice<'_>,
        time: i64,
        right_time: &impl Fn(RowLocator) -> i64,
    ) {
        let Some(crossed) = self.next_time.filter(|next| *next <= time) else {
            return;
        };
        self.end += 1;
        self.winner_time = Some(crossed);
        self.next_time = rows.get(self.end).map(right_time);
        if self.next_time.is_some_and(|next| next <= time) {
            // Bound the search when a time jump or a long tie crosses several rows.
            self.end +=
                1 + visible_right_rows(rows.slice(self.end + 1..rows.len()), time, right_time);
            self.winner_time = Some(right_time(rows.index(self.end - 1)));
            self.next_time = rows.get(self.end).map(right_time);
        }
    }
}

fn visible_right_rows(
    rows: LocatorSlice<'_>,
    time: i64,
    right_time: &impl Fn(RowLocator) -> i64,
) -> usize {
    #[cfg(test)]
    LATEST_BINARY_SEARCHES.with(|count| count.set(count.get() + 1));
    rows.partition_point(|row| right_time(row) <= time)
}

pub(super) struct ProbeCursors {
    groups: usize,
    bounds: Vec<Option<ProbeBounds>>,
}

impl ProbeCursors {
    pub(super) fn new(groups: usize) -> Self {
        Self {
            groups,
            bounds: Vec::new(),
        }
    }

    pub(super) fn predecessor(
        &mut self,
        group: usize,
        rows: LocatorSlice<'_>,
        time: i64,
        check_tail: bool,
        right_time: impl Fn(RowLocator) -> i64,
    ) -> Option<(RowLocator, i64)> {
        if let Some(bounds) = self.bounds.get_mut(group).and_then(Option::as_mut) {
            // Within this selection each key sees nondecreasing left times.
            bounds.advance(rows, time, &right_time);
            return bounds.winner(rows);
        }
        let last = rows.last()?;
        if check_tail {
            let last_time = right_time(last);
            if last_time <= time {
                return Some((last, last_time));
            }
        }
        if self.groups == 0 || rows.len() < MIN_PROBES_PER_GROUP {
            let end = visible_right_rows(rows, time, &right_time);
            return end
                .checked_sub(1)
                .map(|i| (rows.index(i), right_time(rows.index(i))));
        }
        if self.bounds.is_empty() {
            self.bounds.resize(self.groups, None);
        }
        let mut bounds = ProbeBounds {
            end: 0,
            winner_time: None,
            next_time: Some(right_time(rows.index(0))),
        };
        bounds.advance(rows, time, &right_time);
        self.bounds[group] = Some(bounds);
        bounds.winner(rows)
    }
}

pub(in crate::operator::asof) struct ColumnarState {
    pub(super) name: String,
    pub(super) spec: StreamAsofJoinSpec,
    pub(super) schemas: [SchemaRef; 2],
    pub(super) keys: KeyStore,
    reservation: MemoryReservation,
    run_bytes: usize,
    index_bytes: usize,
    pub(super) left_runs: BTreeMap<u64, Run>,
    pub(super) right_runs: BTreeMap<u64, Run>,
    pending: LocatorColumn,
    left_by_key: Vec<LocatorColumn>,
    right_by_key: Vec<RightBucket>,
    #[cfg(feature = "benchmark-internals")]
    legacy_latest_lookup: bool,
    key_ranks: Vec<u32>,
    right_rows: usize,
    right_payloads: usize,
    right_identity_only: usize,
    right_expiry: RightExpiry,
    pub(super) next_run: u64,
    // Older runs may share a single IPC allocation across all payload columns.
    pub(super) first_fresh_run: u64,
    finite_parallel_workers: usize,
    pub(super) checkpoint_cache: parking_lot::Mutex<super::checkpoint::CheckpointSegmentCache>,
}

fn repeats_string_morsel(keys: &StringArray, start: usize, len: usize) -> bool {
    let previous = start - MORSEL_ROWS;
    let offsets = keys.value_offsets();
    let bytes = offsets[start + len] - offsets[start];
    // Large variable keys keep the router's chunked cancellation checks.
    if bytes != offsets[previous + len] - offsets[previous]
        || usize::try_from(bytes).expect("valid UTF-8 offsets") > VARIABLE_STEP_BYTES
    {
        return false;
    }
    keys.slice(previous, len).to_data() == keys.slice(start, len).to_data()
}

fn group_locators(run: &Run, key_count: usize, locators: &[RowLocator]) -> Vec<Vec<RowLocator>> {
    let mut by_key = vec![Vec::new(); key_count];
    for &locator in locators {
        by_key[run.group(locator).index()].push(locator);
    }
    by_key
}

fn group_fresh_run(run: &Run, run_id: u64, key_count: usize) -> Vec<Vec<RowLocator>> {
    // Fresh runs index every row. Avoid a full position vector and repeated
    // bucket growth, without allocating counts for a sparse update.
    let mut by_key = if key_count <= run.rows() {
        let mut counts = vec![0; key_count];
        for group in run.groups().iter() {
            counts[group.index()] += 1;
        }
        counts.into_iter().map(Vec::with_capacity).collect()
    } else {
        vec![Vec::new(); key_count]
    };
    for (row, group) in run.groups().iter().enumerate() {
        by_key[group.index()].push(Run::locator(run_id, row));
    }
    by_key
}

fn compare_identity(runs: &BTreeMap<u64, Run>, left: RowLocator, right: RowLocator) -> Ordering {
    #[cfg(test)]
    INDEX_IDENTITY_COMPARISONS.set(INDEX_IDENTITY_COMPARISONS.get() + 1);
    compare_time_sequence(&runs[&left.run], left, &runs[&right.run], right)
}

fn admission_identity_order(
    left_run: &Run,
    left: RowLocator,
    right_run: &Run,
    right: RowLocator,
) -> Ordering {
    #[cfg(test)]
    ADMISSION_IDENTITY_COMPARISONS.set(ADMISSION_IDENTITY_COMPARISONS.get() + 1);
    compare_time_sequence(left_run, left, right_run, right)
}

fn compare_time_sequence(
    left_run: &Run,
    left: RowLocator,
    right_run: &Run,
    right: RowLocator,
) -> Ordering {
    left_run
        .time(left)
        .cmp(&right_run.time(right))
        .then_with(|| left_run.compare_sequence(left, right_run, right))
}

fn compare_left(
    runs: &BTreeMap<u64, Run>,
    key_ranks: &[u32],
    left: RowLocator,
    right: RowLocator,
) -> Ordering {
    #[cfg(test)]
    PENDING_COMPARISONS.set(PENDING_COMPARISONS.get() + 1);
    runs[&left.run].compare_left_rows(
        left.row as usize,
        &runs[&right.run],
        right.row as usize,
        |group| key_ranks[group.index()],
    )
}

impl ColumnarState {
    pub(in crate::operator::asof) fn new(
        name: &str,
        spec: &StreamAsofJoinSpec,
        schemas: [SchemaRef; 2],
        pool: &Arc<dyn MemoryPool>,
    ) -> Result<Self> {
        let fields = spec
            .left()
            .keys()
            .iter()
            .map(|name| {
                schemas[0]
                    .field_with_name(name)
                    .cloned()
                    .map(Arc::new)
                    .map_err(|error| arrow_error(&error))
            })
            .collect::<Result<Vec<_>>>()?;
        let schema = KeySchema::groupable(fields)?;
        let keys = KeyStore::new(
            schema,
            MemoryConsumer::new(format!("{name}-asof-keys")).register(pool),
        );
        let reservation = MemoryConsumer::new(format!("{name}-asof-runs")).register(pool);
        Ok(Self {
            name: name.into(),
            spec: spec.clone(),
            schemas,
            keys,
            reservation,
            run_bytes: 0,
            index_bytes: 0,
            left_runs: BTreeMap::new(),
            right_runs: BTreeMap::new(),
            pending: LocatorColumn::default(),
            left_by_key: Vec::new(),
            right_by_key: Vec::new(),
            #[cfg(feature = "benchmark-internals")]
            legacy_latest_lookup: false,
            key_ranks: Vec::new(),
            right_rows: 0,
            right_payloads: 0,
            right_identity_only: 0,
            right_expiry: RightExpiry::UNKNOWN,
            next_run: 0,
            first_fresh_run: 0,
            finite_parallel_workers: 1,
            checkpoint_cache: parking_lot::Mutex::new(
                super::checkpoint::CheckpointSegmentCache::default(),
            ),
        })
    }

    pub(in crate::operator::asof) fn set_finite_parallel_workers(&mut self, workers: usize) {
        self.finite_parallel_workers = workers.clamp(1, 8);
    }

    #[cfg(feature = "benchmark-internals")]
    pub(in crate::operator::asof) fn set_legacy_latest_lookup_for_benchmark(
        &mut self,
        enabled: bool,
    ) {
        self.legacy_latest_lookup = enabled;
    }

    fn adjust_index(&mut self, before: usize, after: usize) {
        self.index_bytes = self.index_bytes - before + after;
    }

    fn key_ranks_bytes(&self) -> usize {
        self.key_ranks.capacity() * size_of::<u32>()
    }

    fn sync_reservation(&self) {
        self.reservation
            .resize(self.run_bytes + self.index_bytes + self.key_ranks_bytes());
    }

    fn state_limit(&self) -> crate::CalcFlowError {
        reason(
            &self.name,
            StreamingFailureReason::AsofStateLimitExceeded,
            "stream_asof_join state limits exceeded",
        )
    }

    fn keyed_admission_error(&self, error: crate::CalcFlowError) -> crate::CalcFlowError {
        match error {
            crate::CalcFlowError::InvalidArgument { field, .. } if field == "keyed_state" => {
                self.state_limit()
            }
            error => error,
        }
    }

    fn projected_charge(
        &self,
        side: usize,
        run: &Run,
        rows: &IncomingIndexRows<'_>,
    ) -> Result<usize> {
        let (payload_rows, identity_rows) = match rows {
            IncomingIndexRows::Fresh => (run.rows(), run.rows()),
            IncomingIndexRows::Restored {
                payloads,
                identities,
            } => (payloads.len(), identities.len()),
        };
        let mut projected = self.index_bytes;
        if side == 0 && identity_rows != 0 {
            projected = projected
                .checked_sub(self.pending.capacity_bytes())
                .and_then(|bytes| {
                    bytes
                        .checked_add((self.pending.len() + identity_rows) * size_of::<RowLocator>())
                })
                .ok_or_else(|| self.state_limit())?;
        }
        let resident_groups = if side == 0 {
            self.left_by_key.len()
        } else {
            self.right_by_key.len()
        };
        projected = match rows {
            IncomingIndexRows::Fresh if resident_groups <= run.rows() => {
                self.project_fresh_group_charge(side, run, resident_groups, projected)?
            }
            _ => self.project_sparse_or_restored_charge(side, run, rows, projected)?,
        };
        let run_owners = self.left_runs.len() + self.right_runs.len() + 1;
        let run_owner_bytes = run_owners
            .checked_mul(size_of::<Run>())
            .ok_or_else(|| self.state_limit())?;
        let transient_locator_bytes = payload_rows
            .checked_add(identity_rows)
            .and_then(|rows| rows.checked_mul(size_of::<RowLocator>()))
            .ok_or_else(|| self.state_limit())?;
        self.run_bytes
            .checked_add(run.charge())
            .and_then(|bytes| bytes.checked_add(projected))
            .and_then(|bytes| bytes.checked_add(self.keys.logical_bytes()))
            .and_then(|bytes| bytes.checked_add(run_owner_bytes))
            .and_then(|bytes| bytes.checked_add(transient_locator_bytes))
            .ok_or_else(|| self.state_limit())
    }

    fn project_fresh_group_charge(
        &self,
        side: usize,
        run: &Run,
        resident_groups: usize,
        mut projected: usize,
    ) -> Result<usize> {
        // A merge with a nonempty incoming column replaces the old capacity with
        // its live length plus the incoming rows. Each touched group reclaims its
        // unused capacity once, regardless of how many new rows it receives.
        let mut remaining = (0..resident_groups)
            .filter(|&group| self.group_spare_bytes(side, group) != 0)
            .count();
        let mut reclaimed = BTreeSet::new();
        for &group in run.groups().unique_candidates() {
            if remaining == 0 {
                break;
            }
            #[cfg(test)]
            PROJECTED_GROUP_VISITS.set(PROJECTED_GROUP_VISITS.get() + 1);
            let group = group.index();
            let spare = self.group_spare_bytes(side, group);
            if spare != 0 && reclaimed.insert(group) {
                projected = projected
                    .checked_sub(spare)
                    .ok_or_else(|| self.state_limit())?;
                remaining -= 1;
            }
        }
        // Right rows are indexed once for payloads and once for identities.
        let columns = 1 + usize::from(side == 1);
        run.rows()
            .checked_mul(columns * size_of::<RowLocator>())
            .and_then(|bytes| projected.checked_add(bytes))
            .ok_or_else(|| self.state_limit())
    }

    fn group_spare_bytes(&self, side: usize, group: usize) -> usize {
        if side == 0 {
            self.left_by_key
                .get(group)
                .map_or(0, LocatorColumn::spare_bytes)
        } else {
            self.right_by_key.get(group).map_or(0, |bucket| {
                bucket.payloads.spare_bytes() + bucket.identities.spare_bytes()
            })
        }
    }

    fn project_sparse_or_restored_charge(
        &self,
        side: usize,
        run: &Run,
        rows: &IncomingIndexRows<'_>,
        mut projected: usize,
    ) -> Result<usize> {
        let empty = RightBucket::default();
        for (group, [payloads, restored_identities]) in rows.group_counts(run) {
            let identities = match rows {
                IncomingIndexRows::Fresh => payloads,
                IncomingIndexRows::Restored { .. } => restored_identities,
            };
            let next = if side == 0 {
                let column = self.left_by_key.get(group).unwrap_or(&empty.identities);
                replace_projected_column(projected, column, identities)
            } else {
                let bucket = self.right_by_key.get(group).unwrap_or(&empty);
                replace_projected_column(projected, &bucket.payloads, payloads).and_then(|bytes| {
                    replace_projected_column(bytes, &bucket.identities, identities)
                })
            };
            projected = next.ok_or_else(|| self.state_limit())?;
        }
        Ok(projected)
    }

    fn reserve_charge(&self, projected: usize) -> Result<()> {
        let limit = usize::try_from(self.spec.limits().max_state_bytes())
            .map_err(|_| self.state_limit())?;
        if projected > limit {
            return Err(self.state_limit());
        }
        let run_owners = self.left_runs.len() + self.right_runs.len();
        let run_owner_bytes = run_owners
            .checked_mul(size_of::<Run>())
            .ok_or_else(|| self.state_limit())?;
        let current = self
            .run_bytes
            .checked_add(self.index_bytes)
            .and_then(|bytes| bytes.checked_add(self.keys.logical_bytes()))
            .and_then(|bytes| bytes.checked_add(run_owner_bytes))
            .ok_or_else(|| self.state_limit())?;
        let delta = projected.saturating_sub(current);
        self.reservation
            .try_grow(delta)
            .map_err(|_| self.state_limit())
    }

    pub(in crate::operator::asof) fn column_count(&self, side: usize) -> usize {
        self.schemas[side].fields().len()
    }

    pub(super) fn runs(&self, side: usize) -> &BTreeMap<u64, Run> {
        if side == 0 {
            &self.left_runs
        } else {
            &self.right_runs
        }
    }

    pub(super) fn run(&self, side: usize, id: u64) -> &Run {
        &self.runs(side)[&id]
    }

    #[cfg(test)]
    pub(in crate::operator::asof) fn admit(
        &mut self,
        record: admission::PreparedRecord<'_>,
        input: admission::ValidatedInput,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        self.admit_with_hint(record, input, None, check)
    }

    pub(in crate::operator::asof) fn admit_with_hint(
        &mut self,
        record: admission::PreparedRecord<'_>,
        input: admission::ValidatedInput,
        periodic_hint: Option<PeriodicHint>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        check()?;
        if input.accepted == 0 {
            return Ok(());
        }
        let cut = self.keys.cut();
        let reserved = self.reservation.size();
        let declaration = input.side(&self.spec).clone();
        let installed = self
            .prepare_run(record, &declaration, input, periodic_hint, check)
            .and_then(|run| self.install_prepared_run(input.index, run));
        match installed {
            Ok(()) => Ok(()),
            Err(error) => {
                self.keys.rollback(cut);
                self.key_ranks.clear();
                if !self.left_runs.is_empty() {
                    self.rebuild_key_order()?;
                }
                self.reservation.resize(reserved);
                Err(error)
            }
        }
    }

    fn prepare_run(
        &mut self,
        prepared: admission::PreparedRecord<'_>,
        declaration: &AsofJoinSide,
        input: admission::ValidatedInput,
        periodic_hint: Option<PeriodicHint>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<PreparedRun> {
        let (record, reservation) = match prepared {
            admission::PreparedRecord::Input(record) => {
                (Cow::Borrowed(record), self.reservation.new_empty())
            }
            admission::PreparedRecord::Assembled { record, workspace } => {
                (Cow::Owned(record), workspace)
            }
        };
        let accepted = admission::AcceptedRows::for_record(record.as_ref(), declaration, input);
        let hint = (accepted.count == record.num_rows())
            .then_some(periodic_hint)
            .flatten();
        let preflight = admission_preflight_charge(record.as_ref(), declaration, &accepted);
        let workspace = self.preflight_admission(
            record.as_ref(),
            declaration,
            input,
            preflight,
            reservation,
            check,
        )?;
        let record = match record {
            Cow::Borrowed(record) => compact_accepted(record, &accepted)?,
            Cow::Owned(record) => record,
        };
        let sequences = SequenceColumn::from_names(&record, declaration.sequence_by())?;
        let key_arrays = extract_key_arrays(&record, declaration)?;
        let groups = self.route_run_keys(
            &key_arrays,
            record.num_rows(),
            hint.map(|hint| hint.period),
            check,
        )?;
        let run_id = self.next_run;
        let next_run = self.next_run.checked_add(1).ok_or_else(|| {
            reason(
                &self.name,
                StreamingFailureReason::AsofCounterOverflow,
                "ASOF run identifier space is exhausted",
            )
        })?;
        let run = Run::new(
            record,
            groups,
            declaration,
            sequences,
            hint.map(|hint| hint.times_follow_cycles),
        );
        Ok(PreparedRun {
            run,
            workspace,
            run_id,
            next_run,
        })
    }

    fn try_route_periodic_utf8(
        &mut self,
        strings: Option<&StringArray>,
        rows: usize,
        periodic_hint: Option<usize>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Option<RunGroups>> {
        let Some(strings) = strings else {
            return Ok(None);
        };
        let Some(period) = periodic_hint.or_else(|| {
            crate::operator::periodic_utf8::repeated_utf8_period(strings)
                .filter(|&period| admission::periodic_utf8_within_step_budget(strings, period))
        }) else {
            return Ok(None);
        };
        let slice = [Arc::new(strings.slice(0, period)) as ArrayRef];
        let cycle = self
            .keys
            .route_with_limit(&slice, usize::MAX, check)
            .map_err(|error| self.keyed_admission_error(error))?;
        check()?;
        Ok(Some(RunGroups::periodic(cycle, rows)))
    }

    fn route_morsel_keys(
        &mut self,
        keys: &[ArrayRef],
        strings: Option<&StringArray>,
        start: usize,
        len: usize,
        groups: &mut Vec<GroupId>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        if start >= MORSEL_ROWS
            && strings.is_some_and(|keys| repeats_string_morsel(keys, start, len))
        {
            let previous = start - MORSEL_ROWS;
            groups.extend_from_within(previous..previous + len);
            return Ok(());
        }
        let arrays = keys
            .iter()
            .map(|array| array.slice(start, len))
            .collect::<Vec<_>>();
        groups.extend(
            self.keys
                .route_with_limit(&arrays, usize::MAX, check)
                .map_err(|error| self.keyed_admission_error(error))?,
        );
        Ok(())
    }

    fn route_run_keys(
        &mut self,
        keys: &[ArrayRef],
        rows: usize,
        periodic_hint: Option<usize>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<RunGroups> {
        let strings = single_non_null_string_key(keys);
        if let Some(periodic) = self.try_route_periodic_utf8(strings, rows, periodic_hint, check)? {
            return Ok(periodic);
        }
        let mut groups = Vec::with_capacity(rows);
        for start in (0..rows).step_by(MORSEL_ROWS) {
            let len = MORSEL_ROWS.min(rows - start);
            self.route_morsel_keys(keys, strings, start, len, &mut groups, check)?;
            check()?;
        }
        Ok(RunGroups::dense(groups))
    }

    fn install_prepared_run(&mut self, side: usize, prepared: PreparedRun) -> Result<()> {
        let PreparedRun {
            run,
            workspace,
            run_id,
            next_run,
        } = prepared;
        let locators = Run::fresh_locators(run_id, run.rows());
        let left_order = self.left_append_order(side, &run);
        let ordered_by_key = left_order.is_some()
            || self.validate_new_identities(side, &run, Some(run_id), locators.clone())?;
        let _workspace = self.admission_workspace(
            run.payload_record().expect("new run payload"),
            run.sequences(),
            workspace,
        )?;
        let limit = usize::try_from(self.spec.limits().max_state_rows()).unwrap_or(usize::MAX);
        if self
            .state_rows()
            .checked_add(locators.len())
            .is_none_or(|rows| rows > limit)
        {
            return Err(reason(
                &self.name,
                StreamingFailureReason::AsofStateLimitExceeded,
                "stream_asof_join.limits.max_state_rows exceeded",
            ));
        }
        let projected = self.projected_charge(side, &run, &IncomingIndexRows::Fresh)?;
        self.reserve_charge(projected)?;
        self.left_by_key
            .resize_with(self.keys.len(), LocatorColumn::default);
        self.right_by_key
            .resize_with(self.keys.len(), RightBucket::default);
        if side == 0 {
            self.rebuild_key_order()?;
            self.run_bytes += run.charge();
            self.left_runs.insert(run_id, run);
            let pending_sorted =
                left_order.is_some_and(|order| order.matches_ranks(&self.key_ranks));
            self.install_left_fresh(run_id, ordered_by_key, pending_sorted);
        } else {
            self.right_rows += locators.len();
            self.right_payloads += locators.len();
            self.run_bytes += run.charge();
            self.right_runs.insert(run_id, run);
            self.install_right(run_id, ordered_by_key);
            self.right_expiry = RightExpiry::UNKNOWN;
        }
        self.next_run = next_run;
        self.sync_reservation();
        Ok(())
    }

    fn contains_duplicate_for_budget(
        &self,
        record: &RecordBatch,
        declaration: &AsofJoinSide,
        input: admission::ValidatedInput,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<bool> {
        if admission::contains_duplicate_identity(record, declaration, input, check)? {
            return Ok(true);
        }
        self.contains_resident_duplicate(record, declaration, input, check)
    }

    fn contains_resident_duplicate(
        &self,
        record: &RecordBatch,
        declaration: &AsofJoinSide,
        input: admission::ValidatedInput,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<bool> {
        let key_arrays = declaration
            .keys()
            .iter()
            .map(|name| {
                record
                    .schema()
                    .index_of(name)
                    .map(|index| record.column(index).clone())
                    .map_err(|error| arrow_error(&error))
            })
            .collect::<Result<Vec<_>>>()?;
        let groups = self.keys.probe(&key_arrays, check)?;
        let times = admission::times(record, declaration);
        for (row, group) in groups.into_iter().enumerate() {
            if input.is_late(times.value(row)) {
                continue;
            }
            let Some(group) = group else {
                continue;
            };
            let (runs, resident) = if input.index == 0 {
                (&self.left_runs, self.left_by_key.get(group.index()))
            } else {
                (
                    &self.right_runs,
                    self.right_by_key
                        .get(group.index())
                        .map(|bucket| &bucket.identities),
                )
            };
            let Some(resident) = resident else {
                continue;
            };
            let time = times.value(row);
            let resident_view = resident.view();
            let start =
                resident_view.partition_point(|locator| runs[&locator.run].time(locator) < time);
            let end =
                resident_view.partition_point(|locator| runs[&locator.run].time(locator) <= time);
            if start == end {
                continue;
            }
            let current =
                SequenceColumn::from_names(&record.slice(row, 1), declaration.sequence_by())?;
            check()?;
            if resident_view.slice(start..end).iter().any(|locator| {
                runs[&locator.run]
                    .sequences()
                    .compare(locator.row as usize, &current, 0)
                    .is_eq()
            }) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn preflight_admission(
        &self,
        record: &RecordBatch,
        declaration: &AsofJoinSide,
        input: admission::ValidatedInput,
        bytes: usize,
        reservation: MemoryReservation,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<MemoryReservation> {
        let limit = usize::try_from(self.spec.limits().max_state_bytes()).unwrap_or(usize::MAX);
        if bytes > limit {
            if self.contains_duplicate_for_budget(record, declaration, input, check)? {
                return Err(self.duplicate_identity());
            }
            return Err(reason(
                &self.name,
                StreamingFailureReason::AsofWorkspaceLimitExceeded,
                "ASOF admission workspace exceeds max_state_bytes",
            ));
        }
        if reservation.try_resize(bytes).is_err() {
            if self.contains_duplicate_for_budget(record, declaration, input, check)? {
                return Err(self.duplicate_identity());
            }
            return Err(self.state_limit());
        }
        Ok(reservation)
    }

    fn admission_workspace(
        &self,
        record: &RecordBatch,
        sequences: &SequenceColumn,
        reservation: MemoryReservation,
    ) -> Result<MemoryReservation> {
        let schema = record.schema();
        let schema_bytes = schema.fields().iter().fold(256usize, |total, field| {
            total.saturating_add(field.size()).saturating_add(192)
        });
        let metadata_bytes = schema
            .metadata()
            .iter()
            .fold(0usize, |total, (key, value)| {
                total
                    .saturating_add(key.len())
                    .saturating_add(value.len())
                    .saturating_add(64)
            });
        let bytes = record
            .get_array_memory_size()
            .saturating_add(sequences.memory_size())
            .saturating_add(schema_bytes)
            .saturating_add(metadata_bytes);
        if bytes > usize::try_from(self.spec.limits().max_state_bytes()).unwrap_or(usize::MAX) {
            return Err(reason(
                &self.name,
                StreamingFailureReason::AsofWorkspaceLimitExceeded,
                "ASOF admission workspace exceeds max_state_bytes",
            ));
        }
        let current = reservation.size();
        if bytes > current {
            reservation
                .try_grow(bytes - current)
                .map_err(|_| self.state_limit())?;
        } else {
            reservation.shrink(current - bytes);
        }
        Ok(reservation)
    }

    fn resident_identities(&self, side: usize, group: usize) -> Option<&LocatorColumn> {
        if side == 0 {
            self.left_by_key.get(group)
        } else {
            self.right_by_key
                .get(group)
                .map(|bucket| &bucket.identities)
        }
    }

    fn left_append_order(&self, side: usize, run: &Run) -> Option<LeftKeyOrder> {
        if side != 0
            || self
                .pending
                .view()
                .last()
                .is_some_and(|last| self.left_runs[&last.run].time(last) >= run.times()[0])
        {
            return None;
        }
        if self.key_ranks.len() == self.keys.len() {
            run.strictly_ordered_left(|group| self.key_ranks[group.index()])
                .then_some(LeftKeyOrder::TypedRank)
        } else {
            // Birth order proves uniqueness; only the rebuilt Arrow ranks can certify output order.
            run.strictly_ordered_left(GroupId::index)
                .then_some(LeftKeyOrder::GroupId)
        }
    }

    fn strictly_appends_periodic(
        &self,
        side: usize,
        run: &Run,
        run_id: u64,
        cycle: &[GroupId],
    ) -> bool {
        let count = run.rows().min(cycle.len());
        (0..count).all(|row| {
            let group = cycle[row].index();
            let Some(last) = self
                .resident_identities(side, group)
                .and_then(|column| column.view().last())
            else {
                return true;
            };
            let first = Run::locator(run_id, row);
            admission_identity_order(self.run(side, last.run), last, run, first) == Ordering::Less
        })
    }

    fn strictly_appends_identities(
        &self,
        side: usize,
        run: &Run,
        fresh_run_id: Option<u64>,
        locators: impl ExactSizeIterator<Item = RowLocator>,
    ) -> bool {
        if let Some(run_id) = fresh_run_id
            && let Some(cycle) = run.periodic_distinct_follows_cycles()
        {
            return self.strictly_appends_periodic(side, run, run_id, cycle);
        }
        self.strictly_appends_general(side, run, locators)
    }

    fn strictly_appends_general(
        &self,
        side: usize,
        run: &Run,
        locators: impl ExactSizeIterator<Item = RowLocator>,
    ) -> bool {
        if self.keys.len() > locators.len() {
            return false;
        }
        let mut last_rows = vec![None; self.keys.len()];
        for locator in locators {
            let group = run.group(locator).index();
            // The first row for this key must also follow its last resident identity.
            let previous = self.previous_group_identity(side, run, locator, &mut last_rows[group]);
            if let Some((previous_run, previous)) = previous
                && admission_identity_order(previous_run, previous, run, locator) != Ordering::Less
            {
                return false;
            }
        }
        true
    }

    fn previous_group_identity<'a>(
        &'a self,
        side: usize,
        run: &'a Run,
        locator: RowLocator,
        last_row: &mut Option<u32>,
    ) -> Option<(&'a Run, RowLocator)> {
        match last_row.replace(locator.row) {
            Some(row) => Some((run, RowLocator { row, ..locator })),
            None => self
                .resident_identities(side, run.group(locator).index())
                .and_then(|column| column.view().last())
                .map(|last| (self.run(side, last.run), last)),
        }
    }

    /// Returns whether each key's input is already in strictly increasing identity order.
    fn validate_new_identities(
        &self,
        side: usize,
        run: &Run,
        fresh_run_id: Option<u64>,
        locators: impl ExactSizeIterator<Item = RowLocator> + Clone,
    ) -> Result<bool> {
        if self.strictly_appends_identities(side, run, fresh_run_id, locators.clone()) {
            return Ok(true);
        }
        let mut sorted = locators.clone().collect::<Vec<_>>();
        sorted.sort_unstable_by(|left, right| {
            #[cfg(test)]
            ADMISSION_IDENTITY_COMPARISONS.set(ADMISSION_IDENTITY_COMPARISONS.get() + 1);
            run.group(*left)
                .index()
                .cmp(&run.group(*right).index())
                .then_with(|| compare_time_sequence(run, *left, run, *right))
        });
        if sorted
            .windows(2)
            .any(|pair| run.same_identity(pair[0], pair[1]))
        {
            return Err(self.duplicate_identity());
        }
        for locator in locators {
            let group = run.group(locator).index();
            let Some(resident) = self.resident_identities(side, group) else {
                continue;
            };
            let duplicate = resident
                .view()
                .binary_search_by(|existing| {
                    admission_identity_order(self.run(side, existing.run), existing, run, locator)
                })
                .is_ok();
            if duplicate {
                return Err(self.duplicate_identity());
            }
        }
        Ok(false)
    }

    fn duplicate_identity(&self) -> crate::CalcFlowError {
        reason(
            &self.name,
            StreamingFailureReason::AsofDuplicateIdentity,
            "input contains a duplicate key/event-time/sequence identity",
        )
    }

    pub(in crate::operator::asof) fn restore_keys(&mut self, record: &RecordBatch) -> Result<()> {
        for start in (0..record.num_rows()).step_by(MORSEL_ROWS) {
            let len = MORSEL_ROWS.min(record.num_rows() - start);
            let arrays = record
                .columns()
                .iter()
                .map(|array| array.slice(start, len))
                .collect::<Vec<_>>();
            let groups = self
                .keys
                .route_with_limit(&arrays, usize::MAX, &mut || Ok(()))
                .map_err(|error| self.keyed_admission_error(error))?;
            if groups
                .iter()
                .enumerate()
                .any(|(offset, group)| group.index() != start + offset)
            {
                return Err(self.duplicate_identity());
            }
        }
        self.left_by_key
            .resize_with(self.keys.len(), LocatorColumn::default);
        self.right_by_key
            .resize_with(self.keys.len(), RightBucket::default);
        self.right_expiry = RightExpiry::UNKNOWN;
        Ok(())
    }

    pub(super) fn restore_run(&mut self, side: usize, run_id: u64, run: Run) -> Result<()> {
        if self.left_runs.contains_key(&run_id) || self.right_runs.contains_key(&run_id) {
            return Err(reason(
                &self.name,
                StreamingFailureReason::AsofProtocolError,
                "ASOF snapshot repeats a run identifier",
            ));
        }
        let payloads = run.live_payload_locators(run_id);
        let identities = run.live_identity_locators(run_id);
        if identities.is_empty() && payloads.is_empty() {
            return Err(reason(
                &self.name,
                StreamingFailureReason::AsofProtocolError,
                "ASOF snapshot contains an empty run",
            ));
        }
        let new_rows = if side == 0 {
            identities.len()
        } else {
            (0..run.rows())
                .filter(|row| {
                    let locator = Run::locator(run_id, *row);
                    run.has_payload(locator) || run.has_identity(locator)
                })
                .count()
        };
        let limit = usize::try_from(self.spec.limits().max_state_rows()).unwrap_or(usize::MAX);
        if self
            .state_rows()
            .checked_add(new_rows)
            .is_none_or(|rows| rows > limit)
        {
            return Err(self.state_limit());
        }
        let ordered_by_key =
            self.validate_new_identities(side, &run, None, identities.iter().copied())?;
        let projected = self.projected_charge(
            side,
            &run,
            &IncomingIndexRows::Restored {
                payloads: &payloads,
                identities: &identities,
            },
        )?;
        self.reserve_charge(projected)?;
        if side == 0 {
            self.rebuild_key_order()?;
        }
        self.run_bytes += run.charge();
        if side == 0 {
            self.left_runs.insert(run_id, run);
            self.install_left(run_id, identities, ordered_by_key, false);
        } else {
            self.right_rows += new_rows;
            self.right_payloads += payloads.len();
            self.right_identity_only += identities
                .iter()
                .filter(|locator| !run.has_payload(**locator))
                .count();
            self.right_runs.insert(run_id, run);
            self.install_right_restored(run_id, &payloads, &identities);
            self.right_expiry = RightExpiry::UNKNOWN;
        }
        self.sync_reservation();
        Ok(())
    }

    pub(in crate::operator::asof) fn finish_restore(&mut self, next_run: u64) {
        self.first_fresh_run = next_run;
        self.next_run = next_run;
        self.sync_reservation();
    }

    fn rebuild_key_order(&mut self) -> Result<()> {
        if self.key_ranks.len() == self.keys.len() {
            return Ok(());
        }
        let groups = (0..self.keys.len())
            .map(GroupId::new)
            .collect::<Result<Vec<_>>>()?;
        let columns = self
            .keys
            .columns(&groups)?
            .into_iter()
            .map(|values| SortColumn {
                values,
                options: None,
            })
            .collect::<Vec<_>>();
        let order = lexsort_to_indices(&columns, None).map_err(|error| arrow_error(&error))?;
        let key_order = order
            .iter()
            .map(|index| groups[index.expect("non-null key ordinal") as usize])
            .collect::<Vec<_>>();
        let mut key_ranks = vec![0; groups.len()];
        for (rank, group) in key_order.iter().enumerate() {
            key_ranks[group.index()] = u32::try_from(rank).expect("shared key count fits u32");
        }
        self.key_ranks = key_ranks;
        Ok(())
    }

    fn install_left(
        &mut self,
        run_id: u64,
        locators: Vec<RowLocator>,
        ordered_by_key: bool,
        pending_sorted: bool,
    ) {
        let by_key = group_locators(&self.left_runs[&run_id], self.keys.len(), &locators);
        self.merge_left_by_key(by_key, ordered_by_key);
        let (before, after) = {
            let runs = &self.left_runs;
            let key_ranks = &self.key_ranks;
            self.pending.merge(locators, pending_sorted, |left, right| {
                compare_left(runs, key_ranks, left, right)
            })
        };
        self.adjust_index(before, after);
    }

    fn install_left_fresh(&mut self, run_id: u64, ordered_by_key: bool, pending_sorted: bool) {
        let rows = self.left_runs[&run_id].rows();
        if ordered_by_key
            && let Some((cycle, true)) = self.left_runs[&run_id].groups().periodic_cycle()
        {
            let cycle = cycle.to_vec();
            self.install_left_periodic_keys(run_id, &cycle, rows);
        } else {
            let by_key = group_fresh_run(&self.left_runs[&run_id], run_id, self.keys.len());
            self.merge_left_by_key(by_key, ordered_by_key);
        }
        if pending_sorted && self.pending.is_empty() {
            let (before, after) = self
                .pending
                .set_strided(StridedRun::new(run_id, 0, 1, rows));
            self.adjust_index(before, after);
            return;
        }
        let locators = if pending_sorted {
            Run::fresh_locators(run_id, rows).collect()
        } else {
            sort_fresh_left_locators(
                &self.left_runs[&run_id],
                run_id,
                &self.key_ranks,
                self.finite_parallel_workers,
            )
        };
        let (before, after) = {
            let runs = &self.left_runs;
            let key_ranks = &self.key_ranks;
            self.pending.merge(locators, true, |left, right| {
                compare_left(runs, key_ranks, left, right)
            })
        };
        self.adjust_index(before, after);
    }

    fn install_left_periodic_keys(&mut self, run_id: u64, cycle: &[GroupId], rows: usize) {
        let period = cycle.len();
        for (pos, &group) in cycle.iter().enumerate().take(rows) {
            let count = (rows - 1 - pos) / period + 1;
            let strided = StridedRun::new(run_id, pos, period, count);
            let column = &mut self.left_by_key[group.index()];
            let (before, after) = if column.is_empty() {
                column.set_strided(strided)
            } else {
                let runs = &self.left_runs;
                column.merge(strided.to_vec(), true, |left, right| {
                    compare_identity(runs, left, right)
                })
            };
            self.adjust_index(before, after);
        }
    }

    fn merge_left_by_key(&mut self, by_key: Vec<Vec<RowLocator>>, ordered_by_key: bool) {
        for (group, rows) in by_key.into_iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            let (before, after) = {
                let runs = &self.left_runs;
                self.left_by_key[group].merge(rows, ordered_by_key, |left, right| {
                    compare_identity(runs, left, right)
                })
            };
            self.adjust_index(before, after);
        }
    }

    fn install_right(&mut self, run_id: u64, ordered_by_key: bool) {
        if ordered_by_key
            && let Some((cycle, true)) = self.right_runs[&run_id].groups().periodic_cycle()
        {
            let cycle = cycle.to_vec();
            let rows = self.right_runs[&run_id].rows();
            self.install_right_periodic_keys(run_id, &cycle, rows);
            return;
        }
        let by_key = group_fresh_run(&self.right_runs[&run_id], run_id, self.keys.len());
        for (group, rows) in by_key.into_iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            let runs = &self.right_runs;
            let (before, after) =
                self.right_by_key[group].merge_fresh(rows, ordered_by_key, |left, right| {
                    compare_identity(runs, left, right)
                });
            self.adjust_index(before, after);
        }
    }

    fn install_right_periodic_keys(&mut self, run_id: u64, cycle: &[GroupId], rows: usize) {
        let period = cycle.len();
        for (pos, &group) in cycle.iter().enumerate().take(rows) {
            let count = (rows - 1 - pos) / period + 1;
            let strided = StridedRun::new(run_id, pos, period, count);
            let bucket = &mut self.right_by_key[group.index()];
            let (before, after) = if bucket.payloads.is_empty() && bucket.identities.is_empty() {
                bucket.set_strided(strided)
            } else {
                let runs = &self.right_runs;
                bucket.merge_fresh(strided.to_vec(), true, |left, right| {
                    compare_identity(runs, left, right)
                })
            };
            self.adjust_index(before, after);
        }
    }

    fn install_right_restored(
        &mut self,
        run_id: u64,
        payloads: &[RowLocator],
        identities: &[RowLocator],
    ) {
        for (locators, payloads_column) in [(payloads, true), (identities, false)] {
            let by_key = group_locators(&self.right_runs[&run_id], self.keys.len(), locators);
            for (group, rows) in by_key.into_iter().enumerate() {
                if rows.is_empty() {
                    continue;
                }
                let bucket = &mut self.right_by_key[group];
                let column = if payloads_column {
                    &mut bucket.payloads
                } else {
                    &mut bucket.identities
                };
                let (before, after) = {
                    let runs = &self.right_runs;
                    column.merge(rows, false, |left, right| {
                        compare_identity(runs, left, right)
                    })
                };
                self.adjust_index(before, after);
            }
        }
    }

    pub(in crate::operator::asof) fn finalizable_len(
        &self,
        frontier: Option<i64>,
        ended: bool,
        limit: usize,
    ) -> usize {
        let pending = self.pending.view();
        let count = pending.len().min(limit);
        if ended || count == 0 {
            return count;
        }
        let Some(frontier) = frontier else {
            return 0;
        };
        // Pending rows are ordered by event time before key rank and sequence.
        let ready = |locator: RowLocator| {
            #[cfg(test)]
            FINALITY_PROBES.set(FINALITY_PROBES.get() + 1);
            self.left_runs[&locator.run].time(locator) < frontier
        };
        if !ready(pending.index(0)) {
            0
        } else if count == 1 || ready(pending.index(count - 1)) {
            count
        } else {
            1 + pending.slice(1..count - 1).partition_point(ready)
        }
    }

    pub(in crate::operator::asof) fn selection_scratch_charge(
        &self,
        rows: usize,
        columns: usize,
    ) -> usize {
        let runs = self.left_runs.len() + self.right_runs.len();
        rows.saturating_mul(SELECTION_ROW_BYTES + columns.saturating_mul(8))
            .saturating_add(runs.saturating_mul(128 + columns.saturating_mul(64)))
            .saturating_add(4096)
    }

    fn alignment_runs_eligible(
        &self,
        count: usize,
        left_run: &Run,
        right_id: u64,
        right_run: &Run,
    ) -> bool {
        let same_rows =
            left_run.rows() == count && right_run.rows() == count && right_run.all_payloads_live();
        same_rows
            && (self.right_runs.len() == 1 || self.older_right_runs_precede(right_id, right_run))
    }

    fn alignment_candidates(&self, count: usize) -> Option<([u64; 2], [&Run; 2])> {
        #[cfg(feature = "benchmark-internals")]
        if self.legacy_latest_lookup {
            return None;
        }
        if self.left_runs.len() != 1 || self.right_runs.is_empty() {
            return None;
        }
        let (&left, left_run) = self.left_runs.first_key_value()?;
        let (&right, right_run) = self.right_runs.last_key_value()?;
        self.alignment_runs_eligible(count, left_run, right, right_run)
            .then_some(([left, right], [left_run, right_run]))
    }

    fn older_right_runs_precede(&self, newest_id: u64, newest_run: &Run) -> bool {
        if !newest_run.has_unique_key_times() {
            return false;
        }
        let first_time = newest_run.times()[0];
        self.right_runs
            .iter()
            .filter(|&(&id, _)| id != newest_id)
            .all(|(_, run)| run.max_time() < first_time)
    }

    fn aligned_right_run(&self, pending: LocatorSlice<'_>) -> Option<u64> {
        let ([_, right], [left_run, right_run]) = self.alignment_candidates(pending.len())?;
        left_run
            .has_unique_aligned_match(right_run, pending, self.spec.tolerance_micros())
            .then_some(right)
    }

    pub(super) fn has_aligned_right_prefix(&self, count: usize) -> bool {
        self.aligned_right_run(self.pending.view().slice(0..count))
            .is_some()
    }

    pub(super) fn pending_prefix(&self, count: usize) -> LocatorSlice<'_> {
        self.pending.view().slice(0..count)
    }

    pub(super) fn probe_snapshot(&self) -> ProbeSnapshot {
        #[cfg(feature = "benchmark-internals")]
        let check_tail = !self.legacy_latest_lookup;
        #[cfg(not(feature = "benchmark-internals"))]
        let check_tail = true;
        #[cfg(feature = "benchmark-internals")]
        let reuse_cursors = !self.legacy_latest_lookup;
        #[cfg(not(feature = "benchmark-internals"))]
        let reuse_cursors = true;
        ProbeSnapshot {
            left_runs: self
                .left_runs
                .iter()
                .map(|(&id, run)| {
                    (
                        id,
                        LeftProbeRun {
                            times: run.times.clone(),
                            groups: run.groups().clone(),
                        },
                    )
                })
                .collect(),
            right_runs: self
                .right_runs
                .iter()
                .map(|(&id, run)| (id, run.times.clone()))
                .collect(),
            right_by_key: self
                .right_by_key
                .iter()
                .map(|bucket| bucket.payloads.probe_snapshot())
                .collect(),
            tolerance_micros: self.spec.tolerance_micros(),
            check_tail,
            reuse_cursors,
        }
    }

    pub(in crate::operator::asof) fn complete_alignment(
        &self,
        count: usize,
    ) -> Option<AlignedRuns> {
        let pending = self.pending.view();
        if pending.len() != count {
            return None;
        }
        let ([left, right], [left_run, right_run]) = self.alignment_candidates(count)?;
        if left.min(right) < self.first_fresh_run
            || !pending.is_contiguous_from_zero(left, count)
            || !left_run.has_unique_aligned_match(right_run, pending, self.spec.tolerance_micros())
        {
            return None;
        }
        #[cfg(test)]
        super::VERIFIED_RUN_ROWS.set(super::VERIFIED_RUN_ROWS.get() + count);
        Some(AlignedRuns {
            left,
            right,
            rows: count,
        })
    }

    /// Builds a selection for an already verified pending prefix.
    pub(in crate::operator::asof) fn select_prefix(&self, count: usize) -> Selection {
        #[cfg(test)]
        record_selection();
        let pending = self.pending.view().slice(0..count);
        let left = pending.to_vec();
        if let Some(run) = self.aligned_right_run(LocatorSlice::Slice(&left)) {
            let right = left
                .iter()
                .map(|row| RowLocator { run, row: row.row })
                .collect();
            return Selection {
                left,
                right,
                right_validity: BooleanBuffer::new_set(count),
            };
        }
        let mut right = Vec::with_capacity(count);
        let mut validity = Vec::with_capacity(count);
        let groups = self.right_by_key.len();
        let reuse = groups <= count / MIN_PROBES_PER_GROUP;
        #[cfg(feature = "benchmark-internals")]
        let reuse = reuse && !self.legacy_latest_lookup;
        let mut cursors = ProbeCursors::new(if reuse { groups } else { 0 });
        for locator in left.iter().copied() {
            let run = &self.left_runs[&locator.run];
            let group = run.group(locator).index();
            let time = run.time(locator);
            let candidate = self.candidate(group, time, &mut cursors);
            validity.push(candidate.is_some());
            right.push(candidate.unwrap_or_default());
        }
        drop(cursors);
        Selection::new(left, right, validity)
    }

    pub(in crate::operator::asof) fn evict(&mut self, progress: Progress) -> EvictionSummary {
        let future = if progress.left_ended {
            i128::MAX
        } else {
            progress.left_watermark.map_or(i128::MIN, i128::from)
        };
        let pending = self.pending.first().map_or(i128::MAX, |locator| {
            i128::from(self.left_runs[&locator.run].time(locator))
        });
        let threshold = future.min(pending);
        let identity_bound = if progress.right_ended {
            i128::MAX
        } else {
            progress.right_watermark.map_or(i128::MIN, i128::from)
        };
        if identity_bound < self.right_expiry.identity_next
            && threshold < self.right_expiry.payload_next
        {
            return EvictionSummary::default();
        }
        let tolerance = self.spec.tolerance_micros();
        if let Some(retired) = self.retire_right_whole_columns(threshold, tolerance, identity_bound)
        {
            return retired;
        }
        self.retire_right_prefixes(threshold, tolerance, identity_bound)
    }

    fn retire_right_whole_columns(
        &mut self,
        threshold: i128,
        tolerance: u64,
        identity_bound: i128,
    ) -> Option<EvictionSummary> {
        // With no left frontier every payload can still match a future left row.
        if threshold == i128::MIN
            && identity_bound != i128::MIN
            && identity_bound >= self.right_expiry.identity_next
            && let Some(retired) = self.try_retire_right_identities(identity_bound)
        {
            return Some(retired);
        }
        if !self.right_runs.is_empty()
            && self.right_by_key.iter().all(|bucket| {
                self.column_before(
                    &bucket.payloads,
                    threshold.saturating_sub(i128::from(tolerance)),
                ) && self.column_before(&bucket.identities, identity_bound)
            })
        {
            return Some(self.retire_right_runs());
        }
        None
    }

    fn retire_right_prefixes(
        &mut self,
        threshold: i128,
        tolerance: u64,
        identity_bound: i128,
    ) -> EvictionSummary {
        let mut summary = EvictionSummary::default();
        let mut expiry = self.right_expiry;
        // A run can span keys. Drop all expiring identities before detaching its last payload.
        if identity_bound >= expiry.identity_next {
            (summary.identities, expiry.identity_next) =
                self.retire_right_identity_prefixes(identity_bound);
        }
        if threshold >= expiry.payload_next {
            (summary.payloads, expiry.payload_next) =
                self.retire_right_payload_prefixes(threshold, tolerance);
        }
        self.right_expiry = expiry;
        self.finish_retirement();
        summary
    }

    fn retire_right_identity_prefixes(&mut self, bound: i128) -> (u64, i128) {
        let mut retired = 0;
        let mut next_bound = i128::MAX;
        for bucket in &mut self.right_by_key {
            #[cfg(test)]
            count_prefix_bucket_visit(0);
            let rows = bucket.identities.view();
            let identity_count = identity_prefix_len(rows, bound, &mut next_bound, |locator| {
                self.right_runs[&locator.run].time(locator)
            });
            if identity_count == 0 && !rows.is_empty() {
                continue;
            }
            #[cfg(test)]
            RETIRED_IDENTITY_LOCATORS.set(RETIRED_IDENTITY_LOCATORS.get() + identity_count);
            retire_identity_slice(
                &mut self.right_runs,
                &mut self.run_bytes,
                &mut self.right_rows,
                &mut self.right_identity_only,
                rows.slice(0..identity_count),
                &mut retired,
            );
            let (before, after) = bucket.identities.drop_prefix(identity_count);
            self.index_bytes = self.index_bytes - before + after;
        }
        (retired, next_bound)
    }

    fn retire_right_payload_prefixes(&mut self, threshold: i128, tolerance: u64) -> (u64, i128) {
        let mut retired = 0;
        let mut next_threshold = i128::MAX;
        for bucket in &mut self.right_by_key {
            #[cfg(test)]
            count_prefix_bucket_visit(1);
            let rows = bucket.payloads.view();
            let payload_count =
                payload_prefix_len(rows, threshold, tolerance, &mut next_threshold, |locator| {
                    self.right_runs[&locator.run].time(locator)
                });
            if payload_count == 0 && !rows.is_empty() {
                continue;
            }
            retire_payload_slice(
                &mut self.right_runs,
                &mut self.run_bytes,
                &mut self.right_rows,
                &mut self.right_payloads,
                &mut self.right_identity_only,
                rows.slice(0..payload_count),
                &mut retired,
            );
            let (before, after) = bucket.payloads.drop_prefix(payload_count);
            self.index_bytes = self.index_bytes - before + after;
        }
        (retired, next_threshold)
    }

    // Per-key columns are in event-time order, including after restore.
    fn column_before(&self, column: &LocatorColumn, bound: i128) -> bool {
        column
            .view()
            .last()
            .is_none_or(|locator| i128::from(self.right_runs[&locator.run].time(locator)) < bound)
    }

    fn try_retire_right_identities(&mut self, bound: i128) -> Option<EvictionSummary> {
        let identities = self.right_by_key.iter().try_fold(0usize, |total, bucket| {
            self.column_before(&bucket.identities, bound)
                .then(|| total + bucket.identities.len())
        })?;
        if identities != 0 {
            // Keep work proportional to the live identities on sparse watermark steps.
            if identities < self.right_runs.len()
                || !self
                    .right_runs
                    .values()
                    .all(Run::can_clear_identities_densely)
            {
                return None;
            }
            self.clear_right_run_identities();
        }
        for bucket in &mut self.right_by_key {
            self.index_bytes -= std::mem::take(&mut bucket.identities).capacity_bytes();
            // Recovery can retain spare capacity even in an empty payload column.
            let (before, after) = bucket.payloads.drop_prefix(0);
            self.index_bytes = self.index_bytes - before + after;
        }
        self.right_rows = self.right_payloads;
        self.right_identity_only = 0;
        self.right_expiry.identity_next = i128::MAX;
        self.right_expiry.payload_next = self.right_expiry.payload_next.max(i128::from(i64::MIN));
        self.finish_retirement();
        Some(EvictionSummary {
            payloads: 0,
            identities: identities as u64,
        })
    }

    fn clear_right_run_identities(&mut self) {
        self.right_runs.retain(|_, run| {
            #[cfg(test)]
            BULK_IDENTITY_RUN_VISITS.set(BULK_IDENTITY_RUN_VISITS.get() + 1);
            run.clear_identities();
            if run.is_live() {
                true
            } else {
                self.run_bytes -= run.charge();
                false
            }
        });
    }

    fn retire_right_runs(&mut self) -> EvictionSummary {
        let mut summary = EvictionSummary::default();
        for bucket in &mut self.right_by_key {
            let old = std::mem::take(bucket);
            summary.payloads += old.payloads.len() as u64;
            summary.identities += old.identities.len() as u64;
            self.index_bytes -= old.payloads.capacity_bytes() + old.identities.capacity_bytes();
        }
        for run in std::mem::take(&mut self.right_runs).into_values() {
            self.run_bytes -= run.charge();
        }
        self.right_rows = 0;
        self.right_payloads = 0;
        self.right_identity_only = 0;
        self.right_expiry = RightExpiry::EMPTY;
        self.finish_retirement();
        summary
    }

    pub(in crate::operator::asof) fn commit(&mut self, selection: &Selection) -> Result<()> {
        if !self.pending.view().starts_with(&selection.left) {
            return Err(reason(
                &self.name,
                StreamingFailureReason::AsofProtocolError,
                "ASOF output commit is not the selected pending prefix",
            ));
        }
        if selection.len() == self.pending.len() {
            self.retire_all_left();
        } else {
            self.retire_left_rows(&selection.left);
        }
        self.finish_left_commit(selection.len());
        Ok(())
    }

    pub(in crate::operator::asof) fn commit_alignment(&mut self, runs: AlignedRuns) -> Result<()> {
        if self.pending.len() != runs.rows
            || self.pending.first().is_none_or(|row| row.run != runs.left)
        {
            return Err(reason(
                &self.name,
                StreamingFailureReason::AsofProtocolError,
                "ASOF output commit is not the selected pending prefix",
            ));
        }
        self.retire_all_left();
        self.finish_left_commit(runs.rows);
        Ok(())
    }

    fn finish_left_commit(&mut self, count: usize) {
        let (before, after) = self.pending.drop_prefix(count);
        self.adjust_index(before, after);
        self.finish_retirement();
    }

    fn retire_all_left(&mut self) {
        for run in std::mem::take(&mut self.left_runs).into_values() {
            self.run_bytes -= run.charge();
        }
        for column in &mut self.left_by_key {
            self.index_bytes -= column.capacity_bytes();
            *column = LocatorColumn::default();
        }
    }

    fn retire_left_rows(&mut self, left: &[RowLocator]) {
        for locator in left.iter().copied() {
            #[cfg(test)]
            COMMITTED_ROW_VISITS.set(COMMITTED_ROW_VISITS.get() + 1);
            let run = self
                .left_runs
                .get_mut(&locator.run)
                .expect("selected ASOF left run");
            let before = run.charge();
            run.drop_identity(locator);
            run.drop_payload(locator);
            let after = run.charge();
            self.run_bytes = self.run_bytes - before + after;
        }
        let runs = &self.left_runs;
        for column in &mut self.left_by_key {
            let (before, after) = column.retain(|locator| {
                runs.get(&locator.run)
                    .is_some_and(|run| run.has_identity(locator))
            });
            self.index_bytes = self.index_bytes - before + after;
        }
        self.left_runs.retain(|_, run| {
            let live = run.is_live();
            if !live {
                self.run_bytes -= run.charge();
            }
            live
        });
    }

    fn finish_retirement(&mut self) {
        if self.left_runs.is_empty() && self.right_runs.is_empty() && !self.keys.is_empty() {
            self.keys.clear();
            self.pending = LocatorColumn::default();
            self.left_by_key = Vec::new();
            self.right_by_key = Vec::new();
            self.key_ranks = Vec::new();
            self.index_bytes = 0;
            self.right_expiry = RightExpiry::EMPTY;
        }
        self.sync_reservation();
    }

    fn candidate(&self, group: usize, time: i64, cursors: &mut ProbeCursors) -> Option<RowLocator> {
        let right_time = |locator: RowLocator| {
            #[cfg(test)]
            CANDIDATE_TIME_READS.set(CANDIDATE_TIME_READS.get() + 1);
            self.right_runs[&locator.run].time(locator)
        };
        let rows = self.right_by_key.get(group)?.payloads.view();
        #[cfg(feature = "benchmark-internals")]
        let check_tail = !self.legacy_latest_lookup;
        #[cfg(not(feature = "benchmark-internals"))]
        let check_tail = true;
        let (locator, timestamp) =
            cursors.predecessor(group, rows, time, check_tail, right_time)?;
        (i128::from(timestamp) >= i128::from(time) - i128::from(self.spec.tolerance_micros()))
            .then_some(locator)
    }

    pub(in crate::operator::asof) fn state_rows(&self) -> usize {
        self.pending.len() + self.right_rows
    }

    pub(in crate::operator::asof) fn pending_left_rows(&self) -> usize {
        self.pending.len()
    }

    pub(in crate::operator::asof) fn right_payload_rows(&self) -> usize {
        self.right_payloads
    }

    pub(in crate::operator::asof) fn identity_only_rows(&self) -> usize {
        self.right_identity_only
    }

    pub(in crate::operator::asof) fn persistent_bytes(&self) -> usize {
        self.run_bytes
            + self.index_bytes
            + self.keys.logical_bytes()
            + (self.left_runs.len() + self.right_runs.len()) * size_of::<Run>()
    }

    pub(in crate::operator::asof) fn pending_times(&self) -> impl Iterator<Item = i64> + '_ {
        self.pending
            .view()
            .iter()
            .map(|locator| self.left_runs[&locator.run].time(locator))
    }

    pub(in crate::operator::asof) fn right_identities(
        &self,
        threshold: i128,
    ) -> impl Iterator<Item = (i64, bool, bool)> + '_ {
        self.right_by_key.iter().flat_map(move |bucket| {
            let payloads = bucket.payloads.view();
            let witness = payloads
                .partition_point(|locator| {
                    i128::from(self.right_runs[&locator.run].time(locator)) <= threshold
                })
                .checked_sub(1)
                .and_then(|index| payloads.get(index));
            bucket.identities.view().iter().map(move |locator| {
                let run = &self.right_runs[&locator.run];
                let dominated = witness.is_some_and(|witness| {
                    compare_identity(&self.right_runs, witness, locator) == Ordering::Greater
                });
                (run.time(locator), run.has_payload(locator), dominated)
            })
        })
    }

    pub(super) fn index_capacities(&self) -> IndexCapacities {
        IndexCapacities {
            pending: self.pending.capacity_bytes() as u64,
            left: self
                .left_by_key
                .iter()
                .map(|column| column.capacity_bytes() as u64)
                .collect(),
            right_payloads: self
                .right_by_key
                .iter()
                .map(|bucket| bucket.payloads.capacity_bytes() as u64)
                .collect(),
            right_identities: self
                .right_by_key
                .iter()
                .map(|bucket| bucket.identities.capacity_bytes() as u64)
                .collect(),
        }
    }

    pub(super) fn restore_index_capacities(&mut self, capacities: &IndexCapacities) -> Result<()> {
        if capacities.left.len() != self.keys.len()
            || capacities.right_payloads.len() != self.keys.len()
            || capacities.right_identities.len() != self.keys.len()
        {
            return Err(self.state_limit());
        }
        let target = std::iter::once(capacities.pending)
            .chain(capacities.left.iter().copied())
            .chain(capacities.right_payloads.iter().copied())
            .chain(capacities.right_identities.iter().copied())
            .try_fold(0_u64, u64::checked_add)
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or_else(|| self.state_limit())?;
        if target > self.index_bytes {
            self.reservation
                .try_grow(target - self.index_bytes)
                .map_err(|_| self.state_limit())?;
        }
        self.pending
            .restore_capacity(capacities.pending)
            .ok_or_else(|| self.state_limit())?;
        for (column, bytes) in self.left_by_key.iter_mut().zip(&capacities.left) {
            if column.restore_capacity(*bytes).is_none() {
                return Err(self.state_limit());
            }
        }
        self.right_expiry = RightExpiry::UNKNOWN;
        for ((bucket, payloads), identities) in self
            .right_by_key
            .iter_mut()
            .zip(&capacities.right_payloads)
            .zip(&capacities.right_identities)
        {
            if bucket.payloads.restore_capacity(*payloads).is_none() {
                return Err(self.state_limit());
            }
            if bucket.identities.restore_capacity(*identities).is_none() {
                return Err(self.state_limit());
            }
        }
        self.index_bytes = target;
        self.sync_reservation();
        Ok(())
    }

    pub(in crate::operator::asof) fn is_empty(&self) -> bool {
        self.state_rows() == 0
    }
}

fn identity_prefix_len(
    rows: LocatorSlice<'_>,
    bound: i128,
    next_bound: &mut i128,
    time: impl Fn(RowLocator) -> i64,
) -> usize {
    let expired = match rows.len() {
        0 => return 0,
        1 => {
            let t0 = i128::from(time(rows.index(0)));
            if t0 >= bound {
                *next_bound = (*next_bound).min(t0 + 1);
                return 0;
            }
            return 1;
        }
        _ => {
            let t0 = i128::from(time(rows.index(0)));
            if t0 >= bound {
                *next_bound = (*next_bound).min(t0 + 1);
                return 0;
            }
            rows.partition_point(|locator| i128::from(time(locator)) < bound)
        }
    };
    if expired < rows.len() {
        let surviving = i128::from(time(rows.index(expired)));
        *next_bound = (*next_bound).min(surviving + 1);
    }
    expired
}

struct ThresholdBoundary {
    visible: usize,
    last_le: Option<(usize, i128)>,
    first_gt: Option<(usize, i128)>,
}

fn search_threshold_boundary(
    rows: LocatorSlice<'_>,
    threshold: i128,
    time: &impl Fn(RowLocator) -> i64,
) -> ThresholdBoundary {
    let mut lo = 0_usize;
    let mut hi = rows.len();
    let mut last_le: Option<(usize, i128)> = None;
    let mut first_gt: Option<(usize, i128)> = None;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let t = i128::from(time(rows.index(mid)));
        if t <= threshold {
            last_le = Some((mid, t));
            lo = mid + 1;
        } else {
            first_gt = Some((mid, t));
            hi = mid;
        }
    }
    ThresholdBoundary {
        visible: lo,
        last_le,
        first_gt,
    }
}

fn update_bucket_next_threshold(
    rows: LocatorSlice<'_>,
    expired: usize,
    tolerance: i128,
    surviving: (Option<i128>, Option<i128>),
    next_threshold: &mut i128,
    time: &impl Fn(RowLocator) -> i64,
) {
    let len = rows.len();
    if expired >= len {
        return;
    }
    let t0 = surviving
        .0
        .unwrap_or_else(|| i128::from(time(rows.index(expired))));
    let mut bucket_next = t0 + tolerance + 1;
    if expired + 1 < len {
        let t1 = surviving
            .1
            .unwrap_or_else(|| i128::from(time(rows.index(expired + 1))));
        bucket_next = bucket_next.min(t1);
    }
    *next_threshold = (*next_threshold).min(bucket_next);
}

fn payload_prefix_len(
    rows: LocatorSlice<'_>,
    threshold: i128,
    tolerance: u64,
    next_threshold: &mut i128,
    time: impl Fn(RowLocator) -> i64,
) -> usize {
    let tolerance = i128::from(tolerance);
    if rows.is_empty() {
        return 0;
    }
    if rows.len() == 1 {
        let t0 = i128::from(time(rows.index(0)));
        if t0 + tolerance >= threshold {
            *next_threshold = (*next_threshold).min(t0 + tolerance + 1);
            return 0;
        }
        return 1;
    }
    // Binary-search for the first row strictly after `threshold`, caching the
    // boundary timestamps read during the search so updating `next_threshold`
    // incurs zero extra timestamp lookups on long histories.
    let ThresholdBoundary {
        visible,
        last_le,
        first_gt,
    } = search_threshold_boundary(rows, threshold, &time);
    let (expired, surviving) = if let Some(last) = visible.checked_sub(1) {
        let t_last = last_le
            .filter(|&(idx, _)| idx == last)
            .map_or_else(|| i128::from(time(rows.index(last))), |(_, t)| t);
        let t_vis = first_gt.filter(|&(idx, _)| idx == visible).map(|(_, t)| t);
        if t_last + tolerance < threshold {
            (visible, (t_vis, None))
        } else {
            (last, (Some(t_last), t_vis))
        }
    } else {
        let t0 = first_gt.filter(|&(idx, _)| idx == 0).map(|(_, t)| t);
        (0, (t0, None))
    };
    update_bucket_next_threshold(rows, expired, tolerance, surviving, next_threshold, &time);
    expired
}

fn retire_identity_slice(
    right_runs: &mut BTreeMap<u64, Run>,
    run_bytes: &mut usize,
    right_rows: &mut usize,
    right_identity_only: &mut usize,
    rows: LocatorSlice<'_>,
    retired: &mut u64,
) {
    if rows.is_empty() {
        return;
    }
    match rows {
        LocatorSlice::Strided(strided) => {
            retire_from_run(right_runs, run_bytes, strided.run, |run| {
                for offset in 0..strided.len() {
                    retire_one_identity(
                        run,
                        strided.index(offset),
                        right_rows,
                        right_identity_only,
                        retired,
                    );
                }
            });
        }
        LocatorSlice::Slice(slice) => {
            for span in slice.chunk_by(|a, b| a.run == b.run) {
                retire_from_run(right_runs, run_bytes, span[0].run, |run| {
                    for &locator in span {
                        retire_one_identity(run, locator, right_rows, right_identity_only, retired);
                    }
                });
            }
        }
    }
}

fn retire_one_identity(
    run: &mut Run,
    locator: RowLocator,
    right_rows: &mut usize,
    right_identity_only: &mut usize,
    retired: &mut u64,
) {
    let has_payload = run.has_payload(locator);
    if run.drop_identity(locator) {
        *retired += 1;
        if !has_payload {
            *right_rows -= 1;
            *right_identity_only -= 1;
        }
    }
}

fn retire_payload_slice(
    right_runs: &mut BTreeMap<u64, Run>,
    run_bytes: &mut usize,
    right_rows: &mut usize,
    right_payloads: &mut usize,
    right_identity_only: &mut usize,
    rows: LocatorSlice<'_>,
    retired: &mut u64,
) {
    if rows.is_empty() {
        return;
    }
    match rows {
        LocatorSlice::Strided(strided) => {
            retire_from_run(right_runs, run_bytes, strided.run, |run| {
                for offset in 0..strided.len() {
                    retire_one_payload(
                        run,
                        strided.index(offset),
                        right_rows,
                        right_payloads,
                        right_identity_only,
                        retired,
                    );
                }
            });
        }
        LocatorSlice::Slice(slice) => {
            for span in slice.chunk_by(|a, b| a.run == b.run) {
                retire_from_run(right_runs, run_bytes, span[0].run, |run| {
                    for &locator in span {
                        retire_one_payload(
                            run,
                            locator,
                            right_rows,
                            right_payloads,
                            right_identity_only,
                            retired,
                        );
                    }
                });
            }
        }
    }
}

fn retire_one_payload(
    run: &mut Run,
    locator: RowLocator,
    right_rows: &mut usize,
    right_payloads: &mut usize,
    right_identity_only: &mut usize,
    retired: &mut u64,
) {
    let has_identity = run.has_identity(locator);
    if run.drop_payload(locator) {
        *retired += 1;
        *right_payloads -= 1;
        if has_identity {
            *right_identity_only += 1;
        } else {
            *right_rows -= 1;
        }
    }
}

fn retire_from_run(
    runs: &mut BTreeMap<u64, Run>,
    run_bytes: &mut usize,
    id: u64,
    retire: impl FnOnce(&mut Run),
) {
    #[cfg(test)]
    RETIRE_RUN_LOOKUPS.set(RETIRE_RUN_LOOKUPS.get() + 1);
    let std::collections::btree_map::Entry::Occupied(mut entry) = runs.entry(id) else {
        unreachable!("retained ASOF right run");
    };
    *run_bytes -= entry.get().charge();
    retire(entry.get_mut());
    if entry.get().is_live() {
        *run_bytes += entry.get().charge();
    } else {
        entry.remove();
    }
}

#[derive(Clone, Copy)]
struct PackedLeftKey {
    time: i64,
    rank: u32,
    row: u32,
}

#[inline]
fn compare_packed_left(run: &Run, left: PackedLeftKey, right: PackedLeftKey) -> Ordering {
    left.time
        .cmp(&right.time)
        .then_with(|| left.rank.cmp(&right.rank))
        .then_with(|| {
            let l = RowLocator {
                run: 0,
                row: left.row,
            };
            let r = RowLocator {
                run: 0,
                row: right.row,
            };
            run.compare_sequence(l, run, r)
        })
}

fn pack_left_keys(
    run: &Run,
    key_ranks: &[u32],
    range: std::ops::Range<usize>,
) -> Vec<PackedLeftKey> {
    let times = run.times();
    range
        .map(|row| {
            let row_u32 = u32::try_from(row).expect("ASOF run row fits u32");
            let group = run.group(RowLocator {
                run: 0,
                row: row_u32,
            });
            PackedLeftKey {
                time: times[row],
                rank: key_ranks[group.index()],
                row: row_u32,
            }
        })
        .collect()
}

fn merge_packed_runs(run: &Run, a: &[PackedLeftKey], b: &[PackedLeftKey]) -> Vec<PackedLeftKey> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if compare_packed_left(run, a[i], b[j]) == Ordering::Greater {
            out.push(b[j]);
            j += 1;
        } else {
            out.push(a[i]);
            i += 1;
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

fn parallel_merge_packed(run: &Run, mut runs: Vec<Vec<PackedLeftKey>>) -> Vec<PackedLeftKey> {
    while runs.len() > 1 {
        let mut pairs = Vec::with_capacity(runs.len() / 2);
        let mut iter = runs.into_iter();
        let mut leftover = None;
        while let Some(a) = iter.next() {
            if let Some(b) = iter.next() {
                pairs.push((a, b));
            } else {
                leftover = Some(a);
            }
        }
        runs = std::thread::scope(|scope| {
            let handles = pairs
                .iter()
                .map(|(a, b)| scope.spawn(|| merge_packed_runs(run, a, b)))
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|h| h.join().expect("ASOF left merge lane panicked"))
                .collect::<Vec<_>>()
        });
        if let Some(rem) = leftover {
            runs.push(rem);
        }
    }
    runs.pop().unwrap_or_default()
}

fn sort_packed_parallel(run: &Run, key_ranks: &[u32], workers: usize) -> Vec<PackedLeftKey> {
    let rows = run.rows();
    let lanes = workers.clamp(2, 8);
    let chunk = rows.div_ceil(lanes);
    let sorted_runs = std::thread::scope(|scope| {
        let handles = (0..lanes)
            .filter_map(|lane| {
                let start = (lane * chunk).min(rows);
                let end = ((lane + 1) * chunk).min(rows);
                (start < end).then(|| {
                    scope.spawn(move || {
                        let mut keys = pack_left_keys(run, key_ranks, start..end);
                        keys.sort_unstable_by(|&a, &b| compare_packed_left(run, a, b));
                        keys
                    })
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|h| h.join().expect("ASOF left sort lane panicked"))
            .collect::<Vec<_>>()
    });
    parallel_merge_packed(run, sorted_runs)
}

fn sort_fresh_left_locators(
    run: &Run,
    run_id: u64,
    key_ranks: &[u32],
    workers: usize,
) -> Vec<RowLocator> {
    let times = run.times();
    if times.is_sorted() {
        let mut locators = Run::fresh_locators(run_id, run.rows()).collect::<Vec<_>>();
        let mut offset = 0usize;
        for span in times.chunk_by(|a, b| a == b) {
            let end = offset + span.len();
            if span.len() > 1 {
                locators[offset..end].sort_unstable_by(|left, right| {
                    key_ranks[run.group(*left).index()]
                        .cmp(&key_ranks[run.group(*right).index()])
                        .then_with(|| run.compare_sequence(*left, run, *right))
                });
            }
            offset = end;
        }
        return locators;
    }
    let packed = if workers >= 2 && run.rows() >= 32_768 {
        sort_packed_parallel(run, key_ranks, workers)
    } else {
        let mut keys = pack_left_keys(run, key_ranks, 0..run.rows());
        keys.sort_unstable_by(|&a, &b| compare_packed_left(run, a, b));
        keys
    };
    packed
        .into_iter()
        .map(|key| RowLocator {
            run: run_id,
            row: key.row,
        })
        .collect()
}

fn single_non_null_string_key(keys: &[ArrayRef]) -> Option<&StringArray> {
    let [key] = keys else {
        return None;
    };
    key.as_any()
        .downcast_ref::<StringArray>()
        .filter(|strings| strings.null_count() == 0)
}

fn admission_preflight_charge(
    record: &RecordBatch,
    declaration: &AsofJoinSide,
    accepted: &admission::AcceptedRows,
) -> usize {
    let selected_rows = accepted.count;
    let (sequence_charge, encoded_extent) =
        declaration
            .sequence_by()
            .iter()
            .fold((0usize, 0usize), |(charge, extent), name| {
                let index = record.schema().index_of(name).expect("validated sequence");
                let selected =
                    super::run::logical_array_selection_charge(record.column(index), accepted);
                (
                    charge.saturating_add(selected),
                    extent.saturating_add(selected.saturating_add(selected_rows * 64)),
                )
            });
    super::run::logical_record_selection_charge(record, accepted).saturating_add(
        sequence_charge.saturating_mul(super::run::sequence_tuple_copy_count([encoded_extent])),
    )
}

fn extract_key_arrays(record: &RecordBatch, declaration: &AsofJoinSide) -> Result<Vec<ArrayRef>> {
    declaration
        .keys()
        .iter()
        .map(|name| {
            record
                .schema()
                .index_of(name)
                .map(|index| record.column(index).clone())
                .map_err(|error| arrow_error(&error))
        })
        .collect()
}

fn replace_projected_column(
    total: usize,
    column: &LocatorColumn,
    incoming: usize,
) -> Option<usize> {
    if incoming == 0 {
        return Some(total);
    }
    let projected = (column.len() + incoming).checked_mul(size_of::<RowLocator>())?;
    total
        .checked_sub(column.capacity_bytes())?
        .checked_add(projected)
}

#[cfg(test)]
mod tests {
    use super::super::tests::{admit, record, spec, state};
    use super::{LocatorSlice, RowLocator, Run, admission, payload_prefix_len};
    use std::cell::Cell;

    #[test]
    fn ordered_right_run_allocates_one_shared_position_column() {
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use std::sync::Arc;

        const ROWS: usize = 16_384;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 << 20));
        let declaration = spec(0, ROWS as u64, 16 << 20);
        let mut state = state(&declaration, &pool);
        let input = record(
            &(0..i64::try_from(ROWS).unwrap())
                .map(|i| (1, i, i, None))
                .collect::<Vec<_>>(),
        );
        let prepared = state
            .prepare_run(
                admission::PreparedRecord::Input(&input),
                declaration.right(),
                admission::ValidatedInput {
                    index: 1,
                    accepted: ROWS as u64,
                    watermark: None,
                },
                None,
                &mut || Ok(()),
            )
            .unwrap();
        let allocation = allocation_counter::measure(|| {
            state.install_prepared_run(1, prepared).unwrap();
        });
        assert_eq!(state.right_by_key[0].payloads.len(), ROWS);
        assert_eq!(state.right_by_key[0].identities.len(), ROWS);
        let column = ROWS * size_of::<RowLocator>();
        // Allow the key and run bookkeeping but no second full-size vector.
        let bound = column + column / 4;
        assert!(allocation.bytes_max <= bound as u64, "{allocation:?}");
        assert!(allocation.bytes_total <= bound as u64, "{allocation:?}");
        drop(state);
        assert_eq!(pool.reserved(), 0);
    }

    #[test]
    fn right_indexes_split_on_append_after_partial_payload_eviction() {
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use std::sync::Arc;

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
        let mut state = state(&spec(0, 128, 1 << 20), &pool);
        let rows = |start| {
            record(
                &(start..start + 16)
                    .rev()
                    .map(|i| (1, i, i, None))
                    .collect::<Vec<_>>(),
            )
        };
        for start in [0, 16] {
            admit(&mut state, 1, &rows(start)).unwrap();
            let bucket = &state.right_by_key[0];
            assert!(std::ptr::eq(
                bucket.payloads.rows(),
                bucket.identities.rows()
            ));
        }
        let retired = state.evict(super::super::Progress {
            left_watermark: Some(8),
            ..super::super::Progress::default()
        });
        assert_eq!((retired.payloads, retired.identities), (8, 0));
        admit(&mut state, 1, &rows(32)).unwrap();
        let bucket = &state.right_by_key[0];
        assert_eq!((bucket.payloads.len(), bucket.identities.len()), (40, 48));
        assert_eq!(bucket.payloads.rows(), &bucket.identities.rows()[8..]);
        assert!(matches!(
            admit(&mut state, 1, &record(&[(1, 3, 3, None)])),
            Err(crate::CalcFlowError::OperatorReason {
                reason_code: crate::StreamingFailureReason::AsofDuplicateIdentity,
                ..
            })
        ));
        drop(state);
        assert_eq!(pool.reserved(), 0);
    }

    fn reference_prefix(times: &[i64], threshold: i128, tolerance: u64) -> usize {
        let expired = times
            .iter()
            .filter(|&&time| i128::from(time) + i128::from(tolerance) < threshold)
            .count();
        let visible = times
            .iter()
            .filter(|&&time| i128::from(time) <= threshold)
            .count();
        expired.max(visible.saturating_sub(1))
    }

    fn measure_prefix(times: &[i64], threshold: i128, tolerance: u64) -> usize {
        let reads = Cell::new(0);
        let rows = Run::fresh_locators(0, times.len()).collect::<Vec<_>>();
        let mut next_threshold = i128::MAX;
        let prefix = payload_prefix_len(
            LocatorSlice::Slice(&rows),
            threshold,
            tolerance,
            &mut next_threshold,
            |locator| {
                reads.set(reads.get() + 1);
                times[locator.row as usize]
            },
        );
        assert_eq!(prefix, reference_prefix(times, threshold, tolerance));
        reads.get()
    }

    #[test]
    fn test_payload_prefix_preserves_timestamp_boundaries() {
        for times in [
            &[][..],
            &[0],
            &[7, 7, 7],
            &[i64::MIN, i64::MIN, 0, 0, i64::MAX],
        ] {
            for tolerance in [0, 7, u64::MAX] {
                for threshold in [
                    i128::MIN,
                    i128::from(i64::MIN),
                    -1,
                    0,
                    6,
                    7,
                    8,
                    14,
                    15,
                    i128::from(i64::MAX),
                    i128::MAX,
                ] {
                    measure_prefix(times, threshold, tolerance);
                }
            }
        }
    }

    #[test]
    fn test_payload_prefix_bounds_reads_for_long_history() {
        let times = (0..128).collect::<Vec<_>>();
        let reads = measure_prefix(&times, 64, 17);
        assert!(reads <= 9, "128-row prefix read {reads} timestamps");
    }

    #[test]
    fn test_payload_prefix_reads_singleton_once() {
        assert_eq!(measure_prefix(&[7], 14, 7), 1);
        assert_eq!(measure_prefix(&[7], 15, 7), 1);
    }

    fn periodic_utf8_fixture(
        rows: usize,
        period: usize,
    ) -> (
        datafusion::arrow::datatypes::SchemaRef,
        crate::operator::asof::StreamAsofJoinSpec,
        datafusion::arrow::record_batch::RecordBatch,
    ) {
        use crate::operator::asof::{AsofJoinSide, AsofStateLimits, StreamAsofJoinSpec};
        use datafusion::arrow::{
            array::{Float64Array, Int64Array, StringArray, TimestampMicrosecondArray},
            datatypes::{DataType, Field, Schema, TimeUnit},
            record_batch::RecordBatch,
        };
        use std::{sync::Arc, time::Duration};

        let schema = Arc::new(Schema::new(vec![
            Field::new("symbol", DataType::Utf8, false),
            Field::new(
                "event_time",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("sequence", DataType::Int64, false),
            Field::new("price", DataType::Float64, false),
        ]));
        let side = |prefix: &str| {
            AsofJoinSide::new(
                vec!["symbol".into()],
                "event_time".into(),
                vec!["sequence".into()],
                prefix.into(),
            )
            .unwrap()
        };
        let declaration = StreamAsofJoinSpec::new(
            side("left"),
            side("right"),
            Duration::from_micros(5),
            AsofStateLimits::new((2 * rows) as u64, 64 << 20).unwrap(),
        )
        .unwrap();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from_iter_values(
                    (0..rows).map(|row| format!("sym_{:03}", row % period)),
                )),
                Arc::new(
                    TimestampMicrosecondArray::from_iter_values(
                        (0..rows).map(|row| i64::try_from(row / period).unwrap() * 10),
                    )
                    .with_timezone("UTC"),
                ),
                Arc::new(Int64Array::from_iter_values(
                    0..i64::try_from(rows).unwrap(),
                )),
                Arc::new(Float64Array::from_iter_values(
                    (0..rows).map(|row| f64::from(u32::try_from(row).unwrap()) * 0.5),
                )),
            ],
        )
        .unwrap();
        (schema, declaration, batch)
    }

    #[test]
    fn periodic_utf8_runs_use_zero_alloc_strided_indexes_with_exact_checkpoint_parity() {
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use std::sync::Arc;

        const ROWS: usize = 16_384;
        const PERIOD: usize = 64;
        let (schema, declaration, batch) = periodic_utf8_fixture(ROWS, PERIOD);
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
        let mut state = super::ColumnarState::new(
            "asof-strided",
            &declaration,
            [schema.clone(), schema.clone()],
            &pool,
        )
        .unwrap();
        let locator_vec_bytes = (ROWS * size_of::<RowLocator>()) as u64;
        for index in [1, 0] {
            let alloc = allocation_counter::measure(|| {
                state
                    .admit(
                        admission::PreparedRecord::Input(&batch),
                        admission::ValidatedInput {
                            index,
                            accepted: ROWS as u64,
                            watermark: None,
                        },
                        &mut || Ok(()),
                    )
                    .unwrap();
            });
            assert!(
                alloc.bytes_max < locator_vec_bytes / 2,
                "periodic side {index} admission allocated too much: {alloc:?}"
            );
        }
        let segments = state.capture(64 << 20).unwrap();
        let restored = super::ColumnarState::restore(
            "asof-strided",
            &declaration,
            &[schema.clone(), schema],
            &pool,
            &segments,
        )
        .unwrap();
        assert_eq!(restored.persistent_bytes(), state.persistent_bytes());
        assert!(state.complete_alignment(ROWS).is_some());
    }

    #[test]
    fn shifted_periodic_alignment_succeeds_even_with_strictly_earlier_right_history() {
        use datafusion::arrow::array::{
            Float64Array, Int64Array, StringArray, TimestampMicrosecondArray,
        };
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use std::sync::Arc;

        const ROWS: usize = 2_048;
        const PERIOD: usize = 64;
        let (schema, declaration, _) = periodic_utf8_fixture(ROWS + 128, PERIOD);
        let make = |base: i64, rows: usize| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(StringArray::from_iter_values(
                        (0..rows).map(|row| format!("sym_{:03}", row % PERIOD)),
                    )),
                    Arc::new(
                        TimestampMicrosecondArray::from_iter_values(
                            (0..rows).map(|row| base + i64::try_from(row / PERIOD).unwrap() * 10),
                        )
                        .with_timezone("UTC"),
                    ),
                    Arc::new(Int64Array::from_iter_values(
                        0..i64::try_from(rows).unwrap(),
                    )),
                    Arc::new(Float64Array::from_iter_values(
                        (0..rows).map(|row| f64::from(u32::try_from(row).unwrap())),
                    )),
                ],
            )
            .unwrap()
        };
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
        let mut state = super::ColumnarState::new(
            "asof-shifted-align",
            &declaration,
            [schema.clone(), schema.clone()],
            &pool,
        )
        .unwrap();
        // Earlier retained right history at t = 0..20, then shifted chunk at t = 100..410 vs left 103..413.
        for (side, batch) in [
            (1, make(0, 128)),
            (1, make(100, ROWS)),
            (0, make(103, ROWS)),
        ] {
            state
                .admit(
                    admission::PreparedRecord::Input(&batch),
                    admission::ValidatedInput {
                        index: side,
                        accepted: batch.num_rows() as u64,
                        watermark: None,
                    },
                    &mut || Ok(()),
                )
                .unwrap();
        }
        let aligned = state.complete_alignment(ROWS).expect("shifted alignment");
        let selection = state.select_prefix(ROWS);
        assert_eq!(aligned.rows, selection.len());
        assert_eq!(selection.matched(), ROWS);
        assert!(selection.right.iter().all(|loc| loc.run == aligned.right));
    }

    #[test]
    fn p9_s31_right_expiry_cache_skips_multi_row_buckets_when_threshold_not_reached() {
        use datafusion::arrow::array::{
            Float64Array, Int64Array, StringArray, TimestampMicrosecondArray,
        };
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use std::sync::Arc;

        const PERIOD: usize = 16;
        const ROWS: usize = PERIOD * 3;
        let (schema, declaration, _) = periodic_utf8_fixture(ROWS, PERIOD);
        let right = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from_iter_values(
                    (0..ROWS).map(|row| format!("sym_{:03}", row % PERIOD)),
                )),
                Arc::new(
                    TimestampMicrosecondArray::from_iter_values(
                        (0..ROWS).map(|row| 1_000 + i64::try_from(row / PERIOD).unwrap() * 100),
                    )
                    .with_timezone("UTC"),
                ),
                Arc::new(Int64Array::from_iter_values(
                    0..i64::try_from(ROWS).unwrap(),
                )),
                Arc::new(Float64Array::from_iter_values(vec![1.0; ROWS])),
            ],
        )
        .unwrap();
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
        let mut state = super::ColumnarState::new(
            "asof-expiry-cache",
            &declaration,
            [schema.clone(), schema],
            &pool,
        )
        .unwrap();
        state
            .admit(
                admission::PreparedRecord::Input(&right),
                admission::ValidatedInput {
                    index: 1,
                    accepted: right.num_rows() as u64,
                    watermark: None,
                },
                &mut || Ok(()),
            )
            .unwrap();
        // Prime expiry bounds at watermark 500 (well below earliest row at 1000).
        let first = state.evict(super::Progress {
            left_watermark: Some(500),
            right_watermark: Some(500),
            left_ended: false,
            right_ended: false,
        });
        assert_eq!(first, super::EvictionSummary::default());
        // Advance watermark to 900 (still below 1000); cached bounds must skip all buckets.
        super::PREFIX_BUCKET_VISITS.set([0, 0]);
        let second = state.evict(super::Progress {
            left_watermark: Some(900),
            right_watermark: Some(900),
            left_ended: false,
            right_ended: false,
        });
        assert_eq!(second, super::EvictionSummary::default());
        assert_eq!(
            super::PREFIX_BUCKET_VISITS.get(),
            [0, 0],
            "multi-row buckets should retain exact expiry bounds and skip scans"
        );
    }

    #[test]
    fn p9_s31_right_admit_does_not_eagerly_rebuild_key_ranks() {
        use datafusion::arrow::array::{
            Float64Array, Int64Array, StringArray, TimestampMicrosecondArray,
        };
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use std::sync::Arc;

        const PERIOD: usize = 32;
        const ROWS: usize = PERIOD * 2;
        let (schema, declaration, _) = periodic_utf8_fixture(ROWS, PERIOD);
        let right = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from_iter_values(
                    (0..ROWS).map(|row| format!("sym_{:03}", row % PERIOD)),
                )),
                Arc::new(
                    TimestampMicrosecondArray::from_iter_values(
                        (0..ROWS).map(|row| 1_000 + i64::try_from(row / PERIOD).unwrap() * 100),
                    )
                    .with_timezone("UTC"),
                ),
                Arc::new(Int64Array::from_iter_values(
                    0..i64::try_from(ROWS).unwrap(),
                )),
                Arc::new(Float64Array::from_iter_values(vec![1.0; ROWS])),
            ],
        )
        .unwrap();
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
        let mut state = super::ColumnarState::new(
            "asof-lazy-ranks",
            &declaration,
            [schema.clone(), schema],
            &pool,
        )
        .unwrap();
        state
            .admit(
                admission::PreparedRecord::Input(&right),
                admission::ValidatedInput {
                    index: 1,
                    accepted: right.num_rows() as u64,
                    watermark: None,
                },
                &mut || Ok(()),
            )
            .unwrap();
        assert!(
            state.key_ranks.is_empty(),
            "right-side admission should defer key_ranks sorting until left tie-breaking needs it"
        );
    }
}
