use super::{
    Bucket, LiveRun, LocatorEntry, RowLocator, Run, RunCharge, RunId, RunState, RunStateSnapshot,
    Side,
};
use crate::operator::keyed::{GroupId, KeyStore};
use crate::state::v4::native::{NativePage, NativePageChange, NativePageSet};
use crate::{CalcFlowError, EventTime, Result, StateSegment};
use datafusion::arrow::{
    array::{Array, ArrayRef, Int64Array, UInt8Array, UInt32Array, UInt64Array},
    datatypes::{DataType, Field, Schema},
    ipc::reader::FileReader,
    record_batch::RecordBatch,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::Cursor,
    sync::{Arc, LazyLock},
};

const MIN_PACKED_BUCKETS: usize = 8;
const MAX_PACKED_BUCKETS: usize = 128;
const MAX_PACKED_LOCATORS: usize = 16_384;
const MAX_PACKED_EXPIRATION_LOCATORS: usize = 4 * MAX_PACKED_LOCATORS;
const PER_KEY_CONTROL_VERSION: u32 = 1;
const PACKED_CONTROL_VERSION: u32 = 2;
const COMBINED_CONTROL_VERSION: u32 = 3;
const PACKED_BUCKET_PAGES: [&str; 2] = ["left/buckets", "right/buckets"];

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Control {
    version: u32,
    next_run: u64,
    next_output: u64,
    match_limit_failures: u64,
    sides: [SideControl; 2],
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SideControl {
    next_row_id: u64,
    rows: u64,
    bytes: u64,
    expiration_head: u64,
}

#[derive(Default)]
pub(in crate::operator::join) struct NativePageCache {
    runs: [BTreeMap<RunId, CachedRunPages>; 2],
    groups: [BTreeMap<GroupId, NativePage>; 2],
    packed_buckets: [Option<NativePage>; 2],
    combine_expiration: bool,
    prefer_packed: [bool; 2],
    retired_packing: [bool; 2],
    expiration: [Option<NativePage>; 2],
    control: Option<(Control, NativePage)>,
    pub(in crate::operator::join) lineage: Option<Arc<NativePageSet>>,
    initialized: bool,
    #[cfg(test)]
    reused_identities: usize,
    #[cfg(test)]
    reused_indexes: usize,
}

struct CachedRunPages {
    payload: NativePage,
    identity: NativePage,
    head: usize,
    released_bytes: usize,
}

impl NativePageCache {
    pub(in crate::operator::join) fn new(combine_expiration: bool) -> Self {
        Self {
            combine_expiration,
            ..Self::default()
        }
    }

    pub(in crate::operator::join) fn remember_restored_packing(
        &mut self,
        segments: &BTreeMap<String, StateSegment>,
    ) {
        self.prefer_packed = PACKED_BUCKET_PAGES.map(|name| segments.contains_key(name));
    }

    #[cfg(test)]
    pub(in crate::operator::join) fn reuse_counts(&self) -> [usize; 2] {
        [self.reused_identities, self.reused_indexes]
    }
}

pub(super) fn capture(
    state: &mut RunState,
    epoch: crate::Epoch,
    cache: &mut NativePageCache,
) -> Result<NativePageSet> {
    let epoch = epoch.as_u64();
    let initialized = cache.initialized;
    let mut changes = Vec::new();
    for side in 0..2 {
        let dirty = if initialized {
            state.dirty.runs[side].clone()
        } else {
            state.sides[side].runs.keys().copied().collect()
        };
        #[cfg(test)]
        if initialized {
            let dirty_existing = dirty
                .iter()
                .filter(|id| cache.runs[side].contains_key(id))
                .count();
            cache.reused_identities += cache.runs[side].len().saturating_sub(dirty_existing);
        }
        for id in dirty {
            capture_run(state, side, id, epoch, cache, &mut changes)?;
        }
        capture_buckets(state, side, epoch, cache, &mut changes)?;
        capture_expiration(state, side, epoch, cache, &mut changes)?;
    }
    let control = Control {
        version: control_version(
            cache.packed_buckets.iter().any(Option::is_some),
            cache.combine_expiration,
        ),
        next_run: state.next_run,
        next_output: state.next_output,
        match_limit_failures: state.match_limit_failures,
        sides: state.sides.each_ref().map(|side| SideControl {
            next_row_id: side.next_row_id,
            rows: u64::try_from(side.rows).expect("state rows fit u64"),
            bytes: u64::try_from(side.bytes).expect("state bytes fit u64"),
            expiration_head: u64::try_from(side.expiration_head).expect("expiration head fits u64"),
        }),
    };
    let control_page = if let Some((previous, page)) = &cache.control
        && previous == &control
    {
        page.clone()
    } else {
        let page = NativePage::json(
            "control",
            serde_json::to_value(&control).map_err(|error| page_error(error.to_string()))?,
            epoch,
            0..0,
        );
        changes.push(NativePageChange::upsert(
            page.clone(),
            cache.control.as_ref().map(|(_, previous)| previous),
        )?);
        page
    };
    cache.control = Some((control, control_page));
    cache.initialized = true;
    NativePageSet::new(cache.lineage.clone(), changes)
}

fn control_version(packed: bool, combine_expiration: bool) -> u32 {
    match (packed, combine_expiration) {
        (true, true) => COMBINED_CONTROL_VERSION,
        (true, false) => PACKED_CONTROL_VERSION,
        (false, _) => PER_KEY_CONTROL_VERSION,
    }
}

fn capture_expiration(
    state: &RunState,
    side: usize,
    epoch: u64,
    cache: &mut NativePageCache,
    changes: &mut Vec<NativePageChange>,
) -> Result<()> {
    if cache.combine_expiration && cache.packed_buckets[side].is_some() {
        if let Some(previous) = cache.expiration[side].take() {
            changes.push(NativePageChange::remove(&previous)?);
        }
        return Ok(());
    }
    capture_standalone_expiration(state, side, epoch, cache, changes)
}

fn capture_standalone_expiration(
    state: &RunState,
    side: usize,
    epoch: u64,
    cache: &mut NativePageCache,
    changes: &mut Vec<NativePageChange>,
) -> Result<()> {
    if cache.initialized && cache.expiration[side].is_some() && !state.dirty.expiration[side] {
        #[cfg(test)]
        {
            cache.reused_indexes += 1;
        }
        return Ok(());
    }
    let prefix = if side == 0 { "left" } else { "right" };
    let rows = u64::try_from(state.sides[side].expiration.len())
        .map_err(|_| page_error("expiration rows exceed u64"))?;
    let page = NativePage::arrow(
        format!("{prefix}/expiration"),
        &expiration_record(&state.sides[side])?,
        epoch,
        0..rows,
    );
    changes.push(NativePageChange::upsert(
        page.clone(),
        cache.expiration[side].as_ref(),
    )?);
    cache.expiration[side] = Some(page);
    Ok(())
}

fn packed_bucket_rows(buckets: &BTreeMap<GroupId, Bucket>) -> Option<usize> {
    if buckets.len() > MAX_PACKED_BUCKETS {
        return None;
    }
    buckets.values().try_fold(0usize, |rows, bucket| {
        rows.checked_add(bucket.entries.len())
            .filter(|rows| *rows <= MAX_PACKED_LOCATORS)
    })
}

fn packed_index_rows(side: &Side, combine_expiration: bool) -> Option<usize> {
    let buckets = packed_bucket_rows(&side.buckets)?;
    if !combine_expiration {
        return Some(buckets);
    }
    let expiration = side.expiration.len();
    if expiration > MAX_PACKED_EXPIRATION_LOCATORS {
        return None;
    }
    buckets.checked_add(expiration)
}

fn capture_buckets(
    state: &RunState,
    side: usize,
    epoch: u64,
    cache: &mut NativePageCache,
    changes: &mut Vec<NativePageChange>,
) -> Result<()> {
    let packed_expiration_dirty =
        cache.combine_expiration && cache.prefer_packed[side] && state.dirty.expiration[side];
    if cache.initialized && state.dirty.groups[side].is_empty() && !packed_expiration_dirty {
        #[cfg(test)]
        {
            cache.reused_indexes +=
                cache.groups[side].len() + usize::from(cache.packed_buckets[side].is_some());
        }
        return Ok(());
    }
    if let Some(rows) = eligible_packed_rows(&state.sides[side], side, cache) {
        return capture_packed_buckets(&state.sides[side], side, rows, epoch, cache, changes);
    }
    capture_group_pages(state, side, epoch, cache, changes)
}

fn eligible_packed_rows(side_state: &Side, side: usize, cache: &NativePageCache) -> Option<usize> {
    // Keep an existing packed page through transient depletion so its slot is reused.
    let pack = cache.prefer_packed[side] || side_state.buckets.len() >= MIN_PACKED_BUCKETS;
    if cache.retired_packing[side] || !pack {
        return None;
    }
    packed_index_rows(side_state, cache.combine_expiration)
}

fn capture_packed_buckets(
    side_state: &Side,
    side: usize,
    rows: usize,
    epoch: u64,
    cache: &mut NativePageCache,
    changes: &mut Vec<NativePageChange>,
) -> Result<()> {
    let mut columns = LocatorColumns::with_capacity(rows);
    append_buckets(&side_state.buckets, &mut columns);
    if cache.combine_expiration {
        append_expiration(side_state, &mut columns);
    }
    let record = locator_record(columns)?;
    let end = u64::try_from(rows).expect("packed bucket rows fit u64");
    let page = NativePage::arrow(PACKED_BUCKET_PAGES[side], &record, epoch, 0..end);
    changes.push(NativePageChange::upsert(
        page.clone(),
        cache.packed_buckets[side].as_ref(),
    )?);
    for previous in cache.groups[side].values() {
        changes.push(NativePageChange::remove(previous)?);
    }
    cache.groups[side].clear();
    cache.packed_buckets[side] = Some(page);
    cache.prefer_packed[side] = true;
    Ok(())
}

fn capture_group_pages(
    state: &RunState,
    side: usize,
    epoch: u64,
    cache: &mut NativePageCache,
    changes: &mut Vec<NativePageChange>,
) -> Result<()> {
    let previous = cache.packed_buckets[side].take();
    let initialized = cache.initialized && previous.is_none();
    if let Some(previous) = previous {
        changes.push(NativePageChange::remove(&previous)?);
    }
    // Re-entering packed mode would allocate new slots on each threshold crossing.
    cache.retired_packing[side] |= std::mem::take(&mut cache.prefer_packed[side]);
    let dirty_groups = if initialized {
        state.dirty.groups[side].clone()
    } else {
        state.sides[side].buckets.keys().copied().collect()
    };
    #[cfg(test)]
    if initialized {
        let dirty_existing = dirty_groups
            .iter()
            .filter(|group| cache.groups[side].contains_key(group))
            .count();
        cache.reused_indexes += cache.groups[side].len().saturating_sub(dirty_existing);
    }
    for group in dirty_groups {
        capture_group(state, side, group, epoch, cache, changes)?;
    }
    Ok(())
}

fn capture_run(
    state: &RunState,
    side: usize,
    id: RunId,
    epoch: u64,
    cache: &mut NativePageCache,
    changes: &mut Vec<NativePageChange>,
) -> Result<()> {
    let Some(live) = state.sides[side].runs.get(&id) else {
        if let Some(cached) = cache.runs[side].remove(&id) {
            changes.push(NativePageChange::remove(&cached.payload)?);
            changes.push(NativePageChange::remove(&cached.identity)?);
        }
        return Ok(());
    };
    let prefix = if side == 0 { "left" } else { "right" };
    let rows =
        u64::try_from(live.run.row_ids.len()).map_err(|_| page_error("run rows exceed u64"))?;
    let next = if let Some(cached) = cache.runs[side].get(&id) {
        let identity = if cached.head == live.head && cached.released_bytes == live.released_bytes {
            cached.identity.clone()
        } else {
            let page = NativePage::arrow(
                format!("{prefix}/run-{}/identity", id.0),
                &run_identity(id, live)?,
                epoch,
                0..rows,
            );
            changes.push(NativePageChange::upsert(
                page.clone(),
                Some(&cached.identity),
            )?);
            page
        };
        CachedRunPages {
            payload: cached.payload.clone(),
            identity,
            head: live.head,
            released_bytes: live.released_bytes,
        }
    } else {
        let payload = NativePage::arrow(
            format!("{prefix}/run-{}/payload", id.0),
            &live.run.payload,
            id.0,
            0..rows,
        );
        let identity = NativePage::arrow(
            format!("{prefix}/run-{}/identity", id.0),
            &run_identity(id, live)?,
            epoch,
            0..rows,
        );
        changes.push(NativePageChange::upsert(payload.clone(), None)?);
        changes.push(NativePageChange::upsert(identity.clone(), None)?);
        CachedRunPages {
            payload,
            identity,
            head: live.head,
            released_bytes: live.released_bytes,
        }
    };
    cache.runs[side].insert(id, next);
    Ok(())
}

fn capture_group(
    state: &RunState,
    side: usize,
    group: GroupId,
    epoch: u64,
    cache: &mut NativePageCache,
    changes: &mut Vec<NativePageChange>,
) -> Result<()> {
    let Some(bucket) = state.sides[side].buckets.get(&group) else {
        if let Some(previous) = cache.groups[side].remove(&group) {
            changes.push(NativePageChange::remove(&previous)?);
        }
        return Ok(());
    };
    let prefix = if side == 0 { "left" } else { "right" };
    let rows =
        u64::try_from(bucket.entries.len()).map_err(|_| page_error("bucket rows exceed u64"))?;
    let page = NativePage::arrow(
        format!("{prefix}/group-{}", group.index()),
        &bucket_record([(&group, bucket)], LocatorColumns::default())?,
        epoch,
        0..rows,
    );
    changes.push(NativePageChange::upsert(
        page.clone(),
        cache.groups[side].get(&group),
    )?);
    cache.groups[side].insert(group, page);
    Ok(())
}

fn run_identity(id: RunId, live: &LiveRun) -> Result<RecordBatch> {
    let run = &live.run;
    let rows = run.row_ids.len();
    let groups = run
        .groups
        .iter()
        .map(|group| u32::try_from(group.index()).map_err(|_| page_error("group exceeds u32")))
        .collect::<Result<Vec<_>>>()?;
    let order = run
        .order
        .iter()
        .map(|row| u32::try_from(*row).map_err(|_| page_error("run offset exceeds u32")))
        .collect::<Result<Vec<_>>>()?;
    let fields = vec![
        Field::new("run", DataType::UInt64, false),
        Field::new("group", DataType::UInt32, false),
        Field::new("time", DataType::Int64, false),
        Field::new("row_id", DataType::UInt64, false),
        Field::new("ordinal", DataType::UInt32, false),
        Field::new("head", DataType::UInt64, false),
        Field::new("released_bytes", DataType::UInt64, false),
    ];
    let columns: Vec<ArrayRef> = vec![
        Arc::new(UInt64Array::from(vec![id.0; rows])),
        Arc::new(UInt32Array::from(groups)),
        Arc::new(Int64Array::from(run.times.to_vec())),
        Arc::new(UInt64Array::from(run.row_ids.to_vec())),
        Arc::new(UInt32Array::from(order)),
        Arc::new(UInt64Array::from(vec![
            u64::try_from(live.head)
                .expect("run head fits u64");
            rows
        ])),
        Arc::new(UInt64Array::from(vec![
            u64::try_from(live.released_bytes)
                .expect("released bytes fit u64");
            rows
        ])),
    ];
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
        .map_err(|error| page_error(error.to_string()))
}

#[derive(Default)]
struct LocatorColumns {
    kind: Vec<u8>,
    groups: Vec<u32>,
    times: Vec<i64>,
    row_ids: Vec<u64>,
    runs: Vec<u64>,
    rows: Vec<u32>,
    heads: Vec<u64>,
    capacities: Vec<u64>,
}

impl LocatorColumns {
    fn with_capacity(rows: usize) -> Self {
        Self {
            kind: Vec::with_capacity(rows),
            groups: Vec::with_capacity(rows),
            times: Vec::with_capacity(rows),
            row_ids: Vec::with_capacity(rows),
            runs: Vec::with_capacity(rows),
            rows: Vec::with_capacity(rows),
            heads: Vec::with_capacity(rows),
            capacities: Vec::with_capacity(rows),
        }
    }

    fn push(
        &mut self,
        value: u8,
        group: GroupId,
        entry: &LocatorEntry,
        head: usize,
        capacity: usize,
    ) {
        self.kind.push(value);
        self.groups
            .push(u32::try_from(group.index()).expect("GroupId is backed by u32"));
        self.times.push(entry.time.as_micros());
        self.row_ids.push(entry.row_id);
        self.runs.push(entry.locator.run.0);
        self.rows.push(u32::from(entry.locator.row));
        self.heads
            .push(u64::try_from(head).expect("index head fits u64"));
        self.capacities
            .push(u64::try_from(capacity).expect("index capacity fits u64"));
    }
}

fn bucket_record<'a>(
    buckets: impl IntoIterator<Item = (&'a GroupId, &'a Bucket)>,
    mut columns: LocatorColumns,
) -> Result<RecordBatch> {
    append_buckets(buckets, &mut columns);
    locator_record(columns)
}

fn append_buckets<'a>(
    buckets: impl IntoIterator<Item = (&'a GroupId, &'a Bucket)>,
    columns: &mut LocatorColumns,
) {
    for (&group, bucket) in buckets {
        for entry in &bucket.entries {
            columns.push(
                if entry.locator.witnessed { 2 } else { 0 },
                group,
                entry,
                bucket.head,
                bucket.entries.capacity(),
            );
        }
    }
}

fn expiration_record(side: &Side) -> Result<RecordBatch> {
    let mut columns = LocatorColumns::default();
    append_expiration(side, &mut columns);
    locator_record(columns)
}

fn append_expiration(side: &Side, columns: &mut LocatorColumns) {
    // Native pages keep chronological order, including the retired prefix.
    for entry in side.expiration.iter().rev() {
        columns.push(
            1,
            entry.group,
            entry,
            side.expiration_head,
            side.expiration.capacity(),
        );
    }
}

fn locator_record(columns: LocatorColumns) -> Result<RecordBatch> {
    static INDEX_SCHEMA: LazyLock<Arc<Schema>> = LazyLock::new(|| {
        Arc::new(Schema::new(vec![
            Field::new("kind", DataType::UInt8, false),
            Field::new("group", DataType::UInt32, false),
            Field::new("time", DataType::Int64, false),
            Field::new("row_id", DataType::UInt64, false),
            Field::new("run", DataType::UInt64, false),
            Field::new("row", DataType::UInt32, false),
            Field::new("head", DataType::UInt64, false),
            Field::new("capacity", DataType::UInt64, false),
        ]))
    });
    let columns: Vec<ArrayRef> = vec![
        Arc::new(UInt8Array::from(columns.kind)),
        Arc::new(UInt32Array::from(columns.groups)),
        Arc::new(Int64Array::from(columns.times)),
        Arc::new(UInt64Array::from(columns.row_ids)),
        Arc::new(UInt64Array::from(columns.runs)),
        Arc::new(UInt32Array::from(columns.rows)),
        Arc::new(UInt64Array::from(columns.heads)),
        Arc::new(UInt64Array::from(columns.capacities)),
    ];
    RecordBatch::try_new(Arc::clone(&INDEX_SCHEMA), columns)
        .map_err(|error| page_error(error.to_string()))
}

fn restore_one_side_run(
    state: &mut Side,
    run_prefix: &str,
    name: &str,
    payload: &StateSegment,
    segments: &BTreeMap<String, StateSegment>,
    expected: &mut BTreeSet<String>,
    seen_runs: &mut BTreeSet<RunId>,
) -> Result<()> {
    let identity_name = name
        .strip_suffix("payload")
        .expect("payload suffix")
        .to_owned()
        + "identity";
    let identity = decode_record(
        segments
            .get(&identity_name)
            .ok_or_else(|| page_error("missing run identity"))?,
    )?;
    let (id, live) = restore_run(payload, &identity)?;
    if name != format!("{run_prefix}{}/payload", id.0)
        || !seen_runs.insert(id)
        || state.runs.insert(id, live).is_some()
    {
        return Err(page_error("duplicated or misnamed run identifier"));
    }
    expected.insert(name.to_owned());
    expected.insert(identity_name);
    Ok(())
}

fn restore_side_runs(
    state: &mut Side,
    prefix: &str,
    segments: &BTreeMap<String, StateSegment>,
    expected: &mut BTreeSet<String>,
    seen_runs: &mut BTreeSet<RunId>,
) -> Result<()> {
    let run_prefix = format!("{prefix}/run-");
    for (name, payload) in segments
        .iter()
        .filter(|(name, _)| name.starts_with(&run_prefix) && name.ends_with("/payload"))
    {
        restore_one_side_run(
            state,
            &run_prefix,
            name,
            payload,
            segments,
            expected,
            seen_runs,
        )?;
    }
    Ok(())
}

fn apply_side_control(state: &mut Side, control: &SideControl) -> Result<()> {
    let expiration_head = usize::try_from(control.expiration_head)
        .map_err(|_| page_error("expiration head exceeds usize"))?;
    if state.expiration_head != expiration_head {
        return Err(page_error("expiration head differs from its index"));
    }
    state.next_row_id = control.next_row_id;
    state.rows = usize::try_from(control.rows).map_err(|_| page_error("side rows exceed usize"))?;
    state.bytes =
        usize::try_from(control.bytes).map_err(|_| page_error("side bytes exceed usize"))?;
    state.expiration_head = expiration_head;
    Ok(())
}

struct RestoreTracker {
    expected: BTreeSet<String>,
    seen_runs: BTreeSet<RunId>,
}

fn restore_side_state(
    side: usize,
    state: &mut Side,
    spec: &super::super::StreamJoinSpec,
    control: &SideControl,
    combine_expiration: bool,
    segments: &BTreeMap<String, StateSegment>,
    tracker: &mut RestoreTracker,
) -> Result<()> {
    let prefix = if side == 0 { "left" } else { "right" };
    let allow_witnesses = side == 0 && spec.join_type != super::StreamJoinType::Inner;
    restore_index_pages(
        state,
        prefix,
        segments,
        &mut tracker.expected,
        allow_witnesses,
        combine_expiration,
    )?;
    restore_side_runs(
        state,
        prefix,
        segments,
        &mut tracker.expected,
        &mut tracker.seen_runs,
    )?;
    apply_side_control(state, control)
}

fn side_has_out_of_range_group(side: &Side, key_count: usize) -> bool {
    let bad_run = side.runs.values().any(|live| {
        live.run
            .groups
            .iter()
            .any(|group| group.index() >= key_count)
    });
    let bad_bucket = side.buckets.keys().any(|group| group.index() >= key_count);
    bad_run || bad_bucket
}

fn validate_restored_coverage(
    segments: &BTreeMap<String, StateSegment>,
    expected: &BTreeSet<String>,
    sides: &[Side; 2],
    key_count: usize,
) -> Result<()> {
    let extra_page = segments.keys().any(|name| !expected.contains(name));
    let bad_group = sides
        .iter()
        .any(|side| side_has_out_of_range_group(side, key_count));
    if extra_page || bad_group {
        return Err(page_error("snapshot contains undescribed pages or groups"));
    }
    Ok(())
}

fn decode_control_and_keys(
    segments: &BTreeMap<String, StateSegment>,
    keys: &mut KeyStore,
) -> Result<Control> {
    let control: Control = decode_json(
        segments
            .get("control")
            .ok_or_else(|| page_error("missing control"))?,
    )?;
    let key_record = decode_record(
        segments
            .get("keys")
            .ok_or_else(|| page_error("missing keys"))?,
    )?;
    keys.restore(&key_record)
        .map_err(|error| page_error(error.to_string()))?;
    Ok(control)
}

fn map_restore_error(error: CalcFlowError) -> CalcFlowError {
    match error {
        CalcFlowError::InvalidArgument { .. } => page_error(error.to_string()),
        other => other,
    }
}

pub(super) fn restore(
    name: &str,
    spec: &super::super::StreamJoinSpec,
    segments: &BTreeMap<String, StateSegment>,
    keys: &mut KeyStore,
) -> Result<RunState> {
    let control = decode_control_and_keys(segments, keys)?;
    let packed = PACKED_BUCKET_PAGES
        .iter()
        .any(|name| segments.contains_key(*name));
    let combine_expiration = combined_index_layout(control.version, packed, spec.join_type)?;
    let mut tracker = RestoreTracker {
        expected: BTreeSet::from(["control".to_owned(), "keys".to_owned()]),
        seen_runs: BTreeSet::new(),
    };
    let mut sides = [Side::empty(), Side::empty()];
    for (side, state) in sides.iter_mut().enumerate() {
        restore_side_state(
            side,
            state,
            spec,
            &control.sides[side],
            combine_expiration,
            segments,
            &mut tracker,
        )?;
    }
    validate_restored_coverage(segments, &tracker.expected, &sides, keys.len())?;
    RunState::restore(RunStateSnapshot {
        name: name.into(),
        limits: spec.limits,
        bounds: spec.bounds,
        sides: sides.map(Arc::new),
        next_run: control.next_run,
        next_output: control.next_output,
        match_limit_failures: control.match_limit_failures,
    })
    .map_err(map_restore_error)
}

fn combined_index_layout(
    version: u32,
    packed: bool,
    join_type: super::StreamJoinType,
) -> Result<bool> {
    match (version, packed, join_type) {
        (PER_KEY_CONTROL_VERSION, false, _) | (PACKED_CONTROL_VERSION, true, _) => Ok(false),
        (COMBINED_CONTROL_VERSION, true, super::StreamJoinType::Inner) => Ok(true),
        _ => Err(page_error("unsupported native Join control version")),
    }
}

fn restore_index_pages(
    state: &mut Side,
    prefix: &str,
    segments: &BTreeMap<String, StateSegment>,
    expected: &mut BTreeSet<String>,
    allow_witnesses: bool,
    combine_expiration: bool,
) -> Result<()> {
    let group_prefix = format!("{prefix}/group-");
    let packed_name = format!("{prefix}/buckets");
    let packed = segments.get(&packed_name);
    let mut records = Vec::new();
    if !combine_expiration || packed.is_none() {
        let expiration = format!("{prefix}/expiration");
        records.push(read_expiration_page(&expiration, segments)?);
        expected.insert(expiration);
    }
    if let Some(segment) = packed {
        if segments.keys().any(|name| name.starts_with(&group_prefix)) {
            return Err(page_error("packed and per-key bucket pages are mixed"));
        }
        let record = read_packed_index(segment, allow_witnesses, combine_expiration)?;
        expected.insert(packed_name);
        records.push(record);
    } else {
        restore_group_pages(
            &group_prefix,
            segments,
            expected,
            allow_witnesses,
            &mut records,
        )?;
    }
    restore_index(state, &records)
}

fn read_packed_index(
    segment: &StateSegment,
    allow_witnesses: bool,
    combine_expiration: bool,
) -> Result<RecordBatch> {
    if combine_expiration {
        let record = decode_index_record(segment)?;
        validate_combined_index_record(&record)?;
        return Ok(record);
    }
    let record = decode_bucket_record(segment, allow_witnesses)?;
    validate_packed_bucket_record(&record)?;
    Ok(record)
}

fn validate_combined_index_record(record: &RecordBatch) -> Result<()> {
    if record.num_rows() > MAX_PACKED_LOCATORS + MAX_PACKED_EXPIRATION_LOCATORS {
        return Err(page_error("combined index locator count is invalid"));
    }
    let kinds = uint8s(record, 0)?;
    let bucket_rows = kinds.iter().take_while(|kind| **kind == 0).count();
    let expiration = &kinds[bucket_rows..];
    if expiration.len() > MAX_PACKED_EXPIRATION_LOCATORS || expiration.iter().any(|kind| *kind != 1)
    {
        return Err(page_error("combined index expiration suffix is invalid"));
    }
    validate_packed_bucket_record(&record.slice(0, bucket_rows))
}

fn read_expiration_page(
    name: &str,
    segments: &BTreeMap<String, StateSegment>,
) -> Result<RecordBatch> {
    let segment = segments
        .get(name)
        .ok_or_else(|| page_error("missing expiration index"))?;
    let expiration = decode_index_record(segment)?;
    if uint8s(&expiration, 0)?.iter().any(|kind| *kind != 1) {
        return Err(page_error("expiration page contains a bucket entry"));
    }
    Ok(expiration)
}

fn validate_packed_bucket_record(record: &RecordBatch) -> Result<()> {
    if record.num_rows() > MAX_PACKED_LOCATORS {
        return Err(page_error("packed bucket locator count is invalid"));
    }
    let groups = uint32s(record, 1)?;
    let count = usize::from(!groups.is_empty())
        + groups.windows(2).filter(|pair| pair[0] != pair[1]).count();
    if count > MAX_PACKED_BUCKETS || groups.windows(2).any(|pair| pair[0] > pair[1]) {
        return Err(page_error("packed bucket groups are invalid or unordered"));
    }
    Ok(())
}

fn restore_group_pages(
    group_prefix: &str,
    segments: &BTreeMap<String, StateSegment>,
    expected: &mut BTreeSet<String>,
    allow_witnesses: bool,
    records: &mut Vec<RecordBatch>,
) -> Result<()> {
    let mut seen_groups = BTreeSet::new();
    for (name, segment) in segments
        .iter()
        .filter(|(name, _)| name.starts_with(group_prefix))
    {
        let (group, record) =
            read_group_page(&name[group_prefix.len()..], segment, allow_witnesses)?;
        if !seen_groups.insert(group) {
            return Err(page_error("duplicated or mismatched bucket page group"));
        }
        expected.insert(name.clone());
        records.push(record);
    }
    Ok(())
}

fn read_group_page(
    group: &str,
    segment: &StateSegment,
    allow_witnesses: bool,
) -> Result<(u32, RecordBatch)> {
    let group = group
        .parse()
        .map_err(|_| page_error("invalid bucket page group"))?;
    let record = decode_bucket_record(segment, allow_witnesses)?;
    let groups = uint32s(&record, 1)?;
    if groups.is_empty() {
        return Err(page_error("empty bucket page"));
    }
    if groups.iter().any(|value| *value != group) {
        return Err(page_error("duplicated or mismatched bucket page group"));
    }
    Ok((group, record))
}

fn restore_run(payload: &StateSegment, identity: &RecordBatch) -> Result<(RunId, LiveRun)> {
    let payload = decode_record(payload)?;
    let rows = payload.num_rows();
    if !(1..=super::MORSEL_ROWS).contains(&rows)
        || identity.num_rows() != rows
        || identity.num_columns() != 7
        || identity
            .columns()
            .iter()
            .any(|array| array.null_count() != 0)
    {
        return Err(page_error("run identity and payload shapes differ"));
    }
    let ids = uint64s(identity, 0)?;
    let groups = uint32s(identity, 1)?;
    let times = int64s(identity, 2)?;
    let row_ids = uint64s(identity, 3)?;
    let order = uint32s(identity, 4)?;
    let heads = uint64s(identity, 5)?;
    let released = uint64s(identity, 6)?;
    let id = RunId(ids[0]);
    let head = usize::try_from(heads[0]).map_err(|_| page_error("run head exceeds usize"))?;
    let released_bytes =
        usize::try_from(released[0]).map_err(|_| page_error("released bytes exceed usize"))?;
    if ids.iter().any(|value| *value != id.0)
        || heads.iter().any(|value| *value != heads[0])
        || released.iter().any(|value| *value != released[0])
    {
        return Err(page_error("run identity descriptors are not constant"));
    }
    let groups = groups
        .into_iter()
        .map(|group| {
            GroupId::new(usize::try_from(group).expect("u32 group fits usize"))
                .map_err(|error| page_error(error.to_string()))
        })
        .collect::<Result<Vec<_>>>()?;
    let order = order
        .into_iter()
        .map(|row| usize::try_from(row).map_err(|_| page_error("run ordinal exceeds usize")))
        .collect::<Result<Vec<_>>>()?;
    let charge = RunCharge::read(&payload)?;
    let bytes = charge.total(rows)?;
    let run = Run {
        id,
        payload,
        groups: groups.into(),
        times: times.into(),
        row_ids: row_ids.into(),
        order: order.into(),
        charge,
        bytes,
    };
    Ok((
        id,
        LiveRun {
            run: Arc::new(run),
            head,
            released_bytes,
        },
    ))
}

pub(super) fn validate_run_order(run: &Run) -> Result<()> {
    // A strictly ordered list of as many in-range ordinals as rows is a permutation.
    if run.order.len() != run.len()
        || run.order.iter().any(|&row| row >= run.len())
        || !run
            .order
            .iter()
            .map(|&row| run.identity(row))
            .is_sorted_by(|a, b| a < b)
    {
        return Err(page_error(
            "run order is not a strictly ordered permutation",
        ));
    }
    Ok(())
}

fn decode_index_record(segment: &StateSegment) -> Result<RecordBatch> {
    let record = decode_record(segment)?;
    if record.num_columns() != 8 || record.columns().iter().any(|array| array.null_count() != 0) {
        return Err(page_error("index schema differs"));
    }
    Ok(record)
}

fn decode_bucket_record(segment: &StateSegment, allow_witnesses: bool) -> Result<RecordBatch> {
    let record = decode_index_record(segment)?;
    if uint8s(&record, 0)?
        .iter()
        .any(|kind| *kind != 0 && !(allow_witnesses && *kind == 2))
    {
        return Err(page_error(
            "bucket page contains an incompatible entry kind",
        ));
    }
    Ok(record)
}

fn restore_index(side: &mut Side, records: &[RecordBatch]) -> Result<()> {
    let mut buckets = BTreeMap::<GroupId, (usize, usize, Vec<LocatorEntry>)>::new();
    let mut expiration = (0usize, 0usize, Vec::new());
    for record in records {
        let kinds = uint8s(record, 0)?;
        let groups = uint32s(record, 1)?;
        let times = int64s(record, 2)?;
        let row_ids = uint64s(record, 3)?;
        let runs = uint64s(record, 4)?;
        let rows = uint32s(record, 5)?;
        let heads = uint64s(record, 6)?;
        let capacities = uint64s(record, 7)?;
        for row in 0..record.num_rows() {
            let group = GroupId::new(usize::try_from(groups[row]).expect("u32 group fits usize"))
                .map_err(|error| page_error(error.to_string()))?;
            let entry = LocatorEntry {
                time: EventTime::from_micros(times[row]),
                row_id: row_ids[row],
                locator: RowLocator {
                    run: RunId(runs[row]),
                    row: u16::try_from(rows[row])
                        .ok()
                        .filter(|row| usize::from(*row) < super::MORSEL_ROWS)
                        .ok_or_else(|| page_error("run ordinal exceeds the native morsel"))?,
                    witnessed: kinds[row] == 2,
                },
                group,
            };
            let head =
                usize::try_from(heads[row]).map_err(|_| page_error("index head exceeds usize"))?;
            let capacity = usize::try_from(capacities[row])
                .map_err(|_| page_error("index capacity exceeds usize"))?;
            match kinds[row] {
                0 | 2 => {
                    let bucket = buckets
                        .entry(group)
                        .or_insert_with(|| (head, capacity, Vec::with_capacity(capacity)));
                    if bucket.0 != head || bucket.1 != capacity {
                        return Err(page_error("bucket descriptors differ"));
                    }
                    bucket.2.push(entry);
                }
                1 => {
                    if expiration.2.is_empty() {
                        expiration = (head, capacity, Vec::with_capacity(capacity));
                    }
                    if expiration.0 != head || expiration.1 != capacity {
                        return Err(page_error("expiration descriptors differ"));
                    }
                    expiration.2.push(entry);
                }
                _ => return Err(page_error("unknown index entry kind")),
            }
        }
    }
    side.buckets = buckets
        .into_iter()
        .map(|(group, (head, capacity, entries))| {
            if head > entries.len() || capacity < entries.len() {
                return Err(page_error("bucket prefix exceeds its capacity"));
            }
            Ok((group, Bucket { entries, head }))
        })
        .collect::<Result<_>>()?;
    let (head, capacity, mut entries) = expiration;
    if head > entries.len() || capacity < entries.len() {
        return Err(page_error("expiration prefix exceeds its capacity"));
    }
    entries.reverse();
    side.expiration = entries;
    side.expiration_head = head;
    Ok(())
}

fn decode_record(segment: &StateSegment) -> Result<RecordBatch> {
    let mut reader = FileReader::try_new(Cursor::new(segment.bytes()), None)
        .map_err(|error| page_error(error.to_string()))?;
    let schema = reader.schema();
    let mut records = reader
        .by_ref()
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|error| page_error(error.to_string()))?;
    if records.len() > 1 {
        return Err(page_error("native page contains multiple batches"));
    }
    Ok(records
        .pop()
        .unwrap_or_else(|| RecordBatch::new_empty(schema)))
}

fn decode_json<T: for<'de> Deserialize<'de>>(segment: &StateSegment) -> Result<T> {
    serde_json::from_slice(segment.bytes()).map_err(|error| page_error(error.to_string()))
}

fn uint64s(record: &RecordBatch, column: usize) -> Result<Vec<u64>> {
    record
        .column(column)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .map(|array| array.values().to_vec())
        .ok_or_else(|| page_error("expected UInt64 column"))
}

fn uint32s(record: &RecordBatch, column: usize) -> Result<Vec<u32>> {
    record
        .column(column)
        .as_any()
        .downcast_ref::<UInt32Array>()
        .map(|array| array.values().to_vec())
        .ok_or_else(|| page_error("expected UInt32 column"))
}

fn int64s(record: &RecordBatch, column: usize) -> Result<Vec<i64>> {
    record
        .column(column)
        .as_any()
        .downcast_ref::<Int64Array>()
        .map(|array| array.values().to_vec())
        .ok_or_else(|| page_error("expected Int64 column"))
}

fn uint8s(record: &RecordBatch, column: usize) -> Result<Vec<u8>> {
    record
        .column(column)
        .as_any()
        .downcast_ref::<UInt8Array>()
        .map(|array| array.values().to_vec())
        .ok_or_else(|| page_error("expected UInt8 column"))
}

fn page_error(message: impl Into<String>) -> CalcFlowError {
    CalcFlowError::CheckpointMismatch {
        message: format!("Join native pages: {}", message.into()),
    }
}

#[cfg(test)]
#[test]
fn locator_records_share_the_index_schema() {
    let bucket = locator_record(LocatorColumns::default()).unwrap();
    let expiration = expiration_record(&Side::empty()).unwrap();
    assert!(Arc::ptr_eq(bucket.schema_ref(), expiration.schema_ref()));
}

#[cfg(test)]
#[test]
fn locator_page_clones_do_not_copy_field_names() {
    use crate::operator::join::{
        JoinSide, JoinStateLimits, JoinTimeBounds,
        run_tests::{fanout_input, output_schema},
    };

    let mut state = RunState::new(
        "index",
        JoinStateLimits::new(10, 1_000_000, 10).unwrap(),
        JoinTimeBounds::from_micros(0, 0).unwrap(),
    )
    .unwrap();
    state
        .apply(
            JoinSide::Left,
            fanout_input(1, 0, true),
            &output_schema(),
            Some(&[1, 3]),
            2,
            crate::EdgeBudget::default(),
        )
        .unwrap();
    let mut cache = NativePageCache::new(true);
    let _capture = capture(&mut state, crate::Epoch::INITIAL, &mut cache).unwrap();
    let page = &cache.groups[0][&GroupId::new(0).unwrap()];
    let cost = allocation_counter::measure(|| drop(std::hint::black_box(page.clone())));
    // Only the page name needs its own allocation.
    assert!(cost.count_total <= 1, "{cost:?}");
}

#[cfg(test)]
#[test]
fn test_combined_packed_index_requires_an_expiration_suffix() {
    let group = GroupId::new(0).unwrap();
    let entry = LocatorEntry {
        time: EventTime::from_micros(5),
        row_id: 0,
        group,
        locator: RowLocator {
            run: RunId(0),
            row: 0,
            witnessed: false,
        },
    };
    for (kinds, accepted) in [([0, 1], true), ([1, 0], false), ([0, 2], false)] {
        let mut columns = LocatorColumns::default();
        for kind in kinds {
            columns.push(kind, group, &entry, 0, 1);
        }
        let record = locator_record(columns).unwrap();
        assert_eq!(validate_combined_index_record(&record).is_ok(), accepted);
    }
}

#[cfg(test)]
#[test]
fn test_packs_moderately_skewed_buckets_with_consumed_prefixes() {
    let buckets = (0..64)
        .map(|index| {
            let group = GroupId::new(index).unwrap();
            let entry = LocatorEntry {
                time: EventTime::from_micros(5),
                row_id: 0,
                group,
                locator: RowLocator {
                    run: RunId(0),
                    row: 0,
                    witnessed: false,
                },
            };
            (
                group,
                Bucket {
                    entries: vec![entry; 96],
                    head: 64,
                },
            )
        })
        .collect::<BTreeMap<_, _>>();

    assert_eq!(packed_bucket_rows(&buckets), Some(64 * 96));
}

#[cfg(test)]
#[test]
fn test_packed_buckets_preserve_witnesses_and_count_consumed_entries() {
    let per_bucket = MAX_PACKED_LOCATORS / MAX_PACKED_BUCKETS;
    let mut buckets = BTreeMap::new();
    for group in (0..MAX_PACKED_BUCKETS).map(|group| GroupId::new(group).unwrap()) {
        let entry = LocatorEntry {
            time: EventTime::from_micros(5),
            row_id: 0,
            group,
            locator: RowLocator {
                run: RunId(0),
                row: 0,
                witnessed: true,
            },
        };
        let mut entries = Vec::with_capacity(per_bucket + 1);
        entries.resize(per_bucket, entry);
        buckets.insert(
            group,
            Bucket {
                entries,
                head: per_bucket - 1,
            },
        );
    }
    assert_eq!(packed_bucket_rows(&buckets), Some(MAX_PACKED_LOCATORS));
    let record =
        bucket_record(&buckets, LocatorColumns::with_capacity(MAX_PACKED_LOCATORS)).unwrap();
    validate_packed_bucket_record(&record).unwrap();
    let mut restored = Side::empty();
    restore_index(&mut restored, &[record]).unwrap();
    let first = GroupId::new(0).unwrap();
    let bucket = &restored.buckets[&first];
    assert_eq!(bucket.head, per_bucket - 1);
    assert_eq!(bucket.entries.capacity(), per_bucket + 1);
    assert_eq!(bucket.entries, buckets[&first].entries);

    let bucket = buckets.get_mut(&first).unwrap();
    bucket.entries.push(bucket.entries[0]);
    assert_eq!(packed_bucket_rows(&buckets), None);
    let removed = buckets.pop_last().unwrap().1;
    assert!(packed_bucket_rows(&buckets).is_some());
    buckets.insert(GroupId::new(MAX_PACKED_BUCKETS).unwrap(), removed.clone());
    buckets.insert(GroupId::new(MAX_PACKED_BUCKETS + 1).unwrap(), removed);
    assert_eq!(packed_bucket_rows(&buckets), None);
}

#[cfg(test)]
#[test]
fn test_native_restore_rejects_a_run_exceeding_its_morsel() {
    use datafusion::arrow::ipc::writer::FileWriter;
    let rows = super::MORSEL_ROWS + 1;
    let u64s = || Arc::new(UInt64Array::from_value(0, rows)) as ArrayRef;
    let u32s = || Arc::new(UInt32Array::from_value(0, rows)) as ArrayRef;
    let times = || Arc::new(Int64Array::from_value(0, rows)) as ArrayRef;
    let payload = RecordBatch::try_from_iter([("value", times())]).unwrap();
    let identity = RecordBatch::try_from_iter([
        ("run", u64s()),
        ("group", u32s()),
        ("time", times()),
        ("row_id", u64s()),
        ("ordinal", u32s()),
        ("head", u64s()),
        ("released", u64s()),
    ])
    .unwrap();
    let mut bytes = Vec::new();
    {
        let mut writer = FileWriter::try_new(&mut bytes, &payload.schema()).unwrap();
        writer.write(&payload).unwrap();
        writer.finish().unwrap();
    }
    let outcome = restore_run(&StateSegment::new(bytes), &identity);
    assert!(
        matches!(outcome, Err(CalcFlowError::CheckpointMismatch { .. })),
        "managed runs have at most one morsel"
    );
}

#[cfg(test)]
#[test]
fn test_native_restore_rejects_out_of_morsel_ordinals_in_consumed_prefix() {
    let group = GroupId::new(0).unwrap();
    let entry = LocatorEntry {
        time: EventTime::from_micros(5),
        row_id: 0,
        group,
        locator: RowLocator {
            run: RunId(0),
            row: u16::try_from(super::MORSEL_ROWS).unwrap(),
            witnessed: true,
        },
    };
    let mut columns = LocatorColumns::default();
    columns.push(2, group, &entry, 1, 1);
    let page = locator_record(columns).unwrap();
    assert!(matches!(
        restore_index(&mut Side::empty(), &[page]),
        Err(CalcFlowError::CheckpointMismatch { .. })
    ));
}
