//! Native pages for compact SQL layout-3 segments.

use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

use crate::{
    EventTime, JsonMap, OperatorStateSnapshot, Result, StateSegment, canonical_json,
    state::{
        manifest::OperatorIngressManifestEntry,
        table::v4::{LogicalRange, MAX_INDEX_BYTES, PageEntry, PartitionIndex, V4PageId},
    },
};

use super::{
    MAX_MANIFEST_DOCUMENT_BYTES, NewObject, ObjectKind, ObjectPayload, OperatorV4,
    V4CaptureReservation, V4Handle, V4InflightBudget, V4Manifest, V4Store,
    manifest::PartitionV4,
    mismatch,
    native::{
        MAX_METADATA_BYTES, METADATA_COLUMN, NativeMetadata, V4ObjectStore, metadata_fingerprint,
        parse_partition_index,
    },
    object::HEADER_BYTES,
};

const BASE_SLOT: u32 = 1;
const FIRST_FRAME_SLOT: u32 = 5;
// Frame positions occupy the same bounded set of slots after log compaction.
const MAX_FRAMES: u32 = 32;
const FIXED_COLUMNS: [&str; FIRST_FRAME_SLOT as usize] = [
    METADATA_COLUMN,
    "group-state",
    "control",
    "logical-schema",
    "batch-metadata",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct CompactSqlPageLayout {
    pub(crate) base_generation: u64,
    pub(crate) frame_count: usize,
}

impl CompactSqlPageLayout {
    fn pages(self, epoch: u64) -> Result<Vec<PageRole>> {
        let count = u32::try_from(self.frame_count).map_err(|_| invalid_inventory())?;
        if count > MAX_FRAMES {
            return Err(invalid_inventory());
        }
        self.base_generation
            .checked_add(u64::from(count) + 1)
            .ok_or_else(generation_overflow)?;
        let fixed = (0..FIRST_FRAME_SLOT).map(|slot| PageRole {
            slot,
            generation: if slot == BASE_SLOT {
                self.base_generation
            } else {
                epoch
            },
            column: FIXED_COLUMNS[slot as usize].into(),
        });
        let frames = (0..count).map(|offset| {
            let generation = self.base_generation + u64::from(offset) + 1;
            PageRole {
                slot: FIRST_FRAME_SLOT + offset,
                generation,
                column: format!("group-delta-{generation:020}"),
            }
        });
        Ok(fixed.chain(frames).collect())
    }
}

struct PageRole {
    slot: u32,
    generation: u64,
    column: String,
}

impl PageRole {
    fn object_id(&self) -> String {
        format!("0/{}/{}", self.slot, self.generation)
    }

    fn is_group_state(&self) -> bool {
        self.slot == BASE_SLOT || self.slot >= FIRST_FRAME_SLOT
    }

    fn kind(&self) -> &'static str {
        if self.slot == 0 { "json" } else { "bytes" }
    }

    fn page_id(&self) -> V4PageId {
        V4PageId {
            key_group: 0,
            slot: self.slot,
            generation: self.generation,
        }
    }

    fn into_entry(self, handle: V4Handle) -> PageEntry {
        PageEntry {
            page_id: self.page_id(),
            kind: self.kind().into(),
            column: self.column,
            logical_range: LogicalRange { start: 0, end: 0 },
            byte_len: handle.byte_len,
            sha256: handle.sha256.clone(),
            handle,
        }
    }

    fn validate(&self, entry: &PageEntry, root: &V4Handle) -> Result<()> {
        if entry.page_id != self.page_id()
            || entry.column != self.column
            || entry.kind != self.kind()
            || entry.handle.owner != root.owner
            || (entry.logical_range.start, entry.logical_range.end) != (0, 0)
            || (!self.is_group_state() && entry.handle.epoch != root.epoch)
        {
            return Err(mismatch(
                "compact SQL page role or generation differs".into(),
            ));
        }
        validate_page_path(root, entry)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CompactSqlCapture {
    snapshot: OperatorStateSnapshot,
    layout: CompactSqlPageLayout,
}

impl CompactSqlCapture {
    pub(crate) fn new(
        snapshot: &OperatorStateSnapshot,
        layout: CompactSqlPageLayout,
    ) -> Result<Self> {
        let roles = layout.pages(0)?;
        if snapshot.segments.len() != roles.len() - 1
            || roles[1..]
                .iter()
                .any(|role| !snapshot.segments.contains_key(&role.column))
        {
            return Err(invalid_inventory());
        }
        checked_metadata(&snapshot.inline_metadata)?;
        Ok(Self {
            snapshot: snapshot.clone(),
            layout,
        })
    }

    pub(crate) fn metadata(&self) -> JsonMap {
        self.snapshot.inline_metadata.clone()
    }

    pub(crate) fn with_metadata(mut self, metadata: JsonMap) -> Result<Self> {
        checked_metadata(&metadata)?;
        self.snapshot.inline_metadata = metadata;
        Ok(self)
    }

    pub(crate) fn reservation_bytes(&self) -> Result<u64> {
        let (_, _, metadata_bytes) = checked_metadata(&self.snapshot.inline_metadata)?;
        let index_bytes = self.layout.pages(0)?.len() as u64 * 1024;
        let start = add_reservation(reserve_for(index_bytes)?, metadata_bytes)?;
        self.snapshot
            .segments
            .values()
            .try_fold(start, |total, segment| {
                add_reservation(total, segment.bytes().len() as u64)
            })
    }

    pub(crate) async fn persist(
        &self,
        store: &mut impl V4ObjectStore,
        owner: &str,
        epoch: u64,
        progress: BTreeMap<String, OperatorIngressManifestEntry>,
        output_frontier: Option<EventTime>,
        budget: &V4InflightBudget,
    ) -> Result<OperatorV4> {
        let (state_fingerprint, metadata, _) = checked_metadata(&self.snapshot.inline_metadata)?;
        let previous = previous_index(
            store.compact_sql_root().map(Path::to_path_buf),
            owner,
            epoch,
            budget,
        )
        .await?;
        let writes = self.assign_pages(
            previous.as_ref().map(|previous| &previous.index),
            owner,
            epoch,
            metadata,
        )?;
        drop(previous);
        let (index, carried) = writes.finish(store, epoch).await?;
        let root = write_partition(store, owner, epoch, index).await?;
        store.record_carried(carried);
        Ok(OperatorV4::Table {
            state_fingerprint,
            progress,
            output_frontier,
            partitions: vec![PartitionV4 { key_group: 0, root }],
        })
    }

    fn assign_pages(
        &self,
        previous: Option<&PartitionIndex>,
        owner: &str,
        epoch: u64,
        metadata: serde_json::Value,
    ) -> Result<PageWrites> {
        let mut writes = PageWrites::new(previous);
        let mut metadata = Some(metadata);
        for role in self.layout.pages(epoch)? {
            if let Some(page) = carried_page(previous, &role) {
                writes.pages.push(page.clone());
            } else {
                let payload = if role.slot == 0 {
                    ObjectPayload::Json(metadata.take().expect("one compact SQL metadata page"))
                } else {
                    ObjectPayload::Bytes(self.snapshot.segments[&role.column].bytes().to_vec())
                };
                writes.push(role, payload, owner)?;
            }
        }
        Ok(writes)
    }
}

struct PageWrites {
    pages: Vec<PageEntry>,
    next_generations: BTreeMap<u32, u64>,
    objects: Vec<NewObject>,
    pending: BTreeMap<String, PageRole>,
}

impl PageWrites {
    fn new(previous: Option<&PartitionIndex>) -> Self {
        Self {
            pages: Vec::new(),
            next_generations: previous
                .map_or_else(BTreeMap::new, |index| index.next_generations.clone()),
            objects: Vec::new(),
            pending: BTreeMap::new(),
        }
    }

    fn push(&mut self, role: PageRole, payload: ObjectPayload, owner: &str) -> Result<()> {
        let slot = role.slot;
        let generation = role.generation;
        if self
            .next_generations
            .get(&slot)
            .is_some_and(|&next| generation < next)
        {
            return Err(mismatch("compact SQL page generation regressed".into()));
        }
        self.next_generations.insert(
            slot,
            generation.checked_add(1).ok_or_else(generation_overflow)?,
        );
        let object_id = role.object_id();
        self.pending.insert(object_id.clone(), role);
        self.objects.push(NewObject {
            kind: ObjectKind::Page,
            owner: owner.into(),
            object_id,
            generation,
            payload,
        });
        Ok(())
    }

    async fn finish(
        mut self,
        store: &mut impl V4ObjectStore,
        epoch: u64,
    ) -> Result<(PartitionIndex, usize)> {
        let carried = self.pages.len();
        for object in store.write_objects(epoch, self.objects).await? {
            let handle = object.handle;
            let role = self
                .pending
                .remove(&handle.object_id)
                .ok_or_else(invalid_inventory)?;
            self.pages.push(role.into_entry(handle));
        }
        if !self.pending.is_empty() {
            return Err(invalid_inventory());
        }
        self.pages.sort_unstable_by_key(|page| page.page_id);
        let first_free = u32::try_from(self.pages.len()).map_err(|_| invalid_inventory())?;
        let free_slots = self
            .next_generations
            .range(first_free..)
            .map(|(&slot, _)| slot)
            .collect();
        Ok((
            PartitionIndex {
                format_version: 4,
                kind: "partition_index".into(),
                key_group: 0,
                pages: self.pages,
                next_generations: self.next_generations,
                free_slots,
                rolling: None,
            },
            carried,
        ))
    }
}

fn carried_page<'a>(
    previous: Option<&'a PartitionIndex>,
    role: &PageRole,
) -> Option<&'a PageEntry> {
    if !role.is_group_state() {
        return None;
    }
    // The SQL capture and restore paths validate the immutable GroupLog generations.
    previous?
        .pages
        .get(role.slot as usize)
        .filter(|entry| entry.page_id.generation == role.generation)
}

async fn write_partition(
    store: &mut impl V4ObjectStore,
    owner: &str,
    epoch: u64,
    index: PartitionIndex,
) -> Result<V4Handle> {
    index.validate(epoch)?;
    let payload = serde_json::to_value(index).map_err(|_| invalid_inventory())?;
    let root = NewObject {
        kind: ObjectKind::PartitionIndex,
        owner: owner.into(),
        object_id: "0".into(),
        generation: epoch,
        payload: ObjectPayload::Json(payload),
    };
    let mut roots = store.write_objects(epoch, vec![root]).await?;
    if roots.len() != 1 {
        return Err(invalid_inventory());
    }
    Ok(roots.remove(0).handle)
}

struct ReservedIndex {
    index: PartitionIndex,
    _reservation: V4CaptureReservation,
}

async fn previous_index(
    root: Option<PathBuf>,
    owner: &str,
    epoch: u64,
    budget: &V4InflightBudget,
) -> Result<Option<ReservedIndex>> {
    let previous = epoch.checked_sub(1).ok_or_else(generation_overflow)?;
    if previous == 0 {
        return Ok(None);
    }
    let root =
        root.ok_or_else(|| mismatch("compact SQL checkpoint store has no local root".into()))?;
    let owner = owner.to_owned();
    let budget = budget.clone();
    tokio::task::spawn_blocking(move || {
        read_previous_index(&mut V4Store::new(root), &owner, previous, &budget)
    })
    .await
    .map_err(|_| mismatch("compact SQL predecessor read could not complete".into()))?
}

fn read_previous_index(
    store: &mut V4Store,
    owner: &str,
    epoch: u64,
    budget: &V4InflightBudget,
) -> Result<Option<ReservedIndex>> {
    let path = store
        .root()
        .join("manifests")
        .join(format!("epoch-{epoch}.json"));
    let (_reservation, manifest) = read_predecessor_manifest(&path, budget)?;
    if manifest.epoch != epoch {
        return Err(mismatch(
            "preceding compact SQL manifest epoch differs".into(),
        ));
    }
    let entry = manifest
        .operators
        .get(owner)
        .ok_or_else(|| mismatch("preceding compact SQL operator is absent".into()))?;
    let OperatorV4::Table { partitions, .. } = entry else {
        return Ok(None);
    };
    let root = compact_root(partitions, owner, epoch)?;
    read_reserved_index(store, root, budget).map(Some)
}

fn read_reserved_index(
    store: &mut V4Store,
    root: &V4Handle,
    budget: &V4InflightBudget,
) -> Result<ReservedIndex> {
    let reservation = budget.reserve(reserve_for(root.byte_len)?)?;
    let (index, _) = checked_index(store, root)?;
    Ok(ReservedIndex {
        index,
        _reservation: reservation,
    })
}

fn read_predecessor_manifest(
    path: &Path,
    budget: &V4InflightBudget,
) -> Result<(V4CaptureReservation, V4Manifest)> {
    let metadata = fs::symlink_metadata(path).map_err(|_| invalid_predecessor_manifest())?;
    let length = metadata.len();
    if !metadata.is_file() || length > MAX_MANIFEST_DOCUMENT_BYTES as u64 {
        return Err(invalid_predecessor_manifest());
    }
    let reservation = budget.reserve(reserve_for(length)?)?;
    let document = read_manifest_bytes(path, length)?;
    let manifest = V4Manifest::from_bytes(&document)?;
    Ok((reservation, manifest))
}

fn read_manifest_bytes(path: &Path, length: u64) -> Result<Vec<u8>> {
    let file = File::open(path).map_err(|_| invalid_predecessor_manifest())?;
    let mut bytes = Vec::new();
    file.take(length + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| invalid_predecessor_manifest())?;
    if bytes.len() as u64 != length {
        return Err(invalid_predecessor_manifest());
    }
    Ok(bytes)
}

fn invalid_predecessor_manifest() -> crate::CalcFlowError {
    mismatch("preceding compact SQL manifest is unreadable or oversized".into())
}

#[cfg(test)]
pub(crate) fn load_compact_sql_pages(
    store: &mut V4Store,
    manifest: &V4Manifest,
    owner: &str,
    budget: &V4InflightBudget,
) -> Result<(OperatorStateSnapshot, CompactSqlPageLayout)> {
    let (root, state_fingerprint) = compact_manifest_root(manifest, owner)?;
    load_partition_snapshot(store, root, state_fingerprint, budget)
}

pub(crate) fn load_compact_sql_pages_parallel(
    store: &V4Store,
    manifest: &V4Manifest,
    owner: &str,
    budget: &V4InflightBudget,
    max_workers: usize,
) -> Result<(OperatorStateSnapshot, CompactSqlPageLayout)> {
    let (root, state_fingerprint) = compact_manifest_root(manifest, owner)?;
    let root_receipt = budget.reserve(reserve_for(root.byte_len)?)?;
    let (index, layout) = checked_index_owned(store, root)?;
    let bytes = index
        .pages
        .iter()
        .try_fold(0, |total, entry| add_reservation(total, entry.byte_len))?;
    let pages_receipt = budget.reserve(bytes)?;
    let reservation: Arc<dyn std::any::Any + Send + Sync> = Arc::new((root_receipt, pages_receipt));
    let snapshot =
        load_segments_parallel(store, index, state_fingerprint, &reservation, max_workers)?;
    Ok((snapshot, layout))
}

fn compact_manifest_root<'a>(
    manifest: &'a V4Manifest,
    owner: &str,
) -> Result<(&'a V4Handle, &'a str)> {
    let Some(OperatorV4::Table {
        partitions,
        state_fingerprint,
        ..
    }) = manifest.operators.get(owner)
    else {
        return Err(mismatch(
            "compact SQL table is absent from the manifest".into(),
        ));
    };
    let root = compact_root(partitions, owner, manifest.epoch)?;
    Ok((root, state_fingerprint.as_str()))
}

#[cfg(test)]
fn load_partition_snapshot(
    store: &mut V4Store,
    root: &V4Handle,
    fingerprint: &str,
    budget: &V4InflightBudget,
) -> Result<(OperatorStateSnapshot, CompactSqlPageLayout)> {
    let root_receipt = budget.reserve(reserve_for(root.byte_len)?)?;
    let (index, layout) = checked_index(store, root)?;
    let bytes = index
        .pages
        .iter()
        .try_fold(0, |total, entry| add_reservation(total, entry.byte_len))?;
    let pages_receipt = budget.reserve(bytes)?;
    let reservation: Arc<dyn std::any::Any + Send + Sync> = Arc::new((root_receipt, pages_receipt));
    let snapshot = load_segments(store, index, fingerprint, &reservation)?;
    Ok((snapshot, layout))
}

fn compact_root<'a>(
    partitions: &'a [PartitionV4],
    owner: &str,
    epoch: u64,
) -> Result<&'a V4Handle> {
    let [partition] = partitions else {
        return Err(invalid_inventory());
    };
    let root = &partition.root;
    if partition.key_group != 0
        || root.owner != owner
        || root.object_id != "0"
        || root.epoch != epoch
    {
        return Err(mismatch(
            "compact SQL partition root identity differs".into(),
        ));
    }
    if root.byte_len > (HEADER_BYTES + MAX_INDEX_BYTES) as u64 {
        return Err(mismatch(
            "compact SQL partition index exceeds its byte limit".into(),
        ));
    }
    root.validate(epoch)?;
    Ok(root)
}

fn checked_index(
    store: &mut V4Store,
    root: &V4Handle,
) -> Result<(PartitionIndex, CompactSqlPageLayout)> {
    let epoch = root.epoch;
    let bytes = store.read_typed_object(root, ObjectKind::PartitionIndex, epoch)?;
    validate_checked_index(&bytes, root, epoch)
}

fn checked_index_owned(
    store: &V4Store,
    root: &V4Handle,
) -> Result<(PartitionIndex, CompactSqlPageLayout)> {
    let epoch = root.epoch;
    let bytes = store.read_typed_object_owned(root, ObjectKind::PartitionIndex, epoch)?;
    validate_checked_index(&bytes, root, epoch)
}

fn validate_checked_index(
    bytes: &[u8],
    root: &V4Handle,
    epoch: u64,
) -> Result<(PartitionIndex, CompactSqlPageLayout)> {
    let index = parse_partition_index(bytes, 0, epoch)?;
    let layout = index_layout(&index)?;
    validate_allocator(&index)?;
    for (role, entry) in layout.pages(epoch)?.iter().zip(&index.pages) {
        role.validate(entry, root)?;
    }
    Ok((index, layout))
}

fn index_layout(index: &PartitionIndex) -> Result<CompactSqlPageLayout> {
    let frame_count = index
        .pages
        .len()
        .checked_sub(FIXED_COLUMNS.len())
        .ok_or_else(invalid_inventory)?;
    if index.rolling.is_some() || frame_count > MAX_FRAMES as usize {
        return Err(invalid_inventory());
    }
    Ok(CompactSqlPageLayout {
        base_generation: index.pages[BASE_SLOT as usize].page_id.generation,
        frame_count,
    })
}

fn validate_allocator(index: &PartitionIndex) -> Result<()> {
    if index.next_generations.len() != index.pages.len() + index.free_slots.len()
        || index
            .free_slots
            .iter()
            .any(|&slot| !(FIRST_FRAME_SLOT..FIRST_FRAME_SLOT + MAX_FRAMES).contains(&slot))
    {
        return Err(invalid_inventory());
    }
    for page in &index.pages {
        let id = page.page_id;
        let next = id
            .generation
            .checked_add(1)
            .ok_or_else(generation_overflow)?;
        if index.next_generations.get(&id.slot).copied() != Some(next) {
            return Err(invalid_inventory());
        }
    }
    Ok(())
}

fn validate_page_path(root: &V4Handle, entry: &PageEntry) -> Result<()> {
    let (lineage, _) = root
        .relative_path
        .split_once('/')
        .ok_or_else(invalid_inventory)?;
    let handle = &entry.handle;
    let path = format!(
        "{lineage}/epochs/{}/{}/{}/{}/{}/{}.cfst4",
        handle.epoch,
        handle.owner,
        ObjectKind::Page.directory(),
        handle.object_id,
        entry.page_id.generation,
        handle.sha256,
    );
    if handle.relative_path != path {
        return Err(mismatch(
            "compact SQL page path differs from its identity".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
fn load_segments(
    store: &mut V4Store,
    index: PartitionIndex,
    fingerprint: &str,
    reservation: &Arc<dyn std::any::Any + Send + Sync>,
) -> Result<OperatorStateSnapshot> {
    let mut pages = index.pages.into_iter();
    let metadata = pages.next().ok_or_else(invalid_inventory)?;
    let inline_metadata = load_metadata(store, &metadata, fingerprint)?;
    let segments = pages
        .map(|entry| {
            let bytes = store.read_typed_object(
                &entry.handle,
                ObjectKind::Page,
                entry.page_id.generation,
            )?;
            Ok((
                entry.column,
                StateSegment::new(bytes).with_owner(Arc::clone(reservation)),
            ))
        })
        .collect::<Result<_>>()?;
    Ok(OperatorStateSnapshot {
        inline_metadata,
        segments,
    })
}

fn load_segments_parallel(
    store: &V4Store,
    index: PartitionIndex,
    fingerprint: &str,
    reservation: &Arc<dyn std::any::Any + Send + Sync>,
    max_workers: usize,
) -> Result<OperatorStateSnapshot> {
    let mut pages = index.pages.into_iter();
    let metadata = pages.next().ok_or_else(invalid_inventory)?;
    let inline_metadata = load_metadata_owned(store, &metadata, fingerprint)?;
    let entries: Vec<PageEntry> = pages.collect();
    let loaded = super::store::run_parallel_map(&entries, max_workers, |entry| {
        let bytes = store.read_typed_object_owned(
            &entry.handle,
            ObjectKind::Page,
            entry.page_id.generation,
        )?;
        Ok((
            entry.column.clone(),
            StateSegment::new(bytes).with_owner(Arc::clone(reservation)),
        ))
    })?;
    Ok(OperatorStateSnapshot {
        inline_metadata,
        segments: loaded.into_iter().collect(),
    })
}

#[cfg(test)]
fn load_metadata(store: &mut V4Store, page: &PageEntry, fingerprint: &str) -> Result<JsonMap> {
    if page.byte_len > (HEADER_BYTES + MAX_METADATA_BYTES) as u64 {
        return Err(mismatch(
            "compact SQL operator metadata exceeds its byte limit".into(),
        ));
    }
    let bytes = store.read_typed_object(&page.handle, ObjectKind::Page, page.page_id.generation)?;
    decode_compact_metadata(&bytes, fingerprint)
}

fn load_metadata_owned(store: &V4Store, page: &PageEntry, fingerprint: &str) -> Result<JsonMap> {
    if page.byte_len > (HEADER_BYTES + MAX_METADATA_BYTES) as u64 {
        return Err(mismatch(
            "compact SQL operator metadata exceeds its byte limit".into(),
        ));
    }
    let bytes =
        store.read_typed_object_owned(&page.handle, ObjectKind::Page, page.page_id.generation)?;
    decode_compact_metadata(&bytes, fingerprint)
}

fn decode_compact_metadata(bytes: &[u8], fingerprint: &str) -> Result<JsonMap> {
    let metadata: NativeMetadata = serde_json::from_slice(bytes)
        .map_err(|_| mismatch("compact SQL operator metadata is invalid".into()))?;
    if metadata.state_fingerprint != fingerprint
        || metadata_fingerprint(&metadata.inline_metadata)? != fingerprint
    {
        return Err(mismatch(
            "compact SQL operator metadata fingerprint differs".into(),
        ));
    }
    Ok(metadata.inline_metadata)
}

fn checked_metadata(metadata: &JsonMap) -> Result<(String, serde_json::Value, u64)> {
    let fingerprint = metadata_fingerprint(metadata)?;
    let value = serde_json::to_value(NativeMetadata {
        state_fingerprint: fingerprint.clone(),
        inline_metadata: metadata.clone(),
    })
    .map_err(|_| mismatch("compact SQL operator metadata encoding failed".into()))?;
    let bytes = canonical_json(&value)?.len();
    if bytes > MAX_METADATA_BYTES {
        return Err(mismatch(
            "compact SQL operator metadata exceeds its byte limit".into(),
        ));
    }
    Ok((fingerprint, value, bytes as u64))
}

fn invalid_inventory() -> crate::CalcFlowError {
    mismatch("compact SQL page inventory differs".into())
}

fn generation_overflow() -> crate::CalcFlowError {
    mismatch("compact SQL page generation overflowed".into())
}

fn reserve_for(bytes: u64) -> Result<u64> {
    bytes
        .checked_mul(3)
        .ok_or_else(|| mismatch("compact SQL page reservation overflowed".into()))
}

fn add_reservation(total: u64, bytes: u64) -> Result<u64> {
    total
        .checked_add(reserve_for(bytes)?)
        .ok_or_else(|| mismatch("compact SQL page reservation overflowed".into()))
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{
        BASE_SLOT, CompactSqlCapture, CompactSqlPageLayout, FIRST_FRAME_SLOT, MAX_FRAMES,
        OperatorV4, V4InflightBudget, V4Manifest, V4ObjectStore, V4Store, index_layout,
        read_previous_index, reserve_for, validate_allocator,
    };
    use crate::{
        CalcFlowError, JsonMap, OperatorStateSnapshot, Result, StateSegment,
        state::v4::{
            EncodedObject, NewObject, ObjectPayload, OpaqueObject, V4Handle, encode_object,
            manifest_fingerprint,
        },
    };

    struct InMemoryPages;

    #[async_trait::async_trait]
    impl V4ObjectStore for InMemoryPages {
        async fn write_objects(
            &mut self,
            epoch: u64,
            objects: Vec<NewObject>,
        ) -> Result<Vec<EncodedObject>> {
            objects
                .iter()
                .map(|object| encode_object(object, Path::new("lineage"), epoch))
                .collect()
        }

        async fn write_opaque(
            &mut self,
            _epoch: u64,
            _objects: Vec<OpaqueObject>,
        ) -> Result<Vec<EncodedObject>> {
            unreachable!("the fixture writes only native pages");
        }

        fn record_carried(&mut self, _count: usize) {}

        fn read_epoch_manifest(&self, _epoch: u64) -> Result<Option<V4Manifest>> {
            unreachable!("the fixture supplies the previous index");
        }

        fn read_object(&mut self, _handle: &V4Handle) -> Result<ObjectPayload> {
            unreachable!("carried handles do not require a payload read");
        }
    }

    #[tokio::test]
    async fn repeated_group_log_compaction_reuses_bounded_page_slots() {
        let generations_per_cycle = u64::from(MAX_FRAMES) + 1;
        let layouts = (0_u64..3).flat_map(|cycle| {
            (0..=MAX_FRAMES).map(move |frames| CompactSqlPageLayout {
                base_generation: cycle * generations_per_cycle,
                frame_count: frames as usize,
            })
        });
        let final_full = CompactSqlPageLayout {
            base_generation: 3 * generations_per_cycle,
            frame_count: 0,
        };
        let mut store = InMemoryPages;
        let mut previous = None;
        for (cut, layout) in layouts.chain(std::iter::once(final_full)).enumerate() {
            let epoch = cut as u64 + 1;
            let snapshot = OperatorStateSnapshot {
                inline_metadata: JsonMap::new(),
                segments: layout
                    .pages(epoch)
                    .unwrap()
                    .into_iter()
                    .skip(1)
                    .map(|role| {
                        let segment = StateSegment::new(role.generation.to_le_bytes().to_vec());
                        (role.column, segment)
                    })
                    .collect(),
            };
            let capture = CompactSqlCapture::new(&snapshot, layout).unwrap();
            let writes = capture
                .assign_pages(previous.as_ref(), "sql", epoch, serde_json::json!({}))
                .unwrap();
            let (index, carried) = writes.finish(&mut store, epoch).await.unwrap();

            index.validate(epoch).unwrap();
            validate_allocator(&index).unwrap();
            assert_eq!(index_layout(&index).unwrap(), layout);
            assert_eq!(carried, layout.frame_count);
            let live = FIRST_FRAME_SLOT + u32::try_from(layout.frame_count).unwrap();
            let allocated = if layout.base_generation == 0 {
                live
            } else {
                FIRST_FRAME_SLOT + MAX_FRAMES
            };
            assert!(index.next_generations.keys().copied().eq(0..allocated));
            assert!(index.free_slots.iter().copied().eq(live..allocated));

            if let Some(prior) = &previous {
                assert!(
                    prior
                        .next_generations
                        .iter()
                        .all(|(slot, next)| index.next_generations[slot] >= *next)
                );
                if layout.frame_count > 0 {
                    for page in std::iter::once(&prior.pages[BASE_SLOT as usize])
                        .chain(&prior.pages[FIRST_FRAME_SLOT as usize..])
                    {
                        assert_eq!(index.pages[page.page_id.slot as usize].handle, page.handle);
                    }
                }
            }
            previous = Some(index);
        }
    }

    #[test]
    fn predecessor_reserves_manifest_and_index_before_loading() {
        let directory = tempfile::tempdir().unwrap();
        let mut store = V4Store::new(directory.path().join("lineage"));
        let mut manifest = V4Manifest::from_bytes(include_bytes!(
            "../../../tests/fixtures/checkpoint-v4/manifest-v4.json"
        ))
        .unwrap();
        let Some(OperatorV4::Table { partitions, .. }) = manifest.operators.get_mut("rolling")
        else {
            panic!("fixture must contain a table operator");
        };
        partitions.truncate(1);
        let root = &mut partitions[0].root;
        root.object_id = "0".into();
        root.relative_path = format!(
            "lineage/epochs/7/rolling/partitions/0/7/{}.cfst4",
            root.sha256
        );
        manifest.manifest_fingerprint = manifest_fingerprint(&manifest).unwrap();
        let path = store.publish_manifest(&manifest).unwrap();
        let manifest_fee = reserve_for(std::fs::metadata(path).unwrap().len()).unwrap();

        // The index file is absent, so an attempted read produces a different error.
        for limit in [manifest_fee - 1, manifest_fee] {
            let budget = V4InflightBudget::new(limit);
            let result = read_previous_index(&mut store, "rolling", 7, &budget);
            assert!(matches!(
                result,
                Err(CalcFlowError::CheckpointMismatch { message })
                    if message.contains("in-flight reservation")
            ));
            assert!(budget.reserve(limit).is_ok());
        }
    }
}
