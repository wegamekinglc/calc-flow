//! Managed Rolling `StateTable` page publication and recovery.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
};

use datafusion::arrow::{
    datatypes::{DataType, Field, Schema},
    record_batch::RecordBatch,
};

use super::super::{
    core::{
        KEYED_PAGE_ROWS, KeyGroupId, PageRef, PartitionLineage, Retention, RingValue, StateTable,
        TableFreeze, TableLineage, TableSnapshot,
    },
    layout7::validate_numeric,
    pages::PageId,
};
use super::{
    MAX_INDEX_BYTES, PageEntry, PageHandles, PageIdentities, PartitionIndex, RollingPartition,
    collect_page_objects, decode_page_record, decode_ring_shape, page_id, page_location,
    parse_metadata, partition_index, partition_root_object, slot_allocator, snapshot_from_lineage,
};
use crate::{
    EventTime, JsonMap, OperatorStateSnapshot, Result, StateSegment,
    state::{
        manifest::{ManifestIngressState, OperatorIngressManifestEntry},
        v4::{
            ArrowPayload, NewObject, ObjectKind, ObjectPayload, OperatorV4, V4CaptureReservation,
            V4Handle, V4InflightBudget, V4Manifest, V4Store, format_error,
            manifest::PartitionV4,
            mismatch,
            native::{RollingPageStore, metadata_fingerprint},
        },
    },
};

mod pack;
mod record;

pub(super) use pack::is_packed_page;
use record::read_rolling_record;

#[derive(Clone, Debug, Default)]
pub(crate) struct RollingPageHandles(Arc<PageHandles>);

#[derive(Clone, Debug, Default)]
pub(crate) struct RollingPageSettlement(Arc<Mutex<Option<RollingPageBase>>>);

#[derive(Debug)]
struct RollingPageBase {
    lineage: TableLineage,
    handles: RollingPageHandles,
}

impl RollingPageSettlement {
    pub(crate) fn settle(&self, table: &mut StateTable, epoch: u64) -> Result<RollingPageHandles> {
        let base = self
            .0
            .lock()
            .expect("publication result lock")
            .take()
            .ok_or_else(|| {
                mismatch("the preceding Rolling cut has no publication result".into())
            })?;
        table.settle_freeze(epoch, base.lineage)?;
        Ok(base.handles)
    }
}

pub(crate) struct PublishedRollingPages {
    settlement: RollingPageSettlement,
    base: RollingPageBase,
}

impl PublishedRollingPages {
    pub(crate) fn publish(self) {
        *self.settlement.0.lock().expect("publication result lock") = Some(self.base);
    }
}

#[derive(Clone, Debug)]
pub(crate) struct RollingPagesCapture {
    frozen: Arc<Mutex<Option<TableFreeze>>>,
    pending: Arc<[RecordBatch]>,
    metadata: JsonMap,
    previous: RollingPageHandles,
    settlement: RollingPageSettlement,
    early_reservation: V4CaptureReservation,
    reservation_bytes: u64,
}

impl RollingPagesCapture {
    pub(crate) fn new(
        frozen: TableFreeze,
        pending: Vec<RecordBatch>,
        metadata: JsonMap,
        previous: RollingPageHandles,
        settlement: RollingPageSettlement,
        early_reservation: V4CaptureReservation,
    ) -> Result<Self> {
        let reservation_bytes = Self::estimate_bytes(&frozen, &pending, &previous)?;
        Ok(Self {
            frozen: Arc::new(Mutex::new(Some(frozen))),
            pending: pending.into(),
            metadata,
            previous,
            settlement,
            early_reservation,
            reservation_bytes,
        })
    }

    pub(crate) fn metadata(&self) -> JsonMap {
        self.metadata.clone()
    }

    pub(crate) fn with_metadata(mut self, metadata: JsonMap) -> Self {
        self.metadata = metadata;
        self
    }

    pub(crate) const fn reservation_bytes(&self) -> u64 {
        self.reservation_bytes
    }

    pub(crate) fn precharged_bytes(&self) -> u64 {
        self.early_reservation.bytes()
    }

    fn estimate_bytes(
        freeze: &TableFreeze,
        pending: &[RecordBatch],
        previous: &RollingPageHandles,
    ) -> Result<u64> {
        let pending_bytes = pending.iter().try_fold(0_usize, |bytes, record| {
            bytes.checked_add(record.get_array_memory_size())
        });
        let index_bytes = previous
            .0
            .len()
            .checked_add(freeze.captured_pages())
            .and_then(|pages| pages.checked_add(freeze.partition_count()))
            .and_then(|pages| pages.checked_mul(1024));
        freeze
            .reservation_bytes()
            .checked_add(pending_bytes.unwrap_or(usize::MAX))
            .and_then(|bytes| bytes.checked_add(index_bytes?))
            // The packed Arrow row carries two numeric groups as metadata and one value list.
            .and_then(|bytes| {
                bytes.checked_add(freeze.captured_pages() * pack::PAGE_METADATA_BYTES)
            })
            .and_then(|bytes| bytes.checked_mul(3))
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| mismatch("Rolling checkpoint reservation size overflowed".into()))
    }

    fn append_pending_objects(&self, objects: &mut Vec<NewObject>, owner: &str, epoch: u64) {
        objects.extend(self.pending.iter().enumerate().map(|(index, record)| {
            let schema = record.schema();
            NewObject {
                kind: ObjectKind::Page,
                owner: owner.to_owned(),
                object_id: format!("pending/{index:020}"),
                generation: epoch,
                payload: ObjectPayload::Arrow(ArrowPayload {
                    fields: schema
                        .fields()
                        .iter()
                        .map(|field| field.as_ref().clone())
                        .collect(),
                    columns: record.columns().to_vec(),
                    metadata: schema.metadata().clone(),
                }),
            }
        }));
    }

    fn collect_persisted_handles<'a>(
        &self,
        persisted: impl IntoIterator<Item = &'a V4Handle>,
        identities: &PageIdentities,
        packed: &BTreeMap<String, Vec<PageId>>,
    ) -> Result<(PageHandles, Vec<V4Handle>)> {
        let mut handles = (*self.previous.0).clone();
        let mut pending = Vec::with_capacity(self.pending.len());
        for handle in persisted {
            if let Some(ids) = packed.get(handle.object_id.as_str()) {
                handles.extend(ids.iter().map(|&id| (id, handle.clone())));
            } else if handle.object_id.starts_with("pending/") {
                pending.push(handle.clone());
            } else {
                let key = (handle.owner.clone(), handle.object_id.clone());
                let id = identities
                    .get(&key)
                    .copied()
                    .ok_or_else(|| mismatch("persisted Rolling page identity is unknown".into()))?;
                handles.insert(id, handle.clone());
            }
        }
        pending.sort_by(|a, b| a.object_id.cmp(&b.object_id));
        Ok((handles, pending))
    }

    pub(crate) async fn persist(
        &self,
        store: &mut impl RollingPageStore,
        owner: &str,
        epoch: u64,
        progress: BTreeMap<String, OperatorIngressManifestEntry>,
        output_frontier: Option<EventTime>,
    ) -> Result<(OperatorV4, PublishedRollingPages)> {
        let frozen = self.take_frozen(epoch)?;
        let state_fingerprint = metadata_fingerprint(&self.metadata)?;
        let previous = Arc::clone(&self.previous.0);
        let owner_for_encoding = owner.to_owned();
        let (lineage, objects, identities, packed) = tokio::task::spawn_blocking(move || {
            let (lineage, objects, identities) =
                collect_page_objects(frozen, &previous, &owner_for_encoding);
            let (objects, packed) =
                pack::pack_objects(objects, &identities, &owner_for_encoding, epoch)?;
            Ok::<_, crate::CalcFlowError>((lineage, objects, identities, packed))
        })
        .await
        .map_err(|error| format_error(format!("Rolling page worker failed: {error}")))??;
        let (handles, pending) = self
            .persist_pages(store, owner, epoch, objects, &identities, &packed)
            .await?;
        let (root, live_handles) = self
            .persist_partition(store, owner, epoch, &lineage, &handles, pending)
            .await?;
        store.commit_pages().await?;
        let epoch_state = OperatorV4::Table {
            state_fingerprint,
            progress,
            output_frontier,
            partitions: vec![PartitionV4 { key_group: 0, root }],
        };
        Ok((
            epoch_state,
            PublishedRollingPages {
                settlement: self.settlement.clone(),
                base: RollingPageBase {
                    lineage,
                    handles: RollingPageHandles(Arc::new(live_handles)),
                },
            },
        ))
    }

    fn take_frozen(&self, epoch: u64) -> Result<TableFreeze> {
        let frozen = self
            .frozen
            .lock()
            .expect("frozen table lock")
            .take()
            .ok_or_else(|| mismatch("Rolling checkpoint capture was already consumed".into()))?;
        if frozen.epoch() != epoch || frozen.partition_count() != 1 {
            return Err(mismatch(
                "Rolling capture epoch or group count differs".into(),
            ));
        }
        Ok(frozen)
    }

    async fn persist_partition(
        &self,
        store: &mut impl RollingPageStore,
        owner: &str,
        epoch: u64,
        lineage: &TableLineage,
        handles: &PageHandles,
        pending: Vec<V4Handle>,
    ) -> Result<(V4Handle, PageHandles)> {
        let group = KeyGroupId(0);
        let partition = lineage
            .partitions
            .get(&group)
            .ok_or_else(|| mismatch("Rolling checkpoint is missing group 0".into()))?;
        let index = partition_index(
            group,
            partition,
            handles,
            epoch,
            Some(RollingPartition {
                metadata: self.metadata.clone(),
                pending,
            }),
        )?;
        let live_handles = index
            .pages
            .iter()
            .map(|entry| (page_id(entry), entry.handle.clone()))
            .collect::<PageHandles>();
        let root = partition_root_object(group, index, epoch, owner)?;
        let roots = store.stage_pages(epoch, vec![root]).await?;
        let [root] = roots.as_slice() else {
            return Err(mismatch("Rolling cut requires one partition root".into()));
        };
        store.record_carried(
            live_handles
                .iter()
                .filter(|&(id, handle)| self.previous.0.get(id) == Some(handle))
                .count(),
        );
        Ok((root.clone(), live_handles))
    }

    async fn persist_pages(
        &self,
        store: &mut impl RollingPageStore,
        owner: &str,
        epoch: u64,
        mut objects: Vec<NewObject>,
        identities: &PageIdentities,
        packed: &BTreeMap<String, Vec<PageId>>,
    ) -> Result<(PageHandles, Vec<V4Handle>)> {
        self.append_pending_objects(&mut objects, owner, epoch);
        let staged = store.stage_pages(epoch, objects).await?;
        self.collect_persisted_handles(&staged, identities, packed)
    }
}

pub(crate) const ROLLING_PARTITION_SEGMENT: &str = "__cf_rolling_partition";

#[cfg(test)]
pub(crate) fn load_rolling_pages(
    store: &mut V4Store,
    manifest: &V4Manifest,
    owner: &str,
    max_window: usize,
    budget: &V4InflightBudget,
) -> Result<OperatorStateSnapshot> {
    let Some(OperatorV4::Table {
        partitions,
        state_fingerprint,
        progress,
        ..
    }) = manifest.operators.get(owner)
    else {
        return Err(mismatch("Rolling Table operator is absent".into()));
    };
    let [root] = partitions.as_slice() else {
        return Err(mismatch("Rolling checkpoint must have one group".into()));
    };
    let epoch = manifest.epoch;
    let (root_receipt, bytes, index) = read_rolling_root(store, root, owner, epoch, budget)?;
    let rolling = validate_loaded_partition(&index, state_fingerprint, progress, manifest, owner)?;
    let segments_receipt = budget.reserve(rolling_restore_bytes(&index, max_window)?)?;
    let mut segments = BTreeMap::from([(
        ROLLING_PARTITION_SEGMENT.to_owned(),
        StateSegment::new(bytes).with_owner(Arc::new((root_receipt, segments_receipt))),
    )]);
    read_rolling_segments(store, &index, rolling, epoch, &mut segments)?;
    Ok(OperatorStateSnapshot {
        inline_metadata: rolling.metadata.clone(),
        segments,
    })
}

pub(crate) fn load_rolling_pages_parallel(
    store: &V4Store,
    manifest: &V4Manifest,
    owner: &str,
    max_window: usize,
    budget: &V4InflightBudget,
    max_workers: usize,
) -> Result<OperatorStateSnapshot> {
    let Some(OperatorV4::Table {
        partitions,
        state_fingerprint,
        progress,
        ..
    }) = manifest.operators.get(owner)
    else {
        return Err(mismatch("Rolling Table operator is absent".into()));
    };
    let [root] = partitions.as_slice() else {
        return Err(mismatch("Rolling checkpoint must have one group".into()));
    };
    let epoch = manifest.epoch;
    let (root_receipt, bytes, index) = read_rolling_root_owned(store, root, owner, epoch, budget)?;
    let rolling = validate_loaded_partition(&index, state_fingerprint, progress, manifest, owner)?;
    let segments_receipt = budget.reserve(rolling_restore_bytes(&index, max_window)?)?;
    let mut segments = BTreeMap::from([(
        ROLLING_PARTITION_SEGMENT.to_owned(),
        StateSegment::new(bytes).with_owner(Arc::new((root_receipt, segments_receipt))),
    )]);
    read_rolling_segments_parallel(store, &index, rolling, epoch, max_workers, &mut segments)?;
    Ok(OperatorStateSnapshot {
        inline_metadata: rolling.metadata.clone(),
        segments,
    })
}

fn validate_loaded_partition<'a>(
    index: &'a PartitionIndex,
    state_fingerprint: &str,
    progress: &BTreeMap<String, OperatorIngressManifestEntry>,
    manifest: &V4Manifest,
    owner: &str,
) -> Result<&'a RollingPartition> {
    let rolling = index
        .rolling
        .as_ref()
        .ok_or_else(|| mismatch("Rolling partition representation is absent".into()))?;
    if index.key_group != 0 || metadata_fingerprint(&rolling.metadata)? != state_fingerprint {
        return Err(mismatch(
            "Rolling partition group or metadata fingerprint differs".into(),
        ));
    }
    validate_cut_metadata(&rolling.metadata, progress, manifest, owner)?;
    validate_page_handles(index, rolling, owner, manifest.epoch)?;
    Ok(rolling)
}

#[cfg(test)]
fn read_rolling_root(
    store: &mut V4Store,
    root: &PartitionV4,
    owner: &str,
    epoch: u64,
    budget: &V4InflightBudget,
) -> Result<(V4CaptureReservation, Vec<u8>, PartitionIndex)> {
    validate_root_handle(root, owner, epoch)?;
    let root_receipt = budget.reserve(restore_bytes(root.root.byte_len)?)?;
    let bytes = store.read_typed_object(&root.root, ObjectKind::PartitionIndex, epoch)?;
    let index = PartitionIndex::from_bytes(&bytes, epoch)?;
    Ok((root_receipt, bytes, index))
}

fn read_rolling_root_owned(
    store: &V4Store,
    root: &PartitionV4,
    owner: &str,
    epoch: u64,
    budget: &V4InflightBudget,
) -> Result<(V4CaptureReservation, Vec<u8>, PartitionIndex)> {
    validate_root_handle(root, owner, epoch)?;
    let root_receipt = budget.reserve(restore_bytes(root.root.byte_len)?)?;
    let bytes = store.read_typed_object_owned(&root.root, ObjectKind::PartitionIndex, epoch)?;
    let index = PartitionIndex::from_bytes(&bytes, epoch)?;
    Ok((root_receipt, bytes, index))
}

fn validate_root_handle(root: &PartitionV4, owner: &str, epoch: u64) -> Result<()> {
    if root.key_group != 0
        || root.root.owner != owner
        || root.root.object_id != "0"
        || root.root.epoch != epoch
        || root.root.byte_len > (MAX_INDEX_BYTES + 16) as u64
    {
        return Err(mismatch(
            "Rolling partition root identity or length differs".into(),
        ));
    }
    Ok(())
}

fn rolling_restore_bytes(index: &PartitionIndex, max_window: usize) -> Result<u64> {
    let page_count = index
        .pages
        .iter()
        .filter(|entry| entry.kind == "ring")
        .count();
    let samples = max_window
        .checked_mul(page_count)
        .and_then(|samples| u64::try_from(samples).ok())
        .ok_or_else(|| mismatch("Rolling restore capacity overflowed".into()))?;
    // The final slots and mutation stamps coexist with the contiguous Float64
    // history and its validity bitmap during layout-7 validation.
    let validation = samples
        .checked_mul(size_of::<f64>() as u64)
        .and_then(|bytes| bytes.checked_next_multiple_of(64))
        .and_then(|bytes| bytes.checked_add(samples.div_ceil(8).next_multiple_of(64)))
        .ok_or_else(|| mismatch("Rolling restore capacity overflowed".into()))?;
    let decoded = samples
        .checked_mul((size_of::<RingValue>() + size_of::<u64>()) as u64)
        .and_then(|bytes| bytes.checked_add(validation))
        .ok_or_else(|| mismatch("Rolling restore capacity overflowed".into()))?;
    let mut seen = BTreeSet::new();
    index
        .object_handles()
        .filter(|handle| seen.insert(handle.relative_path.as_str()))
        .try_fold(decoded, |total, handle| {
            total
                .checked_add(restore_bytes(handle.byte_len)?)
                .ok_or_else(|| mismatch("Rolling restore length overflowed".into()))
        })
}

#[cfg(test)]
fn read_rolling_segments(
    store: &mut V4Store,
    index: &PartitionIndex,
    rolling: &RollingPartition,
    epoch: u64,
    segments: &mut BTreeMap<String, StateSegment>,
) -> Result<()> {
    for entry in &index.pages {
        let key = pack::segment_key(&entry.handle);
        let generation = if is_packed_page(entry) {
            if segments.contains_key(&key) {
                continue;
            }
            entry.handle.epoch
        } else {
            entry.page_id.generation
        };
        let bytes = store.read_typed_object(&entry.handle, ObjectKind::Page, generation)?;
        segments.insert(key, StateSegment::new(bytes));
    }
    for handle in &rolling.pending {
        let bytes = store.read_typed_object(handle, ObjectKind::Page, epoch)?;
        segments.insert(handle.object_id.clone(), StateSegment::new(bytes));
    }
    Ok(())
}

fn read_rolling_segments_parallel(
    store: &V4Store,
    index: &PartitionIndex,
    rolling: &RollingPartition,
    epoch: u64,
    max_workers: usize,
    segments: &mut BTreeMap<String, StateSegment>,
) -> Result<()> {
    let mut seen = BTreeSet::new();
    let mut tasks = Vec::new();
    for entry in &index.pages {
        let key = pack::segment_key(&entry.handle);
        let generation = if is_packed_page(entry) {
            if !seen.insert(key.clone()) {
                continue;
            }
            entry.handle.epoch
        } else {
            entry.page_id.generation
        };
        tasks.push((key, &entry.handle, generation));
    }
    for handle in &rolling.pending {
        tasks.push((handle.object_id.clone(), handle, epoch));
    }
    let loaded = crate::state::v4::store::run_parallel_map(
        &tasks,
        max_workers,
        |(key, handle, generation)| {
            let segment = store.read_typed_segment_owned(handle, ObjectKind::Page, *generation)?;
            Ok((key.clone(), segment))
        },
    )?;
    segments.extend(loaded);
    Ok(())
}

fn validate_cut_metadata(
    metadata: &JsonMap,
    progress: &BTreeMap<String, OperatorIngressManifestEntry>,
    manifest: &V4Manifest,
    owner: &str,
) -> Result<()> {
    let Some(ingress) = progress.values().next().filter(|_| progress.len() == 1) else {
        return Err(mismatch(
            "Rolling native checkpoint requires one ingress".into(),
        ));
    };
    let watermark = ingress
        .watermark
        .map_or(serde_json::Value::Null, |watermark| {
            serde_json::Value::from(watermark.as_micros())
        });
    let ended = ingress.state == ManifestIngressState::Ended;
    if metadata
        .get("operator_id")
        .and_then(serde_json::Value::as_str)
        != Some(owner)
        || metadata
            .get("pipeline_fingerprint")
            .and_then(serde_json::Value::as_str)
            != Some(manifest.pipeline_fingerprint.as_str())
        || metadata.get("epoch").and_then(serde_json::Value::as_u64) != Some(manifest.epoch)
        || metadata.get("ended").and_then(serde_json::Value::as_bool) != Some(ended)
        || metadata.get("last_input_watermark") != Some(&watermark)
    {
        return Err(mismatch(
            "Rolling operator identity or progress differs from the manifest".into(),
        ));
    }
    Ok(())
}

fn restore_bytes(bytes: u64) -> Result<u64> {
    bytes
        .checked_mul(3)
        .ok_or_else(|| mismatch("Rolling restore length overflowed".into()))
}

fn validate_page_handles(
    index: &PartitionIndex,
    rolling: &RollingPartition,
    owner: &str,
    epoch: u64,
) -> Result<()> {
    let mut slots = BTreeSet::new();
    for page in &index.pages {
        if page.handle.owner != owner
            || !slots.insert(page.page_id.slot)
            || !matches!(page.kind.as_str(), "metadata" | "keyed" | "ring")
        {
            return Err(mismatch(
                "Rolling state page owner, slot or kind differs".into(),
            ));
        }
    }
    pack::pack_handles(index)?;
    validate_pending_handles(&rolling.pending, owner, epoch)
}

fn validate_pending_handles(handles: &[V4Handle], owner: &str, epoch: u64) -> Result<()> {
    for (index, handle) in handles.iter().enumerate() {
        handle.validate(epoch)?;
        if handle.owner != owner
            || handle.epoch != epoch
            || handle.object_id != format!("pending/{index:020}")
        {
            return Err(mismatch("Rolling pending page identity differs".into()));
        }
    }
    Ok(())
}

pub(crate) fn restore_rolling_pages(
    table: &mut StateTable,
    snapshot: &OperatorStateSnapshot,
    owner: &str,
    epoch: u64,
    input_schema: &Schema,
) -> Result<(RollingPageHandles, Vec<RecordBatch>)> {
    let index =
        PartitionIndex::from_bytes(segment_bytes(snapshot, ROLLING_PARTITION_SEGMENT)?, epoch)?;
    let rolling = validate_snapshot_partition(snapshot, &index, owner, epoch)?;
    let table_snapshot = decode_rolling_table(table, snapshot, &index, epoch)?;
    let handles = RollingPageHandles(Arc::new(
        index
            .pages
            .iter()
            .map(|entry| (page_id(entry), entry.handle.clone()))
            .collect(),
    ));
    let pending = decode_pending_rows(snapshot, &rolling.pending, input_schema)?;
    table.restore(table_snapshot)?;
    Ok((handles, pending))
}

fn validate_snapshot_partition<'a>(
    snapshot: &OperatorStateSnapshot,
    index: &'a PartitionIndex,
    owner: &str,
    epoch: u64,
) -> Result<&'a RollingPartition> {
    let rolling = index
        .rolling
        .as_ref()
        .ok_or_else(|| mismatch("Rolling partition representation is absent".into()))?;
    let segments = index
        .object_handles()
        .map(pack::segment_key)
        .collect::<BTreeSet<_>>();
    if index.key_group != 0 || snapshot.segments.len() != segments.len() + 1 {
        return Err(mismatch(
            "Rolling page inventory differs from the snapshot".into(),
        ));
    }
    validate_page_handles(index, rolling, owner, epoch)?;
    Ok(rolling)
}

fn decode_rolling_table(
    table: &StateTable,
    snapshot: &OperatorStateSnapshot,
    index: &PartitionIndex,
    epoch: u64,
) -> Result<TableSnapshot> {
    let schema = table
        .layout7_schema()
        .ok_or_else(|| mismatch("Rolling page restore requires a prepared numeric table".into()))?;
    let Retention::Rows(window) = schema.retention else {
        return Err(mismatch("Rolling pages require a fixed row window".into()));
    };
    let lineage = decode_lineage(snapshot, index, epoch, window)?;
    let table_snapshot = snapshot_from_lineage(table, lineage)?;
    validate_numeric(&schema, &table_snapshot)?;
    Ok(table_snapshot)
}

fn decode_pending_rows(
    snapshot: &OperatorStateSnapshot,
    handles: &[V4Handle],
    input_schema: &Schema,
) -> Result<Vec<RecordBatch>> {
    handles
        .iter()
        .map(|handle| {
            let record = read_rolling_record(segment_bytes(snapshot, &handle.object_id)?)?;
            if record.schema().as_ref() != input_schema || record.num_rows() == 0 {
                return Err(mismatch(
                    "Rolling pending page schema or row count differs".into(),
                ));
            }
            Ok(record)
        })
        .collect()
}

fn segment_bytes<'a>(snapshot: &'a OperatorStateSnapshot, segment: &str) -> Result<&'a [u8]> {
    snapshot
        .segments
        .get(segment)
        .map(StateSegment::bytes)
        .ok_or_else(|| mismatch(format!("Rolling checkpoint segment {segment:?} is absent")))
}

fn decode_lineage(
    snapshot: &OperatorStateSnapshot,
    index: &PartitionIndex,
    epoch: u64,
    window: usize,
) -> Result<TableLineage> {
    let Some((metadata, remaining)) = index.pages.split_first() else {
        return Err(mismatch("Rolling partition has no metadata page".into()));
    };
    let (metadata_page, entity_count) = decode_rolling_metadata(snapshot, metadata)?;
    let packs = pack::pack_handles(index)?
        .into_iter()
        .map(|(key, handle)| Ok((key, pack::PagePack::read(snapshot, handle)?)))
        .collect::<Result<BTreeMap<_, _>>>()?;
    let (pages, retained_bytes) = decode_entity_pages(
        snapshot,
        remaining,
        &packs,
        metadata_page,
        entity_count,
        window,
    )?;
    let group = KeyGroupId(0);
    Ok(TableLineage {
        epoch,
        retained_bytes,
        partitions: BTreeMap::from([(
            group,
            PartitionLineage {
                pages,
                allocator: slot_allocator(&index.next_generations, &index.free_slots)?,
            },
        )]),
    })
}

fn decode_entity_pages(
    snapshot: &OperatorStateSnapshot,
    entries: &[PageEntry],
    packs: &BTreeMap<String, pack::PagePack>,
    metadata_page: PageRef,
    entity_count: usize,
    window: usize,
) -> Result<(BTreeMap<u32, PageRef>, usize)> {
    let mut retained_bytes = metadata_page.logical_bytes();
    let mut pages = BTreeMap::from([(0, metadata_page)]);
    let mut keyed_pages = BTreeSet::new();
    let mut ring_rows = BTreeSet::new();
    for entry in entries {
        let page = decode_entity_page(
            snapshot,
            entry,
            packs,
            &mut keyed_pages,
            &mut ring_rows,
            entity_count,
            window,
        )?;
        retained_bytes = retained_bytes
            .checked_add(page.logical_bytes())
            .ok_or_else(|| mismatch("Rolling page restore accounting overflowed".into()))?;
        pages.insert(entry.page_id.slot, page);
    }
    if ring_rows.len() != entity_count
        || keyed_pages.len() != entity_count.div_ceil(KEYED_PAGE_ROWS)
    {
        return Err(mismatch(
            "Rolling checkpoint entity page inventory is incomplete".into(),
        ));
    }
    Ok((pages, retained_bytes))
}

fn read_entity_page_record(
    snapshot: &OperatorStateSnapshot,
    entry: &PageEntry,
    packs: &BTreeMap<String, pack::PagePack>,
) -> Result<RecordBatch> {
    if is_packed_page(entry) {
        packs[&pack::segment_key(&entry.handle)].page(entry)
    } else {
        read_rolling_record(segment_bytes(snapshot, &entry.handle.object_id)?)
    }
}

fn decode_entity_page(
    snapshot: &OperatorStateSnapshot,
    entry: &PageEntry,
    packs: &BTreeMap<String, pack::PagePack>,
    keyed_pages: &mut BTreeSet<usize>,
    ring_rows: &mut BTreeSet<usize>,
    entity_count: usize,
    window: usize,
) -> Result<PageRef> {
    let record = read_entity_page_record(snapshot, entry, packs)?;
    match (entry.kind.as_str(), entry.column.as_str()) {
        ("keyed", "0") => validate_keyed_page(&record, keyed_pages, entity_count)?,
        ("ring", "0") => validate_ring_page(&record, ring_rows, entity_count, window)?,
        _ => {
            return Err(mismatch(
                "Rolling partition contains an unexpected page".into(),
            ));
        }
    }
    decode_checked_page(&record, entry)
}

fn decode_rolling_metadata(
    snapshot: &OperatorStateSnapshot,
    entry: &PageEntry,
) -> Result<(PageRef, usize)> {
    if entry.page_id.slot != 0 || entry.kind != "metadata" {
        return Err(mismatch(
            "Rolling partition slot 0 must contain metadata".into(),
        ));
    }
    let record = read_rolling_record(segment_bytes(snapshot, &entry.handle.object_id)?)?;
    check_field_layout(
        &record,
        &[
            Field::new("entity_index", DataType::UInt64, false),
            Field::new("entity_key", DataType::Binary, false),
        ],
    )?;
    let entity_count = record.num_rows();
    let metadata_page = decode_checked_page(&record, entry)?;
    validate_numeric_metadata_page(&metadata_page)?;
    Ok((metadata_page, entity_count))
}

fn validate_numeric_metadata_page(page: &PageRef) -> Result<()> {
    let PageRef::Metadata(metadata) = page else {
        return Err(mismatch("Rolling partition metadata page is absent".into()));
    };
    if !metadata.value.value_log_lengths.is_empty() {
        return Err(mismatch(
            "Rolling numeric state cannot contain a value log".into(),
        ));
    }
    Ok(())
}

fn validate_keyed_page(
    record: &RecordBatch,
    keyed_pages: &mut BTreeSet<usize>,
    entity_count: usize,
) -> Result<()> {
    let page_rows = KEYED_PAGE_ROWS;
    check_field_layout(record, &[Field::new("value", DataType::UInt64, false)])?;
    let page: usize = parse_metadata(record.schema().metadata(), "page_index")?;
    if page >= entity_count.div_ceil(page_rows)
        || !keyed_pages.insert(page)
        || record.num_rows() != page_rows.min(entity_count - page * page_rows)
    {
        return Err(mismatch(
            "Rolling keyed page position or row count differs".into(),
        ));
    }
    Ok(())
}

fn validate_ring_page(
    record: &RecordBatch,
    ring_rows: &mut BTreeSet<usize>,
    entity_count: usize,
    window: usize,
) -> Result<()> {
    check_field_layout(record, &[Field::new("value", DataType::Float64, true)])?;
    let schema = record.schema();
    let metadata = schema.metadata();
    let row: usize = parse_metadata(metadata, "row")?;
    let shape = decode_ring_shape(metadata)?;
    if row >= entity_count
        || !ring_rows.insert(row)
        || !ring_page_matches_window(shape, window, record)
    {
        return Err(mismatch(
            "Rolling ring page position or window shape differs".into(),
        ));
    }
    Ok(())
}

fn ring_page_matches_window(
    (head, len, capacity): (usize, usize, usize),
    window: usize,
    record: &RecordBatch,
) -> bool {
    capacity == window && head < capacity && len <= capacity && len == record.num_rows()
}

fn check_field_layout(record: &RecordBatch, fields: &[Field]) -> Result<()> {
    let schema = record.schema();
    if schema.fields().iter().map(AsRef::as_ref).ne(fields)
        || record
            .columns()
            .iter()
            .zip(fields)
            .any(|(column, field)| !field.is_nullable() && column.null_count() != 0)
    {
        return Err(mismatch("Rolling page Arrow field layout differs".into()));
    }
    Ok(())
}

fn decode_checked_page(record: &RecordBatch, entry: &PageEntry) -> Result<PageRef> {
    let page = decode_page_record(entry, record)?;
    let (column, kind, (start, end)) = page_location(&page);
    if column != entry.column
        || record.schema().metadata().get("column") != Some(&column)
        || kind != entry.kind
        || start != entry.logical_range.start
        || end != entry.logical_range.end
    {
        return Err(mismatch(
            "Rolling page descriptor differs from its payload".into(),
        ));
    }
    Ok(page)
}

#[cfg(test)]
mod tests {
    use super::{
        ArrowPayload, DataType, Field, JsonMap, ObjectPayload, OperatorStateSnapshot,
        PartitionIndex, RecordBatch, Schema, StateSegment, decode_lineage,
    };
    use crate::state::table::EntityKey;
    use std::{collections::BTreeMap, sync::Arc};

    #[async_trait::async_trait]
    impl super::RollingPageStore for super::V4Store {
        async fn stage_pages(
            &mut self,
            epoch: u64,
            objects: Vec<super::NewObject>,
        ) -> crate::Result<Vec<super::V4Handle>> {
            Ok(self
                .write_objects(epoch, objects)
                .await?
                .into_iter()
                .map(|object| object.handle)
                .collect())
        }

        async fn commit_pages(&mut self) -> crate::Result<()> {
            Ok(())
        }

        fn record_carried(&mut self, count: usize) {
            Self::record_carried(self, count);
        }
    }

    const FULL_WINDOW: usize = 50_000;

    fn ring_schema(window: usize) -> super::StateTable {
        let mut table = super::StateTable::with_checkpointing(true);
        table.add_keyed_column("transition_count", crate::state::table::ValueKind::UInt64);
        table.add_numeric_rows_column("numeric", window);
        table
    }

    fn populated_full_rings() -> (super::StateTable, [EntityKey; 2]) {
        let mut hot = ring_schema(FULL_WINDOW);
        let keys = [EntityKey::new(b"a".to_vec()), EntityKey::new(b"b".to_vec())];
        hot.begin().unwrap();
        for (key, offset) in keys.iter().zip([0, 50]) {
            let entity = hot.resolve_or_append(key.clone()).unwrap();
            for index in 0..50_003 {
                let value = (index % 13 != 0).then(|| f64::from(index + offset));
                hot.push_numeric_rows(0, entity, value).unwrap();
            }
            hot.set_u64(0, entity, 50_003).unwrap();
        }
        hot.commit().unwrap();
        (hot, keys)
    }

    async fn first_ring_cut(
        store: &mut super::V4Store,
        hot: &mut super::StateTable,
    ) -> (super::V4Manifest, super::RollingPageHandles) {
        let manifest = super::V4Manifest::from_bytes(include_bytes!(
            "../../../../tests/fixtures/checkpoint-v4/manifest-v4.json"
        ))
        .unwrap();
        persist_ring_cut(store, hot, manifest, super::RollingPageHandles::default()).await
    }

    async fn persist_ring_cut(
        store: &mut super::V4Store,
        hot: &mut super::StateTable,
        mut manifest: super::V4Manifest,
        previous: super::RollingPageHandles,
    ) -> (super::V4Manifest, super::RollingPageHandles) {
        use super::{RollingPageSettlement, RollingPagesCapture, V4InflightBudget};

        let epoch = manifest.epoch;
        let metadata = serde_json::from_value(serde_json::json!({
            "operator_id": "rolling",
            "pipeline_fingerprint": manifest.pipeline_fingerprint,
            "epoch": epoch,
            "ended": false,
            "last_input_watermark": 127,
        }))
        .unwrap();
        let progress = manifest.operators["rolling"].progress().clone();
        let settlement = RollingPageSettlement::default();
        let capture = RollingPagesCapture::new(
            hot.freeze(epoch).unwrap(),
            Vec::new(),
            metadata,
            previous,
            settlement.clone(),
            V4InflightBudget::default().reserve(0).unwrap(),
        )
        .unwrap();
        let (operator, published) = capture
            .persist(store, "rolling", epoch, progress, None)
            .await
            .unwrap();
        published.publish();
        manifest.operators.insert("rolling".into(), operator);
        (manifest, settlement.settle(hot, epoch).unwrap())
    }

    #[tokio::test]
    async fn offline_verification_counts_shared_rolling_pack_once() {
        let (mut hot, _) = populated_full_rings();
        let directory = tempfile::tempdir().unwrap();
        let namespace = directory.path().join("manifests");
        let mut store = super::V4Store::new(namespace.join("lineage"));
        let (mut manifest, _) = first_ring_cut(&mut store, &mut hot).await;
        manifest.manifest_fingerprint =
            crate::state::v4::manifest::manifest_fingerprint(&manifest).unwrap();
        store.publish_manifest(&manifest).unwrap();
        let epoch = manifest.epoch;
        let root = &manifest.operators["rolling"].partitions().unwrap()[0].root;
        let index_bytes = store
            .read_typed_object(root, super::ObjectKind::PartitionIndex, epoch)
            .unwrap();
        let index = PartitionIndex::from_bytes(&index_bytes, epoch).unwrap();
        let mut packed = index
            .pages
            .iter()
            .filter(|entry| super::is_packed_page(entry));
        let pack = &packed.next().unwrap().handle;
        assert_eq!(packed.filter(|entry| &entry.handle == pack).count(), 2);

        let report = crate::verify_checkpoint(directory.path()).unwrap();
        assert_eq!(
            report["verification"],
            serde_json::json!({
                "objects": 3,
                "bytes": root.byte_len + index.pages[0].byte_len + pack.byte_len,
                "partition_indexes": 1,
                "pages": 2,
            })
        );
    }

    #[tokio::test]
    async fn native_rolling_full_rings_share_pack_with_bounded_restore() {
        use super::{
            ObjectKind, V4InflightBudget, V4Store, is_packed_page, load_rolling_pages,
            restore_rolling_pages,
        };

        let (mut hot, keys) = populated_full_rings();

        let directory = tempfile::tempdir().unwrap();
        let mut store = V4Store::new(directory.path().join("lineage"));
        let (manifest, _) = first_ring_cut(&mut store, &mut hot).await;
        let epoch = manifest.epoch;
        let root = &manifest.operators["rolling"].partitions().unwrap()[0].root;
        let index_bytes = store
            .read_typed_object(root, ObjectKind::PartitionIndex, epoch)
            .unwrap();
        let index = PartitionIndex::from_bytes(&index_bytes, epoch).unwrap();
        let packed = index
            .pages
            .iter()
            .filter(|entry| is_packed_page(entry))
            .collect::<Vec<_>>();
        assert_eq!(
            packed.len(),
            3,
            "two full rings and the keyed page share a pack"
        );
        let pack = &packed[0].handle;
        assert!(packed.iter().all(|entry| &entry.handle == pack));
        assert!((800_000..900_000).contains(&pack.byte_len));

        let physical_bytes = root.byte_len + index.pages[0].byte_len + pack.byte_len;
        let samples = 2 * FULL_WINDOW as u64;
        let old_limit = 3 * physical_bytes
            + samples * (size_of::<super::RingValue>() + size_of::<u64>()) as u64;
        // Round the contiguous Float64 values and its validity to Arrow's 64-byte buffers.
        let exact_limit = old_limit + 800_000 + 12_544;
        eprintln!(
            "shared pack: {} bytes, old reservation: {old_limit}, revised: {exact_limit}",
            pack.byte_len
        );
        for limit in [old_limit, exact_limit - 1] {
            let before = store.stats().recovery_hashes;
            let budget = V4InflightBudget::new(limit);
            let error = load_rolling_pages(&mut store, &manifest, "rolling", FULL_WINDOW, &budget)
                .unwrap_err();
            assert!(error.to_string().contains("in-flight reservation"));
            assert_eq!(
                store.stats().recovery_hashes - before,
                1,
                "only the root is read before refusing the reservation"
            );
            assert!(
                budget.reserve(limit).is_ok(),
                "a rejected restore releases its reservation"
            );
        }
        let budget = V4InflightBudget::new(exact_limit);
        let before = store.stats().recovery_hashes;
        let restored =
            load_rolling_pages(&mut store, &manifest, "rolling", FULL_WINDOW, &budget).unwrap();
        assert_eq!(
            restored.segments.len(),
            3,
            "root, metadata and one physical pack"
        );
        assert_eq!(store.stats().recovery_hashes - before, 3);
        assert!(budget.reserve(1).is_err());
        let mut cold = ring_schema(FULL_WINDOW);
        let (_, pending) =
            restore_rolling_pages(&mut cold, &restored, "rolling", epoch, &Schema::empty())
                .unwrap();
        assert!(pending.is_empty());
        drop(restored);
        assert!(budget.reserve(exact_limit).is_ok());
        for key in keys {
            let hot_id = hot.resolve_or_append(key.clone()).unwrap();
            let cold_id = cold.resolve_or_append(key).unwrap();
            assert_eq!(
                cold.f64_history(0, cold_id).unwrap(),
                hot.f64_history(0, hot_id).unwrap()
            );
            for value in [Some(-0.0), None, Some(123.25)] {
                for (table, id) in [(&mut hot, hot_id), (&mut cold, cold_id)] {
                    table.begin().unwrap();
                    table.push_numeric_rows(0, id, value).unwrap();
                    table.commit().unwrap();
                }
                assert_eq!(
                    cold.numeric_mean(0, cold_id).unwrap().map(f64::to_bits),
                    hot.numeric_mean(0, hot_id).unwrap().map(f64::to_bits)
                );
            }
        }
    }

    fn rolling_index(store: &super::V4Store, manifest: &super::V4Manifest) -> PartitionIndex {
        let root = &manifest.operators["rolling"].partitions().unwrap()[0].root;
        let bytes = store
            .read_typed_object_owned(root, super::ObjectKind::PartitionIndex, manifest.epoch)
            .unwrap();
        PartitionIndex::from_bytes(&bytes, manifest.epoch).unwrap()
    }

    #[tokio::test]
    async fn parallel_restore_keeps_new_and_carried_rolling_packs_distinct() {
        use super::{
            V4InflightBudget, V4Store, load_rolling_pages_parallel, pack::pack_handles,
            restore_rolling_pages,
        };

        const WINDOW: usize = 4;
        let directory = tempfile::tempdir().unwrap();
        let mut store = V4Store::new(directory.path().join("lineage"));
        let mut hot = ring_schema(WINDOW);
        let keys: Vec<_> = (0..160_u8).map(|i| EntityKey::new(vec![i])).collect();
        hot.begin().unwrap();
        for (key, value) in keys.iter().zip(0_u32..) {
            let id = hot.resolve_or_append(key.clone()).unwrap();
            hot.push_numeric_rows(0, id, Some(f64::from(value)))
                .unwrap();
            hot.set_u64(0, id, 1).unwrap();
        }
        hot.commit().unwrap();
        let (mut manifest, handles) = first_ring_cut(&mut store, &mut hot).await;
        let first = rolling_index(&store, &manifest);
        let packs = pack_handles(&first).unwrap();
        assert_eq!(packs.len(), 2);
        let second = *packs
            .values()
            .find(|handle| handle.object_id == "rolling-pack-v1-1")
            .unwrap();

        // Only the first ring and its keyed page change. The new pack reuses
        // the first pack's object ID, while clean rings still reference both old packs.
        hot.begin().unwrap();
        let id = hot.resolve_or_append(keys[0].clone()).unwrap();
        hot.push_numeric_rows(0, id, Some(42.0)).unwrap();
        hot.set_u64(0, id, 2).unwrap();
        hot.commit().unwrap();
        manifest.epoch += 1;
        let (manifest, _) = persist_ring_cut(&mut store, &mut hot, manifest, handles).await;
        let next = rolling_index(&store, &manifest);
        let live = pack_handles(&next).unwrap();
        assert_eq!(live.len(), 3);
        for (key, handle) in packs {
            assert_eq!(live[&key], handle);
        }
        assert!(live.values().any(|handle| handle.epoch == manifest.epoch));

        let limit = 16 << 20;
        let budget = V4InflightBudget::new(limit);
        let load = || load_rolling_pages_parallel(&store, &manifest, "rolling", WINDOW, &budget, 2);
        let snapshot = load().unwrap();
        let mut cold = ring_schema(WINDOW);
        restore_rolling_pages(
            &mut cold,
            &snapshot,
            "rolling",
            manifest.epoch,
            &Schema::empty(),
        )
        .unwrap();
        drop(snapshot);
        for key in keys {
            let next_mean = |table: &mut super::StateTable| {
                table.begin().unwrap();
                let id = table.resolve_or_append(key.clone()).unwrap();
                table.push_numeric_rows(0, id, Some(3.0)).unwrap();
                table.commit().unwrap();
                table.numeric_mean(0, id).unwrap().map(f64::to_bits)
            };
            assert_eq!(next_mean(&mut cold), next_mean(&mut hot));
        }
        let path = directory.path().join(&second.relative_path);
        let mut bytes = std::fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        std::fs::write(path, bytes).unwrap();
        let error = load().unwrap_err();
        assert!(
            matches!(error, crate::CalcFlowError::CheckpointMismatch { ref message } if message.contains("checksum"))
        );
        assert!(budget.reserve(limit).is_ok());
    }

    fn metadata_index() -> PartitionIndex {
        let mut index = PartitionIndex::from_bytes(
            include_bytes!("../../../../tests/fixtures/checkpoint-v4/partition-0.json"),
            7,
        )
        .unwrap();
        let metadata = &mut index.pages[0];
        metadata.kind = "metadata".into();
        metadata.column = "metadata".into();
        metadata.logical_range.end = 0;
        index
    }

    fn metadata_snapshot(index: &PartitionIndex, bytes: Vec<u8>) -> OperatorStateSnapshot {
        OperatorStateSnapshot {
            inline_metadata: JsonMap::new(),
            segments: BTreeMap::from([(
                index.pages[0].handle.object_id.clone(),
                StateSegment::new(bytes),
            )]),
        }
    }

    #[test]
    fn native_rolling_checkpoint_rejects_oversized_ipc_footer_before_decode() {
        let index = metadata_index();
        let mut bytes = b"ARROW1\0\0".to_vec();
        bytes.extend_from_slice(&32768_u32.to_le_bytes());
        bytes.extend_from_slice(b"ARROW1");
        let snapshot = metadata_snapshot(&index, bytes);
        assert!(matches!(
            decode_lineage(&snapshot, &index, 7, 5),
            Err(crate::CalcFlowError::CheckpointMismatch { message })
                if message.contains("Rolling Arrow footer length")
        ));
    }

    #[test]
    fn native_rolling_checkpoint_rejects_value_log_metadata() {
        let index = metadata_index();
        let fields = vec![
            Field::new("entity_index", DataType::UInt64, false),
            Field::new("entity_key", DataType::Binary, false),
        ];
        let empty = RecordBatch::new_empty(Arc::new(Schema::new(fields.clone())));
        let payload = ObjectPayload::Arrow(ArrowPayload {
            fields,
            columns: empty.columns().to_vec(),
            metadata: [
                ("page_kind", "metadata"),
                ("column", "metadata"),
                ("dictionary_bytes", "0"),
                ("value_log_lengths", "[1]"),
            ]
            .into(),
        });
        let bytes = crate::state::v4::object::payload_bytes(&payload).unwrap();
        let snapshot = metadata_snapshot(&index, bytes);
        assert!(matches!(
            decode_lineage(&snapshot, &index, 7, 5),
            Err(crate::CalcFlowError::CheckpointMismatch { message })
                if message.contains("value log")
        ));
    }
}
