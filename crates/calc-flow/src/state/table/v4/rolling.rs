//! Managed Rolling StateTable page publication and recovery.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
};

use datafusion::arrow::{
    datatypes::{DataType, Field, Schema},
    ipc,
    record_batch::RecordBatch,
};

use super::super::{
    core::{
        KEYED_PAGE_ROWS, KeyGroupId, PageRef, PartitionLineage, Retention, RingValue, StateTable,
        TableFreeze, TableLineage,
    },
    layout7::validate_numeric,
};
use super::{
    MAX_INDEX_BYTES, PageEntry, PageHandles, PartitionIndex, RollingPartition,
    collect_page_objects, decode_page_record, decode_ring_shape, page_id, page_location,
    parse_metadata, partition_index, partition_root_object, persist_page_handles, persist_roots,
    read_record, slot_allocator, snapshot_from_lineage,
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
            native::{V4ObjectStore, metadata_fingerprint},
        },
    },
};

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
            .and_then(|bytes| bytes.checked_mul(3))
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| mismatch("Rolling checkpoint reservation size overflowed".into()))
    }

    pub(crate) async fn persist(
        &self,
        store: &mut impl V4ObjectStore,
        owner: &str,
        epoch: u64,
        progress: BTreeMap<String, OperatorIngressManifestEntry>,
        output_frontier: Option<EventTime>,
    ) -> Result<(OperatorV4, PublishedRollingPages)> {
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
        let state_fingerprint = metadata_fingerprint(&self.metadata)?;
        let previous = Arc::clone(&self.previous.0);
        let owner_for_encoding = owner.to_owned();
        let (lineage, objects, identities) = tokio::task::spawn_blocking(move || {
            collect_page_objects(frozen, &previous, &owner_for_encoding)
        })
        .await
        .map_err(|error| format_error(format!("Rolling page worker failed: {error}")))?;
        let handles =
            persist_page_handles(store, epoch, objects, &identities, &self.previous.0).await?;
        let pending = self.persist_pending(store, owner, epoch).await?;
        let group = KeyGroupId(0);
        let partition = lineage
            .partitions
            .get(&group)
            .ok_or_else(|| mismatch("Rolling checkpoint is missing group 0".into()))?;
        let mut index = partition_index(group, partition, &handles, epoch)?;
        let live_handles = index
            .pages
            .iter()
            .map(|entry| (page_id(entry), entry.handle.clone()))
            .collect::<PageHandles>();
        index.rolling = Some(RollingPartition {
            metadata: self.metadata.clone(),
            pending,
        });
        let root = partition_root_object(group, index, epoch, owner)?;
        let roots = persist_roots(store, epoch, vec![root]).await?;
        store.record_carried(
            live_handles
                .iter()
                .filter(|&(id, handle)| self.previous.0.get(id) == Some(handle))
                .count(),
        );
        let epoch_state = OperatorV4::Table {
            state_fingerprint,
            progress,
            output_frontier,
            partitions: vec![PartitionV4 {
                key_group: 0,
                root: roots[&group].clone(),
            }],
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

    async fn persist_pending(
        &self,
        store: &mut impl V4ObjectStore,
        owner: &str,
        epoch: u64,
    ) -> Result<Vec<V4Handle>> {
        let objects = self.pending.iter().enumerate().map(|(index, record)| {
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
        });
        let encoded = store.write_objects(epoch, objects.collect()).await?;
        Ok(encoded.into_iter().map(|object| object.handle).collect())
    }
}

pub(crate) const ROLLING_PARTITION_SEGMENT: &str = "__cf_rolling_partition";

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
    let rolling = index
        .rolling
        .as_ref()
        .ok_or_else(|| mismatch("Rolling partition representation is absent".into()))?;
    if index.key_group != 0 || metadata_fingerprint(&rolling.metadata)? != *state_fingerprint {
        return Err(mismatch(
            "Rolling partition group or metadata fingerprint differs".into(),
        ));
    }
    validate_cut_metadata(&rolling.metadata, progress, manifest, owner)?;
    validate_page_handles(&index, rolling, owner, epoch)?;
    let segments_receipt = budget.reserve(rolling_restore_bytes(&index, rolling, max_window)?)?;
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

fn read_rolling_root(
    store: &mut V4Store,
    root: &PartitionV4,
    owner: &str,
    epoch: u64,
    budget: &V4InflightBudget,
) -> Result<(V4CaptureReservation, Vec<u8>, PartitionIndex)> {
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
    let root_receipt = budget.reserve(restore_bytes(root.root.byte_len)?)?;
    let bytes = store.read_typed_object(&root.root, ObjectKind::PartitionIndex, epoch)?;
    let index = PartitionIndex::from_bytes(&bytes, epoch)?;
    Ok((root_receipt, bytes, index))
}

fn rolling_restore_bytes(
    index: &PartitionIndex,
    rolling: &RollingPartition,
    max_window: usize,
) -> Result<u64> {
    let pending_bytes = rolling.pending.iter().map(|handle| handle.byte_len);
    let page_bytes = index.pages.iter().map(|entry| entry.byte_len);
    let page_count = index
        .pages
        .iter()
        .filter(|entry| entry.kind == "ring")
        .count();
    let decoded = max_window
        .checked_mul(size_of::<RingValue>() + size_of::<u64>())
        .and_then(|bytes| bytes.checked_mul(page_count))
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(|| mismatch("Rolling restore capacity overflowed".into()))?;
    pending_bytes
        .chain(page_bytes)
        .try_fold(decoded, |total, length| {
            total
                .checked_add(restore_bytes(length)?)
                .ok_or_else(|| mismatch("Rolling restore length overflowed".into()))
        })
}

fn read_rolling_segments(
    store: &mut V4Store,
    index: &PartitionIndex,
    rolling: &RollingPartition,
    epoch: u64,
    segments: &mut BTreeMap<String, StateSegment>,
) -> Result<()> {
    for entry in &index.pages {
        let bytes =
            store.read_typed_object(&entry.handle, ObjectKind::Page, entry.page_id.generation)?;
        segments.insert(entry.handle.object_id.clone(), StateSegment::new(bytes));
    }
    for handle in &rolling.pending {
        let bytes = store.read_typed_object(handle, ObjectKind::Page, epoch)?;
        segments.insert(handle.object_id.clone(), StateSegment::new(bytes));
    }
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
    for (index, handle) in rolling.pending.iter().enumerate() {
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
    let rolling = index
        .rolling
        .as_ref()
        .ok_or_else(|| mismatch("Rolling partition representation is absent".into()))?;
    if index.key_group != 0
        || snapshot.segments.len() != index.pages.len() + rolling.pending.len() + 1
    {
        return Err(mismatch(
            "Rolling page inventory differs from the snapshot".into(),
        ));
    }
    validate_page_handles(&index, rolling, owner, epoch)?;
    let schema = table
        .layout7_schema()
        .ok_or_else(|| mismatch("Rolling page restore requires a prepared numeric table".into()))?;
    let Retention::Rows(window) = schema.retention else {
        return Err(mismatch("Rolling pages require a fixed row window".into()));
    };
    let lineage = decode_lineage(snapshot, &index, epoch, window)?;
    let table_snapshot = snapshot_from_lineage(table, lineage)?;
    validate_numeric(&schema, &table_snapshot)?;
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
    let mut retained_bytes = metadata_page.logical_bytes();
    let mut pages = BTreeMap::from([(0, metadata_page)]);
    let mut keyed_pages = BTreeSet::new();
    let mut ring_rows = BTreeSet::new();
    for entry in remaining {
        let record = read_rolling_record(segment_bytes(snapshot, &entry.handle.object_id)?)?;
        match (entry.kind.as_str(), entry.column.as_str()) {
            ("keyed", "0") => validate_keyed_page(&record, &mut keyed_pages, entity_count)?,
            ("ring", "0") => validate_ring_page(&record, &mut ring_rows, entity_count, window)?,
            _ => {
                return Err(mismatch(
                    "Rolling partition contains an unexpected page".into(),
                ));
            }
        }
        let page = decode_checked_page(&record, entry)?;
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
    let PageRef::Metadata(metadata) = &metadata_page else {
        return Err(mismatch("Rolling partition metadata page is absent".into()));
    };
    if !metadata.value.value_log_lengths.is_empty() {
        return Err(mismatch(
            "Rolling numeric state cannot contain a value log".into(),
        ));
    }
    Ok((metadata_page, entity_count))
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
    let (head, len, capacity) = decode_ring_shape(metadata)?;
    if row >= entity_count
        || !ring_rows.insert(row)
        || capacity != window
        || head >= capacity
        || len > capacity
        || len != record.num_rows()
    {
        return Err(mismatch(
            "Rolling ring page position or window shape differs".into(),
        ));
    }
    Ok(())
}

fn check_field_layout(record: &RecordBatch, fields: &[Field]) -> Result<()> {
    let schema = record.schema();
    if schema
        .fields()
        .iter()
        .map(|field| field.as_ref())
        .ne(fields)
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

fn read_rolling_record(bytes: &[u8]) -> Result<RecordBatch> {
    let trailer_start = bytes
        .len()
        .checked_sub(10)
        .ok_or_else(|| mismatch("Rolling Arrow footer length is absent".into()))?;
    let trailer: [u8; 10] = bytes[trailer_start..]
        .try_into()
        .expect("checked trailer size");
    let footer_len = ipc::reader::read_footer_length(trailer)
        .map_err(|_| mismatch("Rolling Arrow footer length is invalid".into()))?;
    let footer_start = trailer_start
        .checked_sub(footer_len)
        .filter(|start| *start >= 8)
        .ok_or_else(|| mismatch("Rolling Arrow footer length exceeds the page".into()))?;
    if !bytes.starts_with(b"ARROW1") {
        return Err(mismatch("Rolling Arrow file magic differs".into()));
    }
    let footer = ipc::root_as_footer(&bytes[footer_start..trailer_start])
        .map_err(|_| mismatch("Rolling Arrow footer is invalid".into()))?;
    let records = footer
        .recordBatches()
        .filter(|records| records.len() == 1)
        .ok_or_else(|| mismatch("Rolling Arrow page requires one record".into()))?;
    if footer.schema().is_none() {
        return Err(mismatch("Rolling Arrow footer schema is absent".into()));
    }
    for block in footer.dictionaries().into_iter().flatten().chain(records) {
        validate_arrow_block(&bytes[..footer_start], block)?;
    }
    read_record(bytes)
}

fn read_arrow_block_message<'a>(bytes: &'a [u8], block: &ipc::Block) -> Result<ipc::Message<'a>> {
    let offset = usize::try_from(block.offset()).map_err(|_| invalid_arrow_block())?;
    let metadata_len =
        usize::try_from(block.metaDataLength()).map_err(|_| invalid_arrow_block())?;
    let body_len = usize::try_from(block.bodyLength()).map_err(|_| invalid_arrow_block())?;
    let metadata_end = offset
        .checked_add(metadata_len)
        .ok_or_else(invalid_arrow_block)?;
    let body_end = metadata_end
        .checked_add(body_len)
        .ok_or_else(invalid_arrow_block)?;
    if offset < 8 || body_end > bytes.len() {
        return Err(invalid_arrow_block());
    }
    let metadata = &bytes[offset..metadata_end];
    let prefix = if metadata.starts_with(&[255; 4]) {
        8
    } else {
        4
    };
    ipc::root_as_message(metadata.get(prefix..).ok_or_else(invalid_arrow_block)?)
        .map_err(|_| mismatch("Rolling Arrow block metadata is invalid".into()))
}

fn invalid_arrow_block() -> crate::CalcFlowError {
    mismatch("Rolling Arrow block exceeds its page bounds".into())
}

fn validate_arrow_block(bytes: &[u8], block: &ipc::Block) -> Result<()> {
    let message = read_arrow_block_message(bytes, block)?;
    let record = message
        .header_as_record_batch()
        .or_else(|| {
            message
                .header_as_dictionary_batch()
                .and_then(|value| value.data())
        })
        .ok_or_else(|| mismatch("Rolling Arrow block record is absent".into()))?;
    if message.bodyLength() != block.bodyLength() || record.length() < 0 {
        return Err(invalid_arrow_block());
    }
    if record.compression().is_some() {
        return Err(mismatch(
            "Rolling Arrow page compression is unsupported".into(),
        ));
    }
    for buffer in record.buffers().into_iter().flatten() {
        if buffer.offset() < 0
            || buffer.length() < 0
            || buffer
                .offset()
                .checked_add(buffer.length())
                .is_none_or(|end| end > block.bodyLength())
        {
            return Err(invalid_arrow_block());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        ArrowPayload, DataType, Field, JsonMap, ObjectPayload, OperatorStateSnapshot,
        PartitionIndex, RecordBatch, Schema, StateSegment, decode_lineage,
    };
    use std::{
        collections::{BTreeMap, HashMap},
        sync::Arc,
    };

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
            metadata: HashMap::from([
                ("page_kind".into(), "metadata".into()),
                ("column".into(), "metadata".into()),
                ("dictionary_bytes".into(), "0".into()),
                ("value_log_lengths".into(), "[1]".into()),
            ]),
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
