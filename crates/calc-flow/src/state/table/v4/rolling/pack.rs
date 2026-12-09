//! A physical page for dirty numeric Rolling pages from one cut.

use std::{collections::BTreeMap, sync::Arc};

use datafusion::arrow::{
    array::{
        Array, ArrayRef, Float64Array, LargeBinaryArray, LargeBinaryBuilder, LargeListArray,
        LargeListBuilder, UInt32Array, UInt64Array, UInt64Builder,
    },
    datatypes::{DataType, Field, Metadata, Schema},
    record_batch::RecordBatch,
};

use super::{PageEntry, PartitionIndex, check_field_layout, read_rolling_record, segment_bytes};
use crate::{
    OperatorStateSnapshot, Result,
    json::parse_json_value,
    state::{
        table::{pages::PageId, v4::PageIdentities},
        v4::{
            ArrowPayload, NewObject, ObjectKind, ObjectPayload, V4Handle, format_error, mismatch,
        },
    },
};

pub(super) const PACK_ID: &str = "rolling-pack-v1";
pub(super) const MAX_PAGES: usize = 128;
pub(super) const PAGE_METADATA_BYTES: usize = 2048;
const MAX_PACK_BYTES: usize = 1 << 20;

pub(in crate::state::table::v4) fn is_packed_page(page: &PageEntry) -> bool {
    page.handle.object_id == PACK_ID && matches!(page.kind.as_str(), "keyed" | "ring")
}

pub(super) fn segment_key(handle: &V4Handle) -> String {
    if handle.object_id == PACK_ID {
        format!("{PACK_ID}/{}", handle.epoch)
    } else {
        handle.object_id.clone()
    }
}

pub(super) fn pack_handles(index: &PartitionIndex) -> Result<BTreeMap<u64, &V4Handle>> {
    let mut handles = BTreeMap::new();
    for entry in index.pages.iter().filter(|entry| is_packed_page(entry)) {
        let handle = &entry.handle;
        if handles
            .insert(handle.epoch, handle)
            .is_some_and(|old| old != handle)
        {
            return Err(mismatch("conflicting Rolling page pack references".into()));
        }
    }
    Ok(handles)
}

fn fields() -> Vec<Field> {
    vec![
        Field::new("slot", DataType::UInt32, false),
        Field::new("generation", DataType::UInt64, false),
        Field::new("metadata", DataType::LargeBinary, false),
        Field::new(
            "values",
            DataType::LargeList(Arc::new(Field::new("item", DataType::UInt64, true))),
            false,
        ),
    ]
}

fn numeric_page(object: &NewObject) -> Option<&ArrowPayload> {
    match &object.payload {
        ObjectPayload::Arrow(payload)
            if matches!(
                payload.metadata.get("page_kind").map(String::as_str),
                Some("keyed" | "ring")
            ) =>
        {
            Some(payload)
        }
        _ => None,
    }
}

pub(super) fn pack_objects(
    objects: Vec<NewObject>,
    identities: &PageIdentities,
    owner: &str,
    epoch: u64,
) -> Result<(Vec<NewObject>, Vec<PageId>)> {
    let (count, bytes) =
        objects
            .iter()
            .filter_map(numeric_page)
            .fold((0, 4096usize), |(count, bytes), page| {
                let cost = page.columns[0]
                    .get_buffer_memory_size()
                    .saturating_add(PAGE_METADATA_BYTES);
                (count + 1, bytes.saturating_add(cost))
            });
    // Bound the shared allocation and the amount of old data retained by a carried page.
    if !(2..=MAX_PAGES).contains(&count) || bytes > MAX_PACK_BYTES {
        return Ok((objects, Vec::new()));
    }
    let (packed, mut standalone): (Vec<_>, Vec<_>) = objects
        .into_iter()
        .partition(|object| numeric_page(object).is_some());
    let mut ids = Vec::with_capacity(packed.len());
    let mut metadata = LargeBinaryBuilder::new();
    let mut values = LargeListBuilder::new(UInt64Builder::new());
    for object in packed {
        ids.push(identities[&(object.owner, object.object_id)]);
        let ObjectPayload::Arrow(payload) = object.payload else {
            unreachable!("only Arrow pages are packed");
        };
        let ordered: BTreeMap<_, _> = payload.metadata.into_iter().collect();
        metadata.append_value(serde_json::to_vec(&ordered).map_err(|error| {
            format_error(format!("Rolling page metadata encoding failed: {error}"))
        })?);
        append_bits(&mut values, &payload.columns[0]);
    }
    standalone.push(NewObject {
        kind: ObjectKind::Page,
        owner: owner.to_owned(),
        object_id: PACK_ID.into(),
        generation: epoch,
        payload: ObjectPayload::Arrow(ArrowPayload {
            fields: fields(),
            columns: vec![
                Arc::new(UInt32Array::from_iter_values(ids.iter().map(|id| id.slot))),
                Arc::new(UInt64Array::from_iter_values(
                    ids.iter().map(|id| id.generation),
                )),
                Arc::new(metadata.finish()),
                Arc::new(values.finish()),
            ],
            metadata: Metadata::new(),
        }),
    });
    Ok((standalone, ids))
}

fn append_bits(values: &mut LargeListBuilder<UInt64Builder>, column: &ArrayRef) {
    if let Some(ring) = column.as_any().downcast_ref::<Float64Array>() {
        values
            .values()
            .extend(ring.iter().map(|value| value.map(f64::to_bits)));
    } else {
        let keyed = column
            .as_any()
            .downcast_ref::<UInt64Array>()
            .expect("numeric Rolling counter");
        values.values().extend(keyed.iter());
    }
    values.append(true);
}

pub(super) struct PagePack {
    record: RecordBatch,
    rows: BTreeMap<(u32, u64), usize>,
}

impl PagePack {
    pub(super) fn read(snapshot: &OperatorStateSnapshot, handle: &V4Handle) -> Result<Self> {
        let record = read_rolling_record(segment_bytes(snapshot, &segment_key(handle))?)?;
        check_field_layout(&record, &fields())?;
        if !(2..=MAX_PAGES).contains(&record.num_rows()) {
            return Err(mismatch("Rolling pack page count is out of bounds".into()));
        }
        let slots = record
            .column(0)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .expect("validated slot");
        let generations = record
            .column(1)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .expect("validated generation");
        let rows: BTreeMap<_, _> = slots
            .values()
            .iter()
            .copied()
            .zip(generations.values().iter().copied())
            .enumerate()
            .map(|(row, id)| (id, row))
            .collect();
        if rows.len() != record.num_rows() {
            return Err(mismatch("duplicate Rolling page in pack".into()));
        }
        Ok(Self { record, rows })
    }

    pub(super) fn page(&self, entry: &PageEntry) -> Result<RecordBatch> {
        let id = entry.page_id;
        let row = self
            .rows
            .get(&(id.slot, id.generation))
            .copied()
            .ok_or_else(|| mismatch("Rolling page is absent from its pack".into()))?;
        let metadata = self
            .record
            .column(2)
            .as_any()
            .downcast_ref::<LargeBinaryArray>()
            .expect("validated metadata");
        let metadata: BTreeMap<String, String> = serde_json::from_value(parse_json_value(
            metadata.value(row),
            "Rolling packed page metadata",
        )?)
        .map_err(|_| mismatch("invalid Rolling packed page metadata".into()))?;
        let values = self
            .record
            .column(3)
            .as_any()
            .downcast_ref::<LargeListArray>()
            .expect("validated values");
        let values = values.value(row);
        let column: ArrayRef = if entry.kind == "ring" {
            let values = values
                .as_any()
                .downcast_ref::<UInt64Array>()
                .expect("validated packed values");
            // Both primitives use the same eight-byte alignment and layout.
            Arc::new(Float64Array::new(
                values.values().inner().clone().into(),
                values.nulls().cloned(),
            ))
        } else {
            values
        };
        let schema = Schema::new(vec![Field::new(
            "value",
            column.data_type().clone(),
            entry.kind == "ring",
        )])
        .with_metadata(metadata);
        RecordBatch::try_new(Arc::new(schema), vec![column])
            .map_err(|error| mismatch(format!("invalid Rolling packed page: {error}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{JsonMap, StateSegment, state::table::pages::KeyGroupId};

    #[test]
    fn rolling_page_pack_preserves_nulls_bits_and_page_generations() {
        let mut index = PartitionIndex::from_bytes(
            include_bytes!("../../../../../tests/fixtures/checkpoint-v4/partition-0.json"),
            7,
        )
        .unwrap();
        let entry = &mut index.pages[0];
        entry.kind = "ring".into();
        let special = f64::from_bits(0x7ff8_0000_0000_0042);
        let ring = Arc::new(Float64Array::from(vec![Some(-0.0), None, Some(special)]));
        let payload = ObjectPayload::Arrow(ArrowPayload {
            fields: vec![Field::new("value", DataType::Float64, true)],
            columns: vec![ring.clone()],
            metadata: [("page_kind", "ring")].into(),
        });
        let mut identities = PageIdentities::new();
        let objects = (0..=1)
            .map(|slot| {
                let object_id = format!("0/{slot}/1");
                identities.insert(
                    ("rolling".to_owned(), object_id.clone()),
                    PageId {
                        key_group: KeyGroupId(0),
                        slot,
                        generation: 1,
                    },
                );
                NewObject {
                    kind: ObjectKind::Page,
                    owner: "rolling".into(),
                    object_id,
                    generation: 1,
                    payload: payload.clone(),
                }
            })
            .collect();
        let (objects, ids) = pack_objects(objects, &identities, "rolling", 7).unwrap();
        assert_eq!((objects.len(), ids.len()), (1, 2));
        entry.handle.object_id = PACK_ID.into();
        entry.handle.epoch = 7;
        entry.page_id.slot = 1;
        entry.page_id.generation = 1;
        let bytes = crate::state::v4::object::payload_bytes(&objects[0].payload).unwrap();
        let snapshot = OperatorStateSnapshot {
            inline_metadata: JsonMap::new(),
            segments: BTreeMap::from([(segment_key(&entry.handle), StateSegment::new(bytes))]),
        };
        let pack = PagePack::read(&snapshot, &entry.handle).unwrap();
        let recovered = pack.page(entry).unwrap();
        let recovered = recovered
            .column(0)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let packed_values = pack
            .record
            .column(3)
            .as_any()
            .downcast_ref::<LargeListArray>()
            .unwrap()
            .value(pack.rows[&(entry.page_id.slot, entry.page_id.generation)]);
        let packed_values = packed_values
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert!(
            recovered
                .values()
                .inner()
                .ptr_eq(packed_values.values().inner()),
            "the restored ring view must share the pack's backing buffer"
        );
        assert!(
            ring.iter()
                .map(|value| value.map(f64::to_bits))
                .eq(recovered.iter().map(|value| value.map(f64::to_bits)))
        );
        entry.page_id.generation = 2;
        assert!(
            pack.page(entry)
                .unwrap_err()
                .to_string()
                .contains("absent from its pack")
        );
    }
}
