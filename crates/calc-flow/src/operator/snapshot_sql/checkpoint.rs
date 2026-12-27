use std::{
    collections::BTreeMap,
    io::Cursor,
    sync::{Arc, Mutex},
};

use datafusion::{
    arrow::{
        datatypes::SchemaRef,
        ipc::{convert::IpcSchemaEncoder, reader::FileReader, writer::DictionaryTracker},
    },
    execution::memory_pool::MemoryReservation,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};

use super::aligned::{Alignment, AlignmentControl, MAX_PENDING_CUTS, PendingCut, cut_id};
use super::{
    LazySqlMetadata, Relation, SnapshotSqlOperator, add, backing_bytes, check_rows, engine_error,
    ipc, metadata, state_error,
};
use crate::{Batch, DataFusionConfig, JsonMap, OperatorMetadata, OperatorStateSnapshot, Result};
use crate::{BatchMetadata, StateSegment};

const RESTORED_SEGMENT_OVERHEAD: usize = 512;

#[derive(Clone)]
pub(crate) struct PreparedSnapshotCapture {
    pub(crate) snapshot: OperatorStateSnapshot,
}

pub(crate) struct PreparedSnapshotRestore {
    relations: Vec<Option<Arc<Relation>>>,
    capture: PreparedSnapshotCapture,
    alignment: Option<Alignment>,
}

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Identity {
    declaration_sha256: String,
    inputs: BTreeMap<String, String>,
    output: String,
    runtime_config: DataFusionConfig,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RelationDescriptor {
    data_sha256: String,
    metadata_sha256: String,
    rows: usize,
}

impl RelationDescriptor {
    fn validate_digests(&self, data: &StateSegment, metadata: &StateSegment) -> Result<()> {
        if self.data_sha256 != data.sha256() || self.metadata_sha256 != metadata.sha256() {
            return Err(state_error("snapshot_sql segment digest mismatch"));
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Control {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    initialized: Option<bool>,
    state_kind: String,
    state_layout: u32,
    state_accounting: u32,
    datafusion_version: String,
    identity: Identity,
    aliases: Vec<Option<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    alignment: Option<AlignmentControl>,
    relations: Vec<RelationDescriptor>,
}

impl Control {
    fn has_compatible_format(&self, kind: &str, layout: u32) -> bool {
        self.state_kind == kind
            && self.state_layout == layout
            && self.state_accounting == 1
            && self.datafusion_version == datafusion::DATAFUSION_VERSION
    }
}

impl SnapshotSqlOperator {
    fn checkpoint_inline(&self, control: &StateSegment) -> JsonMap {
        if self.single_alias_replacement {
            BTreeMap::from([
                ("state_kind".into(), json!("sql_replacement")),
                ("state_layout".into(), json!(6)),
                ("state_accounting".into(), json!(1)),
                ("control_sha256".into(), json!(control.sha256())),
            ])
        } else {
            inline(control, self.kind())
        }
    }

    fn descriptor_bound(&self) -> Result<usize> {
        let bound = add(
            8192,
            self.query_text()
                .len()
                .checked_mul(16)
                .ok_or_else(|| state_error("query size overflow"))?,
        )?;
        let bound = self.schema_descriptor_bound(bound)?;
        let bound = self.udf_descriptor_bound(bound)?;
        if let Some(alignment) = &self.alignment {
            let slots = scaled_size(
                self.relations.len(),
                alignment.pending.len(),
                "aligned checkpoint slot count overflow",
            )?;
            add(
                bound,
                scaled_size(slots, 256, "aligned checkpoint descriptor size overflow")?,
            )
        } else {
            Ok(bound)
        }
    }

    fn schema_descriptor_bound(&self, mut bound: usize) -> Result<usize> {
        for port in self.input_ports().iter().chain(self.output_ports()) {
            let schema = port
                .schema()
                .ok_or_else(|| state_error("snapshot_sql requires exact schemas"))?;
            bound = add(
                bound,
                scaled_size(
                    add(port.name().len(), ipc::schema_bytes(schema)?)?,
                    32,
                    "schema size overflow",
                )?,
            )?;
        }
        Ok(bound)
    }

    fn udf_descriptor_bound(&self, mut bound: usize) -> Result<usize> {
        for udf in self.udf_references() {
            bound = add(
                bound,
                scaled_size(
                    add(
                        add(udf.provider().len(), udf.name().len())?,
                        udf.version().len(),
                    )?,
                    32,
                    "UDF size overflow",
                )?,
            )?;
        }
        Ok(bound)
    }

    fn identity(&mut self) -> Result<Identity> {
        let configuration = serde_json::to_vec(&self.configuration()).map_err(engine_error)?;
        let inputs = self
            .input_ports()
            .iter()
            .map(|p| {
                Ok((
                    p.name().to_owned(),
                    schema_digest(
                        p.schema()
                            .ok_or_else(|| state_error("missing snapshot input schema"))?,
                    ),
                ))
            })
            .collect::<Result<_>>()?;
        let output = schema_digest(
            self.output_ports()[0]
                .schema()
                .ok_or_else(|| state_error("missing snapshot output schema"))?,
        );
        Ok(Identity {
            declaration_sha256: hex::encode(Sha256::digest(configuration)),
            inputs,
            output,
            runtime_config: self.runtime.runtime()?.compact_runtime_config(),
        })
    }

    /// Every retained disk segment pays at least its length plus the charge in
    /// `paid_segment`. Row counts and decoded Arrow sizes still require restore.
    pub(crate) fn check_recovery_segment_budget<'a>(
        &self,
        segments: impl Iterator<Item = (&'a str, u64)>,
    ) -> Result<()> {
        let Some(budget) = self.budget else {
            return Ok(());
        };
        // Match the opaque adapter's last value per segment ID.
        let mut remaining = budget.max_bytes();
        for length in segments.collect::<BTreeMap<_, _>>().into_values() {
            remaining = remaining
                .checked_sub(length)
                .and_then(|bytes| bytes.checked_sub(RESTORED_SEGMENT_OVERHEAD as u64))
                .ok_or_else(|| state_error("snapshot_sql segments exceed state byte budget"))?;
        }
        Ok(())
    }

    pub(crate) fn reserve_recovery_envelope(
        &mut self,
        snapshot: &OperatorStateSnapshot,
    ) -> Result<MemoryReservation> {
        self.ensure_pool()?;
        let bound = recovery_envelope_bound(snapshot, self.descriptor_bound()?)?;
        self.scratch(bound)
    }

    pub(crate) fn reserve_checkpoint_envelope(
        &mut self,
        node_len: usize,
    ) -> Result<MemoryReservation> {
        self.ensure_pool()?;
        self.scratch(add(self.descriptor_bound()?, node_len)?)
    }

    pub(crate) fn prepare_checkpoint_work(
        &mut self,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<PreparedSnapshotCapture> {
        check()?;
        self.ensure_pool()?;
        if let Some(capture) = &self.capture {
            return Ok(capture.clone());
        }
        let _scratch = self.scratch(self.descriptor_bound()?)?;
        self.encode_checkpoint(check)
    }

    fn encode_checkpoint(
        &mut self,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<PreparedSnapshotCapture> {
        let identity = self.identity()?;
        let (aliases, owners) = if let Some(alignment) = &self.alignment {
            relation_owners(
                alignment
                    .pending
                    .values()
                    .flat_map(|pending| &pending.slots),
            )
        } else {
            relation_owners(&self.relations)
        };
        let (mut segments, relations) = self.encode_relations(&owners, check)?;
        let control = Control {
            initialized: self
                .single_alias_replacement
                .then(|| self.relations[0].is_some()),
            state_kind: self.state_format().0.into(),
            state_layout: self.state_format().1,
            state_accounting: 1,
            datafusion_version: datafusion::DATAFUSION_VERSION.into(),
            identity,
            aliases,
            alignment: self.alignment.as_ref().map(Alignment::control),
            relations,
        };
        let segment = tag_segment(
            paid_json(&control, self.reservation())?,
            self.pool.as_ref().expect("pool"),
            None,
        );
        let inline_metadata = self.checkpoint_inline(&segment);
        segments.insert("control".into(), segment);
        check()?;
        Ok(PreparedSnapshotCapture {
            snapshot: OperatorStateSnapshot {
                inline_metadata,
                segments,
            },
        })
    }

    fn encode_relations(
        &mut self,
        owners: &[Arc<Relation>],
        check: &dyn Fn() -> Result<()>,
    ) -> Result<(BTreeMap<String, StateSegment>, Vec<RelationDescriptor>)> {
        let mut segments = BTreeMap::new();
        let mut relations = Vec::new();
        for (index, relation) in owners.iter().enumerate() {
            check()?;
            let name = self.name().to_owned();
            let scratch = self.runtime.runtime()?.incremental_reservation(&name);
            let data =
                ipc::encode_with_owner(&relation.batch, scratch, Some(self.reservation()), check)?;
            let encoded_metadata = relation.encoded_metadata(check)?;
            relations.push(RelationDescriptor {
                data_sha256: data.segment.sha256().into(),
                metadata_sha256: encoded_metadata.segment.sha256().into(),
                rows: relation.batch.num_rows(),
            });
            segments.insert(
                format!("relation-{index}"),
                tag_segment(
                    data.segment.clone(),
                    self.pool.as_ref().expect("pool"),
                    None,
                ),
            );
            segments.insert(
                format!("metadata-{index}"),
                tag_segment(
                    encoded_metadata.segment.clone(),
                    self.pool.as_ref().expect("pool"),
                    None,
                ),
            );
        }
        Ok((segments, relations))
    }

    pub(crate) fn install_checkpoint_work(&mut self, capture: PreparedSnapshotCapture) {
        self.capture = Some(capture);
    }

    pub(crate) fn prepare_restore(
        &mut self,
        snapshot: &OperatorStateSnapshot,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<PreparedSnapshotRestore> {
        check()?;
        self.ensure_pool()?;
        let control_segment = self.restore_control_segment(snapshot)?;
        let _scratch = self.reserve_restore_control(control_segment)?;
        let control = self.decode_control(snapshot, control_segment)?;
        self.prepare_restored_relations(snapshot, control_segment, &control, check)
    }

    fn restore_control_segment<'a>(
        &self,
        snapshot: &'a OperatorStateSnapshot,
    ) -> Result<&'a StateSegment> {
        if snapshot.segments.len()
            > add(
                1,
                self.max_checkpoint_slots()?
                    .checked_mul(2)
                    .ok_or_else(|| state_error("alias count overflow"))?,
            )?
        {
            return Err(state_error("unknown snapshot_sql segments"));
        }
        snapshot
            .segments
            .get("control")
            .ok_or_else(|| state_error("missing snapshot_sql control segment"))
    }

    fn reserve_restore_control(
        &mut self,
        control_segment: &StateSegment,
    ) -> Result<MemoryReservation> {
        let control_bound = expanded_size_bound(control_segment.bytes(), "control size overflow")?;
        self.scratch(add(control_bound, self.descriptor_bound()?)?)
    }

    fn decode_control(
        &mut self,
        snapshot: &OperatorStateSnapshot,
        control_segment: &StateSegment,
    ) -> Result<Control> {
        let value = crate::json::parse_json_value(control_segment.bytes(), "snapshot_sql control")?;
        let control: Control = serde_json::from_value(value).map_err(engine_error)?;
        self.validate_control(snapshot, &control)?;
        Ok(control)
    }

    fn prepare_restored_relations(
        &mut self,
        snapshot: &OperatorStateSnapshot,
        control_segment: &StateSegment,
        control: &Control,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<PreparedSnapshotRestore> {
        let mut paid = OperatorStateSnapshot {
            inline_metadata: snapshot.inline_metadata.clone(),
            segments: BTreeMap::new(),
        };
        let owners =
            self.restore_relation_segments(snapshot, control, &mut paid.segments, check)?;
        let relations = control
            .aliases
            .iter()
            .map(|i| i.map(|i| owners[i].clone()))
            .collect::<Vec<_>>();
        self.validate_restored_relations(&relations)?;
        let alignment = control
            .alignment
            .as_ref()
            .map(|progress| self.restore_alignment(progress, &relations))
            .transpose()?;
        let relations = if alignment.is_some() {
            vec![None; self.relations.len()]
        } else {
            relations
        };
        paid.segments.insert(
            "control".into(),
            paid_segment(
                control_segment,
                self.reservation(),
                self.pool.as_ref().expect("pool"),
            )?,
        );
        check()?;
        Ok(PreparedSnapshotRestore {
            relations,
            capture: PreparedSnapshotCapture { snapshot: paid },
            alignment,
        })
    }

    fn restore_relation_segments(
        &mut self,
        snapshot: &OperatorStateSnapshot,
        control: &Control,
        paid: &mut BTreeMap<String, StateSegment>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Vec<Arc<Relation>>> {
        let mut owners = Vec::new();
        for (index, descriptor) in control.relations.iter().enumerate() {
            check()?;
            let data_name = format!("relation-{index}");
            let metadata_name = format!("metadata-{index}");
            let data = &snapshot.segments[&data_name];
            let metadata = &snapshot.segments[&metadata_name];
            descriptor.validate_digests(data, metadata)?;
            let owned_data =
                paid_segment(data, self.reservation(), self.pool.as_ref().expect("pool"))?;
            let relation = self.restore_relation_payload(data, metadata, descriptor, check)?;
            // The retained control digest describes these validated bytes,
            // which may differ from the re-encoded runtime metadata.
            let owned_metadata = paid_segment(
                metadata,
                self.reservation(),
                self.pool.as_ref().expect("pool"),
            )?;
            owners.push(relation);
            paid.insert(data_name, owned_data);
            paid.insert(metadata_name, owned_metadata);
        }
        Ok(owners)
    }

    fn restore_relation_payload(
        &mut self,
        data: &StateSegment,
        metadata: &StateSegment,
        descriptor: &RelationDescriptor,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Arc<Relation>> {
        let name = self.name().to_owned();
        let metadata_scratch = self.runtime.runtime()?.incremental_reservation(&name);
        let (batch_metadata, _decoded_metadata) =
            metadata::decode_with(metadata, &name, metadata_scratch)?;
        let metadata_reservation =
            metadata::reserve_with(&batch_metadata, &name, self.reservation())?;
        let owned_metadata = metadata::encode(&batch_metadata, metadata_reservation, check)?;
        let relation = self.decode_relation(data, batch_metadata, owned_metadata, check)?;
        if relation.batch.num_rows() != descriptor.rows {
            return Err(state_error("snapshot_sql row count mismatch"));
        }
        Ok(relation)
    }

    fn validate_restored_relations(&self, relations: &[Option<Arc<Relation>>]) -> Result<()> {
        for (port, relation) in self.input_ports().iter().cycle().zip(relations) {
            if let Some(r) = relation {
                port.validate(&r.batch, "snapshot_sql restore")?;
                self.check_latest_input(&r.batch, self.latest_input_budget)?;
            }
        }
        check_rows(relations, self.budget)
    }

    fn validate_control(
        &mut self,
        snapshot: &OperatorStateSnapshot,
        control: &Control,
    ) -> Result<()> {
        self.validate_control_identity(snapshot, control)?;
        self.validate_relation_references(control)?;
        validate_segment_inventory(snapshot, control)
    }

    fn validate_control_identity(
        &mut self,
        snapshot: &OperatorStateSnapshot,
        control: &Control,
    ) -> Result<()> {
        if (!self.single_alias_replacement && control.initialized.is_some())
            || !control.has_compatible_format(self.state_format().0, self.state_format().1)
            || (self.single_alias_replacement
                && control.initialized != control.aliases.first().map(Option::is_some))
            || control.identity != self.identity()?
            || !self.valid_checkpoint_shape(control)?
            || snapshot.inline_metadata != self.checkpoint_inline(&snapshot.segments["control"])
        {
            return Err(state_error(
                "snapshot_sql identity/layout/accounting mismatch",
            ));
        }
        Ok(())
    }

    fn max_checkpoint_slots(&self) -> Result<usize> {
        let versions = if self.is_aligned() {
            MAX_PENDING_CUTS
        } else {
            1
        };
        self.relations
            .len()
            .checked_mul(versions)
            .ok_or_else(|| state_error("snapshot_sql checkpoint slot count overflow"))
    }

    fn valid_checkpoint_shape(&self, control: &Control) -> Result<bool> {
        let width = self.relations.len();
        match (&self.alignment, &control.alignment) {
            (None, None) => Ok(control.aliases.len() == width),
            (Some(_), Some(alignment)) => Ok(alignment.latest.len() == width
                && alignment.cuts.len() <= MAX_PENDING_CUTS
                && width.checked_mul(alignment.cuts.len()) == Some(control.aliases.len())
                && control.aliases.len() <= self.max_checkpoint_slots()?
                && alignment.cuts.windows(2).all(|pair| pair[0] < pair[1])
                && alignment
                    .cuts
                    .first()
                    .is_none_or(|first| alignment.emitted.is_none_or(|emitted| emitted < *first))),
            _ => Ok(false),
        }
    }

    fn restore_alignment(
        &self,
        progress: &AlignmentControl,
        relations: &[Option<Arc<Relation>>],
    ) -> Result<Alignment> {
        let mut pending = BTreeMap::new();
        let mut latest = vec![progress.emitted; self.relations.len()];
        for (&cut, slots) in progress
            .cuts
            .iter()
            .zip(relations.chunks_exact(self.relations.len()))
        {
            if slots.iter().all(Option::is_none) || slots.iter().all(Option::is_some) {
                return Err(state_error("invalid aligned_snapshot_sql pending cut"));
            }
            for (index, relation) in slots.iter().enumerate() {
                if let Some(relation) = relation {
                    if cut_id(&relation.batch)? != cut {
                        return Err(state_error("aligned_snapshot_sql relation cut_id mismatch"));
                    }
                    latest[index] = Some(cut);
                } else if progress.latest[index].is_some_and(|seen| seen >= cut) {
                    return Err(state_error(
                        "aligned_snapshot_sql checkpoint skips a pending cut",
                    ));
                }
            }
            let reservation = PendingCut::reserve(self, slots.len())?;
            pending.insert(cut, PendingCut::new(slots.to_vec(), reservation));
        }
        if latest != progress.latest {
            return Err(state_error(
                "aligned_snapshot_sql checkpoint input progress mismatch",
            ));
        }
        Ok(Alignment {
            latest,
            emitted: progress.emitted,
            pending,
        })
    }

    fn validate_relation_references(&self, control: &Control) -> Result<()> {
        let mut reached = std::collections::BTreeSet::new();
        let mut rows = 0usize;
        for i in control.aliases.iter().flatten() {
            let descriptor = control
                .relations
                .get(*i)
                .ok_or_else(|| state_error("invalid snapshot_sql relation reference"))?;
            reached.insert(*i);
            rows = add(rows, descriptor.rows)?;
        }
        if reached.len() != control.relations.len()
            || self.budget.is_some_and(|b| rows as u64 > b.max_rows())
        {
            return Err(state_error(
                "snapshot_sql restore exceeds max_rows or has unreachable relations",
            ));
        }
        Ok(())
    }

    fn decode_relation(
        &mut self,
        segment: &StateSegment,
        metadata: BatchMetadata,
        owned_metadata: Arc<metadata::SqlMetadata>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Arc<Relation>> {
        // Our encoder emits uncompressed IPC. Reject compression before decode,
        // so encoded size provides a conservative allocation reservation.
        let bound = expanded_size_bound(segment.bytes(), "IPC size overflow")?;
        let _scratch = self.scratch(bound)?;
        validate_ipc(segment.bytes())?;
        let batch = decode_relation_batch(segment, metadata, check)?;
        if backing_bytes(&batch)? > bound {
            return Err(state_error(
                "snapshot_sql decoded backing exceeds prepaid bound",
            ));
        }
        self.restore_relation(batch, owned_metadata, check)
    }

    fn restore_relation(
        &self,
        batch: Batch,
        metadata: Arc<metadata::SqlMetadata>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Arc<Relation>> {
        let backing = self.reservation();
        backing
            .try_grow(backing_bytes(&batch)?)
            .map_err(engine_error)?;
        check()?;
        Ok(Arc::new(Relation {
            batch,
            metadata: Mutex::new(LazySqlMetadata::Encoded(metadata)),
            backing: Arc::new(backing),
        }))
    }

    pub(crate) fn install_restore(&mut self, prepared: PreparedSnapshotRestore) {
        self.relations = prepared.relations;
        self.alignment = prepared.alignment;
        self.capture = Some(prepared.capture);
    }
}

fn scaled_size(size: usize, factor: usize, message: &str) -> Result<usize> {
    size.checked_mul(factor).ok_or_else(|| state_error(message))
}

fn expanded_size_bound(bytes: &[u8], message: &str) -> Result<usize> {
    add(8192, scaled_size(bytes.len(), 64, message)?)
}

fn recovery_envelope_bound(snapshot: &OperatorStateSnapshot, mut bound: usize) -> Result<usize> {
    for name in snapshot.segments.keys() {
        bound = add(bound, add(name.len(), 512)?)?;
    }
    add(
        bound,
        crate::json::owned_json_bytes(&snapshot.inline_metadata)
            .ok_or_else(|| state_error("inline metadata size overflow"))?,
    )
}

fn relation_owners<'a>(
    relations: impl IntoIterator<Item = &'a Option<Arc<Relation>>>,
) -> (Vec<Option<usize>>, Vec<Arc<Relation>>) {
    let mut owners = Vec::<Arc<Relation>>::new();
    let mut indexes = BTreeMap::new();
    let aliases = relations
        .into_iter()
        .map(|relation| {
            relation.as_ref().map(|relation| {
                *indexes.entry(Arc::as_ptr(relation)).or_insert_with(|| {
                    let index = owners.len();
                    owners.push(relation.clone());
                    index
                })
            })
        })
        .collect();
    (aliases, owners)
}

fn validate_segment_inventory(snapshot: &OperatorStateSnapshot, control: &Control) -> Result<()> {
    let mut inventory = std::collections::BTreeSet::from(["control".to_owned()]);
    for i in 0..control.relations.len() {
        inventory.insert(format!("relation-{i}"));
        inventory.insert(format!("metadata-{i}"));
    }
    if !snapshot.segments.keys().eq(inventory.iter()) {
        return Err(state_error("snapshot_sql segment inventory mismatch"));
    }
    Ok(())
}

fn decode_relation_batch(
    segment: &StateSegment,
    metadata: BatchMetadata,
    check: &dyn Fn() -> Result<()>,
) -> Result<Batch> {
    let reader = FileReader::try_new(Cursor::new(segment.bytes()), None).map_err(engine_error)?;
    let mut records = Vec::new();
    for record in reader {
        check()?;
        records.push(record.map_err(engine_error)?);
    }
    Batch::table(records, metadata)
}

fn schema_digest(schema: &SchemaRef) -> String {
    let mut tracker = DictionaryTracker::new(false);
    let bytes = IpcSchemaEncoder::new()
        .with_dictionary_tracker(&mut tracker)
        .schema_to_fb(schema);
    hex::encode(Sha256::digest(bytes.finished_data()))
}

fn inline(control: &StateSegment, kind: &str) -> JsonMap {
    BTreeMap::from([
        (format!("{kind}_layout"), json!(1)),
        (format!("{kind}_accounting"), json!(1)),
        ("control_sha256".into(), json!(control.sha256())),
    ])
}

struct SnapshotSegmentOwner {
    pool: Arc<crate::state_memory_pool::OwnedStatePool>,
    _previous: Option<Arc<dyn std::any::Any + Send + Sync>>,
    _reservation: Option<MemoryReservation>,
}

fn tag_segment(
    segment: StateSegment,
    pool: &Arc<crate::state_memory_pool::OwnedStatePool>,
    reservation: Option<MemoryReservation>,
) -> StateSegment {
    segment.map_owner(|previous| {
        Arc::new(SnapshotSegmentOwner {
            pool: pool.clone(),
            _previous: previous,
            _reservation: reservation,
        })
    })
}

fn paid_segment(
    segment: &StateSegment,
    reservation: MemoryReservation,
    pool: &Arc<crate::state_memory_pool::OwnedStatePool>,
) -> Result<StateSegment> {
    if segment
        .accounting_owner::<SnapshotSegmentOwner>()
        .is_some_and(|owner| Arc::ptr_eq(&owner.pool, pool))
    {
        return Ok(segment.clone());
    }
    reservation
        .try_grow(add(
            segment.bytes_arc().capacity(),
            RESTORED_SEGMENT_OVERHEAD,
        )?)
        .map_err(engine_error)?;
    Ok(tag_segment(segment.clone(), pool, Some(reservation)))
}

struct Count(usize);
impl std::io::Write for Count {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 = self
            .0
            .checked_add(bytes.len())
            .ok_or_else(|| std::io::Error::other("JSON size overflow"))?;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
fn paid_json(value: &impl Serialize, reservation: MemoryReservation) -> Result<StateSegment> {
    let mut count = Count(0);
    serde_json::to_writer(&mut count, value).map_err(engine_error)?;
    reservation
        .try_grow(add(
            count
                .0
                .checked_mul(2)
                .ok_or_else(|| state_error("JSON size overflow"))?,
            512,
        )?)
        .map_err(engine_error)?;
    let mut bytes = Vec::with_capacity(count.0);
    serde_json::to_writer(&mut bytes, value).map_err(engine_error)?;
    if bytes.capacity() > reservation.size() {
        return Err(state_error("control exceeded prepaid bound"));
    }
    Ok(StateSegment::new(bytes).with_owner(Arc::new(reservation)))
}

fn validate_ipc(bytes: &[u8]) -> Result<()> {
    let footer = ipc_footer(bytes)?;
    for blocks in [footer.dictionaries(), footer.recordBatches()]
        .into_iter()
        .flatten()
    {
        for block in blocks {
            validate_ipc_block(bytes, block)?;
        }
    }
    Ok(())
}

fn ipc_footer(bytes: &[u8]) -> Result<datafusion::arrow::ipc::Footer<'_>> {
    if bytes.len() < 10 || !bytes.starts_with(b"ARROW1") || !bytes.ends_with(b"ARROW1") {
        return Err(state_error("invalid snapshot_sql IPC magic"));
    }
    let footer_len = u32::from_le_bytes(
        bytes[bytes.len() - 10..bytes.len() - 6]
            .try_into()
            .expect("four bytes"),
    ) as usize;
    let footer_start = bytes
        .len()
        .checked_sub(10)
        .and_then(|n| n.checked_sub(footer_len))
        .ok_or_else(|| state_error("invalid IPC footer length"))?;
    datafusion::arrow::ipc::root_as_footer(&bytes[footer_start..bytes.len() - 10])
        .map_err(engine_error)
}

fn ipc_block_metadata<'a>(
    bytes: &'a [u8],
    block: &datafusion::arrow::ipc::Block,
) -> Result<&'a [u8]> {
    let start = usize::try_from(block.offset()).map_err(engine_error)?;
    let len = usize::try_from(block.metaDataLength()).map_err(engine_error)?;
    bytes
        .get(start..add(start, len)?)
        .ok_or_else(|| state_error("invalid IPC block"))
}

fn ipc_block_message<'a>(
    bytes: &'a [u8],
    block: &datafusion::arrow::ipc::Block,
) -> Result<datafusion::arrow::ipc::Message<'a>> {
    let block_bytes = ipc_block_metadata(bytes, block)?;
    let prefix = if block_bytes.starts_with(&[255; 4]) {
        8
    } else {
        4
    };
    datafusion::arrow::ipc::root_as_message(
        block_bytes
            .get(prefix..)
            .ok_or_else(|| state_error("invalid IPC message"))?,
    )
    .map_err(engine_error)
}

fn validate_ipc_block(bytes: &[u8], block: &datafusion::arrow::ipc::Block) -> Result<()> {
    let message = ipc_block_message(bytes, block)?;
    let record = message
        .header_as_record_batch()
        .or_else(|| message.header_as_dictionary_batch().and_then(|d| d.data()));
    if record.is_some_and(|r| r.compression().is_some()) {
        return Err(state_error("compressed snapshot_sql IPC is unsupported"));
    }
    Ok(())
}
