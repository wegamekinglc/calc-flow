//! Bounded alignment of complete relations from direct replayable inputs.

use std::{collections::BTreeMap, sync::Arc};

use datafusion::execution::memory_pool::MemoryReservation;
use serde::{Deserialize, Serialize};

use super::{Relation, SnapshotSqlOperator, add, engine_error, state_error};
use crate::{
    Batch, BatchMetadata, CalcFlowError, IngressState, OperatorMetadata, Port, Result,
    StreamCollector, StreamOperatorContext,
};

pub(super) const MAX_PENDING_CUTS: usize = 64;

#[derive(Default)]
pub(super) struct Alignment {
    pub(super) latest: Vec<Option<u64>>,
    pub(super) emitted: Option<u64>,
    pub(super) pending: BTreeMap<u64, PendingCut>,
}

pub(super) struct PendingCut {
    pub(super) slots: Vec<Option<Arc<Relation>>>,
    _reservation: MemoryReservation,
}

impl PendingCut {
    pub(super) fn reserve(
        operator: &SnapshotSqlOperator,
        width: usize,
    ) -> Result<MemoryReservation> {
        let bytes = width
            .checked_mul(size_of::<Option<Arc<Relation>>>())
            .ok_or_else(|| state_error("aligned_snapshot_sql slot size overflow"))?;
        let reservation = operator.reservation();
        reservation
            .try_grow(add(bytes, 128)?)
            .map_err(engine_error)?;
        Ok(reservation)
    }

    pub(super) fn new(slots: Vec<Option<Arc<Relation>>>, reservation: MemoryReservation) -> Self {
        Self {
            slots,
            _reservation: reservation,
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct AlignmentControl {
    pub(super) latest: Vec<Option<u64>>,
    pub(super) emitted: Option<u64>,
    pub(super) cuts: Vec<u64>,
}

impl Alignment {
    pub(super) fn new(inputs: usize) -> Self {
        Self {
            latest: vec![None; inputs],
            ..Self::default()
        }
    }

    pub(super) fn control(&self) -> AlignmentControl {
        AlignmentControl {
            latest: self.latest.clone(),
            emitted: self.emitted,
            cuts: self.pending.keys().copied().collect(),
        }
    }

    fn validate_candidate(
        &self,
        cut: u64,
        index: usize,
        ports: &[Port],
        context: &StreamOperatorContext<'_>,
    ) -> Result<()> {
        if self.latest[index].is_some_and(|latest| cut <= latest) {
            return Err(state_error(&format!(
                "aligned_snapshot_sql ingress {:?} repeated or regressed to cut_id {cut}",
                ports[index].name(),
            )));
        }
        if let Some((missing, _)) = self
            .pending
            .range(..cut)
            .find(|(_, slots)| slots.slots[index].is_none())
        {
            return Err(missing_cut(ports[index].name(), *missing));
        }
        let slots = self.pending.get(&cut);
        for (other, port) in ports.iter().enumerate() {
            if other != index
                && slots.is_none_or(|slots| slots.slots[other].is_none())
                && (self.latest[other].is_some_and(|latest| latest > cut)
                    || context
                        .ingress_progress()
                        .get(port.name())
                        .is_some_and(|progress| progress.state() == IngressState::Ended))
            {
                return Err(missing_cut(port.name(), cut));
            }
        }
        if slots.is_none() && self.pending.len() == MAX_PENDING_CUTS {
            return Err(state_error("aligned_snapshot_sql exceeds 64 pending cuts"));
        }
        Ok(())
    }
}

impl SnapshotSqlOperator {
    fn check_aligned_candidate(
        &self,
        cut: u64,
        index: usize,
        batch: &Batch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<(usize, Vec<Option<Arc<Relation>>>)> {
        let alignment = self.alignment.as_ref().expect("aligned mode");
        alignment.validate_candidate(cut, index, self.input_ports(), context)?;
        let rows = alignment
            .pending
            .values()
            .flat_map(|pending| &pending.slots)
            .flatten()
            .try_fold(batch.num_rows(), |rows, relation| {
                add(rows, relation.batch.num_rows())
            })?;
        if self
            .budget
            .is_some_and(|budget| rows as u64 > budget.max_rows())
        {
            return Err(state_error(
                "aligned_snapshot_sql pending relations exceed max_rows",
            ));
        }
        let slots = alignment.pending.get(&cut).map_or_else(
            || vec![None; alignment.latest.len()],
            |pending| pending.slots.clone(),
        );
        Ok((alignment.latest.len(), slots))
    }

    async fn emit_aligned_cut(
        &mut self,
        cut: u64,
        slots: &[Option<Arc<Relation>>],
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        let produced = self.query_relations(slots, context).await?;
        let metadata = BatchMetadata::new(
            self.name(),
            cut,
            BTreeMap::from([("cut_id".into(), serde_json::json!(cut))]),
        )?;
        context.check_cancelled()?;
        output
            .emit("output", produced.with_metadata(metadata))
            .await
    }

    fn stage_aligned_cut(
        &self,
        cut: u64,
        index: usize,
        batch: Batch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<(Vec<Option<Arc<Relation>>>, MemoryReservation)> {
        let (width, mut slots) = self.check_aligned_candidate(cut, index, &batch, context)?;
        let reservation = PendingCut::reserve(self, width)?;
        let schema_bytes = self.schema_bytes_for_input(index, &batch)?;
        slots[index] = Some(self.relation(batch, schema_bytes, &|| context.check_cancelled())?);
        Ok((slots, reservation))
    }

    pub(super) async fn process_aligned(
        &mut self,
        index: usize,
        batch: Batch,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        let cut = cut_id(&batch)?;
        let (slots, reservation) = self.stage_aligned_cut(cut, index, batch, context)?;
        let complete = slots.iter().all(Option::is_some);
        if complete {
            self.emit_aligned_cut(cut, &slots, context, output).await?;
        }
        self.commit_aligned_cut(cut, index, complete, slots, reservation);
        Ok(())
    }

    fn commit_aligned_cut(
        &mut self,
        cut: u64,
        index: usize,
        complete: bool,
        slots: Vec<Option<Arc<Relation>>>,
        reservation: MemoryReservation,
    ) {
        let alignment = self.alignment.as_mut().expect("aligned mode");
        alignment.latest[index] = Some(cut);
        if complete {
            alignment.pending.remove(&cut);
            alignment.emitted = Some(cut);
        } else {
            alignment
                .pending
                .insert(cut, PendingCut::new(slots, reservation));
        }
        self.capture = None;
    }

    pub(super) fn check_ended_ingress(
        &self,
        ingress: &str,
        context: &StreamOperatorContext<'_>,
    ) -> Result<()> {
        let Some(alignment) = &self.alignment else {
            return Ok(());
        };
        if context
            .ingress_progress()
            .get(ingress)
            .is_some_and(|progress| progress.state() == IngressState::Ended)
        {
            let index = self
                .input_ports()
                .iter()
                .position(|port| port.name() == ingress)
                .ok_or_else(|| state_error("unknown aligned_snapshot_sql ingress"))?;
            if let Some((cut, _)) = alignment
                .pending
                .iter()
                .find(|(_, slots)| slots.slots[index].is_none())
            {
                return Err(missing_cut(ingress, *cut));
            }
        }
        Ok(())
    }
}

pub(super) fn cut_id(batch: &Batch) -> Result<u64> {
    batch
        .metadata()
        .attributes()
        .get("cut_id")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| state_error("aligned_snapshot_sql requires a u64 Batch metadata cut_id"))
}

fn missing_cut(ingress: &str, cut: u64) -> CalcFlowError {
    state_error(&format!(
        "aligned_snapshot_sql ingress {ingress:?} missed cut_id {cut}"
    ))
}
