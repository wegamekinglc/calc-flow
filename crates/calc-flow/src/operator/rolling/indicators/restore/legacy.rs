use super::{StateOwner, StreamOperatorContext, empty};
use crate::operator::rolling::{
    DecodedRollingState, ROLLING_STATE_TABLE_LAYOUT_VERSION, RecordBatch, RollingKernelPlan,
    RollingOperator, RollingSnapshotMetadata, RollingStreamState,
    budget::{self, StateCharge},
    state_codec,
};
use crate::{
    CalcFlowError, OperatorStateSnapshot, Result, StreamOperator,
    operator::checkpoint::checkpoint_mismatch,
    state::{ROLLING_PARTITION_SEGMENT, RollingPageHandles, restore_rolling_pages},
};

impl RollingOperator {
    pub(in crate::operator::rolling) fn restore_legacy(
        &mut self,
        snapshot: &OperatorStateSnapshot,
        context: Option<&StreamOperatorContext<'_>>,
    ) -> Result<()> {
        if empty(snapshot) {
            return StreamOperator::reset(self);
        }
        if snapshot.segments.contains_key(ROLLING_PARTITION_SEGMENT) {
            return Err(checkpoint_mismatch(
                "Rolling page recovery requires a managed Table checkpoint",
            ));
        }
        self.restore_legacy_nonempty(snapshot, context)
    }

    pub(crate) fn restore_paged(&mut self, snapshot: &OperatorStateSnapshot) -> Result<()> {
        let metadata = self.paged_restore_metadata(snapshot)?;
        let (handles, mut restored) = self.decode_paged_restore(snapshot, &metadata)?;
        let next_late = crate::operator::late_output::LateOutputSnapshot::restore_sequence(
            self.spec.late_policy,
            metadata.late_output.as_ref(),
        )?;
        let charge = self.legacy_restore_charge(&mut restored)?;
        self.state = StateOwner::new(legacy_state(restored, metadata, next_late, charge), false);
        self.ordered_cycle = None;
        self.paged_checkpoint.handles = handles;
        Ok(())
    }

    fn paged_restore_metadata(
        &self,
        snapshot: &OperatorStateSnapshot,
    ) -> Result<RollingSnapshotMetadata> {
        let metadata = state_codec::parse_snapshot_metadata(snapshot)?;
        state_codec::validate_metadata_header(&metadata, &self.compiled)?;
        if !self.supports_paged_checkpoint()
            || metadata.state_layout_version != ROLLING_STATE_TABLE_LAYOUT_VERSION
            || !metadata.segment_inventory.is_empty()
        {
            return Err(checkpoint_mismatch(
                "Rolling native page layout differs from the plan",
            ));
        }
        Ok(metadata)
    }

    fn decode_paged_restore(
        &self,
        snapshot: &OperatorStateSnapshot,
        metadata: &RollingSnapshotMetadata,
    ) -> Result<(RollingPageHandles, DecodedRollingState)> {
        let owner = metadata
            .operator_id
            .as_deref()
            .ok_or_else(|| checkpoint_mismatch("Rolling pages have no operator identity"))?;
        let plan = &self.compiled.kernel_plan;
        let mut kernel = plan.prepare_paged_restore(metadata.typed_last_identity.clone())?;
        let (handles, pending) = restore_rolling_pages(
            RollingKernelPlan::paged_table_mut(&mut kernel)?,
            snapshot,
            owner,
            metadata.epoch.as_u64(),
            self.input_ports[0].schema().expect("rolling input schema"),
        )?;
        let mut restored = DecodedRollingState {
            typed_kernel_state: Some(Box::new(kernel)),
            deferred_history: true,
            ..DecodedRollingState::default()
        };
        let last = self.validate_paged_pending(&pending, metadata)?;
        restored.ordered.restore_pending(pending, last);
        Ok((handles, restored))
    }

    fn validate_paged_pending(
        &self,
        pending: &[RecordBatch],
        metadata: &RollingSnapshotMetadata,
    ) -> Result<Option<Vec<u8>>> {
        if metadata.ended && !pending.is_empty() {
            return Err(checkpoint_mismatch(
                "ended Rolling checkpoint contains pending pages",
            ));
        }
        let mut last = None;
        for record in pending {
            let Some(order) =
                self.buffered_order_bounds(record, metadata.last_input_watermark, None)?
            else {
                return Err(checkpoint_mismatch(
                    "Rolling pending page violates finality or ordering",
                ));
            };
            let (first, end) = order.bounds;
            if last.as_ref().is_some_and(|previous| previous >= &first) {
                return Err(checkpoint_mismatch(
                    "Rolling pending pages are out of order",
                ));
            }
            last = Some(end);
        }
        Ok(last)
    }

    fn restore_legacy_nonempty(
        &mut self,
        snapshot: &OperatorStateSnapshot,
        context: Option<&StreamOperatorContext<'_>>,
    ) -> Result<()> {
        let metadata = state_codec::parse_snapshot_metadata(snapshot)?;
        state_codec::validate_snapshot_metadata(&metadata, &self.compiled, snapshot)?;
        if self.uses_indicator_envelope() {
            super::identity(&metadata, context)?;
        }
        let next_late = crate::operator::late_output::LateOutputSnapshot::restore_sequence(
            self.spec.late_policy,
            metadata.late_output.as_ref(),
        )?;
        let mut restored = self
            .decode_state(&metadata, snapshot)
            .map_err(|error| self.legacy_restore_error(error))?;
        let charge = self.legacy_restore_charge(&mut restored)?;
        self.state = StateOwner::new(
            legacy_state(restored, metadata, next_late, charge),
            self.indicator_resources.is_some(),
        );
        Ok(())
    }
    fn legacy_restore_error(&self, error: CalcFlowError) -> CalcFlowError {
        if super::super::is_layout(self.compiled.state_layout_version) {
            state_codec::layout_five_restore_error(error, &self.name)
        } else {
            error
        }
    }
    fn legacy_restore_charge(&self, restored: &mut DecodedRollingState) -> Result<StateCharge> {
        if restored.deferred_history {
            self.slab_restore_charge(restored)
        } else {
            self.history_restore_charge(restored)
        }
    }

    fn slab_restore_charge(&self, restored: &DecodedRollingState) -> Result<StateCharge> {
        let charge = self.slab_typed_charge(restored)?;
        let pending = self.pending_restore_charge(restored)?;
        let charge = charge.checked_add(pending, &self.name)?;
        self.check_restore_budget(charge)
    }

    fn slab_typed_charge(&self, restored: &DecodedRollingState) -> Result<StateCharge> {
        RollingKernelPlan::slab_charge(
            restored.typed_kernel_state.as_deref().ok_or_else(|| {
                checkpoint_mismatch("rolling layout-7 restore is missing typed state")
            })?,
            &self.name,
        )?
        .ok_or_else(|| checkpoint_mismatch("rolling layout-7 restore is missing its state table"))
    }

    fn pending_restore_charge(&self, restored: &DecodedRollingState) -> Result<StateCharge> {
        budget::ordered_buffer_charge(restored.ordered.records(), &self.compiled, &self.name)?
            .ok_or_else(|| {
                checkpoint_mismatch("rolling layout-7 pending state has unsupported charge")
            })
    }

    fn history_restore_charge(&self, restored: &mut DecodedRollingState) -> Result<StateCharge> {
        let buffered = budget::buffered_charge(restored.buffer.values(), &self.name)?;
        let (histories, cache) = restored.histories.prepare_charge_cache(&self.name)?;
        let charge = buffered.checked_add(histories, &self.name)?;
        self.check_restore_budget(charge)?;
        restored.histories.install_charge_cache(cache);
        Ok(charge)
    }

    fn check_restore_budget(&self, charge: StateCharge) -> Result<StateCharge> {
        if !self.state_budget.allows(charge.rows, charge.bytes) {
            return Err(checkpoint_mismatch(
                "restored rolling state exceeds the configured state budget",
            ));
        }
        Ok(charge)
    }
}
fn legacy_state(
    restored: DecodedRollingState,
    metadata: RollingSnapshotMetadata,
    next_late: u64,
    charge: StateCharge,
) -> RollingStreamState {
    RollingStreamState {
        buffer: restored.buffer,
        ordered: restored.ordered,
        histories: restored.histories,
        last_input_watermark: metadata.last_input_watermark,
        next_output_sequence: metadata.next_output_sequence,
        next_late_output_sequence: next_late,
        late_output_failed: false,
        ended: metadata.ended,
        metrics: metadata.metrics,
        pipeline_fingerprint: metadata.pipeline_fingerprint,
        operator_id: metadata.operator_id,
        last_checkpoint_epoch: Some(metadata.epoch),
        typed_kernel_state: restored.typed_kernel_state,
        deferred_history: restored.deferred_history,
        charge,
    }
}
