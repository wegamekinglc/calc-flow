//! Rolling checkpoint capture for retained state and pending rows.

use super::{
    BTreeMap, Epoch, RecordBatch, RollingKernelPlan, RollingOperator, RollingSnapshotMetadata,
    SegmentDescriptor, StateInventory, Value, budget, checkpoint_mismatch, format_error,
    internal_error,
};
use crate::{
    JsonMap, OperatorStateSnapshot, Result, StateSegment, StreamJobContext,
    state::{
        RollingPageHandles, RollingPageSettlement, RollingPagesCapture, StateTable,
        v4::V4CaptureReservation,
    },
};

type Segments = BTreeMap<String, StateSegment>;

#[derive(Default)]
pub(super) struct PagedCheckpointState {
    pub(super) handles: RollingPageHandles,
    pending: Option<(Epoch, RollingPageSettlement)>,
}

impl RollingOperator {
    pub(crate) fn supports_paged_checkpoint(&self) -> bool {
        self.supports_sync()
            && self
                .compiled
                .kernel_plan
                .supports_paged_means(self.input_ports[0].schema().expect("rolling input schema"))
    }

    pub(crate) fn paged_checkpoint_window(&self) -> Option<usize> {
        self.supports_paged_checkpoint()
            .then(|| self.compiled.kernel_plan.paged_max_window())
    }

    pub(crate) fn paged_restore_target(&self) -> Result<Option<(usize, Self)>> {
        let Some(window) = self.paged_checkpoint_window() else {
            return Ok(None);
        };
        let mut target = Self::from_compiled(
            &self.name,
            self.input_ports[0]
                .schema()
                .expect("rolling input schema")
                .clone(),
            self.spec.clone(),
            self.compiled.clone(),
            false,
        )?;
        target.set_state_budget(self.state_budget)?;
        Ok(Some((window, target)))
    }

    pub(crate) fn capture_native_pages(
        &mut self,
        epoch: Epoch,
        owner: &str,
        job: &StreamJobContext,
    ) -> Result<Option<RollingPagesCapture>> {
        if !self.supports_paged_checkpoint() {
            return Ok(None);
        }
        self.admit_paged_cut(owner, job.fingerprint())?;
        self.settle_previous_paged_cut(epoch)?;
        self.validate_legacy_epoch(epoch)?;
        let early_reservation = self.reserve_paged_metadata_and_pending(owner, job)?;
        let metadata = self
            .legacy_snapshot(epoch, Vec::new(), BTreeMap::new())?
            .inline_metadata;
        let pending = self.capture_pending_pages(owner)?;
        self.freeze_paged_cut(epoch, pending, metadata, early_reservation)
            .map(Some)
    }

    fn freeze_paged_cut(
        &mut self,
        epoch: Epoch,
        pending: Vec<RecordBatch>,
        metadata: JsonMap,
        early_reservation: V4CaptureReservation,
    ) -> Result<RollingPagesCapture> {
        let frozen = self.paged_table()?.freeze(epoch.as_u64())?;
        let settlement = RollingPageSettlement::default();
        let capture = RollingPagesCapture::new(
            frozen,
            pending,
            metadata,
            self.paged_checkpoint.handles.clone(),
            settlement.clone(),
            early_reservation,
        );
        match capture {
            Ok(capture) => {
                self.paged_checkpoint.pending = Some((epoch, settlement));
                Ok(capture)
            }
            Err(error) => {
                self.paged_table()?.abort_freeze(epoch.as_u64())?;
                Err(error)
            }
        }
    }

    fn settle_previous_paged_cut(&mut self, epoch: Epoch) -> Result<()> {
        let Some((previous, settlement)) = self.paged_checkpoint.pending.take() else {
            return Ok(());
        };
        if previous >= epoch {
            return Err(checkpoint_mismatch(
                "Rolling checkpoint epoch did not advance",
            ));
        }
        self.paged_checkpoint.handles =
            settlement.settle(self.paged_table()?, previous.as_u64())?;
        self.state.owned_mut()?.last_checkpoint_epoch = Some(previous);
        Ok(())
    }

    fn capture_pending_pages(&self, owner: &str) -> Result<Vec<RecordBatch>> {
        let mut pending = self.state.ordered.records().cloned().collect::<Vec<_>>();
        if !self.state.buffer.is_empty() {
            let rows = self.state.buffer.values().cloned().collect::<Vec<_>>();
            pending.push(self.slab_input_record(&rows, owner)?);
        }
        Ok(pending)
    }

    fn reserve_paged_metadata_and_pending(
        &self,
        owner: &str,
        job: &StreamJobContext,
    ) -> Result<V4CaptureReservation> {
        let identity_bytes = self
            .state
            .typed_kernel_state
            .as_deref()
            .map_or(0, RollingKernelPlan::slab_last_identity_bytes);
        let identifier_bytes = owner.len().checked_add(job.fingerprint().len());
        let control = identifier_bytes
            .and_then(|bytes| bytes.checked_mul(6))
            .and_then(|bytes| bytes.checked_add(identity_bytes.checked_mul(4)?))
            .and_then(|bytes| bytes.checked_add(4096))
            .and_then(|bytes| u64::try_from(bytes).ok());
        let buffered = budget::buffered_charge(self.state.buffer.values(), owner)?.bytes;
        let pending = self
            .state
            .ordered
            .records()
            .try_fold(buffered, |bytes, record| {
                bytes.checked_add(u64::try_from(record.get_array_memory_size()).ok()?)
            });
        let reservation = pending
            .and_then(|bytes| bytes.checked_mul(3))
            .and_then(|bytes| bytes.checked_add(control?))
            .ok_or_else(|| checkpoint_mismatch("Rolling pre-capture reservation overflowed"))?;
        job.checkpoint_budget().reserve(reservation)
    }

    pub(crate) fn abort_native_pages(&mut self, epoch: Epoch) -> Result<()> {
        if self
            .paged_checkpoint
            .pending
            .as_ref()
            .map(|(pending, _)| *pending)
            == Some(epoch)
        {
            self.paged_table()?.abort_freeze(epoch.as_u64())?;
            self.paged_checkpoint.pending = None;
        }
        Ok(())
    }

    fn admit_paged_cut(&mut self, owner: &str, pipeline_fingerprint: &str) -> Result<()> {
        let plan = &self.compiled.kernel_plan;
        let state = self.state.owned_mut()?;
        if state.operator_id.as_deref().is_some_and(|id| id != owner)
            || state
                .pipeline_fingerprint
                .as_deref()
                .is_some_and(|value| value != pipeline_fingerprint)
            || !state.histories.by_entity.is_empty()
        {
            return Err(checkpoint_mismatch(
                "Rolling page capture identity or history differs",
            ));
        }
        let kernel = state.typed_kernel_state.get_or_insert_with(Box::default);
        plan.enable_paged_table(kernel)?;
        state.deferred_history = true;
        state.operator_id.get_or_insert_with(|| owner.to_owned());
        state
            .pipeline_fingerprint
            .get_or_insert_with(|| pipeline_fingerprint.to_owned());
        Ok(())
    }

    fn paged_table(&mut self) -> Result<&mut StateTable> {
        let state = self.state.owned_mut()?;
        let kernel = state
            .typed_kernel_state
            .as_deref_mut()
            .ok_or_else(|| internal_error("Rolling paged checkpoint has no kernel state"))?;
        RollingKernelPlan::paged_table_mut(kernel)
    }

    pub(super) fn checkpoint_legacy(&mut self, epoch: Epoch) -> Result<OperatorStateSnapshot> {
        self.validate_checkpoint_admission()?;
        self.validate_legacy_epoch(epoch)?;
        self.materialize_legacy_capture()?;
        self.recount_legacy_capture()?;
        let (descriptor, segments) = self.capture_legacy_segment(epoch)?;
        let snapshot = self.legacy_snapshot(epoch, descriptor, segments)?;
        self.state.owned_mut()?.last_checkpoint_epoch = Some(epoch);
        Ok(snapshot)
    }

    fn validate_checkpoint_admission(&self) -> Result<()> {
        if self.state.deferred_history && !self.compiled.kernel_plan.supports_slab() {
            return Err(checkpoint_mismatch(
                "rolling checkpointing is disabled for the deferred-history stream state",
            ));
        }
        Ok(())
    }

    fn validate_legacy_epoch(&self, epoch: Epoch) -> Result<()> {
        if self
            .state
            .last_checkpoint_epoch
            .is_some_and(|previous| epoch <= previous)
        {
            return Err(checkpoint_mismatch(
                "rolling checkpoint epoch did not advance strictly",
            ));
        }
        Ok(())
    }

    fn materialize_legacy_capture(&mut self) -> Result<()> {
        if self.state.deferred_history {
            return Ok(());
        }
        self.materialize_ordered_buffer(None)?;
        self.state
            .owned_mut()?
            .histories
            .materialize_columnar(&self.compiled, &self.name, None)
    }

    fn recount_legacy_capture(&mut self) -> Result<()> {
        if self.state.deferred_history {
            let charge = RollingKernelPlan::slab_charge(
                self.state
                    .typed_kernel_state
                    .as_deref()
                    .ok_or_else(|| internal_error("rolling layout-7 typed state is absent"))?,
                &self.name,
            )?
            .ok_or_else(|| internal_error("rolling layout-7 table is absent"))?;
            let pending = budget::ordered_buffer_charge(
                self.state.ordered.records(),
                &self.compiled,
                &self.name,
            )?
            .ok_or_else(|| internal_error("rolling ordered state has unsupported state charge"))?;
            let buffered = budget::buffered_charge(self.state.buffer.values(), &self.name)?;
            let charge = charge
                .checked_add(pending, &self.name)?
                .checked_add(buffered, &self.name)?;
            self.check_state_budget(charge, &self.name)?;
            self.state.owned_mut()?.charge = charge;
            return Ok(());
        }
        let buffered = budget::buffered_charge(self.state.buffer.values(), &self.name)?;
        let ordered = budget::ordered_buffer_charge(
            self.state.ordered.records(),
            &self.compiled,
            &self.name,
        )?
        .ok_or_else(|| internal_error("rolling ordered state has unsupported state charge"))?;
        let other = buffered.checked_add(ordered, &self.name)?;
        let (histories, cache) = self.state.histories.prepare_charge_cache(&self.name)?;
        let charge = other.checked_add(histories, &self.name)?;
        self.check_state_budget(charge, &self.name)?;
        let state = self.state.owned_mut()?;
        state.histories.install_charge_cache(cache);
        state.charge = charge;
        Ok(())
    }

    fn capture_legacy_segment(&self, epoch: Epoch) -> Result<(Vec<SegmentDescriptor>, Segments)> {
        let mut descriptors = Vec::new();
        let mut segments = BTreeMap::new();
        if let Some((id, bytes)) = self.encode_state(epoch)? {
            let segment = StateSegment::new(bytes);
            descriptors.push(self.snapshot_segment_descriptor(epoch, &id, &segment)?);
            segments.insert(id, segment);
        }
        if let Some((id, bytes)) = self.encode_layout7_pending(epoch)? {
            let segment = StateSegment::new(bytes);
            descriptors.push(self.snapshot_segment_descriptor(epoch, &id, &segment)?);
            segments.insert(id, segment);
        }
        Ok((descriptors, segments))
    }

    fn legacy_snapshot(
        &self,
        epoch: Epoch,
        descriptor: Vec<SegmentDescriptor>,
        segments: Segments,
    ) -> Result<OperatorStateSnapshot> {
        let inventory = StateInventory::new(descriptor)
            .map_err(|error| checkpoint_mismatch(error.to_string()))?;
        let metadata = self.legacy_capture_metadata(epoch, &inventory);
        let Value::Object(inline) =
            serde_json::to_value(metadata).map_err(|error| format_error(&error))?
        else {
            return Err(internal_error(
                "rolling snapshot metadata did not serialize as an object",
            ));
        };
        Ok(OperatorStateSnapshot {
            inline_metadata: inline.into_iter().collect(),
            segments,
        })
    }

    fn legacy_capture_metadata(
        &self,
        epoch: Epoch,
        inventory: &StateInventory,
    ) -> RollingSnapshotMetadata {
        RollingSnapshotMetadata {
            state_layout_version: if self.state.deferred_history {
                super::ROLLING_STATE_TABLE_LAYOUT_VERSION
            } else {
                self.compiled.state_layout_version
            },
            configuration_hash: self.compiled.configuration_hash.clone(),
            state_schema_fingerprint: self.compiled.state_schema_fingerprint.clone(),
            kernel_fingerprint: Some(self.compiled.kernel_plan.fingerprint().to_owned()),
            typed_last_identity: self
                .state
                .typed_kernel_state
                .as_deref()
                .and_then(RollingKernelPlan::slab_last_identity),
            epoch,
            pipeline_fingerprint: self.state.pipeline_fingerprint.clone(),
            operator_id: self.state.operator_id.clone(),
            last_input_watermark: self.state.last_input_watermark,
            next_output_sequence: self.state.next_output_sequence,
            ended: self.state.ended,
            metrics: self.state.metrics,
            segment_inventory: inventory.segments().to_vec(),
            late_output: super::super::late_output::LateOutputSnapshot::new(
                self.spec.late_policy,
                self.state.next_late_output_sequence,
            ),
        }
    }
}
