//! Capture the four live maps as one portable Window base.

use std::sync::Arc;

use super::super::{
    PendingEncodingKind, StateOperationRow, WindowEncodingWork, decode_state_segments,
    new_accumulator_row, snapshot_segments,
};
use super::{
    LANES, ManagedMorsel, MorselCost, MorselLease, OperatorStateSnapshot, Result, StreamOperator,
    StreamOperatorContext, WindowAggregateOperator, WindowKeySharding, WindowShardMode,
    WindowStateUsage, checkpoint_mismatch, execute_managed, internal_error, logical_length,
};

impl WindowKeySharding {
    async fn try_prepare_sharded_delta(
        &mut self,
        context: &StreamOperatorContext<'_>,
    ) -> Result<bool> {
        let WindowShardMode::Sharded(lanes) = &self.mode else {
            return Ok(false);
        };
        let delta_ops = collect_sharded_delta_operations(&self.serial, lanes);
        if delta_ops.is_empty() {
            self.serial.state.checkpoint_marks.clear();
            return Ok(true);
        }
        let delta_bytes = u64::try_from(delta_ops.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(256);
        let Some(cost) = admitted_cost(delta_ops.len(), delta_bytes, context) else {
            return Ok(false);
        };
        let work = WindowEncodingWork {
            operations: delta_ops,
            spec: self.serial.spec.clone(),
            compiled: self.serial.compiled.clone(),
            pipeline_fingerprint: context.job().fingerprint().to_owned(),
            operator_id: context.operator_id().to_owned(),
        };
        let bytes = execute_managed(
            context.job(),
            context.operator_id(),
            context.task_id(),
            ManagedMorsel::new(work, cost, WindowEncodingWork::run),
            std::convert::identity,
        )
        .await?;
        self.serial
            .finish_pending_encoding(PendingEncodingKind::Delta, bytes);
        Ok(true)
    }

    async fn try_prepare_sharded_base(
        &mut self,
        context: &StreamOperatorContext<'_>,
    ) -> Result<bool> {
        let WindowShardMode::Sharded(lanes) = &self.mode else {
            return Ok(false);
        };
        let rows = lanes.replicas.iter().try_fold(0_usize, |sum, replica| {
            sum.checked_add(replica.state.accumulators.len())
                .ok_or_else(checkpoint_work_overflow)
        })?;
        let Some(cost) = admitted_cost(rows, self.serial.state.accumulator_bytes, context) else {
            return Ok(false);
        };
        let bytes = if rows == 0 {
            None
        } else {
            let work = CanonicalBase {
                replicas: lanes.replicas.each_ref().map(Arc::clone),
                rows,
                pipeline_fingerprint: context.job().fingerprint().to_owned(),
                operator_id: context.operator_id().to_owned(),
            };
            execute_managed(
                context.job(),
                context.operator_id(),
                context.task_id(),
                ManagedMorsel::new(work, cost, CanonicalBase::encode),
                std::convert::identity,
            )
            .await?
        };
        self.serial
            .finish_pending_encoding(PendingEncodingKind::Base, bytes);
        Ok(true)
    }

    fn sharded_needs_base(&self, has_marks: bool) -> Result<bool> {
        let has_existing_base = !self.serial.state.retained_inventory.segments().is_empty()
            || !self.serial.state.prepared_segments.is_empty();
        Ok(!has_existing_base || self.serial.compaction_due(has_marks)?)
    }

    async fn try_prepare_sharded(&mut self, context: &StreamOperatorContext<'_>) -> Result<bool> {
        let has_marks = !self.serial.state.checkpoint_marks.is_empty();
        if !has_marks && self.serial.state.replace_retained_on_checkpoint {
            return Ok(true);
        }
        if !self.sharded_needs_base(has_marks)?
            && (!has_marks || self.try_prepare_sharded_delta(context).await?)
        {
            return Ok(true);
        }
        self.try_prepare_sharded_base(context).await
    }

    pub(super) async fn prepare_managed_checkpoint(
        &mut self,
        context: &StreamOperatorContext<'_>,
    ) -> Result<()> {
        self.serial.observe_context(context)?;
        self.serial.install_context_identity(context);
        if matches!(&self.mode, WindowShardMode::Sharded(_)) {
            if self.try_prepare_sharded(context).await? {
                return Ok(());
            }
            self.demote(true);
        }
        self.serial.prepare_checkpoint_async(context).await
    }

    pub(super) async fn restore_managed(
        &mut self,
        snapshot: &OperatorStateSnapshot,
        context: &StreamOperatorContext<'_>,
    ) -> Result<()> {
        context.check_cancelled()?;
        let wire_bytes = snapshot.segments.values().try_fold(0_u64, |sum, segment| {
            let bytes =
                u64::try_from(segment.bytes().len()).map_err(|_| checkpoint_work_overflow())?;
            sum.checked_add(bytes).ok_or_else(checkpoint_work_overflow)
        })?;
        let work = CanonicalRestore {
            serial: self.serial.replica(),
            snapshot: snapshot.clone(),
        };
        let cost = admitted_cost(0, wire_bytes, context);
        let serial = work.load(cost, context).await?;
        self.install_restored(serial, cost.is_some(), context)
    }

    fn install_restored(
        &mut self,
        serial: WindowAggregateOperator,
        admitted_restore: bool,
        context: &StreamOperatorContext<'_>,
    ) -> Result<()> {
        context.check_cancelled()?;
        serial.observe_context(context)?;
        let usage = WindowStateUsage {
            rows: logical_length(serial.state.accumulators.len()),
            bytes: serial.state.accumulator_bytes,
        };
        self.mode = if admitted_restore && workspace_fits(usage, context) {
            WindowShardMode::Probe
        } else {
            WindowShardMode::Serial
        };
        self.serial = serial;
        Ok(())
    }
}

struct CanonicalBase {
    replicas: [Arc<WindowAggregateOperator>; LANES],
    rows: usize,
    pipeline_fingerprint: String,
    operator_id: String,
}

impl CanonicalBase {
    fn encode(self, lease: &MorselLease) -> Result<Option<Vec<u8>>> {
        let operations = self.operations(lease)?;
        WindowEncodingWork {
            operations,
            spec: self.replicas[0].spec.clone(),
            compiled: self.replicas[0].compiled.clone(),
            pipeline_fingerprint: self.pipeline_fingerprint,
            operator_id: self.operator_id,
        }
        .run(lease)
    }

    fn operations(&self, lease: &MorselLease) -> Result<Vec<StateOperationRow>> {
        let maps = self
            .replicas
            .each_ref()
            .map(|replica| &replica.state.accumulators);
        let mut result = Vec::with_capacity(self.rows);
        for (key, entry) in super::ordered_entries(maps) {
            if result.len().is_multiple_of(4096) {
                lease.check()?;
            }
            result.push(StateOperationRow {
                key: key.clone(),
                entry: entry.clone(),
                tombstone: false,
            });
        }
        Ok(result)
    }
}

struct CanonicalRestore {
    serial: WindowAggregateOperator,
    snapshot: OperatorStateSnapshot,
}

impl CanonicalRestore {
    async fn load(
        self,
        cost: Option<MorselCost>,
        context: &StreamOperatorContext<'_>,
    ) -> Result<WindowAggregateOperator> {
        if let Some(cost) = cost {
            execute_managed(
                context.job(),
                context.operator_id(),
                context.task_id(),
                ManagedMorsel::new(self, cost, Self::decode),
                std::convert::identity,
            )
            .await
        } else {
            // Opaque snapshots from ordinary runners do not depend on the
            // managed shard workspace limit. Decode with the ordinary rules.
            tokio::task::spawn_blocking(move || self.restore())
                .await
                .map_err(|error| {
                    internal_error(format!("window state decoder worker failed: {error}"))
                })?
        }
    }

    fn decode(self, lease: &MorselLease) -> Result<WindowAggregateOperator> {
        lease.check()?;
        let serial = self.restore()?;
        lease.check()?;
        Ok(serial)
    }

    fn restore(mut self) -> Result<WindowAggregateOperator> {
        self.serial
            .restore_snapshot(&self.snapshot, |serial, snapshot, metadata| {
                let segments = snapshot_segments(snapshot, &metadata.segment_inventory)?;
                decode_state_segments(
                    &segments,
                    &serial.spec,
                    &serial.compiled,
                    metadata.pipeline_fingerprint.as_deref(),
                    metadata.operator_id.as_deref(),
                )
            })?;
        Ok(self.serial)
    }
}

pub(super) fn workspace_fits(usage: WindowStateUsage, context: &StreamOperatorContext<'_>) -> bool {
    usize::try_from(usage.rows)
        .is_ok_and(|rows| admitted_cost(rows, usage.bytes, context).is_some())
}

fn admitted_cost(
    rows: usize,
    bytes: u64,
    context: &StreamOperatorContext<'_>,
) -> Option<MorselCost> {
    // Admit the prepared row descriptors and transient Arrow/IPC buffers while
    // the live maps or serialized input remain owned.
    let scratch_bytes = usize::try_from(bytes)
        .ok()?
        .checked_mul(4)?
        .checked_add(64 << 10)?;
    context
        .job()
        .managed_morsel_owner()
        .admits(rows, scratch_bytes)
        .then_some(MorselCost {
            rows,
            scratch_bytes,
            output_bytes: 0,
        })
}

fn collect_sharded_delta_operations(
    serial: &WindowAggregateOperator,
    lanes: &super::PartitionedWindow,
) -> Vec<StateOperationRow> {
    let mut operations = Vec::with_capacity(serial.state.checkpoint_marks.len());
    for (key, mark) in &serial.state.checkpoint_marks {
        if let Some(group_values) = &mark.closed_group_values {
            operations.push(StateOperationRow {
                key: key.clone(),
                entry: new_accumulator_row(&serial.spec, &serial.compiled, group_values.clone()),
                tombstone: true,
            });
        } else if let Some(entry) = lanes
            .replicas
            .iter()
            .find_map(|replica| replica.state.accumulators.get(key))
        {
            operations.push(StateOperationRow {
                key: key.clone(),
                entry: entry.clone(),
                tombstone: false,
            });
        }
    }
    operations.sort_unstable_by(|left, right| left.key.cmp(&right.key));
    operations
}

fn checkpoint_work_overflow() -> crate::CalcFlowError {
    checkpoint_mismatch("managed Window checkpoint workspace charge overflowed")
}
