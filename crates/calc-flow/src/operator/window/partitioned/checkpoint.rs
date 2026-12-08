//! Capture the four live maps as one portable Window base.

use std::sync::Arc;

use super::super::{
    PendingEncodingKind, StateOperationRow, WindowEncodingWork, decode_state_segments,
    snapshot_segments,
};
use super::{
    LANES, ManagedMorsel, MorselCost, MorselLease, OperatorStateSnapshot, Result, StreamOperator,
    StreamOperatorContext, WindowAggregateOperator, WindowKeySharding, WindowShardMode,
    WindowStateUsage, checkpoint_mismatch, execute_managed, internal_error, logical_length,
};

impl WindowKeySharding {
    pub(super) async fn prepare_managed_checkpoint(
        &mut self,
        context: &StreamOperatorContext<'_>,
    ) -> Result<()> {
        self.serial.observe_context(context)?;
        self.serial.install_context_identity(context);
        if let WindowShardMode::Sharded(lanes) = &self.mode {
            let rows = lanes.replicas.iter().try_fold(0_usize, |sum, replica| {
                sum.checked_add(replica.state.accumulators.len())
                    .ok_or_else(checkpoint_work_overflow)
            })?;
            if let Some(cost) = admitted_cost(rows, self.serial.state.accumulator_bytes, context) {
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
        let mut lanes = self
            .replicas
            .each_ref()
            .map(|replica| replica.state.accumulators.iter().peekable());
        let mut result = Vec::with_capacity(self.rows);
        while let Some(lane) = lanes
            .iter_mut()
            .enumerate()
            .filter_map(|(lane, entries)| entries.peek().map(|(key, _)| (lane, *key)))
            .min_by(|(_, left), (_, right)| left.cmp(right))
            .map(|(lane, _)| lane)
        {
            if result.len().is_multiple_of(4096) {
                lease.check()?;
            }
            let (key, entry) = lanes[lane].next().expect("selected Window key exists");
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

fn checkpoint_work_overflow() -> crate::CalcFlowError {
    checkpoint_mismatch("managed Window checkpoint workspace charge overflowed")
}
