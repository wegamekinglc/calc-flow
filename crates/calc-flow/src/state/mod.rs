//! Incremental state identity and persistence contracts for continuous jobs.
//!
//! State backends expose operations only through an exclusive lineage-scoped
//! session. This keeps raw pipeline and operator identities out of managed
//! filesystem paths and gives M5 one backend-neutral recovery boundary.

mod backend;
mod export;
mod inspect;
mod local;
mod manifest;
mod preloaded_snapshot;
mod segment;
mod source_history;
#[allow(
    dead_code,
    reason = "P2.3 layout-7 migration still consumes the remaining state-table columns"
)]
mod table;
mod transaction;
pub(crate) mod v4;
mod verify;

pub(crate) use preloaded_snapshot::PreloadedSnapshot;
#[cfg(test)]
pub(crate) use table::load_rolling_pages;
pub(crate) use table::{
    DualMeanSpec, EntityId, EntityKey, NumericLane, PublishedRollingPages,
    ROLLING_PARTITION_SEGMENT, RollingPageHandles, RollingPageSettlement, RollingPagesCapture,
    StateTable, ValueKind, decode_layout7, encode_layout7, load_rolling_pages_parallel,
    restore_rolling_pages,
};

#[cfg(test)]
pub(crate) use transaction::ManifestTransactionFaultPoint;
#[cfg(all(test, unix))]
pub(crate) use transaction::{
    ManifestParentSyncOsFailureProbe, parent_sync_permission_failure_supported_for_test,
};
#[allow(
    unused_imports,
    reason = "M5 state transaction types are consumed by the private checkpoint runtime"
)]
pub(crate) use transaction::{
    ManifestPublication, ManifestTransaction, NativeRecoveryError, PreparedEpochManifest,
    PreparedManifestIdentity, SelectedManifest, StagedOperatorState, WorkingStatePins,
};

pub(crate) use segment::{
    SegmentDescriptor, SegmentKind, StateInventory, StateOperation, fold_state_segments,
};

pub use backend::{StateBackend, StateHandle, StateLineageBackend, StateLineageKey};
pub use export::export_checkpoint;
pub use inspect::inspect_checkpoint;
pub(crate) use inspect::select_runner_checkpoint;
pub use local::LocalStateBackend;
#[cfg(test)]
pub(crate) use local::NativeIoPoint;
pub(crate) use local::{LocalStateLineageBackend, NativeSegmentIo, NativeSegmentReader};
pub use manifest::{
    CheckpointManifest, CheckpointManifestFields, CursorManifestEntry, MANIFEST_FORMAT_VERSION,
    MAX_MANIFEST_DOCUMENT_BYTES, ManifestExpectation, ManifestIngressState,
    OperatorIngressManifestEntry, OperatorManifestEntry, RecoveryStatus, RetentionClass,
    SOURCE_HISTORY_FORMAT_VERSION, SinkDeliveryManifest, SinkManifestEntry,
    SourceHistoryManifestEntry, SourceManifestEntry, SourceWatermarkManifestState,
};
pub use source_history::{
    SourceHistoryBytes, SourceHistoryContext, SourceHistoryLimits, SourceHistorySpec,
};
pub use v4::SourceHistorySegmentHandle;
pub(crate) use verify::verify_objects;
pub use verify::{CheckpointVerificationStats, verify_checkpoint};

/// Bounds the storage for Arrow's shared metadata map excluding string buffers.
pub(crate) fn arrow_metadata_overhead(entries: usize) -> Option<usize> {
    if entries == 0 {
        return Some(0);
    }
    // Allow for the Arc, a sparsely occupied B-tree root and unused node slots.
    entries.checked_mul(256)?.checked_add(1024)
}
