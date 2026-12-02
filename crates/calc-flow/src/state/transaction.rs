#![allow(
    dead_code,
    reason = "manifest transactions are owned internally by the public continuous checkpoint runtime"
)]

use std::{
    any::Any,
    collections::{BTreeMap, BTreeSet},
    future::Future,
    io::Write as _,
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    sync::Arc,
};

// `File` only backs the unix directory-sync and unix fault-injection paths.
#[cfg(unix)]
use std::fs::File;

#[cfg(all(test, unix))]
use std::sync::atomic::{AtomicUsize, Ordering};

use sha2::{Digest as _, Sha256};
use tokio::sync::{Mutex, OwnedMutexGuard};

mod native;
mod working;
pub(crate) use native::NativeRecoveryError;
pub(crate) use working::WorkingStatePins;

use super::{
    CheckpointManifest, ManifestExpectation, StateHandle, StateLineageBackend, StateLineageKey,
    v4::{JobKind, ManifestExpectationV4, V4Manifest, mismatch},
};
use crate::{
    CalcFlowError, CancellationToken, Epoch, JsonMap, OperatorManifestEntry, OperatorStateSnapshot,
    Result, StateSegment, StaticInputDigest,
};

const MAX_MANIFEST_ENTRIES: usize = 4_096;

#[cfg(test)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ManifestTransactionFaultPoint {
    StateStage,
    ManifestWrite,
    ManifestRename,
    ManifestParentSync,
    Compaction,
}

#[cfg(test)]
type ManifestTransactionFaultHook =
    Arc<dyn Fn(ManifestTransactionFaultPoint) -> Result<()> + Send + Sync>;

#[cfg(all(test, unix))]
#[derive(Clone, Debug, Default)]
pub(crate) struct ManifestParentSyncOsFailureProbe(Arc<AtomicUsize>);

#[cfg(all(test, unix))]
impl ManifestParentSyncOsFailureProbe {
    pub(crate) fn record(&self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }

    pub(crate) fn count(&self) -> usize {
        self.0.load(Ordering::SeqCst)
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ManifestOperationPoint {
    Open,
    Stage,
    Load,
    Select,
    Publish,
    Retain,
}

#[cfg(test)]
type ManifestOperationHook = Arc<dyn Fn(ManifestOperationPoint) -> Result<()> + Send + Sync>;

#[derive(Clone)]
pub(crate) struct PreparedManifestIdentity {
    pub(crate) pipeline_name: String,
    pub(crate) pipeline_fingerprint: String,
    pub(crate) runtime_config_hash: String,
    pub(crate) source_ids: BTreeSet<String>,
    pub(crate) operator_ids: BTreeSet<String>,
    pub(crate) sink_ids: BTreeSet<String>,
    pub(crate) static_inputs: BTreeMap<String, StaticInputDigest>,
}

impl PreparedManifestIdentity {
    pub(crate) fn new<'a>(
        pipeline_name: &str,
        pipeline_fingerprint: &str,
        runtime_config_hash: String,
        source_ids: impl IntoIterator<Item = &'a str>,
        operator_ids: impl IntoIterator<Item = &'a str>,
        sink_ids: impl IntoIterator<Item = &'a str>,
        static_inputs: BTreeMap<String, StaticInputDigest>,
    ) -> Self {
        Self {
            pipeline_name: pipeline_name.into(),
            pipeline_fingerprint: pipeline_fingerprint.into(),
            runtime_config_hash,
            source_ids: source_ids.into_iter().map(str::to_owned).collect(),
            operator_ids: operator_ids.into_iter().map(str::to_owned).collect(),
            sink_ids: sink_ids.into_iter().map(str::to_owned).collect(),
            static_inputs,
        }
    }

    pub(crate) fn validate_runner_checkpoint(
        &self,
        manifest: &V4Manifest,
        epoch: u64,
    ) -> Result<()> {
        if manifest.job_kind != JobKind::Runner || manifest.recovery_status != "final" {
            return Err(mismatch("selected runner manifest is not complete".into()));
        }
        manifest.validate(&ManifestExpectationV4 {
            pipeline_name: self.pipeline_name.clone(),
            pipeline_fingerprint: self.pipeline_fingerprint.clone(),
            recovery_fingerprint: self.pipeline_fingerprint.clone(),
            job_kind: JobKind::Runner,
            epoch,
            source_ids: self.source_ids.clone(),
            operator_ids: self.operator_ids.clone(),
            sink_ids: self.sink_ids.clone(),
            static_inputs: self.static_inputs.clone(),
            table_partitions: BTreeMap::new(),
        })
    }

    fn expectation(&self, epoch: Epoch) -> ManifestExpectation<'_> {
        ManifestExpectation {
            pipeline_name: &self.pipeline_name,
            pipeline_fingerprint: &self.pipeline_fingerprint,
            runtime_config_hash: &self.runtime_config_hash,
            epoch,
            source_ids: &self.source_ids,
            operator_ids: &self.operator_ids,
            sink_ids: &self.sink_ids,
            static_inputs: &self.static_inputs,
        }
    }
}

pub(crate) struct PreparedEpochManifest {
    pub(crate) manifest: CheckpointManifest,
    pub(crate) staged_segments: BTreeMap<StateHandle, Vec<u8>>,
}

#[derive(Debug)]
pub(crate) enum ManifestPublication {
    Durable,
    Installed {
        parent_synced: bool,
        error: CalcFlowError,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SegmentPublication {
    Carried,
    Visible,
    Staged,
}

struct StagedStateSegments {
    handles: Vec<StateHandle>,
    validation: Vec<StateHandle>,
    publication: Vec<StateHandle>,
}

pub(crate) struct StagedOperatorState {
    pub(crate) inline_metadata: JsonMap,
    pub(crate) segments: Vec<StateHandle>,
    pub(crate) working: Option<Arc<WorkingStatePins>>,
}

pub(crate) struct ManifestValidation {
    pub(crate) runtime_config_changed: bool,
}

pub(crate) struct SelectedManifest {
    pub(crate) manifest: CheckpointManifest,
    pub(crate) validation: ManifestValidation,
    pub(crate) next_epoch: Epoch,
}

pub(crate) struct RetentionReport {
    pub(crate) retained_manifests: usize,
    pub(crate) removed_manifests: usize,
    pub(crate) removed_orphan_segments: usize,
}

pub(crate) struct ManifestTransaction {
    lineage: Arc<dyn StateLineageBackend>,
    lineage_hash: String,
    manifest_root: PathBuf,
    retained_epochs: usize,
    operation: Arc<Mutex<()>>,
    native: Option<Arc<native::NativePolicy>>,
    session_segments: Arc<parking_lot::Mutex<SessionSegments>>,
    #[cfg(test)]
    fault_hook: Option<ManifestTransactionFaultHook>,
    #[cfg(test)]
    operation_hook: Option<ManifestOperationHook>,
    #[cfg(all(test, unix))]
    real_parent_sync_failure: bool,
    #[cfg(all(test, unix))]
    real_parent_sync_failure_probe: Option<ManifestParentSyncOsFailureProbe>,
}

/// Session-scoped knowledge about committed segments.
///
/// A segment this session staged and published — or fully re-validated during
/// recovery selection — never needs the per-epoch re-hash, re-write, or
/// re-read the frozen capture-independence NFR forbids (FR47). Live operator
/// state stays authoritative between epochs; on-disk corruption is still
/// caught fail-closed by the recovery-time full validation on every fresh
/// session (AC-08).
#[derive(Default)]
struct SessionSegments {
    /// `(owner_id, segment_id) -> latest committed handle`, for carried reuse.
    carried: BTreeMap<(String, String), StateHandle>,
    /// Handles whose committed bytes this session wrote or fully verified.
    verified: BTreeSet<StateHandle>,
    working: BTreeMap<StateHandle, usize>,
}

impl ManifestTransaction {
    pub(crate) async fn open(
        lineage: Arc<dyn StateLineageBackend>,
        lineage_key: &StateLineageKey,
        manifest_root: impl AsRef<Path>,
        retained_epochs: usize,
    ) -> Result<Self> {
        Self::open_cancellable(
            lineage,
            lineage_key,
            manifest_root,
            retained_epochs,
            &CancellationToken::new(),
        )
        .await
    }

    pub(crate) async fn open_cancellable(
        lineage: Arc<dyn StateLineageBackend>,
        lineage_key: &StateLineageKey,
        manifest_root: impl AsRef<Path>,
        retained_epochs: usize,
        cancellation: &CancellationToken,
    ) -> Result<Self> {
        Self::open_cancellable_inner(
            lineage,
            lineage_key,
            manifest_root,
            retained_epochs,
            cancellation,
            #[cfg(test)]
            None,
        )
        .await
    }

    #[cfg(test)]
    async fn open_cancellable_with_operation_hook(
        lineage: Arc<dyn StateLineageBackend>,
        lineage_key: &StateLineageKey,
        manifest_root: impl AsRef<Path>,
        retained_epochs: usize,
        cancellation: &CancellationToken,
        operation_hook: ManifestOperationHook,
    ) -> Result<Self> {
        Self::open_cancellable_inner(
            lineage,
            lineage_key,
            manifest_root,
            retained_epochs,
            cancellation,
            Some(operation_hook),
        )
        .await
    }

    async fn open_cancellable_inner(
        lineage: Arc<dyn StateLineageBackend>,
        lineage_key: &StateLineageKey,
        manifest_root: impl AsRef<Path>,
        retained_epochs: usize,
        cancellation: &CancellationToken,
        #[cfg(test)] operation_hook: Option<ManifestOperationHook>,
    ) -> Result<Self> {
        validate_retained_epochs(retained_epochs)?;
        let requested = manifest_root.as_ref().to_owned();
        create_manifest_root(&requested, cancellation).await?;
        #[cfg(test)]
        if let Some(hook) = operation_hook {
            owner_settled(
                cancellation,
                "manifest-open-hook",
                worker(move || hook(ManifestOperationPoint::Open)),
            )
            .await?;
        }
        let manifest_root = validate_and_canonicalize_root(requested, cancellation).await?;
        Ok(Self {
            lineage,
            lineage_hash: digest(
                format!(
                    "{}\0{}",
                    lineage_key.pipeline_name(),
                    lineage_key.pipeline_fingerprint()
                )
                .as_bytes(),
            ),
            manifest_root,
            retained_epochs,
            operation: Arc::new(Mutex::new(())),
            native: None,
            session_segments: Arc::new(parking_lot::Mutex::new(SessionSegments::default())),
            #[cfg(test)]
            fault_hook: None,
            #[cfg(test)]
            operation_hook: None,
            #[cfg(all(test, unix))]
            real_parent_sync_failure: false,
            #[cfg(all(test, unix))]
            real_parent_sync_failure_probe: None,
        })
    }

    #[cfg(test)]
    pub(crate) fn with_fault_hook(mut self, hook: ManifestTransactionFaultHook) -> Self {
        self.fault_hook = Some(hook);
        self
    }

    #[cfg(all(test, unix))]
    pub(crate) fn with_real_parent_sync_failure_for_test(
        mut self,
        probe: ManifestParentSyncOsFailureProbe,
    ) -> Self {
        self.real_parent_sync_failure = true;
        self.real_parent_sync_failure_probe = Some(probe);
        self
    }

    #[cfg(test)]
    fn with_operation_hook(mut self, hook: ManifestOperationHook) -> Self {
        self.operation_hook = Some(hook);
        self
    }

    #[cfg(test)]
    fn inject_fault(&self, point: ManifestTransactionFaultPoint) -> Result<()> {
        self.fault_hook.as_ref().map_or(Ok(()), |hook| hook(point))
    }
    #[cfg(test)]
    async fn settle_operation_hook(
        &self,
        point: ManifestOperationPoint,
        cancellation: &CancellationToken,
    ) -> Result<()> {
        let Some(hook) = self.operation_hook.clone() else {
            return Ok(());
        };
        owner_settled(
            cancellation,
            "manifest-operation-hook",
            worker(move || hook(point)),
        )
        .await
    }

    pub(crate) async fn publish(
        &self,
        prepared: PreparedEpochManifest,
    ) -> Result<ManifestPublication> {
        self.publish_cancellable(prepared, &CancellationToken::new())
            .await
    }

    pub(crate) async fn publish_cancellable(
        &self,
        prepared: PreparedEpochManifest,
        cancellation: &CancellationToken,
    ) -> Result<ManifestPublication> {
        let guard = self
            .operation(cancellation, "manifest-publish-lock")
            .await?;
        #[cfg(test)]
        self.settle_operation_hook(ManifestOperationPoint::Publish, cancellation)
            .await?;
        self.publish_locked(prepared, cancellation, &guard).await
    }

    async fn publish_locked(
        &self,
        prepared: PreparedEpochManifest,
        cancellation: &CancellationToken,
        guard: &native::Operation<'_>,
    ) -> Result<ManifestPublication> {
        self.reject_native_raw_prepared(&prepared.staged_segments)?;
        self.stage_prepared_segments(&prepared.staged_segments, cancellation)
            .await?;
        self.validate_prepared_segments(&prepared.staged_segments, cancellation)
            .await?;
        self.publish_prepared_segments(&prepared.staged_segments, cancellation)
            .await?;
        let read = native::CandidateRead {
            name: "manifest-publish-segment-read",
            session: Some(&self.session_segments),
            cancellation,
            operation: guard,
            validation: native::Validation::Maintenance,
        };
        self.native_admission(&prepared.manifest, read.validation)
            .map_err(NativeRecoveryError::into_error)?;
        self.validate_candidate_segments(&prepared.manifest, &read)
            .await
            .map_err(NativeRecoveryError::into_error)?;
        let epoch = prepared.manifest.epoch();
        let manifest = prepared.manifest;
        let bytes = owner_settled(
            cancellation,
            "manifest-encode",
            worker(move || manifest.canonical_bytes()),
        )
        .await?;
        let root = self.manifest_root.clone();
        #[cfg(test)]
        let fault_hook = self.fault_hook.clone();
        #[cfg(all(test, unix))]
        let real_parent_sync_failure = self.real_parent_sync_failure;
        #[cfg(all(test, unix))]
        let real_parent_sync_failure_probe = self.real_parent_sync_failure_probe.clone();
        owner_settled_publication(
            cancellation,
            worker(move || {
                publish_manifest(
                    &root,
                    epoch,
                    &bytes,
                    #[cfg(test)]
                    fault_hook.as_ref(),
                    #[cfg(all(test, unix))]
                    real_parent_sync_failure,
                    #[cfg(all(test, unix))]
                    real_parent_sync_failure_probe.as_ref(),
                )
            }),
        )
        .await
    }

    async fn stage_prepared_segments(
        &self,
        segments: &BTreeMap<StateHandle, Vec<u8>>,
        cancellation: &CancellationToken,
    ) -> Result<()> {
        for (handle, bytes) in segments {
            owner_settled(
                cancellation,
                "manifest-publish-stage",
                self.lineage.stage_segment(handle, bytes),
            )
            .await?;
        }
        Ok(())
    }

    async fn validate_prepared_segments(
        &self,
        segments: &BTreeMap<StateHandle, Vec<u8>>,
        cancellation: &CancellationToken,
    ) -> Result<()> {
        for handle in segments.keys() {
            owner_settled(
                cancellation,
                "manifest-publish-validate",
                self.lineage.validate_segment(handle),
            )
            .await?;
        }
        Ok(())
    }

    async fn publish_prepared_segments(
        &self,
        segments: &BTreeMap<StateHandle, Vec<u8>>,
        cancellation: &CancellationToken,
    ) -> Result<()> {
        for handle in segments.keys() {
            owner_settled(
                cancellation,
                "manifest-publish-segment",
                self.lineage.publish_segment(handle),
            )
            .await?;
        }
        Ok(())
    }

    pub(crate) async fn stage_operator_state(
        &self,
        operator_id: &str,
        epoch: Epoch,
        snapshot: OperatorStateSnapshot,
    ) -> Result<StagedOperatorState> {
        self.stage_operator_state_cancellable(
            operator_id,
            epoch,
            snapshot,
            &CancellationToken::new(),
        )
        .await
    }

    pub(crate) async fn stage_operator_state_cancellable(
        &self,
        operator_id: &str,
        epoch: Epoch,
        snapshot: OperatorStateSnapshot,
        cancellation: &CancellationToken,
    ) -> Result<StagedOperatorState> {
        let guard = self.operation(cancellation, "state-stage-lock").await?;
        #[cfg(test)]
        self.settle_operation_hook(ManifestOperationPoint::Stage, cancellation)
            .await?;
        if let Some(policy) = &self.native
            && policy.inventory.contains(operator_id)
        {
            return self
                .stage_native_state(policy, operator_id, epoch, snapshot, cancellation, &guard)
                .await;
        }
        self.stage_operator_state_locked(operator_id, epoch, snapshot, cancellation)
            .await
    }

    async fn stage_operator_state_locked(
        &self,
        operator_id: &str,
        epoch: Epoch,
        snapshot: OperatorStateSnapshot,
        cancellation: &CancellationToken,
    ) -> Result<StagedOperatorState> {
        let staged = self
            .collect_staged_state_segments(operator_id, epoch, &snapshot.segments, cancellation)
            .await?;
        self.validate_staged_segments(&staged.validation, cancellation)
            .await?;
        self.publish_staged_segments(&staged.publication, cancellation)
            .await?;
        #[cfg(test)]
        if !staged.handles.is_empty() {
            self.inject_fault(ManifestTransactionFaultPoint::StateStage)?;
        }
        Ok(StagedOperatorState {
            working: WorkingStatePins::acquire(
                self.session_segments.clone(),
                self.lineage.clone(),
                &staged.handles,
            )?,
            inline_metadata: snapshot.inline_metadata,
            segments: staged.handles,
        })
    }

    pub(crate) async fn stage_sink_segments_cancellable(
        &self,
        sink_id: &str,
        epoch: Epoch,
        segments: BTreeMap<String, Vec<u8>>,
        cancellation: &CancellationToken,
    ) -> Result<Vec<StateHandle>> {
        let segments = segments
            .into_iter()
            .map(|(segment_id, bytes)| (segment_id, StateSegment::new(bytes)))
            .collect();
        let _guard = owner_settled(cancellation, "sink-state-stage-lock", async {
            Ok(self.operation.lock().await)
        })
        .await?;
        let staged = self
            .collect_staged_state_segments(sink_id, epoch, &segments, cancellation)
            .await?;
        self.validate_staged_segments(&staged.validation, cancellation)
            .await?;
        self.publish_staged_segments(&staged.publication, cancellation)
            .await?;
        #[cfg(test)]
        if !staged.handles.is_empty() {
            self.inject_fault(ManifestTransactionFaultPoint::StateStage)?;
        }
        Ok(staged.handles)
    }

    async fn collect_staged_state_segments(
        &self,
        owner_id: &str,
        epoch: Epoch,
        segments: &BTreeMap<String, StateSegment>,
        cancellation: &CancellationToken,
    ) -> Result<StagedStateSegments> {
        let owner_hash = digest(owner_id);
        let mut staged = Vec::with_capacity(segments.len());
        let mut validation = Vec::with_capacity(segments.len());
        let mut publication = Vec::with_capacity(segments.len());
        let mut new_segments = Vec::with_capacity(segments.len());
        for (segment_id, segment) in segments {
            let (handle, status) = self
                .classify_state_segment(
                    owner_id,
                    epoch,
                    &owner_hash,
                    segment_id,
                    segment,
                    cancellation,
                )
                .await?;
            if status == SegmentPublication::Staged {
                validation.push(handle.clone());
                new_segments.push((handle.clone(), segment.bytes()));
            }
            if status != SegmentPublication::Carried {
                publication.push(handle.clone());
            }
            staged.push(handle);
        }
        let entries = new_segments
            .iter()
            .map(|(handle, bytes)| (handle, *bytes))
            .collect::<Vec<_>>();
        self.stage_new_segments(&entries, cancellation).await?;
        staged.sort_unstable();
        Ok(StagedStateSegments {
            handles: staged,
            validation,
            publication,
        })
    }

    async fn classify_state_segment(
        &self,
        owner_id: &str,
        epoch: Epoch,
        owner_hash: &str,
        segment_id: &str,
        segment: &StateSegment,
        cancellation: &CancellationToken,
    ) -> Result<(StateHandle, SegmentPublication)> {
        let byte_len =
            u64::try_from(segment.bytes().len()).map_err(|_| CalcFlowError::InvalidArgument {
                field: format!("state.{owner_id}.segments.{segment_id}"),
                message: "segment byte length does not fit u64".into(),
            })?;
        let carry_key = (owner_id.to_string(), segment_id.to_string());
        // A carried segment whose content is unchanged since this session
        // committed it reuses its handle as-is: no re-hash, re-write, or
        // re-validation of the retained payload (spec FR47).
        if let Some(carried) = self
            .session_segments
            .lock()
            .carried
            .get(&carry_key)
            .filter(|carried| {
                carried.sha256() == segment.sha256() && carried.byte_len() == byte_len
            })
            .cloned()
        {
            return Ok((carried, SegmentPublication::Carried));
        }
        let segment_hash = digest(segment_id);
        let relative_path = format!(
            "committed/{}/{owner_hash}/{}-{segment_hash}.segment",
            self.lineage_hash,
            epoch.as_u64()
        );
        let handle = StateHandle::new(
            owner_id,
            epoch,
            segment_id,
            &relative_path,
            byte_len,
            segment.sha256(),
        )?;
        match owner_settled(
            cancellation,
            "state-stage-existing-read",
            self.lineage.load_segment(&handle),
        )
        .await
        {
            Ok(committed) if committed == segment.bytes() => {
                Ok((handle, SegmentPublication::Visible))
            }
            Ok(_) => Err(CalcFlowError::CheckpointMismatch {
                message: format!(
                    "state owner {owner_id:?} committed segment {segment_id:?} changed bytes"
                ),
            }),
            Err(CalcFlowError::NotFound { .. }) => Ok((handle, SegmentPublication::Staged)),
            Err(error) => Err(error),
        }
    }

    async fn stage_new_segments(
        &self,
        segments: &[(&StateHandle, &[u8])],
        cancellation: &CancellationToken,
    ) -> Result<()> {
        if segments.is_empty() {
            return Ok(());
        }
        owner_settled(
            cancellation,
            "state-stage-write",
            self.lineage.stage_segments(segments),
        )
        .await
    }

    async fn validate_staged_segments(
        &self,
        handles: &[StateHandle],
        cancellation: &CancellationToken,
    ) -> Result<()> {
        for handle in handles {
            owner_settled(
                cancellation,
                "state-stage-validate",
                self.lineage.validate_segment(handle),
            )
            .await?;
        }
        Ok(())
    }

    async fn publish_staged_segments(
        &self,
        handles: &[StateHandle],
        cancellation: &CancellationToken,
    ) -> Result<()> {
        if handles.is_empty() {
            return Ok(());
        }
        owner_settled(
            cancellation,
            "state-stage-publish",
            self.lineage.publish_segments(handles),
        )
        .await?;
        let mut session = self.session_segments.lock();
        for handle in handles {
            session.carried.insert(
                (
                    handle.operator_id().to_string(),
                    handle.segment_id().to_string(),
                ),
                handle.clone(),
            );
            session.verified.insert(handle.clone());
        }
        Ok(())
    }

    pub(crate) async fn load_operator_state(
        &self,
        operator_id: &str,
        entry: &OperatorManifestEntry,
    ) -> Result<OperatorStateSnapshot> {
        self.load_operator_state_cancellable(operator_id, entry, &CancellationToken::new())
            .await
    }

    pub(crate) async fn pin_working_state(
        &self,
        owner_id: &str,
        handles: &[StateHandle],
    ) -> Result<Option<Arc<WorkingStatePins>>> {
        let _guard = self.operation.lock().await;
        for handle in handles {
            handle.validate_owner(owner_id)?;
        }
        WorkingStatePins::acquire(self.session_segments.clone(), self.lineage.clone(), handles)
    }

    pub(crate) async fn load_source_history(&self, handle: &StateHandle) -> Result<Vec<u8>> {
        self.lineage.load_segment(handle).await
    }

    pub(crate) async fn native_load_guard(
        &self,
        mut check: impl FnMut() -> Result<()> + Send,
    ) -> Result<OwnedMutexGuard<()>> {
        let acquired = self.operation.clone().lock_owned();
        tokio::pin!(acquired);
        loop {
            check()?;
            tokio::select! {
                guard = &mut acquired => return Ok(guard),
                () = tokio::time::sleep(std::time::Duration::from_millis(10)) => {},
            }
        }
    }

    pub(crate) async fn load_operator_state_cancellable(
        &self,
        operator_id: &str,
        entry: &OperatorManifestEntry,
        cancellation: &CancellationToken,
    ) -> Result<OperatorStateSnapshot> {
        let _guard = owner_settled(cancellation, "state-load-lock", async {
            Ok(self.operation.lock().await)
        })
        .await?;
        #[cfg(test)]
        self.settle_operation_hook(ManifestOperationPoint::Load, cancellation)
            .await?;
        let mut segment_ids = BTreeSet::new();
        for handle in &entry.segments {
            handle.validate_owner(operator_id)?;
            if !segment_ids.insert(handle.segment_id()) {
                return Err(CalcFlowError::CheckpointMismatch {
                    message: format!(
                        "operator {operator_id:?} repeats state segment {:?}",
                        handle.segment_id()
                    ),
                });
            }
        }
        let mut segments = BTreeMap::new();
        for handle in &entry.segments {
            let bytes = owner_settled(
                cancellation,
                "state-load-segment",
                self.lineage.load_segment(handle),
            )
            .await?;
            segments.insert(
                handle.segment_id().into(),
                StateSegment::from_validated(bytes, handle.sha256().into()),
            );
        }
        Ok(OperatorStateSnapshot {
            inline_metadata: entry.inline_metadata.clone(),
            segments,
        })
    }

    pub(crate) async fn load_operator_state_prepaid_local(
        &self,
        operator_id: &str,
        entry: &OperatorManifestEntry,
        cancellation: &CancellationToken,
        reader: &super::LocalStateLineageBackend,
        credit: Arc<datafusion::execution::memory_pool::MemoryReservation>,
    ) -> Result<OperatorStateSnapshot> {
        let _guard = owner_settled(cancellation, "state-load-lock", async {
            Ok(self.operation.lock().await)
        })
        .await?;
        #[cfg(test)]
        self.settle_operation_hook(ManifestOperationPoint::Load, cancellation)
            .await?;
        let mut segments = BTreeMap::new();
        for handle in &entry.segments {
            handle.validate_owner(operator_id)?;
            let bytes = owner_settled(
                cancellation,
                "state-load-segment",
                reader.load_segment_prepaid(handle, credit.clone()),
            )
            .await?;
            if segments
                .insert(
                    handle.segment_id().into(),
                    bytes.into_segment(handle.sha256().into()),
                )
                .is_some()
            {
                return Err(CalcFlowError::CheckpointMismatch {
                    message: format!(
                        "operator {operator_id:?} repeats state segment {:?}",
                        handle.segment_id()
                    ),
                });
            }
        }
        Ok(OperatorStateSnapshot {
            inline_metadata: entry.inline_metadata.clone(),
            segments,
        })
    }

    pub(crate) async fn load_sink_segments_cancellable(
        &self,
        sink_id: &str,
        handles: &[StateHandle],
        cancellation: &CancellationToken,
    ) -> Result<BTreeMap<String, Vec<u8>>> {
        let _guard = owner_settled(cancellation, "sink-state-load-lock", async {
            Ok(self.operation.lock().await)
        })
        .await?;
        let mut segments = BTreeMap::new();
        for handle in handles {
            handle.validate_owner(sink_id)?;
            let bytes = owner_settled(
                cancellation,
                "sink-state-load-segment",
                self.lineage.load_segment(handle),
            )
            .await?;
            if segments.insert(handle.segment_id().into(), bytes).is_some() {
                return Err(CalcFlowError::CheckpointMismatch {
                    message: format!(
                        "sink {sink_id:?} repeats state segment {:?}",
                        handle.segment_id()
                    ),
                });
            }
        }
        Ok(segments)
    }

    pub(crate) async fn select_latest(
        &self,
        identity: &PreparedManifestIdentity,
    ) -> Result<Option<SelectedManifest>> {
        self.select_latest_cancellable(identity, &CancellationToken::new())
            .await
    }

    pub(crate) async fn select_latest_cancellable(
        &self,
        identity: &PreparedManifestIdentity,
        cancellation: &CancellationToken,
    ) -> Result<Option<SelectedManifest>> {
        self.select_latest_native_cancellable(identity, cancellation)
            .await
            .map_err(NativeRecoveryError::into_error)
    }

    pub(crate) async fn select_latest_native_cancellable(
        &self,
        identity: &PreparedManifestIdentity,
        cancellation: &CancellationToken,
    ) -> std::result::Result<Option<SelectedManifest>, NativeRecoveryError> {
        let guard = self
            .operation(cancellation, "manifest-select-lock")
            .await
            .map_err(|error| self.operation_failure(error))?;
        #[cfg(test)]
        self.settle_operation_hook(ManifestOperationPoint::Select, cancellation)
            .await?;
        let root = self.manifest_root.clone();
        let candidates = manifest_candidates(root, "manifest-select-list", cancellation).await?;
        let mut latest = None;
        for candidate in candidates {
            // Native payload bytes are admitted by the certified recovery path.
            let manifest = self
                .load_candidate_manifest(
                    &candidate,
                    identity,
                    &native::CandidateRead {
                        name: "manifest-select",
                        session: None,
                        cancellation,
                        operation: &guard,
                        validation: native::Validation::Recovery,
                    },
                )
                .await?;
            let expectation = identity.expectation(candidate.epoch);
            let handles = self.verified_manifest_handles(&manifest);
            self.session_segments.lock().verified.extend(handles);
            latest = Some(SelectedManifest {
                validation: ManifestValidation {
                    runtime_config_changed: manifest.runtime_config_changed(&expectation),
                },
                next_epoch: candidate.epoch.next()?,
                manifest,
            });
        }
        Ok(latest)
    }

    pub(crate) async fn retain(
        &self,
        identity: &PreparedManifestIdentity,
        in_flight: Option<&CheckpointManifest>,
    ) -> Result<RetentionReport> {
        self.retain_cancellable(identity, in_flight, &CancellationToken::new())
            .await
    }

    pub(crate) async fn retain_cancellable(
        &self,
        identity: &PreparedManifestIdentity,
        in_flight: Option<&CheckpointManifest>,
        cancellation: &CancellationToken,
    ) -> Result<RetentionReport> {
        self.retain_native_cancellable(identity, in_flight, cancellation)
            .await
            .map_err(NativeRecoveryError::into_error)
    }

    pub(crate) async fn retain_native_cancellable(
        &self,
        identity: &PreparedManifestIdentity,
        in_flight: Option<&CheckpointManifest>,
        cancellation: &CancellationToken,
    ) -> std::result::Result<RetentionReport, NativeRecoveryError> {
        let guard = self
            .operation(cancellation, "manifest-retain-lock")
            .await
            .map_err(|error| self.operation_failure(error))?;
        #[cfg(test)]
        self.settle_operation_hook(ManifestOperationPoint::Retain, cancellation)
            .await?;
        self.retain_locked(identity, in_flight, cancellation, &guard)
            .await
    }

    async fn retain_locked(
        &self,
        identity: &PreparedManifestIdentity,
        in_flight: Option<&CheckpointManifest>,
        cancellation: &CancellationToken,
        guard: &native::Operation<'_>,
    ) -> std::result::Result<RetentionReport, NativeRecoveryError> {
        let root = self.manifest_root.clone();
        let candidates = manifest_candidates(root, "manifest-retain-list", cancellation).await?;
        let manifests = self
            .load_retention_manifests(candidates, identity, cancellation, guard)
            .await?;
        let RetentionPlan {
            retained_manifests,
            removed_manifests,
            mut retained_handles,
            removals,
        } = retention_plan(&manifests, self.retained_epochs, in_flight);
        retained_handles.extend(self.session_segments.lock().working.keys().cloned());
        retained_handles.sort_unstable();
        retained_handles.dedup();
        let root = self.manifest_root.clone();
        owner_settled(
            cancellation,
            "manifest-retain-remove",
            worker(move || remove_manifest_files(&root, &removals)),
        )
        .await?;
        #[cfg(test)]
        self.inject_fault(ManifestTransactionFaultPoint::Compaction)?;
        {
            let mut session = self.session_segments.lock();
            session
                .carried
                .retain(|_, handle| retained_handles.binary_search(handle).is_ok());
            session
                .verified
                .retain(|handle| retained_handles.binary_search(handle).is_ok());
        }
        let removed_orphan_segments = owner_settled(
            cancellation,
            "manifest-retain-orphans",
            self.lineage.collect_orphans(&retained_handles),
        )
        .await?;
        Ok(RetentionReport {
            retained_manifests,
            removed_manifests,
            removed_orphan_segments,
        })
    }

    async fn load_retention_manifests(
        &self,
        candidates: Vec<ManifestCandidate>,
        identity: &PreparedManifestIdentity,
        cancellation: &CancellationToken,
        guard: &native::Operation<'_>,
    ) -> std::result::Result<Vec<(ManifestCandidate, CheckpointManifest)>, NativeRecoveryError>
    {
        let mut manifests = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            let manifest = self
                .load_candidate_manifest(
                    &candidate,
                    identity,
                    &native::CandidateRead {
                        name: "manifest-retain",
                        session: Some(&self.session_segments),
                        cancellation,
                        operation: guard,
                        validation: native::Validation::Maintenance,
                    },
                )
                .await?;
            manifests.push((candidate, manifest));
        }
        Ok(manifests)
    }

    async fn load_candidate_manifest(
        &self,
        candidate: &ManifestCandidate,
        identity: &PreparedManifestIdentity,
        read: &native::CandidateRead<'_, '_>,
    ) -> std::result::Result<CheckpointManifest, NativeRecoveryError> {
        let cancellation = read.cancellation;
        let operation = read.name;
        let bytes = owner_settled(cancellation, &format!("{operation}-read"), async {
            tokio::fs::read(&candidate.path)
                .await
                .map_err(|source| io_error(&candidate.path, source))
        })
        .await?;
        let manifest = owner_settled(
            cancellation,
            &format!("{operation}-decode"),
            worker(move || CheckpointManifest::from_bytes(&bytes)),
        )
        .await?;
        validate_candidate_epoch(candidate, &manifest)?;
        manifest.validate(&identity.expectation(candidate.epoch))?;
        self.native_admission(&manifest, read.validation)?;
        self.validate_candidate_segments(&manifest, read).await?;
        Ok(manifest)
    }

    #[cfg(test)]
    fn manifest_path(&self, epoch: Epoch) -> PathBuf {
        manifest_path(&self.manifest_root, epoch)
    }
}

struct RetentionPlan {
    retained_manifests: usize,
    removed_manifests: usize,
    retained_handles: Vec<StateHandle>,
    removals: Vec<PathBuf>,
}

fn retention_plan(
    manifests: &[(ManifestCandidate, CheckpointManifest)],
    retained_epochs: usize,
    in_flight: Option<&CheckpointManifest>,
) -> RetentionPlan {
    let removed_manifests = manifests.len().saturating_sub(retained_epochs);
    let retained = &manifests[removed_manifests..];
    let mut retained_handles = BTreeSet::new();
    for (_, manifest) in retained {
        collect_manifest_handles(manifest, &mut retained_handles);
    }
    if let Some(manifest) = in_flight {
        collect_manifest_handles(manifest, &mut retained_handles);
    }
    let removals = manifests[..removed_manifests]
        .iter()
        .map(|(candidate, _)| candidate.path.clone())
        .collect();
    RetentionPlan {
        retained_manifests: retained.len(),
        removed_manifests,
        retained_handles: retained_handles.into_iter().collect(),
        removals,
    }
}

fn validate_retained_epochs(retained_epochs: usize) -> Result<()> {
    if retained_epochs == 0 {
        Err(CalcFlowError::InvalidArgument {
            field: "retained_epochs".into(),
            message: "must be positive".into(),
        })
    } else {
        Ok(())
    }
}

async fn create_manifest_root(requested: &Path, cancellation: &CancellationToken) -> Result<()> {
    owner_settled(cancellation, "manifest-open-create", async {
        tokio::fs::create_dir_all(requested)
            .await
            .map_err(|source| io_error(requested, source))
    })
    .await
}

async fn validate_and_canonicalize_root(
    requested: PathBuf,
    cancellation: &CancellationToken,
) -> Result<PathBuf> {
    let checked = requested.clone();
    owner_settled(
        cancellation,
        "manifest-open-validate",
        worker(move || validate_directory(&checked)),
    )
    .await?;
    owner_settled(cancellation, "manifest-open-canonicalize", async {
        tokio::fs::canonicalize(&requested)
            .await
            .map_err(|source| io_error(&requested, source))
    })
    .await
}

async fn manifest_candidates(
    root: PathBuf,
    operation: &str,
    cancellation: &CancellationToken,
) -> Result<Vec<ManifestCandidate>> {
    owner_settled(
        cancellation,
        operation,
        worker(move || list_manifest_candidates(&root)),
    )
    .await
}

fn validate_candidate_epoch(
    candidate: &ManifestCandidate,
    manifest: &CheckpointManifest,
) -> Result<()> {
    if manifest.epoch() == candidate.epoch {
        Ok(())
    } else {
        Err(CalcFlowError::CheckpointMismatch {
            message: format!(
                "manifest file epoch {} does not match document epoch {}",
                candidate.epoch.as_u64(),
                manifest.epoch().as_u64()
            ),
        })
    }
}

fn digest(bytes: impl AsRef<[u8]>) -> String {
    hex::encode(Sha256::digest(bytes.as_ref()))
}

struct ManifestCandidate {
    epoch: Epoch,
    path: PathBuf,
}

async fn validate_manifest_segments(
    lineage: &dyn StateLineageBackend,
    manifest: &CheckpointManifest,
    session: Option<&parking_lot::Mutex<SessionSegments>>,
) -> Result<()> {
    validate_manifest_segments_scoped(lineage, manifest, session, None).await
}
async fn validate_manifest_segments_scoped(
    lineage: &dyn StateLineageBackend,
    manifest: &CheckpointManifest,
    session: Option<&parking_lot::Mutex<SessionSegments>>,
    native: Option<&crate::array::NativeSequenceInventory>,
) -> Result<()> {
    validate_source_segments(lineage, manifest, session)?;
    validate_operator_segments(lineage, manifest, session, native).await?;
    validate_sink_segments(lineage, manifest, session).await
}
fn session_verified(
    session: Option<&parking_lot::Mutex<SessionSegments>>,
    handle: &StateHandle,
) -> bool {
    session.is_some_and(|state| state.lock().verified.contains(handle))
}
fn validate_source_segments(
    _lineage: &dyn StateLineageBackend,
    manifest: &CheckpointManifest,
    _session: Option<&parking_lot::Mutex<SessionSegments>>,
) -> Result<()> {
    for source in manifest.sources().values() {
        if source.history.is_some() {
            return Err(CalcFlowError::CheckpointMismatch {
                message: "legacy source history is not restorable; start a new lineage".into(),
            });
        }
    }
    Ok(())
}
async fn validate_operator_segments(
    lineage: &dyn StateLineageBackend,
    manifest: &CheckpointManifest,
    session: Option<&parking_lot::Mutex<SessionSegments>>,
    native: Option<&crate::array::NativeSequenceInventory>,
) -> Result<()> {
    for (node, entry) in manifest.operators() {
        if native.is_some_and(|inventory| inventory.contains(node)) {
            continue;
        }
        for handle in &entry.segments {
            if !session_verified(session, handle) {
                lineage.load_segment(handle).await?;
            }
        }
    }
    Ok(())
}
async fn validate_sink_segments(
    lineage: &dyn StateLineageBackend,
    manifest: &CheckpointManifest,
    session: Option<&parking_lot::Mutex<SessionSegments>>,
) -> Result<()> {
    for sink in manifest.sinks().values() {
        for handle in &sink.segments {
            if !session_verified(session, handle) {
                lineage.load_segment(handle).await?;
            }
        }
    }
    Ok(())
}

fn collect_manifest_handles(manifest: &CheckpointManifest, retained: &mut BTreeSet<StateHandle>) {
    retained.extend(manifest_handles(manifest).cloned());
}

fn manifest_handles(manifest: &CheckpointManifest) -> impl Iterator<Item = &StateHandle> {
    std::iter::empty::<&StateHandle>()
        .chain(
            manifest
                .operators()
                .values()
                .flat_map(|operator| &operator.segments),
        )
        .chain(manifest.sinks().values().flat_map(|sink| &sink.segments))
}

fn list_manifest_candidates(root: &Path) -> Result<Vec<ManifestCandidate>> {
    validate_directory(root)?;
    let (mut candidates, temporaries) = collect_manifest_entries(root)?;
    remove_manifest_temporaries(root, &temporaries)?;
    candidates.sort_by_key(|candidate| candidate.epoch);
    Ok(candidates)
}

fn collect_manifest_entries(root: &Path) -> Result<(Vec<ManifestCandidate>, Vec<PathBuf>)> {
    let mut candidates = Vec::new();
    let mut temporaries = Vec::new();
    let mut entry_count = 0_usize;
    for entry in std::fs::read_dir(root).map_err(|source| io_error(root, source))? {
        let entry = entry.map_err(|source| io_error(root, source))?;
        entry_count = bounded_manifest_entry_count(entry_count)?;
        match classify_manifest_entry(&entry)? {
            ManifestDirectoryEntry::Candidate(candidate) => candidates.push(candidate),
            ManifestDirectoryEntry::Temporary(path) => temporaries.push(path),
        }
    }
    Ok((candidates, temporaries))
}

enum ManifestDirectoryEntry {
    Candidate(ManifestCandidate),
    Temporary(PathBuf),
}

fn bounded_manifest_entry_count(current: usize) -> Result<usize> {
    let count = current
        .checked_add(1)
        .ok_or_else(|| format_error("manifest directory entry count overflowed usize".into()))?;
    if count > MAX_MANIFEST_ENTRIES {
        Err(format_error(format!(
            "manifest directory entry count exceeds {MAX_MANIFEST_ENTRIES}"
        )))
    } else {
        Ok(count)
    }
}

fn classify_manifest_entry(entry: &std::fs::DirEntry) -> Result<ManifestDirectoryEntry> {
    let path = entry.path();
    let metadata = std::fs::symlink_metadata(&path).map_err(|source| io_error(&path, source))?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(format_error(format!(
            "manifest entry {} is not a regular file",
            path.display()
        )));
    }
    let name = entry
        .file_name()
        .into_string()
        .map_err(|_| format_error("manifest file name is not UTF-8".into()))?;
    if name.starts_with(".tmp") {
        Ok(ManifestDirectoryEntry::Temporary(path))
    } else {
        Ok(ManifestDirectoryEntry::Candidate(ManifestCandidate {
            epoch: parse_manifest_name(&name)?,
            path,
        }))
    }
}

fn parse_manifest_name(name: &str) -> Result<Epoch> {
    let value = name
        .strip_prefix("manifest-")
        .and_then(|value| value.strip_suffix(".json"))
        .filter(|value| value.len() == 20 && value.bytes().all(|byte| byte.is_ascii_digit()))
        .and_then(|value| value.parse::<u64>().ok())
        .and_then(Epoch::new);
    value.ok_or_else(|| format_error(format!("unexpected manifest file {name:?}")))
}

fn manifest_path(root: &Path, epoch: Epoch) -> PathBuf {
    root.join(format!("manifest-{:020}.json", epoch.as_u64()))
}

fn publish_manifest(
    root: &Path,
    epoch: Epoch,
    bytes: &[u8],
    #[cfg(test)] fault_hook: Option<&ManifestTransactionFaultHook>,
    #[cfg(all(test, unix))] real_parent_sync_failure: bool,
    #[cfg(all(test, unix))] real_parent_sync_failure_probe: Option<
        &ManifestParentSyncOsFailureProbe,
    >,
) -> Result<ManifestPublication> {
    validate_directory(root)?;
    let destination = manifest_path(root, epoch);
    if let Some(publication) = existing_manifest_publication(&destination, epoch, bytes)? {
        return Ok(publication);
    }
    let mut parent_synced = false;
    let publication = catch_unwind(AssertUnwindSafe(|| {
        install_manifest(
            root,
            &destination,
            bytes,
            &mut parent_synced,
            #[cfg(test)]
            fault_hook,
            #[cfg(all(test, unix))]
            real_parent_sync_failure,
            #[cfg(all(test, unix))]
            real_parent_sync_failure_probe,
        )
    }));
    match publication {
        Ok(Ok(())) => Ok(ManifestPublication::Durable),
        Ok(Err(error)) => classify_failed_publication(&destination, bytes, parent_synced, error),
        Err(payload) => classify_failed_publication(
            &destination,
            bytes,
            parent_synced,
            CalcFlowError::Internal {
                message: format!(
                    "manifest filesystem worker panicked: {}",
                    panic_payload_message(payload.as_ref())
                ),
            },
        ),
    }
}

fn existing_manifest_publication(
    destination: &Path,
    epoch: Epoch,
    bytes: &[u8],
) -> Result<Option<ManifestPublication>> {
    let Ok(metadata) = std::fs::symlink_metadata(destination) else {
        return Ok(None);
    };
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(format_error(format!(
            "manifest entry {} is not a regular file",
            destination.display()
        )));
    }
    let existing = std::fs::read(destination).map_err(|source| io_error(destination, source))?;
    if existing == bytes {
        Ok(Some(ManifestPublication::Durable))
    } else {
        Err(CalcFlowError::Conflict {
            resource: "checkpoint manifest".into(),
            key: epoch.as_u64().to_string(),
        })
    }
}

fn install_manifest(
    root: &Path,
    destination: &Path,
    bytes: &[u8],
    parent_synced: &mut bool,
    #[cfg(test)] fault_hook: Option<&ManifestTransactionFaultHook>,
    #[cfg(all(test, unix))] real_parent_sync_failure: bool,
    #[cfg(all(test, unix))] real_parent_sync_failure_probe: Option<
        &ManifestParentSyncOsFailureProbe,
    >,
) -> Result<()> {
    let temporary = write_manifest_temporary(
        root,
        bytes,
        #[cfg(test)]
        fault_hook,
    )?;
    persist_manifest_temporary(
        temporary,
        destination,
        #[cfg(test)]
        fault_hook,
    )?;
    sync_manifest_root(
        root,
        parent_synced,
        #[cfg(test)]
        fault_hook,
        #[cfg(all(test, unix))]
        real_parent_sync_failure,
        #[cfg(all(test, unix))]
        real_parent_sync_failure_probe,
    )
}

fn write_manifest_temporary(
    root: &Path,
    bytes: &[u8],
    #[cfg(test)] fault_hook: Option<&ManifestTransactionFaultHook>,
) -> Result<tempfile::NamedTempFile> {
    let mut temporary =
        tempfile::NamedTempFile::new_in(root).map_err(|source| io_error(root, source))?;
    temporary
        .write_all(bytes)
        .map_err(|source| io_error(temporary.path(), source))?;
    temporary
        .flush()
        .map_err(|source| io_error(temporary.path(), source))?;
    temporary
        .as_file()
        .sync_all()
        .map_err(|source| io_error(temporary.path(), source))?;
    #[cfg(test)]
    if let Some(hook) = fault_hook {
        hook(ManifestTransactionFaultPoint::ManifestWrite)?;
    }
    Ok(temporary)
}

fn persist_manifest_temporary(
    temporary: tempfile::NamedTempFile,
    destination: &Path,
    #[cfg(test)] fault_hook: Option<&ManifestTransactionFaultHook>,
) -> Result<()> {
    temporary
        .persist_noclobber(destination)
        .map_err(|error| io_error(destination, error.error))?;
    #[cfg(test)]
    if let Some(hook) = fault_hook {
        hook(ManifestTransactionFaultPoint::ManifestRename)?;
    }
    Ok(())
}

fn sync_manifest_root(
    root: &Path,
    parent_synced: &mut bool,
    #[cfg(test)] fault_hook: Option<&ManifestTransactionFaultHook>,
    #[cfg(all(test, unix))] real_parent_sync_failure: bool,
    #[cfg(all(test, unix))] real_parent_sync_failure_probe: Option<
        &ManifestParentSyncOsFailureProbe,
    >,
) -> Result<()> {
    #[cfg(all(test, unix))]
    if real_parent_sync_failure {
        let sync_result = sync_directory_with_permission_failure(
            root,
            parent_synced,
            real_parent_sync_failure_probe
                .expect("real parent sync failure requires an OS failure probe"),
        );
        if let Some(hook) = fault_hook {
            let hook_result = hook(ManifestTransactionFaultPoint::ManifestParentSync);
            if sync_result.is_ok() {
                hook_result?;
            }
        }
        return sync_result;
    }
    sync_directory(root)?;
    *parent_synced = true;
    #[cfg(test)]
    if let Some(hook) = fault_hook {
        hook(ManifestTransactionFaultPoint::ManifestParentSync)?;
    }
    Ok(())
}

#[cfg(all(test, unix))]
fn record_real_parent_sync_attempt(
    sync_result: Result<()>,
    parent_synced: &mut bool,
    probe: &ManifestParentSyncOsFailureProbe,
) -> Result<()> {
    match sync_result {
        Ok(()) => {
            *parent_synced = true;
            Ok(())
        }
        Err(error) => {
            probe.record();
            Err(error)
        }
    }
}

#[cfg(all(test, unix))]
pub(crate) fn parent_sync_permission_failure_supported_for_test(root: &Path) -> Result<bool> {
    use std::os::unix::fs::PermissionsExt as _;

    let probe = tempfile::Builder::new()
        .prefix("parent-sync-permission-probe-")
        .tempdir_in(root)
        .map_err(|source| io_error(root, source))?;
    let permissions = std::fs::metadata(probe.path())
        .map_err(|source| io_error(probe.path(), source))?
        .permissions();
    let mut restricted = permissions.clone();
    restricted.set_mode(0o111);
    std::fs::set_permissions(probe.path(), restricted)
        .map_err(|source| io_error(probe.path(), source))?;
    let probe_open = File::open(probe.path());
    std::fs::set_permissions(probe.path(), permissions)
        .map_err(|source| io_error(probe.path(), source))?;
    match probe_open {
        Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied => Ok(true),
        Ok(_) => Ok(false),
        Err(source) => Err(io_error(probe.path(), source)),
    }
}

#[cfg(all(test, unix))]
fn sync_directory_with_permission_failure(
    directory: &Path,
    parent_synced: &mut bool,
    probe: &ManifestParentSyncOsFailureProbe,
) -> Result<()> {
    use std::os::unix::fs::PermissionsExt as _;

    let permissions = std::fs::metadata(directory)
        .map_err(|source| io_error(directory, source))?
        .permissions();
    let mut restricted = permissions.clone();
    restricted.set_mode(0o111);
    std::fs::set_permissions(directory, restricted)
        .map_err(|source| io_error(directory, source))?;
    let sync_result =
        record_real_parent_sync_attempt(sync_directory(directory), parent_synced, probe);
    let restore_result = std::fs::set_permissions(directory, permissions)
        .map_err(|source| io_error(directory, source));
    match (sync_result, restore_result) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(error), Ok(())) | (_, Err(error)) => Err(error),
    }
}

fn classify_failed_publication(
    destination: &Path,
    expected_bytes: &[u8],
    parent_synced: bool,
    error: CalcFlowError,
) -> Result<ManifestPublication> {
    match std::fs::read(destination) {
        Ok(actual_bytes) if actual_bytes == expected_bytes => Ok(ManifestPublication::Installed {
            parent_synced,
            error,
        }),
        Ok(_) => Ok(ManifestPublication::Installed {
            parent_synced: false,
            error: CalcFlowError::Conflict {
                resource: "checkpoint manifest".into(),
                key: destination.display().to_string(),
            },
        }),
        Err(source) if source.kind() == std::io::ErrorKind::NotFound => Err(error),
        Err(source) => Ok(ManifestPublication::Installed {
            parent_synced: false,
            error: io_error(destination, source),
        }),
    }
}

fn panic_payload_message(payload: &(dyn Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-string panic payload")
}

fn remove_manifest_files(root: &Path, removals: &[PathBuf]) -> Result<()> {
    validate_directory(root)?;
    for path in removals {
        remove_manifest_file(root, path)?;
    }
    if !removals.is_empty() {
        sync_directory(root)?;
    }
    Ok(())
}

fn remove_manifest_file(root: &Path, path: &Path) -> Result<()> {
    if path.parent() != Some(root) {
        return Err(format_error(
            "manifest removal escaped the managed root".into(),
        ));
    }
    validate_manifest_regular_file(path, "manifest entry")?;
    parse_manifest_name(
        path.file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| format_error("manifest file name is not UTF-8".into()))?,
    )?;
    std::fs::remove_file(path).map_err(|source| io_error(path, source))
}

fn remove_manifest_temporaries(root: &Path, temporaries: &[PathBuf]) -> Result<()> {
    validate_directory(root)?;
    for path in temporaries {
        remove_manifest_temporary(root, path)?;
    }
    if !temporaries.is_empty() {
        sync_directory(root)?;
    }
    Ok(())
}

fn remove_manifest_temporary(root: &Path, path: &Path) -> Result<()> {
    if path.parent() != Some(root) {
        return Err(format_error(
            "manifest temporary removal escaped the managed root".into(),
        ));
    }
    validate_manifest_regular_file(path, "manifest temporary")?;
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| format_error("manifest temporary name is not UTF-8".into()))?;
    if !name.starts_with(".tmp") {
        return Err(format_error(format!(
            "unexpected manifest temporary file {name:?}"
        )));
    }
    std::fs::remove_file(path).map_err(|source| io_error(path, source))
}

fn validate_manifest_regular_file(path: &Path, label: &str) -> Result<()> {
    let metadata = std::fs::symlink_metadata(path).map_err(|source| io_error(path, source))?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        Err(format_error(format!(
            "{label} {} is not a regular file",
            path.display()
        )))
    } else {
        Ok(())
    }
}

fn validate_directory(path: &Path) -> Result<()> {
    let metadata = std::fs::symlink_metadata(path).map_err(|source| io_error(path, source))?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        Err(format_error(format!(
            "manifest root {} is not a directory",
            path.display()
        )))
    } else {
        Ok(())
    }
}

#[cfg(unix)]
fn sync_directory(directory: &Path) -> Result<()> {
    File::open(directory)
        .and_then(|file| file.sync_all())
        .map_err(|source| io_error(directory, source))
}

#[cfg(not(unix))]
#[cfg_attr(
    not(unix),
    allow(
        clippy::unnecessary_wraps,
        reason = "non-unix stub keeps the unix fallible signature so call sites stay platform-agnostic"
    )
)]
fn sync_directory(_directory: &Path) -> Result<()> {
    // Non-Unix targets lack a portable directory fsync. Managed crash
    // durability is documented as Unix-only; file contents are still synced.
    Ok(())
}

async fn worker<T: Send + 'static>(
    operation: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<T> {
    tokio::task::spawn_blocking(operation)
        .await
        .map_err(|error| CalcFlowError::Internal {
            message: format!("manifest filesystem worker failed: {error}"),
        })?
}

async fn owner_settled<T>(
    cancellation: &CancellationToken,
    operation: &str,
    future: impl Future<Output = Result<T>>,
) -> Result<T> {
    if cancellation.is_cancelled() {
        return Err(cancellation_error(operation));
    }
    tokio::pin!(future);
    tokio::select! {
        biased;
        () = cancellation.cancelled() => {
            let _ = future.await;
            Err(cancellation_error(operation))
        }
        result = &mut future => result,
    }
}

async fn owner_settled_publication(
    cancellation: &CancellationToken,
    future: impl Future<Output = Result<ManifestPublication>>,
) -> Result<ManifestPublication> {
    if cancellation.is_cancelled() {
        return Err(cancellation_error("manifest-publish"));
    }
    tokio::pin!(future);
    tokio::select! {
        biased;
        () = cancellation.cancelled() => match future.await {
            Ok(publication) => Ok(publication),
            Err(_) => Err(cancellation_error("manifest-publish")),
        },
        result = &mut future => result,
    }
}

fn cancellation_error(operation: &str) -> CalcFlowError {
    CalcFlowError::Cancelled {
        run_id: format!("checkpoint:{operation}"),
    }
}

fn format_error(message: String) -> CalcFlowError {
    CalcFlowError::Format { message }
}

fn io_error(path: &Path, source: std::io::Error) -> CalcFlowError {
    CalcFlowError::Io {
        path: path.display().to_string(),
        source,
    }
}

#[cfg(test)]
mod tests {
    mod publication;
    mod source_history;

    use std::{
        collections::{BTreeMap, BTreeSet},
        path::Path,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use chrono::{TimeZone, Utc};
    use tempfile::TempDir;

    use super::{
        ManifestOperationPoint, ManifestPublication, ManifestTransaction,
        ManifestTransactionFaultPoint, PreparedEpochManifest, PreparedManifestIdentity,
    };
    use crate::{
        CalcFlowError, CheckpointManifest, CheckpointManifestFields, Epoch, LocalStateBackend,
        OperatorManifestEntry, OperatorStateSnapshot, RecoveryStatus, StateBackend, StateHandle,
        StateLineageBackend, StateLineageKey, StateSegment,
    };

    const PIPELINE_FINGERPRINT: &str =
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const RUNTIME_CONFIG_HASH: &str =
        "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";

    #[test]
    fn unreadable_post_rename_destination_requires_preservation() {
        let directory = TempDir::new().unwrap();
        let publication = super::classify_failed_publication(
            directory.path(),
            b"expected",
            false,
            CalcFlowError::Internal {
                message: "rename result unknown".into(),
            },
        )
        .unwrap();
        assert!(matches!(
            publication,
            ManifestPublication::Installed {
                parent_synced: false,
                ..
            }
        ));
    }

    #[test]
    fn mismatched_post_rename_destination_requires_preservation() {
        let directory = TempDir::new().unwrap();
        let destination = directory.path().join("manifest.json");
        std::fs::write(&destination, b"different").unwrap();
        let publication = super::classify_failed_publication(
            &destination,
            b"expected",
            false,
            CalcFlowError::Internal {
                message: "rename result unknown".into(),
            },
        )
        .unwrap();
        assert!(matches!(
            publication,
            ManifestPublication::Installed {
                parent_synced: false,
                error: CalcFlowError::Conflict { .. },
            }
        ));
    }

    #[cfg(unix)]
    #[test]
    fn successful_real_parent_sync_is_recorded_before_fallback_fault() {
        let mut parent_synced = false;
        let probe = super::ManifestParentSyncOsFailureProbe::default();

        super::record_real_parent_sync_attempt(Ok(()), &mut parent_synced, &probe).unwrap();

        assert!(parent_synced);
        assert_eq!(probe.count(), 0);
    }

    fn manifest(epoch: Epoch) -> CheckpointManifest {
        CheckpointManifest::new(CheckpointManifestFields {
            pipeline_name: "orders".into(),
            pipeline_fingerprint: PIPELINE_FINGERPRINT.into(),
            runtime_config_hash: RUNTIME_CONFIG_HASH.into(),
            epoch,
            created_at: Utc.with_ymd_and_hms(2026, 8, 9, 8, 0, 0).unwrap(),
            recovery_status: RecoveryStatus::Final,
            sources: BTreeMap::new(),
            operators: BTreeMap::new(),
            sinks: BTreeMap::new(),
            static_inputs: BTreeMap::new(),
        })
        .unwrap()
    }

    fn identity() -> PreparedManifestIdentity {
        PreparedManifestIdentity {
            pipeline_name: "orders".into(),
            pipeline_fingerprint: PIPELINE_FINGERPRINT.into(),
            runtime_config_hash: RUNTIME_CONFIG_HASH.into(),
            source_ids: BTreeSet::default(),
            operator_ids: BTreeSet::default(),
            sink_ids: BTreeSet::default(),
            static_inputs: BTreeMap::new(),
        }
    }

    fn manifest_with_operator_segments(
        epoch: Epoch,
        segments: Vec<StateHandle>,
    ) -> CheckpointManifest {
        CheckpointManifest::new(CheckpointManifestFields {
            pipeline_name: "orders".into(),
            pipeline_fingerprint: PIPELINE_FINGERPRINT.into(),
            runtime_config_hash: RUNTIME_CONFIG_HASH.into(),
            epoch,
            created_at: Utc.with_ymd_and_hms(2026, 8, 9, 8, 0, 0).unwrap(),
            recovery_status: RecoveryStatus::Final,
            sources: BTreeMap::new(),
            operators: BTreeMap::from([(
                "window".into(),
                OperatorManifestEntry {
                    progress: BTreeMap::new(),
                    inline_metadata: BTreeMap::new(),
                    segments,
                },
            )]),
            sinks: BTreeMap::new(),
            static_inputs: BTreeMap::new(),
        })
        .unwrap()
    }

    fn identity_with_window() -> PreparedManifestIdentity {
        let mut prepared = identity();
        prepared.operator_ids.insert("window".into());
        prepared
    }

    fn fault_hook(
        selected: ManifestTransactionFaultPoint,
        triggers: Arc<AtomicUsize>,
    ) -> Arc<dyn Fn(ManifestTransactionFaultPoint) -> crate::Result<()> + Send + Sync> {
        Arc::new(move |point| {
            if point == selected {
                triggers.fetch_add(1, Ordering::SeqCst);
                return Err(CalcFlowError::Internal {
                    message: format!("transaction fault at {point:?}"),
                });
            }
            Ok(())
        })
    }

    #[tokio::test]
    async fn production_transaction_publishes_and_selects_one_complete_manifest() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let transaction =
            ManifestTransaction::open(lineage, &key, directory.path().join("manifests"), 2)
                .await
                .unwrap();

        transaction
            .publish(PreparedEpochManifest {
                manifest: manifest(Epoch::INITIAL),
                staged_segments: BTreeMap::new(),
            })
            .await
            .unwrap();
        let selected = transaction
            .select_latest(&identity())
            .await
            .unwrap()
            .unwrap();

        assert_eq!(selected.manifest.epoch(), Epoch::INITIAL);
        assert!(!selected.validation.runtime_config_changed);
        assert_eq!(selected.next_epoch, Epoch::INITIAL.next().unwrap());

        let mut changed = identity();
        changed.runtime_config_hash =
            "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210".into();
        let selected = transaction.select_latest(&changed).await.unwrap().unwrap();
        assert!(selected.validation.runtime_config_changed);
    }

    fn snapshot_with_segments(segments: &[(&str, &[u8])]) -> OperatorStateSnapshot {
        OperatorStateSnapshot {
            inline_metadata: BTreeMap::new(),
            segments: segments
                .iter()
                .map(|(segment_id, bytes)| {
                    ((*segment_id).into(), StateSegment::new(bytes.to_vec()))
                })
                .collect(),
        }
    }

    fn committed_file_count(root: &Path) -> usize {
        let mut count = 0;
        let mut stack = vec![root.to_path_buf()];
        while let Some(directory) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&directory) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else {
                    count += 1;
                }
            }
        }
        count
    }

    #[tokio::test]
    async fn carried_segments_reuse_committed_handles_without_restaging() {
        let directory = TempDir::new().unwrap();
        let state_root = directory.path().join("state");
        let backend = LocalStateBackend::new(&state_root).await.unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let transaction = ManifestTransaction::open(
            Arc::clone(&lineage),
            &key,
            directory.path().join("manifests"),
            2,
        )
        .await
        .unwrap();

        let first = transaction
            .stage_operator_state(
                "window",
                Epoch::INITIAL,
                snapshot_with_segments(&[("left-base", b"state-v1")]),
            )
            .await
            .unwrap();
        let second_epoch = Epoch::INITIAL.next().unwrap();
        let second = transaction
            .stage_operator_state(
                "window",
                second_epoch,
                snapshot_with_segments(&[("left-base", b"state-v1")]),
            )
            .await
            .unwrap();

        // Capture cost must stay independent of the retained payload (FR47):
        // unchanged carried content reuses its already-committed handle and is
        // never re-encoded, re-hashed, or rewritten at the new epoch.
        assert_eq!(first.segments, second.segments);
        assert_eq!(second.segments[0].epoch(), Epoch::INITIAL);
        assert_eq!(
            committed_file_count(&state_root.join("committed")),
            1,
            "carried content must not be rewritten"
        );

        let third_epoch = second_epoch.next().unwrap();
        let third = transaction
            .stage_operator_state(
                "window",
                third_epoch,
                snapshot_with_segments(&[("left-base", b"state-v2")]),
            )
            .await
            .unwrap();
        assert_eq!(third.segments[0].epoch(), third_epoch);
        assert_ne!(third.segments, second.segments);
        assert_eq!(committed_file_count(&state_root.join("committed")), 2);
    }

    #[tokio::test]
    async fn retry_after_staging_unpublished_segment_publishes_it() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let transaction = ManifestTransaction::open(
            Arc::clone(&lineage),
            &key,
            directory.path().join("manifests"),
            2,
        )
        .await
        .unwrap();
        let bytes = b"unpublished-state";
        let segment = StateSegment::new(bytes.to_vec());
        let (handle, needs_publication) = transaction
            .classify_state_segment(
                "window",
                Epoch::INITIAL,
                &super::digest("window"),
                "delta",
                &segment,
                &crate::CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(needs_publication, super::SegmentPublication::Staged);
        transaction
            .stage_new_segments(
                &[(&handle, segment.bytes())],
                &crate::CancellationToken::new(),
            )
            .await
            .unwrap();
        assert!(matches!(
            lineage.load_segment(&handle).await,
            Err(CalcFlowError::NotFound { .. })
        ));

        let staged = transaction
            .stage_operator_state(
                "window",
                Epoch::INITIAL,
                snapshot_with_segments(&[("delta", bytes)]),
            )
            .await
            .unwrap();
        assert_eq!(staged.segments, vec![handle.clone()]);
        assert_eq!(lineage.load_segment(&handle).await.unwrap(), bytes);
    }

    #[tokio::test]
    async fn load_accepts_segments_committed_at_earlier_epochs() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let transaction = ManifestTransaction::open(
            Arc::clone(&lineage),
            &key,
            directory.path().join("manifests"),
            2,
        )
        .await
        .unwrap();

        let base = transaction
            .stage_operator_state(
                "window",
                Epoch::INITIAL,
                snapshot_with_segments(&[("left-base", b"first")]),
            )
            .await
            .unwrap()
            .segments
            .remove(0);
        let second_epoch = Epoch::INITIAL.next().unwrap();
        let delta = transaction
            .stage_operator_state(
                "window",
                second_epoch,
                snapshot_with_segments(&[("left-delta-2", b"second")]),
            )
            .await
            .unwrap()
            .segments
            .remove(0);

        // A manifest at epoch 2 legitimately references the carried base from
        // epoch 1 next to the fresh epoch-2 delta; recovery must load both.
        let entry = OperatorManifestEntry {
            progress: BTreeMap::new(),
            inline_metadata: BTreeMap::new(),
            segments: vec![base, delta],
        };
        let restored = transaction
            .load_operator_state("window", &entry)
            .await
            .unwrap();
        let restored_bytes: BTreeMap<String, Vec<u8>> = restored
            .segments
            .iter()
            .map(|(segment_id, segment)| (segment_id.clone(), segment.bytes().to_vec()))
            .collect();
        assert_eq!(
            restored_bytes,
            BTreeMap::from([
                ("left-base".to_string(), b"first".to_vec()),
                ("left-delta-2".to_string(), b"second".to_vec()),
            ])
        );
    }

    #[tokio::test]
    async fn staged_carries_are_canonical_when_new_ids_sort_before_old_ids() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let transaction =
            ManifestTransaction::open(lineage, &key, directory.path().join("manifests"), 2)
                .await
                .unwrap();
        let first = transaction
            .stage_operator_state(
                "window",
                Epoch::INITIAL,
                snapshot_with_segments(&[("z-base", b"base")]),
            )
            .await
            .unwrap();
        let second_epoch = Epoch::INITIAL.next().unwrap();
        let second = transaction
            .stage_operator_state(
                "window",
                second_epoch,
                snapshot_with_segments(&[("a-delta", b"delta"), ("z-base", b"base")]),
            )
            .await
            .unwrap();
        assert!(second.segments.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(second.segments[0], first.segments[0]);
        transaction
            .publish(PreparedEpochManifest {
                manifest: manifest_with_operator_segments(second_epoch, second.segments),
                staged_segments: BTreeMap::new(),
            })
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn publish_and_retain_skip_session_committed_revalidation_but_select_rechecks() {
        let directory = TempDir::new().unwrap();
        let state_root = directory.path().join("state");
        let backend = LocalStateBackend::new(&state_root).await.unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let transaction = ManifestTransaction::open(
            Arc::clone(&lineage),
            &key,
            directory.path().join("manifests"),
            2,
        )
        .await
        .unwrap();

        let handle = transaction
            .stage_operator_state(
                "window",
                Epoch::INITIAL,
                snapshot_with_segments(&[("left-base", b"state-v1")]),
            )
            .await
            .unwrap()
            .segments
            .remove(0);
        transaction
            .publish(PreparedEpochManifest {
                manifest: manifest_with_operator_segments(Epoch::INITIAL, vec![handle.clone()]),
                staged_segments: BTreeMap::new(),
            })
            .await
            .unwrap();

        // External tampering after publication: same length, wrong digest.
        std::fs::write(state_root.join(handle.relative_path()), b"tampered").unwrap();

        // This session wrote and validated the segment itself; per-epoch
        // publish/retention must not re-read the whole retained payload, so
        // the tamper is not what these paths re-verify. Live operator state
        // stays authoritative and the corruption is caught at recovery below.
        transaction
            .retain(&identity_with_window(), None)
            .await
            .unwrap();
        transaction
            .publish(PreparedEpochManifest {
                manifest: manifest_with_operator_segments(
                    Epoch::INITIAL.next().unwrap(),
                    vec![handle.clone()],
                ),
                staged_segments: BTreeMap::new(),
            })
            .await
            .unwrap();

        drop(transaction);
        drop(lineage);

        // Recovery always revalidates every referenced segment byte (AC-08):
        // a fresh session catches the tampered segment fail-closed.
        let recovered_backend = LocalStateBackend::new(&state_root).await.unwrap();
        let recovered_lineage: Arc<dyn StateLineageBackend> =
            Arc::from(recovered_backend.open_lineage(&key).await.unwrap());
        let recovered = ManifestTransaction::open(
            recovered_lineage,
            &key,
            directory.path().join("manifests"),
            2,
        )
        .await
        .unwrap();
        let Err(error) = recovered.select_latest(&identity_with_window()).await else {
            panic!("recovery must reject a tampered committed segment");
        };
        assert!(
            matches!(error, CalcFlowError::CheckpointMismatch { .. }),
            "{error}"
        );
    }

    #[tokio::test]
    async fn corrupt_higher_manifest_fails_instead_of_falling_back() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let transaction =
            ManifestTransaction::open(lineage, &key, directory.path().join("manifests"), 2)
                .await
                .unwrap();
        transaction
            .publish(PreparedEpochManifest {
                manifest: manifest(Epoch::INITIAL),
                staged_segments: BTreeMap::new(),
            })
            .await
            .unwrap();
        let higher = Epoch::INITIAL.next().unwrap();
        tokio::fs::write(transaction.manifest_path(higher), b"{not-json")
            .await
            .unwrap();

        let Err(error) = transaction.select_latest(&identity()).await else {
            panic!("corrupt higher manifest unexpectedly selected recovery");
        };

        assert!(matches!(error, CalcFlowError::Format { .. }));
    }

    #[tokio::test]
    async fn temporary_higher_manifest_never_selects_recovery() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let manifest_root = directory.path().join("manifests");
        let transaction = ManifestTransaction::open(lineage, &key, &manifest_root, 2)
            .await
            .unwrap();
        transaction
            .publish(PreparedEpochManifest {
                manifest: manifest(Epoch::INITIAL),
                staged_segments: BTreeMap::new(),
            })
            .await
            .unwrap();
        let temporary = manifest_root.join(".tmp-higher-manifest");
        tokio::fs::write(&temporary, b"{not-json").await.unwrap();
        drop(transaction);
        let transaction = ManifestTransaction::open(
            Arc::from(backend.open_lineage(&key).await.unwrap()),
            &key,
            &manifest_root,
            2,
        )
        .await
        .unwrap();

        let selected = transaction
            .select_latest(&identity())
            .await
            .unwrap()
            .unwrap();

        assert_eq!(selected.manifest.epoch(), Epoch::INITIAL);
        assert!(!temporary.exists());
    }

    #[tokio::test]
    async fn manifest_temporary_directory_fails_closed_without_cleanup() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let manifest_root = directory.path().join("manifests");
        let transaction = ManifestTransaction::open(lineage, &key, &manifest_root, 2)
            .await
            .unwrap();
        let temporary = manifest_root.join(".tmp-directory");
        tokio::fs::create_dir(&temporary).await.unwrap();

        let Err(error) = transaction.select_latest(&identity()).await else {
            panic!("temporary directory unexpectedly passed manifest scan");
        };

        assert!(matches!(error, CalcFlowError::Format { .. }));
        assert!(temporary.is_dir());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn manifest_temporary_symlink_fails_closed_without_cleanup() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let manifest_root = directory.path().join("manifests");
        let transaction = ManifestTransaction::open(lineage, &key, &manifest_root, 2)
            .await
            .unwrap();
        let temporary = manifest_root.join(".tmp-symlink");
        std::os::unix::fs::symlink(directory.path(), &temporary).unwrap();

        let Err(error) = transaction.select_latest(&identity()).await else {
            panic!("temporary symlink unexpectedly passed manifest scan");
        };

        assert!(matches!(error, CalcFlowError::Format { .. }));
        assert!(
            std::fs::symlink_metadata(temporary)
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }

    #[tokio::test]
    async fn retention_removes_abandoned_regular_manifest_temporary_files() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let manifest_root = directory.path().join("manifests");
        let transaction = ManifestTransaction::open(lineage, &key, &manifest_root, 2)
            .await
            .unwrap();
        transaction
            .publish(PreparedEpochManifest {
                manifest: manifest(Epoch::INITIAL),
                staged_segments: BTreeMap::new(),
            })
            .await
            .unwrap();
        let temporary = manifest_root.join(".tmp-abandoned");
        tokio::fs::write(&temporary, b"partial").await.unwrap();

        let report = transaction.retain(&identity(), None).await.unwrap();

        assert_eq!(report.retained_manifests, 1);
        assert!(!temporary.exists());
    }

    #[tokio::test]
    async fn sparse_candidates_select_latest_complete_epoch_across_missing_higher_gap() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let manifest_root = directory.path().join("manifests");
        let transaction = ManifestTransaction::open(lineage, &key, &manifest_root, 2)
            .await
            .unwrap();
        let third = Epoch::new(3).unwrap();
        let fourth = Epoch::new(4).unwrap();
        for epoch in [Epoch::INITIAL, third] {
            transaction
                .publish(PreparedEpochManifest {
                    manifest: manifest(epoch),
                    staged_segments: BTreeMap::new(),
                })
                .await
                .unwrap();
        }
        tokio::fs::write(
            manifest_root.join(".tmp-manifest-00000000000000000004.json"),
            b"partially published higher epoch",
        )
        .await
        .unwrap();

        let selected = transaction
            .select_latest(&identity())
            .await
            .unwrap()
            .unwrap();

        assert_eq!(selected.manifest.epoch(), third);
        assert_eq!(selected.next_epoch, fourth);
        assert!(!transaction.manifest_path(Epoch::new(2).unwrap()).exists());
        assert!(!transaction.manifest_path(fourth).exists());
    }

    #[tokio::test]
    async fn latest_max_epoch_rejects_next_epoch_overflow() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let transaction =
            ManifestTransaction::open(lineage, &key, directory.path().join("manifests"), 2)
                .await
                .unwrap();
        transaction
            .publish(PreparedEpochManifest {
                manifest: manifest(Epoch::new(u64::MAX).unwrap()),
                staged_segments: BTreeMap::new(),
            })
            .await
            .unwrap();

        let Err(error) = transaction.select_latest(&identity()).await else {
            panic!("maximum epoch unexpectedly allocated a successor");
        };

        assert!(matches!(
            error,
            CalcFlowError::Internal { ref message } if message == "epoch counter exhausted"
        ));
    }

    #[tokio::test]
    async fn operator_snapshot_stages_validates_and_publishes_canonical_handles() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let transaction = ManifestTransaction::open(
            Arc::clone(&lineage),
            &key,
            directory.path().join("manifests"),
            2,
        )
        .await
        .unwrap();
        let bytes = b"operator-delta".to_vec();
        let snapshot = OperatorStateSnapshot {
            inline_metadata: BTreeMap::from([("layout".into(), serde_json::json!(1))]),
            segments: BTreeMap::from([("delta-0001".into(), StateSegment::new(bytes.clone()))]),
        };

        let staged = transaction
            .stage_operator_state("window", Epoch::INITIAL, snapshot)
            .await
            .unwrap();

        assert_eq!(staged.inline_metadata["layout"], serde_json::json!(1));
        assert_eq!(staged.segments.len(), 1);
        staged.segments[0]
            .validate_for("window", Epoch::INITIAL)
            .unwrap();
        assert_eq!(
            lineage.load_segment(&staged.segments[0]).await.unwrap(),
            bytes
        );
    }

    #[tokio::test]
    async fn state_stage_fault_occurs_after_segment_publication() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let triggers = Arc::new(AtomicUsize::new(0));
        let transaction = ManifestTransaction::open(
            Arc::clone(&lineage),
            &key,
            directory.path().join("manifests"),
            2,
        )
        .await
        .unwrap()
        .with_fault_hook(fault_hook(
            ManifestTransactionFaultPoint::StateStage,
            Arc::clone(&triggers),
        ));

        let Err(error) = transaction
            .stage_operator_state(
                "window",
                Epoch::INITIAL,
                OperatorStateSnapshot {
                    inline_metadata: BTreeMap::new(),
                    segments: BTreeMap::from([(
                        "delta".into(),
                        StateSegment::new(b"state".to_vec()),
                    )]),
                },
            )
            .await
        else {
            panic!("state-stage fault unexpectedly returned staged state");
        };

        assert!(error.to_string().contains("StateStage"));
        assert_eq!(triggers.load(Ordering::SeqCst), 1);
        assert_eq!(lineage.collect_orphans(&[]).await.unwrap(), 1);
    }

    #[tokio::test]
    async fn state_stage_fault_skips_empty_snapshots_and_hits_first_dirty_segment() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let triggers = Arc::new(AtomicUsize::new(0));
        let transaction = ManifestTransaction::open(
            Arc::clone(&lineage),
            &key,
            directory.path().join("manifests"),
            2,
        )
        .await
        .unwrap()
        .with_fault_hook(fault_hook(
            ManifestTransactionFaultPoint::StateStage,
            Arc::clone(&triggers),
        ));

        let empty = transaction
            .stage_operator_state(
                "merge",
                Epoch::INITIAL,
                OperatorStateSnapshot {
                    inline_metadata: BTreeMap::new(),
                    segments: BTreeMap::new(),
                },
            )
            .await
            .unwrap();

        assert!(empty.segments.is_empty());
        assert_eq!(triggers.load(Ordering::SeqCst), 0);

        let Err(error) = transaction
            .stage_operator_state(
                "window",
                Epoch::INITIAL,
                OperatorStateSnapshot {
                    inline_metadata: BTreeMap::new(),
                    segments: BTreeMap::from([(
                        "delta".into(),
                        StateSegment::new(b"state".to_vec()),
                    )]),
                },
            )
            .await
        else {
            panic!("dirty state-stage fault unexpectedly returned staged state");
        };

        assert!(error.to_string().contains("StateStage"));
        assert_eq!(triggers.load(Ordering::SeqCst), 1);
        assert_eq!(lineage.collect_orphans(&[]).await.unwrap(), 1);
    }

    #[tokio::test]
    async fn manifest_write_fault_precedes_the_atomic_rename() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let triggers = Arc::new(AtomicUsize::new(0));
        let transaction =
            ManifestTransaction::open(lineage, &key, directory.path().join("manifests"), 2)
                .await
                .unwrap()
                .with_fault_hook(fault_hook(
                    ManifestTransactionFaultPoint::ManifestWrite,
                    Arc::clone(&triggers),
                ));

        let error = transaction
            .publish(PreparedEpochManifest {
                manifest: manifest(Epoch::INITIAL),
                staged_segments: BTreeMap::new(),
            })
            .await
            .unwrap_err();

        assert!(error.to_string().contains("ManifestWrite"));
        assert_eq!(triggers.load(Ordering::SeqCst), 1);
        assert!(!transaction.manifest_path(Epoch::INITIAL).exists());
        assert!(
            transaction
                .select_latest(&identity())
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn manifest_rename_fault_reports_an_installed_selectable_epoch() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let triggers = Arc::new(AtomicUsize::new(0));
        let transaction =
            ManifestTransaction::open(lineage, &key, directory.path().join("manifests"), 2)
                .await
                .unwrap()
                .with_fault_hook(fault_hook(
                    ManifestTransactionFaultPoint::ManifestRename,
                    Arc::clone(&triggers),
                ));

        let publication = transaction
            .publish(PreparedEpochManifest {
                manifest: manifest(Epoch::INITIAL),
                staged_segments: BTreeMap::new(),
            })
            .await
            .unwrap();

        assert!(matches!(
            publication,
            ManifestPublication::Installed {
                parent_synced: false,
                ref error,
            } if error.to_string().contains("ManifestRename")
        ));
        assert_eq!(triggers.load(Ordering::SeqCst), 1);
        assert_eq!(
            transaction
                .select_latest(&identity())
                .await
                .unwrap()
                .unwrap()
                .manifest
                .epoch(),
            Epoch::INITIAL
        );
    }

    #[tokio::test]
    async fn parent_sync_fault_reports_an_installed_durable_epoch() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let triggers = Arc::new(AtomicUsize::new(0));
        let transaction =
            ManifestTransaction::open(lineage, &key, directory.path().join("manifests"), 2)
                .await
                .unwrap()
                .with_fault_hook(fault_hook(
                    ManifestTransactionFaultPoint::ManifestParentSync,
                    Arc::clone(&triggers),
                ));

        let publication = transaction
            .publish(PreparedEpochManifest {
                manifest: manifest(Epoch::INITIAL),
                staged_segments: BTreeMap::new(),
            })
            .await
            .unwrap();

        assert!(matches!(
            publication,
            ManifestPublication::Installed {
                parent_synced: true,
                ref error,
            } if error.to_string().contains("ManifestParentSync")
        ));
        assert_eq!(triggers.load(Ordering::SeqCst), 1);
        assert_eq!(
            transaction
                .select_latest(&identity())
                .await
                .unwrap()
                .unwrap()
                .manifest
                .epoch(),
            Epoch::INITIAL
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn real_directory_sync_failure_preserves_indeterminate_manifest_outcomes() {
        use std::{
            fs::{File, Permissions},
            os::unix::fs::PermissionsExt as _,
            path::{Path, PathBuf},
            sync::Mutex,
        };

        struct PermissionRestore {
            path: PathBuf,
            permissions: Permissions,
        }

        impl PermissionRestore {
            fn restrict(path: &Path) -> std::io::Result<Self> {
                let permissions = std::fs::metadata(path)?.permissions();
                let mut restricted = permissions.clone();
                restricted.set_mode(0o111);
                std::fs::set_permissions(path, restricted)?;
                Ok(Self {
                    path: path.to_owned(),
                    permissions,
                })
            }
        }

        impl Drop for PermissionRestore {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(&self.path, self.permissions.clone());
            }
        }

        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let manifest_root = directory.path().join("manifests");
        std::fs::create_dir(&manifest_root).unwrap();
        let permission_probe = manifest_root.join("permission-probe");
        std::fs::create_dir(&permission_probe).unwrap();
        let probe_restore = PermissionRestore::restrict(&permission_probe).unwrap();
        let probe_open = File::open(&permission_probe);
        drop(probe_restore);
        std::fs::remove_dir(&permission_probe).unwrap();
        match probe_open {
            Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied => {}
            Ok(_) => {
                eprintln!(
                    "skipping directory-sync permission test: this process bypasses mode 0111"
                );
                return;
            }
            Err(error) => panic!("directory-sync capability probe failed unexpectedly: {error}"),
        }

        let restricted_root = manifest_root.clone();
        let permission_restore = Arc::new(Mutex::new(None));
        let hook_permission_restore = Arc::clone(&permission_restore);
        let transaction = ManifestTransaction::open(lineage, &key, &manifest_root, 2)
            .await
            .unwrap()
            .with_fault_hook(Arc::new(move |point| {
                if point == ManifestTransactionFaultPoint::ManifestRename {
                    let restore = PermissionRestore::restrict(&restricted_root)
                        .map_err(|source| super::io_error(&restricted_root, source))?;
                    *hook_permission_restore.lock().unwrap() = Some(restore);
                }
                Ok(())
            }));

        let publication = transaction
            .publish(PreparedEpochManifest {
                manifest: manifest(Epoch::INITIAL),
                staged_segments: BTreeMap::new(),
            })
            .await
            .unwrap();
        drop(permission_restore.lock().unwrap().take());

        assert!(matches!(
            publication,
            ManifestPublication::Installed {
                parent_synced: false,
                error: CalcFlowError::Io { .. },
            }
        ));
        assert_eq!(
            transaction
                .select_latest(&identity())
                .await
                .unwrap()
                .unwrap()
                .manifest
                .epoch(),
            Epoch::INITIAL
        );

        std::fs::remove_file(transaction.manifest_path(Epoch::INITIAL)).unwrap();
        assert!(
            transaction
                .select_latest(&identity())
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn cancellation_waits_for_manifest_worker_settlement_before_returning() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
        let release_rx = Arc::new(std::sync::Mutex::new(release_rx));
        let cancellation = crate::CancellationToken::new();
        let hook_cancellation = cancellation.clone();
        let transaction = Arc::new(
            ManifestTransaction::open(lineage, &key, directory.path().join("manifests"), 2)
                .await
                .unwrap()
                .with_fault_hook(Arc::new(move |point| {
                    if point == ManifestTransactionFaultPoint::ManifestWrite {
                        entered_tx.send(()).unwrap();
                        release_rx.lock().unwrap().recv().unwrap();
                        if hook_cancellation.is_cancelled() {
                            return Err(CalcFlowError::Cancelled {
                                run_id: "checkpoint:test-worker".into(),
                            });
                        }
                    }
                    Ok(())
                })),
        );
        let publish = {
            let transaction = Arc::clone(&transaction);
            let cancellation = cancellation.clone();
            tokio::spawn(async move {
                transaction
                    .publish_cancellable(
                        PreparedEpochManifest {
                            manifest: manifest(Epoch::INITIAL),
                            staged_segments: BTreeMap::new(),
                        },
                        &cancellation,
                    )
                    .await
            })
        };
        tokio::task::spawn_blocking(move || entered_rx.recv().unwrap())
            .await
            .unwrap();

        cancellation.cancel();
        tokio::task::yield_now().await;
        assert!(!publish.is_finished());
        release_tx.send(()).unwrap();
        let result = publish.await.unwrap();

        assert!(matches!(result, Err(CalcFlowError::Cancelled { .. })));
        assert!(!transaction.manifest_path(Epoch::INITIAL).exists());
        assert!(
            transaction
                .select_latest(&identity())
                .await
                .unwrap()
                .is_none()
        );
    }

    async fn run_cancellable_manifest_operation(
        transaction: Arc<ManifestTransaction>,
        point: ManifestOperationPoint,
        cancellation: crate::CancellationToken,
    ) -> crate::Result<()> {
        match point {
            ManifestOperationPoint::Open => unreachable!("open is tested separately"),
            ManifestOperationPoint::Stage => transaction
                .stage_operator_state_cancellable(
                    "window",
                    Epoch::INITIAL,
                    OperatorStateSnapshot {
                        inline_metadata: BTreeMap::new(),
                        segments: BTreeMap::new(),
                    },
                    &cancellation,
                )
                .await
                .map(|_| ()),
            ManifestOperationPoint::Load => transaction
                .load_operator_state_cancellable(
                    "window",
                    &OperatorManifestEntry {
                        progress: BTreeMap::new(),
                        inline_metadata: BTreeMap::new(),
                        segments: Vec::new(),
                    },
                    &cancellation,
                )
                .await
                .map(|_| ()),
            ManifestOperationPoint::Select => transaction
                .select_latest_cancellable(&identity(), &cancellation)
                .await
                .map(|_| ()),
            ManifestOperationPoint::Publish => transaction
                .publish_cancellable(
                    PreparedEpochManifest {
                        manifest: manifest(Epoch::INITIAL),
                        staged_segments: BTreeMap::new(),
                    },
                    &cancellation,
                )
                .await
                .map(|_| ()),
            ManifestOperationPoint::Retain => transaction
                .retain_cancellable(&identity(), None, &cancellation)
                .await
                .map(|_| ()),
        }
    }

    #[tokio::test]
    async fn cancellation_settles_every_owned_transaction_operation_before_returning() {
        for point in [
            ManifestOperationPoint::Stage,
            ManifestOperationPoint::Load,
            ManifestOperationPoint::Select,
            ManifestOperationPoint::Publish,
            ManifestOperationPoint::Retain,
        ] {
            let directory = TempDir::new().unwrap();
            let backend = LocalStateBackend::new(directory.path().join("state"))
                .await
                .unwrap();
            let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
            let lineage: Arc<dyn StateLineageBackend> =
                Arc::from(backend.open_lineage(&key).await.unwrap());
            let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
            let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
            let release_rx = Arc::new(std::sync::Mutex::new(release_rx));
            let triggers = Arc::new(AtomicUsize::new(0));
            let hook_triggers = Arc::clone(&triggers);
            let transaction = Arc::new(
                ManifestTransaction::open(lineage, &key, directory.path().join("manifests"), 2)
                    .await
                    .unwrap()
                    .with_operation_hook(Arc::new(move |observed| {
                        if observed == point && hook_triggers.fetch_add(1, Ordering::SeqCst) == 0 {
                            entered_tx.send(()).unwrap();
                            release_rx.lock().unwrap().recv().unwrap();
                        }
                        Ok(())
                    })),
            );
            let cancellation = crate::CancellationToken::new();
            let operation = tokio::spawn(run_cancellable_manifest_operation(
                Arc::clone(&transaction),
                point,
                cancellation.clone(),
            ));
            tokio::task::spawn_blocking(move || entered_rx.recv().unwrap())
                .await
                .unwrap();

            cancellation.cancel();
            tokio::task::yield_now().await;
            assert!(
                !operation.is_finished(),
                "{point:?} returned before settlement"
            );
            release_tx.send(()).unwrap();
            let result = operation.await.unwrap();

            assert!(
                matches!(result, Err(CalcFlowError::Cancelled { .. })),
                "{point:?} returned {result:?}"
            );
            assert_eq!(triggers.load(Ordering::SeqCst), 1);
            assert!(
                transaction
                    .select_latest(&identity())
                    .await
                    .unwrap()
                    .is_none()
            );
        }
    }

    #[tokio::test]
    async fn cancellation_waits_for_manifest_open_worker_before_returning() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
        let release_rx = Arc::new(std::sync::Mutex::new(release_rx));
        let cancellation = crate::CancellationToken::new();
        let manifest_root = directory.path().join("manifests");
        let open = {
            let cancellation = cancellation.clone();
            let key = key.clone();
            let manifest_root = manifest_root.clone();
            tokio::spawn(async move {
                ManifestTransaction::open_cancellable_with_operation_hook(
                    lineage,
                    &key,
                    manifest_root,
                    2,
                    &cancellation,
                    Arc::new(move |point| {
                        assert_eq!(point, ManifestOperationPoint::Open);
                        entered_tx.send(()).unwrap();
                        release_rx.lock().unwrap().recv().unwrap();
                        Ok(())
                    }),
                )
                .await
            })
        };
        tokio::task::spawn_blocking(move || entered_rx.recv().unwrap())
            .await
            .unwrap();

        cancellation.cancel();
        tokio::task::yield_now().await;
        assert!(!open.is_finished());
        release_tx.send(()).unwrap();
        let result = open.await.unwrap();

        assert!(matches!(result, Err(CalcFlowError::Cancelled { .. })));
        assert_eq!(std::fs::read_dir(&manifest_root).unwrap().count(), 0);
        let reopened = ManifestTransaction::open(
            Arc::from(backend.open_lineage(&key).await.unwrap()),
            &key,
            &manifest_root,
            2,
        )
        .await
        .unwrap();
        assert!(reopened.select_latest(&identity()).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn operator_restore_loads_validated_segments_by_stable_segment_id() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let transaction =
            ManifestTransaction::open(lineage, &key, directory.path().join("manifests"), 2)
                .await
                .unwrap();
        let epoch = Epoch::INITIAL;
        let staged = transaction
            .stage_operator_state(
                "window",
                epoch,
                OperatorStateSnapshot {
                    inline_metadata: BTreeMap::from([("layout".into(), serde_json::json!(1))]),
                    segments: BTreeMap::from([
                        ("base".into(), StateSegment::new(b"base-state".to_vec())),
                        ("delta".into(), StateSegment::new(b"delta-state".to_vec())),
                    ]),
                },
            )
            .await
            .unwrap();
        let entry = OperatorManifestEntry {
            progress: BTreeMap::new(),
            inline_metadata: staged.inline_metadata,
            segments: staged.segments,
        };

        let restored = transaction
            .load_operator_state("window", &entry)
            .await
            .unwrap();

        assert_eq!(restored.inline_metadata["layout"], serde_json::json!(1));
        assert_eq!(
            restored.segments,
            BTreeMap::from([
                ("base".into(), StateSegment::new(b"base-state".to_vec())),
                ("delta".into(), StateSegment::new(b"delta-state".to_vec())),
            ])
        );
    }

    #[tokio::test]
    async fn retention_removes_old_manifests_after_preserving_reachable_epochs() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let transaction =
            ManifestTransaction::open(lineage, &key, directory.path().join("manifests"), 2)
                .await
                .unwrap();
        let second = Epoch::INITIAL.next().unwrap();
        let third = second.next().unwrap();
        for epoch in [Epoch::INITIAL, second, third] {
            transaction
                .publish(PreparedEpochManifest {
                    manifest: manifest(epoch),
                    staged_segments: BTreeMap::new(),
                })
                .await
                .unwrap();
        }

        let report = transaction.retain(&identity(), None).await.unwrap();

        assert_eq!(report.retained_manifests, 2);
        assert_eq!(report.removed_manifests, 1);
        assert_eq!(report.removed_orphan_segments, 0);
        assert!(!transaction.manifest_path(Epoch::INITIAL).exists());
        assert!(transaction.manifest_path(second).exists());
        assert!(transaction.manifest_path(third).exists());
    }

    #[tokio::test]
    async fn retention_preserves_segments_reachable_only_from_in_flight_manifest() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let transaction = ManifestTransaction::open(
            Arc::clone(&lineage),
            &key,
            directory.path().join("manifests"),
            1,
        )
        .await
        .unwrap();
        let first = transaction
            .stage_operator_state(
                "window",
                Epoch::INITIAL,
                OperatorStateSnapshot {
                    inline_metadata: BTreeMap::new(),
                    segments: BTreeMap::from([(
                        "base".into(),
                        StateSegment::new(b"first".to_vec()),
                    )]),
                },
            )
            .await
            .unwrap()
            .segments
            .remove(0);
        transaction
            .publish(PreparedEpochManifest {
                manifest: manifest_with_operator_segments(Epoch::INITIAL, vec![first.clone()]),
                staged_segments: BTreeMap::new(),
            })
            .await
            .unwrap();
        let second_epoch = Epoch::INITIAL.next().unwrap();
        let second = transaction
            .stage_operator_state(
                "window",
                second_epoch,
                OperatorStateSnapshot {
                    inline_metadata: BTreeMap::new(),
                    segments: BTreeMap::from([(
                        "delta".into(),
                        StateSegment::new(b"second".to_vec()),
                    )]),
                },
            )
            .await
            .unwrap()
            .segments
            .remove(0);
        transaction
            .publish(PreparedEpochManifest {
                manifest: manifest_with_operator_segments(second_epoch, vec![second.clone()]),
                staged_segments: BTreeMap::new(),
            })
            .await
            .unwrap();
        let in_flight =
            manifest_with_operator_segments(second_epoch.next().unwrap(), vec![first.clone()]);

        let report = transaction
            .retain(&identity_with_window(), Some(&in_flight))
            .await
            .unwrap();

        assert_eq!(report.removed_manifests, 1);
        assert_eq!(report.removed_orphan_segments, 0);
        assert_eq!(lineage.load_segment(&first).await.unwrap(), b"first");
        assert_eq!(lineage.load_segment(&second).await.unwrap(), b"second");
    }

    #[tokio::test]
    async fn compaction_fault_occurs_after_manifest_retention_before_orphan_collection() {
        let directory = TempDir::new().unwrap();
        let backend = LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap();
        let key = StateLineageKey::new("orders", PIPELINE_FINGERPRINT).unwrap();
        let lineage: Arc<dyn StateLineageBackend> =
            Arc::from(backend.open_lineage(&key).await.unwrap());
        let triggers = Arc::new(AtomicUsize::new(0));
        let transaction = ManifestTransaction::open(
            Arc::clone(&lineage),
            &key,
            directory.path().join("manifests"),
            1,
        )
        .await
        .unwrap()
        .with_fault_hook(fault_hook(
            ManifestTransactionFaultPoint::Compaction,
            Arc::clone(&triggers),
        ));
        let first = transaction
            .stage_operator_state(
                "window",
                Epoch::INITIAL,
                OperatorStateSnapshot {
                    inline_metadata: BTreeMap::new(),
                    segments: BTreeMap::from([(
                        "base".into(),
                        StateSegment::new(b"first".to_vec()),
                    )]),
                },
            )
            .await
            .unwrap()
            .segments
            .remove(0);
        transaction
            .publish(PreparedEpochManifest {
                manifest: manifest_with_operator_segments(Epoch::INITIAL, vec![first.clone()]),
                staged_segments: BTreeMap::new(),
            })
            .await
            .unwrap();
        let second = Epoch::INITIAL.next().unwrap();
        transaction
            .publish(PreparedEpochManifest {
                manifest: manifest_with_operator_segments(second, Vec::new()),
                staged_segments: BTreeMap::new(),
            })
            .await
            .unwrap();

        let Err(error) = transaction.retain(&identity_with_window(), None).await else {
            panic!("compaction fault unexpectedly returned a retention report");
        };

        assert!(error.to_string().contains("Compaction"));
        assert_eq!(triggers.load(Ordering::SeqCst), 1);
        assert!(!transaction.manifest_path(Epoch::INITIAL).exists());
        assert!(transaction.manifest_path(second).exists());
        assert_eq!(lineage.load_segment(&first).await.unwrap(), b"first");
    }
}
