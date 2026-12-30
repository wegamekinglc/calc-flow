//! Synchronous durable session checkpoints.

use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

use super::{
    BTreeMap, Duration, EventTime, GeneratedWatermarkState, Lifecycle, Result, SessionInput,
    SessionWatermark, StreamExecutionPlan, StreamRuntimeConfig, StreamSession, WatermarkMode,
    release_session_runtime, session_block_on, session_error, session_runtime,
};
use crate::runtime::streaming::progress::prepare::{ArrowTimestampUnit, ResolvedEventTimeColumn};
use crate::{
    Epoch, SourceWatermarkManifestState,
    state::{
        load_rolling_pages_parallel,
        v4::{
            EncodedObject, OpaqueObject, OperatorV4, V4Handle, V4InflightBudget, V4Store,
            encode_opaque,
            manifest::{
                JobKind, SessionOrderedMaximumV4, SessionTimestampUnitV4, SessionWatermarkV4,
                SourceV4, V4Manifest, manifest_fingerprint,
            },
            native::load_native_parallel,
            opaque::V4OpaqueAdapter,
            store::{MAX_WORKERS, run_parallel_map},
        },
    },
};

type OpaqueContentKey = (String, u64, String);
type OpaqueHandleMap = BTreeMap<OpaqueContentKey, V4Handle>;

fn seed_previous_opaque(manifest: Option<&V4Manifest>) -> OpaqueHandleMap {
    let mut previous = OpaqueHandleMap::new();
    let Some(manifest) = manifest else {
        return previous;
    };
    for (owner, operator) in &manifest.operators {
        if let OperatorV4::Opaque { blocks, .. } = operator {
            for handle in blocks {
                previous.insert(
                    (owner.clone(), handle.byte_len, handle.sha256.clone()),
                    handle.clone(),
                );
            }
        }
    }
    previous
}

pub(super) struct SessionCheckpoints {
    opened: crate::runtime::streaming::checkpoint::OpenedManagedCheckpointRuntime,
    store: V4Store,
    last_completed: u64,
    previous_opaque: OpaqueHandleMap,
    retained_epochs: usize,
    retained_manifests: usize,
}

struct OpaqueOperatorMeta {
    owner: String,
    inline_metadata: crate::JsonMap,
    state_fingerprint: String,
    handles: Vec<V4Handle>,
}

fn try_carry_opaque_block(
    store: &V4Store,
    previous_opaque: &OpaqueHandleMap,
    block: &OpaqueObject,
    epoch_num: u64,
    used_paths: &mut BTreeSet<String>,
) -> Option<V4Handle> {
    let key = (
        block.owner.clone(),
        block.bytes.len() as u64,
        block.sha256.clone(),
    );
    let prev = previous_opaque.get(&key)?;
    if prev.epoch > epoch_num || !store.object_exists(prev) {
        return None;
    }
    if !used_paths.insert(prev.relative_path.clone()) {
        return None;
    }
    Some(V4Handle {
        owner: prev.owner.clone(),
        epoch: prev.epoch,
        object_id: block.object_id.clone(),
        relative_path: prev.relative_path.clone(),
        byte_len: prev.byte_len,
        sha256: prev.sha256.clone(),
    })
}

fn insert_opaque_manifests(
    opaque_meta: Vec<OpaqueOperatorMeta>,
    by_owner: &mut BTreeMap<String, Vec<V4Handle>>,
    manifest: &mut V4Manifest,
) -> OpaqueHandleMap {
    let mut next_opaque = OpaqueHandleMap::new();
    for mut meta in opaque_meta {
        if let Some(added) = by_owner.remove(&meta.owner) {
            meta.handles.extend(added);
        }
        for handle in &meta.handles {
            next_opaque.insert(
                (meta.owner.clone(), handle.byte_len, handle.sha256.clone()),
                handle.clone(),
            );
        }
        manifest.operators.insert(
            meta.owner,
            V4OpaqueAdapter::build_operator(
                meta.handles,
                meta.state_fingerprint,
                meta.inline_metadata,
            ),
        );
    }
    next_opaque
}

fn load_session_node_snapshot(
    store: &V4Store,
    manifest: &V4Manifest,
    node_id: &str,
    rolling_window: Option<usize>,
    budget: &V4InflightBudget,
    inner_workers: usize,
) -> Result<(bool, crate::OperatorStateSnapshot)> {
    let operator = manifest.operators.get(node_id).ok_or_else(|| {
        session_error(&format!(
            "checkpoint manifest lacks state for operator {node_id:?}"
        ))
    })?;
    match operator {
        OperatorV4::Opaque { .. } => V4OpaqueAdapter::restore_parallel_budgeted(
            store,
            manifest,
            node_id,
            budget,
            inner_workers,
        )
        .map(|snapshot| (false, snapshot)),
        OperatorV4::Table { .. } => {
            if let Some(window) = rolling_window {
                load_rolling_pages_parallel(store, manifest, node_id, window, budget, inner_workers)
                    .map(|snapshot| (true, snapshot))
            } else {
                load_native_parallel(store, manifest, node_id, budget, inner_workers)
                    .map(|snapshot| (false, snapshot))
            }
        }
    }
}

impl SessionCheckpoints {
    fn new(
        opened: crate::runtime::streaming::checkpoint::OpenedManagedCheckpointRuntime,
        last_completed: u64,
        previous_manifest: Option<&V4Manifest>,
        retained_epochs: usize,
    ) -> Result<Self> {
        crate::runtime::streaming::runner::checkpoint_v4_retention::retain_root_sync(
            opened.manifest_root(),
            retained_epochs,
        )?;
        let retained_manifests = Self::count_manifests(&opened);
        let store = V4Store::new(opened.manifest_root().join("lineage"));
        Ok(Self {
            opened,
            store,
            last_completed,
            previous_opaque: seed_previous_opaque(previous_manifest),
            retained_epochs,
            retained_manifests,
        })
    }

    fn count_manifests(
        opened: &crate::runtime::streaming::checkpoint::OpenedManagedCheckpointRuntime,
    ) -> usize {
        let Ok(entries) = std::fs::read_dir(Self::manifest_dir(opened)) else {
            return 0;
        };
        entries
            .flatten()
            .filter(|entry| {
                entry.file_name().to_str().is_some_and(|name| {
                    name.starts_with("epoch-")
                        && name
                            .strip_prefix("epoch-")
                            .and_then(|rest| rest.strip_suffix(".json"))
                            .is_some_and(|digits| digits.parse::<u64>().is_ok())
                })
            })
            .count()
    }

    fn manifest_dir(
        opened: &crate::runtime::streaming::checkpoint::OpenedManagedCheckpointRuntime,
    ) -> PathBuf {
        opened.manifest_root().join("lineage/manifests")
    }

    fn latest_manifest(
        opened: &crate::runtime::streaming::checkpoint::OpenedManagedCheckpointRuntime,
    ) -> Result<(V4Manifest, PathBuf)> {
        let directory = Self::manifest_dir(opened);
        let entries = std::fs::read_dir(&directory)
            .map_err(|_| session_error("no restorable v4 session checkpoint manifest was found"))?;
        let mut selected = None;
        for entry in entries {
            let entry =
                entry.map_err(|_| session_error("cannot read the v4 manifest directory"))?;
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                continue;
            };
            let Some(epoch) = name
                .strip_prefix("epoch-")
                .and_then(|name| name.strip_suffix(".json"))
                .and_then(|name| name.parse::<u64>().ok())
            else {
                continue;
            };
            if selected
                .as_ref()
                .is_none_or(|(previous, _)| epoch > *previous)
            {
                selected = Some((epoch, path));
            }
        }
        let (epoch, path) = selected.ok_or_else(|| {
            session_error("no restorable v4 session checkpoint manifest was found")
        })?;
        let manifest = V4Store::read_manifest(&path)?;
        if manifest.job_kind != JobKind::Session {
            return Err(session_error(
                "checkpoint manifest job kind runner cannot restore a session; expected session",
            ));
        }
        if manifest.epoch != epoch {
            return Err(session_error(
                "checkpoint manifest epoch differs from its filename",
            ));
        }
        Ok((manifest, path))
    }

    fn ensure_fresh(
        opened: &crate::runtime::streaming::checkpoint::OpenedManagedCheckpointRuntime,
    ) -> Result<()> {
        let directory = Self::manifest_dir(opened);
        if directory.exists() {
            for entry in std::fs::read_dir(&directory)
                .map_err(|_| session_error("cannot read the v4 manifest directory"))?
            {
                let entry =
                    entry.map_err(|_| session_error("cannot read the v4 manifest directory"))?;
                let stale_temporary = entry.file_name().to_str().is_some_and(|name| {
                    name.starts_with("epoch-")
                        && Path::new(name)
                            .extension()
                            .is_some_and(|extension| extension.eq_ignore_ascii_case("tmp"))
                });
                if !stale_temporary {
                    return Err(session_error(
                        "session checkpoint lineage already contains a manifest; restore it or use a new lineage",
                    ));
                }
            }
        }
        Ok(())
    }

    fn capture(&mut self, session: &mut StreamSession) -> Result<Epoch> {
        let epoch_num = self.last_completed + 1;
        let epoch =
            Epoch::new(epoch_num).ok_or_else(|| session_error("checkpoint epoch is zero"))?;
        let manifest_root = self.opened.manifest_root().to_owned();
        let retained_epochs = self.retained_epochs;
        let result = {
            let SessionCheckpoints {
                store,
                previous_opaque,
                retained_manifests,
                ..
            } = self;
            Self::capture_sync(
                store,
                previous_opaque,
                session,
                epoch,
                &manifest_root,
                retained_epochs,
                retained_manifests,
            )
        };
        match result {
            Ok(completed) => {
                self.last_completed = epoch_num;
                Ok(completed)
            }
            Err(error) => {
                session.lifecycle = Lifecycle::Failed;
                Err(error)
            }
        }
    }

    fn partition_opaque_adapters(
        store: &V4Store,
        previous_opaque: &OpaqueHandleMap,
        opaque_adapters: Vec<V4OpaqueAdapter>,
        epoch_num: u64,
    ) -> (Vec<OpaqueObject>, Vec<OpaqueOperatorMeta>, usize) {
        let mut used_paths = BTreeSet::new();
        let mut carried_opaque = 0_usize;
        let mut new_opaque_blocks = Vec::new();
        let mut opaque_meta = Vec::with_capacity(opaque_adapters.len());
        for adapter in opaque_adapters {
            let (owner, inline_metadata, state_fingerprint, blocks) = adapter.into_parts();
            let mut carried = Vec::new();
            for block in blocks {
                if let Some(handle) = try_carry_opaque_block(
                    store,
                    previous_opaque,
                    &block,
                    epoch_num,
                    &mut used_paths,
                ) {
                    carried_opaque += 1;
                    carried.push(handle);
                } else {
                    new_opaque_blocks.push(block);
                }
            }
            opaque_meta.push(OpaqueOperatorMeta {
                owner,
                inline_metadata,
                state_fingerprint,
                handles: carried,
            });
        }
        (new_opaque_blocks, opaque_meta, carried_opaque)
    }

    fn stage_opaque_operators(
        store: &mut V4Store,
        previous_opaque: &OpaqueHandleMap,
        opaque_adapters: Vec<V4OpaqueAdapter>,
        epoch_num: u64,
        batch: &mut Vec<EncodedObject>,
        manifest: &mut V4Manifest,
    ) -> Result<(OpaqueHandleMap, u64)> {
        let (new_opaque_blocks, opaque_meta, carried_opaque) =
            Self::partition_opaque_adapters(store, previous_opaque, opaque_adapters, epoch_num);
        store.record_carried(carried_opaque);
        let encoded_opaque = if new_opaque_blocks.is_empty() {
            Vec::new()
        } else {
            let root = store.root();
            run_parallel_map(&new_opaque_blocks, MAX_WORKERS, |block| {
                encode_opaque(block, root, epoch_num)
            })?
        };
        let opaque_count = encoded_opaque.len() as u64;
        let mut by_owner: BTreeMap<String, Vec<V4Handle>> = BTreeMap::new();
        for encoded in encoded_opaque {
            by_owner
                .entry(encoded.handle.owner.clone())
                .or_default()
                .push(encoded.handle.clone());
            batch.push(encoded);
        }
        let next_opaque = insert_opaque_manifests(opaque_meta, &mut by_owner, manifest);
        Ok((next_opaque, opaque_count))
    }

    fn checkpoint_session_adapters(
        session: &mut StreamSession,
        epoch: Epoch,
    ) -> Result<Vec<V4OpaqueAdapter>> {
        let mut opaque_adapters = Vec::with_capacity(session.nodes.len());
        for node in &mut session.nodes {
            let snapshot = node.checkpoint(epoch)?;
            opaque_adapters.push(V4OpaqueAdapter::from_snapshot(node.node_id(), &snapshot));
        }
        Ok(opaque_adapters)
    }

    fn capture_sync(
        store: &mut V4Store,
        previous_opaque: &mut OpaqueHandleMap,
        session: &mut StreamSession,
        epoch: Epoch,
        manifest_root: &Path,
        retained_epochs: usize,
        retained_manifests: &mut usize,
    ) -> Result<Epoch> {
        let epoch_num = epoch.as_u64();
        let mut manifest = session.manifest_for_checkpoint(epoch_num)?;
        let opaque_adapters = Self::checkpoint_session_adapters(session, epoch)?;
        let mut batch = Vec::new();
        let (next_opaque, opaque_count) = Self::stage_opaque_operators(
            store,
            previous_opaque,
            opaque_adapters,
            epoch_num,
            &mut batch,
            &mut manifest,
        )?;
        store.persist_epoch_batch_sync(batch, 0, opaque_count)?;
        manifest.manifest_fingerprint = manifest_fingerprint(&manifest)?;
        store.publish_manifest(&manifest)?;
        *previous_opaque = next_opaque;
        Self::retain_after_publish(manifest_root, retained_epochs, retained_manifests)?;
        Ok(epoch)
    }

    fn retain_after_publish(
        manifest_root: &Path,
        retained_epochs: usize,
        retained_manifests: &mut usize,
    ) -> Result<()> {
        *retained_manifests += 1;
        if *retained_manifests > retained_epochs {
            crate::runtime::streaming::runner::checkpoint_v4_retention::retain_root_sync(
                manifest_root,
                retained_epochs,
            )?;
            *retained_manifests = retained_epochs;
        }
        Ok(())
    }
}

impl StreamSession {
    fn attach_checkpoints(
        &mut self,
        needs_async: bool,
        runtime: tokio::runtime::Runtime,
        opened: crate::runtime::streaming::checkpoint::OpenedManagedCheckpointRuntime,
        last_completed: u64,
        previous_manifest: Option<&V4Manifest>,
        retained_epochs: usize,
    ) -> Result<()> {
        if needs_async {
            self.runtime = Some(runtime);
        } else {
            release_session_runtime(runtime);
        }
        self.checkpoints = Some(SessionCheckpoints::new(
            opened,
            last_completed,
            previous_manifest,
            retained_epochs,
        )?);
        Ok(())
    }

    fn restore_nodes_parallel(
        &mut self,
        manifest_root: &Path,
        manifest: &V4Manifest,
        inflight_max_bytes: u64,
    ) -> Result<()> {
        let store = V4Store::new(manifest_root.join("lineage"));
        let budget = V4InflightBudget::new(inflight_max_bytes);
        let specs: Vec<(String, Option<usize>)> = self
            .nodes
            .iter()
            .map(|node| (node.node_id().to_owned(), node.paged_checkpoint_window()))
            .collect();
        let (outer_workers, inner_workers) = if specs.len() > 1 {
            (MAX_WORKERS, 1)
        } else {
            (1, MAX_WORKERS)
        };
        let loaded = run_parallel_map(&specs, outer_workers, |(node_id, rolling_window)| {
            load_session_node_snapshot(
                &store,
                manifest,
                node_id,
                *rolling_window,
                &budget,
                inner_workers,
            )
        })?;
        for (node, (is_rolling_paged, snapshot)) in self.nodes.iter_mut().zip(loaded) {
            if is_rolling_paged {
                node.restore_rolling_pages(&snapshot)?;
            } else {
                node.restore(&snapshot)?;
            }
        }
        Ok(())
    }

    /// # Errors
    ///
    /// Returns an error when checkpointing is disabled, the lineage already
    /// contains a manifest, storage preparation fails, or graph admission fails.
    /// Starts a fresh durable session lineage.
    pub fn new_with_checkpoints(
        plan: StreamExecutionPlan,
        config: &StreamRuntimeConfig,
        watermarks: BTreeMap<String, SessionWatermark>,
        checkpoints: crate::ManagedCheckpointRuntime,
    ) -> Result<Self> {
        if !config.checkpointing {
            return Err(session_error(
                "checkpoint storage requires checkpointing=true",
            ));
        }
        let runtime = session_runtime()?;
        let (mut session, needs_async) =
            match Self::new_with_runtime(plan, config, watermarks, true, &runtime) {
                Ok(built) => built,
                Err(error) => {
                    release_session_runtime(runtime);
                    return Err(error);
                }
            };
        let opened = match session_block_on(&runtime, checkpoints.open(session.job.cancellation()))
            .and_then(|opened| {
                SessionCheckpoints::ensure_fresh(&opened)?;
                Ok(opened)
            }) {
            Ok(opened) => opened,
            Err(error) => {
                release_session_runtime(runtime);
                return Err(error);
            }
        };
        session.attach_checkpoints(
            needs_async,
            runtime,
            opened,
            0,
            None,
            config.retained_epochs,
        )?;
        Ok(session)
    }

    fn restore_from_opened(
        &mut self,
        opened: &crate::runtime::streaming::checkpoint::OpenedManagedCheckpointRuntime,
        inflight_max_bytes: u64,
    ) -> Result<V4Manifest> {
        let (manifest, _) = SessionCheckpoints::latest_manifest(opened)?;
        if manifest.recovery_fingerprint != self.job.fingerprint() {
            return Err(session_error(
                "checkpoint recovery fingerprint differs from the plan",
            ));
        }
        let source = manifest
            .sources
            .get(self.input.binding_id.as_ref())
            .ok_or_else(|| {
                session_error("checkpoint manifest does not contain the session input")
            })?;
        self.restore_input(source)?;
        self.restore_nodes_parallel(opened.manifest_root(), &manifest, inflight_max_bytes)?;
        self.lifecycle = if source.ended {
            Lifecycle::Finished
        } else {
            Lifecycle::Open
        };
        Ok(manifest)
    }

    /// # Errors
    ///
    /// Returns an error when checkpointing is disabled, no complete session
    /// manifest exists, the job kind or fingerprint differs, or state restoration fails.
    /// Restores the highest complete durable v4 session checkpoint.
    pub fn restore(
        plan: StreamExecutionPlan,
        config: &StreamRuntimeConfig,
        watermarks: BTreeMap<String, SessionWatermark>,
        checkpoints: crate::ManagedCheckpointRuntime,
    ) -> Result<Self> {
        if !config.checkpointing {
            return Err(session_error(
                "checkpoint storage requires checkpointing=true",
            ));
        }
        let runtime = session_runtime()?;
        let built = (|| -> Result<(Self, bool, _, V4Manifest)> {
            let (mut session, needs_async) =
                Self::new_with_runtime(plan, config, watermarks, true, &runtime)?;
            let opened = session_block_on(&runtime, checkpoints.open(session.job.cancellation()))?;
            let manifest =
                session.restore_from_opened(&opened, config.checkpoint_inflight_max_bytes)?;
            Ok((session, needs_async, opened, manifest))
        })();
        let (mut session, needs_async, opened, manifest) = match built {
            Ok(parts) => parts,
            Err(error) => {
                release_session_runtime(runtime);
                return Err(error);
            }
        };
        session.attach_checkpoints(
            needs_async,
            runtime,
            opened,
            manifest.epoch,
            Some(&manifest),
            config.retained_epochs,
        )?;
        Ok(session)
    }

    /// # Errors
    ///
    /// Returns an error when the session has no durable storage, is already
    /// finished or failed, or capture, persistence or publication fails.
    /// Synchronously persists the current session state and returns its epoch.
    pub fn checkpoint(&mut self) -> Result<Epoch> {
        self.check_callable()?;
        let mut checkpoints = self.checkpoints.take().ok_or_else(|| {
            session_error(
                "invalid session.checkpoints: checkpoint requires managed checkpoint storage",
            )
        })?;
        let result = checkpoints.capture(self);
        self.checkpoints = Some(checkpoints);
        result
    }

    fn manifest_for_checkpoint(&self, epoch: u64) -> Result<V4Manifest> {
        let source = SourceV4 {
            cursor: None,
            identity_hash: "session".into(),
            next_sequence: self.input.progress.next_sequence.unwrap_or(0),
            ended: self.lifecycle == Lifecycle::Finished,
            watermark_policy: self.input.watermark_manifest_state()?,
            session_ordered_max: self.input.ordered_max_manifest(),
            session_watermark: Some(self.input.watermark_config_manifest()?),
            history: None,
        };
        let manifest = V4Manifest {
            format_version: 4,
            pipeline_name: "session".into(),
            pipeline_fingerprint: self.job.fingerprint().to_owned(),
            runtime_config_hash: String::new(),
            epoch,
            created_at: chrono::Utc::now(),
            recovery_status: "final".into(),
            job_kind: JobKind::Session,
            recovery_fingerprint: self.job.fingerprint().to_owned(),
            sources: BTreeMap::from([(self.input.binding_id.to_string(), source)]),
            operators: BTreeMap::new(),
            sinks: BTreeMap::new(),
            static_inputs: BTreeMap::new(),
            manifest_fingerprint: String::new(),
        };
        Ok(V4Manifest {
            manifest_fingerprint: manifest_fingerprint(&manifest)?,
            ..manifest
        })
    }

    fn restore_input(&mut self, source: &SourceV4) -> Result<()> {
        let mode_matches = matches!(
            (&self.input.mode, &source.watermark_policy),
            (
                WatermarkMode::Explicit,
                SourceWatermarkManifestState::SourceProvided { .. }
            ) | (
                WatermarkMode::Disabled,
                SourceWatermarkManifestState::Disabled { .. }
            ) | (
                WatermarkMode::Generated { .. },
                SourceWatermarkManifestState::BoundedOutOfOrderness { .. },
            )
        );
        if !mode_matches {
            return Err(crate::CalcFlowError::CheckpointMismatch {
                message: "checkpoint watermark policy does not match the restored session mode"
                    .into(),
            });
        }
        let expected_watermark = self.input.watermark_config_manifest()?;
        let watermark_matches = match &source.session_watermark {
            Some(persisted) => persisted == &expected_watermark,
            None => matches!(
                &expected_watermark,
                SessionWatermarkV4::SourceProvided | SessionWatermarkV4::Disabled
            ),
        };
        if !watermark_matches {
            return Err(crate::CalcFlowError::CheckpointMismatch {
                message: "checkpoint watermark configuration does not match the restored session"
                    .into(),
            });
        }
        self.input.progress.next_sequence = Some(source.next_sequence);
        self.input.progress.watermark = source.watermark_policy.last_emitted_micros();
        let ordered_event_time = match &self.input.mode {
            WatermarkMode::Generated {
                event_time,
                ordered: true,
            } => Some(event_time),
            _ => None,
        };
        self.input.progress.max_event_time = restore_ordered_maximum(source, ordered_event_time)?;
        if let WatermarkMode::Generated { event_time, .. } = &self.input.mode {
            let (observed, last) = match source.watermark_policy {
                SourceWatermarkManifestState::BoundedOutOfOrderness {
                    observed_max_micros,
                    last_emitted_micros,
                    ..
                } => (observed_max_micros, last_emitted_micros),
                _ => (None, source.watermark_policy.last_emitted_micros()),
            };
            let delay = self
                .input
                .progress
                .generator
                .as_ref()
                .map_or(Duration::from_nanos(0), |generator| {
                    generator.max_out_of_orderness()
                });
            self.input.progress.generator = Some(GeneratedWatermarkState::restore(
                event_time.clone(),
                delay,
                observed,
                last,
            ));
        }
        Ok(())
    }
}

fn restore_ordered_maximum(
    source: &SourceV4,
    event_time: Option<&ResolvedEventTimeColumn>,
) -> Result<Option<i64>> {
    let persisted = source.session_ordered_max;
    let observed = source.watermark_policy.observed_max_micros();
    match (event_time, persisted, observed) {
        (None, None, _) | (Some(_), None, None) => Ok(None),
        (Some(expected), Some(maximum), Some(_))
            if maximum.unit == SessionTimestampUnitV4::from(expected.unit) =>
        {
            Ok(Some(maximum.value))
        }
        (Some(_), None, Some(_)) => Err(session_error(
            "ordered session checkpoint lacks its raw event-time maximum",
        )),
        _ => Err(session_error(
            "ordered session checkpoint event-time unit or progress does not match the plan",
        )),
    }
}

impl From<ArrowTimestampUnit> for SessionTimestampUnitV4 {
    fn from(unit: ArrowTimestampUnit) -> Self {
        match unit {
            ArrowTimestampUnit::Second => Self::Second,
            ArrowTimestampUnit::Millisecond => Self::Millisecond,
            ArrowTimestampUnit::Microsecond => Self::Microsecond,
            ArrowTimestampUnit::Nanosecond => Self::Nanosecond,
        }
    }
}

trait SessionWatermarkManifest {
    fn last_emitted_micros(&self) -> Option<EventTime>;
    fn observed_max_micros(&self) -> Option<EventTime>;
}

impl SessionWatermarkManifest for SourceWatermarkManifestState {
    fn last_emitted_micros(&self) -> Option<EventTime> {
        match self {
            Self::SourceProvided {
                last_emitted_micros,
                ..
            }
            | Self::BoundedOutOfOrderness {
                last_emitted_micros,
                ..
            } => *last_emitted_micros,
            Self::Disabled { .. } => None,
        }
    }

    fn observed_max_micros(&self) -> Option<EventTime> {
        match self {
            Self::BoundedOutOfOrderness {
                observed_max_micros,
                ..
            } => *observed_max_micros,
            _ => None,
        }
    }
}

impl SessionInput {
    fn watermark_config_manifest(&self) -> Result<SessionWatermarkV4> {
        match &self.mode {
            WatermarkMode::Explicit => Ok(SessionWatermarkV4::SourceProvided),
            WatermarkMode::Disabled => Ok(SessionWatermarkV4::Disabled),
            WatermarkMode::Generated {
                event_time,
                ordered,
            } => {
                let generator = self.progress.generator.as_ref().ok_or_else(|| {
                    session_error("generated session watermark generator is missing")
                })?;
                let max_out_of_orderness_nanos =
                    u64::try_from(generator.max_out_of_orderness().as_nanos()).map_err(|_| {
                        session_error("generated session watermark delay exceeds the durable range")
                    })?;
                Ok(SessionWatermarkV4::Generated {
                    event_time_column: event_time.name.to_string(),
                    unit: event_time.unit.into(),
                    ordered: *ordered,
                    max_out_of_orderness_nanos,
                })
            }
        }
    }

    fn ordered_max_manifest(&self) -> Option<SessionOrderedMaximumV4> {
        match &self.mode {
            WatermarkMode::Generated {
                event_time,
                ordered: true,
            } => self
                .progress
                .max_event_time
                .map(|value| SessionOrderedMaximumV4 {
                    unit: event_time.unit.into(),
                    value,
                }),
            _ => None,
        }
    }

    fn watermark_manifest_state(&self) -> Result<SourceWatermarkManifestState> {
        let state = match &self.mode {
            WatermarkMode::Explicit => SourceWatermarkManifestState::SourceProvided {
                last_emitted_micros: self.progress.watermark,
                idle: false,
            },
            WatermarkMode::Generated { .. } => {
                let observed_max_micros = self
                    .progress
                    .generator
                    .as_ref()
                    .map(GeneratedWatermarkState::max_observed_micros)
                    .transpose()?
                    .flatten();
                SourceWatermarkManifestState::BoundedOutOfOrderness {
                    observed_max_micros,
                    last_emitted_micros: self.progress.watermark,
                    idle: false,
                }
            }
            WatermarkMode::Disabled => SourceWatermarkManifestState::Disabled { idle: false },
        };
        Ok(state)
    }
}
