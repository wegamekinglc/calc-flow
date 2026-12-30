//! Live Runner persistence and recovery for checkpoint-v4 participant state.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::Arc,
};

use chrono::Utc;
use sha2::{Digest, Sha256};

use super::super::checkpoint_runtime::OpenedCheckpointRuntime;
use crate::pipeline::{CompiledStreamOperator, RuntimeStreamNode};
use crate::runtime::streaming::morsel_pool::{
    ManagedMorsel, ManagedMorselRunner, MorselCost, MorselLease, execute_managed,
};
use crate::state::v4::{
    EncodedObject, JobKind, NewObject, ObjectPayload, OpaqueObject, OperatorV4, SinkV4, SourceV4,
    V4Handle, V4InflightBudget, V4Manifest, V4OpaqueAdapter, V4Store,
    compact_sql::load_compact_sql_pages_parallel,
    encode_object, encode_opaque, manifest_fingerprint,
    native::{
        ManagedOperatorCapture, RollingPageStore, V4ObjectStore, load_native_parallel,
        persist_native,
    },
    store::{MAX_WORKERS, run_parallel_map},
};
use crate::state::{
    OperatorManifestEntry, PublishedRollingPages, SinkManifestEntry, SourceManifestEntry,
    load_rolling_pages_parallel,
};
use crate::{CalcFlowError, EventTime, OperatorStateSnapshot, Result, StreamJobContext};

const MAX_ENCODE_LANES: usize = 8;

pub(super) type OpaqueContentKey = (String, u64, String);
pub(super) type OpaqueHandleMap = BTreeMap<OpaqueContentKey, V4Handle>;

pub(super) fn seed_previous_opaque(manifest: Option<&V4Manifest>) -> OpaqueHandleMap {
    let mut previous = OpaqueHandleMap::new();
    let Some(manifest) = manifest else {
        return previous;
    };
    for (owner, operator) in &manifest.operators {
        if let OperatorV4::Opaque { blocks, .. } = operator {
            index_opaque_handles(&mut previous, owner, blocks);
        }
    }
    for (sink_id, sink) in &manifest.sinks {
        index_opaque_handles(&mut previous, sink_id, &sink.blocks);
    }
    previous
}

fn index_opaque_handles(target: &mut OpaqueHandleMap, owner: &str, handles: &[V4Handle]) {
    for handle in handles {
        target.insert(
            (owner.to_owned(), handle.byte_len, handle.sha256.clone()),
            handle.clone(),
        );
    }
}

fn encoding_lanes(job: &StreamJobContext, count: usize) -> Option<usize> {
    if count <= 1 {
        return None;
    }
    let owner = job.morsel_owner()?;
    let workers =
        tokio::runtime::Handle::try_current().map_or(1, |handle| handle.metrics().num_workers());
    let lanes = owner.parallelism(workers).min(count).min(MAX_ENCODE_LANES);
    (lanes >= 2).then_some(lanes)
}

fn split_balanced<T>(items: Vec<T>, lanes: usize) -> Vec<Vec<T>> {
    let total = items.len();
    let base = total / lanes;
    let rem = total % lanes;
    let mut iter = items.into_iter();
    (0..lanes)
        .map(|lane| {
            let count = base + usize::from(lane < rem);
            iter.by_ref().take(count).collect()
        })
        .collect()
}

#[derive(Clone, Copy)]
pub(super) struct AssemblyView<'a> {
    pub sources: &'a BTreeMap<String, SourceManifestEntry>,
    pub operator_snapshots: &'a BTreeMap<String, OperatorStateSnapshot>,
    pub native_captures: &'a BTreeMap<String, ManagedOperatorCapture>,
    pub operator_progress: &'a BTreeMap<String, OperatorManifestEntry>,
    pub operator_frontiers: &'a BTreeMap<String, Option<EventTime>>,
    pub sink_outputs: &'a BTreeMap<String, BTreeMap<String, SinkManifestEntry>>,
    pub sink_captures: &'a BTreeMap<String, BTreeMap<String, Vec<u8>>>,
}

struct OpaqueEncodingWork {
    objects: Vec<OpaqueObject>,
    root: PathBuf,
    epoch: u64,
}

impl OpaqueEncodingWork {
    fn run(self, lease: &MorselLease) -> Result<Vec<EncodedObject>> {
        self.objects
            .into_iter()
            .map(|object| {
                lease.check()?;
                encode_opaque(&object, &self.root, self.epoch)
            })
            .collect()
    }
}

pub(super) async fn encode_objects(
    job: &StreamJobContext,
    owner: &str,
    objects: Vec<OpaqueObject>,
    root: PathBuf,
    epoch: u64,
) -> Result<Vec<EncodedObject>> {
    if let Some(lanes) = encoding_lanes(job, objects.len()) {
        return encode_objects_parallel(job, owner, objects, root, epoch, lanes).await;
    }
    let cost = opaque_encoding_cost(&objects);
    execute_managed(
        job,
        owner,
        None,
        ManagedMorsel::new(
            OpaqueEncodingWork {
                objects,
                root,
                epoch,
            },
            cost,
            OpaqueEncodingWork::run,
        ),
        |error| error,
    )
    .await
}

fn opaque_encoding_cost(objects: &[OpaqueObject]) -> MorselCost {
    MorselCost {
        rows: objects.len(),
        scratch_bytes: 0,
        output_bytes: objects.iter().map(|object| object.bytes.len()).sum(),
    }
}

async fn encode_objects_parallel(
    job: &StreamJobContext,
    owner: &str,
    objects: Vec<OpaqueObject>,
    root: PathBuf,
    epoch: u64,
    lanes: usize,
) -> Result<Vec<EncodedObject>> {
    let runner = ManagedMorselRunner::new(job, Some(lanes))?;
    let chunks = split_balanced(objects, lanes);
    let futures = chunks.into_iter().map(|chunk| {
        let cost = opaque_encoding_cost(&chunk);
        let work = OpaqueEncodingWork {
            objects: chunk,
            root: root.clone(),
            epoch,
        };
        runner.execute(
            owner,
            None,
            ManagedMorsel::new(work, cost, OpaqueEncodingWork::run),
            |error| error,
        )
    });
    let encoded_chunks = futures::future::try_join_all(futures).await?;
    Ok(encoded_chunks.into_iter().flatten().collect())
}

struct NativeEncodingWork {
    objects: Vec<NewObject>,
    root: PathBuf,
    epoch: u64,
}

impl NativeEncodingWork {
    fn run(self, lease: &MorselLease) -> Result<Vec<EncodedObject>> {
        self.objects
            .into_iter()
            .map(|object| {
                lease.check()?;
                encode_object(&object, &self.root, self.epoch)
            })
            .collect()
    }
}

pub(super) async fn encode_new_objects(
    job: &StreamJobContext,
    owner: &str,
    objects: Vec<NewObject>,
    root: PathBuf,
    epoch: u64,
) -> Result<Vec<EncodedObject>> {
    if let Some(lanes) = encoding_lanes(job, objects.len()) {
        return encode_new_objects_parallel(job, owner, objects, root, epoch, lanes).await;
    }
    let cost = MorselCost {
        rows: objects.len(),
        scratch_bytes: 0,
        output_bytes: 0,
    };
    execute_managed(
        job,
        owner,
        None,
        ManagedMorsel::new(
            NativeEncodingWork {
                objects,
                root,
                epoch,
            },
            cost,
            NativeEncodingWork::run,
        ),
        |error| error,
    )
    .await
}

async fn encode_new_objects_parallel(
    job: &StreamJobContext,
    owner: &str,
    objects: Vec<NewObject>,
    root: PathBuf,
    epoch: u64,
    lanes: usize,
) -> Result<Vec<EncodedObject>> {
    let runner = ManagedMorselRunner::new(job, Some(lanes))?;
    let chunks = split_balanced(objects, lanes);
    let futures = chunks.into_iter().map(|chunk| {
        let cost = MorselCost {
            rows: chunk.len(),
            scratch_bytes: 0,
            output_bytes: 0,
        };
        let work = NativeEncodingWork {
            objects: chunk,
            root: root.clone(),
            epoch,
        };
        runner.execute(
            owner,
            None,
            ManagedMorsel::new(work, cost, NativeEncodingWork::run),
            |error| error,
        )
    });
    let encoded_chunks = futures::future::try_join_all(futures).await?;
    Ok(encoded_chunks.into_iter().flatten().collect())
}

#[derive(Default)]
struct EpochEncodedBatch {
    encoded: Vec<EncodedObject>,
    content_hashes: u64,
    opaque_blocks: u64,
}

impl EpochEncodedBatch {
    fn stage_native(&mut self, encoded: Vec<EncodedObject>) -> Vec<EncodedObject> {
        self.content_hashes += encoded.len() as u64;
        self.encoded.extend(encoded.iter().cloned());
        encoded
    }

    fn stage_opaque(&mut self, encoded: Vec<EncodedObject>) -> Vec<EncodedObject> {
        self.opaque_blocks += encoded.len() as u64;
        self.encoded.extend(encoded.iter().cloned());
        encoded
    }

    fn stage_native_into(&mut self, encoded: Vec<EncodedObject>) {
        self.content_hashes += encoded.len() as u64;
        self.encoded.extend(encoded);
    }

    fn stage_opaque_handles(&mut self, encoded: Vec<EncodedObject>) -> Vec<V4Handle> {
        self.opaque_blocks += encoded.len() as u64;
        let handles = encoded.iter().map(|object| object.handle.clone()).collect();
        self.encoded.extend(encoded);
        handles
    }
}

struct EpochOpaqueContext<'a> {
    previous: &'a OpaqueHandleMap,
    next: OpaqueHandleMap,
    used_paths: BTreeSet<String>,
    carried: usize,
}

impl<'a> EpochOpaqueContext<'a> {
    fn new(previous: &'a OpaqueHandleMap) -> Self {
        Self {
            previous,
            next: OpaqueHandleMap::new(),
            used_paths: BTreeSet::new(),
            carried: 0,
        }
    }

    fn reusable_handle(
        &mut self,
        store: &V4Store,
        epoch: u64,
        block: &OpaqueObject,
    ) -> Option<V4Handle> {
        let key = (
            block.owner.clone(),
            block.bytes.len() as u64,
            block.sha256.clone(),
        );
        let prev = self.previous.get(&key)?;
        if prev.epoch > epoch
            || !store.object_exists(prev)
            || !self.used_paths.insert(prev.relative_path.clone())
        {
            return None;
        }
        self.carried += 1;
        Some(V4Handle {
            owner: prev.owner.clone(),
            epoch: prev.epoch,
            object_id: block.object_id.clone(),
            relative_path: prev.relative_path.clone(),
            byte_len: prev.byte_len,
            sha256: prev.sha256.clone(),
        })
    }

    fn record_next(&mut self, owner: &str, handles: &[V4Handle]) {
        index_opaque_handles(&mut self.next, owner, handles);
    }
}

struct ManagedNativeStore<'a> {
    store: &'a mut V4Store,
    job: &'a StreamJobContext,
    batch: &'a mut EpochEncodedBatch,
}

impl<'a> ManagedNativeStore<'a> {
    fn new(
        store: &'a mut V4Store,
        job: &'a StreamJobContext,
        batch: &'a mut EpochEncodedBatch,
    ) -> Self {
        Self { store, job, batch }
    }
}

#[async_trait::async_trait]
impl V4ObjectStore for ManagedNativeStore<'_> {
    async fn write_objects(
        &mut self,
        epoch: u64,
        objects: Vec<NewObject>,
    ) -> Result<Vec<EncodedObject>> {
        let encoded = encode_new_objects(
            self.job,
            "native-v4-objects",
            objects,
            self.store.root().to_owned(),
            epoch,
        )
        .await?;
        Ok(self.batch.stage_native(encoded))
    }

    async fn write_opaque(
        &mut self,
        epoch: u64,
        objects: Vec<OpaqueObject>,
    ) -> Result<Vec<EncodedObject>> {
        let encoded = encode_objects(
            self.job,
            "native-v4-opaque",
            objects,
            self.store.root().to_owned(),
            epoch,
        )
        .await?;
        Ok(self.batch.stage_opaque(encoded))
    }

    fn record_carried(&mut self, count: usize) {
        self.store.record_carried(count);
    }

    fn compact_sql_root(&self) -> Option<&Path> {
        Some(self.store.root())
    }

    fn read_epoch_manifest(&self, epoch: u64) -> Result<Option<V4Manifest>> {
        self.store.read_epoch_manifest(epoch)
    }

    fn read_object(&mut self, handle: &V4Handle) -> Result<ObjectPayload> {
        self.store.read_object(handle)
    }
}

struct ManagedRollingStore<'a> {
    store: &'a mut V4Store,
    job: &'a StreamJobContext,
    batch: &'a mut EpochEncodedBatch,
    staged: Vec<EncodedObject>,
}

#[async_trait::async_trait]
impl RollingPageStore for ManagedRollingStore<'_> {
    async fn stage_pages(&mut self, epoch: u64, objects: Vec<NewObject>) -> Result<Vec<V4Handle>> {
        let encoded = encode_new_objects(
            self.job,
            "native-v4-objects",
            objects,
            self.store.root().to_owned(),
            epoch,
        )
        .await?;
        let handles = encoded.iter().map(|object| object.handle.clone()).collect();
        self.staged.extend(encoded);
        Ok(handles)
    }

    async fn commit_pages(&mut self) -> Result<()> {
        // The root index can be encoded from staged handles before any object reaches disk.
        self.batch
            .stage_native_into(std::mem::take(&mut self.staged));
        Ok(())
    }

    fn record_carried(&mut self, count: usize) {
        self.store.record_carried(count);
    }
}

fn store_root(checkpoint: &OpenedCheckpointRuntime) -> PathBuf {
    checkpoint.manifest_root.join("lineage")
}

#[derive(Clone, Copy)]
enum PageRestoreLayout {
    Standard,
    Rolling(Option<usize>),
    CompactSql(bool),
}

impl PageRestoreLayout {
    fn prepare(operator: &CompiledStreamOperator) -> Self {
        match operator {
            CompiledStreamOperator::Rolling(rolling) => {
                Self::Rolling(rolling.paged_checkpoint_window())
            }
            CompiledStreamOperator::Sql(sql) => {
                Self::CompactSql(sql.supports_compact_page_checkpoint())
            }
            _ => Self::Standard,
        }
    }

    fn load_parallel(
        self,
        store: &V4Store,
        manifest: &V4Manifest,
        operator_id: &str,
        budget: &V4InflightBudget,
        max_workers: usize,
    ) -> Result<OperatorStateSnapshot> {
        match self {
            Self::Rolling(Some(window)) => load_rolling_pages_parallel(
                store,
                manifest,
                operator_id,
                window,
                budget,
                max_workers,
            ),
            Self::Rolling(None) => Err(CalcFlowError::CheckpointMismatch {
                message: format!("Rolling operator {operator_id:?} has no native page layout"),
            }),
            Self::CompactSql(true) => {
                let (snapshot, layout) = load_compact_sql_pages_parallel(
                    store,
                    manifest,
                    operator_id,
                    budget,
                    max_workers,
                )?;
                crate::SqlOperator::validate_compact_page_layout(&snapshot, layout)?;
                Ok(snapshot)
            }
            Self::CompactSql(false) => Err(CalcFlowError::CheckpointMismatch {
                message: format!("SQL operator {operator_id:?} has no compact page layout"),
            }),
            Self::Standard => {
                load_native_parallel(store, manifest, operator_id, budget, max_workers)
            }
        }
    }
}

fn restore_operator_snapshot(
    store: &V4Store,
    manifest: &V4Manifest,
    operator_id: &str,
    layout: PageRestoreLayout,
    budget: &V4InflightBudget,
    inner_workers: usize,
) -> Result<(String, OperatorStateSnapshot)> {
    let operator =
        manifest
            .operators
            .get(operator_id)
            .ok_or_else(|| CalcFlowError::CheckpointMismatch {
                message: format!("checkpoint lacks state for operator {operator_id:?}"),
            })?;
    let snapshot = match operator {
        OperatorV4::Table { .. } => {
            layout.load_parallel(store, manifest, operator_id, budget, inner_workers)
        }
        OperatorV4::Opaque { .. } => V4OpaqueAdapter::restore_parallel_budgeted(
            store,
            manifest,
            operator_id,
            budget,
            inner_workers,
        ),
    }?;
    Ok((operator_id.to_owned(), snapshot))
}

#[cfg(test)]
static SNAPSHOT_MANIFEST_HANDOFFS: std::sync::OnceLock<std::sync::Mutex<BTreeMap<usize, usize>>> =
    std::sync::OnceLock::new();

#[cfg(test)]
fn record_snapshot_manifest_handoff(source: usize, worker: &Arc<V4Manifest>) {
    SNAPSHOT_MANIFEST_HANDOFFS
        .get_or_init(|| std::sync::Mutex::new(BTreeMap::new()))
        .lock()
        .unwrap()
        .insert(source, Arc::as_ptr(worker) as usize);
}

#[cfg(test)]
pub(super) fn take_snapshot_manifest_handoff(source: usize) -> Option<usize> {
    SNAPSHOT_MANIFEST_HANDOFFS
        .get_or_init(|| std::sync::Mutex::new(BTreeMap::new()))
        .lock()
        .unwrap()
        .remove(&source)
}

pub(super) async fn load_operator_snapshot(
    checkpoint: &OpenedCheckpointRuntime,
    manifest: &Arc<V4Manifest>,
    node: &RuntimeStreamNode,
) -> Result<OperatorStateSnapshot> {
    let root = store_root(checkpoint);
    let manifest = Arc::clone(manifest);
    let operator_id = node.operator_id.as_str().to_owned();
    let layout = PageRestoreLayout::prepare(&node.operator);
    let budget = V4InflightBudget::new(checkpoint.config.checkpoint_inflight_max_bytes);
    tokio::task::spawn_blocking(move || {
        let store = V4Store::new(root);
        let (_, snapshot) = restore_operator_snapshot(
            &store,
            &manifest,
            &operator_id,
            layout,
            &budget,
            MAX_WORKERS,
        )?;
        Ok(snapshot)
    })
    .await
    .map_err(|error| CalcFlowError::Internal {
        message: format!("checkpoint-v4 restore worker failed: {error}"),
    })?
}

pub(super) async fn load_snapshots<'a>(
    checkpoint: &OpenedCheckpointRuntime,
    manifest: &Arc<V4Manifest>,
    nodes: impl IntoIterator<Item = &'a RuntimeStreamNode>,
) -> Result<BTreeMap<String, OperatorStateSnapshot>> {
    let root = store_root(checkpoint);
    #[cfg(test)]
    let manifest_source = Arc::as_ptr(manifest) as usize;
    let manifest = Arc::clone(manifest);
    let layouts = nodes
        .into_iter()
        .map(|node| {
            (
                node.operator_id.as_str().to_owned(),
                PageRestoreLayout::prepare(&node.operator),
            )
        })
        .collect::<Vec<_>>();
    let budget = V4InflightBudget::new(checkpoint.config.checkpoint_inflight_max_bytes);
    tokio::task::spawn_blocking(move || {
        #[cfg(test)]
        record_snapshot_manifest_handoff(manifest_source, &manifest);
        let store = V4Store::new(root);
        let (outer_workers, inner_workers) = if layouts.len() > 1 {
            (MAX_WORKERS, 1)
        } else {
            (1, MAX_WORKERS)
        };
        let restored = run_parallel_map(&layouts, outer_workers, |(operator_id, layout)| {
            restore_operator_snapshot(
                &store,
                &manifest,
                operator_id,
                *layout,
                &budget,
                inner_workers,
            )
        })?;
        Ok(restored.into_iter().collect())
    })
    .await
    .map_err(|error| CalcFlowError::Internal {
        message: format!("checkpoint-v4 restore worker failed: {error}"),
    })?
}

pub(in crate::runtime::streaming) async fn load_sink_segments(
    checkpoint: &OpenedCheckpointRuntime,
    entry: &SinkV4,
) -> Result<BTreeMap<String, Vec<u8>>> {
    let root = store_root(checkpoint);
    let handles = entry.blocks.clone();
    tokio::task::spawn_blocking(move || {
        let store = V4Store::new(root);
        let loaded = run_parallel_map(&handles, MAX_WORKERS, |handle| {
            store
                .read_opaque_owned(handle)
                .map(|bytes| (handle.object_id.clone(), bytes))
        })?;
        Ok(loaded.into_iter().collect())
    })
    .await
    .map_err(|error| CalcFlowError::Internal {
        message: format!("checkpoint-v4 sink restore worker failed: {error}"),
    })?
}

pub(super) struct PublishedEpochSizes {
    pub(super) state_bytes: u64,
    pub(super) manifest_bytes: u64,
}

fn build_epoch_manifest(
    checkpoint: &OpenedCheckpointRuntime,
    epoch: u64,
    sources: BTreeMap<String, SourceV4>,
    operators: BTreeMap<String, OperatorV4>,
    sinks: BTreeMap<String, SinkV4>,
) -> Result<V4Manifest> {
    let mut manifest = V4Manifest {
        format_version: 4,
        pipeline_name: checkpoint.identity.pipeline_name.clone(),
        pipeline_fingerprint: checkpoint.identity.pipeline_fingerprint.clone(),
        runtime_config_hash: checkpoint.identity.runtime_config_hash.clone(),
        epoch,
        created_at: Utc::now(),
        recovery_status: "final".into(),
        job_kind: JobKind::Runner,
        recovery_fingerprint: checkpoint.identity.pipeline_fingerprint.clone(),
        sources,
        operators,
        sinks,
        static_inputs: checkpoint.identity.static_inputs.clone(),
        manifest_fingerprint: String::new(),
    };
    manifest.manifest_fingerprint = manifest_fingerprint(&manifest)?;
    Ok(manifest)
}

fn publish_rolling_pages(rolling_pages: Vec<PublishedRollingPages>) {
    for pages in rolling_pages {
        pages.publish();
    }
}

pub(super) async fn persist_epoch(
    checkpoint: &OpenedCheckpointRuntime,
    job: &StreamJobContext,
    view: AssemblyView<'_>,
    epoch: u64,
    previous_opaque: &OpaqueHandleMap,
    cancellation: &crate::CancellationToken,
) -> Result<(PublishedEpochSizes, OpaqueHandleMap)> {
    let mut store = V4Store::new(store_root(checkpoint));
    let mut batch = EpochEncodedBatch::default();
    let mut opaque_ctx = EpochOpaqueContext::new(previous_opaque);
    let sources = persist_sources(view.sources);
    let (operators, rolling_pages) =
        persist_operators(&mut store, job, &mut batch, &mut opaque_ctx, view, epoch).await?;
    let sinks = persist_sinks(&store, job, &mut batch, &mut opaque_ctx, view, epoch).await?;
    store.record_carried(opaque_ctx.carried);
    let manifest = build_epoch_manifest(checkpoint, epoch, sources, operators, sinks)?;
    validate_participants(checkpoint, &manifest, view)?;
    store
        .persist_epoch_batch(batch.encoded, batch.content_hashes, batch.opaque_blocks)
        .await?;
    let sizes =
        publish_manifest_durable(checkpoint, store, manifest, job.job_id(), cancellation).await?;
    publish_rolling_pages(rolling_pages);
    Ok((sizes, opaque_ctx.next))
}

async fn spawn_manifest_publication(
    pipeline_name: &str,
    mut store: V4Store,
    manifest: V4Manifest,
    job_id: u64,
    cancellation: crate::CancellationToken,
) -> Result<PublishedEpochSizes> {
    tokio::task::spawn_blocking(move || -> Result<PublishedEpochSizes> {
        // State writes have settled. Also observe cancellations while this worker was queued.
        if cancellation.is_cancelled() {
            return Err(CalcFlowError::Cancelled {
                run_id: job_id.to_string(),
            });
        }
        store.publish_manifest(&manifest)?;
        Ok(PublishedEpochSizes {
            state_bytes: store.stats().object_bytes_written,
            manifest_bytes: store.stats().published_manifest_bytes,
        })
    })
    .await
    .map_err(|_| CalcFlowError::RecoveryRequired {
        pipeline_name: pipeline_name.to_string(),
        message: "v4 manifest worker exited without reporting the publication outcome".into(),
    })?
}

async fn publish_manifest_durable(
    checkpoint: &OpenedCheckpointRuntime,
    #[cfg_attr(not(all(test, unix)), allow(unused_mut))] mut store: V4Store,
    manifest: V4Manifest,
    job_id: u64,
    cancellation: &crate::CancellationToken,
) -> Result<PublishedEpochSizes> {
    #[cfg(all(test, unix))]
    let real_parent_sync_failure = arm_parent_sync_fault(checkpoint, &mut store);
    let publication = spawn_manifest_publication(
        &checkpoint.identity.pipeline_name,
        store,
        manifest,
        job_id,
        cancellation.clone(),
    )
    .await;
    #[cfg(all(test, unix))]
    record_parent_sync_fault(
        checkpoint,
        real_parent_sync_failure,
        &publication,
        cancellation,
    );
    let sizes = publication?;
    #[cfg(test)]
    inject_post_publish_faults(checkpoint, cancellation)?;
    Ok(sizes)
}

#[cfg(all(test, unix))]
fn arm_parent_sync_fault(checkpoint: &OpenedCheckpointRuntime, store: &mut V4Store) -> bool {
    let armed = checkpoint.faults.is_armed(
        super::CheckpointFaultPoint::ManifestParentSync,
        super::CheckpointFaultMode::Io,
    );
    if armed {
        store.fail_parent_sync_for_test(checkpoint.faults.parent_sync_os_failure_probe());
    }
    armed
}

#[cfg(all(test, unix))]
fn record_parent_sync_fault(
    checkpoint: &OpenedCheckpointRuntime,
    armed: bool,
    publication: &Result<PublishedEpochSizes>,
    cancellation: &crate::CancellationToken,
) {
    if armed && matches!(publication, Err(CalcFlowError::RecoveryRequired { .. })) {
        let _ = checkpoint.inject_fault(
            super::CheckpointFaultPoint::ManifestParentSync,
            cancellation,
        );
    }
}

#[cfg(test)]
fn inject_post_publish_faults(
    checkpoint: &OpenedCheckpointRuntime,
    cancellation: &crate::CancellationToken,
) -> Result<()> {
    if !matches!(
        checkpoint.inject_fault(super::CheckpointFaultPoint::ManifestRename, cancellation),
        Ok(false)
    ) {
        return Err(CalcFlowError::RecoveryRequired {
            pipeline_name: checkpoint.identity.pipeline_name.clone(),
            message: "v4 manifest rename outcome is unknown".into(),
        });
    }
    if !matches!(
        checkpoint.inject_fault(
            super::CheckpointFaultPoint::ManifestParentSync,
            cancellation
        ),
        Ok(false)
    ) {
        return Err(CalcFlowError::RecoveryRequired {
            pipeline_name: checkpoint.identity.pipeline_name.clone(),
            message: "v4 manifest parent sync outcome is unknown".into(),
        });
    }
    Ok(())
}

fn persist_sources(sources: &BTreeMap<String, SourceManifestEntry>) -> BTreeMap<String, SourceV4> {
    sources
        .iter()
        .map(|(source_id, entry)| {
            (
                source_id.clone(),
                SourceV4 {
                    cursor: entry.cursor.clone(),
                    identity_hash: entry.identity_hash.clone(),
                    next_sequence: entry.sequence,
                    ended: entry.ended,
                    watermark_policy: entry.watermark_policy.clone(),
                    session_ordered_max: None,
                    session_watermark: None,
                    history: entry.history.clone(),
                },
            )
        })
        .collect()
}

async fn persist_operators(
    store: &mut V4Store,
    job: &StreamJobContext,
    batch: &mut EpochEncodedBatch,
    opaque_ctx: &mut EpochOpaqueContext<'_>,
    view: AssemblyView<'_>,
    epoch: u64,
) -> Result<(BTreeMap<String, OperatorV4>, Vec<PublishedRollingPages>)> {
    let mut operators = BTreeMap::new();
    let mut rolling_pages = Vec::new();
    for (node_id, snapshot) in view.operator_snapshots {
        let progress = view.operator_progress[node_id].progress.clone();
        let output_frontier = view.operator_frontiers.get(node_id).copied().flatten();
        let operator = match view.native_captures.get(node_id) {
            Some(ManagedOperatorCapture::Standard(capture)) => {
                let mut managed = ManagedNativeStore::new(store, job, batch);
                persist_native(
                    &mut managed,
                    node_id,
                    capture.clone(),
                    epoch,
                    progress,
                    output_frontier,
                )
                .await?
            }
            Some(ManagedOperatorCapture::Rolling(capture)) => {
                let mut managed = ManagedRollingStore {
                    store,
                    job,
                    batch,
                    staged: Vec::new(),
                };
                let (operator, pages) = capture
                    .persist(&mut managed, node_id, epoch, progress, output_frontier)
                    .await?;
                rolling_pages.push(pages);
                operator
            }
            Some(ManagedOperatorCapture::CompactSql(capture)) => {
                let mut managed = ManagedNativeStore::new(store, job, batch);
                capture
                    .persist(
                        &mut managed,
                        node_id,
                        epoch,
                        progress,
                        output_frontier,
                        job.checkpoint_budget(),
                    )
                    .await?
            }
            None => {
                let op = OpaqueOperatorInput {
                    node_id,
                    snapshot,
                    progress,
                    output_frontier,
                };
                persist_opaque_operator(store, job, batch, opaque_ctx, epoch, op).await?
            }
        };
        operators.insert(node_id.clone(), operator);
    }
    Ok((operators, rolling_pages))
}

struct OpaqueOperatorInput<'a> {
    node_id: &'a str,
    snapshot: &'a OperatorStateSnapshot,
    progress: BTreeMap<String, crate::OperatorIngressManifestEntry>,
    output_frontier: Option<EventTime>,
}

async fn persist_opaque_operator(
    store: &V4Store,
    job: &StreamJobContext,
    batch: &mut EpochEncodedBatch,
    opaque_ctx: &mut EpochOpaqueContext<'_>,
    epoch: u64,
    op: OpaqueOperatorInput<'_>,
) -> Result<OperatorV4> {
    let (_owner, inline_metadata, state_fingerprint, blocks) =
        V4OpaqueAdapter::from_snapshot(op.node_id, op.snapshot).into_parts();
    let mut handles = Vec::with_capacity(blocks.len());
    let mut dirty = Vec::new();
    for block in blocks {
        if let Some(reused) = opaque_ctx.reusable_handle(store, epoch, &block) {
            handles.push(reused);
        } else {
            dirty.push(block);
        }
    }
    if !dirty.is_empty() {
        let encoded =
            encode_objects(job, op.node_id, dirty, store.root().to_owned(), epoch).await?;
        handles.extend(batch.stage_opaque_handles(encoded));
    }
    opaque_ctx.record_next(op.node_id, &handles);
    let mut operator = V4OpaqueAdapter::build_operator(handles, state_fingerprint, inline_metadata);
    if let OperatorV4::Opaque {
        progress: current,
        output_frontier: frontier,
        ..
    } = &mut operator
    {
        *current = op.progress;
        *frontier = op.output_frontier;
    }
    Ok(operator)
}

async fn persist_sinks(
    store: &V4Store,
    job: &StreamJobContext,
    batch: &mut EpochEncodedBatch,
    opaque_ctx: &mut EpochOpaqueContext<'_>,
    view: AssemblyView<'_>,
    epoch: u64,
) -> Result<BTreeMap<String, SinkV4>> {
    let mut sinks = BTreeMap::new();
    for entries in view.sink_outputs.values() {
        for (sink_id, entry) in entries {
            let blocks = match view.sink_captures.get(sink_id) {
                Some(segments) => {
                    stage_sink_segments(
                        store,
                        job,
                        batch,
                        opaque_ctx,
                        sink_id,
                        segments.iter(),
                        epoch,
                    )
                    .await?
                }
                None => Vec::new(),
            };
            opaque_ctx.record_next(sink_id, &blocks);
            if sinks
                .insert(
                    sink_id.clone(),
                    SinkV4 {
                        delivery: entry.delivery.clone(),
                        pre_commit: entry.pre_commit.clone(),
                        blocks,
                    },
                )
                .is_some()
            {
                return Err(CalcFlowError::CheckpointMismatch {
                    message: format!("sink {sink_id:?} is bound to multiple outputs"),
                });
            }
        }
    }
    Ok(sinks)
}

async fn stage_sink_segments<'a>(
    store: &V4Store,
    job: &StreamJobContext,
    batch: &mut EpochEncodedBatch,
    opaque_ctx: &mut EpochOpaqueContext<'_>,
    owner: &str,
    segments: impl IntoIterator<Item = (&'a String, &'a Vec<u8>)>,
    epoch: u64,
) -> Result<Vec<V4Handle>> {
    let segments: Vec<(&String, &Vec<u8>)> = segments.into_iter().collect();
    if segments.is_empty() {
        return Ok(Vec::new());
    }
    let mut handles = BTreeMap::new();
    let mut dirty = Vec::new();
    for &(segment_id, bytes) in &segments {
        let block = OpaqueObject {
            owner: owner.into(),
            object_id: segment_id.clone(),
            generation: epoch,
            bytes: bytes.clone().into(),
            sha256: hex::encode(Sha256::digest(bytes)),
        };
        if let Some(reused) = opaque_ctx.reusable_handle(store, epoch, &block) {
            handles.insert(segment_id.clone(), reused);
        } else {
            dirty.push(block);
        }
    }
    if !dirty.is_empty() {
        let encoded = encode_objects(job, owner, dirty, store.root().to_owned(), epoch).await?;
        for handle in batch.stage_opaque_handles(encoded) {
            handles.insert(handle.object_id.clone(), handle);
        }
    }
    segments
        .iter()
        .map(|(segment_id, _)| {
            handles
                .get(segment_id.as_str())
                .cloned()
                .ok_or_else(|| CalcFlowError::Internal {
                    message: format!(
                        "checkpoint sink segment {segment_id:?} lost its encoded handle"
                    ),
                })
        })
        .collect()
}

#[cfg(test)]
async fn write_bytes(
    store: &mut V4Store,
    job: &StreamJobContext,
    owner: &str,
    object_id: &str,
    bytes: Vec<u8>,
    epoch: u64,
) -> Result<V4Handle> {
    let sha256 = hex::encode(Sha256::digest(&bytes));
    let object = OpaqueObject {
        owner: owner.into(),
        object_id: object_id.into(),
        generation: epoch,
        bytes: bytes.into(),
        sha256,
    };
    let encoded = encode_objects(job, owner, vec![object], store.root().to_owned(), epoch).await?;
    let mut encoded = store.write_encoded_opaque(encoded).await?;
    Ok(encoded.remove(0).handle)
}

fn validate_participants(
    checkpoint: &OpenedCheckpointRuntime,
    manifest: &V4Manifest,
    view: AssemblyView<'_>,
) -> Result<()> {
    let expected_sinks = view
        .sink_outputs
        .values()
        .flat_map(|entries| entries.keys().cloned())
        .collect::<BTreeSet<_>>();
    if manifest.sources.keys().cloned().collect::<BTreeSet<_>>() != checkpoint.identity.source_ids
        || manifest.operators.keys().cloned().collect::<BTreeSet<_>>()
            != checkpoint.identity.operator_ids
        || expected_sinks != checkpoint.identity.sink_ids
    {
        return Err(CalcFlowError::CheckpointMismatch {
            message: "v4 manifest participants differ from the prepared job".into(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn opaque_write_requires_an_open_job_morsel_pool() {
        let directory = tempfile::tempdir().unwrap();
        let mut store = V4Store::new(directory.path().join("lineage"));
        let job = StreamJobContext::new(
            951,
            "v4-morsel-write",
            crate::JsonMap::new(),
            None,
            crate::CancellationToken::new(),
        );
        job.managed_morsel_owner().close_and_drain().await.unwrap();

        let result = write_bytes(&mut store, &job, "sink", "segment", b"payload".to_vec(), 7).await;
        assert!(matches!(result, Err(CalcFlowError::Cancelled { .. })));

        let job = StreamJobContext::new(
            952,
            "v4-morsel-write",
            crate::JsonMap::new(),
            None,
            crate::CancellationToken::new(),
        );
        let handle = write_bytes(&mut store, &job, "sink", "segment", b"payload".to_vec(), 7)
            .await
            .unwrap();
        assert_eq!(store.read_opaque(&handle).unwrap(), b"payload");
        assert_eq!(store.stats().opaque_blocks, 1);
    }

    #[tokio::test]
    async fn sink_segment_batch_preserves_manifest_order() {
        let directory = tempfile::tempdir().unwrap();
        let mut store = V4Store::new(directory.path().join("lineage"));
        let job = StreamJobContext::new(
            954,
            "v4-sink-batch",
            crate::JsonMap::new(),
            None,
            crate::CancellationToken::new(),
        );
        let segments = BTreeMap::from([
            ("a-segment".to_owned(), b"first".to_vec()),
            ("z-segment".to_owned(), b"last".to_vec()),
        ]);
        let previous = OpaqueHandleMap::new();
        let mut batch = EpochEncodedBatch::default();
        let mut opaque_ctx = EpochOpaqueContext::new(&previous);
        let handles = stage_sink_segments(
            &store,
            &job,
            &mut batch,
            &mut opaque_ctx,
            "sink",
            segments.iter(),
            7,
        )
        .await
        .unwrap();
        store
            .persist_epoch_batch(batch.encoded, batch.content_hashes, batch.opaque_blocks)
            .await
            .unwrap();
        assert_eq!(
            handles
                .iter()
                .map(|handle| handle.object_id.as_str())
                .collect::<Vec<_>>(),
            ["a-segment", "z-segment"]
        );
        assert_eq!(handles.len(), 2);
        assert_eq!(store.read_opaque(&handles[0]).unwrap(), b"first");
        assert_eq!(store.read_opaque(&handles[1]).unwrap(), b"last");
        assert_eq!(store.stats().opaque_blocks, 2);
    }

    #[tokio::test]
    async fn native_write_requires_an_open_job_morsel_pool() {
        use crate::state::v4::native::{NativeCapture, NativePage, NativePageSet, NativePartition};

        let directory = tempfile::tempdir().unwrap();
        let mut store = V4Store::new(directory.path().join("lineage"));
        let job = StreamJobContext::new(
            953,
            "v4-native-morsel-write",
            crate::JsonMap::new(),
            None,
            crate::CancellationToken::new(),
        );
        job.managed_morsel_owner().close_and_drain().await.unwrap();
        let capture = || {
            NativeCapture::new(
                crate::JsonMap::new(),
                vec![NativePartition {
                    key_group: 0,
                    pages: NativePageSet::full(vec![NativePage::json(
                        "control",
                        serde_json::json!({"rows": 1}),
                        0,
                        0..0,
                    )])
                    .unwrap(),
                }],
            )
            .unwrap()
        };
        let result = {
            let mut batch = EpochEncodedBatch::default();
            let mut managed = ManagedNativeStore::new(&mut store, &job, &mut batch);
            persist_native(&mut managed, "join", capture(), 1, BTreeMap::new(), None).await
        };
        assert!(matches!(result, Err(CalcFlowError::Cancelled { .. })));

        let job = StreamJobContext::new(
            954,
            "v4-native-morsel-write",
            crate::JsonMap::new(),
            None,
            crate::CancellationToken::new(),
        );
        let mut batch = EpochEncodedBatch::default();
        let operator = {
            let mut managed = ManagedNativeStore::new(&mut store, &job, &mut batch);
            persist_native(&mut managed, "join", capture(), 1, BTreeMap::new(), None)
                .await
                .unwrap()
        };
        store
            .persist_epoch_batch(batch.encoded, batch.content_hashes, batch.opaque_blocks)
            .await
            .unwrap();
        let OperatorV4::Table { partitions, .. } = operator else {
            panic!("native write must produce table state")
        };
        assert_eq!(partitions.len(), 1);
        assert!(store.stats().content_hashes > 0);
    }

    #[tokio::test]
    async fn history_write_requires_an_open_job_morsel_pool() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("data.json");
        std::fs::write(&path, b"payload").unwrap();
        let job = StreamJobContext::new(
            955,
            "v4-history-morsel-write",
            crate::JsonMap::new(),
            None,
            crate::CancellationToken::new(),
        );
        job.managed_morsel_owner().close_and_drain().await.unwrap();
        let history = crate::SourceHistoryContext::new(
            directory.path().join("lineage"),
            "input",
            crate::Epoch::INITIAL,
            crate::SourceHistorySpec::new(
                "test_history",
                crate::SourceHistoryLimits::new(1, 4096, 4096).unwrap(),
            )
            .unwrap(),
            None,
        )
        .unwrap()
        .with_object_store(Box::new(
            super::super::source_history::ManagedHistoryStore::new(
                directory.path().join("lineage"),
                &job,
            ),
        ));

        let result = history.archive_file("file-0", &path, 16).await;
        assert!(
            matches!(result, Err(CalcFlowError::Cancelled { .. })),
            "{result:?}"
        );

        let job = StreamJobContext::new(
            956,
            "v4-history-morsel-write",
            crate::JsonMap::new(),
            None,
            crate::CancellationToken::new(),
        );
        let history = crate::SourceHistoryContext::new(
            directory.path().join("lineage"),
            "input",
            crate::Epoch::INITIAL,
            crate::SourceHistorySpec::new(
                "test_history",
                crate::SourceHistoryLimits::new(1, 4096, 4096).unwrap(),
            )
            .unwrap(),
            None,
        )
        .unwrap()
        .with_object_store(Box::new(
            super::super::source_history::ManagedHistoryStore::new(
                directory.path().join("lineage"),
                &job,
            ),
        ));
        history.archive_file("file-0", &path, 16).await.unwrap();
        history.seal(BTreeMap::new()).unwrap();
        let bytes = history.load("file-0").await.unwrap();
        assert_eq!(bytes.bytes(), b"payload");
        assert!(history.drain().await.is_empty());
    }

    #[tokio::test]
    async fn parallel_morsel_encoding_preserves_order_for_opaque_and_native() {
        use crate::runtime::streaming::morsel_pool::JobMorselOwner;
        use crate::state::v4::ObjectKind;
        use std::sync::atomic::AtomicU64;

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("lineage");
        let owner = JobMorselOwner::new(960, 4, Arc::new(AtomicU64::new(0)));
        owner.set_worker_limit_for_test(4);
        let job = StreamJobContext::new(
            960,
            "v4-parallel-encode",
            crate::JsonMap::new(),
            None,
            crate::CancellationToken::new(),
        )
        .with_morsel_owner(owner);

        let opaque_inputs: Vec<OpaqueObject> = (0..12)
            .map(|idx| {
                let bytes = format!("opaque-{idx}").into_bytes();
                OpaqueObject {
                    owner: "op".into(),
                    object_id: format!("seg-{idx:02}"),
                    generation: 1,
                    sha256: hex::encode(Sha256::digest(&bytes)),
                    bytes: bytes.into(),
                }
            })
            .collect();
        let encoded_opaque = encode_objects(&job, "op", opaque_inputs, root.clone(), 1)
            .await
            .unwrap();
        let ids: Vec<&str> = encoded_opaque
            .iter()
            .map(|o| o.handle.object_id.as_str())
            .collect();
        let expected: Vec<String> = (0..12).map(|idx| format!("seg-{idx:02}")).collect();
        assert_eq!(ids, expected.iter().map(String::as_str).collect::<Vec<_>>());

        let native_inputs: Vec<NewObject> = (0..10)
            .map(|idx| NewObject {
                kind: ObjectKind::Page,
                owner: "native".into(),
                object_id: format!("0/{idx}/1"),
                generation: 1,
                payload: ObjectPayload::Bytes(format!("page-{idx}").into_bytes()),
            })
            .collect();
        let encoded_native = encode_new_objects(&job, "native", native_inputs, root, 1)
            .await
            .unwrap();
        assert_eq!(encoded_native.len(), 10);
        for (idx, item) in encoded_native.iter().enumerate() {
            assert_eq!(item.handle.object_id, format!("0/{idx}/1"));
        }
    }

    fn test_manifest(
        epoch: u64,
        operators: BTreeMap<String, OperatorV4>,
        sinks: BTreeMap<String, SinkV4>,
    ) -> V4Manifest {
        let mut manifest = V4Manifest {
            format_version: 4,
            pipeline_name: "carry".into(),
            pipeline_fingerprint: "f".repeat(64),
            runtime_config_hash: "cfg".into(),
            epoch,
            created_at: Utc::now(),
            recovery_status: "final".into(),
            job_kind: JobKind::Runner,
            recovery_fingerprint: "f".repeat(64),
            sources: BTreeMap::from([(
                "src".into(),
                SourceV4 {
                    cursor: None,
                    identity_hash: "id".into(),
                    next_sequence: 0,
                    ended: false,
                    watermark_policy: crate::SourceWatermarkManifestState::Disabled { idle: false },
                    session_ordered_max: None,
                    session_watermark: None,
                    history: None,
                },
            )]),
            operators,
            sinks,
            static_inputs: BTreeMap::new(),
            manifest_fingerprint: String::new(),
        };
        manifest.manifest_fingerprint = manifest_fingerprint(&manifest).unwrap();
        manifest
    }

    fn opaque_snap(epoch: u64, seg: &str, data: &[u8]) -> OperatorStateSnapshot {
        OperatorStateSnapshot {
            inline_metadata: BTreeMap::from([("epoch".into(), serde_json::json!(epoch))]),
            segments: BTreeMap::from([(seg.into(), crate::StateSegment::new(data.to_vec()))]),
        }
    }

    async fn persist_opaque_test_epoch(
        lineage: &Path,
        job: &StreamJobContext,
        epoch: u64,
        op_snaps: &BTreeMap<String, OperatorStateSnapshot>,
        sink_caps: &BTreeMap<String, BTreeMap<String, Vec<u8>>>,
        previous: &OpaqueHandleMap,
    ) -> (V4Manifest, V4Store) {
        use crate::state::{OperatorManifestEntry, SinkDeliveryManifest, SinkManifestEntry};

        let op_entry = || OperatorManifestEntry {
            progress: BTreeMap::new(),
            inline_metadata: BTreeMap::new(),
            segments: Vec::new(),
        };
        let op_progress =
            BTreeMap::from([("op_a".into(), op_entry()), ("op_b".into(), op_entry())]);
        let sink_outputs = BTreeMap::from([(
            "out".into(),
            BTreeMap::from([(
                "sink_a".into(),
                SinkManifestEntry {
                    delivery: SinkDeliveryManifest::Ordinary,
                    pre_commit: None,
                    segments: Vec::new(),
                },
            )]),
        )]);
        let (frontiers, native_captures, sources) =
            (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
        let view = AssemblyView {
            sources: &sources,
            operator_snapshots: op_snaps,
            native_captures: &native_captures,
            operator_progress: &op_progress,
            operator_frontiers: &frontiers,
            sink_outputs: &sink_outputs,
            sink_captures: sink_caps,
        };
        let mut store = V4Store::new(lineage);
        let mut batch = EpochEncodedBatch::default();
        let mut ctx = EpochOpaqueContext::new(previous);
        let (ops, _) = persist_operators(&mut store, job, &mut batch, &mut ctx, view, epoch)
            .await
            .unwrap();
        let sinks = persist_sinks(&store, job, &mut batch, &mut ctx, view, epoch)
            .await
            .unwrap();
        store.record_carried(ctx.carried);
        store
            .persist_epoch_batch(batch.encoded, batch.content_hashes, batch.opaque_blocks)
            .await
            .unwrap();
        let manifest = test_manifest(epoch, ops, sinks);
        store.publish_manifest(&manifest).unwrap();
        (manifest, store)
    }

    #[tokio::test]
    async fn cancellation_after_state_io_prevents_manifest_publication() {
        let dir = tempfile::tempdir().unwrap();
        let lineage = dir.path().join("lineage");
        let mut store = V4Store::new(&lineage);
        let encoded = store
            .write_opaque(
                1,
                vec![OpaqueObject {
                    owner: "op".into(),
                    object_id: "base".into(),
                    generation: 1,
                    sha256: hex::encode(Sha256::digest(b"state")),
                    bytes: b"state".to_vec().into(),
                }],
            )
            .await
            .unwrap();
        assert!(store.object_exists(&encoded[0].handle));
        let cancel = crate::CancellationToken::new();
        cancel.cancel();
        let manifest = test_manifest(1, BTreeMap::new(), BTreeMap::new());
        let result = spawn_manifest_publication("carry", store, manifest, 963, cancel).await;
        assert!(matches!(result, Err(CalcFlowError::Cancelled { .. })));
        assert!(!lineage.join("manifests/epoch-1.json").exists());
    }

    #[tokio::test]
    async fn carry_forward_batched_persist_and_retention_preserve_operator_and_sink_blocks() {
        let dir = tempfile::tempdir().unwrap();
        let manifest_root = dir.path().join("manifests");
        let lineage = manifest_root.join("lineage");
        let job = StreamJobContext::new(
            961,
            "v4-carry-forward",
            crate::JsonMap::new(),
            None,
            crate::CancellationToken::new(),
        );

        let op_snaps_e1 = BTreeMap::from([
            ("op_a".into(), opaque_snap(1, "s1", b"unchanged-op")),
            ("op_b".into(), opaque_snap(1, "s1", b"mutating-v1")),
        ]);
        let sink_caps_e1 = BTreeMap::from([(
            "sink_a".into(),
            BTreeMap::from([("blk".into(), b"unchanged-sink".to_vec())]),
        )]);
        let (m1, store1) = persist_opaque_test_epoch(
            &lineage,
            &job,
            1,
            &op_snaps_e1,
            &sink_caps_e1,
            &OpaqueHandleMap::new(),
        )
        .await;
        // Flat owner-scoped layout syncs only the four shared state parents plus two for the manifest (O(1)).
        assert_eq!(store1.stats().directory_creation_syncs, 4 + 2);
        assert_eq!(store1.stats().opaque_blocks, 3);

        let seeded = seed_previous_opaque(Some(&m1));
        assert_eq!(seeded.len(), 3);

        let op_snaps_e2 = BTreeMap::from([
            ("op_a".into(), opaque_snap(2, "s2", b"unchanged-op")),
            ("op_b".into(), opaque_snap(2, "s2", b"mutating-v2")),
        ]);
        let sink_caps_e2 = BTreeMap::from([(
            "sink_a".into(),
            BTreeMap::from([("blk2".into(), b"unchanged-sink".to_vec())]),
        )]);
        let (m2, store2) =
            persist_opaque_test_epoch(&lineage, &job, 2, &op_snaps_e2, &sink_caps_e2, &seeded)
                .await;
        assert_eq!(store2.stats().carried_objects, 2);
        assert_eq!(store2.stats().opaque_blocks, 1);
        assert_eq!(store2.stats().directory_creation_syncs, 4 + 2);

        let removed = super::super::checkpoint_v4_retention::retain_root(&manifest_root, 1)
            .await
            .unwrap();
        assert_eq!(removed, 1);
        let restored_a = V4OpaqueAdapter::restore_parallel(&store2, &m2, "op_a", 4).unwrap();
        assert_eq!(restored_a.segments["s2"].bytes(), b"unchanged-op");
        let restored_b = V4OpaqueAdapter::restore_parallel(&store2, &m2, "op_b", 4).unwrap();
        assert_eq!(restored_b.segments["s2"].bytes(), b"mutating-v2");
        assert_eq!(
            store2
                .read_opaque_owned(&m2.sinks["sink_a"].blocks[0])
                .unwrap(),
            b"unchanged-sink"
        );
    }

    #[tokio::test]
    async fn typed_native_restore_hashes_body_not_header_envelope() {
        use crate::state::v4::native::{NativeCapture, NativePage, NativePageSet, NativePartition};

        let dir = tempfile::tempdir().unwrap();
        let mut store = V4Store::new(dir.path().join("lineage"));
        let job = StreamJobContext::new(
            962,
            "v4-typed-digest",
            crate::JsonMap::new(),
            None,
            crate::CancellationToken::new(),
        );
        let capture = NativeCapture::new(
            crate::JsonMap::new(),
            vec![NativePartition {
                key_group: 0,
                pages: NativePageSet::full(vec![NativePage::json(
                    "control",
                    serde_json::json!({"rows": 42}),
                    0,
                    0..0,
                )])
                .unwrap(),
            }],
        )
        .unwrap();
        let mut batch = EpochEncodedBatch::default();
        let operator = {
            let mut managed = ManagedNativeStore::new(&mut store, &job, &mut batch);
            persist_native(&mut managed, "join", capture, 1, BTreeMap::new(), None)
                .await
                .unwrap()
        };
        let page_handle = batch
            .encoded
            .iter()
            .find(|obj| obj.handle.object_id == "0/0/0")
            .unwrap()
            .handle
            .clone();
        store
            .persist_epoch_batch(batch.encoded, batch.content_hashes, batch.opaque_blocks)
            .await
            .unwrap();
        let mut manifest = V4Manifest {
            format_version: 4,
            pipeline_name: "typed".into(),
            pipeline_fingerprint: "f".repeat(64),
            runtime_config_hash: "cfg".into(),
            epoch: 1,
            created_at: Utc::now(),
            recovery_status: "final".into(),
            job_kind: JobKind::Runner,
            recovery_fingerprint: "f".repeat(64),
            sources: BTreeMap::new(),
            operators: BTreeMap::from([("join".into(), operator)]),
            sinks: BTreeMap::new(),
            static_inputs: BTreeMap::new(),
            manifest_fingerprint: String::new(),
        };
        manifest.manifest_fingerprint = manifest_fingerprint(&manifest).unwrap();

        let restored =
            load_native_parallel(&store, &manifest, "join", &V4InflightBudget::default(), 4)
                .unwrap();
        let seg = &restored.segments["control"];
        let body_digest = hex::encode(Sha256::digest(seg.bytes()));
        assert_eq!(seg.sha256(), body_digest);
        assert_ne!(
            seg.sha256(),
            page_handle.sha256,
            "typed v4 handles hash HEADER||body while StateSegment::sha256 must hash body only"
        );
    }
}
