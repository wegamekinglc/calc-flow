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
    ManagedMorsel, MorselCost, MorselLease, execute_managed,
};
use crate::state::v4::{
    EncodedObject, JobKind, NewObject, ObjectPayload, OpaqueObject, OperatorV4, SinkV4, SourceV4,
    V4Handle, V4InflightBudget, V4Manifest, V4OpaqueAdapter, V4Store,
    compact_sql::load_compact_sql_pages,
    encode_object, encode_opaque, manifest_fingerprint,
    native::{
        ManagedOperatorCapture, RollingPageStore, V4ObjectStore, load_native, persist_native,
    },
};
use crate::state::{
    OperatorManifestEntry, PublishedRollingPages, SinkManifestEntry, SourceManifestEntry,
    load_rolling_pages,
};
use crate::{CalcFlowError, EventTime, OperatorStateSnapshot, Result, StreamJobContext};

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
    let cost = MorselCost {
        rows: objects.len(),
        scratch_bytes: 0,
        output_bytes: objects.iter().map(|object| object.bytes.len()).sum(),
    };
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

struct ManagedNativeStore<'a> {
    store: &'a mut V4Store,
    job: &'a StreamJobContext,
}

impl<'a> ManagedNativeStore<'a> {
    fn new(store: &'a mut V4Store, job: &'a StreamJobContext) -> Self {
        Self { store, job }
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
        self.store.write_encoded_objects(encoded).await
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
        self.store.write_encoded_opaque(encoded).await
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
        self.store
            .write_encoded_objects(std::mem::take(&mut self.staged))
            .await?;
        Ok(())
    }

    fn record_carried(&mut self, count: usize) {
        self.store.record_carried(count);
    }
}

fn store_root(checkpoint: &OpenedCheckpointRuntime) -> PathBuf {
    checkpoint.manifest_root.join("lineage")
}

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

    fn load(
        self,
        store: &mut V4Store,
        manifest: &V4Manifest,
        operator_id: &str,
        budget: &V4InflightBudget,
    ) -> Result<OperatorStateSnapshot> {
        match self {
            Self::Rolling(Some(window)) => {
                load_rolling_pages(store, manifest, operator_id, window, budget)
            }
            Self::Rolling(None) => Err(CalcFlowError::CheckpointMismatch {
                message: format!("Rolling operator {operator_id:?} has no native page layout"),
            }),
            Self::CompactSql(true) => {
                let (snapshot, layout) =
                    load_compact_sql_pages(store, manifest, operator_id, budget)?;
                crate::SqlOperator::validate_compact_page_layout(&snapshot, layout)?;
                Ok(snapshot)
            }
            Self::CompactSql(false) => Err(CalcFlowError::CheckpointMismatch {
                message: format!("SQL operator {operator_id:?} has no compact page layout"),
            }),
            Self::Standard => load_native(store, manifest, operator_id),
        }
    }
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
        let mut store = V4Store::new(root);
        layouts
            .into_iter()
            .map(|(operator_id, layout)| {
                let operator = manifest.operators.get(&operator_id).ok_or_else(|| {
                    CalcFlowError::CheckpointMismatch {
                        message: format!("checkpoint lacks state for operator {operator_id:?}"),
                    }
                })?;
                let snapshot = match operator {
                    OperatorV4::Table { .. } => {
                        layout.load(&mut store, &manifest, &operator_id, &budget)
                    }
                    OperatorV4::Opaque { .. } => {
                        V4OpaqueAdapter::restore(&mut store, &manifest, &operator_id)
                    }
                }?;
                Ok((operator_id, snapshot))
            })
            .collect()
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
        let mut store = V4Store::new(root);
        handles
            .iter()
            .map(|handle| {
                store
                    .read_opaque(handle)
                    .map(|bytes| (handle.object_id.clone(), bytes))
            })
            .collect()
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

pub(super) async fn persist_epoch(
    checkpoint: &OpenedCheckpointRuntime,
    job: &StreamJobContext,
    view: AssemblyView<'_>,
    epoch: u64,
    cancellation: &crate::CancellationToken,
) -> Result<PublishedEpochSizes> {
    #[cfg(not(test))]
    let _ = cancellation;
    let mut store = V4Store::new(store_root(checkpoint));
    let sources = persist_sources(view.sources);
    let (operators, rolling_pages) = persist_operators(&mut store, job, view, epoch).await?;
    let sinks = persist_sinks(&mut store, job, view, epoch).await?;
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
    validate_participants(checkpoint, &manifest, view)?;
    #[cfg(all(test, unix))]
    let real_parent_sync_failure = checkpoint.faults.is_armed(
        super::CheckpointFaultPoint::ManifestParentSync,
        super::CheckpointFaultMode::Io,
    );
    #[cfg(all(test, unix))]
    if real_parent_sync_failure {
        store.fail_parent_sync_for_test(checkpoint.faults.parent_sync_os_failure_probe());
    }
    let publication = tokio::task::spawn_blocking(move || -> Result<PublishedEpochSizes> {
        store.publish_manifest(&manifest)?;
        Ok(PublishedEpochSizes {
            state_bytes: store.stats().object_bytes_written,
            manifest_bytes: store.stats().published_manifest_bytes,
        })
    })
    .await
    .map_err(|_| CalcFlowError::RecoveryRequired {
        pipeline_name: checkpoint.identity.pipeline_name.clone(),
        message: "v4 manifest worker exited without reporting the publication outcome".into(),
    })?;
    #[cfg(all(test, unix))]
    if real_parent_sync_failure
        && matches!(publication, Err(CalcFlowError::RecoveryRequired { .. }))
    {
        let _ = checkpoint.inject_fault(
            super::CheckpointFaultPoint::ManifestParentSync,
            cancellation,
        );
    }
    let sizes = publication?;
    #[cfg(test)]
    if !matches!(
        checkpoint.inject_fault(super::CheckpointFaultPoint::ManifestRename, cancellation),
        Ok(false)
    ) {
        return Err(CalcFlowError::RecoveryRequired {
            pipeline_name: checkpoint.identity.pipeline_name.clone(),
            message: "v4 manifest rename outcome is unknown".into(),
        });
    }
    #[cfg(test)]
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
    for pages in rolling_pages {
        pages.publish();
    }
    Ok(sizes)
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
                let mut managed = ManagedNativeStore::new(store, job);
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
                    staged: Vec::new(),
                };
                let (operator, pages) = capture
                    .persist(&mut managed, node_id, epoch, progress, output_frontier)
                    .await?;
                rolling_pages.push(pages);
                operator
            }
            Some(ManagedOperatorCapture::CompactSql(capture)) => {
                let mut managed = ManagedNativeStore::new(store, job);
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
                let adapter = V4OpaqueAdapter::from_snapshot(node_id, snapshot);
                let encoded = encode_objects(
                    job,
                    node_id,
                    adapter.blocks_for_encoding(),
                    store.root().to_owned(),
                    epoch,
                )
                .await?;
                let (mut operator, _) = adapter.persist_preencoded(store, encoded).await?;
                if let OperatorV4::Opaque {
                    progress: current,
                    output_frontier: frontier,
                    ..
                } = &mut operator
                {
                    *current = progress;
                    *frontier = output_frontier;
                }
                operator
            }
        };
        operators.insert(node_id.clone(), operator);
    }
    Ok((operators, rolling_pages))
}

async fn persist_sinks(
    store: &mut V4Store,
    job: &StreamJobContext,
    view: AssemblyView<'_>,
    epoch: u64,
) -> Result<BTreeMap<String, SinkV4>> {
    let mut sinks = BTreeMap::new();
    for entries in view.sink_outputs.values() {
        for (sink_id, entry) in entries {
            let blocks = match view.sink_captures.get(sink_id) {
                Some(segments) => {
                    write_bytes_batch(store, job, sink_id, segments.iter(), epoch).await?
                }
                None => Vec::new(),
            };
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

async fn write_bytes_batch<'a>(
    store: &mut V4Store,
    job: &StreamJobContext,
    owner: &str,
    segments: impl IntoIterator<Item = (&'a String, &'a Vec<u8>)>,
    epoch: u64,
) -> Result<Vec<V4Handle>> {
    let segments: Vec<(&String, &Vec<u8>)> = segments.into_iter().collect();
    if segments.is_empty() {
        return Ok(Vec::new());
    }
    let objects = segments
        .iter()
        .map(|(segment_id, bytes)| {
            let sha256 = hex::encode(Sha256::digest(bytes));
            OpaqueObject {
                owner: owner.into(),
                object_id: (*segment_id).clone(),
                generation: epoch,
                bytes: (*bytes).clone().into(),
                sha256,
            }
        })
        .collect::<Vec<_>>();
    let encoded = encode_objects(job, owner, objects, store.root().to_owned(), epoch).await?;
    let encoded = store.write_encoded_opaque(encoded).await?;
    let handles = encoded
        .into_iter()
        .map(|object| (object.handle.object_id.clone(), object.handle))
        .collect::<BTreeMap<_, _>>();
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
        let handles = write_bytes_batch(&mut store, &job, "sink", segments.iter(), 7)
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
            let mut managed = ManagedNativeStore::new(&mut store, &job);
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
        let mut managed = ManagedNativeStore::new(&mut store, &job);
        let operator = persist_native(&mut managed, "join", capture(), 1, BTreeMap::new(), None)
            .await
            .unwrap();
        let OperatorV4::Table { partitions, .. } = operator else {
            panic!("native write must produce table state")
        };
        assert_eq!(partitions.len(), 1);
        assert!(managed.store.stats().content_hashes > 0);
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
}
