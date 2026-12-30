#![allow(
    dead_code,
    reason = "P3.4 wires the v4 store and failure injection into the checkpoint coordinator"
)]
use std::{
    collections::BTreeSet,
    io::Read,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

use super::{
    EncodedObject, NewObject, ObjectPayload, OpaqueObject, Result, V4Handle, V4Manifest,
    decode_object_owned, decode_opaque_owned, encode_object, encode_opaque, format_error, mismatch,
    object::{decode_object_owned_with_body_sha, matches_typed_object_path},
};
use crate::{CalcFlowError, StateSegment};

pub(crate) const MAX_WORKERS: usize = 8;

#[cfg(test)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DirectoryIoPhase {
    Prepare,
    SyncStaging,
    Install,
}

#[cfg(test)]
type DirectoryIoTrace =
    std::sync::Arc<std::sync::Mutex<Vec<(DirectoryIoPhase, std::thread::ThreadId)>>>;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct V4PersistenceStats {
    pub(crate) content_hashes: u64,
    pub(crate) file_syncs: u64,
    pub(crate) object_bytes_written: u64,
    pub(crate) staging_directory_syncs: u64,
    pub(crate) committed_directory_syncs: u64,
    pub(crate) directory_creation_syncs: u64,
    pub(crate) manifest_file_syncs: u64,
    pub(crate) manifest_root_syncs: u64,
    pub(crate) published_manifest_bytes: u64,
    pub(crate) read_back_hashes: u64,
    pub(crate) recovery_hashes: u64,
    pub(crate) carried_objects: u64,
    pub(crate) opaque_blocks: u64,
}

#[derive(Debug)]
pub(crate) struct V4Store {
    root: PathBuf,
    stats: V4PersistenceStats,
    #[cfg(test)]
    directory_io_trace: Option<DirectoryIoTrace>,
    #[cfg(all(test, unix))]
    real_parent_sync_failure: Option<crate::state::ManifestParentSyncOsFailureProbe>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum V4Fault {
    Write,
    Checksum,
    DiskFull,
    WorkerPanic,
}

impl V4Store {
    pub(crate) fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            stats: V4PersistenceStats::default(),
            #[cfg(test)]
            directory_io_trace: None,
            #[cfg(all(test, unix))]
            real_parent_sync_failure: None,
        }
    }

    #[cfg(all(test, unix))]
    pub(crate) fn fail_parent_sync_for_test(
        &mut self,
        probe: crate::state::ManifestParentSyncOsFailureProbe,
    ) {
        self.real_parent_sync_failure = Some(probe);
    }

    pub(crate) fn stats(&self) -> &V4PersistenceStats {
        &self.stats
    }

    pub(crate) fn record_carried(&mut self, count: usize) {
        self.stats.carried_objects += count as u64;
    }

    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    pub(crate) fn object_exists(&self, handle: &V4Handle) -> bool {
        let path = self.absolute(handle);
        std::fs::symlink_metadata(&path)
            .is_ok_and(|metadata| metadata.is_file() && metadata.len() == handle.byte_len)
    }

    pub(crate) async fn write_objects(
        &mut self,
        epoch: u64,
        objects: Vec<NewObject>,
    ) -> Result<Vec<EncodedObject>> {
        self.write_objects_inner(epoch, objects, None).await
    }

    pub(crate) async fn write_objects_with_fault(
        &mut self,
        epoch: u64,
        objects: Vec<NewObject>,
        fault: Option<V4Fault>,
    ) -> Result<Vec<EncodedObject>> {
        self.write_objects_inner(epoch, objects, fault).await
    }

    async fn write_objects_inner(
        &mut self,
        epoch: u64,
        objects: Vec<NewObject>,
        fault: Option<V4Fault>,
    ) -> Result<Vec<EncodedObject>> {
        let encoded = self.encode_objects(epoch, &objects, fault).await?;
        self.write_encoded_objects_inner(encoded, fault).await
    }

    pub(crate) async fn write_encoded_objects(
        &mut self,
        encoded: Vec<EncodedObject>,
    ) -> Result<Vec<EncodedObject>> {
        self.write_encoded_objects_inner(encoded, None).await
    }

    async fn write_encoded_objects_inner(
        &mut self,
        mut encoded: Vec<EncodedObject>,
        fault: Option<V4Fault>,
    ) -> Result<Vec<EncodedObject>> {
        sort_encoded(&mut encoded);
        self.stats.content_hashes += encoded.len() as u64;
        self.apply_fault(fault)?;
        self.persist_encoded(encoded).await
    }

    async fn encode_objects(
        &self,
        epoch: u64,
        objects: &[NewObject],
        fault: Option<V4Fault>,
    ) -> Result<Vec<EncodedObject>> {
        if objects.is_empty() {
            return Ok(Vec::new());
        }
        let root = self.root.clone();
        let owned = objects.to_vec();
        tokio::task::spawn_blocking(move || {
            assert!(
                fault != Some(V4Fault::WorkerPanic),
                "injected checkpoint-v4 worker panic"
            );
            run_parallel_map(&owned, MAX_WORKERS, |object| {
                encode_object(object, &root, epoch)
            })
        })
        .await
        .map_err(|error| worker_failure("encode", &error))?
    }

    fn apply_fault(&self, fault: Option<V4Fault>) -> Result<()> {
        let Some(fault) = fault else {
            return Ok(());
        };
        match fault {
            V4Fault::Write => Err(format_error("injected write failure".into())),
            V4Fault::Checksum => Err(mismatch("injected checksum failure".into())),
            V4Fault::DiskFull => Err(io_error(
                &self.root,
                std::io::Error::from(std::io::ErrorKind::StorageFull),
            )),
            V4Fault::WorkerPanic => Ok(()),
        }
    }

    pub(crate) async fn write_opaque(
        &mut self,
        epoch: u64,
        objects: Vec<OpaqueObject>,
    ) -> Result<Vec<EncodedObject>> {
        let encoded = self.encode_opaque(epoch, &objects).await?;
        self.write_encoded_opaque(encoded).await
    }

    pub(crate) async fn write_encoded_opaque(
        &mut self,
        mut encoded: Vec<EncodedObject>,
    ) -> Result<Vec<EncodedObject>> {
        sort_encoded(&mut encoded);
        self.stats.opaque_blocks += encoded.len() as u64;
        self.persist_encoded(encoded).await
    }

    pub(crate) fn persist_epoch_batch_sync(
        &mut self,
        mut encoded: Vec<EncodedObject>,
        content_hashes: u64,
        opaque_blocks: u64,
    ) -> Result<Vec<EncodedObject>> {
        sort_encoded(&mut encoded);
        self.stats.content_hashes += content_hashes;
        self.stats.opaque_blocks += opaque_blocks;
        if encoded.is_empty() {
            return Ok(encoded);
        }
        self.prepare_directories(&encoded)?;
        self.write_encoded_files_sync(&encoded)?;
        self.sync_staging_directories(&encoded)?;
        self.install_encoded_files(&encoded)?;
        Ok(encoded)
    }

    pub(crate) async fn persist_epoch_batch(
        &mut self,
        mut encoded: Vec<EncodedObject>,
        content_hashes: u64,
        opaque_blocks: u64,
    ) -> Result<Vec<EncodedObject>> {
        sort_encoded(&mut encoded);
        self.stats.content_hashes += content_hashes;
        self.stats.opaque_blocks += opaque_blocks;
        self.persist_encoded(encoded).await
    }

    async fn encode_opaque(
        &self,
        epoch: u64,
        objects: &[OpaqueObject],
    ) -> Result<Vec<EncodedObject>> {
        if objects.is_empty() {
            return Ok(Vec::new());
        }
        let root = self.root.clone();
        let owned = objects.to_vec();
        tokio::task::spawn_blocking(move || {
            run_parallel_map(&owned, MAX_WORKERS, |object| {
                encode_opaque(object, &root, epoch)
            })
        })
        .await
        .map_err(|error| worker_failure("opaque", &error))?
    }

    async fn persist_encoded(&mut self, encoded: Vec<EncodedObject>) -> Result<Vec<EncodedObject>> {
        if encoded.is_empty() {
            return Ok(encoded);
        }

        let (mut directory_worker, encoded) = self.prepare_directory_worker(encoded).await?;
        self.stats.directory_creation_syncs += directory_worker.stats.directory_creation_syncs;

        self.write_encoded_files(&encoded).await?;

        let (result, directory_stats) = tokio::task::spawn_blocking(move || {
            let result = directory_worker
                .sync_staging_directories(&encoded)
                .and_then(|()| directory_worker.install_encoded_files(&encoded))
                .map(|()| encoded);
            (result, directory_worker.stats)
        })
        .await
        .map_err(|error| worker_failure("object installation", &error))?;
        self.stats.staging_directory_syncs += directory_stats.staging_directory_syncs;
        self.stats.committed_directory_syncs += directory_stats.committed_directory_syncs;
        result
    }

    async fn prepare_directory_worker(
        &self,
        encoded: Vec<EncodedObject>,
    ) -> Result<(Self, Vec<EncodedObject>)> {
        let mut worker = Self {
            #[cfg(test)]
            directory_io_trace: self.directory_io_trace.clone(),
            ..Self::new(&self.root)
        };
        tokio::task::spawn_blocking(move || {
            worker.prepare_directories(&encoded)?;
            Ok((worker, encoded))
        })
        .await
        .map_err(|error| worker_failure("directory preparation", &error))?
    }

    pub(crate) fn read_opaque(&mut self, handle: &V4Handle) -> Result<Vec<u8>> {
        self.stats.recovery_hashes += 1;
        self.read_opaque_owned(handle)
    }

    pub(crate) fn read_opaque_owned(&self, handle: &V4Handle) -> Result<Vec<u8>> {
        let path = self.absolute(handle);
        let bytes = std::fs::read(&path).map_err(|source| io_error(&path, source))?;
        decode_opaque_owned(handle, bytes)
    }

    pub(crate) fn publish_manifest(&mut self, manifest: &V4Manifest) -> Result<PathBuf> {
        manifest.validate_structure()?;
        let bytes = manifest.canonical_bytes()?;
        let directory = self.root.join("manifests");
        self.create_durable_directories([directory.as_path()], sync_directory)?;
        let temporary = directory.join(format!("epoch-{}.tmp", manifest.epoch));
        let committed = directory.join(format!("epoch-{}.json", manifest.epoch));
        write_and_sync(&temporary, &bytes)?;
        self.stats.manifest_file_syncs += 1;
        link_file(&temporary, &committed, &bytes)?;
        remove_staging_file(&temporary)
            .and_then(|()| {
                #[cfg(all(test, unix))]
                if let Some(probe) = &self.real_parent_sync_failure {
                    probe.record();
                    return Err(io_error(
                        &directory,
                        std::io::Error::from(std::io::ErrorKind::PermissionDenied),
                    ));
                }
                sync_directory(&directory)
            })
            .map_err(|_| CalcFlowError::RecoveryRequired {
                pipeline_name: manifest.pipeline_name.clone(),
                message: "v4 manifest was installed but publication durability is unknown".into(),
            })?;
        self.stats.manifest_root_syncs += 1;
        self.stats.published_manifest_bytes = bytes.len() as u64;
        Ok(committed)
    }

    pub(crate) fn read_manifest(path: &Path) -> Result<V4Manifest> {
        let bytes = std::fs::read(path).map_err(|source| io_error(path, source))?;
        V4Manifest::from_bytes(&bytes)
    }

    pub(crate) fn read_epoch_manifest(&self, epoch: u64) -> Result<Option<V4Manifest>> {
        let path = self
            .root
            .join("manifests")
            .join(format!("epoch-{epoch}.json"));
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(source) => return Err(io_error(&path, source)),
        };
        V4Manifest::from_bytes(&bytes).map(Some)
    }

    pub(crate) fn read_object(&mut self, handle: &V4Handle) -> Result<ObjectPayload> {
        self.stats.recovery_hashes += 1;
        self.read_object_owned(handle)
    }

    pub(crate) fn read_object_owned(&self, handle: &V4Handle) -> Result<ObjectPayload> {
        let path = self.absolute(handle);
        let bytes = std::fs::read(&path).map_err(|source| io_error(&path, source))?;
        Ok(ObjectPayload::Bytes(
            decode_object_owned(handle, bytes)?.body,
        ))
    }

    pub(crate) fn read_object_segment_owned(&self, handle: &V4Handle) -> Result<StateSegment> {
        let path = self.absolute(handle);
        let bytes = std::fs::read(&path).map_err(|source| io_error(&path, source))?;
        let (_, body, body_sha) = decode_object_owned_with_body_sha(handle, bytes)?;
        Ok(StateSegment::from_validated(body, body_sha))
    }

    pub(crate) fn read_typed_object(
        &mut self,
        handle: &V4Handle,
        kind: super::ObjectKind,
        generation: u64,
    ) -> Result<Vec<u8>> {
        self.stats.recovery_hashes += 1;
        self.read_typed_object_owned(handle, kind, generation)
    }

    pub(crate) fn read_typed_object_owned(
        &self,
        handle: &V4Handle,
        kind: super::ObjectKind,
        generation: u64,
    ) -> Result<Vec<u8>> {
        let path = self.typed_object_path(handle, kind, generation)?;
        let limit = handle
            .byte_len
            .checked_add(1)
            .ok_or_else(|| mismatch("checkpoint-v4 typed object length overflowed".into()))?;
        let file = open_typed_object(&path, handle.byte_len)?;
        let mut bytes = Vec::with_capacity(usize::try_from(handle.byte_len).unwrap_or(0));
        file.take(limit)
            .read_to_end(&mut bytes)
            .map_err(|source| io_error(&path, source))?;
        let decoded = decode_object_owned(handle, bytes)?;
        if decoded.kind != kind {
            return Err(mismatch("checkpoint-v4 typed object kind differs".into()));
        }
        Ok(decoded.body)
    }

    pub(crate) fn read_typed_segment_owned(
        &self,
        handle: &V4Handle,
        kind: super::ObjectKind,
        generation: u64,
    ) -> Result<StateSegment> {
        let path = self.typed_object_path(handle, kind, generation)?;
        let limit = handle
            .byte_len
            .checked_add(1)
            .ok_or_else(|| mismatch("checkpoint-v4 typed object length overflowed".into()))?;
        let file = open_typed_object(&path, handle.byte_len)?;
        let mut bytes = Vec::with_capacity(usize::try_from(handle.byte_len).unwrap_or(0));
        file.take(limit)
            .read_to_end(&mut bytes)
            .map_err(|source| io_error(&path, source))?;
        let (decoded_kind, body, body_sha) = decode_object_owned_with_body_sha(handle, bytes)?;
        if decoded_kind != kind {
            return Err(mismatch("checkpoint-v4 typed object kind differs".into()));
        }
        Ok(StateSegment::from_validated(body, body_sha))
    }

    fn typed_object_path(
        &self,
        handle: &V4Handle,
        kind: super::ObjectKind,
        generation: u64,
    ) -> Result<PathBuf> {
        let lineage = self
            .root
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| mismatch("checkpoint-v4 lineage name is absent".into()))?;
        if !matches_typed_object_path(lineage, handle, kind, generation) {
            return Err(mismatch(
                "checkpoint-v4 typed object path differs from its identity".into(),
            ));
        }
        Ok(self.absolute(handle))
    }

    fn absolute(&self, handle: &V4Handle) -> PathBuf {
        self.root
            .parent()
            .unwrap_or(&self.root)
            .join(&handle.relative_path)
    }

    fn prepare_directories(&mut self, objects: &[EncodedObject]) -> Result<()> {
        #[cfg(test)]
        self.record_directory_io(DirectoryIoPhase::Prepare);
        // Staging uses a different extension in the same directory.
        let directories: BTreeSet<_> = objects
            .iter()
            .map(|object| {
                let mut directory = self.absolute(&object.handle);
                directory.pop();
                directory
            })
            .collect();
        self.create_durable_directories(directories.iter().map(PathBuf::as_path), sync_directory)
    }

    fn create_durable_directories<'a>(
        &mut self,
        directories: impl IntoIterator<Item = &'a Path>,
        sync: impl Fn(&Path) -> Result<()> + Sync,
    ) -> Result<()> {
        let parents = self.create_directories_and_collect_parents(directories)?;
        // All directory entries have been created. Settle every worker before
        // any state file or manifest is installed, including on failed retries.
        let workers = if cfg!(unix) { MAX_WORKERS } else { 1 };
        run_parallel_each(&parents, workers, |parent| {
            sync(if parent.as_os_str().is_empty() {
                Path::new(".")
            } else {
                parent
            })
        })?;
        self.stats.directory_creation_syncs += parents.len() as u64;
        Ok(())
    }

    fn create_directories_and_collect_parents<'a>(
        &self,
        directories: impl IntoIterator<Item = &'a Path>,
    ) -> Result<Vec<&'a Path>> {
        let mut parents = BTreeSet::new();
        for directory in directories {
            std::fs::create_dir_all(directory).map_err(|source| io_error(directory, source))?;
            // Include the lineage entry itself. A previous attempt may have
            // created the path but failed before syncing one of its parents.
            for parent in directory.ancestors().skip(1) {
                if !parents.insert(parent) || Some(parent) == self.root.parent() {
                    break;
                }
            }
        }
        Ok(parents.into_iter().collect())
    }

    fn write_encoded_files_sync(&mut self, objects: &[EncodedObject]) -> Result<()> {
        let object_bytes_written =
            objects
                .iter()
                .try_fold(self.stats.object_bytes_written, |total, object| {
                    total.checked_add(object.handle.byte_len).ok_or_else(|| {
                        format_error("checkpoint-v4 object byte count overflow".into())
                    })
                })?;
        let jobs: Vec<(PathBuf, &Vec<u8>)> = objects
            .iter()
            .map(|object| {
                (
                    staging_path(&self.absolute(&object.handle)),
                    object.bytes.as_ref(),
                )
            })
            .collect();
        run_parallel_each(&jobs, MAX_WORKERS, |(path, bytes)| {
            write_and_sync(path, bytes)
        })?;
        self.stats.file_syncs += objects.len() as u64;
        self.stats.object_bytes_written = object_bytes_written;
        Ok(())
    }

    async fn write_encoded_files(&mut self, objects: &[EncodedObject]) -> Result<()> {
        let object_bytes_written =
            objects
                .iter()
                .try_fold(self.stats.object_bytes_written, |total, object| {
                    total.checked_add(object.handle.byte_len).ok_or_else(|| {
                        format_error("checkpoint-v4 object byte count overflow".into())
                    })
                })?;
        let jobs: Vec<(PathBuf, std::sync::Arc<Vec<u8>>)> = objects
            .iter()
            .map(|object| {
                (
                    staging_path(&self.absolute(&object.handle)),
                    std::sync::Arc::clone(&object.bytes),
                )
            })
            .collect();
        tokio::task::spawn_blocking(move || {
            run_parallel_each(&jobs, MAX_WORKERS, |(path, bytes)| {
                write_and_sync(path, bytes)
            })
        })
        .await
        .map_err(|error| worker_failure("write", &error))??;
        self.stats.file_syncs += objects.len() as u64;
        self.stats.object_bytes_written = object_bytes_written;
        Ok(())
    }

    fn sync_staging_directories(&mut self, objects: &[EncodedObject]) -> Result<()> {
        #[cfg(test)]
        self.record_directory_io(DirectoryIoPhase::SyncStaging);
        let directories: Vec<PathBuf> = objects
            .iter()
            .filter_map(|object| {
                staging_path(&self.absolute(&object.handle))
                    .parent()
                    .map(Path::to_path_buf)
            })
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        run_parallel_each(&directories, MAX_WORKERS, |dir| sync_directory(dir))?;
        self.stats.staging_directory_syncs += directories.len() as u64;
        Ok(())
    }

    fn install_encoded_files(&mut self, objects: &[EncodedObject]) -> Result<()> {
        #[cfg(test)]
        self.record_directory_io(DirectoryIoPhase::Install);
        let items: Vec<(PathBuf, PathBuf, &Vec<u8>)> = objects
            .iter()
            .map(|object| {
                let committed = self.absolute(&object.handle);
                let staging = staging_path(&committed);
                (staging, committed, object.bytes.as_ref())
            })
            .collect();
        run_parallel_each(&items, MAX_WORKERS, |(staging, committed, bytes)| {
            install_file(staging, committed, bytes)
        })?;
        let directories: Vec<PathBuf> = items
            .iter()
            .map(|(_, committed, _)| {
                committed
                    .parent()
                    .expect("committed object has a parent")
                    .to_path_buf()
            })
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        run_parallel_each(&directories, MAX_WORKERS, |dir| sync_directory(dir))?;
        self.stats.committed_directory_syncs += directories.len() as u64;
        Ok(())
    }

    #[cfg(test)]
    fn record_directory_io(&self, phase: DirectoryIoPhase) {
        if let Some(trace) = &self.directory_io_trace {
            trace
                .lock()
                .unwrap()
                .push((phase, std::thread::current().id()));
        }
    }
}

fn run_worker_each<T: Sync>(
    items: &[T],
    cursor: &AtomicUsize,
    f: &(impl Fn(&T) -> Result<()> + Sync),
) -> Result<()> {
    loop {
        let idx = cursor.fetch_add(1, Ordering::Relaxed);
        if idx >= items.len() {
            return Ok(());
        }
        f(&items[idx])?;
    }
}

pub(crate) fn effective_v4_workers(max_workers: usize) -> usize {
    let requested = std::env::var("TOKIO_WORKER_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&count| count >= 1);
    let available = requested
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, std::num::NonZero::get));
    available.clamp(1, max_workers.max(1))
}

pub(crate) fn run_parallel_each<T: Sync>(
    items: &[T],
    max_workers: usize,
    f: impl Fn(&T) -> Result<()> + Sync,
) -> Result<()> {
    let capped = effective_v4_workers(max_workers);
    if items.len() <= 1 || capped <= 1 {
        return items.iter().try_for_each(f);
    }
    let workers = items.len().min(capped);
    let cursor = AtomicUsize::new(0);
    let work = || run_worker_each(items, &cursor, &f);
    std::thread::scope(|scope| {
        run_scoped_workers(
            workers - 1,
            || std::thread::Builder::new().spawn_scoped(scope, work),
            work,
        )
        .and_then(|()| work())
    })
}

fn run_scoped_workers<'scope>(
    workers: usize,
    mut spawn: impl FnMut() -> std::io::Result<std::thread::ScopedJoinHandle<'scope, Result<()>>>,
    work: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let mut handles = Vec::with_capacity(workers);
    let mut result = Ok(());
    for _ in 0..workers {
        let Ok(handle) = spawn() else {
            // If the OS cannot start another worker, share the same cursor on
            // the caller thread. Always settle the workers already running.
            result = work();
            break;
        };
        handles.push(handle);
    }
    for handle in handles {
        result = result.and(join_v4_worker(handle));
    }
    result
}

fn run_worker_map<T: Sync, R>(
    items: &[T],
    cursor: &AtomicUsize,
    f: &(impl Fn(&T) -> Result<R> + Sync),
) -> Result<Vec<(usize, R)>> {
    let mut local = Vec::new();
    loop {
        let idx = cursor.fetch_add(1, Ordering::Relaxed);
        if idx >= items.len() {
            return Ok(local);
        }
        local.push((idx, f(&items[idx])?));
    }
}

fn join_v4_worker<R>(handle: std::thread::ScopedJoinHandle<'_, Result<R>>) -> Result<R> {
    handle
        .join()
        .unwrap_or_else(|_| Err(format_error("checkpoint-v4 worker panicked".into())))
}

type WorkerChunk<R> = Result<Vec<(usize, R)>>;

pub(crate) fn run_parallel_map<T: Sync, R: Send>(
    items: &[T],
    max_workers: usize,
    f: impl Fn(&T) -> Result<R> + Sync,
) -> Result<Vec<R>> {
    let capped = effective_v4_workers(max_workers);
    if items.len() <= 1 || capped <= 1 {
        return items.iter().map(f).collect();
    }
    let workers = items.len().min(capped);
    let cursor = AtomicUsize::new(0);
    let (local, per_worker): (WorkerChunk<R>, Vec<WorkerChunk<R>>) = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers - 1)
            .map(|_| scope.spawn(|| run_worker_map(items, &cursor, &f)))
            .collect();
        let local = run_worker_map(items, &cursor, &f);
        let bg = handles.into_iter().map(join_v4_worker).collect();
        (local, bg)
    });
    let mut pairs = Vec::with_capacity(items.len());
    pairs.extend(local?);
    for chunk in per_worker {
        pairs.extend(chunk?);
    }
    pairs.sort_unstable_by_key(|(idx, _)| *idx);
    Ok(pairs.into_iter().map(|(_, value)| value).collect())
}

fn worker_failure(worker: &str, error: &tokio::task::JoinError) -> CalcFlowError {
    format_error(format!("checkpoint-v4 {worker} worker failed: {error}"))
}

fn sort_encoded(encoded: &mut [EncodedObject]) {
    encoded.sort_by(|left, right| {
        (
            &left.handle.owner,
            &left.handle.object_id,
            &left.handle.relative_path,
        )
            .cmp(&(
                &right.handle.owner,
                &right.handle.object_id,
                &right.handle.relative_path,
            ))
    });
}

fn staging_path(committed: &Path) -> PathBuf {
    committed.with_extension("staging")
}

fn write_and_sync(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write as _;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|source| io_error(path, source))?;
    file.write_all(bytes)
        .map_err(|source| io_error(path, source))?;
    file.sync_all().map_err(|source| io_error(path, source))
}

fn open_typed_object(path: &Path, expected_len: u64) -> Result<std::fs::File> {
    let metadata = std::fs::symlink_metadata(path).map_err(|source| io_error(path, source))?;
    if !metadata.is_file() {
        return Err(mismatch(
            "checkpoint-v4 typed object is not a regular file".into(),
        ));
    }
    if metadata.len() != expected_len {
        return Err(mismatch(
            "checkpoint-v4 typed object length differs from its handle".into(),
        ));
    }
    std::fs::File::open(path).map_err(|source| io_error(path, source))
}

#[cfg(unix)]
pub(in crate::state) fn sync_directory(path: &Path) -> Result<()> {
    std::fs::File::open(path)
        .and_then(|directory| directory.sync_all())
        .map_err(|source| io_error(path, source))
}

#[cfg(not(unix))]
#[allow(
    clippy::unnecessary_wraps,
    reason = "non-Unix directory sync keeps the Unix fallible signature"
)]
pub(in crate::state) fn sync_directory(_path: &Path) -> Result<()> {
    // Directory fsync is unavailable on non-Unix platforms; file contents are synced.
    Ok(())
}

fn install_file(staging: &Path, committed: &Path, bytes: &[u8]) -> Result<()> {
    link_file(staging, committed, bytes)?;
    remove_staging_file(staging)
}

fn remove_staging_file(staging: &Path) -> Result<()> {
    std::fs::remove_file(staging).map_err(|source| io_error(staging, source))
}

fn link_file(staging: &Path, committed: &Path, bytes: &[u8]) -> Result<()> {
    match std::fs::hard_link(staging, committed) {
        Ok(()) => Ok(()),
        Err(source) if source.kind() == std::io::ErrorKind::AlreadyExists => {
            let existing =
                std::fs::read(committed).map_err(|source| io_error(committed, source))?;
            if existing == bytes {
                Ok(())
            } else {
                Err(CalcFlowError::Conflict {
                    resource: "checkpoint-v4 object".into(),
                    key: committed.to_string_lossy().into_owned(),
                })
            }
        }
        Err(source) => Err(io_error(committed, source)),
    }
}

fn io_error(path: &Path, source: std::io::Error) -> CalcFlowError {
    CalcFlowError::Io {
        path: path.to_string_lossy().into_owned(),
        source,
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{
        DirectoryIoPhase, DirectoryIoTrace, NewObject, ObjectPayload, OpaqueObject,
        V4PersistenceStats, V4Store,
    };
    use crate::{CalcFlowError, state::v4::ObjectKind};
    use futures::FutureExt as _;
    use sha2::{Digest, Sha256};

    fn object(id: &str) -> NewObject {
        NewObject {
            kind: ObjectKind::Page,
            owner: "rolling".into(),
            object_id: id.into(),
            generation: 1,
            payload: ObjectPayload::Bytes(id.as_bytes().to_vec()),
        }
    }

    #[test]
    fn checkpoint_worker_limit_falls_back_and_joins_started_workers() {
        for available in [0, 1] {
            let mut attempts = 0;
            let mut took_over = false;
            let result = std::thread::scope(|scope| {
                super::run_scoped_workers(
                    4,
                    || {
                        attempts += 1;
                        if attempts > available {
                            return Err(std::io::ErrorKind::WouldBlock.into());
                        }
                        Ok(scope.spawn(|| Err(super::format_error("worker failed".into()))))
                    },
                    || {
                        took_over = true;
                        Ok(())
                    },
                )
            });
            assert_eq!(attempts, available + 1);
            assert!(took_over);
            assert_eq!(result.is_err(), available != 0);
        }
    }

    #[cfg(unix)]
    #[test]
    fn checkpoint_batches_parent_syncs() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join("lineage");
        let leaf = root.join("epochs/1/op/opaque/id/1");
        let mut store = V4Store::new(&root);
        let caller = std::thread::current().id();
        let dispatched = std::sync::atomic::AtomicBool::new(false);
        store
            .create_durable_directories([leaf.as_path()], |_| {
                if std::thread::current().id() != caller {
                    dispatched.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                Ok(())
            })
            .unwrap();
        assert!(dispatched.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[test]
    fn directory_sync_failure_retries_the_full_chain_for_each_epoch() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("lineage");
        let mut store = V4Store::new(&root);
        for child in [
            "manifests",
            "epochs/1/op/opaque/id/1",
            "epochs/2/op/opaque/id/2",
        ] {
            let leaf = root.join(child);
            let expected: Vec<_> = leaf
                .ancestors()
                .skip(1)
                .take_while(|path| path.starts_with(dir.path()))
                .collect();
            for failed in &expected {
                let result = store.create_durable_directories([leaf.as_path()], |path| {
                    if path == *failed {
                        Err(super::io_error(
                            path,
                            std::io::Error::other("injected failure"),
                        ))
                    } else {
                        Ok(())
                    }
                });
                assert!(result.is_err());
            }
            let synced = std::sync::Mutex::new(Vec::new());
            store
                .create_durable_directories([leaf.as_path()], |path| {
                    synced.lock().unwrap().push(path.to_owned());
                    super::sync_directory(path)
                })
                .unwrap();
            let mut actual = synced.into_inner().unwrap();
            actual.sort_unstable();
            assert_eq!(actual, expected.into_iter().rev().collect::<Vec<_>>());
        }
    }

    #[test]
    fn manifest_only_checkpoint_syncs_both_new_parent_entries() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = V4Store::new(dir.path().join("lineage"));
        let manifest = super::V4Manifest::from_bytes(include_bytes!(
            "../../../tests/fixtures/checkpoint-v4/manifest-v4.json"
        ))
        .unwrap();
        store.publish_manifest(&manifest).unwrap();
        assert_eq!(store.stats().directory_creation_syncs, 2);
        assert_eq!(store.stats().manifest_root_syncs, 1);
    }

    #[cfg(unix)]
    #[test]
    fn installed_manifest_with_failed_parent_sync_requires_recovery() {
        use crate::state::{ManifestParentSyncOsFailureProbe, v4::V4Manifest};

        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join("lineage");
        let mut store = V4Store::new(&root);
        let manifest = V4Manifest::from_bytes(include_bytes!(
            "../../../tests/fixtures/checkpoint-v4/manifest-v4.json"
        ))
        .unwrap();
        let probe = ManifestParentSyncOsFailureProbe::default();
        store.fail_parent_sync_for_test(probe.clone());

        let error = store.publish_manifest(&manifest).unwrap_err();

        assert_eq!(probe.count(), 1);
        assert!(root.join("manifests/epoch-7.json").is_file());
        assert!(matches!(
            error,
            CalcFlowError::RecoveryRequired { pipeline_name, .. }
                if pipeline_name == manifest.pipeline_name
        ));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn object_directory_io_runs_off_the_async_executor() {
        let temporary = tempfile::tempdir().unwrap();
        let mut store = V4Store::new(temporary.path().join("lineage"));
        let trace = DirectoryIoTrace::default();
        store.directory_io_trace = Some(trace.clone());
        let executor = std::thread::current().id();

        store.write_objects(7, vec![object("page")]).await.unwrap();

        let calls = trace.lock().unwrap();
        assert_eq!(
            calls.iter().map(|(phase, _)| *phase).collect::<Vec<_>>(),
            [
                DirectoryIoPhase::Prepare,
                DirectoryIoPhase::SyncStaging,
                DirectoryIoPhase::Install,
            ],
        );
        let on_executor = calls
            .iter()
            .filter_map(|(phase, thread)| (*thread == executor).then_some(*phase))
            .collect::<Vec<_>>();
        assert!(
            on_executor.is_empty(),
            "directory I/O on executor: {on_executor:?}"
        );
    }

    #[test]
    fn empty_object_persistence_completes_without_a_runtime() {
        let temporary = tempfile::tempdir().unwrap();
        let root = temporary.path().join("lineage");
        let mut store = V4Store::new(&root);
        assert!(
            store
                .write_encoded_objects(Vec::new())
                .now_or_never()
                .unwrap()
                .unwrap()
                .is_empty()
        );
        assert_eq!(*store.stats(), V4PersistenceStats::default());
        assert!(!root.exists());
    }

    #[tokio::test]
    async fn writes_objects_once_and_recovers_without_readback_hash() {
        let temporary = tempfile::tempdir().unwrap();
        let root = temporary.path().join("lineage");
        let mut store = V4Store::new(&root);
        let objects = (0..9)
            .map(|index| object(&index.to_string()))
            .collect::<Vec<_>>();
        let encoded = store.write_objects(7, objects).await.unwrap();
        assert_eq!(encoded.len(), 9);
        assert_eq!(store.stats().content_hashes, 9);
        assert_eq!(store.stats().file_syncs, 9);
        let persisted_bytes: u64 = encoded
            .iter()
            .map(|object| {
                std::fs::metadata(store.absolute(&object.handle))
                    .unwrap()
                    .len()
            })
            .sum();
        assert_eq!(store.stats().object_bytes_written, persisted_bytes);
        assert_eq!(store.stats().read_back_hashes, 0);
        assert!(store.stats().staging_directory_syncs >= 1);
        assert!(store.stats().committed_directory_syncs >= 1);
        let first = store.read_object(&encoded[0].handle).unwrap();
        let ObjectPayload::Bytes(bytes) = first else {
            panic!("bytes expected")
        };
        assert_eq!(bytes, b"0");
        assert_eq!(store.stats().recovery_hashes, 1);
    }

    #[tokio::test]
    async fn opaque_blocks_reuse_capture_digest_without_another_content_hash() {
        let temporary = tempfile::tempdir().unwrap();
        let mut store = V4Store::new(temporary.path().join("lineage"));
        let bytes = b"legacy-state-segment".to_vec();
        let object = OpaqueObject {
            owner: "sql".into(),
            object_id: "base".into(),
            generation: 4,
            sha256: hex::encode(Sha256::digest(&bytes)),
            bytes: bytes.clone().into(),
        };
        let encoded = store.write_opaque(7, vec![object]).await.unwrap().remove(0);
        assert_eq!(store.stats().content_hashes, 0);
        assert_eq!(store.stats().opaque_blocks, 1);
        assert_eq!(store.read_opaque(&encoded.handle).unwrap(), bytes);
    }

    #[tokio::test]
    async fn conflicting_existing_object_is_never_overwritten() {
        let temporary = tempfile::tempdir().unwrap();
        let root = temporary.path().join("lineage");
        let mut store = V4Store::new(&root);
        let first = store
            .write_objects(7, vec![object("same")])
            .await
            .unwrap()
            .remove(0);
        let path = root.parent().unwrap().join(&first.handle.relative_path);
        std::fs::write(&path, b"different").unwrap();
        let before = store.stats().clone();
        let error = store
            .write_objects(7, vec![object("same")])
            .await
            .unwrap_err();
        assert!(
            matches!(error, CalcFlowError::Conflict { key, .. } if key == path.to_string_lossy())
        );
        assert_eq!(
            store.stats().directory_creation_syncs,
            before.directory_creation_syncs * 2
        );
        assert_eq!(store.stats().file_syncs, before.file_syncs + 1);
        assert_eq!(
            store.stats().staging_directory_syncs,
            before.staging_directory_syncs + 1
        );
        assert_eq!(
            store.stats().committed_directory_syncs,
            before.committed_directory_syncs
        );
        assert_eq!(std::fs::read(path).unwrap(), b"different");
    }

    #[tokio::test]
    async fn worker_panic_settles_admitted_workers_without_manifest() {
        let temporary = tempfile::tempdir().unwrap();
        let root = temporary.path().join("lineage");
        let mut store = V4Store::new(&root);
        assert!(
            store
                .write_objects_with_fault(
                    7,
                    vec![object("panic")],
                    Some(super::V4Fault::WorkerPanic)
                )
                .await
                .is_err()
        );
        assert!(!Path::new(&root).join("manifests").exists());
    }

    #[tokio::test]
    async fn multi_owner_opaque_write_and_object_exists_verify_committed_files() {
        let temporary = tempfile::tempdir().unwrap();
        let root = temporary.path().join("lineage");
        let mut store = V4Store::new(&root);
        let objects: Vec<OpaqueObject> = (0..12)
            .map(|idx| {
                let bytes = format!("opaque-payload-{idx}").into_bytes();
                OpaqueObject {
                    owner: format!("op_{}", idx % 4),
                    object_id: format!("seg_{idx:02}"),
                    generation: 3,
                    sha256: hex::encode(Sha256::digest(&bytes)),
                    bytes: bytes.into(),
                }
            })
            .collect();
        let encoded = store.write_opaque(3, objects).await.unwrap();
        assert_eq!(encoded.len(), 12);
        assert_eq!(store.stats().file_syncs, 12);
        assert_eq!(store.stats().opaque_blocks, 12);
        for item in &encoded {
            assert!(store.object_exists(&item.handle));
            assert_eq!(store.read_opaque(&item.handle).unwrap(), *item.bytes);
        }
        let target = root
            .parent()
            .unwrap()
            .join(&encoded[0].handle.relative_path);
        std::fs::remove_file(&target).unwrap();
        assert!(!store.object_exists(&encoded[0].handle));
    }

    #[tokio::test]
    async fn persist_epoch_batch_writes_mixed_objects_in_one_pass() {
        use crate::state::v4::{encode_object, encode_opaque};

        let temporary = tempfile::tempdir().unwrap();
        let root = temporary.path().join("lineage");
        let mut store = V4Store::new(&root);
        let native = encode_object(&object("native-0"), &root, 4).unwrap();
        let opaque_bytes = b"sink-opaque-segment".to_vec();
        let opaque = encode_opaque(
            &OpaqueObject {
                owner: "sink".into(),
                object_id: "seg-0".into(),
                generation: 4,
                sha256: hex::encode(Sha256::digest(&opaque_bytes)),
                bytes: opaque_bytes.clone().into(),
            },
            &root,
            4,
        )
        .unwrap();
        let native_handle = native.handle.clone();
        let opaque_handle = opaque.handle.clone();
        store
            .persist_epoch_batch(vec![native, opaque], 1, 1)
            .await
            .unwrap();
        // Flat owner directories share the four parents through the epoch directory.
        assert_eq!(store.stats().directory_creation_syncs, 4);
        assert_eq!(store.stats().content_hashes, 1);
        assert_eq!(store.stats().opaque_blocks, 1);
        assert_eq!(store.stats().file_syncs, 2);
        let ObjectPayload::Bytes(loaded_native) = store.read_object_owned(&native_handle).unwrap()
        else {
            panic!("bytes expected")
        };
        assert_eq!(loaded_native, b"native-0");
        assert_eq!(
            store.read_opaque_owned(&opaque_handle).unwrap(),
            opaque_bytes
        );
    }

    #[tokio::test]
    async fn p9_s33_flat_layout_uses_constant_directory_fsyncs() {
        let temporary = tempfile::tempdir().unwrap();
        let root = temporary.path().join("lineage");
        let mut store = V4Store::new(&root);
        let objects = (0..32)
            .map(|idx| object(&format!("0/{idx}/1")))
            .collect::<Vec<_>>();
        let encoded = store.write_objects(1, objects).await.unwrap();
        assert_eq!(encoded.len(), 32);
        assert_eq!(store.stats().directory_creation_syncs, 4);
        assert_eq!(store.stats().staging_directory_syncs, 1);
        assert_eq!(store.stats().committed_directory_syncs, 1);
        let seg = store
            .read_typed_segment_owned(&encoded[0].handle, ObjectKind::Page, 1)
            .unwrap();
        assert_eq!(seg.bytes(), b"0/0/1");
        assert_eq!(seg.sha256(), hex::encode(Sha256::digest(b"0/0/1")));
    }
}
